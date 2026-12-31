use crate::kernels_cuda::Tensor;
use crate::kernels_cuda::linear;
#[cfg(feature = "cuda")]
use crate::kernels_cuda::linear::act_quant;
#[cfg(feature = "cuda")]
use crate::kernels_cuda::linear::gemv_fp8;
use crate::kernels_cuda::linear::moe::GroupSeat;
use poem_exec::{DispatchLinear, KernelError};
use poem_ir::{ActQuant, Dtype, Linear, Operands, ValueId};

use crate::run::Run;

impl DispatchLinear for Run<'_> {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        let mut outputs = Vec::new();
        op.outputs(&mut outputs);
        let ran = if outputs.first().is_some_and(|out| self.scaled_shaped(*out)) {
            self.unseated_mut(|this| this.linear(op))
        } else {
            self.linear(op)
        };
        ran.map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_linear_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<ValueId>>,
        outs: Vec<Option<ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        meta: crate::plugins::PrimitiveMeta,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let Some(packs) = self.loaded_packs() else {
            return Ok(false);
        };
        if !packs.has_primitive(op) {
            return Ok(false);
        }
        let call = poem_ir::BoundCall {
            symbol: op.to_owned(),
            alt: 0,
            ins: ins.into(),
            outs: outs.into(),
            attrs: attrs.into(),
        };
        packs
            .try_dispatch_primitive(self, &call, meta)
            .map_err(|e| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }
    /// A `fused.anchored`: the contraction of `act` and the dense bank `w`
    /// with the epilogue the load loaded for `key` filled in, its inputs'
    /// planes read as the epilogue's kinds say, on whichever candidate the
    /// GEMM tuner picks for the shape.
    pub(super) fn anchored(
        &mut self,
        act: ValueId,
        w: ValueId,
        ins: &[ValueId],
        key: u64,
        outs: &[ValueId],
        cache: Option<ValueId>,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "fused.anchored";
        let broken = |detail: String| crate::kernels_cuda::Error::Backend { op: OP, detail };
        let epi = self
            .anchor_epilogue(key)
            .ok_or_else(|| broken(format!("the load loaded no epilogue for {key:016x}")))?;
        if !self.dense_weight(w) {
            return Err(broken(format!(
                "the weight {} is not one dense bf16 plane, and an anchored region's is",
                w.0
            )));
        }
        let (planes, landed, paging) = self.anchor_planes(epi, ins, outs, cache)?;
        if linear::gemm::anchored(
            self.ctx(),
            OP,
            epi,
            self.tensor(act),
            self.tensor(w),
            &planes,
            &landed,
            paging,
        )? {
            Ok(())
        } else {
            Err(broken(
                "neither a contraction skeleton nor the unfused leg landed it, and the fold forms \
                 only what one does"
                    .into(),
            ))
        }
    }

    /// An anchored region that is a product packed along its weight's rows
    /// and cut in two after it (Qwen3.5's qkv|z): from
    /// `kernel.gemm.split_rows_from` rows, where `kernel.elemwise.rows_vec`
    /// holds, each half lands from its own slice of the weight rows, so the
    /// packed rows are never written and cut. False where the region is
    /// another, or a short fire's (the skeleton's skinny product lands it).
    pub(super) fn anchored_split_rows(
        &mut self,
        nodes: &[poem_ir::Node],
        outs: &[ValueId],
    ) -> Result<bool, crate::kernels_cuda::Error> {
        use poem_ir::{Gather, Operation};
        let [product, split] = nodes else {
            return Ok(false);
        };
        let Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
            y,
        }) = &product.op
        else {
            return Ok(false);
        };
        let Operation::Gather(Gather::SplitCols {
            x,
            widths,
            outs: halves,
        }) = &split.op
        else {
            return Ok(false);
        };
        let ([top, _], [left, right]) = (widths.as_slice(), halves.as_slice()) else {
            return Ok(false);
        };
        if x != y || outs != [*left, *right] {
            return Ok(false);
        }
        let a = self.tensor(*act);
        let tuning = self.ctx().tuning();
        if !tuning.rows_vec()
            || a.dtype != Dtype::Bf16
            || a.rows < tuning.gemm_split_rows_from()
            || !self.dense_weight(*w)
        {
            return Ok(false);
        }
        let weight = self.tensor(*w);
        let (mut l, mut r) = (self.tensor(*left), self.tensor(*right));
        if weight.dtype != Dtype::Bf16 || l.width != *top || weight.rows != l.width + r.width {
            return Ok(false);
        }
        let cut = u64::from(*top) * u64::from(weight.width) * 2;
        let upper = Tensor::new(weight.ptr, *top, weight.width, weight.dtype);
        let lower = Tensor::new(weight.ptr + cut, r.width, weight.width, weight.dtype);
        linear::gemm::matmul(self.ctx(), a, upper, &mut l)?;
        linear::gemm::matmul(self.ctx(), a, lower, &mut r)?;
        Ok(true)
    }

    /// A `fused.epilogue`: an anchored region's epilogue over the product
    /// `y` its own op landed, on the row skeleton.
    pub(super) fn epilogue(
        &mut self,
        y: ValueId,
        ins: &[ValueId],
        key: u64,
        outs: &[ValueId],
        cache: Option<ValueId>,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "fused.epilogue";
        let broken = |detail: String| crate::kernels_cuda::Error::Backend { op: OP, detail };
        let epi = self
            .anchor_epilogue(key)
            .ok_or_else(|| broken(format!("the load loaded no epilogue for {key:016x}")))?;
        let (planes, landed, paging) = self.anchor_planes(epi, ins, outs, cache)?;
        if linear::gemm::epilogue(
            self.ctx(),
            OP,
            epi,
            self.tensor(y),
            &planes,
            &landed,
            paging,
        )? {
            Ok(())
        } else {
            Err(broken(
                "the row skeleton did not land it, and the fold forms only what it does".into(),
            ))
        }
    }

    /// An anchored region's input planes (the op's values in order), its results'
    /// (the op's values in order, a paged result its cache's keys or values:
    /// a bf16 or unit-scaled e4m3 pool of rows a cell, every row live where
    /// its `row_valid` says) and where its cache rows live.
    #[allow(clippy::type_complexity)]
    fn anchor_planes(
        &self,
        epi: &linear::skeleton::Epilogue,
        ins: &[ValueId],
        outs: &[ValueId],
        cache: Option<ValueId>,
    ) -> Result<
        (
            Vec<linear::skeleton::In>,
            Vec<Tensor>,
            Option<linear::skeleton::Paging>,
        ),
        crate::kernels_cuda::Error,
    > {
        const OP: &str = "fused.anchored";
        let broken = |detail: String| crate::kernels_cuda::Error::Backend { op: OP, detail };
        // Each input's plane, the op's values in order.
        if ins.len() != epi.inputs().len() {
            return Err(broken(
                "the op reads other values than its epilogue's inputs".into(),
            ));
        }
        let planes: Vec<linear::skeleton::In> = ins
            .iter()
            .zip(epi.inputs())
            .map(|(&v, input)| {
                use linear::skeleton::{In, Input};
                let t = self.tensor(v);
                let plane = match *input {
                    Input::Tile => In::tile(t.ptr, t.width),
                    Input::Column => In::column(t.ptr),
                    Input::Head(size) => In::head(t.ptr, size),
                    Input::Row => In::row(t.ptr),
                    Input::RowAxis { stride, axis } => {
                        In::row_axis(t.ptr, stride, axis, t.dtype.bytes_ceil())
                    }
                    Input::One => In::one(t.ptr),
                };
                // a row's position is stored i32
                if t.dtype == Dtype::I32 {
                    plane.i32()
                } else {
                    plane
                }
            })
            .collect();
        // Each result's plane: the op's values in order, a paged result its
        // cache's keys or values (a bf16 or unit-scaled e4m3 pool of rows a
        // cell, every row live where its `row_valid` says).
        let pool = cache.map(|c| self.pool(c));
        let mut values = outs.iter();
        let mut landed: Vec<Tensor> = Vec::with_capacity(epi.results());
        for k in 0..epi.results() {
            landed.push(match epi.paged(k) {
                Some(paged) => {
                    let pool = pool.as_ref().ok_or_else(|| {
                        broken("a paged result, and the op names no cache".into())
                    })?;
                    let native = crate::kernels_cuda::attn::kv::native_bf16(pool)
                        || crate::kernels_cuda::attn::kv::native_e4m3(pool);
                    if !native || pool.layout != 0 || pool.has_envelopes {
                        return Err(broken(
                            "a paged result lands in a bf16 or unit-scaled e4m3 pool of rows a \
                             cell, with no envelopes"
                                .into(),
                        ));
                    }
                    match paged.plane {
                        linear::skeleton::CachePlane::Keys => pool.keys,
                        linear::skeleton::CachePlane::Values => pool.values,
                    }
                }
                None => self.tensor(*values.next().ok_or_else(|| {
                    broken("the op lands fewer values than its epilogue's results".into())
                })?),
            });
        }
        let paging = pool.as_ref().map(|pool| linear::skeleton::Paging {
            valid: pool.row_valid.ptr,
            page_size: u32::try_from(pool.page_size).unwrap_or(0),
            page_stride: pool.page_stride,
        });
        Ok((planes, landed, paging))
    }

    pub(super) fn linear(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                ..
            } if self.tensor(*act).dtype == Dtype::F32 => {
                let act_t = self.tensor(*act);
                let mut y_t = self.tensor(*y);
                if self.dense_weight(*w) {
                    let weight = self.tensor(*w);
                    let aligned16 = act_t.ptr.is_multiple_of(16) && weight.ptr.is_multiple_of(16);
                    if y_t.rows > 0
                        && self.try_linear_primitive(
                            "linear.matmul",
                            vec![Some(*act), Some(*w)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(aligned16),
                            ],
                            crate::plugins::PrimitiveMeta::default(),
                        )?
                    {
                        return Ok(());
                    }
                }
                if let Some((codes, scales, biases)) = self.maybe_tiled_planes(*w) {
                    return self.matmul_tiled_f32(
                        (*act, act_t),
                        codes,
                        scales,
                        biases,
                        (*y, &mut y_t),
                    );
                }
                let weight = self.dense_or_decoded("linear.matmul", *w, y_t.width, act_t.width)?;
                if y_t.dtype == Dtype::F32
                    && weight.dtype == Dtype::F32
                    && let Some(streams) = (1..=crate::kernels_cuda::elemwise::hc::MAX_HC_MULT)
                        .find(|&m| {
                            weight.rows == 2 * m + m * m || weight.rows == 2 * m || weight.rows == m
                        })
                {
                    return crate::kernels_cuda::elemwise::hc_project::project(
                        self.ctx(),
                        act_t,
                        weight,
                        streams,
                        &mut y_t,
                    );
                }
                linear::lane_gemm::act_x_wt(self.ctx(), "linear.matmul", act_t, weight, &mut y_t)
            }
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } if self.tensor(*y).dtype == Dtype::F32 => {
                if self.dense_weight(*w)
                    && self.tensor(*act).dtype == Dtype::Bf16
                    && self.tensor(*y).rows > 0
                {
                    let aligned16 = self.tensor(*act).ptr.is_multiple_of(16)
                        && self.tensor(*w).ptr.is_multiple_of(16)
                        && self.tensor(*y).ptr.is_multiple_of(16);
                    if self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(*act), Some(*w), None],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(aligned16),
                            poem_ir::BoundAttr::Str(String::new()),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
                }
                let act_t = self.tensor(*act);
                let mut y_t = self.tensor(*y);
                if let Some((codes, scales, biases)) = self.maybe_tiled_planes(*w) {
                    return self.matmul_tiled_f32(
                        (*act, act_t),
                        codes,
                        scales,
                        biases,
                        (*y, &mut y_t),
                    );
                }
                let weight = self.dense_or_decoded("linear.matmul", *w, y_t.width, act_t.width)?;
                linear::gemm::matmul_f32(self.ctx(), act_t, weight, &mut y_t)
            }
            Linear::Matmul {
                act,
                w,
                quant: Some(quant),
                scales,
                y,
                logits: false,
                ..
            } => self.matmul_act_quant(*act, *w, *quant, *scales, *y),
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } => {
                if self.dense_weight(*w)
                    && self.tensor(*act).dtype == Dtype::Bf16
                    && self.tensor(*y).rows > 0
                {
                    let aligned16 = self.tensor(*act).ptr.is_multiple_of(16)
                        && self.tensor(*w).ptr.is_multiple_of(16)
                        && self.tensor(*y).ptr.is_multiple_of(16);
                    if self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(*act), Some(*w), None],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(aligned16),
                            poem_ir::BoundAttr::Str(String::new()),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
                }
                match self.maybe_tiled_planes(*w) {
                    Some((codes, scales, biases)) => {
                        let act_t = self.tensor(*act);
                        let y_t = self.tensor(*y);
                        if y_t.rows > 0
                            && self.try_tiled_affine_primitive(
                                *act, *w, *y, act_t, codes, scales, biases, false,
                            )?
                        {
                            return Ok(());
                        }
                        let entry = if act_t.rows >= self.ctx().tuning().qmm_gemm_from() {
                            linear::affine::tiled::matmul
                        } else {
                            linear::affine::tiled::matmul_gemv
                        };
                        entry(
                            self.ctx(),
                            act_t,
                            codes,
                            scales,
                            biases,
                            &mut self.tensor(*y),
                            GroupSeat::RESIDENT,
                        )
                    }
                    None => self.row_major_matmul(act, w, y),
                }
            }
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: true,
                ..
            } => {
                if self.dense_weight(*w)
                    && self.tensor(*act).dtype == Dtype::Bf16
                    && self.tensor(*y).rows > 0
                    && self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(*act), Some(*w)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                match self.maybe_tiled_planes(*w) {
                    Some((codes, scales, biases)) => {
                        let act_t = self.tensor(*act);
                        let y_t = self.tensor(*y);
                        if y_t.rows > 0
                            && self.try_tiled_affine_primitive(
                                *act, *w, *y, act_t, codes, scales, biases, true,
                            )?
                        {
                            return Ok(());
                        }
                        let entry = if act_t.rows >= self.ctx().tuning().qmm_gemm_from() {
                            linear::affine::tiled::lm_head
                        } else {
                            linear::affine::tiled::lm_head_gemv
                        };
                        entry(
                            self.ctx(),
                            act_t,
                            codes,
                            scales,
                            biases,
                            &mut self.tensor(*y),
                            GroupSeat::RESIDENT,
                        )
                    }
                    None => self.row_major_lm_head(act, w, y),
                }
            }
            // The forms no builder makes.
            Linear::Matmul { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::WeightedSum {
                routed,
                shared: Some(shared),
                y,
                weights: None,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.weighted_sum",
                    vec![Some(*routed), None, Some(*shared)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(false)],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.weighted_sum",
                })
            }
            Linear::MoeRoute {
                logits,
                experts,
                top_k,
                groups: None,
                routes,
                weights,
                scale: None,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), None, None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("softmax".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.moe_route",
                })
            }
            Linear::MoeRoute {
                logits,
                scale: Some(scale),
                experts,
                top_k,
                groups: None,
                routes,
                weights,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), None, Some(*scale), None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("softmax_scaled".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.moe_route",
                })
            }
            Linear::MoeRoute {
                logits,
                bias,
                experts,
                top_k,
                groups,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::Sigmoid {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), *bias, None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sigmoid".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(groups.map_or(0, |g| g.count)),
                        poem_ir::BoundAttr::U32(groups.map_or(0, |g| g.kept)),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.moe_route",
                })
            }
            Linear::MoeRoute {
                logits,
                bias,
                scale,
                experts,
                top_k,
                groups: None,
                routes,
                weights,
                score: poem_ir::RouteScore::SigmoidSink { sink, scaling, .. },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), *bias, *scale, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sigmoid_sink".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(*sink),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.moe_route",
                })
            }
            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => {
                if self.tensor(*x).rows > 0
                    && self.try_linear_primitive(
                        "linear.rel_bias",
                        vec![Some(*x), Some(*w)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*heads),
                            poem_ir::BoundAttr::U32(*d_rel),
                            poem_ir::BoundAttr::U32(*extent),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.rel_bias",
                })
            }
            Linear::BatchedMatmul {
                act,
                w,
                heads,
                k,
                n,
                w_transposed,
                y,
            } => {
                if self.dense_weight(*w)
                    && self.tensor(*act).rows > 0
                    && self.tensor(*act).dtype == Dtype::Bf16
                    && self.try_linear_primitive(
                        "linear.batched_matmul",
                        vec![Some(*act), Some(*w)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*heads),
                            poem_ir::BoundAttr::U32(*k),
                            poem_ir::BoundAttr::U32(*n),
                            poem_ir::BoundAttr::Bool(*w_transposed),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                crate::kernels_cuda::attn::mla::batched_matmul(
                    self.ctx(),
                    self.tensor(*act),
                    self.tensor(*w),
                    *heads,
                    *k,
                    *n,
                    *w_transposed,
                    &mut self.tensor(*y),
                )
            }
            Linear::MixHeads {
                act,
                w,
                heads,
                n,
                d,
                w_transposed,
                y,
            } => crate::kernels_cuda::attn::mla::mix_heads(
                self.ctx(),
                self.tensor(*act),
                self.tensor(*w),
                *heads,
                *n,
                *d,
                *w_transposed,
                &mut self.tensor(*y),
            ),
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                groups,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::SqrtSoftplus {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), Some(*bias), None, None, None],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("sqrt_softplus".to_owned()),
                        poem_ir::BoundAttr::U32(*experts),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(groups.map_or(0, |g| g.count)),
                        poem_ir::BoundAttr::U32(groups.map_or(0, |g| g.kept)),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.moe_route",
                })
            }
            Linear::MoeRoute {
                ids: Some(ids),
                table: Some(tid2eid),
                logits,
                experts: _,
                top_k,
                groups: None,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::Hash {
                        vocab,
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => {
                if self.try_linear_primitive(
                    "linear.moe_route",
                    vec![Some(*logits), None, None, Some(*ids), Some(*tid2eid)],
                    vec![Some(*routes), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::Str("hash".to_owned()),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(*top_k),
                        poem_ir::BoundAttr::Bool(*renormalize),
                        poem_ir::BoundAttr::F32(*scaling),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(*vocab),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.moe_route",
                })
            }
            // The forms no builder makes.
            Linear::MoeRoute { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
            Linear::GroupRoutes { groups, routes } => {
                if self.try_linear_primitive(
                    "linear.group_routes",
                    vec![],
                    vec![Some(*routes)],
                    vec![poem_ir::BoundAttr::U32(*groups)],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.group_routes",
                })
            }
            Linear::MatmulGrouped {
                x,
                w,
                routes,
                groups,
                y,
            } => {
                const OP: &str = "linear.matmul_grouped";
                // A plane requantized to fp8b128 at load (`kernel.gemm.fp8_o_down`): decode
                // rows run on it; a prefill's on its bf16 again, via a scratch for cuBLAS.
                #[cfg(feature = "cuda")]
                if let Some((codes, atoms)) = self.fp8_grouped_plane(*w) {
                    let (x_id, y_id) = (*x, *y);
                    let (x, mut out) = (self.tensor(*x), self.tensor(*y));
                    if out.rows <= linear::moe::GROUPED_FP8_ROWS {
                        if out.rows > 0
                            && self.try_linear_primitive(
                                "linear.matmul_grouped",
                                vec![Some(x_id), Some(*w)],
                                vec![Some(y_id)],
                                vec![
                                    poem_ir::BoundAttr::U32(*groups),
                                    poem_ir::BoundAttr::Bool(false),
                                    poem_ir::BoundAttr::Bool(true),
                                ],
                                crate::plugins::PrimitiveMeta::default(),
                            )?
                        {
                            return Ok(());
                        }
                        return linear::moe::matmul_grouped_fp8(
                            self.ctx(),
                            x,
                            codes.ptr,
                            atoms.ptr,
                            &mut out,
                            *groups,
                        );
                    }
                    // Past them (`kernel.gemm.fp8_grouped_tc5_until`): each group on the tcgen05
                    // GEMM against its rows of the fp8 plane, no bf16 widened.
                    if out.rows <= self.ctx().tuning().gemm_fp8_grouped_tc5_until()
                        && x.width.is_multiple_of(*groups)
                        && out.width.is_multiple_of(*groups)
                    {
                        // A row's groups are its routes (`linear.group_routes`):
                        // the rows a group each, its slice quantized to e4m3
                        // 1x128, on the grouped tcgen05 GEMM.
                        let (k, n) = (x.width / groups, out.width / groups);
                        let xr = Tensor::new(x.ptr, x.rows * groups, k, Dtype::Bf16);
                        let mut yr = Tensor::new(out.ptr, out.rows * groups, n, Dtype::Bf16);
                        return linear::act_quant::select(
                            self.ctx(),
                            OP,
                            linear::act_quant::Format::E4m3 { gran: 128 },
                            xr,
                            self.tensor(*routes),
                            None,
                            linear::act_quant::Bank {
                                codes: codes.ptr,
                                atoms: atoms.ptr,
                                experts: *groups,
                                n,
                                k,
                                elem: linear::gemm_sm100::Elem::E4m3,
                                gran: 128,
                                alpha_e: 0,
                                alpha_from: None,
                            },
                            &mut yr,
                        );
                    }
                    if out.rows > 0
                        && self.try_linear_primitive(
                            "linear.matmul_grouped",
                            vec![Some(x_id), Some(*w)],
                            vec![Some(y_id)],
                            vec![
                                poem_ir::BoundAttr::U32(*groups),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::Bool(true),
                            ],
                            crate::plugins::PrimitiveMeta::default(),
                        )?
                    {
                        return Ok(());
                    }
                    let bytes = codes.rows as usize * codes.width as usize * 2;
                    let plane = self.ctx().scratch_stream(OP, FP8_PLANE_BF16, bytes)? as u64;
                    linear::moe::dequantize_fp8b128(
                        self.ctx(),
                        codes.ptr,
                        atoms.ptr,
                        plane,
                        codes.rows,
                        codes.width,
                    )?;
                    let bank = Tensor::new(plane, codes.rows, codes.width, Dtype::Bf16);
                    return linear::moe::matmul_grouped_strided(
                        self.ctx(),
                        x,
                        bank,
                        &mut out,
                        *groups,
                    );
                }
                if self.maybe_tiled_planes(*w).is_some() {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: "a quantized o-projection plane is not yet read grouped on the \
                                 CUDA arm"
                            .to_string(),
                    });
                }
                #[cfg(feature = "cuda")]
                let (x_id, y_id) = (*x, *y);
                let x = self.tensor(*x);
                let y = self.tensor(*y);
                let groups_nz = *groups;
                if groups_nz == 0
                    || !x.width.is_multiple_of(groups_nz)
                    || !y.width.is_multiple_of(groups_nz)
                {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: format!(
                            "{groups_nz} groups do not divide a {}-wide row into a {}-wide one",
                            x.width, y.width
                        ),
                    });
                }
                // Routes that send each row's group g to plane g (`group_routes`
                // made them): one strided batched GEMM, no layout or reorder.
                #[cfg(feature = "cuda")]
                let trivial = matches!(
                    self.values()[routes.0 as usize].def,
                    poem_ir::Def::Op(at) if matches!(
                        &self.nodes()[at as usize].op,
                        poem_ir::Operation::Linear(Linear::GroupRoutes { groups: g, .. }) if *g == groups_nz
                    )
                );
                // A split-plane (affine, NVFP4) projection is read as its bf16,
                // decoded into a scratch a fire; a dense one where it lies.
                let bank_of = |run: &Self| match run.maybe_planes(*w) {
                    Some((codes, ..)) => run
                        .dense_or_decoded(OP, *w, codes.rows, x.width / groups_nz)
                        .map(|bank| (bank, linear::moe::ExpertTable::RESIDENT)),
                    None => Ok(run.expert_bank(*w)),
                };
                #[cfg(feature = "cuda")]
                if trivial {
                    if self.dense_weight(*w)
                        && x.dtype == Dtype::Bf16
                        && y.dtype == Dtype::Bf16
                        && y.rows > 0
                        && self.tensor(*w).dtype == Dtype::Bf16
                    {
                        let aligned16 =
                            x.ptr.is_multiple_of(16) && self.tensor(*w).ptr.is_multiple_of(16);
                        if self.try_linear_primitive(
                            "linear.matmul_grouped",
                            vec![Some(x_id), Some(*w)],
                            vec![Some(y_id)],
                            vec![
                                poem_ir::BoundAttr::U32(groups_nz),
                                poem_ir::BoundAttr::Bool(aligned16),
                                poem_ir::BoundAttr::Bool(false),
                            ],
                            crate::plugins::PrimitiveMeta::default(),
                        )? {
                            return Ok(());
                        }
                    }
                    let (bank, _) = bank_of(self)?;
                    if bank.dtype == Dtype::Bf16 && x.dtype == Dtype::Bf16 && y.dtype == Dtype::Bf16
                    {
                        let mut y = y;
                        return linear::moe::matmul_grouped_strided(
                            self.ctx(),
                            x,
                            bank,
                            &mut y,
                            groups_nz,
                        );
                    }
                }
                let rows = x.rows * groups_nz;
                let x = crate::kernels_cuda::tensor::Tensor::new(
                    x.ptr,
                    rows,
                    x.width / groups_nz,
                    x.dtype,
                );
                let mut y = crate::kernels_cuda::tensor::Tensor::new(
                    y.ptr,
                    rows,
                    y.width / groups_nz,
                    y.dtype,
                );
                let (bank, experts) = bank_of(self)?;
                // One "expert" a group: the plane viewed `[groups, n * k]`, so
                // a select that lays routes out by expert (the grouped and
                // tcgen05 legs) counts groups, not the plane's rows.
                let span = u64::from(bank.rows) * u64::from(bank.width);
                let bank = match u32::try_from(span / u64::from(groups_nz)) {
                    Ok(per) if span % u64::from(groups_nz) == 0 => {
                        crate::kernels_cuda::tensor::Tensor::new(
                            bank.ptr, groups_nz, per, bank.dtype,
                        )
                    }
                    _ => bank,
                };
                linear::moe::matmul_select(
                    self.ctx(),
                    x,
                    bank,
                    self.tensor(*routes),
                    &mut y,
                    experts,
                )
            }
            Linear::IndexedMatmul {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => {
                if self.is_adapter_bank(*bank) {
                    return linear::lora::bank_select(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*bank),
                        self.tensor(*routes),
                        &mut self.tensor(*y),
                    );
                }
                let (bank_t, experts) = self.expert_bank(*bank);
                #[cfg(feature = "cuda")]
                {
                    let x_t = self.tensor(*x);
                    let routes_t = self.tensor(*routes);
                    let y_t = self.tensor(*y);
                    let route_count = routes_t.rows.saturating_mul(routes_t.width);
                    if experts.hits == 0
                        && route_count > 0
                        && !linear::moe::tc5_worth(
                            self.ctx(),
                            x_t,
                            (bank_t.dtype, bank_t.rows),
                            &y_t,
                            experts,
                            routes_t.rows,
                            route_count,
                        )
                    {
                        match linear::moe::cheapest(
                            self.ctx(),
                            x_t,
                            bank_t,
                            routes_t,
                            &y_t,
                            experts,
                        ) {
                            Ok(linear::moe::Leg::Gemv)
                                if self.try_linear_primitive(
                                    "linear.indexed_matmul",
                                    vec![Some(*x), Some(*bank), Some(*routes)],
                                    vec![Some(*y)],
                                    vec![],
                                    crate::plugins::PrimitiveMeta {
                                        expert_bank: Some(*bank),
                                        ..Default::default()
                                    },
                                )? =>
                            {
                                return Ok(());
                            }
                            Ok(linear::moe::Leg::Mma) => {
                                let kind = if linear::moe::wgmma_takes(y_t.width, experts) {
                                    "bf16_wgmma"
                                } else {
                                    "bf16_mma"
                                };
                                if self.try_linear_primitive(
                                    "linear.moe_select_quant",
                                    vec![Some(*x), Some(*bank), Some(*routes), None],
                                    vec![Some(*y)],
                                    vec![
                                        poem_ir::BoundAttr::Str(kind.to_owned()),
                                        poem_ir::BoundAttr::U32(0),
                                        poem_ir::BoundAttr::U32(0),
                                        poem_ir::BoundAttr::Bool(experts.streams()),
                                    ],
                                    crate::plugins::PrimitiveMeta {
                                        expert_bank: Some(*bank),
                                        ..Default::default()
                                    },
                                )? {
                                    return Ok(());
                                }
                            }
                            _ => {}
                        }
                    }
                }
                linear::moe::matmul_select(
                    self.ctx(),
                    self.tensor(*x),
                    bank_t,
                    self.tensor(*routes),
                    &mut self.tensor(*y),
                    experts,
                )
            }
            Linear::IndexedMatmul {
                x,
                bank,
                bias: Some(bias),
                routes,
                y,
                quantized: false,
                quant: None,
                ..
            } => {
                let (codes, scales, affine) = self.planes(*bank);
                // A bank the weight cache streams: each expert's codes, scales
                // and bias where its table says, and no bf16 copy.
                #[cfg(feature = "cuda")]
                if let table = self.bank_table(*bank)
                    && table.tabled()
                {
                    let routes_t = self.tensor(*routes);
                    if table.streams() {
                        linear::moe::note_routes(
                            self.ctx(),
                            "linear.indexed_matmul",
                            routes_t,
                            codes.rows,
                            table.hits,
                        )?;
                    }
                    if self.try_mxfp4_select_primitive(
                        *x,
                        *bank,
                        *routes,
                        Some(*bias),
                        *y,
                        codes,
                        scales,
                        table,
                    )? {
                        return Ok(());
                    }
                    return linear::moe::matmul_select_bias(
                        self.ctx(),
                        self.tensor(*x),
                        codes,
                        scales,
                        self.tensor(*bias),
                        routes_t,
                        &mut self.tensor(*y),
                        GroupSeat::RESIDENT,
                        table,
                    );
                }
                // A wide fire on the bank's bf16 copy (`kernel.moe.mxfp4_bf16_from`).
                #[cfg(feature = "cuda")]
                if let Some(copy) = self.mxfp4_bf16_bank(*bank)
                    && linear::moe::select_bf16_copy(
                        self.ctx(),
                        "linear.indexed_matmul",
                        self.tensor(*x),
                        copy.ptr,
                        codes.rows,
                        Some(self.tensor(*bias)),
                        self.tensor(*routes),
                        &mut self.tensor(*y),
                        None,
                        linear::moe::ExpertTable::RESIDENT,
                    )?
                {
                    return Ok(());
                }
                if codes.dtype == Dtype::Nvfp4 {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: "linear.indexed_matmul",
                        detail: "an nvfp4 bank's biased select has no cuda point; its \
                                 select reads no expert bias"
                            .to_string(),
                    });
                }
                debug_assert!(
                    affine.is_none(),
                    "the biased select is the mxfp4 gate/up leg's; an affine bank's \
                     zero points ride the quant twin"
                );
                #[cfg(feature = "cuda")]
                if !crate::device::alloc::is_host_pointer(codes.ptr)
                    && self.try_mxfp4_select_primitive(
                        *x,
                        *bank,
                        *routes,
                        Some(*bias),
                        *y,
                        codes,
                        scales,
                        linear::moe::ExpertTable::RESIDENT,
                    )?
                {
                    return Ok(());
                }
                linear::moe::matmul_select_bias(
                    self.ctx(),
                    self.tensor(*x),
                    codes,
                    scales,
                    self.tensor(*bias),
                    self.tensor(*routes),
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                    linear::moe::ExpertTable::RESIDENT,
                )
            }
            Linear::IndexedMatmul {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: true,
                quant: None,
                ..
            } => self.select_quant(*x, *bank, *routes, *y),
            Linear::IndexedMatmul {
                x,
                bank,
                routes,
                quant: Some(quant),
                input_scales,
                y,
                bias: None,
                quantized: true,
                ..
            } => self.select_act_quant(*x, *bank, *routes, *quant, *input_scales, *y),
            // The forms no builder makes.
            Linear::IndexedMatmul { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
            Linear::WeightedSum {
                routed,
                weights: Some(weights),
                y,
                shared: None,
                ..
            } => {
                let routed_t = self.tensor(*routed);
                let y_t = self.tensor(*y);
                let aligned16 = routed_t.ptr.is_multiple_of(16) && y_t.ptr.is_multiple_of(16);
                if self.try_linear_primitive(
                    "linear.weighted_sum",
                    vec![Some(*routed), Some(*weights), None],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(aligned16)],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "linear.weighted_sum",
                })
            }
            // The forms no builder makes.
            Linear::WeightedSum { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
        }
    }

    /// A quantized bank's select of `x`.
    fn select_quant(
        &mut self,
        x_id: ValueId,
        bank: ValueId,
        routes_id: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let x = self.tensor(x_id);
        let (codes, scales, biases) = self.planes(bank);
        let routes = self.tensor(routes_id);
        // A wide fire on an MXFP4 bank's bf16 copy (`kernel.moe.mxfp4_bf16_from`).
        #[cfg(feature = "cuda")]
        if biases.is_none()
            && let Some(copy) = self.mxfp4_bf16_bank(bank)
            && linear::moe::select_bf16_copy(
                self.ctx(),
                "linear.indexed_matmul",
                x,
                copy.ptr,
                codes.rows,
                None,
                routes,
                &mut self.tensor(y),
                None,
                linear::moe::ExpertTable::RESIDENT,
            )?
        {
            return Ok(());
        }
        // An MXFP8 bank (e4m3 codes, an e8m0 exponent a 32 of each row),
        // W8A16: its codes are bytes, not the e2m1 pairs the 4-bit selects
        // below read.
        #[cfg(feature = "cuda")]
        if codes.dtype == Dtype::E4m3 {
            return self.select_w8a16("linear.indexed_matmul", x_id, bank, routes_id, y);
        }
        per_tensor_e4m3_is_a_table("linear.indexed_matmul", codes)?;
        // A bank the weight cache streams: each expert where its table says,
        // none staged by this fire.
        let table = self.bank_table(bank);
        if table.tabled() {
            // Its selects count no expert's reads; a set the runtime may
            // change is counted here.
            #[cfg(feature = "cuda")]
            if table.streams() {
                linear::moe::note_routes(
                    self.ctx(),
                    "linear.indexed_matmul",
                    routes,
                    codes.rows,
                    table.hits,
                )?;
            }
            if codes.dtype == Dtype::Nvfp4 {
                let tensor_scales = tensor_scales("linear.indexed_matmul", biases)?;
                #[cfg(feature = "cuda")]
                if self.try_nvfp4_select_primitive(
                    x_id,
                    bank,
                    routes_id,
                    y,
                    codes,
                    scales,
                    tensor_scales,
                    table,
                )? {
                    return Ok(());
                }
                return linear::moe::select_nvfp4(
                    self.ctx(),
                    x,
                    codes,
                    scales,
                    tensor_scales,
                    routes,
                    &mut self.tensor(y),
                    GroupSeat::RESIDENT,
                    table,
                );
            }
            #[cfg(feature = "cuda")]
            match biases {
                None => {
                    if self.try_mxfp4_select_primitive(
                        x_id, bank, routes_id, None, y, codes, scales, table,
                    )? {
                        return Ok(());
                    }
                }
                Some(b) => {
                    if self.try_mlxu4_select_primitive(
                        x_id, bank, routes_id, y, codes, scales, b, table,
                    )? {
                        return Ok(());
                    }
                }
            }
            return linear::moe::matmul_select_quant(
                self.ctx(),
                x,
                codes,
                scales,
                biases,
                routes,
                &mut self.tensor(y),
                GroupSeat::RESIDENT,
                table,
            );
        }
        if codes.dtype == Dtype::Nvfp4 {
            let tensor_scales = tensor_scales("linear.indexed_matmul", biases)?;
            #[cfg(feature = "cuda")]
            if !crate::device::alloc::is_host_pointer(codes.ptr)
                && self.try_nvfp4_select_primitive(
                    x_id,
                    bank,
                    routes_id,
                    y,
                    codes,
                    scales,
                    tensor_scales,
                    linear::moe::ExpertTable::RESIDENT,
                )?
            {
                return Ok(());
            }
            let (codes, scales, tensor_scales, routes) =
                match self.staged_experts(codes, scales, Some(tensor_scales), routes)? {
                    Some((codes, scales, Some(tensor_scales), routes)) => {
                        (codes, scales, tensor_scales, routes)
                    }
                    _ => (codes, scales, tensor_scales, routes),
                };
            return linear::moe::select_nvfp4(
                self.ctx(),
                x,
                codes,
                scales,
                tensor_scales,
                routes,
                &mut self.tensor(y),
                GroupSeat::RESIDENT,
                linear::moe::ExpertTable::RESIDENT,
            );
        }
        #[cfg(feature = "cuda")]
        if !crate::device::alloc::is_host_pointer(codes.ptr) {
            match biases {
                None => {
                    if self.try_mxfp4_select_primitive(
                        x_id,
                        bank,
                        routes_id,
                        None,
                        y,
                        codes,
                        scales,
                        linear::moe::ExpertTable::RESIDENT,
                    )? {
                        return Ok(());
                    }
                }
                Some(b) => {
                    if self.try_mlxu4_select_primitive(
                        x_id,
                        bank,
                        routes_id,
                        y,
                        codes,
                        scales,
                        b,
                        linear::moe::ExpertTable::RESIDENT,
                    )? {
                        return Ok(());
                    }
                }
            }
        }
        let (codes, scales, biases, routes) = self
            .staged_experts(codes, scales, biases, routes)?
            .unwrap_or((codes, scales, biases, routes));
        linear::moe::matmul_select_quant(
            self.ctx(),
            x,
            codes,
            scales,
            biases,
            routes,
            &mut self.tensor(y),
            GroupSeat::RESIDENT,
            linear::moe::ExpertTable::RESIDENT,
        )
    }

    #[cfg(not(feature = "cuda"))]
    fn select_act_quant(
        &mut self,
        _: ValueId,
        _: ValueId,
        _: ValueId,
        _: ActQuant,
        _: Option<ValueId>,
        _: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        lowp("linear.indexed_matmul")
    }

    #[cfg(not(feature = "cuda"))]
    fn matmul_act_quant(
        &mut self,
        _: ValueId,
        _: ValueId,
        _: ActQuant,
        _: Option<ValueId>,
        _: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        lowp("linear.matmul")
    }

    /// A select whose activations are quantized first, on the grouped
    /// tcgen05 GEMM: NVFP4 against an NVFP4 bank, each route under its
    /// expert's static global, or e4m3 in `gran`s against an MXFP4 bank.
    #[cfg(feature = "cuda")]
    fn select_act_quant(
        &mut self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        quant: ActQuant,
        input_scales: Option<ValueId>,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "linear.indexed_matmul";
        if !linear::gemm_sm100::supported() {
            // An MXFP4 bank against e4m3 rows, as the release asks, on the
            // consumer Blackwells' block-scaled mma.sync (`kernel.moe.mxfp4_w4a8_from`).
            let (codes, scales, biases) = self.planes(bank);
            // A bank the weight cache takes is read through its table, held or
            // streamed (a streamed one's routes counted once a kernel takes
            // it); else the bank where it lies, on the device.
            let table = self.bank_table(bank);
            let takes = table.tabled() || !crate::device::alloc::is_host_pointer(codes.ptr);
            let counted = |this: &mut Self| -> Result<(), crate::kernels_cuda::Error> {
                if table.streams() {
                    let routes = this.tensor(routes);
                    linear::moe::note_routes(this.ctx(), OP, routes, codes.rows, table.hits)?;
                }
                Ok(())
            };
            if let ActQuant::E4m3 { gran } = quant
                && matches!(codes.dtype, Dtype::Mxfp4 | Dtype::U8)
                && biases.is_none()
                && takes
            {
                let x_t = self.tensor(x);
                let routes_t = self.tensor(routes);
                let y_t = self.tensor(y);
                let t = self.ctx().tuning();
                let from = t.mxfp4_w4a8_from();
                let windowed = table.located && table.window != (0, 0);
                let tabled = table.tabled() && !windowed;
                let ws = t.mxfp4_w4a8_ws()
                    && x_t.width.is_multiple_of(256)
                    && y_t.width.is_multiple_of(8);
                if matches!(gran, 32 | 128)
                    && from > 0
                    && routes_t.rows * routes_t.width >= from
                    && x_t.dtype == Dtype::Bf16
                    && y_t.dtype == Dtype::Bf16
                    && x_t.width > 0
                    && x_t.width.is_multiple_of(128)
                    && t.mxfp4_w4a8_tma()
                    && (table.tabled() || codes.ptr.is_multiple_of(16))
                    && self.try_linear_primitive(
                        "linear.indexed_matmul",
                        vec![Some(x), Some(bank), Some(routes)],
                        vec![Some(y)],
                        vec![
                            poem_ir::BoundAttr::Str("mxfp4_w4a8_tma".to_owned()),
                            poem_ir::BoundAttr::U32(gran),
                            poem_ir::BoundAttr::Bool(tabled),
                            poem_ir::BoundAttr::Bool(windowed),
                            poem_ir::BoundAttr::Bool(ws),
                        ],
                        crate::plugins::PrimitiveMeta {
                            expert_bank: Some(bank),
                            ..Default::default()
                        },
                    )?
                {
                    return counted(self);
                }
                if linear::moe::select_mxfp4_w4a8(
                    self.ctx(),
                    x_t,
                    codes,
                    scales,
                    routes_t,
                    &mut self.tensor(y),
                    gran,
                    table,
                )? {
                    return counted(self);
                }
            }
            // An NVFP4 bank against NVFP4 rows (W4A4), as the release asks,
            // on the block-scaled mma.sync (`kernel.moe.nvfp4_w4a4_from`).
            if let ActQuant::Nvfp4 = quant
                && codes.dtype == Dtype::Nvfp4
                && let (Some(tensor_scales), Some(input_scales)) = (biases, input_scales)
                && takes
                && linear::moe::select_nvfp4_w4a4(
                    self.ctx(),
                    self.tensor(x),
                    codes,
                    scales,
                    tensor_scales,
                    self.tensor(input_scales),
                    self.tensor(routes),
                    &mut self.tensor(y),
                    table,
                )?
            {
                return counted(self);
            }
            return self.select_a16(OP, x, bank, routes, y);
        }
        let (codes, scales, biases) = self.planes(bank);
        per_tensor_e4m3_is_a_table(OP, codes)?;
        if crate::device::alloc::is_host_pointer(codes.ptr) {
            return Err(crate::kernels_cuda::Error::Backend {
                op: OP,
                detail: "a low-precision select reads a resident bank, and this one is \
                         seated by a streaming tier"
                    .to_string(),
            });
        }
        let x_id = x;
        let x = self.tensor(x);
        let route_t = self.tensor(routes);
        let mut out = self.tensor(y);
        let (experts, n, k) = (codes.rows, out.width, x.width);
        // The tcgen05 GEMMs take whole 128-square blocks alone.
        if codes.dtype == Dtype::E4m3 && !(n.is_multiple_of(128) && k.is_multiple_of(128)) {
            return self.select_w8a16(OP, x_id, bank, routes, y);
        }
        let (fmt, elem, gran, alpha_e, alpha_from) = match (codes.dtype, quant) {
            (Dtype::Nvfp4, ActQuant::Nvfp4) => {
                let globals = self.tensor(input_scales.ok_or_else(|| {
                    crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: "an nvfp4 bank's W4A4 select is traced without its input \
                                 scales"
                            .to_string(),
                    }
                })?);
                let tensor_scales = tensor_scales(OP, biases)?;
                let alpha = self
                    .ctx()
                    .scratch_stream(OP, EXPERT_ALPHA, experts as usize * 4)?
                    as u64;
                // The select lays it with the fire's routes.
                let from = act_quant::AlphaFrom {
                    input_scales: globals.ptr,
                    tensor_scales: tensor_scales.ptr,
                    rows: n,
                };
                (
                    act_quant::Format::Nvfp4,
                    linear::gemm_sm100::Elem::E2m1,
                    16,
                    alpha,
                    Some(from),
                )
            }
            // An MXFP4 bank's codes are bound as bytes; only an MXFP4 bank pairs
            // with e4m3 activations.
            (Dtype::Mxfp4 | Dtype::U8, ActQuant::E4m3 { gran }) => (
                act_quant::Format::E4m3 { gran },
                linear::gemm_sm100::Elem::E2m1,
                32,
                0,
                None,
            ),
            // A 128x128-block FP8 bank (a block-FP8 release's experts, its
            // factors requantized to ue8m0 at load and spread a row an atom
            // row) against e4m3 activations in 1x128 blocks (W8A8); an MXFP8
            // bank (its e8m0 exponents a 1x32 block of each row, laid as they
            // are) against e4m3 in 1x32 blocks. The laid atoms count the K a
            // scale covers.
            (Dtype::E4m3, ActQuant::E4m3 { gran }) if fp8_bank_gran(scales, k) == Some(gran) => (
                act_quant::Format::E4m3 { gran },
                linear::gemm_sm100::Elem::E4m3,
                gran,
                0,
                None,
            ),
            (stored, quant) => {
                return Err(crate::kernels_cuda::Error::Backend {
                    op: OP,
                    detail: format!(
                        "a {stored:?} bank has no select against {quant:?} activations; \
                         NVFP4 banks take NVFP4 activations and MXFP4 banks e4m3"
                    ),
                });
            }
        };
        if !self.scales_in_atoms(bank) {
            return Err(unlaid(OP));
        }
        let atoms = scales.ptr;
        // At decode widths an MXFP4 bank's e4m3 select reads its activations read back
        // to bf16 (exact) on the register-dequant kernel, which streams the bank far
        // faster than the grouped GEMM at a handful of rows an expert.
        if let act_quant::Format::E4m3 { .. } = fmt
            && elem == linear::gemm_sm100::Elem::E2m1
            && crate::kernels_cuda::linear::moe::select_mxfp4_atoms_takes(self.ctx(), route_t, x)
        {
            // A routed GLU's rows land read back already.
            let back = if self.lands_read_back(x_id)
                && linear::glu::routed_e4m3_spans(&x)
                && fmt == (act_quant::Format::E4m3 { gran: 128 })
            {
                x
            } else {
                let back = self.ctx().scratch_stream(
                    OP,
                    READ_BACK,
                    x.rows as usize * x.width as usize * 2,
                )? as u64;
                act_quant::read_back(self.ctx(), OP, fmt, act_quant::Source::rows(x, None), back)?
            };
            let bank_codes =
                crate::kernels_cuda::tensor::Tensor::new(codes.ptr, experts, n * k / 2, Dtype::U8);
            if crate::kernels_cuda::linear::moe::select_mxfp4_atoms(
                self.ctx(),
                back,
                bank_codes,
                atoms,
                route_t,
                &mut out,
                linear::moe::ExpertTable::RESIDENT,
            )? {
                return Ok(());
            }
        }
        act_quant::select(
            self.ctx(),
            OP,
            fmt,
            x,
            route_t,
            input_scales.map(|v| self.tensor(v)),
            act_quant::Bank {
                codes: codes.ptr,
                atoms,
                experts,
                n,
                k,
                elem,
                gran,
                alpha_e,
                alpha_from,
            },
            &mut out,
        )
    }

    /// [`linear::moe::matmul_fp8_scaled`] for a batch's rows (128 or more: fewer
    /// read the bf16 copy faster) of a resident 128x128-block FP8 plane;
    /// `false` where it does not take them.
    #[cfg(feature = "cuda")]
    fn fp8_scaled_matmul(
        &mut self,
        act: ValueId,
        w: ValueId,
        block_scales: ValueId,
        y: ValueId,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let codes = self.tensor(w);
        let atoms = self.tensor(block_scales);
        let act = self.tensor(act);
        if codes.dtype != Dtype::E4m3
            || atoms.dtype != Dtype::U8
            || atoms.width == 0
            || act.width.div_ceil(atoms.width) != 128
            || act.rows < 128
            || crate::device::alloc::is_host_pointer(codes.ptr)
        {
            return Ok(false);
        }
        // Its exponents spread to 1x32 at load: cuBLASLt's MXFP8 GEMM (`kernel.gemm.fp8_mx`).
        if let Some(mx) = self.fp8_mx_atoms(w)
            && linear::gemm::cublas_lt_fp8::matmul_mx(
                self.ctx(),
                "linear.matmul",
                act,
                codes.ptr,
                mx.ptr,
                &mut self.tensor(y),
            )?
        {
            return Ok(true);
        }
        linear::moe::matmul_fp8_scaled(self.ctx(), act, codes.ptr, atoms.ptr, &mut self.tensor(y))
    }

    /// A projection whose activations are quantized first, on the tcgen05
    /// GEMM: e4m3 in `gran`s against MXFP4 codes.
    #[cfg(feature = "cuda")]
    fn matmul_act_quant(
        &mut self,
        act: ValueId,
        w: ValueId,
        quant: ActQuant,
        block_scales: Option<ValueId>,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "linear.matmul";
        if !linear::gemm_sm100::supported() {
            // A batch's rows of a 128x128-block FP8 plane quantized 1x128 as
            // the deployment says, on sm_120a's block-scaled mma.sync (W8A8).
            if let Some(block_scales) = block_scales
                && quant == (ActQuant::E4m3 { gran: 128 })
                && self.fp8_scaled_matmul(act, w, block_scales, y)?
            {
                return Ok(());
            }
            return self.matmul_a16(OP, act, w, block_scales, y);
        }
        if let Some(block_scales) = block_scales {
            return self.fp8_block_matmul(act, w, quant, block_scales, y);
        }
        let (codes, scales, _) = self.planes(w);
        if !self.scales_in_atoms(w) {
            return Err(unlaid(OP));
        }
        let act_id = act;
        let act = self.tensor(act);
        let mut out = self.tensor(y);
        let (n, k) = (out.width, act.width);
        // Its producer landed the 1x128 codes itself: no quantize launch.
        if let (Dtype::Mxfp4 | Dtype::U8, ActQuant::E4m3 { gran: 128 }) = (codes.dtype, quant)
            && let Some(planes) = self.held_e4m3(act_id, &act)
        {
            let weight = act_quant::Weight {
                codes: codes.ptr,
                scales: scales.ptr,
                n,
                k,
                elem: linear::gemm_sm100::Elem::E2m1,
                gran: 32,
                laid: true,
            };
            return act_quant::matmul_held(self.ctx(), OP, planes, act.rows, weight, &mut out, 1.0);
        }
        match (codes.dtype, quant) {
            (Dtype::Mxfp4 | Dtype::U8, ActQuant::E4m3 { gran }) => {
                let aligned16 = act.ptr.is_multiple_of(16)
                    && codes.ptr.is_multiple_of(16)
                    && scales.ptr.is_multiple_of(16)
                    && out.ptr.is_multiple_of(16);
                if act.rows > 0
                    && self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(act_id), Some(w), None],
                        vec![Some(y)],
                        vec![
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(aligned16),
                            poem_ir::BoundAttr::Str("mxfp4_e4m3".to_owned()),
                            poem_ir::BoundAttr::U32(gran),
                            poem_ir::BoundAttr::U32(32),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                act_quant::matmul(
                    self.ctx(),
                    OP,
                    act_quant::Format::E4m3 { gran },
                    act_quant::Source::rows(act, None),
                    act_quant::Weight {
                        codes: codes.ptr,
                        scales: scales.ptr,
                        n,
                        k,
                        elem: linear::gemm_sm100::Elem::E2m1,
                        gran: 32,
                        laid: true,
                    },
                    &mut out,
                    1.0,
                )
            }
            // The tcgen05 GEMM takes its alpha from the host, and an NVFP4
            // projection's (`input_scale · tensor scale`) lives on the device.
            (stored, quant) => Err(crate::kernels_cuda::Error::Backend {
                op: OP,
                detail: format!(
                    "a {stored:?} projection has no dense product against {quant:?} \
                     activations yet; MXFP4 projections take e4m3"
                ),
            }),
        }
    }

    /// A block-FP8 bank's select against the rows as they are, bf16 (W8A16),
    /// its exponents laid in atoms at load.
    #[cfg(feature = "cuda")]
    fn select_w8a16(
        &mut self,
        op: &'static str,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let (codes, scales, _) = self.planes(bank);
        if !self.scales_in_atoms(bank) {
            return Err(unlaid(op));
        }
        let Some(gran) = fp8_bank_gran(scales, self.tensor(x).width) else {
            return Err(unlaid(op));
        };
        let table = self.bank_table(bank);
        if !table.tabled() && crate::device::alloc::is_host_pointer(codes.ptr) {
            return Err(crate::kernels_cuda::Error::Backend {
                op,
                detail: "a W8A16 select reads a resident bank, and this one is seated by a \
                         streaming tier"
                    .to_string(),
            });
        }
        let routes = self.tensor(routes);
        if table.streams() {
            linear::moe::note_routes(self.ctx(), op, routes, codes.rows, table.hits)?;
        }
        linear::moe::select_fp8_w8a16(
            self.ctx(),
            op,
            self.tensor(x),
            codes.ptr,
            scales.ptr,
            codes.rows,
            gran,
            routes,
            &mut self.tensor(y),
            None,
            table,
        )
    }

    /// An activation-quantizing select where there are no tcgen05 GEMMs: the
    /// bank against the rows as they are, bf16 (W4A16 for an MXFP4 or NVFP4
    /// bank, W8A16 for a block-FP8 one).
    #[cfg(feature = "cuda")]
    fn select_a16(
        &mut self,
        op: &'static str,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let (codes, scales, _) = self.planes(bank);
        match codes.dtype {
            Dtype::Nvfp4 | Dtype::Mxfp4 | Dtype::U8 => {
                let x_id = x;
                let x = self.tensor(x);
                // A wide fire on the bank's bf16 copy (`kernel.moe.mxfp4_bf16_from`), W4A16 as below.
                if let Some(copy) = self.mxfp4_bf16_bank(bank)
                    && linear::moe::select_bf16_copy(
                        self.ctx(),
                        op,
                        x,
                        copy.ptr,
                        codes.rows,
                        None,
                        self.tensor(routes),
                        &mut self.tensor(y),
                        None,
                        linear::moe::ExpertTable::RESIDENT,
                    )?
                {
                    return Ok(());
                }
                // A wide fire on the bank's fp8b128 copy, W8A8 (`kernel.moe.mxfp4_fp8_from`).
                if let Some((fp8, atoms)) = self.mxfp4_fp8_bank(bank) {
                    let route_t = self.tensor(routes);
                    let mut out = self.tensor(y);
                    if route_t.rows * route_t.width >= self.ctx().tuning().mxfp4_fp8_from()
                        && linear::moe::fp8_select_takes(x, out.width)
                    {
                        return linear::moe::select_fp8_w8a8(
                            self.ctx(),
                            x,
                            fp8.ptr,
                            atoms.ptr,
                            codes.rows,
                            route_t,
                            &mut out,
                            linear::moe::ExpertTable::RESIDENT,
                        );
                    }
                }
                self.select_quant(x_id, bank, routes, y)
            }
            // A block-FP8 release's experts, their factors laid as ue8m0
            // exponents a weight row a 128 at load (`lay_tile_banks`), or an
            // MXFP8 bank's exponents a weight row a 32.
            Dtype::E4m3 => {
                if !self.scales_in_atoms(bank) {
                    return Err(unlaid(op));
                }
                let Some(gran) = fp8_bank_gran(scales, self.tensor(x).width) else {
                    return Err(unlaid(op));
                };
                // A batch's routes quantized as the deployment says, on the
                // FP8 MMA where there is one (W8A8), whose kernels read an
                // exponent a 128 of K: an MXFP8 bank's (one a 32) stays W8A16.
                let fan = self.tensor(routes);
                if !(gran == 128
                    && linear::moe::fp8_w8a8_capable()
                    && fan.rows * fan.width >= self.ctx().tuning().fp8a8_from
                    && linear::moe::fp8_select_takes(self.tensor(x), self.tensor(y).width))
                {
                    return self.select_w8a16(op, x, bank, routes, y);
                }
                // A bank the weight cache takes is read through its table
                // (one that streams counts its routes here).
                let table = self.bank_table(bank);
                if !table.tabled() && crate::device::alloc::is_host_pointer(codes.ptr) {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op,
                        detail: "a W8A16 select reads a resident bank, and this one is seated \
                                 by a streaming tier"
                            .to_string(),
                    });
                }
                let x_id = x;
                let routes_id = routes;
                let x = self.tensor(x);
                let routes = self.tensor(routes);
                if table.streams() {
                    linear::moe::note_routes(self.ctx(), op, routes, codes.rows, table.hits)?;
                }
                let n_w = self.tensor(y).width;
                let route_count = routes.rows * routes.width;
                let experts = codes.rows.clamp(1, linear::moe::EXPERT_CAP);
                let per = route_count.div_ceil(experts);
                let t = self.ctx().tuning();
                let ws_from = t.fp8a8_ws_from();
                let windowed = table.tabled() && table.window != (0, 0);
                let mode = if !table.streams()
                    && ws_from > 0
                    && per >= ws_from
                    && t.fp8a8_tma()
                    && n_w.is_multiple_of(256)
                    && !t.fp8a8_ws_narrow()
                {
                    Some("fp8a8_tma")
                } else if !table.streams() && !(ws_from > 0 && per >= ws_from) && t.fp8a8_wgtma {
                    Some("fp8a8_wgtma")
                } else {
                    None
                };
                if let Some(mode) = mode
                    && (!table.tabled() || windowed)
                    && self.try_linear_primitive(
                        "linear.indexed_matmul",
                        vec![Some(x_id), Some(bank), Some(routes_id)],
                        vec![Some(y)],
                        vec![
                            poem_ir::BoundAttr::Str(mode.to_owned()),
                            poem_ir::BoundAttr::U32(128),
                            poem_ir::BoundAttr::Bool(table.tabled()),
                            poem_ir::BoundAttr::Bool(windowed),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                        crate::plugins::PrimitiveMeta {
                            expert_bank: Some(bank),
                            ..Default::default()
                        },
                    )?
                {
                    return Ok(());
                }
                linear::moe::select_fp8_w8a8(
                    self.ctx(),
                    x,
                    codes.ptr,
                    scales.ptr,
                    codes.rows,
                    routes,
                    &mut self.tensor(y),
                    table,
                )
            }
            stored => Err(crate::kernels_cuda::Error::Backend {
                op,
                detail: format!(
                    "a {stored:?} bank's select against bf16 activations has no point where \
                     there are no tcgen05 GEMMs"
                ),
            }),
        }
    }

    /// An activation-quantizing projection where there are no tcgen05 GEMMs:
    /// a block-FP8 plane against the rows as they are, bf16 (W8A16), its
    /// codes widened in registers (`linear::w8a16`); a 4-bit one as its
    /// bf16-activation product reads it.
    #[cfg(feature = "cuda")]
    fn matmul_a16(
        &mut self,
        op: &'static str,
        act: ValueId,
        w: ValueId,
        block_scales: Option<ValueId>,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let Some(block_scales) = block_scales else {
            return self.row_major_matmul(&act, &w, &y);
        };
        let codes = self.tensor(w);
        let atoms = self.tensor(block_scales);
        if atoms.dtype != Dtype::U8 {
            return Err(unlaid(op));
        }
        let act_id = act;
        let act = self.tensor(act);
        let mut out = self.tensor(y);
        let aligned16 = codes.ptr.is_multiple_of(16) && act.ptr.is_multiple_of(16);
        // A batch's rows of an MXFP8 plane quantized 1x32 as the checkpoint
        // declares them, on cuBLASLt's MXFP8 GEMM where it has one (sm_120).
        if act.rows > linear::w8a16::MMA_UNTIL
            && atoms.width > 0
            && act.width == atoms.width * 32
            && linear::gemm::cublas_lt_fp8::matmul_mx(
                self.ctx(),
                op,
                act,
                codes.ptr,
                atoms.ptr,
                &mut out,
            )?
        {
            return Ok(());
        }
        // A prefill's rows W8A8 on an Ada's wide fp8 tiles, as the
        // deployment quantizes them (`kernel.gemm.fp8_wide_from`).
        let wide_from = self.ctx().tuning().gemm_fp8_wide_from();
        if wide_from > 0
            && act.rows >= wide_from
            && atoms.width > 0
            && act.width == atoms.width * 128
            && linear::moe::matmul_fp8_w8a8_wide(self.ctx(), act, codes.ptr, atoms.ptr, &mut out)?
        {
            return Ok(());
        }
        // A batch's rows on the plane's bf16 copy (`kernel.gemm.fp8_shadow`).
        if act.rows > linear::w8a16::MMA_UNTIL
            && let Some(shadow) = self.fp8_shadow(w)
        {
            linear::gemm::act_x_wt(self.ctx(), op, act, shadow, &mut out)?;
            return Ok(());
        }
        let k = act.width;
        let block = fp8_bank_gran(atoms, k).unwrap_or(0);
        // A decode's few rows over 128- or 32-wide blocks as the GEMV over bf16
        // rows (`kernel.gemm.fp8_gemv_until`), as the tcgen05 path takes them.
        if matches!(block, 32 | 128)
            && self.try_linear_primitive(
                "linear.matmul_fp8_gemv",
                vec![Some(act_id), Some(w), Some(block_scales)],
                vec![Some(y)],
                vec![
                    poem_ir::BoundAttr::U32(block),
                    poem_ir::BoundAttr::Bool(aligned16),
                ],
                crate::plugins::PrimitiveMeta::default(),
            )?
        {
            return Ok(());
        }
        if matches!(block, 32 | 128)
            && gemv_fp8::fp8_block_gemv(self.ctx(), act, codes.ptr, atoms.ptr, block, &mut out)?
        {
            return Ok(());
        }
        // A batch's rows (past the decode widths the W8A16 kernels take)
        // quantized as the deployment says, on cuBLASLt's block-scaled FP8
        // GEMM where there is an FP8 MMA (W8A8), else the mma.sync one.
        if block == 128
            && act.rows > linear::w8a16::MMA_UNTIL
            && linear::moe::fp8_w8a8_capable()
            && linear::gemm::cublas_lt_fp8::matmul(
                self.ctx(),
                op,
                act,
                codes.ptr,
                atoms.ptr,
                &mut out,
            )?
        {
            return Ok(());
        }
        if block == 128
            && linear::moe::FP8_W8A8_DENSE.contains(&act.rows)
            && linear::moe::fp8_w8a8_capable()
            && linear::moe::fp8_w8a8_takes(act, out.width)
            && linear::gemm::cublas_lt_fp8::rows_share_blocks(op, atoms.ptr, out.width, k)?
        {
            return linear::moe::matmul_fp8_w8a8(self.ctx(), act, codes.ptr, atoms.ptr, &mut out);
        }
        if matches!(block, 32 | 128)
            && act.rows > 0
            && self.try_linear_primitive(
                "linear.matmul_fp8_w8a16",
                vec![Some(act_id), Some(w), Some(block_scales)],
                vec![Some(y)],
                vec![
                    poem_ir::BoundAttr::U32(block),
                    poem_ir::BoundAttr::Bool(aligned16),
                ],
                crate::plugins::PrimitiveMeta::default(),
            )?
        {
            return Ok(());
        }
        if linear::w8a16::matmul(self.ctx(), op, act, codes.ptr, atoms.ptr, block, &mut out)? {
            return Ok(());
        }
        Err(crate::kernels_cuda::Error::Backend {
            op,
            detail: format!(
                "a block-fp8 projection of {block}-wide blocks over K {k} has no W8A16 point"
            ),
        })
    }

    /// A block-FP8 projection against e4m3 activations on one tcgen05 GEMM (W8A8):
    /// 128x128 blocks against 1x128 (V4's fp8b128) or 32x32 against 1x32 (V4.1's MXFP8).
    #[cfg(feature = "cuda")]
    fn fp8_block_matmul(
        &mut self,
        act: ValueId,
        w: ValueId,
        quant: ActQuant,
        block_scales: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "linear.matmul";
        // The tcgen05 GEMM steps K a whole 128 at a time.
        if !self.tensor(act).width.is_multiple_of(128) {
            return self.matmul_a16(OP, act, w, Some(block_scales), y);
        }
        let codes = self.tensor(w);
        let atoms = self.tensor(block_scales);
        if atoms.dtype != Dtype::U8 {
            return Err(unlaid(OP));
        }
        let act_id = act;
        let act = self.tensor(act);
        let mut out = self.tensor(y);
        let (n, k) = (out.width, act.width);
        // The atoms hold one exponent a block of K a row.
        let block = fp8_bank_gran(atoms, k).unwrap_or(0);
        if !matches!(block, 32 | 128) || quant != (ActQuant::E4m3 { gran: block }) {
            return Err(crate::kernels_cuda::Error::Backend {
                op: OP,
                detail: format!(
                    "a block-fp8 projection of {block}-wide blocks reads e4m3 activations in \
                     1x{block} blocks, not {quant:?}"
                ),
            });
        }
        let weight = act_quant::Weight {
            codes: codes.ptr,
            scales: atoms.ptr,
            n,
            k,
            elem: linear::gemm_sm100::Elem::E4m3,
            gran: block,
            laid: true,
        };
        if block == 128 {
            // A decode's few rows on the mma.sync fp8 kernel, its rows quantized
            // in the same launch, where it leads (`kernel.gemm.fp8_mma_gemv_until`,
            // up to `kernel.gemm.fp8_mma_k_until` of K, `moe::dense_fp8_shape`).
            let tuning = self.ctx().tuning();
            if act.rows <= tuning.gemm_fp8_mma_gemv_until()
                && (tuning.gemm_fp8_mma_k_until() == 0 || k <= tuning.gemm_fp8_mma_k_until())
                && let Some(shape) = linear::moe::dense_fp8_shape(act.rows, n, k)
            {
                return linear::moe::matmul_grouped_fp8_with(
                    self.ctx(),
                    act,
                    codes.ptr,
                    atoms.ptr,
                    &mut out,
                    1,
                    shape,
                );
            }
            // Else a GEMV over the activations as they are, where the profile says
            // (`kernel.gemm.fp8_gemv_until`): ahead of the tcgen05 GEMM even on held codes.
            let aligned16 = codes.ptr.is_multiple_of(16) && act.ptr.is_multiple_of(16);
            if self.try_linear_primitive(
                "linear.matmul_fp8_gemv",
                vec![Some(act_id), Some(w), Some(block_scales)],
                vec![Some(y)],
                vec![
                    poem_ir::BoundAttr::U32(128),
                    poem_ir::BoundAttr::Bool(aligned16),
                ],
                crate::plugins::PrimitiveMeta::default(),
            )? {
                return Ok(());
            }
            if gemv_fp8::fp8_block_gemv(self.ctx(), act, codes.ptr, atoms.ptr, 128, &mut out)? {
                return Ok(());
            }
            // Its producer landed the codes itself: no quantize launch.
            if let Some(planes) = self.held_e4m3(act_id, &act) {
                return act_quant::matmul_held(
                    self.ctx(),
                    OP,
                    planes,
                    act.rows,
                    weight,
                    &mut out,
                    1.0,
                );
            }
        }
        let aligned16 = act.ptr.is_multiple_of(16)
            && codes.ptr.is_multiple_of(16)
            && atoms.ptr.is_multiple_of(16)
            && out.ptr.is_multiple_of(16);
        if act.rows > 0
            && self.try_linear_primitive(
                "linear.matmul",
                vec![Some(act_id), Some(w), Some(block_scales)],
                vec![Some(y)],
                vec![
                    poem_ir::BoundAttr::Bool(false),
                    poem_ir::BoundAttr::Bool(aligned16),
                    poem_ir::BoundAttr::Str("fp8_e4m3".to_owned()),
                    poem_ir::BoundAttr::U32(block),
                    poem_ir::BoundAttr::U32(block),
                ],
                crate::plugins::PrimitiveMeta::default(),
            )?
        {
            return Ok(());
        }
        act_quant::matmul(
            self.ctx(),
            OP,
            act_quant::Format::E4m3 { gran: block },
            act_quant::Source::rows(act, None),
            weight,
            &mut out,
            1.0,
        )
    }

    fn dense_weight(&mut self, w: ValueId) -> bool {
        self.maybe_tiled_planes(w).is_none()
            && self.maybe_planes(w).is_none()
            && self.maybe_stored(w).is_none()
    }

    fn row_major_matmul(
        &mut self,
        act: &ValueId,
        w: &ValueId,
        y: &ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        if let Some((codes, ..)) = self.maybe_planes(*w) {
            per_tensor_e4m3_is_a_table("linear.matmul", codes)?;
        }
        match self.maybe_planes(*w) {
            Some((codes, scales, biases)) if codes.dtype == Dtype::Nvfp4 => {
                let ts = tensor_scales("linear.matmul", biases)?;
                if self.try_nvfp4_primitive(*act, *w, *y, codes, scales, ts, false)? {
                    return Ok(());
                }
                linear::dequant::nvfp4_matmul(
                    self.ctx(),
                    "linear.matmul",
                    self.tensor(*act),
                    codes,
                    scales,
                    ts,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            Some((codes, scales, None)) if codes.dtype == Dtype::U8 => {
                self.matmul_mxfp4(*act, *w, *y, codes, scales, false)
            }
            Some((codes, scales, biases)) => {
                let act_t = self.tensor(*act);
                let held = self.decoded_tile_holds(self.tensor(*y).width, act_t.width);
                // (the product over a decoded tile is bf16 rows')
                let held = held && act_t.dtype == Dtype::Bf16;
                let use_dense = act_t.rows >= self.ctx().tuning().qmm_gemm_from() && held;
                if self.try_row_major_affine_primitive(
                    *act, *w, *y, act_t, codes, scales, biases, use_dense, false,
                )? {
                    return Ok(());
                }
                let entry = if use_dense {
                    linear::dequant::matmul_via_dense
                } else {
                    linear::affine::matmul
                };
                let (offset, factor) = linear::affine::form_of("linear.matmul", codes)?;
                entry(
                    self.ctx(),
                    act_t,
                    codes,
                    scales,
                    offset,
                    biases,
                    factor,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            None => match self.maybe_stored(*w) {
                Some(block) => {
                    if block.dtype == Dtype::U8
                        && self.tensor(*y).rows > 0
                        && self.try_linear_primitive(
                            "linear.matmul_kquant",
                            vec![Some(*act), Some(*w)],
                            vec![Some(*y)],
                            vec![],
                            crate::plugins::PrimitiveMeta::default(),
                        )?
                    {
                        return Ok(());
                    }
                    let act_t = self.tensor(*act);
                    if block.dtype == Dtype::Ptq1_0
                        && act_t.rows >= self.ctx().tuning().qmm_gemm_from()
                        && self.decoded_tile_holds(2 * block.rows, block.width)
                    {
                        return linear::kquant::ptq1_0_via_dense(
                            self.ctx(),
                            act_t,
                            block,
                            &mut self.tensor(*y),
                        );
                    }
                    linear::kquant::matmul(self.ctx(), act_t, block, &mut self.tensor(*y))
                }
                None => linear::gemm::matmul(
                    self.ctx(),
                    self.tensor(*act),
                    self.tensor(*w),
                    &mut self.tensor(*y),
                ),
            },
        }
    }

    fn row_major_lm_head(
        &mut self,
        act: &ValueId,
        w: &ValueId,
        y: &ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        if let Some((codes, ..)) = self.maybe_planes(*w) {
            per_tensor_e4m3_is_a_table("linear.matmul", codes)?;
        }
        match self.maybe_planes(*w) {
            Some((codes, scales, biases)) if codes.dtype == Dtype::Nvfp4 => {
                let ts = tensor_scales("linear.matmul", biases)?;
                if self.try_nvfp4_primitive(*act, *w, *y, codes, scales, ts, true)? {
                    return Ok(());
                }
                linear::dequant::nvfp4_matmul(
                    self.ctx(),
                    "linear.matmul",
                    self.tensor(*act),
                    codes,
                    scales,
                    ts,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            Some((codes, scales, None)) if codes.dtype == Dtype::U8 => {
                self.matmul_mxfp4(*act, *w, *y, codes, scales, true)
            }
            Some((codes, scales, biases)) => {
                let act_t = self.tensor(*act);
                let held = self.decoded_tile_holds(self.tensor(*y).width, act_t.width);
                let use_dense = act_t.rows >= self.ctx().tuning().qmm_gemm_from() && held;
                if self.try_row_major_affine_primitive(
                    *act, *w, *y, act_t, codes, scales, biases, use_dense, true,
                )? {
                    return Ok(());
                }
                let entry = if use_dense {
                    linear::dequant::lm_head_via_dense
                } else {
                    linear::affine::lm_head
                };
                let (offset, factor) = linear::affine::form_of("linear.matmul", codes)?;
                entry(
                    self.ctx(),
                    act_t,
                    codes,
                    scales,
                    offset,
                    biases,
                    factor,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            None => match self.maybe_stored(*w) {
                Some(block) => {
                    if block.dtype == Dtype::U8
                        && self.tensor(*y).rows > 0
                        && self.try_linear_primitive(
                            "linear.matmul_kquant",
                            vec![Some(*act), Some(*w)],
                            vec![Some(*y)],
                            vec![],
                            crate::plugins::PrimitiveMeta::default(),
                        )?
                    {
                        return Ok(());
                    }
                    linear::kquant::lm_head(
                        self.ctx(),
                        self.tensor(*act),
                        block,
                        &mut self.tensor(*y),
                    )
                }
                None => linear::gemm::lm_head(
                    self.ctx(),
                    self.tensor(*act),
                    self.tensor(*w),
                    &mut self.tensor(*y),
                ),
            },
        }
    }

    /// Runs a repacked/tiled affine `u4` weight matmul when `act` and/or `y` is
    /// `F32` (e.g. timestep sinusoidal embedders in quantized DiT/video models)
    /// by casting `F32` operands through BF16 scratch around the tiled kernel.
    fn matmul_tiled_f32(
        &mut self,
        (act_id, act): (ValueId, Tensor),
        codes: Tensor,
        scales: Tensor,
        biases: Tensor,
        (y_id, y): (ValueId, &mut Tensor),
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "linear.matmul";
        if act.rows == 0 || y.rows == 0 {
            return Ok(());
        }
        // Under a recorded body's moving window `act` and `y` sit at their
        // planes' bases, the window's rows `win[1]` in, and a scratch holds
        // the launch's rows from its first (it is sized to them, and none
        // grows): the cast in reads the window's rows and lands them from
        // the scratch's first, the product runs over the scratch blind to
        // the window, and the cast out lands the window's rows. Eager (or
        // a window cut on the host) the planes are the launch's rows already.
        let into = self.floor_staged(act_id, &[act_id]);
        let back = self.floor_staged(y_id, &[]);
        let unseat = into.win != 0 || back.win != 0;
        let act_bf16 =
            if act.dtype == Dtype::Bf16 && !unseat {
                act
            } else {
                let bytes = usize::try_from(u64::from(act.rows) * u64::from(act.width) * 2)
                    .map_err(|_| crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: "f32->bf16 tiled matmul activation scratch overflow".into(),
                    })?;
                let ptr = self.ctx().scratch(OP, "linear.f32_tiled.act", bytes)? as u64;
                let dst = Tensor::new(ptr, act.rows, act.width, Dtype::Bf16);
                let into = crate::floor::Staged {
                    follows: into.follows & !crate::floor::Staged::RESULT,
                    ..into
                };
                crate::floor::dispatch_cast(self.ctx(), act, dst, into)?;
                dst
            };
        let mut y_bf16 = if y.dtype == Dtype::Bf16 && !unseat {
            *y
        } else {
            let bytes =
                usize::try_from(u64::from(y.rows) * u64::from(y.width) * 2).map_err(|_| {
                    crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: "bf16->f32 tiled matmul output scratch overflow".into(),
                    }
                })?;
            let ptr = self.ctx().scratch(OP, "linear.f32_tiled.y", bytes)? as u64;
            Tensor::new(ptr, y.rows, y.width, Dtype::Bf16)
        };
        let entry = if act_bf16.rows >= self.ctx().tuning().qmm_gemm_from() {
            linear::affine::tiled::matmul
        } else {
            linear::affine::tiled::matmul_gemv
        };
        let product = |y_bf16: &mut Tensor| {
            entry(
                self.ctx(),
                act_bf16,
                codes,
                scales,
                biases,
                y_bf16,
                GroupSeat::RESIDENT,
            )
        };
        if unseat {
            self.unseated(|| product(&mut y_bf16))?;
        } else {
            product(&mut y_bf16)?;
        }
        if y.dtype != Dtype::Bf16 || unseat {
            crate::floor::dispatch_cast(self.ctx(), y_bf16, *y, back)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_tiled_affine_primitive(
        &mut self,
        act: ValueId,
        w: ValueId,
        y: ValueId,
        act_t: Tensor,
        codes: Tensor,
        scales: Tensor,
        biases: Tensor,
        logits: bool,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let k = act_t.width;
        if scales.width == 0
            || !scales.width.is_multiple_of(2)
            || biases.width != scales.width
            || scales.rows != codes.rows
            || biases.rows != codes.rows
        {
            return Ok(false);
        }
        let groups = scales.width / 2;
        if groups == 0 || !k.is_multiple_of(groups) {
            return Ok(false);
        }
        let group = k / groups;
        self.try_linear_primitive(
            "linear.matmul_affine",
            vec![Some(act), Some(w)],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::Bool(true),
                poem_ir::BoundAttr::U32(4),
                poem_ir::BoundAttr::U32(group),
                poem_ir::BoundAttr::Str("post".to_owned()),
                poem_ir::BoundAttr::Bool(false),
                poem_ir::BoundAttr::Bool(true),
                poem_ir::BoundAttr::Bool(false),
                poem_ir::BoundAttr::Bool(logits),
            ],
            crate::plugins::PrimitiveMeta::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_row_major_affine_primitive(
        &mut self,
        act: ValueId,
        w: ValueId,
        y: ValueId,
        act_t: Tensor,
        codes: Tensor,
        scales: Tensor,
        biases: Option<Tensor>,
        use_dense: bool,
        logits: bool,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let y_t = self.tensor(y);
        let k = act_t.width;
        if y_t.rows == 0 || k == 0 || scales.width == 0 || !scales.width.is_multiple_of(2) {
            return Ok(false);
        }
        let Some(b) = biases else {
            return Ok(false);
        };
        if b.width != scales.width {
            return Ok(false);
        }
        let groups = scales.width / 2;
        if groups == 0 || !k.is_multiple_of(groups) {
            return Ok(false);
        }
        let group = k / groups;
        let bits: u32 = if codes.width == k {
            8
        } else if codes.width.saturating_mul(2) == k {
            4
        } else if codes.width.saturating_mul(4) == k {
            2
        } else {
            return Ok(false);
        };
        self.try_linear_primitive(
            "linear.matmul_affine",
            vec![Some(act), Some(w)],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::Bool(false),
                poem_ir::BoundAttr::U32(bits),
                poem_ir::BoundAttr::U32(group),
                poem_ir::BoundAttr::Str("post".to_owned()),
                poem_ir::BoundAttr::Bool(false),
                poem_ir::BoundAttr::Bool(true),
                poem_ir::BoundAttr::Bool(use_dense),
                poem_ir::BoundAttr::Bool(logits),
            ],
            crate::plugins::PrimitiveMeta::default(),
        )
    }

    /// The dense product over a plane of MXFP4 codes under e8m0 exponents.
    fn matmul_mxfp4(
        &mut self,
        act: ValueId,
        w: ValueId,
        y: ValueId,
        codes: Tensor,
        scales: Tensor,
        logits: bool,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "linear.matmul";
        let act_t = self.tensor(act);
        let mut y_t = self.tensor(y);
        let count = u64::from(y_t.width) * u64::from(act_t.width);
        let bytes = |plane: Tensor| u64::from(plane.rows) * u64::from(plane.width);
        if y_t.rows > 0
            && bytes(codes) == count / 2
            && bytes(scales) == count / 32
            && self.try_linear_primitive(
                "linear.matmul_mxfp4",
                vec![Some(act), Some(w)],
                vec![Some(y)],
                vec![poem_ir::BoundAttr::Bool(logits)],
                crate::plugins::PrimitiveMeta::default(),
            )?
        {
            return Ok(());
        }
        linear::dequant::mxfp4_matmul(self.ctx(), OP, act_t, codes, scales, &mut y_t)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_nvfp4_primitive(
        &mut self,
        act: ValueId,
        w: ValueId,
        y: ValueId,
        codes: Tensor,
        scales: Tensor,
        tensor_scales: Tensor,
        logits: bool,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let act_t = self.tensor(act);
        let y_t = self.tensor(y);
        let (n, k) = (y_t.width, act_t.width);
        if y_t.rows == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) {
            return Ok(false);
        }
        let fold_w = |p: Tensor| {
            if p.rows == n && n > 1 {
                u64::from(p.rows) * u64::from(p.width)
            } else {
                u64::from(p.width)
            }
        };
        if fold_w(codes) != u64::from(n) * u64::from(k / 2)
            || fold_w(scales) != u64::from(n) * u64::from(k / 16)
            || fold_w(tensor_scales) != u64::from(n) * 4
            || scales.rows != codes.rows
            || tensor_scales.rows != codes.rows
        {
            return Ok(false);
        }
        self.try_linear_primitive(
            "linear.matmul_nvfp4",
            vec![Some(act), Some(w)],
            vec![Some(y)],
            vec![poem_ir::BoundAttr::Bool(logits)],
            crate::plugins::PrimitiveMeta::default(),
        )
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_mxfp4_select_primitive(
        &mut self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        bias: Option<ValueId>,
        y: ValueId,
        codes: Tensor,
        scales: Tensor,
        table: linear::moe::ExpertTable,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let x_t = self.tensor(x);
        let routes_t = self.tensor(routes);
        let y_t = self.tensor(y);
        let Ok(fan) = linear::moe::selected("linear.indexed_matmul", x_t, routes_t, &y_t) else {
            return Ok(false);
        };
        if fan.route_count == 0 || codes.dtype != Dtype::U8 || scales.dtype != Dtype::U8 {
            return Ok(false);
        }
        if linear::moe::mxfp4_mma_worth(
            self.ctx(),
            x_t,
            &y_t,
            GroupSeat::RESIDENT,
            &fan,
            codes.rows,
            table,
        ) {
            return Ok(false);
        }
        if !table.tabled()
            && linear::moe::tc5_worth(
                self.ctx(),
                x_t,
                (Dtype::Bf16, codes.rows),
                &y_t,
                linear::moe::ExpertTable::RESIDENT,
                routes_t.rows,
                fan.route_count,
            )
        {
            return Ok(false);
        }
        let experts = codes.rows.clamp(1, linear::moe::EXPERT_CAP);
        let tuning = self.ctx().tuning();
        if tuning.mxfp4_grouped()
            && fan.route_count > tuning.mxfp4_grouped_reuse().saturating_mul(experts)
        {
            return Ok(false);
        }
        self.try_linear_primitive(
            "linear.moe_select_quant",
            vec![Some(x), Some(bank), Some(routes), bias],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::Str("mxfp4".to_owned()),
                poem_ir::BoundAttr::U32(0),
                poem_ir::BoundAttr::U32(0),
                poem_ir::BoundAttr::Bool(table.streams()),
            ],
            crate::plugins::PrimitiveMeta {
                expert_bank: Some(bank),
                ..Default::default()
            },
        )
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_nvfp4_select_primitive(
        &mut self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
        codes: Tensor,
        scales: Tensor,
        tensor_scales: Tensor,
        table: linear::moe::ExpertTable,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let x_t = self.tensor(x);
        let routes_t = self.tensor(routes);
        let y_t = self.tensor(y);
        let Ok(fan) = linear::moe::selected("linear.indexed_matmul", x_t, routes_t, &y_t) else {
            return Ok(false);
        };
        if fan.route_count == 0
            || linear::dequant::planes(
                "linear.indexed_matmul",
                codes,
                scales,
                tensor_scales,
                y_t.width,
                x_t.width,
            )
            .is_err()
        {
            return Ok(false);
        }
        if linear::moe::nvfp4_mma_worth(self.ctx(), x_t, &y_t, table, &fan) {
            return Ok(false);
        }
        if !table.tabled()
            && x_t.width.is_multiple_of(64)
            && linear::moe::tc5_worth(
                self.ctx(),
                x_t,
                (Dtype::Bf16, codes.rows),
                &y_t,
                linear::moe::ExpertTable::RESIDENT,
                routes_t.rows,
                fan.route_count,
            )
        {
            return Ok(false);
        }
        let experts = codes.rows.clamp(1, linear::moe::EXPERT_CAP);
        let tuning = self.ctx().tuning();
        if x_t.dtype == Dtype::Bf16
            && x_t.width.is_multiple_of(128)
            && tuning.mxfp4_grouped()
            && fan.route_count > tuning.mxfp4_grouped_reuse().saturating_mul(experts)
        {
            return Ok(false);
        }
        self.try_linear_primitive(
            "linear.moe_select_quant",
            vec![Some(x), Some(bank), Some(routes), None],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::Str("nvfp4".to_owned()),
                poem_ir::BoundAttr::U32(0),
                poem_ir::BoundAttr::U32(0),
                poem_ir::BoundAttr::Bool(table.streams()),
            ],
            crate::plugins::PrimitiveMeta {
                expert_bank: Some(bank),
                ..Default::default()
            },
        )
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn try_mlxu4_select_primitive(
        &mut self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
        codes: Tensor,
        scales: Tensor,
        biases: Tensor,
        table: linear::moe::ExpertTable,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let x_t = self.tensor(x);
        let routes_t = self.tensor(routes);
        let y_t = self.tensor(y);
        let Ok(fan) = linear::moe::selected("linear.indexed_matmul", x_t, routes_t, &y_t) else {
            return Ok(false);
        };
        if fan.route_count == 0
            || codes.dtype != Dtype::U8
            || scales.dtype != Dtype::U8
            || biases.dtype != Dtype::U8
        {
            return Ok(false);
        }
        if !table.tabled()
            && linear::moe::affine_u4_group(x_t, codes, scales, y_t.width).is_some()
            && linear::moe::tc5_worth(
                self.ctx(),
                x_t,
                (Dtype::Bf16, codes.rows),
                &y_t,
                linear::moe::ExpertTable::RESIDENT,
                routes_t.rows,
                fan.route_count,
            )
        {
            return Ok(false);
        }
        let experts = codes.rows.clamp(1, linear::moe::EXPERT_CAP);
        let tuning = self.ctx().tuning();
        if tuning.affine_grouped()
            && fan.route_count > tuning.affine_grouped_reuse().saturating_mul(experts)
        {
            return Ok(false);
        }
        let elems = u64::from(x_t.width) * u64::from(y_t.width);
        let code_bits = u64::from(codes.width) * 8;
        let bits: u32 = if code_bits == elems * 8 {
            8
        } else if code_bits == elems * 4 {
            4
        } else if code_bits == elems * 2 {
            2
        } else {
            return Ok(false);
        };
        let factor_bytes = u64::from(scales.width);
        let denom = 2 * u64::from(y_t.width);
        if denom == 0 || factor_bytes == 0 || !factor_bytes.is_multiple_of(denom) {
            return Ok(false);
        }
        let groups_per_row = factor_bytes / denom;
        if groups_per_row == 0 || !u64::from(x_t.width).is_multiple_of(groups_per_row) {
            return Ok(false);
        }
        let group = u32::try_from(u64::from(x_t.width) / groups_per_row).unwrap_or(0);
        if !matches!(group, 32 | 64 | 128) || !group.is_multiple_of(32 / bits) {
            return Ok(false);
        }
        self.try_linear_primitive(
            "linear.moe_select_quant",
            vec![Some(x), Some(bank), Some(routes), None],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::Str("mlxu4".to_owned()),
                poem_ir::BoundAttr::U32(bits),
                poem_ir::BoundAttr::U32(group),
                poem_ir::BoundAttr::Bool(table.streams()),
            ],
            crate::plugins::PrimitiveMeta {
                expert_bank: Some(bank),
                ..Default::default()
            },
        )
    }
}

/// The K one scale of a block-FP8 plane covers, read off its laid atoms (one
/// a block of K a row, the last what is left of it): 128 or 32.
#[cfg(feature = "cuda")]
fn fp8_bank_gran(atoms: Tensor, k: u32) -> Option<u32> {
    [128, 32]
        .into_iter()
        .find(|&gran| atoms.width > 0 && k.div_ceil(gran) == atoms.width)
}

/// A per-tensor e4m3 plane is a gathered table's, which no product reads.
fn per_tensor_e4m3_is_a_table(
    op: &'static str,
    codes: Tensor,
) -> Result<(), crate::kernels_cuda::Error> {
    if codes.dtype == Dtype::E4m3tensor {
        return Err(crate::kernels_cuda::Error::Backend {
            op,
            detail: "a per-tensor e4m3 plane is read by the n-gram gather alone; no cuda \
                     product multiplies one"
                .to_string(),
        });
    }
    Ok(())
}

/// An nvfp4 bank's tensor scales, which its planes carry where an affine
/// bank's zero points ride.
pub(crate) fn tensor_scales(
    op: &'static str,
    planes: Option<Tensor>,
) -> Result<Tensor, crate::kernels_cuda::Error> {
    planes.ok_or_else(|| crate::kernels_cuda::Error::Backend {
        op,
        detail: "an nvfp4 bank is bound without its tensor scales".to_string(),
    })
}

/// A low-precision product runs on the tcgen05 GEMMs; on CUDA without them
/// it reads bf16 activations (`select_a16`, `matmul_a16`), and a build with
/// no CUDA has neither.
#[cfg(not(feature = "cuda"))]
fn lowp(op: &'static str) -> Result<(), crate::kernels_cuda::Error> {
    Err(crate::kernels_cuda::Error::Backend {
        op,
        detail: "a product that quantizes its activations runs on the tcgen05 GEMMs \
                 (sm_100a, sm_101a, sm_103a or sm_110a, NVRTC 12.9 or newer), which this \
                 device or NVRTC lacks; serve the deployment that reads bf16 activations \
                 instead"
            .to_string(),
    })
}

/// A low-precision bank whose scales the load could not lay into atoms.
#[cfg(feature = "cuda")]
fn unlaid(op: &'static str) -> crate::kernels_cuda::Error {
    crate::kernels_cuda::Error::Backend {
        op,
        detail: "a low-precision bank's scales are laid into tcgen05 atoms at load, which \
                 takes a resident bank of whole 128-row blocks whose rows hold whole fours \
                 of scales; this one is not"
            .to_string(),
    }
}

/// An NVFP4 bank's per-expert product scales, one a stream.
#[cfg(feature = "cuda")]
const EXPERT_ALPHA: &str = "linear.act_quant.expert_alpha";
/// A W4A8 select's activations read back to bf16, for the register-dequant
/// kernel.
#[cfg(feature = "cuda")]
const READ_BACK: &str = "linear.act_quant.read_back";

impl Run<'_> {
    /// A host-resident bank's experts this fire routes to, copied into the
    /// staging the load laid for them (`experts::staging`), and the routes
    /// renumbered to their places there; `None` for a bank on the device,
    /// or routes that name no expert. The routes are read back to the host,
    /// so a load that stages records no body (`Run::capturable`).
    #[allow(clippy::type_complexity)]
    fn staged_experts(
        &self,
        codes: Tensor,
        scales: Tensor,
        biases: Option<Tensor>,
        routes: Tensor,
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>, Tensor)>, crate::kernels_cuda::Error> {
        const OP: &str = "linear.indexed_matmul";
        if routes.rows == 0 || !crate::device::alloc::is_host_pointer(codes.ptr) {
            return Ok(None);
        }
        let refused = |detail: String| crate::kernels_cuda::Error::Backend { op: OP, detail };
        let Some(staged) = self.expert_staging() else {
            return Err(refused(
                "a select reads a routed bank on the host that no table of the weight cache \
                 reads, and the load laid no staging for its experts"
                    .to_string(),
            ));
        };
        // A select on a side stream may overlap one on another: each stream
        // stages into its own lane.
        let Some(lane) = staged.lane(self.stream_index()) else {
            return Err(refused(format!(
                "a select of a host-resident bank runs on stream {}, which the load laid no \
                 staging lane for",
                self.stream_index()
            )));
        };
        let stream = self.ctx().stream();
        if crate::device::alloc::is_capturing(stream) {
            return Err(refused(
                "a host-resident bank's experts are staged by the fire's routes, read back to \
                 the host, which no capture records"
                    .to_string(),
            ));
        }
        let copy = |dst: u64, src: u64, bytes: usize| {
            crate::device::copy_any(stream, dst, src, bytes)
                .map_err(|fault| refused(fault.to_string()))
        };
        let count = routes.rows as usize * routes.width as usize;
        let mut picked = vec![0i32; count];
        copy(picked.as_mut_ptr() as u64, routes.ptr, count * 4)?;
        // A pad row's routes are whatever its rows last held: an id past
        // the bank names no expert, and the select reads none for it.
        let experts = codes.rows as i32;
        let named = |e: i32| (0..experts).contains(&e);
        let mut unique = engine::chunk::routed_experts(&picked, codes.rows);
        // A size-only walk reads no routes: it stages the most experts the
        // fire can route to, so its select asks the scratch a fire's can.
        if crate::sizing::active() {
            let most = (codes.rows as usize).min(count);
            unique = (0..most as i32).collect();
        }
        if unique.is_empty() {
            return Ok(None);
        }
        let over = |what: &str, need: u64, run: u64| {
            refused(format!(
                "a fire of {} rows, {} routes a row, stages {need} bytes of {what} ({} of a \
                 bank's {} experts), past the {run} the load laid for fires of up to {} rows",
                routes.rows,
                routes.width,
                unique.len(),
                codes.rows,
                staged.rows,
            ))
        };
        let stage =
            |plane: Tensor, (at, run): (u64, u64)| -> Result<Tensor, crate::kernels_cuda::Error> {
                let width = u64::from(plane.width);
                let need = unique.len() as u64 * width;
                if need > run {
                    return Err(over("an expert plane", need, run));
                }
                for (slot, expert) in unique.iter().enumerate() {
                    copy(
                        at + slot as u64 * width,
                        plane.ptr + u64::from(*expert as u32) * width,
                        plane.width as usize,
                    )?;
                }
                Ok(Tensor::new(
                    at,
                    unique.len() as u32,
                    plane.width,
                    plane.dtype,
                ))
            };
        let staged_codes = stage(codes, lane[0])?;
        let staged_scales = stage(scales, lane[1])?;
        let staged_biases = match biases {
            Some(biases) => Some(stage(biases, lane[2])?),
            None => None,
        };
        let slot_of = |expert: i32| unique.binary_search(&expert).map_or(-1, |at| at as i32);
        let remapped: Vec<i32> = picked
            .iter()
            .map(|e| if named(*e) { slot_of(*e) } else { -1 })
            .collect();
        let (routes_at, routes_run) = lane[3];
        if (count * 4) as u64 > routes_run {
            return Err(over("routes", (count * 4) as u64, routes_run));
        }
        copy(routes_at, remapped.as_ptr() as u64, count * 4)?;
        Ok(Some((
            staged_codes,
            staged_scales,
            staged_biases,
            Tensor::new(routes_at, routes.rows, routes.width, routes.dtype),
        )))
    }
}

/// The bf16 of a plane requantized to fp8b128 at load, for a fire too wide
/// for the fp8 kernel; one a stream.
#[cfg(feature = "cuda")]
const FP8_PLANE_BF16: &str = "linear.matmul_grouped.fp8_plane_bf16";
