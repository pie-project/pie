use kernels_cuda::Tensor;
use kernels_cuda::linear;
#[cfg(feature = "cuda")]
use kernels_cuda::linear::act_quant;
use kernels_cuda::linear::affine::OffsetKind;
#[cfg(feature = "cuda")]
use kernels_cuda::linear::gemv_fp8;
use kernels_cuda::linear::moe::GroupSeat;
use poem_exec::{DispatchLinear, KernelError};
use poem_ir::{ActQuant, Dtype, Fused, Linear, Operands, ValueId};

use crate::run::Run;

impl DispatchLinear for Run<'_> {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        self.linear(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    pub(super) fn fused_linear(&mut self, op: &Fused) -> Result<(), kernels_cuda::Error> {
        match op {
            Fused::MoeSelectGlu { select, glu } => {
                #[cfg(feature = "cuda")]
                if self.select_glu(select, glu)? {
                    return Ok(());
                }
                self.linear(select)?;
                self.linear(glu)
            }
            Fused::MoeExperts {
                select,
                glu,
                down,
                norm,
                sum,
                gate_add,
            } => {
                #[cfg(feature = "cuda")]
                if self.moe_experts(select, glu, down, norm.as_deref(), sum, gate_add.as_deref())? {
                    return Ok(());
                }
                // Apart: the gate-up select and its GLU as their own fusion, keeping route
                // order for the down select; the GLU lands its rows e4m3-read-back where the
                // down select reads them so.
                #[cfg(feature = "cuda")]
                {
                    let pair = Fused::MoeSelectGlu {
                        select: select.clone(),
                        glu: glu.clone(),
                    };
                    let shares = matches!(
                        (routes_of(select), routes_of(down)),
                        (Some(a), Some(b)) if a == b
                    );
                    let read_back = match (&**glu, &**down) {
                        (
                            Linear::Glu {
                                y: rows,
                                packed: Some(_),
                                gate: None,
                                weights: Some(_),
                                limit: Some(_),
                                act: poem_ir::GluAct::Swiglu,
                                ..
                            },
                            Linear::MoeSelect {
                                x,
                                quant: Some(ActQuant::E4m3 { gran: 128 }),
                                bias: None,
                                quantized: true,
                                ..
                            },
                        ) if x == rows => Some(*rows),
                        _ => None,
                    };
                    let apart = |me: &mut Self| -> Result<(), kernels_cuda::Error> {
                        if shares {
                            linear::moe::keeping_order(|| me.fused_linear(&pair))?;
                        } else {
                            me.fused_linear(&pair)?;
                        }
                        me.linear(down)
                    };
                    match read_back {
                        Some(rows) => self.reading_back(rows, apart)?,
                        None => apart(self)?,
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    self.fused_linear(&Fused::MoeSelectGlu {
                        select: select.clone(),
                        glu: glu.clone(),
                    })?;
                    self.linear(down)?;
                }
                if let Some(norm) = norm {
                    self.elemwise(norm)?;
                }
                self.linear(sum)?;
                match gate_add {
                    Some(gate_add) => self.linear(gate_add),
                    None => Ok(()),
                }
            }
            Fused::MoeMega {
                select,
                glu,
                down,
                sum,
                gate_add,
            } => {
                #[cfg(feature = "cuda")]
                if self.moe_mega(select, glu, down, sum)? {
                    return match gate_add {
                        Some(gate_add) => self.linear(gate_add),
                        None => Ok(()),
                    };
                }
                // Declined: dense banks under the weights first run their four
                // legs apart, as no other fusion forms them; any other form is the
                // grouped experts' (`MoeExperts`, its gate-add the one the chain
                // carried), whose own fallback runs it apart.
                if matches!(**select, Linear::MoeSelect { quant: None, .. })
                    && matches!(
                        **glu,
                        Linear::Glu {
                            weights: Some(_),
                            ..
                        }
                    )
                {
                    for leg in [select, glu, down, sum] {
                        self.linear(leg)?;
                    }
                    return match gate_add {
                        Some(gate_add) => self.linear(gate_add),
                        None => Ok(()),
                    };
                }
                self.fused_linear(&Fused::MoeExperts {
                    select: select.clone(),
                    glu: glu.clone(),
                    down: down.clone(),
                    norm: None,
                    sum: sum.clone(),
                    gate_add: gate_add.clone(),
                })
            }
            // Not in `FUSIONS`, so never formed here; whole, it is its three
            // primitives.
            Fused::MatmulSwigluMatmul {
                act,
                gate_up,
                down,
                intermediate,
                packed,
                h,
                y,
            } => {
                self.linear(&Linear::Matmul {
                    act: *act,
                    w: *gate_up,
                    y: *packed,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                })?;
                self.linear(&Linear::Glu {
                    packed: Some(*packed),
                    intermediate: *intermediate,
                    y: *h,
                    gate: None,
                    weights: None,
                    limit: None,
                    act: poem_ir::GluAct::Swiglu,
                    up: None,
                })?;
                self.linear(&Linear::Matmul {
                    act: *h,
                    w: *down,
                    y: *y,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                })
            }
            Fused::MatmulMoeRoute {
                act,
                w,
                bias,
                scale,
                hint,
                experts,
                top_k,
                score,
                logits,
                routes,
                weights,
            } => {
                // One launch lands the routes and weights from the product's
                // sums, the logits never written; where it declines (not a
                // tcgen05 chip, a router past what it stages), the two run
                // apart over the logits.
                if self.tensor(*act).dtype == Dtype::Bf16 && self.dense_weight(*w) {
                    let gate = match *score {
                        poem_ir::RouteScore::Softmax => Some(linear::moe::GateScore::Softmax {
                            gain: scale.map(|s| self.tensor(s)),
                        }),
                        poem_ir::RouteScore::Sigmoid {
                            renormalize,
                            scaling,
                        } => Some(linear::moe::GateScore::Sigmoid {
                            bias: bias.map(|b| self.tensor(b)),
                            renormalize,
                            scaling,
                        }),
                        poem_ir::RouteScore::SqrtSoftplus {
                            renormalize,
                            scaling,
                        } => bias.map(|b| linear::moe::GateScore::SqrtSoftplus {
                            bias: self.tensor(b),
                            renormalize,
                            scaling,
                        }),
                        _ => None,
                    };
                    if let Some(score) = gate
                        && linear::moe::gate(
                            self.ctx(),
                            self.tensor(*act),
                            self.tensor(*w),
                            linear::moe::Gate {
                                experts: *experts,
                                top_k: *top_k,
                                logits: self.tensor(*logits).dtype,
                                score,
                            },
                            &mut self.tensor(*routes),
                            &mut self.tensor(*weights),
                        )?
                    {
                        return Ok(());
                    }
                }
                self.linear(&Linear::Matmul {
                    act: *act,
                    w: *w,
                    y: *logits,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                })?;
                self.linear(&Linear::MoeRoute {
                    ids: None,
                    table: None,
                    logits: *logits,
                    bias: *bias,
                    scale: *scale,
                    hint: *hint,
                    experts: *experts,
                    top_k: *top_k,
                    score: *score,
                    routes: *routes,
                    weights: *weights,
                })
            }
            Fused::MatmulSplitRows {
                act,
                w,
                width,
                y,
                left,
                right,
            } => {
                // Each half from its own slice of the weight rows, so the
                // packed rows are never written and cut; a short fire, or a
                // chip that keeps the old forms, runs the pair.
                let a = self.tensor(*act);
                if self.ctx().tuning().rows_vec()
                    && a.dtype == Dtype::Bf16
                    && a.rows >= self.ctx().tuning().gemm_split_rows_from()
                    && self.dense_weight(*w)
                {
                    let weight = self.tensor(*w);
                    let (l, r) = (self.tensor(*left), self.tensor(*right));
                    if weight.dtype == Dtype::Bf16 && weight.rows == l.width + r.width {
                        let cut = u64::from(*width) * u64::from(weight.width) * 2;
                        let top = Tensor::new(weight.ptr, *width, weight.width, weight.dtype);
                        let bottom = Tensor::new(
                            weight.ptr + cut,
                            weight.rows - *width,
                            weight.width,
                            weight.dtype,
                        );
                        linear::gemm::matmul(self.ctx(), a, top, &mut self.tensor(*left))?;
                        return linear::gemm::matmul(
                            self.ctx(),
                            a,
                            bottom,
                            &mut self.tensor(*right),
                        );
                    }
                }
                self.linear(&Linear::Matmul {
                    act: *act,
                    w: *w,
                    y: *y,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                })?;
                kernels_cuda::gather::split_rows(
                    self.ctx(),
                    self.tensor(*y),
                    *width,
                    &mut self.tensor(*left),
                    &mut self.tensor(*right),
                )
            }
            Fused::Anchored {
                act,
                w,
                ins,
                key,
                outs,
                cache,
                ..
            } => self.anchored(*act, *w, ins, *key, outs, *cache),
            Fused::Epilogue {
                y,
                ins,
                key,
                outs,
                cache,
            } => self.epilogue(*y, ins, *key, outs, *cache),
            _ => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
        }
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
    ) -> Result<(), kernels_cuda::Error> {
        const OP: &str = "fused.anchored";
        let broken = |detail: String| kernels_cuda::Error::Backend { op: OP, detail };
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

    /// A `fused.epilogue`: an anchored region's epilogue over the product
    /// `y` its own op landed, on the row skeleton.
    pub(super) fn epilogue(
        &mut self,
        y: ValueId,
        ins: &[ValueId],
        key: u64,
        outs: &[ValueId],
        cache: Option<ValueId>,
    ) -> Result<(), kernels_cuda::Error> {
        const OP: &str = "fused.epilogue";
        let broken = |detail: String| kernels_cuda::Error::Backend { op: OP, detail };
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
        kernels_cuda::Error,
    > {
        const OP: &str = "fused.anchored";
        let broken = |detail: String| kernels_cuda::Error::Backend { op: OP, detail };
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
                    let native = kernels_cuda::attn::kv::native_bf16(pool)
                        || kernels_cuda::attn::kv::native_e4m3(pool);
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

    pub(super) fn linear(&mut self, op: &Linear) -> Result<(), kernels_cuda::Error> {
        match op {
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } if self.tensor(*act).dtype == Dtype::F32 => {
                let weight = self.dense_or_decoded(
                    "linear.matmul",
                    *w,
                    self.tensor(*y).width,
                    self.tensor(*act).width,
                )?;
                linear::lane_gemm::act_x_wt(
                    self.ctx(),
                    "linear.matmul",
                    self.tensor(*act),
                    weight,
                    &mut self.tensor(*y),
                )
            }
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } if self.tensor(*y).dtype == Dtype::F32 => linear::gemm::matmul_f32(
                self.ctx(),
                self.tensor(*act),
                self.tensor(*w),
                &mut self.tensor(*y),
            ),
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
            } => match self.maybe_tiled_planes(*w) {
                Some((codes, scales, biases)) => {
                    let act = self.tensor(*act);
                    let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from() {
                        linear::affine::tiled::matmul
                    } else {
                        linear::affine::tiled::matmul_gemv
                    };
                    entry(
                        self.ctx(),
                        act,
                        codes,
                        scales,
                        biases,
                        &mut self.tensor(*y),
                        GroupSeat::RESIDENT,
                    )
                }
                None => self.row_major_matmul(act, w, y),
            },
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: true,
                ..
            } => match self.maybe_tiled_planes(*w) {
                Some((codes, scales, biases)) => {
                    let act = self.tensor(*act);
                    let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from() {
                        linear::affine::tiled::lm_head
                    } else {
                        linear::affine::tiled::lm_head_gemv
                    };
                    entry(
                        self.ctx(),
                        act,
                        codes,
                        scales,
                        biases,
                        &mut self.tensor(*y),
                        GroupSeat::RESIDENT,
                    )
                }
                None => self.row_major_lm_head(act, w, y),
            },
            // The forms no builder makes.
            Linear::Matmul { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::swiglu(
                    self.ctx(),
                    self.tensor(*packed),
                    *intermediate,
                    fan,
                    &mut self.tensor(*y),
                )
            }
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                limit: Some(limit),
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::swiglu_clamp(
                    self.ctx(),
                    self.tensor(*packed),
                    *intermediate,
                    fan,
                    *limit,
                    &mut self.tensor(*y),
                )
            }
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                limit: Some(limit),
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::swiglu_clamp_alpha(
                    self.ctx(),
                    self.tensor(*packed),
                    *intermediate,
                    fan,
                    *limit,
                    *alpha,
                    &mut self.tensor(*y),
                )
            }
            Linear::Glu {
                gate: Some(gate),
                up: Some(up),
                weights: Some(weights),
                limit: Some(limit),
                y,
                packed: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::swiglu_clamp_split_routed(
                    self.ctx(),
                    self.tensor(*gate),
                    self.tensor(*up),
                    self.tensor(*weights),
                    fan,
                    *limit,
                    &mut self.tensor(*y),
                )
            }
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                weights: Some(weights),
                limit: Some(limit),
                y,
                gate: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => {
                let fan = self.plane_fan(*y);
                // Read back through e4m3 here, for the W4A8 select that
                // would read it back.
                #[cfg(feature = "cuda")]
                if self.lands_read_back(*y)
                    && linear::glu::swiglu_clamp_routed_e4m3(
                        self.ctx(),
                        self.tensor(*packed),
                        *intermediate,
                        self.tensor(*weights),
                        fan,
                        *limit,
                        &mut self.tensor(*y),
                    )?
                {
                    return Ok(());
                }
                linear::glu::swiglu_clamp_routed(
                    self.ctx(),
                    self.tensor(*packed),
                    *intermediate,
                    self.tensor(*weights),
                    fan,
                    *limit,
                    &mut self.tensor(*y),
                )
            }
            Linear::MoeCombine {
                routed,
                shared: Some(shared),
                y,
                weights: None,
                ..
            } => linear::moe::sum_add(
                self.ctx(),
                self.tensor(*routed),
                self.tensor(*shared),
                &mut self.tensor(*y),
            ),
            // Legs the pack left apart: an unclamped unit clamps at infinity,
            // which keeps every finite value.
            Linear::Glu {
                gate: Some(gate),
                up: Some(up),
                limit,
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::swiglu_clamp_split(
                    self.ctx(),
                    self.tensor(*gate),
                    self.tensor(*up),
                    fan,
                    limit.unwrap_or(f32::INFINITY),
                    &mut self.tensor(*y),
                )
            }
            // MiniMax's unit, its legs apart.
            Linear::Glu {
                gate: Some(gate),
                up: Some(up),
                limit,
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::swiglu_clamp_alpha_split(
                    self.ctx(),
                    self.tensor(*gate),
                    self.tensor(*up),
                    fan,
                    limit.unwrap_or(f32::INFINITY),
                    *alpha,
                    &mut self.tensor(*y),
                )
            }
            Linear::Glu {
                gate: Some(gate),
                up: Some(up),
                y,
                packed: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::geglu_tanh(
                    self.ctx(),
                    self.tensor(*gate),
                    self.tensor(*up),
                    fan,
                    &mut self.tensor(*y),
                )
            }
            Linear::GeluTanh { x, y } => {
                let fan = self.plane_fan(*y);
                linear::glu::gelu_tanh(self.ctx(), self.tensor(*x), fan, &mut self.tensor(*y))
            }
            Linear::Relu2 { x, y } => {
                let fan = self.plane_fan(*y);
                linear::glu::relu2(self.ctx(), self.tensor(*x), fan, &mut self.tensor(*y))
            }
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::geglu_tanh_packed(
                    self.ctx(),
                    self.tensor(*packed),
                    *intermediate,
                    fan,
                    &mut self.tensor(*y),
                )
            }
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => {
                let fan = self.plane_fan(*y);
                linear::glu::situ(
                    self.ctx(),
                    self.tensor(*packed),
                    *intermediate,
                    fan,
                    *beta,
                    *up_cap,
                    &mut self.tensor(*y),
                )
            }
            // The forms no builder makes.
            Linear::Glu { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::MoeRoute {
                logits,
                experts,
                top_k,
                routes,
                weights,
                scale: None,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => linear::moe::topk_softmax(
                self.ctx(),
                self.tensor(*logits),
                *experts,
                *top_k,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            Linear::MoeRoute {
                logits,
                scale: Some(scale),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => linear::moe::topk_softmax_scaled(
                self.ctx(),
                self.tensor(*logits),
                self.tensor(*scale),
                *experts,
                *top_k,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            Linear::MoeRoute {
                logits,
                bias,
                experts,
                top_k,
                routes,
                weights,
                hint: _,
                score:
                    poem_ir::RouteScore::Sigmoid {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => linear::moe::topk_sigmoid(
                self.ctx(),
                self.tensor(*logits),
                bias.map(|bias| self.tensor(bias)),
                *experts,
                *top_k,
                *renormalize,
                *scaling,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            Linear::MoeRoute {
                logits,
                bias,
                scale,
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::SigmoidSink { sink, scaling, .. },
                ..
            } => linear::moe::topk_sigmoid_sink(
                self.ctx(),
                self.tensor(*logits),
                bias.map(|bias| self.tensor(bias)),
                scale.map(|scale| self.tensor(scale)),
                *experts,
                *top_k,
                *sink,
                *scaling,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => kernels_cuda::elemwise::posenc::rel_bias(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*w),
                *heads,
                *d_rel,
                *extent,
                &mut self.tensor(*y),
            ),
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::Predict,
                ..
            } => linear::moe::topk_sqrt_softplus(
                self.ctx(),
                self.tensor(*logits),
                self.tensor(*bias),
                *experts,
                *top_k,
                false,
                1.0,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                hint: _,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::SqrtSoftplus {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => linear::moe::topk_sqrt_softplus(
                self.ctx(),
                self.tensor(*logits),
                self.tensor(*bias),
                *experts,
                *top_k,
                *renormalize,
                *scaling,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            Linear::MoeRoute {
                ids: Some(ids),
                table: Some(tid2eid),
                logits,
                experts: _,
                top_k,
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
            } => linear::moe::hash_route(
                self.ctx(),
                self.tensor(*ids),
                self.tensor(*tid2eid),
                self.tensor(*logits),
                *vocab,
                *top_k,
                *renormalize,
                *scaling,
                &mut self.tensor(*routes),
                &mut self.tensor(*weights),
            ),
            // The forms no builder makes.
            Linear::MoeRoute { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::GroupRoutes { groups, routes } => {
                linear::moe::group_routes(self.ctx(), *groups, &mut self.tensor(*routes))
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
                    let (x, mut out) = (self.tensor(*x), self.tensor(*y));
                    if out.rows <= linear::moe::GROUPED_FP8_ROWS {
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
                    return Err(kernels_cuda::Error::Backend {
                        op: OP,
                        detail: "a quantized o-projection plane is not yet read grouped on the \
                                 CUDA arm"
                            .to_string(),
                    });
                }
                let x = self.tensor(*x);
                let y = self.tensor(*y);
                let groups_nz = *groups;
                if groups_nz == 0
                    || !x.width.is_multiple_of(groups_nz)
                    || !y.width.is_multiple_of(groups_nz)
                {
                    return Err(kernels_cuda::Error::Backend {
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
                let x =
                    kernels_cuda::tensor::Tensor::new(x.ptr, rows, x.width / groups_nz, x.dtype);
                let mut y =
                    kernels_cuda::tensor::Tensor::new(y.ptr, rows, y.width / groups_nz, y.dtype);
                let (bank, experts) = bank_of(self)?;
                // One "expert" a group: the plane viewed `[groups, n * k]`, so
                // a select that lays routes out by expert (the grouped and
                // tcgen05 legs) counts groups, not the plane's rows.
                let span = u64::from(bank.rows) * u64::from(bank.width);
                let bank = match u32::try_from(span / u64::from(groups_nz)) {
                    Ok(per) if span % u64::from(groups_nz) == 0 => {
                        kernels_cuda::tensor::Tensor::new(bank.ptr, groups_nz, per, bank.dtype)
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
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => {
                let (bank, experts) = self.expert_bank(*bank);
                linear::moe::matmul_select(
                    self.ctx(),
                    self.tensor(*x),
                    bank,
                    self.tensor(*routes),
                    &mut self.tensor(*y),
                    experts,
                )
            }
            Linear::MoeSelect {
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
                    if table.streams() {
                        linear::moe::note_routes(
                            self.ctx(),
                            "linear.moe_select",
                            self.tensor(*routes),
                            codes.rows,
                            table.hits,
                        )?;
                    }
                    return linear::moe::matmul_select_bias(
                        self.ctx(),
                        self.tensor(*x),
                        codes,
                        scales,
                        self.tensor(*bias),
                        self.tensor(*routes),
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
                        "linear.moe_select",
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
                    return Err(kernels_cuda::Error::Backend {
                        op: "linear.moe_select",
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
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: true,
                quant: None,
                ..
            } => {
                let x = self.tensor(*x);
                self.select_quant(x, *bank, *routes, *y)
            }
            Linear::MoeSelect {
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
            Linear::MoeSelect { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::MoeCombine {
                routed,
                weights: Some(weights),
                y,
                shared: None,
                ..
            } => linear::moe::weighted_sum(
                self.ctx(),
                self.tensor(*routed),
                self.tensor(*weights),
                &mut self.tensor(*y),
            ),
            // The forms no builder makes.
            Linear::MoeCombine { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::MoeBiasSum {
                x,
                bias,
                routes,
                weights,
                y,
            } => {
                // An expert's bias row where the weight cache's table says.
                let (bias, table) = self.expert_bank(*bias);
                linear::moe::bias_sum(
                    self.ctx(),
                    self.tensor(*x),
                    bias,
                    self.tensor(*routes),
                    self.tensor(*weights),
                    &mut self.tensor(*y),
                    table,
                )
            }
            Linear::LoraCorrect {
                x,
                bank_a,
                bank_b,
                routes,
                y: _,
                y_out,
            } => linear::lora::correct(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*bank_a),
                self.tensor(*bank_b),
                self.tensor(*routes),
                &mut self.tensor(*y_out),
                self.segments(),
            ),
            Linear::MoeSigmoidGateAdd {
                routed,
                shared,
                gate,
                y,
            } => linear::moe::sigmoid_gate_add(
                self.ctx(),
                self.tensor(*routed),
                self.tensor(*shared),
                self.tensor(*gate),
                &mut self.tensor(*y),
            ),
        }
    }

    /// A gate-up select and its GLU as one grouped tcgen05 GEMM, the GLU in
    /// its epilogue (a bf16 bank, or an mxfp4 one, biased or not), when the
    /// fire takes it; `false` leaves the two to run apart.
    #[cfg(feature = "cuda")]
    pub(super) fn select_glu(&mut self, select: &Linear, glu: &Linear) -> Result<bool, kernels_cuda::Error> {
        use linear::gemm_sm100::Glu;
        // A wide W8A8 fire on an MXFP4 bank's fp8b128 copy (`kernel.moe.mxfp4_fp8_from`)
        // off tcgen05: its SwiGLU in the select's epilogue.
        if let (
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y: sy,
                bias: None,
                quantized: true,
                quant: Some(ActQuant::E4m3 { gran: 32 | 128 }),
                ..
            },
            Linear::Glu {
                packed: Some(packed),
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            },
        ) = (select, glu)
            && sy == packed
            && !linear::gemm_sm100::supported()
            && let Some((fp8, atoms)) = self.mxfp4_fp8_bank(*bank)
        {
            let route_t = self.tensor(*routes);
            if route_t.rows * route_t.width >= self.ctx().tuning().mxfp4_fp8_from() {
                let experts = self.planes(*bank).0.rows;
                let x = self.tensor(*x);
                let mut out = self.tensor(*y);
                return linear::moe::select_fp8_w8a8_glu(
                    self.ctx(),
                    x,
                    fp8.ptr,
                    atoms.ptr,
                    experts,
                    route_t,
                    &mut out,
                    Glu::Swiglu,
                    linear::moe::ExpertTable::RESIDENT,
                );
            }
        }
        if let Linear::Relu2 { x: packed, y } = *glu {
            let Some((x, routes, sy, linear::moe::GluBank::Bf16(bank), experts)) =
                self.routed_bank(select)
            else {
                return Ok(false);
            };
            if sy != packed || experts.streams() || bank.dtype != Dtype::Bf16 {
                return Ok(false);
            }
            let (x, routes, mut out) = (self.tensor(x), self.tensor(routes), self.tensor(y));
            // relu^2 lands in the tiled GEMM's epilogue: fused where the
            // plain select's cheapest leg is that GEMM.
            if linear::moe::cheapest(self.ctx(), x, bank, routes, &out, experts)?
                != linear::moe::Leg::Tiled
            {
                return Ok(false);
            }
            return linear::moe::select_bf16_tiled(
                self.ctx(),
                "fused.moe_select_glu",
                x,
                bank.ptr,
                bank.rows,
                routes,
                &mut out,
                Some(Glu::Relu2),
                experts,
            );
        }
        // The profile first: a tcgen05 device with its grouped GEMM off resolves nothing.
        if linear::gemm_sm100::supported() && !self.ctx().tuning().moe_tc5() {
            return Ok(false);
        }
        let (packed, y, glu) = match *glu {
            Linear::Glu {
                packed: Some(packed),
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => (packed, y, Glu::Swiglu),
            Linear::Glu {
                packed: Some(packed),
                y,
                limit: Some(limit),
                gate: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => (packed, y, Glu::SwigluClamp { limit }),
            Linear::Glu {
                packed: Some(packed),
                y,
                limit: Some(limit),
                gate: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => (packed, y, Glu::SwigluClampAlpha { limit, alpha }),
            Linear::Glu {
                packed: Some(packed),
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => (packed, y, Glu::GegluTanh),
            Linear::Glu {
                packed: Some(packed),
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => (
                packed,
                y,
                Glu::Situ {
                    beta,
                    cap: up_cap.unwrap_or(0.0),
                },
            ),
            _ => return Ok(false),
        };
        // A wide fire on an MXFP4 bank's bf16 copy (`kernel.moe.mxfp4_bf16_from`).
        if let Linear::MoeSelect {
            x: cx,
            bank: cb,
            bias: cbias,
            routes: cr,
            y: csy,
            quant: None,
            ..
        } = *select
            && csy == packed
            && let Some(copy) = self.mxfp4_bf16_bank(cb)
        {
            let experts = self.planes(cb).0.rows;
            let bias = cbias.map(|b| self.tensor(b));
            let (x, routes, mut out) = (self.tensor(cx), self.tensor(cr), self.tensor(y));
            if linear::moe::select_bf16_copy(
                self.ctx(),
                "fused.moe_select_glu",
                x,
                copy.ptr,
                experts,
                bias,
                routes,
                &mut out,
                Some(glu),
                linear::moe::ExpertTable::RESIDENT,
            )? {
                return Ok(true);
            }
        }
        let Some((x, routes, sy, bank, experts)) = self.routed_bank(select) else {
            return Ok(false);
        };
        if sy != packed {
            return Ok(false);
        }
        let x = self.tensor(x);
        let routes = self.tensor(routes);
        let mut out = self.tensor(y);
        linear::moe::select_glu(self.ctx(), x, bank, routes, &mut out, glu, experts)
    }

    /// A routed select's operands for the grouped tcgen05 GEMM. `None` for a bank
    /// it does not read (streamed, scales in atoms, host-seated, a biased NVFP4 or
    /// affine one).
    #[cfg(feature = "cuda")]
    fn routed_bank(
        &mut self,
        select: &Linear,
    ) -> Option<(
        ValueId,
        ValueId,
        ValueId,
        linear::moe::GluBank,
        linear::moe::ExpertTable,
    )> {
        use linear::moe::{ExpertTable, GluBank};
        Some(match *select {
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y: sy,
                bias: None,
                quantized: false,
                quant: None,
                ..
            } => {
                let (bank, experts) = self.expert_bank(bank);
                (x, routes, sy, GluBank::Bf16(bank), experts)
            }
            Linear::MoeSelect {
                x,
                bank,
                bias: Some(bias),
                routes,
                y: sy,
                quantized: false,
                quant: None,
                ..
            } => {
                let (codes, scales, affine) = self.planes(bank);
                if codes.dtype == Dtype::Nvfp4 || affine.is_some() || self.scales_in_atoms(bank) {
                    return None;
                }
                // A bank the weight cache streams is read through its table.
                let table = self.bank_table(bank);
                if !table.tabled() && crate::device::alloc::is_host_pointer(codes.ptr) {
                    return None;
                }
                let bias = Some(self.tensor(bias));
                (
                    x,
                    routes,
                    sy,
                    GluBank::Mxfp4 {
                        codes,
                        scales,
                        bias,
                    },
                    table,
                )
            }
            Linear::MoeSelect {
                x,
                bank,
                routes,
                y: sy,
                bias: None,
                quantized: true,
                quant: None,
                ..
            } => {
                let (codes, scales, biases) = self.planes(bank);
                // A bank the weight cache streams is read through its table,
                // by the selects that take one whose every expert is seated.
                // A streamed table too: `select_glu` keeps it off the TMA and
                // tcgen05 kernels, and declines it where only they take it.
                let table = self.bank_table(bank);
                if self.scales_in_atoms(bank)
                    || (!table.tabled() && crate::device::alloc::is_host_pointer(codes.ptr))
                {
                    return None;
                }
                // NVFP4 carries its tensor scales as `biases`, an affine
                // bank its zeros, mxfp4 none.
                let bank = match (codes.dtype == Dtype::Nvfp4, biases) {
                    (true, Some(tensor_scales)) => GluBank::Nvfp4 {
                        codes,
                        scales,
                        tensor_scales,
                    },
                    (true, None) => return None,
                    (false, Some(zeros)) => GluBank::Affine {
                        codes,
                        scales,
                        zeros,
                    },
                    (false, None) => GluBank::Mxfp4 {
                        codes,
                        scales,
                        bias: None,
                    },
                };
                (x, routes, sy, bank, table)
            }
            // An NVFP4 bank against NVFP4 activations (W4A4), its scales laid
            // in atoms and its input scales stated.
            Linear::MoeSelect {
                x,
                bank,
                routes,
                quant: Some(ActQuant::Nvfp4),
                input_scales: Some(input_scales),
                y: sy,
                bias: None,
                quantized: true,
            } => {
                let (codes, atoms, biases) = self.planes(bank);
                if codes.dtype != Dtype::Nvfp4
                    || !self.scales_in_atoms(bank)
                    || crate::device::alloc::is_host_pointer(codes.ptr)
                {
                    return None;
                }
                let tensor_scales = biases?;
                (
                    x,
                    routes,
                    sy,
                    GluBank::Nvfp4A4 {
                        codes,
                        atoms,
                        tensor_scales,
                        input_scales: self.tensor(input_scales),
                    },
                    ExpertTable::RESIDENT,
                )
            }
            // An MXFP4 bank against e4m3 activations in 1x128 blocks (W4A8),
            // its scales laid in atoms.
            Linear::MoeSelect {
                x,
                bank,
                routes,
                quant: Some(ActQuant::E4m3 { gran: 128 }),
                input_scales: None,
                y: sy,
                bias: None,
                quantized: true,
            } => {
                let (codes, atoms, biases) = self.planes(bank);
                if !matches!(codes.dtype, Dtype::Mxfp4 | Dtype::U8 | Dtype::E4m3)
                    || biases.is_some()
                    || !self.scales_in_atoms(bank)
                    || crate::device::alloc::is_host_pointer(codes.ptr)
                {
                    return None;
                }
                // A block-FP8 bank's e4m3 codes (W8A8), else MXFP4's (W4A8).
                let bank = if codes.dtype == Dtype::E4m3 {
                    GluBank::Fp8A8 { codes, atoms }
                } else {
                    GluBank::Mxfp4A8 { codes, atoms }
                };
                (x, routes, sy, bank, ExpertTable::RESIDENT)
            }
            _ => return None,
        })
    }

    /// A routed MLP whose rows stay laid out by expert from the gate-up select
    /// to the weighted sum (`linear::moe::experts`); false when it does not
    /// take this one.
    #[cfg(feature = "cuda")]
    pub(super) fn moe_experts(
        &mut self,
        select: &Linear,
        glu: &Linear,
        down: &Linear,
        norm: Option<&poem_ir::Elemwise>,
        sum: &Linear,
        gate_add: Option<&Linear>,
    ) -> Result<bool, kernels_cuda::Error> {
        use linear::gemm_sm100::Glu;
        if !linear::gemm_sm100::supported() || !self.ctx().tuning().moe_tc5() {
            return Ok(false);
        }
        // The routes' norm: a scale, no residual, the down rows in, the sum's
        // rows out.
        let normed = match norm {
            None => None,
            Some(&poem_ir::Elemwise::NormGate {
                x,
                scale: Some(scale),
                res: None,
                gate: None,
                eps,
                temperature: 1.0,
                next: None,
                y,
            }) => Some((x, scale, eps, y)),
            Some(_) => return Ok(false),
        };
        // DeepSeek's form: the route weights scale the GLU's rows before the
        // down leg, and the routes sum plainly with the shared row added.
        if let (
            Linear::Glu {
                packed: Some(packed),
                intermediate,
                weights: Some(weights),
                limit: Some(limit),
                y: hidden,
                gate: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            },
            Linear::MoeCombine {
                routed: summed,
                shared: Some(shared),
                y,
                weights: None,
                ..
            },
        ) = (glu, sum)
        {
            let (packed, intermediate, weights, limit, hidden) =
                (*packed, *intermediate, *weights, *limit, *hidden);
            let (summed, shared, y) = (*summed, *shared, *y);
            if gate_add.is_some() || normed.is_some() {
                return Ok(false);
            }
            let (
                Some((x, routes, up_y, up, up_experts)),
                Some((down_x, down_routes, down_y, down, down_experts)),
            ) = (self.routed_bank(select), self.routed_bank(down))
            else {
                return Ok(false);
            };
            if up_y != packed || down_x != hidden || down_routes != routes || down_y != summed {
                return Ok(false);
            }
            let x = self.tensor(x);
            let routes = self.tensor(routes);
            let weights = self.tensor(weights);
            let shared = self.tensor(shared);
            let mut out = self.tensor(y);
            let glu = Glu::SwigluClamp { limit };
            #[rustfmt::skip]
            let m = linear::moe::RoutedMlp { x, up, glu, down, routes, weights, inter: intermediate };
            let tables = [up_experts, down_experts];
            return linear::moe::experts_weighted_first(self.ctx(), m, shared, &mut out, tables);
        }
        let (packed, hidden, intermediate, glu) = match *glu {
            Linear::Glu {
                packed: Some(packed),
                y,
                intermediate,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => (packed, y, intermediate, Glu::Swiglu),
            Linear::Glu {
                packed: Some(packed),
                y,
                intermediate,
                limit: Some(limit),
                gate: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => (packed, y, intermediate, Glu::SwigluClamp { limit }),
            Linear::Glu {
                packed: Some(packed),
                y,
                intermediate,
                limit: Some(limit),
                gate: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => (
                packed,
                y,
                intermediate,
                Glu::SwigluClampAlpha { limit, alpha },
            ),
            Linear::Glu {
                packed: Some(packed),
                y,
                intermediate,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => (packed, y, intermediate, Glu::GegluTanh),
            Linear::Glu {
                packed: Some(packed),
                y,
                intermediate,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => (
                packed,
                y,
                intermediate,
                Glu::Situ {
                    beta,
                    cap: up_cap.unwrap_or(0.0),
                },
            ),
            Linear::Relu2 { x, y } => (x, y, self.tensor(y).width, Glu::Relu2),
            _ => return Ok(false),
        };
        let Linear::MoeCombine {
            routed: summed,
            weights: Some(weights),
            y,
            shared: None,
            ..
        } = *sum
        else {
            return Ok(false);
        };
        let (
            Some((x, routes, up_y, up, up_experts)),
            Some((down_x, down_routes, down_y, down, down_experts)),
        ) = (self.routed_bank(select), self.routed_bank(down))
        else {
            return Ok(false);
        };
        // The sum reads the down rows, or their norm's.
        let sum_reads = normed.map_or(down_y, |(_, _, _, y)| y);
        if up_y != packed
            || down_x != hidden
            || down_routes != routes
            || sum_reads != summed
            || normed.is_some_and(|(x, ..)| x != down_y)
        {
            return Ok(false);
        }
        // Under a gate, the gate-add's row lands, the shared row added.
        let (y, gate) = match gate_add {
            None => (y, None),
            Some(&Linear::MoeSigmoidGateAdd {
                routed,
                shared,
                gate,
                y: gated,
            }) if routed == y => (gated, Some((self.tensor(shared), self.tensor(gate)))),
            Some(_) => return Ok(false),
        };
        let x = self.tensor(x);
        let routes = self.tensor(routes);
        let weights = self.tensor(weights);
        let mut out = self.tensor(y);
        let norm = normed.map(|(_, scale, eps, _)| (self.tensor(scale), eps));
        #[rustfmt::skip]
        let m = linear::moe::RoutedMlp { x, up, glu, down, routes, weights, inter: intermediate };
        linear::moe::experts(
            self.ctx(),
            m,
            &mut out,
            up_experts,
            down_experts,
            gate,
            norm,
        )
    }

    /// A routed MLP in one mega-MoE launch (`linear::moe::mega`): the route
    /// weights first where the GLU takes them (the shared row added), else
    /// the weighted sum. False where the kernel does not take this fire.
    #[cfg(feature = "cuda")]
    pub(super) fn moe_mega(
        &mut self,
        select: &Linear,
        glu: &Linear,
        down: &Linear,
        sum: &Linear,
    ) -> Result<bool, kernels_cuda::Error> {
        use linear::gemm_sm100::Glu;
        // Asked before the banks are gathered.
        let Some(routes) = routes_of(select) else {
            return Ok(false);
        };
        if !linear::moe::mega_takes(self.ctx(), self.tensor(routes)) {
            return Ok(false);
        }
        let Linear::Glu {
            packed: Some(packed),
            gate: None,
            up: None,
            weights: glu_weights,
            intermediate,
            act: poem_ir::GluAct::Swiglu,
            limit,
            y: hidden,
        } = *glu
        else {
            return Ok(false);
        };
        let Linear::MoeCombine {
            routed: summed,
            weights: sum_weights,
            shared,
            y,
        } = *sum
        else {
            return Ok(false);
        };
        let (weights, first) = match (glu_weights, sum_weights, shared) {
            (Some(w), None, shared) => (w, Some(shared)),
            (None, Some(w), None) => (w, None),
            _ => return Ok(false),
        };
        let (
            Some((x, routes, up_y, up, up_experts)),
            Some((down_x, down_routes, down_y, down, down_experts)),
        ) = (self.routed_bank(select), self.routed_bank(down))
        else {
            return Ok(false);
        };
        if up_y != packed
            || down_x != hidden
            || down_routes != routes
            || down_y != summed
            || up_experts.streams()
            || down_experts.streams()
        {
            return Ok(false);
        }
        let fold = match first {
            Some(shared) => linear::moe::Fold::First(shared.map(|s| self.tensor(s))),
            None => linear::moe::Fold::Weighted,
        };
        let glu = match limit {
            Some(limit) => Glu::SwigluClamp { limit },
            None => Glu::Swiglu,
        };
        let x = self.tensor(x);
        let routes = self.tensor(routes);
        let weights = self.tensor(weights);
        let mut out = self.tensor(y);
        #[rustfmt::skip]
        let m = linear::moe::RoutedMlp { x, up, glu, down, routes, weights, inter: intermediate };
        linear::moe::mega(self.ctx(), m, fold, &mut out, [up_experts, down_experts])
    }

    /// A quantized bank's select of `x`.
    fn select_quant(
        &mut self,
        x: Tensor,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<(), kernels_cuda::Error> {
        let (codes, scales, biases) = self.planes(bank);
        let routes = self.tensor(routes);
        // A wide fire on an MXFP4 bank's bf16 copy (`kernel.moe.mxfp4_bf16_from`).
        #[cfg(feature = "cuda")]
        if biases.is_none()
            && let Some(copy) = self.mxfp4_bf16_bank(bank)
            && linear::moe::select_bf16_copy(
                self.ctx(),
                "linear.moe_select",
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
        per_tensor_e4m3_is_a_table("linear.moe_select", codes)?;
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
                    "linear.moe_select",
                    routes,
                    codes.rows,
                    table.hits,
                )?;
            }
            if codes.dtype == Dtype::Nvfp4 {
                let tensor_scales = tensor_scales("linear.moe_select", biases)?;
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
            let tensor_scales = tensor_scales("linear.moe_select", biases)?;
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
    ) -> Result<(), kernels_cuda::Error> {
        lowp("linear.moe_select")
    }

    #[cfg(not(feature = "cuda"))]
    fn matmul_act_quant(
        &mut self,
        _: ValueId,
        _: ValueId,
        _: ActQuant,
        _: Option<ValueId>,
        _: ValueId,
    ) -> Result<(), kernels_cuda::Error> {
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
    ) -> Result<(), kernels_cuda::Error> {
        const OP: &str = "linear.moe_select";
        if !linear::gemm_sm100::supported() {
            // An MXFP4 bank against e4m3 rows, as the release asks, on the
            // consumer Blackwells' block-scaled mma.sync (`kernel.moe.mxfp4_w4a8_from`).
            let (codes, scales, biases) = self.planes(bank);
            // A bank the weight cache takes is read through its table, held or
            // streamed (a streamed one's routes counted once a kernel takes
            // it); else the bank where it lies, on the device.
            let table = self.bank_table(bank);
            let takes = table.tabled() || !crate::device::alloc::is_host_pointer(codes.ptr);
            let counted = |this: &mut Self| -> Result<(), kernels_cuda::Error> {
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
                && linear::moe::select_mxfp4_w4a8(
                    self.ctx(),
                    self.tensor(x),
                    codes,
                    scales,
                    self.tensor(routes),
                    &mut self.tensor(y),
                    gran,
                    table,
                )?
            {
                return counted(self);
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
            return Err(kernels_cuda::Error::Backend {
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
        let (fmt, elem, gran, alpha_e, alpha_from) = match (codes.dtype, quant) {
            (Dtype::Nvfp4, ActQuant::Nvfp4) => {
                let globals = self.tensor(input_scales.ok_or_else(|| {
                    kernels_cuda::Error::Backend {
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
                return Err(kernels_cuda::Error::Backend {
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
            && kernels_cuda::linear::moe::select_mxfp4_atoms_takes(self.ctx(), route_t, x)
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
                kernels_cuda::tensor::Tensor::new(codes.ptr, experts, n * k / 2, Dtype::U8);
            if kernels_cuda::linear::moe::select_mxfp4_atoms(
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
    ) -> Result<bool, kernels_cuda::Error> {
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
    ) -> Result<(), kernels_cuda::Error> {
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
            (Dtype::Mxfp4 | Dtype::U8, ActQuant::E4m3 { gran }) => act_quant::matmul(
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
            ),
            // The tcgen05 GEMM takes its alpha from the host, and an NVFP4
            // projection's (`input_scale · tensor scale`) lives on the device.
            (stored, quant) => Err(kernels_cuda::Error::Backend {
                op: OP,
                detail: format!(
                    "a {stored:?} projection has no dense product against {quant:?} \
                     activations yet; MXFP4 projections take e4m3"
                ),
            }),
        }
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
    ) -> Result<(), kernels_cuda::Error> {
        let (codes, scales, _) = self.planes(bank);
        match codes.dtype {
            Dtype::Nvfp4 | Dtype::Mxfp4 | Dtype::U8 => {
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
                self.select_quant(x, bank, routes, y)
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
                // A bank the weight cache takes is read through its table
                // (one that streams counts its routes here).
                let table = self.bank_table(bank);
                if !table.tabled() && crate::device::alloc::is_host_pointer(codes.ptr) {
                    return Err(kernels_cuda::Error::Backend {
                        op,
                        detail: "a W8A16 select reads a resident bank, and this one is seated \
                                 by a streaming tier"
                            .to_string(),
                    });
                }
                let x = self.tensor(x);
                let routes = self.tensor(routes);
                if table.streams() {
                    linear::moe::note_routes(self.ctx(), op, routes, codes.rows, table.hits)?;
                }
                // A batch's routes quantized as the deployment says, on the
                // FP8 MMA where there is one (W8A8), whose kernels read an
                // exponent a 128 of K: an MXFP8 bank's (one a 32) stays W8A16.
                if gran == 128
                    && linear::moe::fp8_w8a8_capable()
                    && routes.rows * routes.width >= self.ctx().tuning().fp8a8_from
                    && linear::moe::fp8_select_takes(x, self.tensor(y).width)
                {
                    return linear::moe::select_fp8_w8a8(
                        self.ctx(),
                        x,
                        codes.ptr,
                        scales.ptr,
                        codes.rows,
                        routes,
                        &mut self.tensor(y),
                        table,
                    );
                }
                linear::moe::select_fp8_w8a16(
                    self.ctx(),
                    op,
                    x,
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
            stored => Err(kernels_cuda::Error::Backend {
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
    ) -> Result<(), kernels_cuda::Error> {
        let Some(block_scales) = block_scales else {
            return self.row_major_matmul(&act, &w, &y);
        };
        let codes = self.tensor(w);
        let atoms = self.tensor(block_scales);
        if atoms.dtype != Dtype::U8 {
            return Err(unlaid(op));
        }
        let act = self.tensor(act);
        let mut out = self.tensor(y);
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
        let block = if atoms.width == 0 {
            0
        } else {
            k.div_ceil(atoms.width)
        };
        // A decode's few rows over 128- or 32-wide blocks as the GEMV over bf16
        // rows (`kernel.gemm.fp8_gemv_until`), as the tcgen05 path takes them.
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
        if linear::w8a16::matmul(self.ctx(), op, act, codes.ptr, atoms.ptr, block, &mut out)? {
            return Ok(());
        }
        Err(kernels_cuda::Error::Backend {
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
    ) -> Result<(), kernels_cuda::Error> {
        const OP: &str = "linear.matmul";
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
        let block = if atoms.width == 0 {
            0
        } else {
            k.div_ceil(atoms.width)
        };
        if !matches!(block, 32 | 128) || quant != (ActQuant::E4m3 { gran: block }) {
            return Err(kernels_cuda::Error::Backend {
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
    ) -> Result<(), kernels_cuda::Error> {
        if let Some((codes, ..)) = self.maybe_planes(*w) {
            per_tensor_e4m3_is_a_table("linear.matmul", codes)?;
        }
        match self.maybe_planes(*w) {
            Some((codes, scales, biases)) if codes.dtype == Dtype::Nvfp4 => {
                linear::dequant::nvfp4_matmul(
                    self.ctx(),
                    "linear.matmul",
                    self.tensor(*act),
                    codes,
                    scales,
                    tensor_scales("linear.matmul", biases)?,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            Some((codes, scales, biases)) => {
                let act = self.tensor(*act);
                let held = self.decoded_tile_holds(self.tensor(*y).width, act.width);
                let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from() && held {
                    linear::dequant::matmul_via_dense
                } else {
                    linear::affine::matmul
                };
                entry(
                    self.ctx(),
                    act,
                    codes,
                    scales,
                    OffsetKind::Post,
                    biases,
                    Dtype::Bf16,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            None => match self.maybe_stored(*w) {
                Some(block) => linear::kquant::matmul(
                    self.ctx(),
                    self.tensor(*act),
                    block,
                    &mut self.tensor(*y),
                ),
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
    ) -> Result<(), kernels_cuda::Error> {
        if let Some((codes, ..)) = self.maybe_planes(*w) {
            per_tensor_e4m3_is_a_table("linear.matmul", codes)?;
        }
        match self.maybe_planes(*w) {
            Some((codes, scales, biases)) if codes.dtype == Dtype::Nvfp4 => {
                linear::dequant::nvfp4_matmul(
                    self.ctx(),
                    "linear.matmul",
                    self.tensor(*act),
                    codes,
                    scales,
                    tensor_scales("linear.matmul", biases)?,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            Some((codes, scales, biases)) => {
                let act = self.tensor(*act);
                let held = self.decoded_tile_holds(self.tensor(*y).width, act.width);
                let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from() && held {
                    linear::dequant::lm_head_via_dense
                } else {
                    linear::affine::lm_head
                };
                entry(
                    self.ctx(),
                    act,
                    codes,
                    scales,
                    OffsetKind::Post,
                    biases,
                    Dtype::Bf16,
                    &mut self.tensor(*y),
                    GroupSeat::RESIDENT,
                )
            }
            None => match self.maybe_stored(*w) {
                Some(block) => linear::kquant::lm_head(
                    self.ctx(),
                    self.tensor(*act),
                    block,
                    &mut self.tensor(*y),
                ),
                None => linear::gemm::lm_head(
                    self.ctx(),
                    self.tensor(*act),
                    self.tensor(*w),
                    &mut self.tensor(*y),
                ),
            },
        }
    }
}

/// The K one scale of a block-FP8 bank covers, read off its laid atoms (one
/// a block of K a row): 128 or 32.
#[cfg(feature = "cuda")]
fn fp8_bank_gran(atoms: Tensor, k: u32) -> Option<u32> {
    (atoms.width > 0 && k.is_multiple_of(atoms.width))
        .then(|| k / atoms.width)
        .filter(|gran| matches!(gran, 32 | 128))
}

/// A per-tensor e4m3 plane is a gathered table's, which no product reads.
fn per_tensor_e4m3_is_a_table(op: &'static str, codes: Tensor) -> Result<(), kernels_cuda::Error> {
    if codes.dtype == Dtype::E4m3tensor {
        return Err(kernels_cuda::Error::Backend {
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
) -> Result<Tensor, kernels_cuda::Error> {
    planes.ok_or_else(|| kernels_cuda::Error::Backend {
        op,
        detail: "an nvfp4 bank is bound without its tensor scales".to_string(),
    })
}

/// A low-precision product runs on the tcgen05 GEMMs; on CUDA without them
/// it reads bf16 activations (`select_a16`, `matmul_a16`), and a build with
/// no CUDA has neither.
#[cfg(not(feature = "cuda"))]
fn lowp(op: &'static str) -> Result<(), kernels_cuda::Error> {
    Err(kernels_cuda::Error::Backend {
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
fn unlaid(op: &'static str) -> kernels_cuda::Error {
    kernels_cuda::Error::Backend {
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
    ) -> Result<Option<(Tensor, Tensor, Option<Tensor>, Tensor)>, kernels_cuda::Error> {
        const OP: &str = "linear.moe_select";
        if routes.rows == 0 || !crate::device::alloc::is_host_pointer(codes.ptr) {
            return Ok(None);
        }
        let refused = |detail: String| kernels_cuda::Error::Backend { op: OP, detail };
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
        let mut unique: Vec<i32> = picked.iter().copied().filter(|e| named(*e)).collect();
        unique.sort_unstable();
        unique.dedup();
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
        let stage = |plane: Tensor, (at, run): (u64, u64)| -> Result<Tensor, kernels_cuda::Error> {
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

/// The routes a routed select reads.
#[cfg(feature = "cuda")]
fn routes_of(op: &Linear) -> Option<ValueId> {
    match op {
        Linear::MoeSelect {
            routes,
            bias: None,
            quantized: false,
            quant: None,
            ..
        }
        | Linear::MoeSelect {
            routes,
            bias: Some(_),
            quantized: false,
            quant: None,
            ..
        }
        | Linear::MoeSelect {
            routes,
            bias: None,
            quantized: true,
            quant: None,
            ..
        }
        | Linear::MoeSelect {
            routes,
            bias: None,
            quantized: true,
            quant: Some(_),
            ..
        } => Some(*routes),
        _ => None,
    }
}

/// The bf16 of a plane requantized to fp8b128 at load, for a fire too wide
/// for the fp8 kernel; one a stream.
#[cfg(feature = "cuda")]
const FP8_PLANE_BF16: &str = "linear.matmul_grouped.fp8_plane_bf16";
