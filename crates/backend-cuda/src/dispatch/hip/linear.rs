use crate::kernels_cuda::Tensor;
use crate::kernels_cuda::linear;
use poem_exec::{DispatchLinear, KernelError};
use poem_ir::{Dtype, Linear, Operands, ValueId};

use crate::run::Run;

/// A host-resident bank's staged experts: their codes, scales and biases
/// in the staging, and the routes renumbered to their places there.
type StagedExperts = (Tensor, Tensor, Option<Tensor>, Tensor);

impl DispatchLinear for Run<'_> {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        self.linear(op).map_err(crate::error::kernel)?;
        // A hash table may pick an expert past the bank (DeepSeek-V4's
        // leading layers in a miniature that keeps a few experts): every
        // select skips that route, and its row lands zero, as on CUDA, so
        // DeepSeek's plain sum of the routes adds nothing for it.
        if let Linear::IndexedMatmul { routes, y, .. } = op
            && let Some(experts) = self.hash_experts(*routes)
        {
            let routes = self.tensor(*routes);
            return linear::moe_route::zero_dropped(
                self.ctx(),
                routes,
                experts,
                &mut self.tensor(*y),
            )
            .map_err(crate::error::kernel);
        }
        Ok(())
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

    /// The expert count of the hash route `routes` is, if a hash route lands it.
    fn hash_experts(&self, routes: ValueId) -> Option<u32> {
        let poem_ir::Def::Op(at) = self.values()[routes.0 as usize].def else {
            return None;
        };
        match &self.nodes().get(at as usize)?.op {
            poem_ir::Operation::Linear(Linear::MoeRoute {
                experts,
                score: poem_ir::RouteScore::Hash { .. },
                ..
            }) => Some(*experts),
            _ => None,
        }
    }

    fn linear(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Linear::Matmul { .. } | Linear::RelBias { .. } => self.linear_matmul(op),
            Linear::BatchedMatmul {
                act,
                w,
                heads,
                k,
                n,
                w_transposed,
                y,
            } => crate::kernels_cuda::linear::heads::batched_matmul(
                self.ctx(),
                self.tensor(*act),
                self.tensor(*w),
                *heads,
                *k,
                *n,
                *w_transposed,
                &mut self.tensor(*y),
            ),
            Linear::MixHeads {
                act,
                w,
                heads,
                n,
                d,
                w_transposed,
                y,
            } => crate::kernels_cuda::linear::heads::mix_heads(
                self.ctx(),
                self.tensor(*act),
                self.tensor(*w),
                *heads,
                *n,
                *d,
                *w_transposed,
                &mut self.tensor(*y),
            ),
            Linear::MoeRoute { .. } | Linear::GroupRoutes { .. } => self.linear_moe_route(op),
            Linear::IndexedMatmul { .. } => self.linear_moe_select(op),
            Linear::MatmulGrouped { .. } => self.linear_moe_grouped(op),
            Linear::WeightedSum { .. } => self.linear_moe_combine(op),
        }
    }

    /// A dense product: a matmul (its logits, quantized and tiled forms), the
    /// relative-position bias, the adapters' correction.
    fn linear_matmul(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } if self.tensor(*act).dtype == Dtype::F32 => {
                let act_t = self.tensor(*act);
                let mut y_t = self.tensor(*y);
                if self.dense_weight(*w) {
                    let wt = self.tensor(*w);
                    let aligned16 = (act_t.ptr & 15) == 0 && (wt.ptr & 15) == 0;
                    if self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(*act), Some(*w)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(aligned16),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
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
                    && self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(*act), Some(*w)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                linear::gemm::matmul_f32(
                    self.ctx(),
                    self.tensor(*act),
                    self.tensor(*w),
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
            } => {
                if self.dense_weight(*w)
                    && self.try_linear_primitive(
                        "linear.matmul",
                        vec![Some(*act), Some(*w)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )?
                {
                    return Ok(());
                }
                match self.maybe_tiled_planes(*w) {
                    Some((codes, scales, biases)) => {
                        let act = self.tensor(*act);
                        // The GEMV lands one 16-row tile; past it the GEMM, whatever
                        // the dense arm's threshold.
                        let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from()
                            || act.rows > linear::affine::tiled::GEMV_ROWS
                        {
                            linear::affine::tiled::matmul
                        } else {
                            linear::affine::tiled::matmul_gemv
                        };
                        entry(self.ctx(), act, codes, scales, biases, &mut self.tensor(*y))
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
                let act_t = self.tensor(*act);
                let live = if act_t.rows == self.bindings().readout_rows.rows {
                    self.bindings().readout_live
                } else {
                    0
                };
                if live == 0
                    && self.dense_weight(*w)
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
                        // The GEMV lands one 16-row tile; past it the GEMM, whatever
                        // the dense arm's threshold.
                        let entry = if act_t.rows >= self.ctx().tuning().qmm_gemm_from()
                            || act_t.rows > linear::affine::tiled::GEMV_ROWS
                        {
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
                        )
                    }
                    None => self.row_major_lm_head(act, w, y),
                }
            }
            Linear::Matmul {
                act,
                w,
                quant: Some(quant),
                input_scales: _,
                scales,
                y,
                logits: false,
                ..
            } => self.matmul_act_quant(*act, *w, *quant, *scales, *y),
            // The forms no builder makes.
            Linear::Matmul { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => {
                if self.try_linear_primitive(
                    "linear.rel_bias",
                    vec![Some(*x), Some(*w)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*heads),
                        poem_ir::BoundAttr::U32(*d_rel),
                        poem_ir::BoundAttr::U32(*extent),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                crate::kernels_cuda::elemwise::posenc::rel_bias(
                    self.ctx(),
                    self.tensor(*x),
                    self.tensor(*w),
                    *heads,
                    *d_rel,
                    *extent,
                    &mut self.tensor(*y),
                )
            }
            _ => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
        }
    }

    /// A MoE router: the routes and their weights, and the routes grouped.
    fn linear_moe_route(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            // A pick limited to its best groups of experts no kernel here takes.
            Linear::MoeRoute {
                groups: Some(_), ..
            } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
            Linear::MoeRoute {
                logits,
                experts,
                top_k,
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
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::topk_softmax(
                    self.ctx(),
                    self.tensor(*logits),
                    *experts,
                    *top_k,
                    &mut self.tensor(*routes),
                    &mut self.tensor(*weights),
                )
            }
            Linear::MoeRoute {
                logits,
                scale: Some(scale),
                experts,
                top_k,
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
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::topk_softmax_scaled(
                    self.ctx(),
                    self.tensor(*logits),
                    self.tensor(*scale),
                    *experts,
                    *top_k,
                    &mut self.tensor(*routes),
                    &mut self.tensor(*weights),
                )
            }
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
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::topk_sigmoid(
                    self.ctx(),
                    self.tensor(*logits),
                    bias.map(|bias| self.tensor(bias)),
                    *experts,
                    *top_k,
                    *renormalize,
                    *scaling,
                    &mut self.tensor(*routes),
                    &mut self.tensor(*weights),
                )
            }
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
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::topk_sigmoid_sink(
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
                )
            }
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::Predict,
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
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::F32(1.0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::topk_sqrt_softplus(
                    self.ctx(),
                    self.tensor(*logits),
                    self.tensor(*bias),
                    *experts,
                    *top_k,
                    false,
                    1.0,
                    &mut self.tensor(*routes),
                    &mut self.tensor(*weights),
                )
            }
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
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::topk_sqrt_softplus(
                    self.ctx(),
                    self.tensor(*logits),
                    self.tensor(*bias),
                    *experts,
                    *top_k,
                    *renormalize,
                    *scaling,
                    &mut self.tensor(*routes),
                    &mut self.tensor(*weights),
                )
            }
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
                    ],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe_route::hash_route(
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
                )
            }
            // The forms no builder makes.
            Linear::MoeRoute { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
            Linear::GroupRoutes { groups, routes } => {
                if self.try_linear_primitive(
                    "linear.group_routes",
                    Vec::new(),
                    vec![Some(*routes)],
                    vec![poem_ir::BoundAttr::U32(*groups)],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe_route::group_routes(self.ctx(), *groups, &mut self.tensor(*routes))
            }
            _ => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
        }
    }

    /// The selected experts' product over their routes.
    fn linear_moe_select(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Linear::IndexedMatmul {
                x,
                bank,
                routes,
                quant: Some(quant),
                input_scales: _,
                y,
                bias: None,
                quantized: true,
                ..
            } => {
                const OP: &str = "linear.indexed_matmul";
                // The routes' rows read x's rows, so x's rows are what quantize.
                // An fp8 bank (f32 factors) reads e4m3 rows under f32 scales
                // a 1x128 block; any other bank, ue8m0 ones.
                let (codes, scales, biases) = self.planes(*bank);
                let fp8_bank = biases.is_none()
                    && linear::moe::fp8_tiles(self.tensor(*x), codes, scales, &self.tensor(*y));
                match *quant {
                    poem_ir::ActQuant::E4m3 { gran: 128 } if fp8_bank => {
                        self.select_fp8(*x, *bank, *routes, *y)
                    }
                    poem_ir::ActQuant::E4m3 { gran } if fp8_bank => {
                        Err(crate::kernels_cuda::Error::Backend {
                            op: OP,
                            detail: format!(
                                "an fp8 bank folds f32 activation scales over its 128-wide blocks, not {gran}-wide ones"
                            ),
                        })
                    }
                    poem_ir::ActQuant::E4m3 { gran } => {
                        let fan = self.plane_fan(*x);
                        let x = self.tensor(*x);
                        let x = linear::act_quant::quantized(self.ctx(), OP, x, gran, fan)?;
                        self.select_quant(x, *bank, *routes, *y)
                    }
                    poem_ir::ActQuant::Nvfp4 => Err(nvfp4_activations(OP)),
                }
            }
            // Legs the pack left apart: the packed forms over a gate and an
            // up plane, an unclamped SwiGLU clamped at the largest finite f32.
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
                debug_assert!(
                    affine.is_none(),
                    "the biased select is the mxfp4 gate/up leg's; an affine bank's \
                     zero points ride the quant twin"
                );
                // A bank the weight cache streams reads its experts (codes,
                // exponents and bias) through the cache's table.
                let experts = self.bank_table(*bank);
                linear::moe::matmul_select_bias(
                    self.ctx(),
                    self.tensor(*x),
                    codes,
                    scales,
                    self.tensor(*bias),
                    self.tensor(*routes),
                    &mut self.tensor(*y),
                    experts,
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
            } => {
                let x = self.tensor(*x);
                self.select_quant(x, *bank, *routes, *y)
            }
            // The forms no builder makes.
            Linear::IndexedMatmul { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
            _ => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
        }
    }

    /// A product over expert groups.
    fn linear_moe_grouped(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Linear::MatmulGrouped {
                x,
                w,
                routes,
                groups,
                y,
            } => {
                const OP: &str = "linear.matmul_grouped";
                if self.maybe_tiled_planes(*w).is_some() {
                    return Err(crate::kernels_cuda::Error::Backend {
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
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: OP,
                        detail: format!(
                            "{groups_nz} groups do not divide a {}-wide row into a {}-wide one",
                            x.width, y.width
                        ),
                    });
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
                // A split-plane (affine) projection is read as its bf16,
                // decoded into a scratch a fire; a dense one where it lies.
                let (bank, experts) = match self.maybe_planes(*w) {
                    Some((codes, ..)) => (
                        self.dense_or_decoded(OP, *w, codes.rows, x.width)?,
                        linear::moe::ExpertTable::RESIDENT,
                    ),
                    None => self.expert_bank(*w),
                };
                // The weight is the groups' [n, k] blocks stacked as one
                // [groups·n, k] matrix; the select reads it as `groups`
                // experts of n·k, the shape its expert-ordered legs take.
                let (n, k) = (u64::from(y.width), u64::from(x.width));
                let bank = if !experts.streams()
                    && u64::from(bank.rows) * u64::from(bank.width) == u64::from(groups_nz) * n * k
                    && let Ok(stride) = u32::try_from(n * k)
                {
                    crate::kernels_cuda::tensor::Tensor::new(
                        bank.ptr, groups_nz, stride, bank.dtype,
                    )
                } else {
                    bank
                };
                let identity = self.group_routes_of(*routes, groups_nz);
                linear::moe::matmul_grouped(
                    self.ctx(),
                    x,
                    bank,
                    self.tensor(*routes),
                    &mut y,
                    experts,
                    identity,
                )
            }
            _ => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
        }
    }

    /// The routed rows combined: weighted sums, the bias sum, the shared
    /// expert's sigmoid gate.
    fn linear_moe_combine(&mut self, op: &Linear) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Linear::WeightedSum {
                routed,
                shared: Some(shared),
                y,
                weights: None,
                ..
            } => {
                let aligned16 = (self.tensor(*routed).ptr & 15) == 0
                    && (self.tensor(*shared).ptr & 15) == 0
                    && (self.tensor(*y).ptr & 15) == 0;
                if self.try_linear_primitive(
                    "linear.weighted_sum",
                    vec![Some(*routed), None, Some(*shared)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(aligned16)],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::sum_add(
                    self.ctx(),
                    self.tensor(*routed),
                    self.tensor(*shared),
                    &mut self.tensor(*y),
                )
            }
            Linear::WeightedSum {
                routed,
                weights: Some(weights),
                y,
                shared: None,
                ..
            } => {
                let aligned16 =
                    (self.tensor(*routed).ptr & 15) == 0 && (self.tensor(*y).ptr & 15) == 0;
                if self.try_linear_primitive(
                    "linear.weighted_sum",
                    vec![Some(*routed), Some(*weights), None],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(aligned16)],
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                linear::moe::weighted_sum(
                    self.ctx(),
                    self.tensor(*routed),
                    self.tensor(*weights),
                    &mut self.tensor(*y),
                )
            }
            // The forms no builder makes.
            Linear::WeightedSum { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
            _ => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
        }
    }

    #[allow(dead_code)]
    pub(super) fn dense_weight(&mut self, w: ValueId) -> bool {
        self.maybe_tiled_planes(w).is_none() && self.maybe_planes(w).is_none()
    }

    /// A split-plane bank's routed select of `x`'s rows.
    fn select_quant(
        &mut self,
        x: crate::kernels_cuda::Tensor,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let (codes, scales, biases) = self.planes(bank);
        let routes = self.tensor(routes);
        // A bank the weight cache streams reads its experts through the
        // cache's table; a bank on the expert tier's host copy is staged a
        // call at a time.
        let experts = self.bank_table(bank);
        if self.planes_in_lanes(bank) {
            return linear::moe::matmul_select_mxfp4_lanes(
                self.ctx(),
                x,
                codes,
                scales,
                routes,
                &mut self.tensor(y),
                experts,
            );
        }
        let (codes, scales, biases, routes) = if experts.tabled() {
            (codes, scales, biases, routes)
        } else {
            self.staged_experts(codes, scales, biases, routes)?
                .unwrap_or((codes, scales, biases, routes))
        };
        linear::moe::matmul_select_quant(
            self.ctx(),
            x,
            codes,
            scales,
            biases,
            routes,
            &mut self.tensor(y),
            experts,
        )
    }

    /// `act`'s rows quantized for the FP8 products: as an earlier product
    /// of this walk quantized them (same rows, window and stream), or now,
    /// and held for the later ones when the batch is a decode batch's.
    fn fp8_quantized(
        &mut self,
        op: &'static str,
        act: ValueId,
        pow2: bool,
    ) -> Result<
        (crate::kernels_cuda::Tensor, crate::kernels_cuda::Tensor),
        crate::kernels_cuda::Error,
    > {
        let stage = match self.ctx().stage() {
            crate::kernels_cuda::jit::ArgValue::Ptr(p) => p,
            _ => 0,
        };
        let ctx = core::ptr::from_ref(self.ctx()) as usize;
        if let Some(held) = self.fp8_rows.iter().find(|held| {
            held.value == act.0 && held.pow2 == pow2 && held.stage == stage && held.ctx == ctx
        }) {
            return Ok((held.codes, held.scales));
        }
        let x = self.tensor(act);
        let region = self.at_region();
        let hold = match self.fp8_holds.iter_mut().find(|(r, _)| *r == region) {
            Some((_, next)) => {
                *next += 1;
                *next - 1
            }
            None => {
                self.fp8_holds.push((region, 1));
                0
            }
        } % linear::act_quant::FP8_HOLDS;
        let fan = self.plane_fan(act);
        let (q, s) = linear::act_quant::quantized_codes_held(self.ctx(), op, x, hold, pow2, fan)?;
        // The hold's earlier rows are gone; past a decode batch nothing is
        // held (the stream's slab).
        self.fp8_rows
            .retain(|held| !(held.region == region && held.hold == hold));
        if x.rows <= 64 {
            self.fp8_rows.push(crate::run::Fp8Rows {
                value: act.0,
                pow2,
                stage,
                ctx,
                region,
                hold,
                codes: q,
                scales: s,
            });
        }
        Ok((q, s))
    }

    /// An fp8 bank's select against the rows quantized as e4m3 under f32
    /// scales a 1x128 block.
    fn select_fp8(
        &mut self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let (q, act_scales) = self.fp8_quantized("linear.indexed_matmul", x, false)?;
        let x = self.tensor(x);
        let (codes, scales, biases) = self.planes(bank);
        let routes = self.tensor(routes);
        // A bank the weight cache streams reads its experts through the
        // cache's table; a bank on the expert tier's host copy is staged a
        // call at a time.
        let experts = self.bank_table(bank);
        let (codes, scales, routes) = if experts.tabled() {
            (codes, scales, routes)
        } else {
            match self.staged_experts(codes, scales, biases, routes)? {
                Some((codes, scales, _, routes)) => (codes, scales, routes),
                None => (codes, scales, routes),
            }
        };
        linear::moe::matmul_select_fp8_quantized(
            self.ctx(),
            x,
            q,
            act_scales,
            codes,
            scales,
            routes,
            &mut self.tensor(y),
            experts,
        )
    }

    /// A projection whose activations quantize first: an fp8b128 one
    /// (DeepSeek's W8A8) against e4m3 in its `gran`s.
    fn matmul_act_quant(
        &mut self,
        act: ValueId,
        w: ValueId,
        quant: poem_ir::ActQuant,
        scales: Option<ValueId>,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "linear.matmul";
        let gran = match quant {
            poem_ir::ActQuant::E4m3 { gran } => gran,
            poem_ir::ActQuant::Nvfp4 => return Err(nvfp4_activations(OP)),
        };
        let Some(scales) = scales else {
            return Err(crate::kernels_cuda::Error::Backend {
                op: OP,
                detail: "an MXFP4 projection against e4m3 activations has no dense product on \
                         rocm (its MXFP4 products are the routed selects); no catalog \
                         deployment declares one"
                    .to_string(),
            });
        };
        let codes = self.tensor(w);
        let scales = self.tensor(scales);
        let ordered = self.ordered_bank(w).is_some();
        // f32 factors: an e4m3tile projection (transformers' FP8 release),
        // against e4m3 activations under f32 scales on the FP8 matrix core.
        if scales.dtype == Dtype::F32 {
            if gran != linear::act_quant::FP8_BLOCK {
                return Err(crate::kernels_cuda::Error::Backend {
                    op: OP,
                    detail: format!(
                        "an e4m3tile128 projection folds f32 activation scales over its 128-wide blocks, not \
                         {gran}-wide ones"
                    ),
                });
            }
            // An ordered plane's factors are an fp8b128 one's exponents
            // (`weights::hip::order_fp8b_planes`): its rows quantize under
            // DeepSeek's power-of-two scales.
            let (q, act_scales) = self.fp8_quantized(OP, act, ordered)?;
            return linear::act_quant::matmul_fp8_quantized(
                self.ctx(),
                OP,
                q,
                act_scales,
                codes,
                scales,
                &mut self.tensor(y),
            );
        }
        // An fp8b32 plane in the FP8 matrix core's order.
        if ordered {
            return linear::act_quant::matmul_fp8b32_lanes(
                self.ctx(),
                OP,
                self.tensor(act),
                codes,
                scales,
                &mut self.tensor(y),
            );
        }
        let (n, k) = (codes.rows, codes.width);
        let holds = self.decoded_tile_holds(n, k);
        linear::act_quant::matmul_fp8b128(
            self.ctx(),
            OP,
            self.tensor(act),
            codes,
            scales,
            gran,
            holds,
            &mut self.tensor(y),
        )
    }

    fn row_major_matmul(
        &mut self,
        act: &ValueId,
        w: &ValueId,
        y: &ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        match self.maybe_planes(*w) {
            Some((codes, scales, biases)) => {
                let act = self.tensor(*act);
                let held = self.decoded_tile_holds(self.tensor(*y).width, act.width);
                let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from() && held {
                    linear::dequant::matmul_via_dense
                } else {
                    linear::affine::matmul
                };
                let (offset, factor) = linear::affine::form_of("linear.matmul", codes)?;
                entry(
                    self.ctx(),
                    act,
                    codes,
                    scales,
                    offset,
                    biases,
                    factor,
                    &mut self.tensor(*y),
                )
            }
            None => linear::gemm::matmul(
                self.ctx(),
                self.tensor(*act),
                self.tensor(*w),
                &mut self.tensor(*y),
            ),
        }
    }

    fn row_major_lm_head(
        &mut self,
        act: &ValueId,
        w: &ValueId,
        y: &ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        match self.maybe_planes(*w) {
            Some((codes, scales, biases)) => {
                let act = self.tensor(*act);
                let held = self.decoded_tile_holds(self.tensor(*y).width, act.width);
                let entry = if act.rows >= self.ctx().tuning().qmm_gemm_from() && held {
                    linear::dequant::lm_head_via_dense
                } else {
                    linear::affine::lm_head
                };
                let (offset, factor) = linear::affine::form_of("linear.matmul", codes)?;
                entry(
                    self.ctx(),
                    act,
                    codes,
                    scales,
                    offset,
                    biases,
                    factor,
                    &mut self.tensor(*y),
                )
            }
            None => {
                // Over a body's readouts, only the live ones (a staged word).
                let act = self.tensor(*act);
                let readouts = self.bindings().readout_rows;
                let live = if act.rows == readouts.rows {
                    self.bindings().readout_live
                } else {
                    0
                };
                linear::gemm::lm_head_live(
                    self.ctx(),
                    act,
                    self.tensor(*w),
                    live,
                    &mut self.tensor(*y),
                )
            }
        }
    }
}

impl Run<'_> {
    /// A host-resident bank's experts this fire routes to, copied into the
    /// staging the load laid for them (`experts::staging`), and the routes
    /// renumbered to their places there; `None` for a bank on the device,
    /// or routes that name no expert. The routes are read back to the host,
    /// so a load that stages records no body (`Run::capturable`).
    fn staged_experts(
        &self,
        codes: Tensor,
        scales: Tensor,
        biases: Option<Tensor>,
        routes: Tensor,
    ) -> Result<Option<StagedExperts>, crate::kernels_cuda::Error> {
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

/// NVFP4 activations (`nvfp4a4`) are a tcgen05 product, CUDA's alone.
fn nvfp4_activations(op: &'static str) -> crate::kernels_cuda::Error {
    crate::kernels_cuda::Error::Backend {
        op,
        detail: "NVFP4 activations (`nvfp4a4`) are multiplied on CUDA's tcgen05 GEMMs, which \
                 rocm has none of; serve the deployment that reads bf16 activations instead"
            .to_string(),
    }
}
