use crate::lower::stablehlo::linear;
use poem_exec::{DispatchLinear, KernelError};
use poem_ir::{Linear, Operands};

use crate::run::Run;

impl DispatchLinear for Run<'_> {
    fn dispatch(&mut self, op: &Linear) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        if let Linear::Matmul {
            y, logits: false, ..
        } = op
            && let Some(d) = self.dot_out.get_mut(y.0 as usize)
        {
            *d = true;
        }
        self.linear(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    pub(super) fn glu_op(
        &mut self,
        op: &poem_ir::GluMatch,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        match op {
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let packed_v = l.read(self.tensor(*packed))?;
                let o_y = self.tensor(*y);
                let v = linear::mlp::swiglu(l.f(), packed_v, *intermediate, o_y.landing())?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                limit: Some(limit),
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let packed_v = l.read(self.tensor(*packed))?;
                let o_y = self.tensor(*y);
                let v = linear::mlp::swiglu_clamp(
                    l.f(),
                    packed_v,
                    *intermediate,
                    *limit,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                limit,
                y,
                gate: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let packed_v = l.read(self.tensor(*packed))?;
                let o_y = self.tensor(*y);
                let v = linear::mlp::swiglu_clamp_alpha(
                    l.f(),
                    packed_v,
                    *intermediate,
                    limit.unwrap_or(f32::MAX),
                    *alpha,
                    o_y.landing(),
                )?;
                if let Some(routes) = self.tiled_routes(*packed)
                    && let Some(t) = self.tiled(*packed, routes)
                {
                    let rows = crate::lower::stablehlo::tensor::Operand {
                        val: t.rows,
                        rows: u32::try_from(t.plan.rows()).unwrap_or(u32::MAX),
                        width: u32::try_from(t.width).unwrap_or(u32::MAX),
                        dtype: dtype::Dtype::Bf16,
                    };
                    let unit = linear::mlp::swiglu_clamp_alpha(
                        l.f(),
                        rows,
                        *intermediate,
                        limit.unwrap_or(f32::MAX),
                        *alpha,
                        crate::lower::stablehlo::tensor::Landing {
                            rows: rows.rows,
                            width: *intermediate,
                            dtype: dtype::Dtype::Bf16,
                        },
                    )?;
                    let unit = l
                        .f()
                        .convert(unit, crate::lower::stablehlo::hlo::Elem::Bf16);
                    let kept = linear::moe::retile(t, unit, i64::from(*intermediate));
                    self.keep_tiled(*y, routes, kept);
                }
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                y,
                packed: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(self.tensor(*gate))?;
                let up_v = l.read(self.tensor(*up))?;
                let o_y = self.tensor(*y);
                let v = linear::mlp::swiglu_split(l.f(), gate_v, up_v, o_y.landing())?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                limit,
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::SwigluAlpha { alpha, .. },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(self.tensor(*gate))?;
                let up_v = l.read(self.tensor(*up))?;
                let o_y = self.tensor(*y);
                let v = linear::mlp::swiglu_clamp_alpha_split(
                    l.f(),
                    gate_v,
                    up_v,
                    limit.unwrap_or(f32::MAX),
                    *alpha,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                y,
                packed: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(self.tensor(*gate))?;
                let up_v = l.read(self.tensor(*up))?;
                let o_y = self.tensor(*y);
                let v =
                    linear::mlp::situ_split(l.f(), gate_v, up_v, *beta, *up_cap, o_y.landing())?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                limit: Some(limit),
                y,
                packed: None,
                weights: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(self.tensor(*gate))?;
                let up_v = l.read(self.tensor(*up))?;
                let o_y = self.tensor(*y);
                let v =
                    linear::mlp::swiglu_clamp_split(l.f(), gate_v, up_v, *limit, o_y.landing())?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                gate: Some(gate),
                up: Some(up),
                y,
                packed: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(self.tensor(*gate))?;
                let up_v = l.read(self.tensor(*up))?;
                let o_y = self.tensor(*y);
                let from = l.tuning().glu_land_from;
                let v = linear::mlp::geglu_tanh(l.f(), gate_v, up_v, o_y.landing())?;
                let v = glu_landed(l.f(), v, o_y, from);
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::GegluTanh,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let packed_v = l.read(self.tensor(*packed))?;
                let o_y = self.tensor(*y);
                let from = l.tuning().glu_land_from;
                let v =
                    linear::mlp::geglu_tanh_packed(l.f(), packed_v, *intermediate, o_y.landing())?;
                let v = glu_landed(l.f(), v, o_y, from);
                l.land(o_y, v)
            }),
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Situ { beta, up_cap, .. },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let packed_v = l.read(self.tensor(*packed))?;
                let o_y = self.tensor(*y);
                let v = linear::mlp::situ(
                    l.f(),
                    packed_v,
                    *intermediate,
                    *beta,
                    *up_cap,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            poem_ir::GluMatch { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: "linear.glu" })
            }
        }
    }

    fn linear(&mut self, op: &Linear) -> Result<(), crate::lower::stablehlo::Error> {
        match op {
            // A product that quantizes its activations runs only on CUDA's
            // tcgen05 GEMMs.
            Linear::Matmul {
                quant: Some(_),
                logits: false,
                ..
            }
            | Linear::IndexedMatmul {
                bias: None,
                quantized: true,
                quant: Some(_),
                ..
            }
            | Linear::WeightedSum {
                weights: None,
                shared: Some(_),
                ..
            } => Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            } => match self.banked(*w) {
                Some(bank) => crate::lower::linear::quant_sums(
                    self.ctx(),
                    self.tensor(*act),
                    bank,
                    self.tensor(*y),
                    self.head_norm_of(*y),
                ),

                None => match self.maybe_stored(*w) {
                    Some(block) => crate::lower::linear::kquant(
                        self.ctx(),
                        false,
                        self.tensor(*act),
                        block,
                        self.tensor(*y),
                    ),
                    None => crate::lower::lower(self.ctx(), |l| {
                        let act_v = l.read(self.tensor(*act))?;
                        let w_v = l.read(self.gemm_tensor(*w))?;
                        let o_y = self.tensor(*y);
                        if let Some(v) = linear::gemm::matmul(l.f(), act_v, w_v, o_y.landing())? {
                            l.land(o_y, v)?;
                        }
                        Ok(())
                    }),
                },
            },
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: true,
                ..
            } => match self.banked(*w) {
                Some(bank) => crate::lower::linear::quant(
                    self.ctx(),
                    true,
                    self.tensor(*act),
                    bank,
                    self.tensor(*y),
                ),

                None => match self.maybe_stored(*w) {
                    Some(block) => crate::lower::linear::kquant(
                        self.ctx(),
                        true,
                        self.tensor(*act),
                        block,
                        self.tensor(*y),
                    ),
                    None => crate::lower::lower(self.ctx(), |l| {
                        let act_v = l.read(self.tensor(*act))?;
                        let w_v = l.read(self.gemm_tensor(*w))?;
                        let o_y = self.tensor(*y);
                        if let Some(v) = linear::gemm::lm_head(l.f(), act_v, w_v, o_y.landing())? {
                            l.land(o_y, v)?;
                        }
                        Ok(())
                    }),
                },
            },

            Linear::MixHeads {
                act,
                w,
                heads,
                n,
                d,
                w_transposed,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let act_v = l.read(self.tensor(*act))?;
                let w_v = l.read(self.tensor(*w))?;
                let o_y = self.tensor(*y);
                let v = linear::mix::mix_heads(
                    l.f(),
                    act_v,
                    w_v,
                    *heads,
                    *n,
                    *d,
                    *w_transposed,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            Linear::BatchedMatmul {
                act,
                w,
                heads,
                k,
                n,
                w_transposed,
                y,
            } if self.weight_param_of(*w).is_none() || self.banked(*w).is_none() => {
                crate::lower::lower(self.ctx(), |l| {
                    let act_v = l.read(self.tensor(*act))?;
                    let w_v = l.read(self.tensor(*w))?;
                    let o_y = self.tensor(*y);
                    let v = linear::mix::batched_matmul(
                        l.f(),
                        act_v,
                        w_v,
                        *heads,
                        *k,
                        *n,
                        *w_transposed,
                        o_y.landing(),
                    )?;
                    l.land(o_y, v)
                })
            }
            // The forms no builder makes, and a product within each head over a
            // quantized weight, which no kernel here decodes.
            Linear::Matmul { .. } | Linear::BatchedMatmul { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
            Linear::RelBias {
                x,
                w,
                heads,
                d_rel,
                extent,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let w_v = l.read(self.tensor(*w))?;
                let o_y = self.tensor(*y);
                let v = linear::gemm::rel_bias(
                    l.f(),
                    x_v,
                    w_v,
                    *heads,
                    *d_rel,
                    *extent,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            // A sigmoid pick limited to its best groups of experts.
            Linear::MoeRoute {
                ids: None,
                table: None,
                logits,
                bias,
                scale: None,
                experts,
                top_k,
                score:
                    poem_ir::RouteScore::Sigmoid {
                        renormalize,
                        scaling,
                    },
                groups: Some(groups),
                routes,
                weights,
            } => crate::lower::lower(self.ctx(), |l| {
                let logits_v = l.read(self.tensor(*logits))?;
                let bias_v = l.read_opt(bias.map(|b| self.tensor(b)))?;
                let o_routes = self.tensor(*routes);
                let o_weights = self.tensor(*weights);
                let (v0, v1) = linear::moe::topk_sigmoid_grouped(
                    l.f(),
                    logits_v,
                    bias_v,
                    *experts,
                    *top_k,
                    *renormalize,
                    *scaling,
                    linear::moe::Groups {
                        count: groups.count,
                        kept: groups.kept,
                    },
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            }),
            // Any other pick limited to its best groups no kernel here takes.
            Linear::MoeRoute {
                groups: Some(_), ..
            } => Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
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
            } => crate::lower::lower(self.ctx(), |l| {
                let logits_v = l.read(self.tensor(*logits))?;
                let correction_bias_v = l.read_opt(bias.map(|b| self.tensor(b)))?;
                let global_scale_v = l.read_opt(scale.map(|s| self.tensor(s)))?;
                let o_routes = self.tensor(*routes);
                let o_weights = self.tensor(*weights);
                let (v0, v1) = linear::moe::topk_sigmoid_sink(
                    l.f(),
                    logits_v,
                    correction_bias_v,
                    global_scale_v,
                    *experts,
                    *top_k,
                    *sink,
                    *scaling,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            }),
            Linear::MoeRoute {
                logits,
                experts,
                top_k,
                routes,
                weights,
                scale: None,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let logits_v = l.read(self.tensor(*logits))?;
                let o_routes = self.tensor(*routes);
                let o_weights = self.tensor(*weights);
                let (v0, v1) = linear::moe::topk_softmax(
                    l.f(),
                    logits_v,
                    *experts,
                    *top_k,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            }),
            Linear::MoeRoute {
                logits,
                scale: Some(scale),
                experts,
                top_k,
                routes,
                weights,
                score: poem_ir::RouteScore::Softmax,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let logits_v = l.read(self.tensor(*logits))?;
                let scale_v = l.read(self.tensor(*scale))?;
                let o_routes = self.tensor(*routes);
                let o_weights = self.tensor(*weights);
                let (v0, v1) = linear::moe::topk_softmax_scaled(
                    l.f(),
                    logits_v,
                    scale_v,
                    *experts,
                    *top_k,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            }),

            Linear::MoeRoute {
                logits,
                bias,
                experts,
                top_k,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::Sigmoid {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => match bias {
                Some(bias) => crate::lower::lower(self.ctx(), |l| {
                    let logits_v = l.read(self.tensor(*logits))?;
                    let bias_v = l.read(self.tensor(*bias))?;
                    let o_routes = self.tensor(*routes);
                    let o_weights = self.tensor(*weights);
                    let (v0, v1) = linear::moe::topk_sigmoid_biased(
                        l.f(),
                        logits_v,
                        bias_v,
                        *experts,
                        *top_k,
                        *renormalize,
                        *scaling,
                        o_routes.landing(),
                        o_weights.landing(),
                    )?;
                    l.land(o_routes, v0)?;
                    l.land(o_weights, v1)?;
                    Ok(())
                }),
                None => crate::lower::lower(self.ctx(), |l| {
                    let logits_v = l.read(self.tensor(*logits))?;
                    let o_routes = self.tensor(*routes);
                    let o_weights = self.tensor(*weights);
                    let (v0, v1) = linear::moe::topk_sigmoid(
                        l.f(),
                        logits_v,
                        *experts,
                        *top_k,
                        *renormalize,
                        *scaling,
                        o_routes.landing(),
                        o_weights.landing(),
                    )?;
                    l.land(o_routes, v0)?;
                    l.land(o_weights, v1)?;
                    Ok(())
                }),
            },
            Linear::MoeRoute {
                logits,
                bias: Some(bias),
                experts,
                top_k,
                routes,
                weights,
                score:
                    poem_ir::RouteScore::SqrtSoftplus {
                        renormalize,
                        scaling,
                        ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let logits_v = l.read(self.tensor(*logits))?;
                let bias_v = l.read(self.tensor(*bias))?;
                let o_routes = self.tensor(*routes);
                let o_weights = self.tensor(*weights);
                let (v0, v1) = linear::moe::topk_sqrt_softplus(
                    l.f(),
                    logits_v,
                    bias_v,
                    *experts,
                    *top_k,
                    *renormalize,
                    *scaling,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            }),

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
            } => crate::lower::lower(self.ctx(), |l| {
                let ids_v = l.read(self.tensor(*ids))?;
                let tid2eid_v = l.read(self.tensor(*tid2eid))?;
                let logits_v = l.read(self.tensor(*logits))?;
                let o_routes = self.tensor(*routes);
                let o_weights = self.tensor(*weights);
                let (v0, v1) = linear::moe::hash_route(
                    l.f(),
                    ids_v,
                    tid2eid_v,
                    logits_v,
                    *vocab,
                    *top_k,
                    *renormalize,
                    *scaling,
                    o_routes.landing(),
                    o_weights.landing(),
                )?;
                l.land(o_routes, v0)?;
                l.land(o_weights, v1)?;
                Ok(())
            }),
            // The forms no builder makes.
            Linear::MoeRoute { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
            Linear::GroupRoutes { groups, routes } => {
                self.group_routes.push((*routes, *groups));
                crate::lower::lower(self.ctx(), |l| {
                    let o_routes = self.tensor(*routes);
                    let v = linear::moe::group_routes(l.f(), *groups, o_routes.landing())?;
                    l.land(o_routes, v)
                })
            }

            Linear::MatmulGrouped {
                x,
                w,
                routes,
                groups,
                y,
            } => {
                // A readout-rowed `x` (an MTP head) against token-rowed
                // routes and result: the GPU kernel counts rows off `x`.
                let fixed = self.group_routes.contains(&(*routes, *groups));
                let routes = self.first_rows(self.tensor(*routes), *x);
                let y = self.first_rows(self.tensor(*y), *x);
                // Routes that send each row's slot `g` to group `g`: one dot
                // batched over the groups, with no sort and no row gathers.
                if fixed && self.banked(*w).is_none() {
                    return crate::lower::lower(self.ctx(), |l| {
                        let xv = l.read(self.tensor(*x))?;
                        let wv = l.read(self.tensor(*w))?;
                        let v =
                            linear::moe::matmul_grouped_fixed(l.f(), xv, wv, *groups, y.landing())?;
                        l.land(y, v)
                    });
                }
                crate::lower::lower(self.ctx(), |l| {
                    let xv = l.read(self.tensor(*x))?;
                    let rv = l.read(routes)?;
                    let yv = l.read(y)?;
                    let plane = match self.banked(*w) {
                        Some(bank) => linear::moe::GroupedPlane::Bank(l.bank(bank)?),
                        None => linear::moe::GroupedPlane::Dense(l.read(self.tensor(*w))?),
                    };
                    let tuning = l.tuning();
                    let v = linear::moe::matmul_grouped(l.f(), xv, plane, rv, *groups, yv, tuning)?;
                    l.land(y, v)
                })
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
                    return crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(*x))?;
                        let routes_v = l.read(self.tensor(*routes))?;
                        let bank_v =
                            self.gather_adapter_plane(*bank, "linear.indexed_matmul", l)?;
                        let o_y = self.tensor(*y);
                        // A page an expert of each adapter: a routed select
                        // over the adapters' pages, one after another.
                        let page = x_v.width.saturating_mul(o_y.width).max(1);
                        if bank_v.width > page {
                            let experts = bank_v.width / page;
                            let pages = bank_v.rows.saturating_mul(experts);
                            let val = (l.f())
                                .reshape(bank_v.val, &[i64::from(pages), i64::from(page)])?;
                            let bank_v = crate::lower::stablehlo::tensor::Operand {
                                val,
                                rows: pages,
                                width: page,
                                ..bank_v
                            };
                            let y_v = l.read(o_y)?;
                            let tuning = l.tuning();
                            let v = linear::moe::matmul_select(
                                l.f(),
                                x_v,
                                bank_v,
                                routes_v,
                                y_v,
                                tuning,
                            )?;
                            return l.land(o_y, v);
                        }
                        if let Some(v) =
                            linear::lora::bank_select(l.f(), x_v, bank_v, routes_v, o_y.width)?
                        {
                            l.land(o_y, v)?;
                        }
                        Ok(())
                    });
                }
                let streamed = self.streamed_bank(*bank);
                let param = self.weight_param_of(*bank);
                let bank_t = self.tensor(*bank);
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.tensor(*x))?;
                    let routes_v = l.read(self.tensor(*routes))?;
                    let y_v = l.read(self.tensor(*y))?;
                    let bank_v = match (streamed, param) {
                        (Some(b), Some(p)) => {
                            self.streamed_operand(l, b, p, bank_t.width, *routes, routes_v.val)?
                        }
                        _ => l.read(bank_t)?,
                    };
                    let o_y = self.tensor(*y);
                    let tuning = l.tuning();
                    let v = linear::moe::matmul_select(l.f(), x_v, bank_v, routes_v, y_v, tuning)?;
                    l.land(o_y, v)
                })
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
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let routes_v = l.read(self.tensor(*routes))?;
                let bias_v = l.read(self.tensor(*bias))?;
                let y_v = l.read(self.tensor(*y))?;
                let bank_v = l.bank(self.planes(*bank))?;
                let o_y = self.tensor(*y);
                let tuning = l.tuning();
                let (v, tiled) = linear::moe::matmul_select_tiled(
                    l.f(),
                    x_v,
                    bank_v,
                    Some(bias_v),
                    routes_v,
                    y_v,
                    tuning,
                    self.tiled(*x, *routes),
                )?;
                if let Some(t) = tiled {
                    self.keep_tiled(*y, *routes, t);
                }
                l.land(o_y, v)
            }),
            Linear::IndexedMatmul {
                x,
                bank,
                routes,
                y,
                bias: None,
                quantized: true,
                quant: None,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let routes_v = l.read(self.tensor(*routes))?;
                let y_v = l.read(self.tensor(*y))?;
                let bank_v = l.bank(self.planes(*bank))?;
                let o_y = self.tensor(*y);
                let tuning = l.tuning();
                let (v, tiled) = linear::moe::matmul_select_tiled(
                    l.f(),
                    x_v,
                    bank_v,
                    None,
                    routes_v,
                    y_v,
                    tuning,
                    self.tiled(*x, *routes),
                )?;
                if let Some(t) = tiled {
                    self.keep_tiled(*y, *routes, t);
                }
                l.land(o_y, v)
            }),
            // The forms no builder makes.
            Linear::IndexedMatmul { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
            Linear::WeightedSum {
                routed,
                weights: Some(weights),
                y,
                shared: None,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let routed_v = l.read(self.tensor(*routed))?;
                let weights_v = l.read(self.tensor(*weights))?;
                let o_y = self.tensor(*y);
                let tiled = self
                    .tiled_routes(*routed)
                    .and_then(|routes| self.tiled(*routed, routes));
                let v = match tiled {
                    Some(t) => linear::moe::weighted_sum_tiled(
                        l.f(),
                        t,
                        routed_v.width,
                        weights_v,
                        o_y.landing(),
                    )?,
                    None => linear::moe::weighted_sum(l.f(), routed_v, weights_v, o_y.landing())?,
                };
                l.land(o_y, v)
            }),
            // The forms no builder makes.
            Linear::WeightedSum { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
        }
    }
}

/// A GeGLU of `from` rows and more lands in bf16 behind a barrier
/// (`kernel.glu.land_from`): XLA fuses it into no dot that reads it.
fn glu_landed(
    f: &mut crate::lower::stablehlo::hlo::Func,
    v: crate::lower::stablehlo::hlo::Val,
    y: crate::handle::Tensor,
    from: i64,
) -> crate::lower::stablehlo::hlo::Val {
    if from == 0 || i64::from(y.rows) < from || y.dtype != dtype::Dtype::Bf16 {
        return v;
    }
    let v = f.convert(v, crate::lower::stablehlo::hlo::Elem::Bf16);
    f.barrier(v)
}
