use poem_exec::{DispatchFused, KernelError};
use poem_ir::Operands;

use crate::backend::GpuApi;
use crate::run::Run;

impl<B: GpuApi> DispatchFused for Run<'_, B> {
    fn cover(
        &mut self,
        _trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        rows: u32,
    ) -> Result<bool, KernelError> {
        let nodes = self.nodes();
        let span = cover.span.start as usize..cover.span.end as usize;
        self.in_pieces(
            nodes[span].iter().map(|node| &node.op),
            |run| run.covered(cover, rows),
            || KernelError::Unsupported { op: "a cover" },
        )
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn covered(&mut self, cover: &poem_ir::Cover, rows: u32) -> Result<bool, KernelError> {
        let is_vulkan = matches!(
            self.ctx.target(),
            crate::kernels_slang::encode::Target::Spirv
        );
        let packs = crate::plugins::builtin_packs(is_vulkan);
        for cand in &cover.candidates {
            if packs.try_dispatch(self, cand, rows)? {
                return Ok(true);
            }
        }
        for cand in &cover.candidates {
            let Some(call) = cand.call.as_ref() else {
                continue;
            };
            match call.symbol.as_str() {
                "fused.softcap" => {
                    // The shader caps in place.
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|_| {
                            crate::kernels_slang::attn::merge::logit_softcap(
                                self.ctx,
                                self.placed(call.req_out(0)),
                                call.attr(0).as_f32(),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mla_latents" => {
                    let ([kv_a, kv_c, k_pe], span) =
                        self.windowed([call.req_in(0), call.req_out(0), call.req_out(1)]);
                    crate::kernels_slang::attn::mla::latents(
                        self.ctx,
                        kv_a,
                        self.tensor(call.req_in(1)),
                        call.attr(1).as_f32(),
                        call.attr(0).as_u32(),
                        kv_c,
                        k_pe,
                        span,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mla_latents_rope" => {
                    let ([kv_a, positions, kv_c, k_pe], span) = self.windowed([
                        call.req_in(0),
                        call.req_in(1),
                        call.req_out(0),
                        call.req_out(1),
                    ]);
                    crate::kernels_slang::attn::mla::latents_rope(
                        self.ctx,
                        kv_a,
                        positions,
                        self.tensor(call.req_in(2)),
                        call.attr(1).as_f32(),
                        call.attr(0).as_u32(),
                        call.attr(2).as_u32(),
                        call.attr(4).as_f32(),
                        kv_c,
                        k_pe,
                        span,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_mix" => {
                    crate::kernels_slang::elemwise::hc::mix(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        self.placed(call.req_in(1)),
                        call.attr(0).as_u32(),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_inject" => {
                    self.taken_in_place(call.req_in(2), call.req_out(0))
                        .and_then(|()| {
                            crate::kernels_slang::elemwise::hc::inject(
                                self.ctx,
                                self.placed(call.req_in(0)),
                                self.placed(call.req_in(1)),
                                call.attr(0).as_u32(),
                                self.placed(call.req_out(0)),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.clamp" => {
                    let x = call.req_out(0);
                    let taken = || self.taken_in_place(call.req_in(0), x);
                    if let (Some(lo), Some(hi)) =
                        (call.attr(0).as_opt_f32(), call.attr(1).as_opt_f32())
                    {
                        taken()
                            .and_then(|_| {
                                crate::kernels_slang::elemwise::pointwise::clamp(
                                    self.ctx,
                                    lo,
                                    hi,
                                    self.placed(x),
                                )
                            })
                            .map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                    if let (Some(lo), Some(hi)) = (call.opt_in(1), call.opt_in(2)) {
                        taken()
                            .and_then(|_| {
                                crate::kernels_slang::elemwise::pointwise::clamp_learned(
                                    self.ctx,
                                    self.tensor(lo),
                                    self.tensor(hi),
                                    self.placed(x),
                                )
                            })
                            .map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                }
                "fused.standardize" => {
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|()| {
                            crate::kernels_slang::elemwise::norm::standardize(
                                self.ctx,
                                self.tensor(call.req_in(1)),
                                self.tensor(call.req_in(2)),
                                self.placed(call.req_out(0)),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mul_scalar" | "fused.silu_scaled" => {
                    crate::kernels_slang::elemwise::pointwise::stated(
                        self.ctx,
                        call.attr(0).as_f32(),
                        call.symbol == "fused.silu_scaled",
                        self.placed(call.req_in(0)),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.snake" => {
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|_| {
                            crate::kernels_slang::elemwise::pointwise::snake(
                                self.ctx,
                                self.placed(call.req_out(0)),
                                self.tensor(call.req_in(1)),
                                self.tensor(call.req_in(2)),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.ple_gate" => {
                    crate::kernels_slang::elemwise::hc::ple_gate(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        self.placed(call.req_in(1)),
                        self.placed(call.req_in(2)),
                        call.attr(0).as_u32(),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_rmsnorm_f32" => {
                    crate::kernels_slang::elemwise::hc::rmsnorm_f32(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        call.attr(0).as_f32(),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_collapse" => {
                    crate::kernels_slang::elemwise::hc::collapse(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        self.placed(call.req_in(1)),
                        self.tensor(call.req_in(2)),
                        self.tensor(call.req_in(3)),
                        call.attr(0).as_u32(),
                        call.attr(1).as_f32(),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                // Plain form only; heads form falls through to loop floor.
                "fused.gate_sigmoid_mul" if !call.attr(0).as_bool() => {
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|_| {
                            crate::kernels_slang::elemwise::pointwise::sigmoid_mul(
                                self.ctx,
                                self.placed(call.req_in(1)),
                                self.placed(call.req_out(0)),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_fold" => {
                    crate::kernels_slang::elemwise::hc::fold(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        self.placed(call.req_in(1)),
                        self.placed(call.req_in(2)),
                        self.placed(call.req_in(3)),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.merge_lse" => {
                    crate::kernels_slang::attn::merge::merge_lse(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        self.placed(call.req_in(1)),
                        self.placed(call.req_in(2)),
                        self.placed(call.req_in(3)),
                        call.attr(0).as_u32(),
                        call.attr(1).as_u32(),
                        self.placed(call.req_out(0)),
                        self.placed(call.req_out(1)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.index_layernorm_rope" => {
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|()| {
                            crate::kernels_slang::attn::index::layernorm_rope(
                                self.ctx,
                                self.placed(call.req_out(0)),
                                self.placed(call.req_in(1)),
                                self.tensor(call.req_in(2)),
                                self.tensor(call.req_in(3)),
                                call.attr(0).as_f32(),
                                call.attr(1).as_u32(),
                                call.attr(2).as_f32(),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.index_rope" => {
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|()| {
                            crate::kernels_slang::attn::index::rope(
                                self.ctx,
                                self.placed(call.req_out(0)),
                                self.placed(call.req_in(1)),
                                call.attr(0).as_u32(),
                                call.attr(1).as_u32(),
                                call.attr(2).as_u32(),
                                call.attr(3).as_f32(),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_sigmoid_gate_add" => {
                    let ([routed, shared, gate, y], span) = self.windowed([
                        call.req_in(0),
                        call.req_in(1),
                        call.req_in(2),
                        call.req_out(0),
                    ]);
                    crate::kernels_slang::linear::moe::combine::sigmoid_gate_add(
                        self.ctx, routed, shared, gate, y, span,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.modulate" => {
                    let form = match call.attr(0).as_str() {
                        "scale_shift" => crate::kernels_slang::elemwise::modulate::Form::ScaleShift,
                        "scale" => crate::kernels_slang::elemwise::modulate::Form::Scale,
                        "tanh_gate" => crate::kernels_slang::elemwise::modulate::Form::TanhGate,
                        _ => continue,
                    };
                    let m = call.req_in(1);
                    let lanes = call.opt_in(2);
                    crate::kernels_slang::elemwise::modulate::modulate(
                        self.ctx,
                        form,
                        self.placed(call.req_in(0)),
                        match lanes {
                            Some(_) => self.uncut(m).into(),
                            None => self.placed(m),
                        },
                        lanes.map(|l| self.placed(l)),
                        self.placed(call.req_out(0)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_bias_sum" => {
                    let bias = call.req_in(1);
                    let routes_t = self.tensor(call.req_in(2));
                    // The sum is over a token's routes whole: one pass seats
                    // the bias rows of every expert, or the load is refused.
                    let pairs = routes_t.rows.saturating_mul(routes_t.width);
                    if self.expert_passes(None, Some(bias), pairs) > 1 {
                        return Err(crate::error::kernel(crate::kernels_slang::Error::Backend {
                            op: "linear.moe_bias_sum",
                            detail: "a layer's expert biases past one binding".into(),
                        }));
                    }
                    // (an expert table names a token's experts by its routes, as
                    // the host reads the window's of them)
                    let (bound, span) = self.windowed([
                        call.req_in(0),
                        call.req_in(2),
                        call.req_in(3),
                        call.req_out(0),
                    ]);
                    let [x, routes, weights, y] = bound.map(|t| crate::kernels_slang::Tensor {
                        rows: span.rows,
                        ..t
                    });
                    let r = match self
                        .expert_table(
                            "linear.moe_bias_sum",
                            None,
                            Some(bias),
                            routes_t,
                            (pairs, 0),
                        )
                        .map_err(crate::error::kernel)?
                    {
                        Some((table, _)) => {
                            crate::kernels_slang::linear::moe::combine::bias_sum_tabled(
                                self.ctx, x, &table, routes, weights, y, span.row0,
                            )
                        }
                        None => crate::kernels_slang::linear::moe::combine::bias_sum(
                            self.ctx,
                            x,
                            self.tensor(bias),
                            routes,
                            weights,
                            y,
                            span.row0,
                        ),
                    };
                    r.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.residual_add" => {
                    self.taken_in_place(call.req_in(1), call.req_out(0))
                        .map_err(crate::error::kernel)?;
                    if let Some(g) = call.opt_in(2) {
                        let lanes = call.opt_in(3);
                        crate::kernels_slang::elemwise::modulate::gated_residual_add(
                            self.ctx,
                            self.placed(call.req_out(0)),
                            match lanes {
                                Some(_) => self.uncut(g).into(),
                                None => self.placed(g),
                            },
                            self.placed(call.req_in(0)),
                            lanes.map(|l| self.placed(l)),
                        )
                        .map_err(crate::error::kernel)?;
                    } else {
                        crate::kernels_slang::elemwise::pointwise::residual_add(
                            self.ctx,
                            self.placed(call.req_in(0)),
                            self.placed(call.req_out(0)),
                        )
                        .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
                "fused.add_bias" => {
                    self.taken_in_place(call.req_in(0), call.req_out(0))
                        .and_then(|_| {
                            crate::kernels_slang::elemwise::pointwise::add_bias(
                                self.ctx,
                                self.tensor(call.req_in(1)),
                                self.placed(call.req_out(0)),
                            )
                        })
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.gdn_gates" => {
                    self.gdn_gates_op(
                        call.req_in(0),
                        call.req_in(1),
                        call.req_in(2),
                        call.req_out(0),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_gates" => {
                    crate::kernels_slang::elemwise::hc::gates(
                        self.ctx,
                        self.placed(call.req_in(0)),
                        self.placed(call.req_in(1)),
                        self.tensor(call.req_in(2)),
                        self.tensor(call.req_in(3)),
                        call.attr(0).as_bool(),
                        call.attr(1).as_u32(),
                        call.attr(2).as_f32(),
                        call.attr(3).as_f32(),
                        call.attr(4).as_u32(),
                        self.placed(call.req_out(0)),
                        self.placed(call.req_out(1)),
                        self.placed(call.req_out(2)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.glu" => {
                    let act = match call.attr(0).as_str() {
                        "swiglu" => poem_ir::GluAct::Swiglu,
                        "swiglu_alpha" => poem_ir::GluAct::SwigluAlpha {
                            alpha: call.attr(1).as_f32(),
                        },
                        "geglu_tanh" => poem_ir::GluAct::GegluTanh,
                        "situ" => poem_ir::GluAct::Situ {
                            beta: call.attr(1).as_f32(),
                            up_cap: call.attr(2).as_opt_f32(),
                        },
                        _ => continue,
                    };
                    let m = poem_ir::GluMatch {
                        packed: call.opt_in(0),
                        gate: call.opt_in(1),
                        up: call.opt_in(2),
                        weights: call.opt_in(3),
                        intermediate: call.attr(4).as_u32(),
                        act,
                        limit: call.attr(3).as_opt_f32(),
                        y: call.req_out(0),
                    };
                    self.glu_op(&m).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.layernorm" => {
                    let m = poem_ir::LayernormMatch {
                        x: call.req_in(0),
                        weight: call.opt_in(1),
                        bias: call.opt_in(2),
                        eps: call.attr(0).as_f32(),
                        y: call.req_out(0),
                    };
                    self.layernorm_op(&m).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.rmsnorm_gated" => {
                    let act = match call.attr(2).as_str() {
                        "silu" => poem_ir::GateActivation::Silu,
                        "sigmoid" => poem_ir::GateActivation::Sigmoid,
                        _ => continue,
                    };
                    let m = poem_ir::RmsnormGatedMatch {
                        x: call.req_in(0),
                        gate: call.req_in(1),
                        weight: call.opt_in(2),
                        head_dim: call.attr(1).as_u32(),
                        eps: call.attr(0).as_f32(),
                        act,
                        y: call.req_out(0),
                    };
                    self.rmsnorm_gated_op(&m).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.rmsnorm" => {
                    let weight = match (call.opt_in(1), call.attr(0).as_bool()) {
                        (None, _) => poem_ir::NormWeight::None,
                        (Some(w), false) => poem_ir::NormWeight::Scale(w),
                        (Some(w), true) => poem_ir::NormWeight::PlusOne(w),
                    };
                    let axis = match call.attr(2).as_str() {
                        "row" => poem_ir::NormAxis::Row,
                        "per_head" => poem_ir::NormAxis::Head(call.attr(3).as_u32()),
                        "grouped" => poem_ir::NormAxis::Group(call.attr(3).as_u32()),
                        _ => continue,
                    };
                    let m = poem_ir::RmsnormMatch {
                        x: call.req_in(0),
                        weight,
                        axis,
                        eps: call.attr(1).as_f32(),
                        y: call.req_out(0),
                    };
                    self.rmsnorm_op(&m).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.res_blend" => {
                    let block_count = call.attr(1).as_u32() as usize;
                    let blocks = (0..block_count).map(|i| call.req_in(3 + i)).collect();
                    let m = poem_ir::ResBlendMatch {
                        prefix: call.req_in(0),
                        blocks,
                        weight: call.req_in(1),
                        proj: call.req_in(2),
                        eps: call.attr(0).as_f32(),
                        y: call.req_out(0),
                    };
                    self.res_blend_op(&m).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                _ => {}
            }
        }
        Ok(false)
    }
}

impl<B: GpuApi> poem_exec::DispatchConv for Run<'_, B> {
    fn dispatch(&mut self, op: &poem_ir::Conv) -> Result<(), KernelError> {
        self.conv(op).map_err(crate::error::kernel)
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn try_conv_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
    ) -> Result<bool, crate::kernels_slang::Error> {
        let is_vulkan = matches!(
            self.ctx.target(),
            crate::kernels_slang::encode::Target::Spirv
        );
        let packs = crate::plugins::builtin_packs(is_vulkan);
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
        packs.try_dispatch_primitive(self, &call, 0).map_err(|e| {
            crate::kernels_slang::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    fn conv(&mut self, op: &poem_ir::Conv) -> Result<(), crate::kernels_slang::Error> {
        use crate::kernels_slang::conv::{cache, conv3d, group_norm, resample, rule, windows};
        use poem_ir::Conv;
        let no_records = || crate::kernels_slang::Error::Backend {
            op: op.name(),
            detail: "no lane of this fire carries a clip whose frames it keeps".into(),
        };
        let ctx = self.ctx;
        match op {
            Conv::Grid { grid, rule, y } => {
                let (kind, a, b, c, d, flag) = match *rule {
                    poem_ir::GridRule::Conv {
                        k,
                        stride,
                        pad,
                        pad_back,
                        causal_t,
                    } => (0u32, k, stride, pad, pad_back, u32::from(causal_t)),
                    poem_ir::GridRule::Upsample {
                        factor,
                        keep_first_frame,
                    } => (
                        1,
                        factor,
                        [0; 3],
                        [0; 3],
                        [0; 3],
                        u32::from(keep_first_frame),
                    ),
                    poem_ir::GridRule::Shuffle { r, trim_t } => {
                        (2, r, [0; 3], [0; 3], [0; 3], trim_t)
                    }
                    poem_ir::GridRule::Unshuffle { r } => (3, r, [0; 3], [0; 3], [0; 3], 0),
                    poem_ir::GridRule::AvgDown { factor } => (4, factor, [0; 3], [0; 3], [0; 3], 0),
                };
                if self.try_conv_primitive(
                    "conv.grid",
                    vec![Some(*grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(kind),
                        poem_ir::BoundAttr::U32(a[0]),
                        poem_ir::BoundAttr::U32(a[1]),
                        poem_ir::BoundAttr::U32(a[2]),
                        poem_ir::BoundAttr::U32(b[0]),
                        poem_ir::BoundAttr::U32(b[1]),
                        poem_ir::BoundAttr::U32(b[2]),
                        poem_ir::BoundAttr::U32(c[0]),
                        poem_ir::BoundAttr::U32(c[1]),
                        poem_ir::BoundAttr::U32(c[2]),
                        poem_ir::BoundAttr::U32(d[0]),
                        poem_ir::BoundAttr::U32(d[1]),
                        poem_ir::BoundAttr::U32(d[2]),
                        poem_ir::BoundAttr::U32(flag),
                    ],
                )? {
                    return Ok(());
                }
                rule::derive_grid(
                    ctx,
                    self.placed(*grid),
                    match *rule {
                        poem_ir::GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        } => rule::GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        },
                        poem_ir::GridRule::Upsample {
                            factor,
                            keep_first_frame,
                        } => rule::GridRule::Upsample {
                            factor,
                            keep_first_frame,
                        },
                        poem_ir::GridRule::Shuffle { r, trim_t } => {
                            rule::GridRule::Shuffle { r, trim_t }
                        }
                        poem_ir::GridRule::Unshuffle { r } => rule::GridRule::Unshuffle { r },
                        poem_ir::GridRule::AvgDown { factor } => rule::GridRule::AvgDown { factor },
                    },
                    self.placed(*y),
                    self.grid_base(*y, *y)?,
                )
            }
            Conv::Conv3d {
                x,
                grid,
                w,
                bias,
                k,
                stride,
                pad,
                pad_back,
                causal_t,
                pad_mode,
                dilation,
                depthwise,
                cache: state,
                y_grid,
                y,
            } => {
                let kept = state
                    .map(|state| self.kept_frames(state).ok_or_else(no_records))
                    .transpose()?;
                // (the pack's convolutions keep no frames)
                if kept.is_none()
                    && self.try_conv_primitive(
                        "conv.conv3d",
                        vec![Some(*x), Some(*grid), Some(*w), *bias, Some(*y_grid)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(k[0]),
                            poem_ir::BoundAttr::U32(k[1]),
                            poem_ir::BoundAttr::U32(k[2]),
                            poem_ir::BoundAttr::U32(stride[0]),
                            poem_ir::BoundAttr::U32(stride[1]),
                            poem_ir::BoundAttr::U32(stride[2]),
                            poem_ir::BoundAttr::U32(pad[0]),
                            poem_ir::BoundAttr::U32(pad[1]),
                            poem_ir::BoundAttr::U32(pad[2]),
                            poem_ir::BoundAttr::Bool(*causal_t),
                            poem_ir::BoundAttr::U32(poem_ir::PadMode::replicating(*pad_mode)),
                            poem_ir::BoundAttr::U32(poem_ir::PadMode::reflecting(*pad_mode)),
                            poem_ir::BoundAttr::U32(dilation[0]),
                            poem_ir::BoundAttr::U32(dilation[1]),
                            poem_ir::BoundAttr::U32(dilation[2]),
                            poem_ir::BoundAttr::Bool(*depthwise),
                            poem_ir::BoundAttr::Bool(true),
                        ],
                    )?
                {
                    return Ok(());
                }
                conv3d::conv3d(
                    ctx,
                    self.placed(*x),
                    self.placed(*grid),
                    self.tensor(*w),
                    bias.map(|id| self.tensor(id)),
                    conv3d::Conv3d {
                        k: *k,
                        stride: *stride,
                        pad: *pad,
                        pad_back: *pad_back,
                        causal_t: *causal_t,
                        pad_mode: *pad_mode,
                        dilation: *dilation,
                        depthwise: *depthwise,
                    },
                    self.placed(*y_grid),
                    self.placed(*y),
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
                    kept.as_ref(),
                )?;
                kept.map_or(Ok(()), |state| {
                    cache::cache_store(
                        ctx,
                        self.placed(*x),
                        self.placed(*grid),
                        pad[0],
                        &state,
                        self.grid_base(*grid, *x)?,
                    )
                })
            }
            Conv::GroupNorm {
                x,
                grid,
                groups,
                weight,
                bias,
                eps,
                silu,
                y,
            } => {
                let ([boxes], clips) = self.windowed([*grid]);
                if self.try_conv_primitive(
                    "conv.group_norm",
                    vec![Some(*x), Some(*grid), Some(*weight), Some(*bias)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*groups),
                        poem_ir::BoundAttr::F32(*eps),
                        poem_ir::BoundAttr::Bool(*silu),
                        poem_ir::BoundAttr::U32(clips.row0),
                    ],
                )? {
                    return Ok(());
                }
                let ([tx, ty], window) = self.windowed([*x, *y]);
                let held = clips.rows;
                let (partials, stats) = self.spatial_moments(held, *groups).ok_or_else(|| {
                    crate::kernels_slang::Error::Backend {
                        op: "conv.group_norm",
                        detail: format!(
                            "this load reserved no moment plane for {held} clip(s) at \
                             {groups} group(s)"
                        ),
                    }
                })?;
                group_norm::group_norm(
                    ctx,
                    tx,
                    boxes,
                    *groups,
                    self.tensor(*weight),
                    self.tensor(*bias),
                    *eps,
                    *silu,
                    partials,
                    stats,
                    ty,
                    self.grid_base(*grid, *x)?,
                    window,
                    clips,
                )
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => {
                if self.try_conv_primitive(
                    "conv.upsample",
                    vec![Some(*x), Some(*grid), Some(*y_grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(factor[0]),
                        poem_ir::BoundAttr::U32(factor[1]),
                        poem_ir::BoundAttr::U32(factor[2]),
                        poem_ir::BoundAttr::Bool(*keep_first_frame),
                    ],
                )? {
                    return Ok(());
                }
                resample::upsample_nearest(
                    ctx,
                    self.placed(*x),
                    self.placed(*grid),
                    *factor,
                    *keep_first_frame,
                    self.placed(*y_grid),
                    self.placed(*y),
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
                )
            }
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => {
                if self.try_conv_primitive(
                    "conv.pixel_shuffle",
                    vec![Some(*x), Some(*grid), Some(*y_grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(r[0]),
                        poem_ir::BoundAttr::U32(r[1]),
                        poem_ir::BoundAttr::U32(r[2]),
                        poem_ir::BoundAttr::U32(*trim_t),
                    ],
                )? {
                    return Ok(());
                }
                resample::pixel_shuffle(
                    ctx,
                    self.placed(*x),
                    self.placed(*grid),
                    *r,
                    *trim_t,
                    self.placed(*y_grid),
                    self.placed(*y),
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
                )
            }
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => {
                if self.try_conv_primitive(
                    "conv.pixel_unshuffle",
                    vec![Some(*x), Some(*grid), Some(*y_grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(r[0]),
                        poem_ir::BoundAttr::U32(r[1]),
                        poem_ir::BoundAttr::U32(r[2]),
                    ],
                )? {
                    return Ok(());
                }
                resample::pixel_unshuffle(
                    ctx,
                    self.placed(*x),
                    self.placed(*grid),
                    *r,
                    self.placed(*y_grid),
                    self.placed(*y),
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
                )
            }
            Conv::AvgDown {
                x,
                grid,
                factor,
                group,
                y_grid,
                y,
            } => {
                if self.try_conv_primitive(
                    "conv.avg_down",
                    vec![Some(*x), Some(*grid), Some(*y_grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(factor[0]),
                        poem_ir::BoundAttr::U32(factor[1]),
                        poem_ir::BoundAttr::U32(factor[2]),
                        poem_ir::BoundAttr::U32(*group),
                    ],
                )? {
                    return Ok(());
                }
                resample::avg_down(
                    ctx,
                    self.placed(*x),
                    self.placed(*grid),
                    *factor,
                    *group,
                    self.placed(*y_grid),
                    self.placed(*y),
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
                )
            }
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => {
                if self.try_conv_primitive(
                    "conv.patchify",
                    vec![Some(*x), Some(*grid), Some(*tgrid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(p[0]),
                        poem_ir::BoundAttr::U32(p[1]),
                        poem_ir::BoundAttr::U32(p[2]),
                    ],
                )? {
                    return Ok(());
                }
                resample::pixel_unshuffle(
                    ctx,
                    self.placed(*x),
                    self.placed(*grid),
                    *p,
                    self.placed(*tgrid),
                    self.placed(*y),
                    [self.grid_base(*grid, *x)?, self.grid_base(*tgrid, *y)?],
                )
            }
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => {
                if self.try_conv_primitive(
                    "conv.unpatchify",
                    vec![Some(*x), Some(*tgrid), Some(*grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(p[0]),
                        poem_ir::BoundAttr::U32(p[1]),
                        poem_ir::BoundAttr::U32(p[2]),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                resample::pixel_shuffle(
                    ctx,
                    self.placed(*x),
                    self.placed(*tgrid),
                    *p,
                    0,
                    self.placed(*grid),
                    self.placed(*y),
                    [self.grid_base(*tgrid, *x)?, self.grid_base(*grid, *y)?],
                )
            }
            // (an adapter corrects a clip's rows on Metal alone)
            Conv::OfClip { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: "conv.of_clip" })
            }
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => {
                let ([boxes], clips) = self.windowed([*tgrid]);
                if self.try_conv_primitive(
                    "conv.cells",
                    vec![Some(*tgrid), Some(*positions)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*axis),
                        poem_ir::BoundAttr::U32(clips.row0),
                    ],
                )? {
                    return Ok(());
                }
                let ([at, ty], window) = self.windowed([*positions, *y]);
                rule::cells(
                    ctx,
                    boxes,
                    clips,
                    at,
                    *axis,
                    ty,
                    self.grid_base(*tgrid, *y)?,
                    window,
                )
            }
            Conv::MaxDown {
                x,
                grid,
                factor,
                y_grid,
                y,
            } => resample::max_down(
                ctx,
                self.placed(*x),
                self.placed(*grid),
                *factor,
                self.placed(*y_grid),
                self.placed(*y),
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::ResizeBilinear {
                x,
                grid,
                align_corners,
                y_grid,
                y,
            } => resample::resize_bilinear(
                ctx,
                self.placed(*x),
                self.placed(*grid),
                *align_corners,
                self.placed(*y_grid),
                self.placed(*y),
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::CacheStore {
                x,
                grid,
                frames,
                cache: state,
                ..
            } => cache::cache_store(
                ctx,
                self.placed(*x),
                self.placed(*grid),
                *frames,
                &self.kept_frames(*state).ok_or_else(no_records)?,
                self.grid_base(*grid, *x)?,
            ),
            Conv::Windows {
                x,
                grid,
                tiling,
                y,
                indptr,
            } => windows::windows(
                ctx,
                self.placed(*x),
                self.placed(*grid),
                tiling.size,
                self.placed(*y),
                self.placed(*indptr),
                self.grid_base(*grid, *x)?,
            ),
            Conv::Unwindows { x, grid, tiling, y } => windows::unwindows(
                ctx,
                self.placed(*x),
                self.placed(*grid),
                tiling.size,
                self.placed(*y),
                self.grid_base(*grid, *y)?,
            ),
        }
    }
}

impl<B: GpuApi> poem_exec::DispatchProbe for Run<'_, B> {
    fn probe(&mut self, node: &poem_ir::Node) {
        self.split_at(node);
    }
}
