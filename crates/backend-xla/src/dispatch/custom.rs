use crate::lower::stablehlo::conv;
use crate::lower::stablehlo::linear::moe::ExpertGlu;
use poem_exec::{DispatchConv, DispatchFused, DispatchProbe, KernelError};
use poem_ir::{BoundCall, Conv, GateActivation, GluAct, GridRule, NormAxis, NormWeight, Operands};

use crate::run::Run;

fn parse_glu_act(call: &BoundCall, base: usize) -> Option<GluAct> {
    match call.attr(base).as_str() {
        "swiglu" => Some(GluAct::Swiglu),
        "swiglu_alpha" => Some(GluAct::SwigluAlpha {
            alpha: call.attr(base + 1).as_f32(),
        }),
        "geglu_tanh" => Some(GluAct::GegluTanh),
        "situ" => Some(GluAct::Situ {
            beta: call.attr(base + 1).as_f32(),
            up_cap: call.attr(base + 2).as_opt_f32(),
        }),
        _ => None,
    }
}

impl DispatchFused for Run<'_> {
    fn cover(
        &mut self,
        _trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        for cand in &cover.candidates {
            let Some(call) = cand.call.as_ref() else {
                continue;
            };
            match call.symbol.as_str() {
                "fused.lora_shrink_expand" => {
                    self.ctx().scope("fused.lora_shrink_expand");
                    let x = call.req_in(0);
                    let bank_a = call.req_in(1);
                    let bank_b = call.req_in(2);
                    let routes = call.req_in(3);
                    let y = call.req_in(4);
                    let y_out = call.req_out(0);
                    let scaling = call.attr(0).as_f32();
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(x))?;
                        let routes_v = l.read(self.tensor(routes))?;
                        let bank_a_v =
                            self.gather_adapter_plane(bank_a, "fused.lora_shrink_expand", l)?;
                        let bank_b_v =
                            self.gather_adapter_plane(bank_b, "fused.lora_shrink_expand", l)?;
                        let y_v = l.read(self.tensor(y))?;
                        let o_y = self.tensor(y_out);
                        if let Some(v) = crate::lower::stablehlo::linear::lora::correct(
                            l.f(),
                            x_v,
                            bank_a_v,
                            bank_b_v,
                            routes_v,
                            y_v,
                            scaling,
                        )? {
                            l.land(o_y, v)?;
                        }
                        Ok(())
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.softcap" => {
                    self.ctx().scope("fused.softcap");
                    crate::lower::attn::logit_softcap(
                        self.ctx(),
                        self.tensor(call.req_in(0)),
                        call.attr(0).as_f32(),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mla_latents" => {
                    self.ctx().scope("fused.mla_latents");
                    crate::lower::attn::mla::latents(
                        self.ctx(),
                        self.tensor(call.req_in(0)),
                        self.tensor(call.req_in(1)),
                        call.attr(1).as_f32(),
                        call.attr(0).as_u32(),
                        self.tensor(call.req_out(0)),
                        self.tensor(call.req_out(1)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mla_latents_rope" => {
                    self.ctx().scope("fused.mla_latents_rope");
                    crate::lower::attn::mla::latents_rope(
                        self.ctx(),
                        self.tensor(call.req_in(0)),
                        self.tensor(call.req_in(1)),
                        self.tensor(call.req_in(2)),
                        call.attr(1).as_f32(),
                        call.attr(0).as_u32(),
                        call.attr(2).as_u32(),
                        call.attr(4).as_f32(),
                        self.tensor(call.req_out(0)),
                        self.tensor(call.req_out(1)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_mix" => {
                    self.ctx().scope("fused.hc_mix");
                    let streams = call.attr(0).as_u32();
                    crate::lower::lower(self.ctx(), |l| {
                        let gates_v = l.read(self.tensor(call.req_in(0)))?;
                        let normed_v = l.read(self.tensor(call.req_in(1)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::hc::mix(
                            l.f(),
                            gates_v,
                            normed_v,
                            streams,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_inject" => {
                    self.ctx().scope("fused.hc_inject");
                    let streams = call.attr(0).as_u32();
                    crate::lower::lower(self.ctx(), |l| {
                        let gates_v = l.read(self.tensor(call.req_in(1)))?;
                        let o_v = l.read(self.tensor(call.req_in(0)))?;
                        let hyper_v = l.read(self.tensor(call.req_in(2)))?;
                        let o_out = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::hc::inject(
                            l.f(),
                            o_v,
                            gates_v,
                            streams,
                            hyper_v,
                        )?;
                        l.land(o_out, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.clamp" => {
                    self.ctx().scope("fused.clamp");
                    if let (Some(lo), Some(hi)) =
                        (call.attr(0).as_opt_f32(), call.attr(1).as_opt_f32())
                    {
                        crate::lower::lower(self.ctx(), |l| {
                            let x_v = l.read(self.tensor(call.req_in(0)))?;
                            let o_y = self.tensor(call.req_out(0));
                            let v =
                                crate::lower::stablehlo::elemwise::clip::clamp(l.f(), lo, hi, x_v)?;
                            l.land(o_y, v)
                        })
                        .map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                    if let (Some(lo), Some(hi)) = (call.opt_in(1), call.opt_in(2)) {
                        crate::lower::lower(self.ctx(), |l| {
                            let x_v = l.read(self.tensor(call.req_in(0)))?;
                            let lo_v = l.read(self.tensor(lo))?;
                            let hi_v = l.read(self.tensor(hi))?;
                            let o_y = self.tensor(call.req_out(0));
                            let v = crate::lower::stablehlo::elemwise::clip::clamp_learned(
                                l.f(),
                                lo_v,
                                hi_v,
                                x_v,
                            )?;
                            l.land(o_y, v)
                        })
                        .map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                }
                "fused.standardize" => {
                    self.ctx().scope("fused.standardize");
                    crate::lower::lower(self.ctx(), |l| {
                        let bias_v = l.read(self.tensor(call.req_in(1)))?;
                        let scale_v = l.read(self.tensor(call.req_in(2)))?;
                        let out_v = l.read(self.tensor(call.req_in(0)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::norm::standardize(
                            l.f(),
                            bias_v,
                            scale_v,
                            out_v,
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.ple_gate" => {
                    self.ctx().scope("fused.ple_gate");
                    let streams = call.attr(0).as_u32();
                    crate::lower::lower(self.ctx(), |l| {
                        let value_v = l.read(self.tensor(call.req_in(2)))?;
                        let key_v = l.read(self.tensor(call.req_in(0)))?;
                        let query_v = l.read(self.tensor(call.req_in(1)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::hc::ple_gate(
                            l.f(),
                            key_v,
                            query_v,
                            value_v,
                            streams,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_rmsnorm_f32" => {
                    self.ctx().scope("fused.hc_rmsnorm_f32");
                    let eps = call.attr(0).as_f32();
                    crate::lower::lower(self.ctx(), |l| {
                        let streams_v = l.read(self.tensor(call.req_in(0)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::hc::rmsnorm_f32(
                            l.f(),
                            streams_v,
                            eps,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_collapse" => {
                    self.ctx().scope("fused.hc_collapse");
                    let stream_count = call.attr(0).as_u32();
                    let hc_eps = call.attr(1).as_f32();
                    crate::lower::lower(self.ctx(), |l| {
                        let mixes_v = l.read(self.tensor(call.req_in(0)))?;
                        let streams_v = l.read(self.tensor(call.req_in(1)))?;
                        let scale_v = l.read(self.tensor(call.req_in(2)))?;
                        let base_v = l.read(self.tensor(call.req_in(3)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::hc::collapse(
                            l.f(),
                            mixes_v,
                            streams_v,
                            scale_v,
                            base_v,
                            stream_count,
                            hc_eps,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.gate_sigmoid_mul" => {
                    self.ctx().scope("fused.gate_sigmoid_mul");
                    let x_t = self.tensor(call.req_in(0));
                    let gate_t = self.tensor(call.req_in(1));
                    let o_y = self.tensor(call.req_out(0));
                    if call.attr(0).as_bool() {
                        let head_dim = x_t.width / gate_t.width;
                        let scale = call.attr(1).as_f32();
                        crate::lower::lower(self.ctx(), |l| {
                            let gate_v = l.read(gate_t)?;
                            let x_v = l.read(x_t)?;
                            let v = crate::lower::stablehlo::elemwise::gate::sigmoid_mul_heads(
                                l.f(),
                                gate_v,
                                head_dim,
                                scale,
                                x_v,
                            )?;
                            l.land(o_y, v)
                        })
                        .map_err(crate::error::kernel)?;
                    } else {
                        crate::lower::lower(self.ctx(), |l| {
                            let gate_v = l.read(gate_t)?;
                            let x_v = l.read(x_t)?;
                            let v = crate::lower::stablehlo::elemwise::gate::sigmoid_mul(
                                l.f(),
                                gate_v,
                                x_v,
                            )?;
                            l.land(o_y, v)
                        })
                        .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
                "fused.hc_fold" => {
                    self.ctx().scope("fused.hc_fold");
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(call.req_in(0)))?;
                        let post_mix_v = l.read(self.tensor(call.req_in(2)))?;
                        let comb_mix_v = l.read(self.tensor(call.req_in(3)))?;
                        let streams_v = l.read(self.tensor(call.req_in(1)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::hc::fold(
                            l.f(),
                            x_v,
                            streams_v,
                            post_mix_v,
                            comb_mix_v,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.merge_lse" => {
                    self.ctx().scope("fused.merge_lse");
                    crate::lower::attn::merge_lse(
                        self.ctx(),
                        self.tensor(call.req_in(0)),
                        self.tensor(call.req_in(1)),
                        self.tensor(call.req_in(2)),
                        self.tensor(call.req_in(3)),
                        call.attr(0).as_u32(),
                        call.attr(1).as_u32(),
                        self.tensor(call.req_out(0)),
                        self.tensor(call.req_out(1)),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.index_layernorm_rope" => {
                    self.ctx().scope("fused.index_layernorm_rope");
                    let eps = call.attr(0).as_f32();
                    let rope_dim = call.attr(1).as_u32();
                    let theta = call.attr(2).as_f32();
                    crate::lower::lower(self.ctx(), |l| {
                        let kv = l.read(self.tensor(call.req_in(0)))?;
                        let pv = l.read(self.tensor(call.req_in(1)))?;
                        let wv = l.read(self.tensor(call.req_in(2)))?;
                        let bv = l.read(self.tensor(call.req_in(3)))?;
                        let o_k = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::attn::index::layernorm_rope(
                            l.f(),
                            kv,
                            pv,
                            wv,
                            bv,
                            eps,
                            rope_dim,
                            theta,
                        )?;
                        l.land(o_k, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.index_rope" => {
                    self.ctx().scope("fused.index_rope");
                    let heads = call.attr(0).as_u32();
                    let head_dim = call.attr(1).as_u32();
                    let rope_dim = call.attr(2).as_u32();
                    let theta = call.attr(3).as_f32();
                    crate::lower::lower(self.ctx(), |l| {
                        let qv = l.read(self.tensor(call.req_in(0)))?;
                        let pv = l.read(self.tensor(call.req_in(1)))?;
                        let o_q = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::attn::index::rope(
                            l.f(),
                            qv,
                            pv,
                            heads,
                            head_dim,
                            rope_dim,
                            theta,
                        )?;
                        l.land(o_q, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.matmul_glu" => {
                    if call.opt_in(2).is_none()
                        && call.opt_in(3).is_none()
                        && call.attr(5).as_opt_str().is_none()
                        && call.attr(3).as_opt_f32().is_none()
                        && let Some(glu) = parse_glu_act(call, 0)
                    {
                        self.ctx().scope("fused.matmul_glu");
                        if self.glu_gemm(
                            call.req_in(0),
                            call.req_in(1),
                            call.attr(4).as_u32(),
                            glu,
                            call.req_out(0),
                        )? {
                            return Ok(true);
                        }
                    }
                }
                "fused.residual_add" => {
                    self.ctx().scope("fused.residual_add");
                    let x = call.req_in(0);
                    let y = call.req_in(1);
                    let y_out = call.req_out(0);
                    if let Some(g) = call.opt_in(2) {
                        let lane_of_row = call.opt_in(3);
                        let r = self.tensor(y);
                        let o_r_out = self.tensor(y_out);
                        crate::lower::lower(self.ctx(), |l| {
                            let r_v = l.read(r)?;
                            let g_v = l.read(self.per_lane(g, lane_of_row))?;
                            let y_v = l.read(self.tensor(x))?;
                            let lane_of_row_v =
                                l.read_opt(lane_of_row.map(|lanes| self.tensor(lanes)))?;
                            let v = crate::lower::stablehlo::elemwise::act::gated_residual_add(
                                l.f(),
                                r_v,
                                g_v,
                                y_v,
                                lane_of_row_v,
                                o_r_out.landing(),
                            )?;
                            l.land(o_r_out, v)
                        })
                        .map_err(crate::error::kernel)?;
                    } else {
                        let (x_t, y_t, out_t) =
                            (self.tensor(x), self.tensor(y), self.tensor(y_out));
                        // Two voxel values over the same clips may be laid at
                        // different ceilings (a stride halves no more than its
                        // clip's rows): past the shorter, neither holds a row.
                        let rows = x_t.rows.min(y_t.rows);
                        let [x_t, y_t, out_t] =
                            [x_t, y_t, out_t].map(|t| self.handles().cut(t, 0, rows));
                        crate::lower::lower(self.ctx(), |l| {
                            let x_v = l.read(x_t)?;
                            let y_v = l.read(y_t)?;
                            let v = crate::lower::stablehlo::elemwise::norm::residual_add(
                                l.f(),
                                x_v,
                                y_v,
                            )?;
                            l.land(out_t, v)
                        })
                        .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
                "fused.add_bias" => {
                    self.ctx().scope("fused.add_bias");
                    crate::lower::lower(self.ctx(), |l| {
                        let bias_v = l.read(self.tensor(call.req_in(1)))?;
                        let out_v = l.read(self.tensor(call.req_in(0)))?;
                        let o_out = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::elemwise::norm::add_bias(
                            l.f(),
                            bias_v,
                            out_v,
                        )?;
                        l.land(o_out, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.gdn_gates" => {
                    self.ctx().scope("fused.gdn_gates");
                    let ba = call.req_in(0);
                    let dt_bias = call.req_in(1);
                    let a_log = call.req_in(2);
                    let gates = call.req_out(0);
                    if let Some(seat) = self.rs_seat() {
                        const OP: &str = "ssm.gdn_gates";
                        let ext_ba = self
                            .rs_extend(OP, &seat, ba)
                            .map_err(crate::error::kernel)?;
                        let ext_gates = self
                            .rs_out(OP, &seat, gates)
                            .map_err(crate::error::kernel)?;
                        self.gdn_prep(ext_ba, dt_bias, a_log, ext_gates)
                            .map_err(crate::error::kernel)?;
                        self.rs_land(OP, &seat, ext_gates, gates)
                            .map_err(crate::error::kernel)?;
                    } else {
                        self.gdn_prep(self.tensor(ba), dt_bias, a_log, self.tensor(gates))
                            .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
                "fused.hc_gates" => {
                    self.ctx().scope("fused.hc_gates");
                    let comb = !call.attr(0).as_bool();
                    let stream_count = call.attr(1).as_u32();
                    let gate_eps = call.attr(2).as_f32();
                    let alpha = call.attr(3).as_f32();
                    let sinkhorn = call.attr(4).as_u32();
                    crate::lower::lower(self.ctx(), |l| {
                        let normed_v = l.read(self.tensor(call.req_in(0)))?;
                        let scale_v = l.read(self.tensor(call.req_in(2)))?;
                        let base_v = l.read(self.tensor(call.req_in(3)))?;
                        let streams_v = l.read(self.tensor(call.req_in(1)))?;
                        let o_x = self.tensor(call.req_out(0));
                        let o_post_mix = self.tensor(call.req_out(1));
                        let o_comb_mix = self.tensor(call.req_out(2));
                        let (v0, v1, v2) = crate::lower::stablehlo::elemwise::hc::gates_with(
                            l.f(),
                            normed_v,
                            streams_v,
                            scale_v,
                            base_v,
                            stream_count,
                            gate_eps,
                            alpha,
                            sinkhorn,
                            comb,
                            o_x.landing(),
                            o_post_mix.landing(),
                            o_comb_mix.landing(),
                        )?;
                        l.land(o_post_mix, v0)?;
                        l.land(o_comb_mix, v1)?;
                        l.land(o_x, v2)?;
                        Ok(())
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.modulate" => {
                    use crate::lower::stablehlo::elemwise::act::Form;
                    let form = match call.attr(0).as_str() {
                        "scale_shift" => Form::ScaleShift,
                        "scale" => Form::Scale,
                        "tanh_gate" => Form::TanhGate,
                        _ => continue,
                    };
                    self.ctx().scope("fused.modulate");
                    let x = call.req_in(0);
                    let m = call.req_in(1);
                    let lanes = call.opt_in(2);
                    let y = call.req_out(0);
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(x))?;
                        let m_v = l.read(self.per_lane(m, lanes))?;
                        let lanes_v = l.read_opt(lanes.map(|id| self.tensor(id)))?;
                        let o_y = self.tensor(y);
                        let v = crate::lower::stablehlo::elemwise::act::modulate(
                            l.f(),
                            form,
                            x_v,
                            m_v,
                            lanes_v,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_bias_sum" => {
                    self.ctx().scope("fused.moe_bias_sum");
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(call.req_in(0)))?;
                        let bias_v = l.read(self.tensor(call.req_in(1)))?;
                        let routes_v = l.read(self.tensor(call.req_in(2)))?;
                        let weights_v = l.read(self.tensor(call.req_in(3)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::linear::moe::bias_sum(
                            l.f(),
                            x_v,
                            bias_v,
                            routes_v,
                            weights_v,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.relu2" => {
                    self.ctx().scope("fused.relu2");
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(call.req_in(0)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v =
                            crate::lower::stablehlo::linear::mlp::relu2(l.f(), x_v, o_y.landing())?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_sigmoid_gate_add" => {
                    self.ctx().scope("fused.moe_sigmoid_gate_add");
                    crate::lower::lower(self.ctx(), |l| {
                        let routed_v = l.read(self.tensor(call.req_in(0)))?;
                        let shared_v = l.read(self.tensor(call.req_in(1)))?;
                        let gate_v = l.read(self.tensor(call.req_in(2)))?;
                        let o_y = self.tensor(call.req_out(0));
                        let v = crate::lower::stablehlo::linear::moe::sigmoid_gate_add(
                            l.f(),
                            routed_v,
                            shared_v,
                            gate_v,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_experts" => {
                    self.ctx().scope("fused.moe_experts");
                    if self.moe_experts(call)? {
                        return Ok(true);
                    }
                }
                "fused.glu" => {
                    let Some(act) = parse_glu_act(call, 0) else {
                        continue;
                    };
                    self.ctx().scope("fused.glu");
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
                    self.ctx().scope("fused.layernorm");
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
                        "silu" => GateActivation::Silu,
                        "sigmoid" => GateActivation::Sigmoid,
                        _ => continue,
                    };
                    self.ctx().scope("fused.rmsnorm_gated");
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
                "fused.norm_gate" => {
                    let next = match (call.opt_in(4), call.attr(2).as_opt_f32(), call.opt_out(1)) {
                        (Some(weight), Some(eps), Some(y)) => Some(poem_ir::NormGateNext {
                            weight,
                            eps,
                            plus_one: call.attr(3).as_bool(),
                            y,
                        }),
                        _ => None,
                    };
                    self.ctx().scope("fused.norm_gate");
                    let m = poem_ir::NormGateMatch {
                        x: call.req_in(0),
                        scale: call.opt_in(1),
                        res: call.opt_in(2),
                        gate: call.opt_in(3),
                        eps: call.attr(0).as_f32(),
                        temperature: call.attr(1).as_f32(),
                        y: call.req_out(0),
                        next,
                    };
                    self.norm_gate_op(&m).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.res_blend" => {
                    let block_count = call.attr(1).as_u32() as usize;
                    let blocks = (0..block_count).map(|i| call.req_in(3 + i)).collect();
                    self.ctx().scope("fused.res_blend");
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
                "fused.rmsnorm" => {
                    let plus_one = call.attr(0).as_bool();
                    let weight = match (call.opt_in(1), plus_one) {
                        (None, _) => NormWeight::None,
                        (Some(w), false) => NormWeight::Scale(w),
                        (Some(w), true) => NormWeight::PlusOne(w),
                    };
                    let axis = match call.attr(2).as_str() {
                        "row" => NormAxis::Row,
                        "per_head" => NormAxis::Head(call.attr(3).as_u32()),
                        "grouped" => NormAxis::Group(call.attr(3).as_u32()),
                        _ => continue,
                    };
                    self.ctx().scope("fused.rmsnorm");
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
                _ => {}
            }
        }
        Ok(false)
    }
}

impl Run<'_> {
    /// `crate::lower::stablehlo::linear::glu_gemm` over a dense bf16 gate-up weight and
    /// its GeGLU, from `kernel.glu.gemm_from` rows; `false` (nothing lowered)
    /// for any other form, or where the kernel declines the fire.
    fn glu_gemm(
        &mut self,
        act: poem_ir::ValueId,
        w: poem_ir::ValueId,
        intermediate: u32,
        glu: GluAct,
        y: poem_ir::ValueId,
    ) -> Result<bool, KernelError> {
        if glu != GluAct::GegluTanh || self.banked(w).is_some() || self.maybe_stored(w).is_some() {
            return Ok(false);
        }
        let (a, wt, o_y) = (self.tensor(act), self.gemm_tensor(w), self.tensor(y));
        let mut fused = false;
        crate::lower::lower(self.ctx(), |l| {
            let from = l.tuning().glu_gemm_from;
            if from == 0 || i64::from(o_y.rows) < from || o_y.dtype != dtype::Dtype::Bf16 {
                return Ok(());
            }
            let x = l.read(a)?.val;
            // The weight reads `[N, K]` off its `[K, N]` landing: the kernel
            // takes the landing.
            let wv = l.read(wt)?.val;
            let wv = l.f().transpose(wv, &[1, 0])?;
            match crate::lower::stablehlo::linear::glu_gemm::geglu(
                l.f(),
                x,
                wv,
                o_y.rows,
                i64::from(intermediate),
            )? {
                Some(v) => {
                    fused = true;
                    l.land(o_y, v)
                }
                None => Ok(()),
            }
        })
        .map_err(crate::error::kernel)?;
        Ok(fused)
    }

    /// `crate::lower::stablehlo::linear::moe::experts` over a plain gate-up select, its
    /// packed SwiGLU or GeGLU, a plain down select on the same routes and
    /// their weighted sum (plus optional gated shared expert); `false`
    /// (nothing lowered) for any other form, or where the kernel declines
    /// the fire.
    fn moe_experts(&mut self, call: &BoundCall) -> Result<bool, KernelError> {
        if call.opt_in(5).is_some()
            || call.opt_in(6).is_some()
            || call.opt_in(7).is_some()
            || call.opt_in(8).is_some()
            || call.opt_in(9).is_some()
            || call.attr(0).as_bool()
            || call.attr(1).as_opt_str().is_some()
            || call.attr(2).as_bool()
            || call.attr(3).as_opt_str().is_some()
            || call.attr(7).as_opt_f32().is_some()
            || call.attr(9).as_bool()
            || call.attr(10).as_opt_f32().is_some()
        {
            return Ok(false);
        }
        let act = match call.attr(4).as_str() {
            "swiglu" => ExpertGlu::Swiglu,
            "geglu_tanh" => ExpertGlu::GegluTanh,
            _ => return Ok(false),
        };
        let gate_add = match (call.opt_in(10), call.opt_in(11)) {
            (None, None) => None,
            (Some(shared), Some(gate)) => Some((shared, gate)),
            _ => return Ok(false),
        };
        let x = call.req_in(0);
        let routes = call.req_in(1);
        let weights = call.req_in(2);
        let up_bank = call.req_in(3);
        let down_bank = call.req_in(4);
        let y = call.req_out(0);
        let intermediate = call.attr(8).as_u32();
        if self.maybe_stored(up_bank).is_some()
            || self.maybe_stored(down_bank).is_some()
            || self.banked(up_bank).is_some()
            || self.banked(down_bank).is_some()
        {
            return Ok(false);
        }
        let streamed = |bank| self.streamed_bank(bank).zip(self.weight_param_of(bank));
        let (up_streamed, down_streamed) = (streamed(up_bank), streamed(down_bank));
        let (up_t, down_t) = (self.tensor(up_bank), self.tensor(down_bank));
        let x_t = self.tensor(x);
        let routes_t = self.tensor(routes);
        let o_y = self.tensor(y);
        let pairs = routes_t.rows * routes_t.width;
        let packed_landing = crate::lower::stablehlo::tensor::Landing {
            rows: pairs,
            width: 2 * intermediate,
            dtype: x_t.dtype,
        };
        let routed_landing = crate::lower::stablehlo::tensor::Landing {
            rows: pairs,
            width: o_y.width,
            dtype: o_y.dtype,
        };
        let mut fused = false;
        crate::lower::lower(self.ctx(), |l| {
            let x_v = l.read(x_t)?;
            let routes_v = l.read(routes_t)?;
            let up_v = match up_streamed {
                Some((b, p)) => self.streamed_operand(l, b, p, up_t.width, routes, routes_v.val)?,
                None => l.read(up_t)?,
            };
            let down_v = match down_streamed {
                Some((b, p)) => {
                    self.streamed_operand(l, b, p, down_t.width, routes, routes_v.val)?
                }
                None => l.read(down_t)?,
            };
            let weights_v = l.read(self.tensor(weights))?;
            let tuning = l.tuning();
            let v = crate::lower::stablehlo::linear::moe::experts(
                l.f(),
                x_v,
                up_v,
                routes_v,
                packed_landing,
                act,
                intermediate,
                down_v,
                routed_landing,
                weights_v,
                o_y.landing(),
                tuning,
            )?;
            match v {
                Some(v) => {
                    fused = true;
                    if let Some((shared, gate)) = gate_add {
                        let elem =
                            crate::lower::stablehlo::elem_of("linear.moe_experts", o_y.dtype)?;
                        let v = l.f().convert(v, elem);
                        let v = l
                            .f()
                            .reshape(v, &[i64::from(o_y.rows), i64::from(o_y.width)])?;
                        let routed_v = crate::lower::stablehlo::tensor::Operand {
                            val: v,
                            rows: o_y.rows,
                            width: o_y.width,
                            dtype: o_y.dtype,
                        };
                        let shared_v = l.read(self.tensor(shared))?;
                        let gate_v = l.read(self.tensor(gate))?;
                        let v = crate::lower::stablehlo::linear::moe::sigmoid_gate_add(
                            l.f(),
                            routed_v,
                            shared_v,
                            gate_v,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    } else {
                        l.land(o_y, v)
                    }
                }
                None => Ok(()),
            }
        })
        .map_err(crate::error::kernel)?;
        Ok(fused)
    }
}

impl DispatchConv for Run<'_> {
    fn dispatch(&mut self, op: &Conv) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        self.spatial(op).map_err(crate::error::kernel)
    }
}

/// A probed value is read, in f32, right after the node that writes it ran:
/// the arena reuses its root for later values, so reading it at the end of
/// the program would read somebody else.
impl DispatchProbe for Run<'_> {
    fn probe(&mut self, node: &poem_ir::Node) {
        if self.probes().is_empty() {
            return;
        }
        let mut outputs = Vec::new();
        node.op.outputs(&mut outputs);
        for value in outputs {
            if !self.probes().contains(&value) {
                continue;
            }
            let t = self.tensor(value);
            let mut read = None;
            let emitted = self.ctx().emit(&mut |cx| {
                let v = cx.read(t)?;
                read = Some(cx.convert(v, crate::lower::stablehlo::hlo::Elem::F32));
                Ok(())
            });
            if let (Ok(()), Some(read)) = (emitted, read) {
                self.record_probe(value, read);
            }
        }
    }
}

fn rule(rule: GridRule) -> conv::GridRule {
    match rule {
        GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        } => conv::GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        },
        GridRule::Upsample {
            factor,
            keep_first_frame,
        } => conv::GridRule::Upsample {
            factor,
            keep_first_frame,
        },
        GridRule::Shuffle { r, trim_t } => conv::GridRule::Shuffle { r, trim_t },
        GridRule::Unshuffle { r } => conv::GridRule::Unshuffle { r },
        GridRule::AvgDown { factor } => conv::GridRule::AvgDown { factor },
    }
}

impl Run<'_> {
    /// A convolution weight in the tap-major order `conv::conv3d::conv3d` reads
    /// (`[C_out, taps · C_in]`, input channel inner), relabelled from the
    /// checkpoint's natural `[C_out, C_in · taps]` (backend-cuda
    /// `voxels::relabel_conv_weights`, done per program here: the plan
    /// declares every such weight `ConvTapsMajor { c_in, taps }`).
    fn taps_major(
        &self,
        w: crate::handle::Tensor,
        c_in: u32,
        taps: u32,
    ) -> Result<crate::handle::Tensor, crate::lower::stablehlo::Error> {
        if taps <= 1 || c_in <= 1 {
            return Ok(w);
        }
        if u64::from(w.width) != u64::from(c_in) * u64::from(taps) {
            return Err(crate::lower::stablehlo::Error::Backend {
                op: "conv.conv3d",
                detail: format!(
                    "a weight {} wide does not hold {c_in} input channels by {taps} taps",
                    w.width
                ),
            });
        }
        let out = self.temp(w.rows, w.width, w.dtype);
        self.ctx().emit(&mut |cx| {
            let v = cx.read(w)?;
            let v = cx.reshape(v, &[i64::from(w.rows), i64::from(c_in), i64::from(taps)])?;
            let v = cx.transpose(v, &[0, 2, 1])?;
            cx.write(out, v)
        })?;
        Ok(out)
    }

    /// The fire's clip slot table, or a refusal naming `op`.
    fn clip_slot_table(
        &self,
        op: &'static str,
        state: poem_ir::ValueId,
    ) -> Result<crate::handle::Tensor, crate::lower::stablehlo::Error> {
        self.clip_slots(state)
            .ok_or_else(|| crate::lower::stablehlo::Error::Backend {
                op,
                detail:
                    "a frame cache needs the fire's clip slot table, which no lane of it staged"
                        .to_string(),
            })
    }

    /// backend-cuda's `dispatch/spatial.rs`, entry for entry. The lane tables
    /// are device data, so a convolution runs the table-as-data
    /// `conv::conv3d::conv3d`; `conv3d_boxed` (clip boxes as static attributes)
    /// needs the boxes on the host, which the walk does not hold.
    fn spatial(&mut self, op: &Conv) -> Result<(), crate::lower::stablehlo::Error> {
        match op {
            Conv::Grid { grid, rule: how, y } => crate::lower::lower(self.ctx(), |l| {
                let grid_v = l.read(self.tensor(*grid))?;
                let o_y = self.tensor(*y);
                let v = conv::rule::derive_grid(l.f(), grid_v, rule(*how), o_y.landing())?;
                l.land(o_y, v)
            }),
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
                cache,
                y_grid,
                y,
            } => {
                let conv = conv::Conv3d {
                    k: *k,
                    stride: *stride,
                    pad: *pad,
                    pad_back: *pad_back,
                    causal_t: *causal_t,
                    pad_mode: *pad_mode,
                    dilation: *dilation,
                    depthwise: *depthwise,
                };
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                let x = self.tensor(*x);
                let grid = self.tensor(*grid);
                let bias = bias.map(|b| self.tensor(b));
                let c_in = if *depthwise { 1 } else { x.width };
                let w = self.taps_major(self.tensor(*w), c_in, conv.taps())?;
                let Some(state) = cache else {
                    return crate::lower::lower(self.ctx(), |l| {
                        let y_grid_v = l.read(self.tensor(*y_grid))?;
                        let grid_v = l.read(grid)?;
                        let x_v = l.read(x)?;
                        let cache_v = l.read_opt(None)?;
                        let w_v = l.read(w)?;
                        let bias_v = l.read_opt(bias)?;
                        let o_y = self.tensor(*y);
                        let v = conv::conv3d::conv3d(
                            l.f(),
                            x_v,
                            grid_v,
                            w_v,
                            bias_v,
                            conv,
                            cache_v,
                            o_y.landing(),
                            y_grid_v,
                            bases,
                        )?;
                        l.land(o_y, v)
                    });
                };
                // The `pad[0]` frames before each clip: read from its slot,
                // stood in front of frame 0, then this fire's tail written
                // back over them.
                let frames = conv.pad[0];
                let slab_pool = self.recurrent(*state);
                let slab = slab_pool.state;
                let slot_ids = self.clip_slot_table("conv.conv3d", *state)?;
                let frame_cache = self.temp(x.rows.saturating_mul(frames), x.width, x.dtype);
                crate::lower::lower(self.ctx(), |l| {
                    let grid_v = l.read(grid)?;
                    let slot_ids_v = l.read_slots(slot_ids, slab_pool.map)?;
                    let slab_v = l.read(slab)?;
                    let o_cache = frame_cache;
                    let v = conv::cache::cache_gather(
                        l.f(),
                        slab_v,
                        slab_pool.per,
                        slot_ids_v,
                        grid_v,
                        frames,
                        o_cache.landing(),
                    )?;
                    l.land(o_cache, v)
                })?;
                crate::lower::lower(self.ctx(), |l| {
                    let y_grid_v = l.read(self.tensor(*y_grid))?;
                    let grid_v = l.read(grid)?;
                    let x_v = l.read(x)?;
                    let cache_v = l.read_opt(Some(frame_cache))?;
                    let w_v = l.read(w)?;
                    let bias_v = l.read_opt(bias)?;
                    let o_y = self.tensor(*y);
                    let v = conv::conv3d::conv3d(
                        l.f(),
                        x_v,
                        grid_v,
                        w_v,
                        bias_v,
                        conv,
                        cache_v,
                        o_y.landing(),
                        y_grid_v,
                        bases,
                    )?;
                    l.land(o_y, v)
                })?;
                crate::lower::lower(self.ctx(), |l| {
                    let grid_v = l.read(grid)?;
                    let slot_ids_v = l.read_slots(slot_ids, slab_pool.map)?;
                    let x_v = l.read(x)?;
                    let cache_v = l.read(frame_cache)?;
                    let slab_v = l.read(slab)?;
                    let o_slab = slab;
                    let v = conv::cache::cache_store(
                        l.f(),
                        x_v,
                        cache_v,
                        slot_ids_v,
                        grid_v,
                        frames,
                        slab_v,
                        slab_pool.per,
                        bases[0],
                    )?;
                    l.land(o_slab, v)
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
            } => crate::lower::lower(self.ctx(), |l| {
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let weight_v = l.read(self.tensor(*weight))?;
                let bias_v = l.read(self.tensor(*bias))?;
                let o_y = self.tensor(*y);
                let v = conv::group_norm::group_norm(
                    l.f(),
                    x_v,
                    grid_v,
                    *groups,
                    weight_v,
                    bias_v,
                    *eps,
                    *silu,
                    o_y.landing(),
                    self.grid_base(*grid, *x),
                )?;
                l.land(o_y, v)
            }),
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*y_grid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = conv::resample::upsample_nearest(
                    l.f(),
                    x_v,
                    grid_v,
                    *factor,
                    *keep_first_frame,
                    o_y.landing(),
                    y_grid_v,
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
                )?;
                l.land(o_y, v)
            }),
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*y_grid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = conv::resample::pixel_shuffle(
                    l.f(),
                    x_v,
                    grid_v,
                    *r,
                    *trim_t,
                    o_y.landing(),
                    y_grid_v,
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
                )?;
                l.land(o_y, v)
            }),
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*y_grid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = conv::resample::pixel_unshuffle(
                    l.f(),
                    x_v,
                    grid_v,
                    *r,
                    o_y.landing(),
                    y_grid_v,
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
                )?;
                l.land(o_y, v)
            }),
            Conv::AvgDown {
                x,
                grid,
                factor,
                group,
                y_grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*y_grid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = conv::resample::avg_down(
                    l.f(),
                    x_v,
                    grid_v,
                    *factor,
                    *group,
                    o_y.landing(),
                    y_grid_v,
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
                )?;
                l.land(o_y, v)
            }),
            Conv::CacheStore {
                x,
                grid,
                frames,
                cache,
                x_out: _,
            } => {
                let base = self.grid_base(*grid, *x);
                let x = self.tensor(*x);
                let slab_pool = self.recurrent(*cache);
                let slab = slab_pool.state;
                let slot_ids = self.clip_slot_table("conv.cache_store", *cache)?;
                crate::lower::lower(self.ctx(), |l| {
                    let grid_v = l.read(self.tensor(*grid))?;
                    let slot_ids_v = l.read_slots(slot_ids, slab_pool.map)?;
                    let x_v = l.read(x)?;
                    let cache_v = l.read(x)?;
                    let slab_v = l.read(slab)?;
                    let o_slab = slab;
                    let v = conv::cache::cache_store(
                        l.f(),
                        x_v,
                        cache_v,
                        slot_ids_v,
                        grid_v,
                        *frames,
                        slab_v,
                        slab_pool.per,
                        base,
                    )?;
                    l.land(o_slab, v)
                })
            }
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*tgrid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let bases = [self.grid_base(*grid, *x), self.grid_base(*tgrid, *y)];
                let v = conv::resample::patchify(
                    l.f(),
                    x_v,
                    grid_v,
                    *p,
                    o_y.landing(),
                    y_grid_v,
                    bases,
                )?;
                l.land(o_y, v)
            }),
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*grid))?;
                let grid_v = l.read(self.tensor(*tgrid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let bases = [self.grid_base(*tgrid, *x), self.grid_base(*grid, *y)];
                let v = conv::resample::unpatchify(
                    l.f(),
                    x_v,
                    grid_v,
                    *p,
                    o_y.landing(),
                    y_grid_v,
                    bases,
                )?;
                l.land(o_y, v)
            }),
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let tgrid_v = l.read(self.tensor(*tgrid))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_y = self.tensor(*y);
                let base = self.grid_base(*tgrid, *y);
                let v = conv::rule::cells(l.f(), tgrid_v, positions_v, *axis, o_y.landing(), base)?;
                l.land(o_y, v)
            }),
            Conv::ResizeBilinear {
                x,
                grid,
                align_corners,
                y_grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*y_grid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = conv::resample::resize_bilinear(
                    l.f(),
                    x_v,
                    grid_v,
                    *align_corners,
                    o_y.landing(),
                    y_grid_v,
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
                )?;
                l.land(o_y, v)
            }),
            Conv::MaxDown {
                x,
                grid,
                factor,
                y_grid,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let y_grid_v = l.read(self.tensor(*y_grid))?;
                let grid_v = l.read(self.tensor(*grid))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = conv::resample::max_down(
                    l.f(),
                    x_v,
                    grid_v,
                    *factor,
                    o_y.landing(),
                    y_grid_v,
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
                )?;
                l.land(o_y, v)
            }),
            Conv::Windows {
                x,
                grid,
                tiling,
                y,
                indptr,
            } => {
                // (window-major rows start at the first clip's: a cut of them
                // is no window of a fire-wide grid's)
                if self.grid_base(*grid, *y) != 0 || self.grid_base(*grid, *indptr) != 0 {
                    return Err(crate::lower::stablehlo::Error::Unsupported { op: "conv.windows" });
                }
                crate::lower::lower(self.ctx(), |l| {
                    let grid_v = l.read(self.tensor(*grid))?;
                    let x_v = l.read(self.tensor(*x))?;
                    let (o_y, o_indptr) = (self.tensor(*y), self.tensor(*indptr));
                    let (rows, bounds) = conv::windows::windows(
                        l.f(),
                        x_v,
                        grid_v,
                        tiling.size,
                        o_y.landing(),
                        o_indptr.landing(),
                        self.grid_base(*grid, *x),
                    )?;
                    l.land(o_y, rows)?;
                    l.land(o_indptr, bounds)
                })
            }
            Conv::Unwindows { x, grid, tiling, y } => {
                if self.grid_base(*grid, *x) != 0 {
                    return Err(crate::lower::stablehlo::Error::Unsupported {
                        op: "conv.unwindows",
                    });
                }
                crate::lower::lower(self.ctx(), |l| {
                    let grid_v = l.read(self.tensor(*grid))?;
                    let x_v = l.read(self.tensor(*x))?;
                    let o_y = self.tensor(*y);
                    let v = conv::windows::unwindows(
                        l.f(),
                        x_v,
                        grid_v,
                        tiling.size,
                        o_y.landing(),
                        self.grid_base(*grid, *y),
                    )?;
                    l.land(o_y, v)
                })
            }
        }
    }
}
