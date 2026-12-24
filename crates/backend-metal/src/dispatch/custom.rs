use poem_exec::{DispatchFused, KernelError};

use crate::run::Run;

/// The cover symbols this backend's dispatch turns away: every one but the
/// ones a built-in `kernels/metal` manifest launches or an arm below fires.
#[allow(dead_code)]
pub(crate) fn refuses_symbol(symbol: &str) -> bool {
    let manifest = crate::specs().iter().any(|spec| {
        spec.symbol == symbol && matches!(spec.impl_, poem_ir::KernelImpl::PoemConfigure(_))
    });
    !manifest && !fires_symbol(symbol)
}

/// The cover symbols an arm of [`DispatchFused::cover`] fires.
pub(crate) fn fires_symbol(symbol: &str) -> bool {
    matches!(
        symbol,
        "fused.matmul_swiglu_matmul"
            | "fused.residual_add_rmsnorm"
            | "fused.softcap"
            | "fused.mla_latents"
            | "fused.mla_latents_rope"
            | "fused.hc_mix"
            | "fused.hc_inject"
            | "fused.clamp"
            | "fused.standardize"
            | "fused.snake"
            | "fused.ple_gate"
            | "fused.hc_rmsnorm_f32"
            | "fused.hc_gates"
            | "fused.hc_collapse"
            | "fused.hc_fold"
            | "fused.merge_lse"
            | "fused.index_layernorm_rope"
            | "fused.index_rope"
            | "fused.gate_sigmoid_mul"
            | "fused.hadamard"
            | "fused.relu2"
            | "fused.moe_sigmoid_gate_add"
            | "fused.modulate"
            | "fused.moe_bias_sum"
            | "fused.add_bias"
            | "fused.gdn_gates"
            | "fused.residual_add"
            | "fused.glu"
            | "fused.layernorm"
            | "fused.rmsnorm_gated"
            | "fused.rmsnorm"
            | "fused.norm_gate"
            | "fused.res_blend"
            // Inkling 2's, fired by their manifest launches.
            | "fused.l2_clip"
            | "fused.message_mix"
    )
}

impl DispatchFused for Run<'_> {
    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        rows: u32,
    ) -> Result<bool, KernelError> {
        let packs = crate::plugins::builtin_packs();
        for cand in &cover.candidates {
            if packs.try_dispatch(self, cand, rows)? {
                return Ok(true);
            }
        }
        use poem_ir::{
            GateActivation, GluAct, GluMatch, LayernormMatch, Linear, Node, NormAxis,
            NormGateMatch, NormGateNext, NormWeight, Operation, ResBlendMatch, RmsnormGatedMatch,
            RmsnormMatch,
        };
        for cand in &cover.candidates {
            let Some(call) = cand.call.as_ref() else {
                continue;
            };
            match call.symbol.as_str() {
                "fused.softcap" => {
                    let x = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let cap = call.attr(0).as_f32();
                    let y = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::attn::logit_softcap(self.ctx(), x, cap, y);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mla_latents" => {
                    let r = crate::kernels_metal::attn::mla::latents(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        call.attr(1).as_f32(),
                        call.attr(0).as_u32(),
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(1)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.mla_latents_rope" => {
                    let r = crate::kernels_metal::attn::mla::latents_rope(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        call.attr(1).as_f32(),
                        call.attr(0).as_u32(),
                        call.attr(2).as_u32(),
                        call.attr(4).as_f32(),
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(1)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_mix" => {
                    let normed_t = self.tensor(call.req_in(1)).map_err(crate::error::kernel)?;
                    let hidden = call.attr(1).as_u32();
                    let streams = normed_t.width / hidden;
                    let r = crate::kernels_metal::elemwise::hc::mix(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        normed_t,
                        streams,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_inject" => {
                    let o_t = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let gates = call.req_in(1);
                    let hyper_t = self.tensor(call.req_in(2)).map_err(crate::error::kernel)?;
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let streams = hyper_t.width / o_t.width;
                    let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[hyper_t], dst)
                        .and_then(|()| {
                            crate::kernels_metal::elemwise::hc::inject(
                                self.ctx(),
                                o_t,
                                self.tensor(gates)?,
                                streams,
                                dst,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.clamp" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    if let (Some(lo), Some(hi)) =
                        (call.attr(0).as_opt_f32(), call.attr(1).as_opt_f32())
                    {
                        let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                            .and_then(|()| {
                                crate::kernels_metal::elemwise::pointwise::clamp(
                                    self.ctx(),
                                    lo,
                                    hi,
                                    dst,
                                )
                            });
                        self.settled(r).map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                    if let (Some(lo), Some(hi)) = (call.opt_in(1), call.opt_in(2)) {
                        let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                            .and_then(|()| {
                                crate::kernels_metal::elemwise::pointwise::clamp_learned(
                                    self.ctx(),
                                    self.tensor(lo)?,
                                    self.tensor(hi)?,
                                    dst,
                                )
                            });
                        self.settled(r).map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                }
                "fused.standardize" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let bias = call.req_in(1);
                    let scale = call.req_in(2);
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                        .and_then(|()| {
                            crate::kernels_metal::elemwise::norm::standardize(
                                self.ctx(),
                                self.tensor(bias)?,
                                self.tensor(scale)?,
                                dst,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.snake" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let alpha = call.req_in(1);
                    let beta = call.req_in(2);
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                        .and_then(|()| {
                            crate::kernels_metal::elemwise::pointwise::snake(
                                self.ctx(),
                                dst,
                                self.tensor(alpha)?,
                                self.tensor(beta)?,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.ple_gate" => {
                    let key_t = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let query_t = self.tensor(call.req_in(1)).map_err(crate::error::kernel)?;
                    let value_t = self.tensor(call.req_in(2)).map_err(crate::error::kernel)?;
                    let streams = key_t.width / value_t.width;
                    let r = crate::kernels_metal::elemwise::hc::ple_gate(
                        self.ctx(),
                        key_t,
                        query_t,
                        value_t,
                        streams,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_rmsnorm_f32" => {
                    let r = crate::kernels_metal::elemwise::hc::rmsnorm_f32(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        call.attr(0).as_f32(),
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_collapse" => {
                    let r = crate::kernels_metal::elemwise::hc::collapse(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(3)).map_err(crate::error::kernel)?,
                        call.attr(0).as_u32(),
                        call.attr(1).as_f32(),
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.gate_sigmoid_mul" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let gate_t = self.tensor(call.req_in(1)).map_err(crate::error::kernel)?;
                    let y = call.req_out(0);
                    let dst = self.tensor(y).map_err(crate::error::kernel)?;
                    let per_head = call.attr(0).as_bool();
                    let r =
                        if per_head {
                            let head_dim = src.width / gate_t.width;
                            let scale = call.attr(1).as_f32();
                            crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                                .and_then(|()| {
                                    crate::kernels_metal::elemwise::gate::sigmoid_mul_heads(
                                        self.ctx(),
                                        gate_t,
                                        head_dim,
                                        scale,
                                        dst,
                                    )
                                })
                        } else {
                            crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                                .and_then(|()| match self.producer_table(y)? {
                                    Some((table, counters)) => {
                                        crate::kernels_metal::elemwise::gate::sigmoid_mul_table(
                                            self.ctx(),
                                            gate_t,
                                            dst,
                                            table,
                                            counters,
                                        )
                                    }
                                    None => crate::kernels_metal::elemwise::gate::sigmoid_mul(
                                        self.ctx(),
                                        gate_t,
                                        dst,
                                    ),
                                })
                        };
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hadamard" => {
                    let block = call.attr(0).as_u32();
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let signs_t = call
                        .opt_in(1)
                        .map(|s| self.tensor(s))
                        .transpose()
                        .map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::elemwise::pointwise::hadamard_into(
                        self.ctx(),
                        src,
                        dst,
                        block,
                        signs_t,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_fold" => {
                    let r = crate::kernels_metal::elemwise::hc::fold(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(3)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.merge_lse" => {
                    let o1_t = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let lse1_t = self.tensor(call.req_in(1)).map_err(crate::error::kernel)?;
                    let heads = lse1_t.width;
                    let head_dim = o1_t.width / heads;
                    let r = crate::kernels_metal::attn::merge_lse(
                        self.ctx(),
                        o1_t,
                        lse1_t,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(3)).map_err(crate::error::kernel)?,
                        heads,
                        head_dim,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(1)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.index_layernorm_rope" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let positions = call.req_in(1);
                    let weight = call.req_in(2);
                    let bias = call.req_in(3);
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let eps = call.attr(0).as_f32();
                    let rope_dim = call.attr(1).as_u32();
                    let theta = call.attr(2).as_f32();
                    let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                        .and_then(|()| {
                            crate::kernels_metal::attn::index::layernorm_rope(
                                self.ctx(),
                                dst,
                                self.tensor(positions)?,
                                self.tensor(weight)?,
                                self.tensor(bias)?,
                                eps,
                                rope_dim,
                                theta,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.index_rope" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let positions = call.req_in(1);
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let head_dim = call.attr(1).as_u32();
                    let heads = src.width / head_dim;
                    let rope_dim = call.attr(2).as_u32();
                    let theta = call.attr(3).as_f32();
                    let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                        .and_then(|()| {
                            crate::kernels_metal::attn::index::rope(
                                self.ctx(),
                                dst,
                                self.tensor(positions)?,
                                heads,
                                head_dim,
                                rope_dim,
                                theta,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.relu2" => {
                    let r = crate::kernels_metal::linear::mlp::relu2(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_sigmoid_gate_add" => {
                    let y = call.req_out(0);
                    if self.tiles_gate_add(y).map_err(crate::error::kernel)? {
                        return Ok(true);
                    }
                    let r = crate::kernels_metal::linear::moe::sigmoid_gate_add(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        self.tensor(y).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.modulate" => {
                    let form = match call.attr(0).as_str() {
                        "scale_shift" => crate::kernels_metal::elemwise::modulate::Form::ScaleShift,
                        "scale" => crate::kernels_metal::elemwise::modulate::Form::Scale,
                        "tanh_gate" => crate::kernels_metal::elemwise::modulate::Form::TanhGate,
                        _ => continue,
                    };
                    let x_t = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let m = call.req_in(1);
                    let lanes = call.opt_in(2);
                    let m_t = match lanes {
                        Some(_) => self.uncut(m).map_err(crate::error::kernel)?,
                        None => self.tensor(m).map_err(crate::error::kernel)?,
                    };
                    let lanes_t = lanes
                        .map(|l| self.tensor(l))
                        .transpose()
                        .map_err(crate::error::kernel)?;
                    let y_t = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::elemwise::modulate::modulate(
                        self.ctx(),
                        form,
                        x_t,
                        m_t,
                        lanes_t,
                        y_t,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.moe_bias_sum" => {
                    let r = crate::kernels_metal::linear::moe::bias_sum(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(3)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.residual_add" => {
                    let x = call.req_in(0);
                    let y = call.req_in(1);
                    let y_out = call.req_out(0);
                    if let Some(g) = call.opt_in(2) {
                        let lanes = call.opt_in(3);
                        let r = crate::kernels_metal::elemwise::modulate::gated_residual_add(
                            self.ctx(),
                            self.tensor(y).map_err(crate::error::kernel)?,
                            match lanes {
                                Some(_) => self.uncut(g).map_err(crate::error::kernel)?,
                                None => self.tensor(g).map_err(crate::error::kernel)?,
                            },
                            self.tensor(x).map_err(crate::error::kernel)?,
                            lanes
                                .map(|l| self.tensor(l))
                                .transpose()
                                .map_err(crate::error::kernel)?,
                            self.tensor(y_out).map_err(crate::error::kernel)?,
                        );
                        self.settled(r).map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                    let src = self.tensor(y).map_err(crate::error::kernel)?;
                    let dst = self.tensor(y_out).map_err(crate::error::kernel)?;
                    let r = if !self.same_rows(src, dst) {
                        crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                    } else {
                        Ok(())
                    }
                    .and_then(|()| {
                        crate::kernels_metal::elemwise::pointwise::residual_add(
                            self.ctx(),
                            self.tensor(x)?,
                            dst,
                        )
                    });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.add_bias" => {
                    let src = self.tensor(call.req_in(0)).map_err(crate::error::kernel)?;
                    let bias = call.req_in(1);
                    let dst = self.tensor(call.req_out(0)).map_err(crate::error::kernel)?;
                    let r = crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                        .and_then(|()| {
                            crate::kernels_metal::elemwise::pointwise::add_bias(
                                self.ctx(),
                                self.tensor(bias)?,
                                dst,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.gdn_gates" => {
                    let ba = call.req_in(0);
                    let dt_bias = call.req_in(1);
                    let a_log = call.req_in(2);
                    let gates = call.req_out(0);
                    let r = if let Some(seat) = self.rs_seat() {
                        let prep = (
                            ba,
                            self.tensor(dt_bias).map_err(crate::error::kernel)?,
                            self.tensor(a_log).map_err(crate::error::kernel)?,
                        );
                        if self.read_only_by_scan(gates) {
                            seat.prepped.borrow_mut().insert(gates.0, prep);
                            Ok(())
                        } else {
                            self.rs_prep(&seat, prep, gates)
                        }
                    } else {
                        crate::kernels_metal::ssm::gdn_prep(
                            self.ctx(),
                            self.tensor(ba).map_err(crate::error::kernel)?,
                            self.tensor(dt_bias).map_err(crate::error::kernel)?,
                            self.tensor(a_log).map_err(crate::error::kernel)?,
                            self.tensor(gates).map_err(crate::error::kernel)?,
                        )
                    };
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.hc_gates" => {
                    let comb = !call.attr(0).as_bool();
                    let r = crate::kernels_metal::elemwise::hc::gates(
                        self.ctx(),
                        self.tensor(call.req_in(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(2)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_in(3)).map_err(crate::error::kernel)?,
                        call.attr(1).as_u32(),
                        call.attr(2).as_f32(),
                        call.attr(3).as_f32(),
                        call.attr(4).as_u32(),
                        comb,
                        self.tensor(call.req_out(0)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(1)).map_err(crate::error::kernel)?,
                        self.tensor(call.req_out(2)).map_err(crate::error::kernel)?,
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.residual_add_rmsnorm" => {
                    let x = call.req_in(0);
                    let y = call.req_in(1);
                    let weight = call.req_in(2);
                    let y_out = call.opt_out(0);
                    let out = call.req_out(1);
                    let plus_one = call.attr(0).as_bool();
                    let eps = call.attr(1).as_f32();
                    // The kernel folds `x` into its residual in place. A sum read only
                    // by the norm here is interior, and the compiler gives it no slot:
                    // where the cover lets `y_out` take `y`'s rows, it folds into `y`.
                    let sum = match y_out {
                        None => y,
                        Some(yo) if !self.resolvable(yo) && cand.aliases.contains(&(yo, y)) => y,
                        Some(yo) => {
                            let src = self.tensor(y).map_err(crate::error::kernel)?;
                            let dst = self.tensor(yo).map_err(crate::error::kernel)?;
                            if !self.same_rows(src, dst) {
                                let copy = crate::kernels_metal::gather::concat_cols(
                                    self.ctx(),
                                    &[src],
                                    dst,
                                );
                                self.settled(copy).map_err(crate::error::kernel)?;
                            }
                            yo
                        }
                    };
                    let r = self.residual_add_rmsnorm(x, sum, weight, plus_one, eps, out);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.matmul_swiglu_matmul" => {
                    if call.opt_in(3).is_some()
                        || call.opt_in(4).is_some()
                        || call.opt_in(5).is_some()
                        || call.opt_in(6).is_some()
                        || call.attr(1).as_opt_str().is_some()
                        || call.attr(2).as_opt_str().is_some()
                    {
                        continue;
                    }
                    let span = &trace.nodes[cover.span.start as usize..cover.span.end as usize];
                    let (
                        Some(Node {
                            op:
                                Operation::Linear(Linear::Matmul {
                                    logits: false,
                                    y: packed,
                                    ..
                                }),
                            ..
                        }),
                        Some(Node {
                            op:
                                Operation::Linear(Linear::Matmul {
                                    logits: false,
                                    act: h,
                                    ..
                                }),
                            ..
                        }),
                    ) = (span.first(), span.last())
                    else {
                        continue;
                    };
                    let r = self.matmul_swiglu_matmul(
                        call.req_in(0),
                        call.req_in(1),
                        call.req_in(2),
                        call.attr(0).as_u32(),
                        *packed,
                        *h,
                        call.req_out(0),
                    );
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.glu" => {
                    let act = match call.attr(0).as_str() {
                        "swiglu" => GluAct::Swiglu,
                        "swiglu_alpha" => GluAct::SwigluAlpha {
                            alpha: call.attr(1).as_f32(),
                        },
                        "geglu_tanh" => GluAct::GegluTanh,
                        "situ" => GluAct::Situ {
                            beta: call.attr(1).as_f32(),
                            up_cap: call.attr(2).as_opt_f32(),
                        },
                        _ => continue,
                    };
                    let m = GluMatch {
                        packed: call.opt_in(0),
                        gate: call.opt_in(1),
                        up: call.opt_in(2),
                        weights: call.opt_in(3),
                        intermediate: call.attr(4).as_u32(),
                        act,
                        limit: call.attr(3).as_opt_f32(),
                        y: call.req_out(0),
                    };
                    let r = self.glu_op(&m);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.layernorm" => {
                    let m = LayernormMatch {
                        x: call.req_in(0),
                        weight: call.opt_in(1),
                        bias: call.opt_in(2),
                        eps: call.attr(0).as_f32(),
                        y: call.req_out(0),
                    };
                    let r = self.layernorm_op(&m);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.rmsnorm_gated" => {
                    let act = match call.attr(2).as_str() {
                        "silu" => GateActivation::Silu,
                        "sigmoid" => GateActivation::Sigmoid,
                        _ => continue,
                    };
                    let m = RmsnormGatedMatch {
                        x: call.req_in(0),
                        gate: call.req_in(1),
                        weight: call.opt_in(2),
                        head_dim: call.attr(1).as_u32(),
                        eps: call.attr(0).as_f32(),
                        act,
                        y: call.req_out(0),
                    };
                    let r = self.rmsnorm_gated_op(&m);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.rmsnorm" => {
                    let weight = match (call.opt_in(1), call.attr(0).as_bool()) {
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
                    let m = RmsnormMatch {
                        x: call.req_in(0),
                        weight,
                        axis,
                        eps: call.attr(1).as_f32(),
                        y: call.req_out(0),
                    };
                    let r = self.rmsnorm_op(&m);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.norm_gate" => {
                    let next = match (call.opt_in(4), call.opt_out(1), call.attr(2).as_opt_f32()) {
                        (Some(weight), Some(y), Some(eps)) => Some(NormGateNext {
                            weight,
                            eps,
                            plus_one: call.attr(3).as_bool(),
                            y,
                        }),
                        _ => None,
                    };
                    let m = NormGateMatch {
                        x: call.req_in(0),
                        scale: call.opt_in(1),
                        res: call.opt_in(2),
                        gate: call.opt_in(3),
                        eps: call.attr(0).as_f32(),
                        temperature: call.attr(1).as_f32(),
                        y: call.req_out(0),
                        next,
                    };
                    let r = self.norm_gate_op(&m);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                "fused.res_blend" => {
                    let blocks = call.ins[3..].iter().copied().flatten().collect();
                    let m = ResBlendMatch {
                        prefix: call.req_in(0),
                        blocks,
                        weight: call.req_in(1),
                        proj: call.req_in(2),
                        eps: call.attr(0).as_f32(),
                        y: call.req_out(0),
                    };
                    let r = self.res_blend_op(&m);
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                _ => {}
            }
        }
        Ok(false)
    }
}

impl poem_exec::DispatchConv for Run<'_> {
    fn dispatch(&mut self, op: &poem_ir::Conv) -> Result<(), KernelError> {
        self.spatial(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_conv_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        grid_bases: [u32; 2],
    ) -> Result<bool, crate::kernels_metal::Error> {
        let packs = crate::plugins::builtin_packs();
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
            .try_dispatch_primitive_meta(
                self,
                &call,
                0,
                crate::plugins::PrimitiveMeta {
                    grid_bases,
                    extra_buf: None,
                },
            )
            .map_err(|e| crate::kernels_metal::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }

    /// A causal convolution whose first taps read the frames its clips'
    /// sequences carry, and leaves them its own last ones.
    fn carried_conv3d(
        &mut self,
        [x, grid, w, y_grid, y]: [poem_ir::ValueId; 5],
        bias: Option<poem_ir::ValueId>,
        state: poem_ir::ValueId,
        conv: crate::kernels_metal::conv::conv3d::Conv3d,
        bases: [u32; 2],
    ) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::conv;
        let refuse = |detail: String| crate::kernels_metal::Error::Backend {
            op: "conv.conv3d",
            detail,
        };
        let frames = conv.pad[0];
        let [xt, clips] = [self.tensor(x)?, self.tensor(grid)?];
        let pool = self.recurrent(state)?;
        let slots = self.clip_slots(state)?.ok_or_else(|| {
            refuse("no lane of the fire staged the clip slots its frame cache is read by".into())
        })?;
        // (counted from the grid's first clip, as its kernels count)
        let rows = (bases[0].saturating_add(xt.rows)).saturating_mul(frames);
        let held = self.carried_frames(rows, xt.width)?.ok_or_else(|| {
            refuse(format!(
                "this load reserved no {rows}x{} carried frames",
                xt.width
            ))
        })?;
        conv::resample::cache_gather(
            self.ctx(),
            pool.state,
            slots,
            pool.segments,
            clips,
            frames,
            held,
        )?;
        conv::conv3d::conv3d(
            self.ctx(),
            self.tuning(),
            xt,
            clips,
            self.tensor(w)?,
            bias.map(|bias| self.tensor(bias)).transpose()?,
            Some(held),
            conv,
            self.tensor(y_grid)?,
            self.tensor(y)?,
            bases,
        )?;
        conv::resample::cache_store(
            self.ctx(),
            xt,
            held,
            slots,
            pool.segments,
            clips,
            frames,
            pool.state,
            bases[0],
        )
    }

    /// Window-major `rows` start at the first clip's: a cut of them is no
    /// window of a fire-wide grid's.
    fn whole_windows(
        &self,
        op: &poem_ir::Conv,
        grid: poem_ir::ValueId,
        rows: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        use poem_ir::Operands as _;
        match self.grid_base(grid, rows)? {
            0 => Ok(()),
            _ => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
        }
    }

    fn spatial(&mut self, op: &poem_ir::Conv) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::conv;
        use poem_ir::Conv;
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
                    [0, 0],
                )? {
                    return Ok(());
                }
                conv::rule::derive_grid(
                    self.ctx(),
                    self.tensor(*grid)?,
                    match *rule {
                        poem_ir::GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        } => conv::rule::GridRule::Conv {
                            k,
                            stride,
                            pad,
                            pad_back,
                            causal_t,
                        },
                        poem_ir::GridRule::Upsample {
                            factor,
                            keep_first_frame,
                        } => conv::rule::GridRule::Upsample {
                            factor,
                            keep_first_frame,
                        },
                        poem_ir::GridRule::Shuffle { r, trim_t } => {
                            conv::rule::GridRule::Shuffle { r, trim_t }
                        }
                        poem_ir::GridRule::Unshuffle { r } => conv::rule::GridRule::Unshuffle { r },
                        poem_ir::GridRule::AvgDown { factor } => {
                            conv::rule::GridRule::AvgDown { factor }
                        }
                    },
                    self.tensor(*y)?,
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
                cache,
                y_grid,
                y,
            } => {
                if pad_mode.contains(&poem_ir::PadMode::Reflect) {
                    return Err(crate::kernels_metal::Error::Unsupported {
                        op: "conv.conv3d (padded by reflection)",
                    });
                }
                let bases = [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?];
                let conv = conv::conv3d::Conv3d {
                    k: *k,
                    stride: *stride,
                    pad: *pad,
                    pad_back: *pad_back,
                    causal_t: *causal_t,
                    pad_mode: *pad_mode,
                    dilation: *dilation,
                    depthwise: *depthwise,
                };
                if let Some(state) = cache {
                    return self.carried_conv3d(
                        [*x, *grid, *w, *y_grid, *y],
                        *bias,
                        *state,
                        conv,
                        bases,
                    );
                }
                // The tiled forms are the host's: a manifest knows no GPU's.
                let (c_in, c_out) = (self.tensor(*x)?.width, self.tensor(*y)?.width);
                let tuning = self.tuning();
                let tiled = conv::conv3d::mpp_tile(tuning, c_in, c_out, *depthwise).is_some()
                    || conv::conv3d::mma(tuning, c_in, c_out, *depthwise);
                if !tiled
                    && self.try_conv_primitive(
                        "conv.conv3d",
                        vec![Some(*x), Some(*grid), Some(*w), *bias, None, Some(*y_grid)],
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
                            poem_ir::BoundAttr::U32(dilation[0]),
                            poem_ir::BoundAttr::U32(dilation[1]),
                            poem_ir::BoundAttr::U32(dilation[2]),
                            poem_ir::BoundAttr::Bool(*depthwise),
                            poem_ir::BoundAttr::Bool(true),
                        ],
                        bases,
                    )?
                {
                    return Ok(());
                }
                conv::conv3d::conv3d(
                    self.ctx(),
                    self.tuning(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    self.tensor(*w)?,
                    bias.map(|bias| self.tensor(bias)).transpose()?,
                    None,
                    conv,
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    bases,
                )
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
                let base = self.grid_base(*grid, *x)?;
                if self.try_conv_primitive(
                    "conv.group_norm",
                    vec![Some(*x), Some(*grid), Some(*weight), Some(*bias)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*groups),
                        poem_ir::BoundAttr::F32(*eps),
                        poem_ir::BoundAttr::Bool(*silu),
                    ],
                    [base, 0],
                )? {
                    return Ok(());
                }
                let clips = self.tensor(*grid)?.rows;
                let (partials, stats) = self.spatial_moments(clips, *groups)?.ok_or_else(|| {
                    crate::kernels_metal::Error::Backend {
                        op: "conv.group_norm",
                        detail: format!(
                            "this load reserved no moment plane for {clips} clip(s) at \
                             {groups} group(s)"
                        ),
                    }
                })?;
                conv::group_norm::group_norm(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *groups,
                    self.tensor(*weight)?,
                    self.tensor(*bias)?,
                    *eps,
                    *silu,
                    partials,
                    stats,
                    self.tensor(*y)?,
                    base,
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
                let bases = [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?];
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
                    bases,
                )? {
                    return Ok(());
                }
                conv::resample::upsample_nearest(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *factor,
                    *keep_first_frame,
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    bases,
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
                let bases = [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?];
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
                    bases,
                )? {
                    return Ok(());
                }
                conv::resample::pixel_shuffle(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *r,
                    *trim_t,
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    bases,
                )
            }
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => {
                let bases = [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?];
                if self.try_conv_primitive(
                    "conv.pixel_unshuffle",
                    vec![Some(*x), Some(*grid), Some(*y_grid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(r[0]),
                        poem_ir::BoundAttr::U32(r[1]),
                        poem_ir::BoundAttr::U32(r[2]),
                    ],
                    bases,
                )? {
                    return Ok(());
                }
                conv::resample::pixel_unshuffle(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *r,
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    bases,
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
                let bases = [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?];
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
                    bases,
                )? {
                    return Ok(());
                }
                conv::resample::avg_down(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *factor,
                    *group,
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    bases,
                )
            }
            Conv::CacheStore {
                x,
                grid,
                frames,
                cache,
                x_out: _,
            } => {
                let base = self.grid_base(*grid, *x);
                let x = self.tensor(*x)?;
                let grid = self.tensor(*grid)?;
                let pool = self.recurrent(*cache)?;
                let slots =
                    self.clip_slots(*cache)?
                        .ok_or(crate::kernels_metal::Error::Backend {
                            op: "conv.cache_store",
                            detail:
                                "a frame-cache store needs the fire's clip slot table, which no \
                             lane of it staged"
                                    .to_string(),
                        })?;
                conv::resample::cache_store(
                    self.ctx(),
                    x,
                    x,
                    slots,
                    pool.segments,
                    grid,
                    *frames,
                    pool.state,
                    base?,
                )
            }
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => {
                let bases = [self.grid_base(*grid, *x)?, self.grid_base(*tgrid, *y)?];
                if self.try_conv_primitive(
                    "conv.patchify",
                    vec![Some(*x), Some(*grid), Some(*tgrid)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(p[0]),
                        poem_ir::BoundAttr::U32(p[1]),
                        poem_ir::BoundAttr::U32(p[2]),
                    ],
                    bases,
                )? {
                    return Ok(());
                }
                conv::resample::pixel_unshuffle(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    *p,
                    self.tensor(*tgrid)?,
                    self.tensor(*y)?,
                    bases,
                )
            }
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => {
                let bases = [self.grid_base(*tgrid, *x)?, self.grid_base(*grid, *y)?];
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
                    bases,
                )? {
                    return Ok(());
                }
                conv::resample::pixel_shuffle(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*tgrid)?,
                    *p,
                    0,
                    self.tensor(*grid)?,
                    self.tensor(*y)?,
                    bases,
                )
            }
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => {
                let base = self.grid_base(*tgrid, *y)?;
                if self.try_conv_primitive(
                    "conv.cells",
                    vec![Some(*tgrid), Some(*positions)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::U32(*axis)],
                    [base, 0],
                )? {
                    return Ok(());
                }
                conv::rule::cells(
                    self.ctx(),
                    self.tensor(*tgrid)?,
                    self.tensor(*positions)?,
                    *axis,
                    self.tensor(*y)?,
                    base,
                )
            }
            Conv::ResizeBilinear {
                x,
                grid,
                align_corners,
                y_grid,
                y,
            } => conv::resample::resize_bilinear(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *align_corners,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::MaxDown {
                x,
                grid,
                factor,
                y_grid,
                y,
            } => conv::resample::max_down(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *factor,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::Windows {
                x,
                grid,
                tiling,
                y,
                indptr,
            } => {
                self.whole_windows(op, *grid, *y)?;
                conv::resample::windows(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    tiling.size,
                    self.tensor(*y)?,
                    self.tensor(*indptr)?,
                    self.grid_base(*grid, *x)?,
                )
            }
            Conv::Unwindows { x, grid, tiling, y } => {
                self.whole_windows(op, *grid, *x)?;
                conv::resample::unwindows(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    tiling.size,
                    self.tensor(*y)?,
                    self.grid_base(*grid, *y)?,
                )
            }
        }
    }
}

impl poem_exec::DispatchProbe for Run<'_> {
    fn probe(&mut self, node: &poem_ir::Node) {
        use poem_ir::Operands as _;
        if crate::diag::on().nan_check {
            let mut outs: Vec<poem_ir::ValueId> = Vec::new();
            node.op.outputs(&mut outs);
            self.nan_check(&outs);
        }
    }

    fn probe_cover(&mut self, cover: &poem_ir::Cover) {
        if crate::diag::on().nan_check {
            self.nan_check(&cover.outs);
        }
    }
}

impl Run<'_> {
    /// Flags each of `outs` that holds a value past the limit, or none.
    fn nan_check(&self, outs: &[poem_ir::ValueId]) {
        let Some(flags) = self.bindings().nan_flags else {
            return;
        };
        for &id in outs {
            if !self.resolvable(id) {
                continue;
            }
            let Ok(t) = self.tensor(id) else {
                continue;
            };
            if !matches!(
                t.dtype,
                poem_ir::Dtype::F32 | poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16
            ) {
                continue;
            }
            let _ = crate::kernels_metal::runtime::nan_check::nan_check(
                self.ctx(),
                t,
                flags,
                id.0,
                crate::diag::on().nan_limit,
            );
        }
    }
}
