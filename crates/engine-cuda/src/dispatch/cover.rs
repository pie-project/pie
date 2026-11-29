//! Non-destructive Laminar `Cover` Dispatcher for CUDA and ROCm (Poem 3.0 Axiom 1).
//!
//! Dispatches `Cover` realizations directly from their match-time [`BoundCall`]:
//! - `Binding::SynthRegion(key)` -> synthesized row kernel (`Run::region`)
//! - `Binding::SynthAnchored(key)` -> contraction + epilogue (`Run::anchored`)
//! - `Binding::SynthEpilogue(key)` -> landed-product epilogue (`Run::epilogue`)
//! - `Binding::Pack(binding_id)` -> resolves `symbol` in `Run::piepack()` and
//!   dispatches the exact CUDA/ROCm kernel directly from `cand.call`.
//!
//! Returning `Ok(false)` lets `poem_exec::fire::walk` automatically descend
//! the laminar `Cover` tree to child covers and/or uncovered primitive leaves.

use poem_exec::KernelError;
#[cfg(not(feature = "rocm"))]
use poem_ir::{Attn, IndexScore, RouteScore, Turn};
#[cfg(feature = "rocm")]
use poem_ir::Ssm;
use poem_ir::{
    ActQuant, Binding, BoundCall, Cover, Elemwise, GateActivation, GluAct, Linear, Node, NormAxis,
    NormWeight, Operation, Trace, ValueId,
};

#[cfg(not(feature = "rocm"))]
use super::custom::{
    HcFoldSpec, HcNormSpec, HcProjectSpec, MergeLseSpec, NormRopeLastAppendSpec, NormRopeTailSpec,
};
use crate::run::Run;

impl Run<'_> {
    pub(super) fn dispatch_cover(
        &mut self,
        trace: &Trace,
        cover: &Cover,
    ) -> Result<bool, KernelError> {
        let start = cover.span.start as usize;
        let end = cover.span.end as usize;
        let Some(nodes) = trace.nodes.get(start..end) else {
            return Ok(false);
        };
        if nodes.is_empty() {
            return Ok(false);
        }
        // Mirror `Run::enter` so EP received-row state is accurate for the cover.
        self.enter(&nodes[0]);
        let capturing = crate::device::alloc::is_capturing(self.ctx().stream());

        for cand in &cover.candidates {
            // Axiom 4.1: never execute an EagerOnly (HostLiveRows) realization
            // inside a captured CUDA Graph; fall back to the next CaptureSafe
            // candidate or descend the laminar tree.
            let effective_mode = match cand.binding {
                Binding::Pack(binding_id) => self
                    .piepack()
                    .and_then(|p| p.get(binding_id))
                    .map_or(cand.mode, |b| {
                        let abi_mode = b.abi.infer_capability();
                        if matches!(cand.mode, poem_ir::ExecCapability::EagerOnly)
                            || matches!(abi_mode, poem_ir::ExecCapability::EagerOnly)
                        {
                            poem_ir::ExecCapability::EagerOnly
                        } else {
                            poem_ir::ExecCapability::CaptureSafe
                        }
                    }),
                _ => cand.mode,
            };
            if capturing && effective_mode == poem_ir::ExecCapability::EagerOnly {
                continue;
            }
            match cand.binding {
                Binding::SynthRegion(key) => {
                    let (reads, width) = cand
                        .synth
                        .as_ref()
                        .map_or((&[][..], 0u32), |s| (s.reads.as_slice(), s.width));
                    let ran = if cover.outs.first().is_some_and(|out| self.lane_shaped(*out)) {
                        self.unseated(|| self.region(&cover.ins, reads, width, key, &cover.outs))
                    } else {
                        self.region(&cover.ins, reads, width, key, &cover.outs)
                    };
                    ran.map_err(crate::error::kernel)?;
                    self.walked(&nodes[0]);
                    return Ok(true);
                }
                #[cfg(not(feature = "rocm"))]
                Binding::SynthAnchored(key) if cover.ins.len() >= 2 => {
                    let cache = cand.synth.as_ref().and_then(|s| s.cache);
                    self.anchored(
                        cover.ins[0],
                        cover.ins[1],
                        &cover.ins[2..],
                        key,
                        &cover.outs,
                        cache,
                    )
                    .map_err(crate::error::kernel)?;
                    self.walked(&nodes[0]);
                    return Ok(true);
                }
                #[cfg(not(feature = "rocm"))]
                Binding::SynthEpilogue(key) if !cover.ins.is_empty() => {
                    let cache = cand.synth.as_ref().and_then(|s| s.cache);
                    self.epilogue(cover.ins[0], &cover.ins[1..], key, &cover.outs, cache)
                        .map_err(crate::error::kernel)?;
                    self.walked(&nodes[0]);
                    return Ok(true);
                }
                Binding::Pack(binding_id) => {
                    let binding = self.piepack().and_then(|p| p.get(binding_id));
                    match binding.and_then(|b| b.payload.as_ref()) {
                        Some(poem_ir::PackPayload::CudaRowBody { .. }) => {
                            let width = cand.synth.as_ref().map_or(0u32, |s| s.width);
                            let key = crate::synth::pack_body_key(binding_id, cover.span.start);
                            let ran = if cover.outs.first().is_some_and(|out| self.lane_shaped(*out))
                            {
                                self.unseated(|| {
                                    self.region(&cover.ins, &[], width, key, &cover.outs)
                                })
                            } else {
                                self.region(&cover.ins, &[], width, key, &cover.outs)
                            };
                            ran.map_err(crate::error::kernel)?;
                            self.walked(&nodes[0]);
                            return Ok(true);
                        }
                        Some(poem_ir::PackPayload::BuiltinSymbol(sym)) => {
                            if let Some(call) = cand.call.as_ref()
                                && self.try_pack_cover(sym.as_str(), call, nodes)?
                            {
                                self.walked(&nodes[0]);
                                return Ok(true);
                            }
                        }
                        None => {
                            if let Some(call) = cand.call.as_ref()
                                && let Some(sym) = binding.map(|b| b.symbol.as_str())
                                && self.try_pack_cover(sym, call, nodes)?
                            {
                                self.walked(&nodes[0]);
                                return Ok(true);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(false)
    }

    #[cfg(not(feature = "rocm"))]
    fn try_pack_cover(
        &mut self,
        sym: &str,
        call: &BoundCall,
        nodes: &[Node],
    ) -> Result<bool, KernelError> {
        match sym {
            "fused.residual_add_rmsnorm" => {
                let (x, y, w) = (call.req_in(0), call.req_in(1), call.req_in(2));
                let (y_out, out) = (call.req_out(0), call.req_out(1));
                let plus_one = call.attr(0).as_bool();
                let eps = call.attr(1).as_f32();
                let run_it = || {
                    let mut y_dst =
                        self.inplace_target("fused.residual_add_rmsnorm", y, y_out)?;
                    kernels_cuda::elemwise::norm::residual_rmsnorm(
                        self.ctx(),
                        self.tensor(x),
                        &mut y_dst,
                        self.tensor(w),
                        plus_one,
                        eps,
                        &mut self.tensor(out),
                    )
                };
                let landed = if self.lane_shaped(out) {
                    self.unseated(run_it)
                } else {
                    run_it()
                }
                .map_err(crate::error::kernel)?;
                return Ok(landed);
            }
            "fused.moe_mega" => {
                let (x, routes, weights) = (call.req_in(0), call.req_in(1), call.req_in(2));
                let (bank, down_bank) = (call.req_in(3), call.req_in(4));
                let (bank_in_s, down_in_s) = (call.opt_in(5), call.opt_in(6));
                let (shared_in, gate_in) = (call.opt_in(7), call.opt_in(8));
                let out_y = call.req_out(0);
                let bank_q = call.attr(0).as_bool();
                let bank_qt = parse_act_quant(call.attr(1).as_opt_str());
                let limit = call.attr(3).as_opt_f32();
                let intermediate = call.attr(4).as_u32();
                let weights_first = call.attr(5).as_bool();
                let gated_shared = call.attr(6).as_bool();
                let select = Linear::MoeSelect {
                    x,
                    bank,
                    bias: None,
                    routes,
                    input_scales: bank_in_s,
                    quantized: bank_q,
                    quant: bank_qt,
                    y: ValueId(0),
                };
                let glu = poem_ir::GluMatch {
                    packed: Some(ValueId(0)),
                    gate: None,
                    up: None,
                    weights: weights_first.then_some(weights),
                    intermediate,
                    act: GluAct::Swiglu,
                    limit,
                    y: ValueId(1),
                };
                let down = Linear::MoeSelect {
                    x: ValueId(1),
                    bank: down_bank,
                    bias: None,
                    routes,
                    input_scales: down_in_s,
                    quantized: bank_q,
                    quant: bank_qt,
                    y: ValueId(2),
                };
                let sum = Linear::MoeCombine {
                    routed: ValueId(2),
                    weights: (!weights_first).then_some(weights),
                    shared: (!gated_shared).then_some(shared_in).flatten(),
                    y: out_y,
                };
                let gate_add = if gated_shared {
                    let (Some(shared), Some(gate)) = (shared_in, gate_in) else {
                        return Ok(false);
                    };
                    Some(MoeGateAddSpec {
                        routed: out_y,
                        shared,
                        gate,
                        y: out_y,
                    })
                } else {
                    None
                };
                #[cfg(feature = "cuda")]
                if self
                    .moe_mega(&select, &glu, &down, &sum)
                    .map_err(crate::error::kernel)?
                {
                    if let Some(ga) = gate_add {
                        self.moe_sigmoid_gate_add_op(ga)
                            .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
                #[cfg(not(feature = "cuda"))]
                let _ = (select, glu, down, sum, gate_add);
            }
            "fused.moe_experts" => {
                let Some((packed, hidden, routed, sum_routed, summed)) = moe_internal_ids(nodes)
                else {
                    return Ok(false);
                };
                let (x, routes, weights) = (call.req_in(0), call.req_in(1), call.req_in(2));
                let (bank, down_bank) = (call.req_in(3), call.req_in(4));
                let (bias, down_bias) = (call.opt_in(5), call.opt_in(6));
                let (bank_in_s, down_in_s) = (call.opt_in(7), call.opt_in(8));
                let (route_scale, shared_in, gate_in) =
                    (call.opt_in(9), call.opt_in(10), call.opt_in(11));
                let out_y = call.req_out(0);
                let weights_first = call.attr(9).as_bool();
                let gated_shared = call.attr(12).as_bool();
                let select = Linear::MoeSelect {
                    x,
                    bank,
                    bias,
                    routes,
                    input_scales: bank_in_s,
                    quantized: call.attr(0).as_bool(),
                    quant: parse_act_quant(call.attr(1).as_opt_str()),
                    y: packed,
                };
                let glu = if call.attr(4).as_str() == "relu2" {
                    GluOrRelu2::Relu2 {
                        x: packed,
                        y: hidden,
                    }
                } else {
                    let Some(act) = parse_glu_act(
                        call.attr(4).as_str(),
                        call.attr(5).as_opt_f32(),
                        call.attr(6).as_opt_f32(),
                    ) else {
                        return Ok(false);
                    };
                    let Some(intermediate) = call.attr(8).as_opt_u32() else {
                        return Ok(false);
                    };
                    GluOrRelu2::Glu(poem_ir::GluMatch {
                        packed: Some(packed),
                        gate: None,
                        up: None,
                        weights: weights_first.then_some(weights),
                        intermediate,
                        act,
                        limit: call.attr(7).as_opt_f32(),
                        y: hidden,
                    })
                };
                let down = Linear::MoeSelect {
                    x: hidden,
                    bank: down_bank,
                    bias: down_bias,
                    routes,
                    input_scales: down_in_s,
                    quantized: call.attr(2).as_bool(),
                    quant: parse_act_quant(call.attr(3).as_opt_str()),
                    y: routed,
                };
                let norm = match (route_scale, call.attr(10).as_opt_f32()) {
                    (Some(scale), Some(eps)) => Some(poem_ir::NormGateMatch {
                        x: routed,
                        scale: Some(scale),
                        res: None,
                        gate: None,
                        eps,
                        temperature: call.attr(11).as_f32(),
                        y: sum_routed,
                        next: None,
                    }),
                    _ => None,
                };
                let sum = Linear::MoeCombine {
                    routed: sum_routed,
                    weights: (!weights_first).then_some(weights),
                    shared: (!gated_shared).then_some(shared_in).flatten(),
                    y: if gated_shared { summed } else { out_y },
                };
                let gate_add = if gated_shared {
                    let (Some(shared), Some(gate)) = (shared_in, gate_in) else {
                        return Ok(false);
                    };
                    Some(MoeGateAddSpec {
                        routed: summed,
                        shared,
                        gate,
                        y: out_y,
                    })
                } else {
                    None
                };
                #[cfg(feature = "cuda")]
                {
                    self.moe_experts_or_fallback(&select, glu, &down, norm, &sum, gate_add)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                #[cfg(not(feature = "cuda"))]
                let _ = (select, glu, down, norm, sum, gate_add);
            }
            "fused.moe_select_glu" => {
                let select = Linear::MoeSelect {
                    x: call.req_in(0),
                    bank: call.req_in(1),
                    routes: call.req_in(2),
                    bias: call.opt_in(3),
                    input_scales: call.opt_in(4),
                    quantized: call.attr(0).as_bool(),
                    quant: parse_act_quant(call.attr(1).as_opt_str()),
                    y: ValueId(0),
                };
                let y = call.req_out(0);
                let glu = if call.attr(2).as_str() == "relu2" {
                    GluOrRelu2::Relu2 { x: ValueId(0), y }
                } else {
                    let Some(act) = parse_glu_act(
                        call.attr(2).as_str(),
                        call.attr(3).as_opt_f32(),
                        call.attr(4).as_opt_f32(),
                    ) else {
                        return Ok(false);
                    };
                    let Some(intermediate) = call.attr(6).as_opt_u32() else {
                        return Ok(false);
                    };
                    GluOrRelu2::Glu(poem_ir::GluMatch {
                        packed: Some(ValueId(0)),
                        gate: None,
                        up: None,
                        weights: None,
                        intermediate,
                        act,
                        limit: call.attr(5).as_opt_f32(),
                        y,
                    })
                };
                #[cfg(feature = "cuda")]
                return self.select_glu(&select, glu).map_err(crate::error::kernel);
                #[cfg(not(feature = "cuda"))]
                let _ = (select, glu);
            }
            "fused.matmul_moe_route" => {
                let Some(score) = parse_route_score(
                    call.attr(2).as_str(),
                    call.attr(3).as_bool(),
                    call.attr(4).as_f32(),
                ) else {
                    return Ok(false);
                };
                let Operation::Linear(Linear::Matmul { y: logits, .. }) = &nodes[0].op else {
                    return Ok(false);
                };
                return self
                    .try_matmul_moe_route(
                        call.req_in(0),
                        call.req_in(1),
                        call.opt_in(2),
                        call.opt_in(3),
                        call.attr(0).as_u32(),
                        call.attr(1).as_u32(),
                        score,
                        *logits,
                        call.req_out(0),
                        call.req_out(1),
                    )
                    .map_err(crate::error::kernel);
            }
            "fused.matmul_split_rows" => {
                if call.opt_in(2).is_none()
                    && call.opt_in(3).is_none()
                    && call.attr(1).as_opt_str().is_none()
                {
                    return self
                        .try_matmul_split_rows(
                            call.req_in(0),
                            call.req_in(1),
                            call.attr(0).as_u32(),
                            call.req_out(0),
                            call.req_out(1),
                        )
                        .map_err(crate::error::kernel);
                }
            }
            "fused.lse_sink" => {
                let Operation::Attn(Attn::Paged {
                    o,
                    lse: Some(lse),
                    floor,
                    ..
                }) = &nodes[0].op
                else {
                    return Ok(false);
                };
                let attn = Attn::Paged {
                    q: call.req_in(0),
                    plan: call.req_in(1),
                    cache: call.req_in(2),
                    mask: call.opt_in(4),
                    selection: None,
                    bias: None,
                    floor: *floor,
                    window: call.attr(3).as_opt_u32(),
                    head_dim: call.attr(0).as_u32(),
                    kv_heads: call.attr(1).as_u32(),
                    causal: true,
                    sm_scale: call.attr(2).as_f32(),
                    selected: None,
                    rel: None,
                    o: *o,
                    lse: Some(*lse),
                };
                self.lse_sink(&attn, call.req_in(3), call.req_out(0))
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.pool_attention" => {
                let (
                    Some(Node {
                        op:
                            Operation::Attn(Attn::Paged {
                                o: o1,
                                lse: Some(lse1),
                                ..
                            }),
                        ..
                    }),
                    Some(Node {
                        op: Operation::Attn(Attn::PoolLse { o: o2, lse: lse2, .. }),
                        ..
                    }),
                    Some(Node {
                        op:
                            Operation::Attn(Attn::Sink {
                                o: mo,
                                lse: mlse,
                                o_out: sink_out,
                                ..
                            }),
                        ..
                    }),
                ) = (nodes.first(), nodes.get(1), nodes.get(33))
                else {
                    return Ok(false);
                };
                let q = call.req_in(0);
                let positions = call.req_in(3);
                let sink = call.req_in(6);
                let head_dim = call.attr(0).as_u32();
                let heads = call.attr(1).as_u32();
                let kv_heads = call.attr(2).as_u32();
                let ratio = call.attr(3).as_u32();
                let sm_scale = call.attr(4).as_f32();
                let rotated = call.attr(7).as_bool();
                let window = Attn::Paged {
                    q,
                    plan: call.req_in(1),
                    cache: call.req_in(2),
                    mask: None,
                    selection: None,
                    bias: None,
                    floor: call.opt_in(8),
                    window: call.attr(5).as_opt_u32(),
                    head_dim,
                    kv_heads,
                    causal: true,
                    sm_scale,
                    selected: None,
                    rel: None,
                    o: *o1,
                    lse: Some(*lse1),
                };
                let pool = Attn::PoolLse {
                    q,
                    positions,
                    request_of_token: call.req_in(4),
                    selection: call.opt_in(7),
                    entries: call.req_in(5),
                    ratio,
                    top_k: call.attr(6).as_opt_u32(),
                    heads,
                    head_dim,
                    sm_scale,
                    o: *o2,
                    lse: *lse2,
                };
                let merge = MergeLseSpec {
                    o1: *o1,
                    lse1: *lse1,
                    o2: *o2,
                    lse2: *lse2,
                    o: *mo,
                    lse: *mlse,
                };
                let sinked = Attn::Sink {
                    o: *mo,
                    lse: *mlse,
                    sink,
                    head_dim,
                    o_out: *sink_out,
                };
                let rotate = if rotated {
                    let (Some(rotary_dim), Some(theta)) =
                        (call.attr(8).as_opt_u32(), call.attr(9).as_opt_f32())
                    else {
                        return Ok(false);
                    };
                    Some(Elemwise::Rope {
                        q: *sink_out,
                        k: None,
                        positions,
                        head_dim,
                        theta,
                        freqs: None,
                        turn: Turn::Last {
                            rotary_dim,
                            interleaved: call.attr(10).as_bool(),
                            inverse: call.attr(11).as_bool(),
                            yarn: call.yarn_at(12),
                        },
                        q_out: call.req_out(0),
                        k_out: None,
                    })
                } else {
                    None
                };
                self.pool_attention(&window, &pool, merge, &sinked, rotate.as_ref())
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.pool_compress" => {
                let bpos = call.req_in(0);
                let breq = call.req_in(1);
                let brope = call.req_in(2);
                let pages = call.req_in(3);
                let weight = call.req_in(4);
                let pool = call.req_in(5);
                let write_page = call.req_in(6);
                let write_offset = call.req_in(7);
                let ape = call.opt_in(8);
                let head_dim = call.attr(0).as_u32();
                let ratio = call.attr(1).as_u32();
                let state = match (
                    call.opt_in(9),
                    call.opt_in(10),
                    call.opt_in(11),
                    call.opt_in(12),
                ) {
                    (Some(kv), Some(score), Some(s_page), Some(s_off)) => {
                        Some(Attn::PoolStateWrite {
                            kv,
                            score,
                            pages,
                            write_page: s_page,
                            write_offset: s_off,
                            head_dim,
                            ratio,
                        })
                    }
                    _ => None,
                };
                let g_idx = usize::from(state.is_some());
                let (
                    Some(Node {
                        op: Operation::Attn(Attn::PoolGather { entries, .. }),
                        ..
                    }),
                    Some(Node {
                        op:
                            Operation::Elemwise(Elemwise::Rope {
                                q: latent,
                                q_out: rotated,
                                ..
                            }),
                        ..
                    }),
                ) = (
                    nodes.get(g_idx),
                    nodes.len().checked_sub(2).and_then(|i| nodes.get(i)),
                )
                else {
                    return Ok(false);
                };
                let gather = Attn::PoolGather {
                    boundary_pos: bpos,
                    boundary_req: breq,
                    pages,
                    ape,
                    head_dim,
                    ratio,
                    entries: *entries,
                };
                let rotate = Elemwise::Rope {
                    q: *latent,
                    k: None,
                    positions: brope,
                    head_dim,
                    theta: call.attr(3).as_f32(),
                    freqs: None,
                    turn: Turn::Last {
                        rotary_dim: call.attr(2).as_u32(),
                        interleaved: call.attr(5).as_bool(),
                        inverse: call.attr(6).as_bool(),
                        yarn: call.yarn_at(7),
                    },
                    q_out: *rotated,
                    k_out: None,
                };
                let append = Attn::PoolKvAppend {
                    entries: *rotated,
                    boundary_pos: bpos,
                    boundary_req: breq,
                    pool,
                    write_page,
                    write_offset,
                };
                self.pool_compress(
                    state.as_ref(),
                    &gather,
                    weight,
                    call.attr(4).as_f32(),
                    *latent,
                    &rotate,
                    &append,
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.mla_prefill_expanded" => {
                let kv_b = call.req_in(3);
                let plan = call.req_in(4);
                let pages = call.req_in(5);
                let o = call.req_out(0);
                let heads = call.attr(0).as_u32();
                let kv_lora_rank = call.attr(1).as_u32();
                let nope_dim = call.attr(2).as_u32();
                let v_head_dim = call.attr(3).as_u32();
                let sm_scale = call.attr(5).as_f32();
                let window = call.attr(6).as_opt_u32();
                let (split, q_nope, q_pe, aq_idx) = if let Some(q_b) = call.opt_in(0) {
                    let Some(rope_dim) = call.attr(4).as_opt_u32() else {
                        return Ok(false);
                    };
                    let Operation::Attn(Attn::MlaSplitQB { q_nope, q_pe, .. }) = &nodes[0].op
                    else {
                        return Ok(false);
                    };
                    (
                        Some(Attn::MlaSplitQB {
                            q_b,
                            heads,
                            nope_dim,
                            rope_dim,
                            q_nope: *q_nope,
                            q_pe: *q_pe,
                        }),
                        *q_nope,
                        *q_pe,
                        1usize,
                    )
                } else {
                    let (Some(q_nope), Some(q_pe)) = (call.opt_in(1), call.opt_in(2)) else {
                        return Ok(false);
                    };
                    (None, q_nope, q_pe, 0usize)
                };
                let (
                    Some(Node {
                        op: Operation::Attn(Attn::MlaAbsorbQ { q_latent, .. }),
                        ..
                    }),
                    Some(Node {
                        op: Operation::Attn(Attn::MlaPrefill { o: scored, .. }),
                        ..
                    }),
                ) = (nodes.get(aq_idx), nodes.get(aq_idx + 1))
                else {
                    return Ok(false);
                };
                let absorb_q = Attn::MlaAbsorbQ {
                    q_nope,
                    kv_b,
                    heads,
                    kv_lora_rank,
                    nope_dim,
                    v_head_dim,
                    q_latent: *q_latent,
                };
                let prefill = Attn::MlaPrefill {
                    q: *q_latent,
                    plan,
                    q_pe,
                    selection: None,
                    cache: pages,
                    window,
                    heads,
                    kv_lora_rank,
                    sm_scale,
                    o: *scored,
                    lse: None,
                };
                let absorb_out = Attn::MlaAbsorbOut {
                    latent: *scored,
                    kv_b,
                    heads,
                    kv_lora_rank,
                    v_head_dim,
                    nope_dim,
                    o,
                };
                self.mla_prefill_expanded(split.as_ref(), &absorb_q, &prefill, &absorb_out)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.index_topk_rope" => {
                let Operation::Elemwise(Elemwise::Rope { q_out: q_rot, .. }) = &nodes[0].op else {
                    return Ok(false);
                };
                let head_dim = call.attr(1).as_u32();
                let rotate = Elemwise::Rope {
                    q: call.req_in(0),
                    k: None,
                    positions: call.req_in(1),
                    head_dim,
                    theta: call.attr(3).as_f32(),
                    freqs: None,
                    turn: Turn::Last {
                        rotary_dim: call.attr(2).as_u32(),
                        interleaved: call.attr(6).as_bool(),
                        inverse: call.attr(7).as_bool(),
                        yarn: call.yarn_at(9),
                    },
                    q_out: *q_rot,
                    k_out: None,
                };
                let rank = Attn::IndexTopk {
                    q: *q_rot,
                    keys: call.req_in(2),
                    weights: call.opt_in(3),
                    heads: call.attr(0).as_u32(),
                    head_dim,
                    top_k: call.attr(4).as_u32(),
                    ratio: call.attr(5).as_u32(),
                    score: parse_index_score(call.attr(8).as_str()),
                    selection: call.req_out(0),
                };
                self.index_topk_rope(&rotate, &rank)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_prenorm_project" => {
                let Some(Node {
                    op: Operation::Linear(Linear::Matmul { act: normed, .. }),
                    ..
                }) = nodes.last()
                else {
                    return Ok(false);
                };
                let norm = HcNormSpec {
                    streams: call.req_in(0),
                    eps: call.attr(0).as_f32(),
                    y: *normed,
                };
                let project = HcProjectSpec {
                    normed: *normed,
                    weight: call.req_in(1),
                    stream_count: call.attr(1).as_u32(),
                    mixes: call.req_out(0),
                };
                self.hc_prenorm_project(norm, project)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_gates_norm" => {
                let Some(pre_x) = trailing_rmsnorm_input(nodes) else {
                    return Ok(false);
                };
                let gates = HcGatesSpec {
                    normed: call.req_in(0),
                    streams: call.req_in(1),
                    scale: call.req_in(2),
                    base: call.req_in(3),
                    stream_count: call.attr(0).as_u32(),
                    gate_eps: call.attr(1).as_f32(),
                    alpha: call.attr(2).as_f32(),
                    sinkhorn: call.attr(3).as_u32(),
                    comb: true,
                    x: pre_x,
                    post_mix: call.req_out(0),
                    comb_mix: call.req_out(1),
                };
                let norm = poem_ir::RmsnormMatch {
                    x: pre_x,
                    weight: NormWeight::Scale(call.req_in(4)),
                    axis: NormAxis::Row,
                    eps: call.attr(4).as_f32(),
                    y: call.req_out(2),
                };
                self.hc_gates_norm(gates, &norm)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.res_blend_rmsnorm" => {
                let Some(mid) = trailing_rmsnorm_input(nodes) else {
                    return Ok(false);
                };
                let block_count = call.attr(2).as_u32() as usize;
                let blocks = (0..block_count).map(|i| call.req_in(4 + i)).collect();
                let blend = poem_ir::ResBlendMatch {
                    prefix: call.req_in(0),
                    blocks,
                    weight: call.req_in(1),
                    proj: call.req_in(2),
                    eps: call.attr(0).as_f32(),
                    y: mid,
                };
                let norm = poem_ir::RmsnormMatch {
                    x: mid,
                    weight: NormWeight::Scale(call.req_in(3)),
                    axis: NormAxis::Row,
                    eps: call.attr(1).as_f32(),
                    y: call.req_out(0),
                };
                self.res_blend_rmsnorm(&blend, &norm)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_pre" => {
                let (Some((normed, mixes)), Some(pre_x)) =
                    (hc_matmul_ids(nodes), trailing_rmsnorm_input(nodes))
                else {
                    return Ok(false);
                };
                let streams = call.req_in(0);
                let stream_count = call.attr(1).as_u32();
                let norm = HcNormSpec {
                    streams,
                    eps: call.attr(0).as_f32(),
                    y: normed,
                };
                let project = HcProjectSpec {
                    normed,
                    weight: call.req_in(1),
                    stream_count,
                    mixes,
                };
                let gates = HcGatesSpec {
                    normed: mixes,
                    streams,
                    scale: call.req_in(2),
                    base: call.req_in(3),
                    stream_count,
                    gate_eps: call.attr(2).as_f32(),
                    alpha: call.attr(3).as_f32(),
                    sinkhorn: call.attr(4).as_u32(),
                    comb: true,
                    x: pre_x,
                    post_mix: call.req_out(0),
                    comb_mix: call.req_out(1),
                };
                let rmsnorm = poem_ir::RmsnormMatch {
                    x: pre_x,
                    weight: NormWeight::Scale(call.req_in(4)),
                    axis: NormAxis::Row,
                    eps: call.attr(5).as_f32(),
                    y: call.req_out(2),
                };
                self.hc_pre(norm, project, gates, &rmsnorm)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_fold_pre" => {
                let (Some((normed, mixes)), Some(pre_x)) =
                    (hc_matmul_ids(nodes), trailing_rmsnorm_input(nodes))
                else {
                    return Ok(false);
                };
                let folded = call.req_out(0);
                let stream_count = call.attr(1).as_u32();
                let fold = HcFoldSpec {
                    x: call.req_in(0),
                    streams: call.req_in(1),
                    post_mix: call.req_in(2),
                    comb_mix: call.req_in(3),
                    y: folded,
                };
                let norm = HcNormSpec {
                    streams: folded,
                    eps: call.attr(0).as_f32(),
                    y: normed,
                };
                let project = HcProjectSpec {
                    normed,
                    weight: call.req_in(4),
                    stream_count,
                    mixes,
                };
                let gates = HcGatesSpec {
                    normed: mixes,
                    streams: folded,
                    scale: call.req_in(5),
                    base: call.req_in(6),
                    stream_count,
                    gate_eps: call.attr(2).as_f32(),
                    alpha: call.attr(3).as_f32(),
                    sinkhorn: call.attr(4).as_u32(),
                    comb: true,
                    x: pre_x,
                    post_mix: call.req_out(1),
                    comb_mix: call.req_out(2),
                };
                let rmsnorm = poem_ir::RmsnormMatch {
                    x: pre_x,
                    weight: NormWeight::Scale(call.req_in(7)),
                    axis: NormAxis::Row,
                    eps: call.attr(5).as_f32(),
                    y: call.req_out(3),
                };
                self.hc_fold_pre(fold, norm, project, gates, &rmsnorm)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.norm_rope_last_append" => {
                let Some(Node {
                    op: Operation::Elemwise(Elemwise::Rope { q: y, .. }),
                    ..
                }) = nodes.len().checked_sub(2).and_then(|i| nodes.get(i))
                else {
                    return Ok(false);
                };
                let spec = NormRopeLastAppendSpec {
                    x: call.req_in(0),
                    weight: call.req_in(1),
                    head_dim: call.attr(0).as_u32(),
                    eps: call.attr(3).as_f32(),
                    positions: call.req_in(2),
                    rotary_dim: call.attr(1).as_u32(),
                    theta: call.attr(2).as_f32(),
                    interleaved: call.attr(4).as_bool(),
                    inverse: call.attr(5).as_bool(),
                    yarn: call.yarn_at(6),
                    y: *y,
                    cache: call.req_in(3),
                    write_page: call.req_in(4),
                    write_offset: call.req_in(5),
                };
                self.norm_rope_last_append(spec)
                    .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.norm_rope_pair" => {
                let Some(Node {
                    op: Operation::Elemwise(Elemwise::Rope { q: kv_y, .. }),
                    ..
                }) = nodes.len().checked_sub(2).and_then(|i| nodes.get(i))
                else {
                    return Ok(false);
                };
                let head_dim = call.attr(0).as_u32();
                let rotary_dim = call.attr(1).as_u32();
                let theta = call.attr(2).as_f32();
                let interleaved = call.attr(5).as_bool();
                let inverse = call.attr(6).as_bool();
                let yarn = call.yarn_at(7);
                let positions = call.req_in(3);
                let q = NormRopeTailSpec {
                    x: call.req_in(0),
                    weight: None,
                    head_dim,
                    eps: call.attr(3).as_f32(),
                    positions,
                    rotary_dim,
                    theta,
                    interleaved,
                    inverse,
                    yarn,
                    y: call.req_out(0),
                };
                let kv = NormRopeLastAppendSpec {
                    x: call.req_in(1),
                    weight: call.req_in(2),
                    head_dim,
                    eps: call.attr(4).as_f32(),
                    positions,
                    rotary_dim,
                    theta,
                    interleaved,
                    inverse,
                    yarn,
                    y: *kv_y,
                    cache: call.req_in(4),
                    write_page: call.req_in(5),
                    write_offset: call.req_in(6),
                };
                self.norm_rope_pair(q, kv).map_err(crate::error::kernel)?;
                return Ok(true);
            }
            _ => return self.try_shared_pack_cover(sym, call),
        }
        Ok(false)
    }

    #[cfg(feature = "rocm")]
    fn try_pack_cover(
        &mut self,
        sym: &str,
        call: &BoundCall,
        nodes: &[Node],
    ) -> Result<bool, KernelError> {
        match sym {
            "fused.residual_add_rmsnorm" => {
                let (x, y, w) = (call.req_in(0), call.req_in(1), call.req_in(2));
                let (y_out, out) = (call.req_out(0), call.req_out(1));
                let plus_one = call.attr(0).as_bool();
                let eps = call.attr(1).as_f32();
                let run_it = || {
                    let mut y_dst =
                        self.inplace_target("fused.residual_add_rmsnorm", y, y_out)?;
                    kernels_cuda::elemwise::norm_residual::residual_add_rmsnorm(
                        self.ctx(),
                        self.tensor(x),
                        &mut y_dst,
                        self.tensor(w),
                        plus_one,
                        eps,
                        &mut self.tensor(out),
                    )
                };
                let ran = if self.lane_shaped(out) {
                    self.unseated(run_it)
                } else {
                    run_it()
                };
                ran.map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.rmsnorm_residual_add" => {
                let (x, y, weight) = (call.req_in(0), call.req_in(1), call.req_in(2));
                let (t, y_out) = (call.req_out(0), call.req_out(1));
                let eps = call.attr(0).as_f32();
                let scale = match (call.opt_in(3), call.opt_out(2)) {
                    (Some(by), Some(s_out)) => Some((by, s_out)),
                    _ => None,
                };
                let post = match (call.opt_in(4), call.attr(1).as_opt_f32(), call.opt_out(3)) {
                    (Some(pw), Some(peps), Some(p_out)) => {
                        Some((pw, call.attr(2).as_bool(), peps, p_out))
                    }
                    _ => None,
                };
                let run_it = || {
                    let mut t_tensor = self.tensor(t);
                    let mut y_tensor =
                        self.inplace_target("fused.rmsnorm_residual_add", y, y_out)?;
                    let mut scaled_tensor = scale.map(|(_, s_out)| self.tensor(s_out));
                    let mut post_tensor = post.map(|(_, _, _, p_out)| self.tensor(p_out));
                    let scale_arg = match (scale, scaled_tensor.as_mut()) {
                        (Some((by, _)), Some(out_t)) => Some((self.tensor(by), out_t)),
                        _ => None,
                    };
                    let post_arg = match (post, post_tensor.as_mut()) {
                        (Some((pw, plus_one, peps, _)), Some(out_t)) => {
                            Some(kernels_cuda::elemwise::norm_residual::PostNorm {
                                weight: self.tensor(pw),
                                plus_one,
                                eps: peps,
                                out: out_t,
                            })
                        }
                        _ => None,
                    };
                    kernels_cuda::elemwise::norm_residual::rmsnorm_residual_add(
                        self.ctx(),
                        self.tensor(x),
                        self.tensor(weight),
                        eps,
                        &mut t_tensor,
                        &mut y_tensor,
                        scale_arg,
                        post_arg,
                    )
                };
                let ran = if self.lane_shaped(t) {
                    self.unseated(run_it)
                } else {
                    run_it()
                };
                ran.map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.residual_add_rmsnorm_matmul" => {
                if call.opt_in(4).is_none()
                    && call.opt_in(5).is_none()
                    && call.attr(2).as_opt_str().is_none()
                {
                    self.norm_matmul_cover(
                        call.req_in(0),
                        call.req_in(1),
                        call.req_out(0),
                        call.req_in(2),
                        call.attr(0).as_bool(),
                        call.attr(1).as_f32(),
                        call.req_out(1),
                        call.req_in(3),
                        call.req_out(2),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.residual_add_rmsnorm_matmul_swiglu_matmul" => {
                if call.opt_in(5).is_none()
                    && call.opt_in(6).is_none()
                    && call.opt_in(7).is_none()
                    && call.opt_in(8).is_none()
                    && call.attr(3).as_opt_str().is_none()
                    && call.attr(4).as_opt_str().is_none()
                    && let Some(packed) = nodes.iter().find_map(|n| match &n.op {
                        Operation::Linear(Linear::Matmul { y, .. }) => Some(*y),
                        _ => None,
                    })
                    && let Some(Node {
                        op: Operation::Linear(Linear::Matmul { act: h, .. }),
                        ..
                    }) = nodes.last()
                {
                    self.norm_mlp_cover(
                        call.req_in(0),
                        call.req_in(1),
                        call.req_out(0),
                        call.req_in(2),
                        call.attr(0).as_bool(),
                        call.attr(1).as_f32(),
                        call.req_out(1),
                        call.req_in(3),
                        call.req_in(4),
                        call.attr(2).as_u32(),
                        packed,
                        *h,
                        call.req_out(2),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.norm_rope" => {
                if call.attr(0).as_str() == "first"
                    && let (Some(weight), Some(span)) = (call.opt_in(2), call.attr(3).as_opt_u32())
                {
                    let (x, positions, q_out) =
                        (call.req_in(0), call.req_in(1), call.req_out(0));
                    let head_dim = call.attr(1).as_u32();
                    let rotary_dim = call.attr(2).as_u32();
                    let theta = call.attr(4).as_f32();
                    let eps = call.attr(5).as_f32();
                    let run_it = || {
                        kernels_cuda::elemwise::norm_rope::rmsnorm_rope_partial_q(
                            self.ctx(),
                            self.tensor(x),
                            self.tensor(weight),
                            head_dim,
                            eps,
                            self.tensor(positions),
                            rotary_dim,
                            theta,
                            span,
                            &mut self.tensor(q_out),
                        )
                    };
                    let ran = if self.lane_shaped(q_out) {
                        self.unseated(run_it)
                    } else {
                        run_it()
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.gdn_step" => {
                let (qkvz, conv_weight, conv_state) =
                    (call.req_in(0), call.req_in(1), call.req_in(2));
                let (ba, dt_bias, a_log, state) = (
                    call.req_in(3),
                    call.req_in(4),
                    call.req_in(5),
                    call.req_in(6),
                );
                let (qkv, z, y) = (call.req_out(0), call.req_out(1), call.req_out(2));
                let conv_width = call.attr(1).as_u32();
                let dilation = call.attr(2).as_u32();
                let k_heads = call.attr(3).as_u32();
                let v_heads = call.attr(4).as_u32();
                let k_dim = call.attr(5).as_u32();
                let v_dim = call.attr(6).as_u32();
                if !self.rs_extended() && self.rs_buffered(qkv) {
                    const OP: &str = "fused.gdn_step";
                    let Some(Node {
                        op: Operation::Ssm(Ssm::CausalConv1d { y: conv, .. }),
                        ..
                    }) = nodes.get(1)
                    else {
                        return Ok(false);
                    };
                    let conv_pool = self.recurrent_absolute(conv_state);
                    let pool = self.recurrent_absolute(state);
                    let x_plane = self.rs_plane(OP, qkv).map_err(crate::error::kernel)?;
                    let k_plane = self
                        .rs_planes()
                        .and_then(|planes| planes.keys_of(*conv))
                        .map(|(plane, _, _)| plane);
                    if let Some(k_plane) = k_plane {
                        let conv_carry = self
                            .rs_carry(OP, &[x_plane, k_plane], &conv_pool)
                            .map_err(crate::error::kernel)?;
                        let step_planes = self
                            .gdn_planes(OP, ba, y)
                            .map_err(crate::error::kernel)?;
                        let step_carry = self
                            .rs_carry(OP, &step_planes, &pool)
                            .map_err(crate::error::kernel)?;
                        let done = kernels_cuda::ssm::gdn_step_fused_carried(
                            self.ctx(),
                            self.tensor(qkvz),
                            self.tensor(conv_weight),
                            &crate::run::one_token(conv_pool),
                            conv_width,
                            dilation,
                            self.tensor(ba),
                            self.tensor(dt_bias),
                            self.tensor(a_log),
                            &crate::run::one_token(pool),
                            k_heads,
                            v_heads,
                            k_dim,
                            v_dim,
                            &mut self.tensor(qkv),
                            &mut self.tensor(z),
                            &mut self.tensor(y),
                            &conv_carry,
                            &step_carry,
                        )
                        .map_err(crate::error::kernel)?;
                        if done {
                            return Ok(true);
                        }
                    }
                } else if !self.rs_extended() && !self.rs_buffered(qkv) {
                    let done = kernels_cuda::ssm::gdn_step_fused(
                        self.ctx(),
                        self.tensor(qkvz),
                        self.tensor(conv_weight),
                        &crate::run::one_token(self.recurrent_absolute(conv_state)),
                        conv_width,
                        dilation,
                        self.tensor(ba),
                        self.tensor(dt_bias),
                        self.tensor(a_log),
                        &crate::run::one_token(self.recurrent_absolute(state)),
                        k_heads,
                        v_heads,
                        k_dim,
                        v_dim,
                        &mut self.tensor(qkv),
                        &mut self.tensor(z),
                        &mut self.tensor(y),
                    )
                    .map_err(crate::error::kernel)?;
                    if done {
                        self.rs_move("ssm.causal_conv1d", qkv, self.tensor(qkv))
                            .map_err(crate::error::kernel)?;
                        self.rs_move("ssm.gdn_gates", ba, self.tensor(ba))
                            .map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                }
                return Ok(false);
            }
            "fused.q_gate_norm_rope_append" => {
                if let Some(q) = call.opt_out(0) {
                    let done = kernels_cuda::attn::qkv_append::q_gate_k_norm_rope_append(
                        self.ctx(),
                        self.tensor(call.req_in(0)),
                        self.tensor(call.req_in(1)),
                        self.tensor(call.req_in(2)),
                        self.tensor(call.req_in(3)),
                        self.tensor(call.req_in(4)),
                        self.tensor(call.req_in(5)),
                        call.attr(2).as_f32(),
                        call.attr(3).as_f32(),
                        &self.pool(call.req_in(6)),
                        self.tensor(call.req_in(7)),
                        self.tensor(call.req_in(8)),
                        call.attr(1).as_u32(),
                        call.attr(4).as_u32(),
                        call.attr(5).as_u32(),
                        call.attr(6).as_f32(),
                        &mut self.tensor(call.req_out(2)),
                        &mut self.tensor(call.req_out(1)),
                        &mut self.tensor(q),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(done);
                }
            }
            "fused.matmul_glu" => {
                if call.opt_in(2).is_none()
                    && call.opt_in(3).is_none()
                    && call.attr(5).as_opt_str().is_none()
                    && call.attr(0).as_str() == "geglu_tanh"
                    && call.attr(3).as_opt_f32().is_none()
                {
                    return self
                        .try_matmul_glu(
                            call.req_in(0),
                            call.req_in(1),
                            call.attr(4).as_u32(),
                            call.req_out(0),
                        )
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_swiglu_matmul" => {
                if call.opt_in(3).is_none()
                    && call.opt_in(4).is_none()
                    && call.opt_in(5).is_none()
                    && call.opt_in(6).is_none()
                    && call.attr(1).as_opt_str().is_none()
                    && call.attr(2).as_opt_str().is_none()
                    && let Some(Node {
                        op: Operation::Linear(Linear::Matmul { act: h, .. }),
                        ..
                    }) = nodes.last()
                {
                    return self
                        .try_matmul_swiglu_matmul(
                            call.req_in(0),
                            call.req_in(1),
                            call.req_in(2),
                            *h,
                            call.req_out(0),
                        )
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_softcap" => {
                if call.opt_in(2).is_none()
                    && call.opt_in(3).is_none()
                    && call.attr(1).as_opt_str().is_none()
                {
                    return self
                        .try_matmul_softcap(
                            call.req_in(0),
                            call.req_in(1),
                            call.attr(0).as_f32(),
                            call.req_out(0),
                        )
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_bias" => {
                if call.opt_in(3).is_none()
                    && call.opt_in(4).is_none()
                    && call.attr(0).as_opt_str().is_none()
                {
                    return self
                        .try_matmul_bias(
                            call.req_in(0),
                            call.req_in(1),
                            call.req_in(2),
                            call.req_out(0),
                        )
                        .map_err(crate::error::kernel);
                }
            }
            "fused.moe_experts" => {
                if call.opt_in(9).is_some() || call.attr(4).as_str() == "relu2" {
                    return Ok(false);
                }
                let Some((packed, hidden, routed, sum_routed, summed)) = moe_internal_ids(nodes)
                else {
                    return Ok(false);
                };
                let Some(act) = parse_glu_act(
                    call.attr(4).as_str(),
                    call.attr(5).as_opt_f32(),
                    call.attr(6).as_opt_f32(),
                ) else {
                    return Ok(false);
                };
                let Some(intermediate) = call.attr(8).as_opt_u32() else {
                    return Ok(false);
                };
                let (x, routes, weights) = (call.req_in(0), call.req_in(1), call.req_in(2));
                let (bank, down_bank) = (call.req_in(3), call.req_in(4));
                let (bias, down_bias) = (call.opt_in(5), call.opt_in(6));
                let (bank_in_s, down_in_s) = (call.opt_in(7), call.opt_in(8));
                let (shared_in, gate_in) = (call.opt_in(10), call.opt_in(11));
                let out_y = call.req_out(0);
                let weights_first = call.attr(9).as_bool();
                let gated_shared = call.attr(12).as_bool();
                let select = Linear::MoeSelect {
                    x,
                    bank,
                    bias,
                    routes,
                    input_scales: bank_in_s,
                    quantized: call.attr(0).as_bool(),
                    quant: parse_act_quant(call.attr(1).as_opt_str()),
                    y: packed,
                };
                let glu = poem_ir::GluMatch {
                    packed: Some(packed),
                    gate: None,
                    up: None,
                    weights: weights_first.then_some(weights),
                    intermediate,
                    act,
                    limit: call.attr(7).as_opt_f32(),
                    y: hidden,
                };
                let down = Linear::MoeSelect {
                    x: hidden,
                    bank: down_bank,
                    bias: down_bias,
                    routes,
                    input_scales: down_in_s,
                    quantized: call.attr(2).as_bool(),
                    quant: parse_act_quant(call.attr(3).as_opt_str()),
                    y: routed,
                };
                let sum = Linear::MoeCombine {
                    routed: sum_routed,
                    weights: (!weights_first).then_some(weights),
                    shared: (!gated_shared).then_some(shared_in).flatten(),
                    y: if gated_shared { summed } else { out_y },
                };
                let gate_add = if gated_shared {
                    let (Some(shared), Some(gate)) = (shared_in, gate_in) else {
                        return Ok(false);
                    };
                    Some(MoeGateAddSpec {
                        routed: summed,
                        shared,
                        gate,
                        y: out_y,
                    })
                } else {
                    None
                };
                if let Some(folded_gate) = self
                    .moe_experts_ordered(&select, &glu, &down, &sum, gate_add)
                    .map_err(crate::error::kernel)?
                {
                    if !folded_gate
                        && let Some(ga) = gate_add
                    {
                        kernels_cuda::linear::moe::sigmoid_gate_add(
                            self.ctx(),
                            self.tensor(ga.routed),
                            self.tensor(ga.shared),
                            self.tensor(ga.gate),
                            &mut self.tensor(ga.y),
                        )
                        .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
            }
            "fused.hc_norm_project" => {
                let (streams, weight, mixes) = (call.req_in(0), call.req_in(1), call.req_out(0));
                let eps = call.attr(0).as_f32();
                let stream_count = call.attr(1).as_u32();
                let run_it = || {
                    kernels_cuda::elemwise::hc_project::norm_project(
                        self.ctx(),
                        self.tensor(streams),
                        self.tensor(weight),
                        eps,
                        stream_count,
                        &mut self.tensor(mixes),
                    )
                };
                let ran = if self.lane_shaped(mixes) {
                    self.unseated(run_it)
                } else {
                    run_it()
                };
                ran.map_err(crate::error::kernel)?;
                return Ok(true);
            }
            _ => return self.try_shared_pack_cover(sym, call),
        }
        Ok(false)
    }

    /// Pack covers shared between CUDA and ROCm (dispatched purely from [`BoundCall`]).
    fn try_shared_pack_cover(
        &mut self,
        sym: &str,
        call: &BoundCall,
    ) -> Result<bool, KernelError> {
        match sym {
            "fused.qkv_fused_qknorm_rope_vnorm_write" => {
                return self.try_qkv_fused_write(call);
            }
            "fused.softcap" => {
                let mut dst = self
                    .inplace_target("fused.softcap", call.req_in(0), call.req_out(0))
                    .map_err(crate::error::kernel)?;
                kernels_cuda::attn::merge::logit_softcap(
                    self.ctx(),
                    &mut dst,
                    call.attr(0).as_f32(),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.mla_latents" => {
                kernels_cuda::attn::mla::latents(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    call.attr(1).as_f32(),
                    call.attr(0).as_u32(),
                    &mut self.tensor(call.req_out(0)),
                    &mut self.tensor(call.req_out(1)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.mla_latents_rope" => {
                kernels_cuda::attn::mla::latents_rope(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    call.attr(1).as_f32(),
                    call.attr(0).as_u32(),
                    call.attr(2).as_u32(),
                    call.attr(4).as_f32(),
                    &mut self.tensor(call.req_out(0)),
                    &mut self.tensor(call.req_out(1)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_mix" => {
                kernels_cuda::elemwise::hc::mix(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    call.attr(0).as_u32(),
                    &mut self.tensor(call.req_out(0)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_inject" => {
                let o_t = self.tensor(call.req_in(0));
                let hyper_t = self.tensor(call.req_in(2));
                let mut dst = self.tensor(call.req_out(0));
                if dst.ptr != hyper_t.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[hyper_t], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                kernels_cuda::elemwise::hc::inject(
                    self.ctx(),
                    o_t,
                    self.tensor(call.req_in(1)),
                    call.attr(0).as_u32(),
                    &mut dst,
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.clamp" => {
                let src = self.tensor(call.req_in(0));
                let mut dst = self.tensor(call.req_out(0));
                if let (Some(lo), Some(hi)) = (call.attr(0).as_opt_f32(), call.attr(1).as_opt_f32())
                {
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::pointwise::clamp(self.ctx(), lo, hi, &mut dst)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                if let (Some(lo), Some(hi)) = (call.opt_in(1), call.opt_in(2)) {
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::pointwise::clamp_learned(
                        self.ctx(),
                        self.tensor(lo),
                        self.tensor(hi),
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.standardize" => {
                let src = self.tensor(call.req_in(0));
                let mut dst = self.tensor(call.req_out(0));
                if dst.ptr != src.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                kernels_cuda::elemwise::norm::standardize(
                    self.ctx(),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    &mut dst,
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            #[cfg(not(feature = "rocm"))]
            "fused.snake" => {
                let src = self.tensor(call.req_in(0));
                let mut dst = self.tensor(call.req_out(0));
                if dst.ptr != src.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                kernels_cuda::elemwise::pointwise::snake(
                    self.ctx(),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    &mut dst,
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.ple_gate" => {
                kernels_cuda::elemwise::hc::ple_gate(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    call.attr(0).as_u32(),
                    &mut self.tensor(call.req_out(0)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_rmsnorm_f32" => {
                kernels_cuda::elemwise::hc::rmsnorm_f32(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    call.attr(0).as_f32(),
                    &mut self.tensor(call.req_out(0)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_collapse" => {
                kernels_cuda::elemwise::hc::collapse(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    self.tensor(call.req_in(3)),
                    call.attr(0).as_u32(),
                    call.attr(1).as_f32(),
                    &mut self.tensor(call.req_out(0)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.gate_sigmoid_mul" => {
                let (x, gate, y) = (call.req_in(0), call.req_in(1), call.req_out(0));
                let src = self.tensor(x);
                let mut dst = self.tensor(y);
                if dst.ptr != src.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                if call.attr(0).as_bool() {
                    let gate_t = self.tensor(gate);
                    let head_dim = src.width / gate_t.width;
                    kernels_cuda::elemwise::gate::sigmoid_mul_heads(
                        self.ctx(),
                        gate_t,
                        head_dim,
                        call.attr(1).as_f32(),
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                } else {
                    let fan = self.plane_fan(x);
                    kernels_cuda::elemwise::gate::sigmoid_mul(
                        self.ctx(),
                        self.tensor(gate),
                        fan,
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                }
                return Ok(true);
            }
            "fused.relu2" => {
                let (x, y) = (call.req_in(0), call.req_out(0));
                let fan = self.plane_fan(y);
                kernels_cuda::linear::glu::relu2(
                    self.ctx(),
                    self.tensor(x),
                    fan,
                    &mut self.tensor(y),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.moe_sigmoid_gate_add" => {
                kernels_cuda::linear::moe::sigmoid_gate_add(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    &mut self.tensor(call.req_out(0)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.modulate" => {
                let x_t = self.tensor(call.req_in(0));
                let m_t = self.tensor(call.req_in(1));
                let lanes_t = call.opt_in(2).map(|l| self.tensor(l));
                let mut y_t = self.tensor(call.req_out(0));
                match call.attr(0).as_str() {
                    "scale_shift" => kernels_cuda::elemwise::modulate::scale_shift(
                        self.ctx(),
                        x_t,
                        m_t,
                        lanes_t,
                        &mut y_t,
                    ),
                    "scale" => kernels_cuda::elemwise::modulate::scale(
                        self.ctx(),
                        x_t,
                        m_t,
                        lanes_t,
                        &mut y_t,
                    ),
                    "tanh_gate" => kernels_cuda::elemwise::modulate::tanh_gate(
                        self.ctx(),
                        x_t,
                        m_t,
                        lanes_t,
                        &mut y_t,
                    ),
                    _ => return Ok(false),
                }
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.moe_bias_sum" => {
                let (x, bias, routes, weights) = (
                    call.req_in(0),
                    call.req_in(1),
                    call.req_in(2),
                    call.req_in(3),
                );
                let y = call.req_out(0);
                #[cfg(not(feature = "rocm"))]
                {
                    let (bias_t, table) = self.expert_bank(bias);
                    kernels_cuda::linear::moe::bias_sum(
                        self.ctx(),
                        self.tensor(x),
                        bias_t,
                        self.tensor(routes),
                        self.tensor(weights),
                        &mut self.tensor(y),
                        table,
                    )
                    .map_err(crate::error::kernel)?;
                }
                #[cfg(feature = "rocm")]
                {
                    kernels_cuda::linear::moe::bias_sum(
                        self.ctx(),
                        self.tensor(x),
                        self.tensor(bias),
                        self.tensor(routes),
                        self.tensor(weights),
                        &mut self.tensor(y),
                        self.bank_table(bias),
                    )
                    .map_err(crate::error::kernel)?;
                }
                return Ok(true);
            }
            "fused.glu" => {
                if let Some(act) = parse_glu_act(
                    call.attr(0).as_str(),
                    call.attr(1).as_opt_f32(),
                    call.attr(2).as_opt_f32(),
                ) {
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
                    if self.lane_shaped(m.y) {
                        self.unseated(|| self.glu_op(&m))
                    } else {
                        self.glu_op(&m)
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.residual_add" => {
                let (x, y, y_out) = (call.req_in(0), call.req_in(1), call.req_out(0));
                if let Some(g) = call.opt_in(2) {
                    let lane_of_row = call.opt_in(3);
                    let run_it = || {
                        kernels_cuda::elemwise::modulate::gated_residual_add(
                            self.ctx(),
                            self.tensor(y),
                            self.tensor(g),
                            self.tensor(x),
                            lane_of_row.map(|lanes| self.tensor(lanes)),
                            &mut self.tensor(y_out),
                        )
                    };
                    if self.lane_shaped(y_out) {
                        self.unseated(run_it)
                    } else {
                        run_it()
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                let run_it = || {
                    let mut dst = self.inplace_target("fused.residual_add", y, y_out)?;
                    kernels_cuda::elemwise::pointwise::residual_add(
                        self.ctx(),
                        self.tensor(x),
                        &mut dst,
                    )
                };
                if self.lane_shaped(y_out) {
                    self.unseated(run_it)
                } else {
                    run_it()
                }
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.add_bias" => {
                let src = self.tensor(call.req_in(0));
                let mut dst = self.tensor(call.req_out(0));
                if dst.ptr != src.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                kernels_cuda::elemwise::pointwise::add_bias(
                    self.ctx(),
                    self.tensor(call.req_in(1)),
                    &mut dst,
                )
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
                kernels_cuda::elemwise::hc::gates(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    self.tensor(call.req_in(3)),
                    call.attr(1).as_u32(),
                    call.attr(2).as_f32(),
                    call.attr(3).as_f32(),
                    call.attr(4).as_u32(),
                    !call.attr(0).as_bool(),
                    &mut self.tensor(call.req_out(0)),
                    &mut self.tensor(call.req_out(1)),
                    &mut self.tensor(call.req_out(2)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.hc_fold" => {
                kernels_cuda::elemwise::hc::fold(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    self.tensor(call.req_in(3)),
                    &mut self.tensor(call.req_out(0)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.merge_lse" => {
                kernels_cuda::attn::merge::merge_lse(
                    self.ctx(),
                    self.tensor(call.req_in(0)),
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    self.tensor(call.req_in(3)),
                    call.attr(0).as_u32(),
                    call.attr(1).as_u32(),
                    &mut self.tensor(call.req_out(0)),
                    &mut self.tensor(call.req_out(1)),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.index_layernorm_rope" => {
                let src = self.tensor(call.req_in(0));
                let mut dst = self.tensor(call.req_out(0));
                if dst.ptr != src.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                kernels_cuda::attn::index::layernorm_rope(
                    self.ctx(),
                    &mut dst,
                    self.tensor(call.req_in(1)),
                    self.tensor(call.req_in(2)),
                    self.tensor(call.req_in(3)),
                    call.attr(0).as_f32(),
                    call.attr(1).as_u32(),
                    call.attr(2).as_f32(),
                )
                .map_err(crate::error::kernel)?;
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
                if self.lane_shaped(m.y) {
                    self.unseated(|| self.layernorm_op(&m))
                } else {
                    self.layernorm_op(&m)
                }
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.rmsnorm_gated" => {
                let act = match call.attr(2).as_str() {
                    "silu" => GateActivation::Silu,
                    "sigmoid" => GateActivation::Sigmoid,
                    _ => return Ok(false),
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
                if self.lane_shaped(m.y) {
                    self.unseated(|| self.rmsnorm_gated_op(&m))
                } else {
                    self.rmsnorm_gated_op(&m)
                }
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.rmsnorm" => {
                let weight = match (call.opt_in(1), call.attr(0).as_bool()) {
                    (None, _) => NormWeight::None,
                    (Some(w), false) => NormWeight::Scale(w),
                    (Some(w), true) => NormWeight::PlusOne(w),
                };
                let axis = match (call.attr(2).as_str(), call.attr(3).as_opt_u32()) {
                    ("row", _) => NormAxis::Row,
                    ("per_head", Some(d)) => NormAxis::Head(d),
                    ("grouped", Some(d)) => NormAxis::Group(d),
                    _ => return Ok(false),
                };
                let m = poem_ir::RmsnormMatch {
                    x: call.req_in(0),
                    weight,
                    axis,
                    eps: call.attr(1).as_f32(),
                    y: call.req_out(0),
                };
                if self.lane_shaped(m.y) {
                    self.unseated(|| self.rmsnorm_op(&m))
                } else {
                    self.rmsnorm_op(&m)
                }
                .map_err(crate::error::kernel)?;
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
                if self.lane_shaped(m.y) {
                    self.unseated(|| self.norm_gate_op(&m))
                } else {
                    self.norm_gate_op(&m)
                }
                .map_err(crate::error::kernel)?;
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
                if self.lane_shaped(m.y) {
                    self.unseated(|| self.res_blend_op(&m))
                } else {
                    self.res_blend_op(&m)
                }
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            "fused.index_rope" => {
                let src = self.tensor(call.req_in(0));
                let mut dst = self.tensor(call.req_out(0));
                if dst.ptr != src.ptr {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                        .map_err(crate::error::kernel)?;
                }
                kernels_cuda::attn::index::rope(
                    self.ctx(),
                    &mut dst,
                    self.tensor(call.req_in(1)),
                    call.attr(0).as_u32(),
                    call.attr(1).as_u32(),
                    call.attr(2).as_u32(),
                    call.attr(3).as_f32(),
                )
                .map_err(crate::error::kernel)?;
                return Ok(true);
            }
            _ => {}
        }
        Ok(false)
    }

    fn try_qkv_fused_write(&mut self, call: &BoundCall) -> Result<bool, KernelError> {
        let form = call.attr(0).as_str();
        let d = call.attr(1).as_u32();
        if d == 0 {
            return Ok(false);
        }
        let kv_width = call.attr(3).as_u32();
        let kv_heads = match call.attr(5).as_opt_u32() {
            Some(h) => h,
            None if kv_width.is_multiple_of(d) => kv_width / d,
            None => return Ok(false),
        };
        let qk_norm = matches!(form, "weighted_v" | "weighted" | "bare");
        let v_norm = form == "weighted_v";
        let span = if qk_norm {
            d / 2
        } else {
            let Some(s) = call.attr(12).as_opt_u32() else {
                return Ok(false);
            };
            s
        };
        let widths = match (call.attr(6).as_opt_u32(), call.attr(7).as_opt_u32()) {
            (Some(qk), Some(vw)) => [qk, vw],
            _ => [d, d],
        };
        kernels_cuda::attn::qkv_append::qkv_fused_qknorm_rope_vnorm_write(
            self.ctx(),
            self.tensor(call.req_in(0)),
            call.opt_in(1).map(|p| self.tensor(p)),
            call.opt_in(5).map(|w| self.tensor(w)),
            call.opt_in(6).map(|w| self.tensor(w)),
            v_norm,
            call.attr(8).as_opt_f32().unwrap_or(0.0),
            &self.pool(call.req_in(2)),
            self.tensor(call.req_in(3)),
            self.tensor(call.req_in(4)),
            kv_heads,
            d,
            call.attr(13).as_opt_f32().unwrap_or(0.0),
            call.attr(11).as_opt_u32().unwrap_or(0),
            span,
            qk_norm,
            call.attr(9).as_opt_f32().unwrap_or(1.0),
            widths,
            &mut self.tensor(call.req_out(0)),
        )
        .map_err(crate::error::kernel)?;
        Ok(true)
    }
}

#[cfg(not(feature = "rocm"))]
#[derive(Clone, Copy)]
pub(super) struct HcGatesSpec {
    pub(super) normed: ValueId,
    pub(super) streams: ValueId,
    pub(super) scale: ValueId,
    pub(super) base: ValueId,
    pub(super) stream_count: u32,
    pub(super) gate_eps: f32,
    pub(super) alpha: f32,
    pub(super) sinkhorn: u32,
    pub(super) comb: bool,
    pub(super) x: ValueId,
    pub(super) post_mix: ValueId,
    pub(super) comb_mix: ValueId,
}

#[cfg(not(feature = "rocm"))]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy)]
pub(super) enum GluOrRelu2 {
    Glu(poem_ir::GluMatch),
    Relu2 { x: ValueId, y: ValueId },
}

#[derive(Clone, Copy)]
pub(super) struct MoeGateAddSpec {
    pub(super) routed: ValueId,
    pub(super) shared: ValueId,
    pub(super) gate: ValueId,
    pub(super) y: ValueId,
}

fn parse_act_quant(s: Option<&str>) -> Option<ActQuant> {
    let s = s?;
    if s == "nvfp4" {
        Some(ActQuant::Nvfp4)
    } else if let Some(rest) = s.strip_prefix("e4m3_") {
        rest.parse::<u32>()
            .ok()
            .map(|gran| ActQuant::E4m3 { gran })
    } else {
        None
    }
}

fn parse_glu_act(name: &str, param: Option<f32>, up_cap: Option<f32>) -> Option<GluAct> {
    match name {
        "swiglu" => Some(GluAct::Swiglu),
        "swiglu_alpha" => Some(GluAct::SwigluAlpha { alpha: param? }),
        "geglu_tanh" => Some(GluAct::GegluTanh),
        "situ" => Some(GluAct::Situ {
            beta: param?,
            up_cap,
        }),
        _ => None,
    }
}

#[cfg(not(feature = "rocm"))]
fn parse_route_score(kind: &str, renormalize: bool, scaling: f32) -> Option<RouteScore> {
    match kind {
        "softmax" => Some(RouteScore::Softmax),
        "sigmoid" => Some(RouteScore::Sigmoid {
            renormalize,
            scaling,
        }),
        "sqrt_softplus" => Some(RouteScore::SqrtSoftplus {
            renormalize,
            scaling,
        }),
        _ => None,
    }
}

#[cfg(not(feature = "rocm"))]
fn parse_index_score(kind: &str) -> IndexScore {
    match kind {
        "block_max" => IndexScore::BlockMax,
        "pooled_tokens" => IndexScore::PooledTokens,
        _ => IndexScore::Pooled,
    }
}

/// Internal scratch SSA ids `(packed, hidden, routed, sum_routed, summed)`
/// for `fused.moe_experts` fallback/scratch paths.
fn moe_internal_ids(nodes: &[Node]) -> Option<(ValueId, ValueId, ValueId, ValueId, ValueId)> {
    let Operation::Linear(Linear::MoeSelect { y: packed, .. }) = &nodes.first()?.op else {
        return None;
    };
    let (hidden, routed) = nodes[1..].iter().find_map(|n| match &n.op {
        Operation::Linear(Linear::MoeSelect { x, y, .. }) => Some((*x, *y)),
        _ => None,
    })?;
    let (sum_routed, summed) = nodes[1..].iter().find_map(|n| match &n.op {
        Operation::Linear(Linear::MoeCombine { routed, y, .. }) => Some((*routed, *y)),
        _ => None,
    })?;
    Some((*packed, hidden, routed, sum_routed, summed))
}

/// Internal scratch SSA ids `(normed, mixes)` of the unique `hc_project` matmul
/// inside `fused.hc_pre` and `fused.hc_fold_pre`.
#[cfg(not(feature = "rocm"))]
fn hc_matmul_ids(nodes: &[Node]) -> Option<(ValueId, ValueId)> {
    nodes.iter().find_map(|n| match &n.op {
        Operation::Linear(Linear::Matmul { act, y, .. }) => Some((*act, *y)),
        _ => None,
    })
}

/// Internal scratch SSA id feeding a trailing 11- or 12-node `rmsnorm`
/// inside `fused.hc_gates_norm`, `fused.hc_pre`, `fused.hc_fold_pre`, and
/// `fused.res_blend_rmsnorm` for unfused fallback paths.
#[cfg(not(feature = "rocm"))]
fn trailing_rmsnorm_input(nodes: &[Node]) -> Option<ValueId> {
    [12usize, 11].into_iter().find_map(|nlen| {
        let idx = nodes.len().checked_sub(nlen)?;
        let prev = nodes.get(idx.checked_sub(1)?)?;
        let first = nodes.get(idx)?;
        let second = nodes.get(idx + 1)?;
        match (&prev.op, &first.op, &second.op) {
            (
                Operation::Elemwise(Elemwise::Cast { y, .. }),
                Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                Operation::Elemwise(Elemwise::Binary {
                    x: a,
                    y: b,
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }),
            ) if x == y && a == xf && b == xf => Some(*x),
            _ => None,
        }
    })
}

/// Kept for `dispatch/hip/custom.rs::routed_reader`.
#[cfg(feature = "rocm")]
pub(super) fn decode_moe_sigmoid_gate_add(nodes: &[Node]) -> Option<MoeGateAddSpec> {
    let [
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: routed, y: rf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: shared, y: sf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: gate, y: gf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Unary { x: sig_in, op: poem_ir::UnaryOp::Sigmoid, y: sig }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: gs }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: poem_ir::BinaryOp::Add, z: sum }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if sig_in == gf && m0 == sig && m1 == sf && a0 == rf && a1 == gs && c_in == sum {
        Some(MoeGateAddSpec {
            routed: *routed,
            shared: *shared,
            gate: *gate,
            y: *y,
        })
    } else {
        None
    }
}
