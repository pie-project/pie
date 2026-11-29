//! Non-destructive Laminar `Cover` Dispatcher for CUDA and ROCm (Poem 3.0 Axiom 1).
//!
//! Dispatches `Cover` realizations directly over the intact primitive nodes
//! `trace.nodes[cover.span]`:
//! - `Binding::SynthRegion(key)` -> synthesized row kernel (`Run::region`)
//! - `Binding::SynthAnchored(key)` -> contraction + epilogue (`Run::anchored`)
//! - `Binding::SynthEpilogue(key)` -> landed-product epilogue (`Run::epilogue`)
//! - `Binding::Pack(binding_id)` -> resolves `symbol` in `Run::piepack()` and
//!   dispatches the exact CUDA/ROCm kernel over `trace.nodes[cover.span]`.
//!
//! Returning `Ok(false)` lets `poem_exec::fire::walk` automatically descend
//! the laminar `Cover` tree to child covers and/or uncovered primitive leaves.

use poem_exec::KernelError;
#[cfg(feature = "rocm")]
use poem_ir::{GluAct, Ssm};
use poem_ir::{
    ActFn, Attn, Binding, Cover, Elemwise, Gather, Linear, Node, NormAxis, NormWeight, Operation,
    Trace, Turn, ValueId,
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
                            if self.try_pack_cover(Some(sym.as_str()), nodes)? {
                                self.walked(&nodes[0]);
                                return Ok(true);
                            }
                        }
                        None => {
                            let symbol = binding.map(|b| b.symbol.as_str());
                            if self.try_pack_cover(symbol, nodes)? {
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
        symbol: Option<&str>,
        nodes: &[Node],
    ) -> Result<bool, KernelError> {
        let sym = symbol.unwrap_or("");
        match sym {
            "fused.residual_add_rmsnorm" => {
                if nodes.len() == 5
                    && let Some((x, y, y_out)) = poem_ir::decode_residual_add(&nodes[0..4])
                    && let Operation::Elemwise(Elemwise::Rmsnorm {
                        x: norm_in,
                        weight: NormWeight::Scale(w) | NormWeight::PlusOne(w),
                        axis: NormAxis::Row,
                        eps,
                        y: out,
                    }) = &nodes[4].op
                    && *norm_in == y_out
                {
                    let plus_one = matches!(
                        nodes[4].op,
                        Operation::Elemwise(Elemwise::Rmsnorm {
                            weight: NormWeight::PlusOne(_),
                            ..
                        })
                    );
                    let run_it = || {
                        let mut y_dst =
                            self.inplace_target("fused.residual_add_rmsnorm", y, y_out)?;
                        kernels_cuda::elemwise::norm::residual_rmsnorm(
                            self.ctx(),
                            self.tensor(x),
                            &mut y_dst,
                            self.tensor(*w),
                            plus_one,
                            *eps,
                            &mut self.tensor(*out),
                        )
                    };
                    let landed = if self.lane_shaped(*out) {
                        self.unseated(run_it)
                    } else {
                        run_it()
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(landed);
                }
            }
            "fused.moe_mega" => {
                if let Some((select, GluOrRelu2::Glu(glu), down, sum, gate_add)) =
                    match_moe_4_or_5(nodes, self.values())
                {
                    #[cfg(feature = "cuda")]
                    if self
                        .moe_mega(select, &glu, down, sum)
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
            }
            "fused.moe_experts" => {
                if let Some((select, glu, down, norm, sum, gate_add)) =
                    match_moe_experts(nodes, self.values())
                {
                    #[cfg(feature = "cuda")]
                    {
                        self.moe_experts_or_fallback(select, glu, down, norm, sum, gate_add)
                            .map_err(crate::error::kernel)?;
                        return Ok(true);
                    }
                    #[cfg(not(feature = "cuda"))]
                    let _ = (select, glu, down, norm, sum, gate_add);
                }
            }
            "fused.moe_select_glu" => {
                if let Some((select, glu)) = match_moe_select_glu(nodes, self.values()) {
                    #[cfg(feature = "cuda")]
                    return self.select_glu(select, glu).map_err(crate::error::kernel);
                    #[cfg(not(feature = "cuda"))]
                    let _ = (select, glu);
                }
            }
            "fused.matmul_moe_route" => {
                if let [
                    Node {
                        op:
                            Operation::Linear(Linear::Matmul {
                                act,
                                w,
                                input_scales: None,
                                scales: None,
                                quant: None,
                                logits: false,
                                y: logits,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Linear(Linear::MoeRoute {
                                ids: None,
                                table: None,
                                logits: route_logits,
                                bias,
                                scale,
                                hint: _,
                                experts,
                                top_k,
                                score,
                                routes,
                                weights,
                            }),
                        ..
                    },
                ] = nodes
                    && route_logits == logits
                {
                    return self
                        .try_matmul_moe_route(
                            *act, *w, *bias, *scale, *experts, *top_k, *score, *logits, *routes,
                            *weights,
                        )
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_split_rows" => {
                if let [
                    Node {
                        op:
                            Operation::Linear(Linear::Matmul {
                                act,
                                w,
                                input_scales: None,
                                scales: None,
                                quant: None,
                                logits: false,
                                y,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Gather(Gather::SplitRows {
                                x,
                                width,
                                left,
                                right,
                            }),
                        ..
                    },
                ] = nodes
                    && x == y
                {
                    return self
                        .try_matmul_split_rows(*act, *w, *width, *left, *right)
                        .map_err(crate::error::kernel);
                }
            }
            "fused.lse_sink" => {
                if let [
                    Node {
                        op: Operation::Attn(attn @ (Attn::Decode { .. } | Attn::Prefill { .. })),
                        ..
                    },
                    Node {
                        op:
                            Operation::Attn(Attn::Sink {
                                sink,
                                o_out,
                                ..
                            }),
                        ..
                    },
                ] = nodes
                {
                    self.lse_sink(attn, *sink, *o_out)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.pool_attention" => {
                if (nodes.len() == 34 || nodes.len() == 35)
                    && let Node {
                        op: Operation::Attn(w @ Attn::Prefill { .. }),
                        ..
                    } = &nodes[0]
                    && let Node {
                        op: Operation::Attn(p @ Attn::PoolLse { .. }),
                        ..
                    } = &nodes[1]
                    && let Some(m) = decode_merge_lse(&nodes[2..33])
                    && let Node {
                        op: Operation::Attn(s @ Attn::Sink { .. }),
                        ..
                    } = &nodes[33]
                {
                    let rotate = if nodes.len() == 35 {
                        match &nodes[34].op {
                            Operation::Elemwise(r @ Elemwise::Rope { .. }) => Some(r),
                            _ => return Ok(false),
                        }
                    } else {
                        None
                    };
                    self.pool_attention(w, p, m, s, rotate)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.pool_compress" => {
                let matched = match nodes {
                    [
                        Node {
                            op: Operation::Attn(g @ Attn::PoolGather { .. }),
                            ..
                        },
                        Node {
                            op:
                                Operation::Elemwise(Elemwise::Rmsnorm {
                                    weight: NormWeight::Scale(weight),
                                    eps,
                                    y: latent,
                                    ..
                                }),
                            ..
                        },
                        Node {
                            op: Operation::Elemwise(r @ Elemwise::Rope { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(a @ Attn::PoolKvAppend { .. }),
                            ..
                        },
                    ] => Some((None, g, *weight, *eps, *latent, r, a)),
                    [
                        Node {
                            op: Operation::Attn(st @ Attn::PoolStateWrite { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(g @ Attn::PoolGather { .. }),
                            ..
                        },
                        Node {
                            op:
                                Operation::Elemwise(Elemwise::Rmsnorm {
                                    weight: NormWeight::Scale(weight),
                                    eps,
                                    y: latent,
                                    ..
                                }),
                            ..
                        },
                        Node {
                            op: Operation::Elemwise(r @ Elemwise::Rope { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(a @ Attn::PoolKvAppend { .. }),
                            ..
                        },
                    ] => Some((Some(st), g, *weight, *eps, *latent, r, a)),
                    _ => None,
                };
                if let Some((state, gather, weight, eps, latent, rotate, append)) = matched {
                    self.pool_compress(state, gather, weight, eps, latent, rotate, append)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.mla_prefill_expanded" => {
                let matched = match nodes {
                    [
                        Node {
                            op: Operation::Attn(aq @ Attn::MlaAbsorbQ { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(pf @ Attn::MlaPrefill { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(ao @ Attn::MlaAbsorbOut { .. }),
                            ..
                        },
                    ] => Some((None, aq, pf, ao)),
                    [
                        Node {
                            op: Operation::Attn(sp @ Attn::MlaSplitQB { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(aq @ Attn::MlaAbsorbQ { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(pf @ Attn::MlaPrefill { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(ao @ Attn::MlaAbsorbOut { .. }),
                            ..
                        },
                    ] => Some((Some(sp), aq, pf, ao)),
                    _ => None,
                };
                if let Some((split, absorb_q, prefill, absorb_out)) = matched {
                    self.mla_prefill_expanded(split, absorb_q, prefill, absorb_out)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.index_topk_rope" => {
                if let [
                    Node {
                        op: Operation::Elemwise(rotate @ Elemwise::Rope { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Attn(rank @ Attn::IndexTopk { .. }),
                        ..
                    },
                ] = nodes
                {
                    self.index_topk_rope(rotate, rank)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_prenorm_project" => {
                if nodes.len() == 10
                    && let Some(norm) = decode_hc_rmsnorm_f32(&nodes[0..9])
                    && let Some((normed, weight, mixes)) = decode_hc_matmul(&nodes[9])
                    && normed == norm.y
                    && let Some(stream_count) = infer_hc_stream_count(self.tensor(weight).rows)
                {
                    let project = HcProjectSpec {
                        normed,
                        weight,
                        stream_count,
                        mixes,
                    };
                    self.hc_prenorm_project(norm, project)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_gates_norm" => {
                if nodes.len() >= 36
                    && let Some(gates) = decode_hc_gates(&nodes[0..nodes.len() - 1])
                    && let Node {
                        op: Operation::Elemwise(norm @ Elemwise::Rmsnorm { .. }),
                        ..
                    } = &nodes[nodes.len() - 1]
                {
                    self.hc_gates_norm(gates, norm)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.res_blend_rmsnorm" => {
                if let Some((len, blend)) = poem_ir::decode_res_blend_prefix(nodes)
                    && len + 1 == nodes.len()
                    && let Node {
                        op: Operation::Elemwise(norm @ Elemwise::Rmsnorm { .. }),
                        ..
                    } = &nodes[len]
                {
                    self.res_blend_rmsnorm(&blend, norm)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_pre" => {
                if nodes.len() >= 46
                    && let Some(norm) = decode_hc_rmsnorm_f32(&nodes[0..9])
                    && let Some((normed, weight, mixes)) = decode_hc_matmul(&nodes[9])
                    && normed == norm.y
                    && let Some(gates) = decode_hc_gates(&nodes[10..nodes.len() - 1])
                    && let Node {
                        op: Operation::Elemwise(rmsnorm @ Elemwise::Rmsnorm { .. }),
                        ..
                    } = &nodes[nodes.len() - 1]
                {
                    let project = HcProjectSpec {
                        normed,
                        weight,
                        stream_count: gates.stream_count,
                        mixes,
                    };
                    self.hc_pre(norm, project, gates, rmsnorm)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_fold_pre" => {
                if nodes.len() >= 65
                    && let Node {
                        op: Operation::Elemwise(rmsnorm @ Elemwise::Rmsnorm { .. }),
                        ..
                    } = &nodes[nodes.len() - 1]
                {
                    for m in 1..=8usize {
                        let fold_len = 11 + 8 * m;
                        if nodes.len() <= fold_len + 45 {
                            continue;
                        }
                        if let Some(fold) = decode_hc_fold(&nodes[0..fold_len])
                            && let Some(norm) =
                                decode_hc_rmsnorm_f32(&nodes[fold_len..fold_len + 9])
                            && let Some((normed, weight, mixes)) =
                                decode_hc_matmul(&nodes[fold_len + 9])
                            && normed == norm.y
                            && let Some(gates) =
                                decode_hc_gates(&nodes[fold_len + 10..nodes.len() - 1])
                        {
                            let project = HcProjectSpec {
                                normed,
                                weight,
                                stream_count: gates.stream_count,
                                mixes,
                            };
                            self.hc_fold_pre(fold, norm, project, gates, rmsnorm)
                                .map_err(crate::error::kernel)?;
                            return Ok(true);
                        }
                    }
                }
            }
            "fused.norm_rope_last_append" => {
                if let Some(spec) = decode_norm_rope_last_append(nodes) {
                    self.norm_rope_last_append(spec)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.qkv_fused_qknorm_rope_vnorm_write" => {
                if self.try_qkv_fused_write(nodes)? {
                    return Ok(true);
                }
            }
            "fused.norm_rope_pair" => {
                if nodes.len() == 5
                    && let Some(q) = decode_norm_rope_tail(&nodes[0..2])
                    && let Some(kv) = decode_norm_rope_last_append(&nodes[2..5])
                {
                    self.norm_rope_pair(q, kv).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            _ => return self.try_shared_pack_cover(sym, nodes),
        }
        Ok(false)
    }

    #[cfg(feature = "rocm")]
    fn try_pack_cover(
        &mut self,
        symbol: Option<&str>,
        nodes: &[Node],
    ) -> Result<bool, KernelError> {
        let sym = symbol.unwrap_or("");
        match sym {
            "fused.residual_add_rmsnorm" => {
                if nodes.len() == 5
                    && let Some((x, y, y_out)) = poem_ir::decode_residual_add(&nodes[0..4])
                    && let Operation::Elemwise(Elemwise::Rmsnorm {
                        x: norm_in,
                        weight: NormWeight::Scale(w) | NormWeight::PlusOne(w),
                        axis: NormAxis::Row,
                        eps,
                        y: out,
                    }) = &nodes[4].op
                    && *norm_in == y_out
                {
                    let plus_one = matches!(
                        nodes[4].op,
                        Operation::Elemwise(Elemwise::Rmsnorm {
                            weight: NormWeight::PlusOne(_),
                            ..
                        })
                    );
                    let run_it = || {
                        let mut y_dst =
                            self.inplace_target("fused.residual_add_rmsnorm", y, y_out)?;
                        kernels_cuda::elemwise::norm_residual::residual_add_rmsnorm(
                            self.ctx(),
                            self.tensor(x),
                            &mut y_dst,
                            self.tensor(*w),
                            plus_one,
                            *eps,
                            &mut self.tensor(*out),
                        )
                    };
                    let ran = if self.lane_shaped(*out) {
                        self.unseated(run_it)
                    } else {
                        run_it()
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.rmsnorm_residual_add" => {
                if let Some((x, weight, eps, t, y, y_out, scale, post)) =
                    match_rmsnorm_residual_add(nodes)
                {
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
            }
            "fused.residual_add_rmsnorm_matmul" => {
                if nodes.len() == 6
                    && let Some((x, y, y_out)) = poem_ir::decode_residual_add(&nodes[0..4])
                    && let [
                        Node {
                            op:
                                Operation::Elemwise(Elemwise::Rmsnorm {
                                    x: norm_in,
                                    weight: NormWeight::Scale(weight) | NormWeight::PlusOne(weight),
                                    axis: NormAxis::Row,
                                    eps,
                                    y: out,
                                }),
                            ..
                        },
                        Node {
                            op:
                                Operation::Linear(Linear::Matmul {
                                    act,
                                    w,
                                    input_scales: None,
                                    scales: None,
                                    quant: None,
                                    logits: false,
                                    y: z,
                                }),
                            ..
                        },
                    ] = &nodes[4..6]
                    && *norm_in == y_out
                    && act == out
                {
                    let plus_one = matches!(
                        nodes[4].op,
                        Operation::Elemwise(Elemwise::Rmsnorm {
                            weight: NormWeight::PlusOne(_),
                            ..
                        })
                    );
                    self.norm_matmul_cover(x, y, y_out, *weight, plus_one, *eps, *out, *w, *z)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.residual_add_rmsnorm_matmul_swiglu_matmul" => {
                if nodes.len() >= 8
                    && let Some((x, y, y_out)) = poem_ir::decode_residual_add(&nodes[0..4])
                    && let [
                        Node {
                            op:
                                Operation::Elemwise(Elemwise::Rmsnorm {
                                    x: norm_in,
                                    weight: NormWeight::Scale(weight) | NormWeight::PlusOne(weight),
                                    axis: NormAxis::Row,
                                    eps,
                                    y: out,
                                }),
                            ..
                        },
                        Node {
                            op:
                                Operation::Linear(Linear::Matmul {
                                    act,
                                    w: gate_up,
                                    input_scales: None,
                                    scales: None,
                                    quant: None,
                                    logits: false,
                                    y: packed,
                                }),
                            ..
                        },
                    ] = &nodes[4..6]
                    && let Some((glu_len, glu)) =
                        poem_ir::decode_glu_prefix(&nodes[6..], self.values())
                    && 6 + glu_len + 1 == nodes.len()
                    && glu.packed == Some(*packed)
                    && glu.gate.is_none()
                    && glu.up.is_none()
                    && glu.weights.is_none()
                    && glu.act == GluAct::Swiglu
                    && glu.limit.is_none()
                    && let Operation::Linear(Linear::Matmul {
                        act: down_act,
                        w: down,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                        y: z,
                    }) = &nodes[6 + glu_len].op
                    && *norm_in == y_out
                    && act == out
                    && *down_act == glu.y
                {
                    let plus_one = matches!(
                        nodes[4].op,
                        Operation::Elemwise(Elemwise::Rmsnorm {
                            weight: NormWeight::PlusOne(_),
                            ..
                        })
                    );
                    self.norm_mlp_cover(
                        x,
                        y,
                        y_out,
                        *weight,
                        plus_one,
                        *eps,
                        *out,
                        *gate_up,
                        *down,
                        glu.intermediate,
                        *packed,
                        glu.y,
                        *z,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.norm_rope" => {
                if let [
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                x,
                                weight: NormWeight::Scale(weight),
                                axis: NormAxis::Head(head_dim),
                                eps,
                                y,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rope {
                                q,
                                k: None,
                                positions,
                                head_dim: rope_hd,
                                theta,
                                freqs: None,
                                turn: Turn::Partial { rotary_dim, span },
                                q_out,
                                k_out: None,
                            }),
                        ..
                    },
                ] = nodes
                    && q == y
                    && rope_hd == head_dim
                {
                    let run_it = || {
                        kernels_cuda::elemwise::norm_rope::rmsnorm_rope_partial_q(
                            self.ctx(),
                            self.tensor(*x),
                            self.tensor(*weight),
                            *head_dim,
                            *eps,
                            self.tensor(*positions),
                            *rotary_dim,
                            *theta,
                            *span,
                            &mut self.tensor(*q_out),
                        )
                    };
                    let ran = if self.lane_shaped(*q_out) {
                        self.unseated(run_it)
                    } else {
                        run_it()
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.gdn_step" => {
                if nodes.len() == 22
                    && let Node {
                        op:
                            Operation::Gather(Gather::SplitRows {
                                x: qkvz,
                                left: qkv,
                                right: z,
                                ..
                            }),
                        ..
                    } = &nodes[0]
                    && let Node {
                        op:
                            Operation::Ssm(Ssm::CausalConv1d {
                                x: conv_x,
                                weight: conv_weight,
                                bias: None,
                                state: conv_state,
                                conv_width,
                                dilation,
                                y: conv,
                            }),
                        ..
                    } = &nodes[1]
                    && let Some(gm) = poem_ir::decode_gdn_gates(&nodes[2..21])
                    && let Node {
                        op:
                            Operation::Ssm(Ssm::GatedDelta {
                                qkv: gd_qkv,
                                z: gd_z,
                                gates: gd_gates,
                                state,
                                k_heads,
                                v_heads,
                                k_dim,
                                v_dim,
                                y,
                            }),
                        ..
                    } = &nodes[21]
                    && conv_x == qkv
                    && gd_qkv == conv
                    && gd_z == z
                    && *gd_gates == gm.gates
                {
                    let (ba, dt_bias, a_log) = (&gm.ba, &gm.dt_bias, &gm.a_log);
                    if !self.rs_extended() && self.rs_buffered(*qkv) {
                        const OP: &str = "fused.gdn_step";
                        let conv_pool = self.recurrent_absolute(*conv_state);
                        let pool = self.recurrent_absolute(*state);
                        let x_plane = self.rs_plane(OP, *qkv).map_err(crate::error::kernel)?;
                        let k_plane = self
                            .rs_planes()
                            .and_then(|planes| planes.keys_of(*conv))
                            .map(|(plane, _, _)| plane);
                        if let Some(k_plane) = k_plane {
                            let conv_carry = self
                                .rs_carry(OP, &[x_plane, k_plane], &conv_pool)
                                .map_err(crate::error::kernel)?;
                            let step_planes = self
                                .gdn_planes(OP, *ba, *y)
                                .map_err(crate::error::kernel)?;
                            let step_carry = self
                                .rs_carry(OP, &step_planes, &pool)
                                .map_err(crate::error::kernel)?;
                            let done = kernels_cuda::ssm::gdn_step_fused_carried(
                                self.ctx(),
                                self.tensor(*qkvz),
                                self.tensor(*conv_weight),
                                &crate::run::one_token(conv_pool),
                                *conv_width,
                                *dilation,
                                self.tensor(*ba),
                                self.tensor(*dt_bias),
                                self.tensor(*a_log),
                                &crate::run::one_token(pool),
                                *k_heads,
                                *v_heads,
                                *k_dim,
                                *v_dim,
                                &mut self.tensor(*qkv),
                                &mut self.tensor(*z),
                                &mut self.tensor(*y),
                                &conv_carry,
                                &step_carry,
                            )
                            .map_err(crate::error::kernel)?;
                            if done {
                                return Ok(true);
                            }
                        }
                    } else if !self.rs_extended() && !self.rs_buffered(*qkv) {
                        let done = kernels_cuda::ssm::gdn_step_fused(
                            self.ctx(),
                            self.tensor(*qkvz),
                            self.tensor(*conv_weight),
                            &crate::run::one_token(self.recurrent_absolute(*conv_state)),
                            *conv_width,
                            *dilation,
                            self.tensor(*ba),
                            self.tensor(*dt_bias),
                            self.tensor(*a_log),
                            &crate::run::one_token(self.recurrent_absolute(*state)),
                            *k_heads,
                            *v_heads,
                            *k_dim,
                            *v_dim,
                            &mut self.tensor(*qkv),
                            &mut self.tensor(*z),
                            &mut self.tensor(*y),
                        )
                        .map_err(crate::error::kernel)?;
                        if done {
                            self.rs_move("ssm.causal_conv1d", *qkv, self.tensor(*qkv))
                                .map_err(crate::error::kernel)?;
                            self.rs_move("ssm.gdn_gates", *ba, self.tensor(*ba))
                                .map_err(crate::error::kernel)?;
                            return Ok(true);
                        }
                    }
                    return Ok(false);
                }
            }
            "fused.q_gate_norm_rope_append" => {
                if let [
                    Node {
                        op:
                            Operation::Gather(Gather::SplitQGate {
                                packed: qg,
                                head_dim,
                                q,
                                gate,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                x: q_in,
                                weight: NormWeight::PlusOne(q_norm),
                                axis: NormAxis::Head(q_hd),
                                eps: q_eps,
                                y: qn,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                x: k,
                                weight: NormWeight::PlusOne(k_norm),
                                axis: NormAxis::Head(k_hd),
                                eps: k_eps,
                                y: kn,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rope {
                                q: rq,
                                k: Some(rk),
                                positions,
                                head_dim: r_hd,
                                theta,
                                freqs: None,
                                turn: Turn::Partial { rotary_dim, span },
                                q_out,
                                k_out: Some(k_out),
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Attn(Attn::KvAppend {
                                k: ak,
                                v: Some(v),
                                cache,
                                write_page,
                                write_offset,
                            }),
                        ..
                    },
                ] = nodes
                    && q_in == q
                    && q_hd == head_dim
                    && k_hd == head_dim
                    && r_hd == head_dim
                    && rq == qn
                    && rk == kn
                    && ak == k_out
                {
                    let done = kernels_cuda::attn::qkv_append::q_gate_k_norm_rope_append(
                        self.ctx(),
                        self.tensor(*qg),
                        self.tensor(*k),
                        self.tensor(*v),
                        self.tensor(*q_norm),
                        self.tensor(*k_norm),
                        self.tensor(*positions),
                        *q_eps,
                        *k_eps,
                        &self.pool(*cache),
                        self.tensor(*write_page),
                        self.tensor(*write_offset),
                        *head_dim,
                        *rotary_dim,
                        *span,
                        *theta,
                        &mut self.tensor(*q_out),
                        &mut self.tensor(*gate),
                        &mut self.tensor(*q),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(done);
                }
            }
            "fused.matmul_glu" => {
                if nodes.len() >= 2
                    && let Operation::Linear(Linear::Matmul {
                        act,
                        w,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                        y: packed,
                    }) = &nodes[0].op
                    && let Some(glu) = poem_ir::decode_glu(&nodes[1..], self.values())
                    && glu.packed == Some(*packed)
                    && glu.gate.is_none()
                    && glu.up.is_none()
                    && glu.weights.is_none()
                    && glu.act == GluAct::GegluTanh
                    && glu.limit.is_none()
                {
                    return self
                        .try_matmul_glu(*act, *w, glu.intermediate, glu.y)
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_swiglu_matmul" => {
                if nodes.len() >= 3
                    && let Operation::Linear(Linear::Matmul {
                        act,
                        w: gate_up,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                        y: packed,
                    }) = &nodes[0].op
                    && let Some((glu_len, glu)) =
                        poem_ir::decode_glu_prefix(&nodes[1..], self.values())
                    && 1 + glu_len + 1 == nodes.len()
                    && glu.packed == Some(*packed)
                    && glu.gate.is_none()
                    && glu.up.is_none()
                    && glu.weights.is_none()
                    && glu.act == GluAct::Swiglu
                    && glu.limit.is_none()
                    && let Operation::Linear(Linear::Matmul {
                        act: down_act,
                        w: down,
                        input_scales: None,
                        scales: None,
                        quant: None,
                        logits: false,
                        y,
                    }) = &nodes[1 + glu_len].op
                    && *down_act == glu.y
                {
                    return self
                        .try_matmul_swiglu_matmul(*act, *gate_up, *down, glu.y, *y)
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_softcap" => {
                if let [
                    Node {
                        op:
                            Operation::Linear(Linear::Matmul {
                                act,
                                w,
                                input_scales: None,
                                scales: None,
                                quant: None,
                                logits: true,
                                y,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                x,
                                s: None,
                                scale: Some(inv_cap),
                                act: ActFn::Identity,
                                x_out: s_out,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                x: t_in,
                                s: None,
                                scale: None,
                                act: ActFn::Tanh,
                                x_out: t_out,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                x: c_in,
                                s: None,
                                scale: Some(cap),
                                act: ActFn::Identity,
                                x_out: _,
                            }),
                        ..
                    },
                ] = nodes
                    && x == y
                    && t_in == s_out
                    && c_in == t_out
                    && (*inv_cap * *cap - 1.0).abs() < 1e-4
                {
                    return self
                        .try_matmul_softcap(*act, *w, *cap, *y)
                        .map_err(crate::error::kernel);
                }
            }
            "fused.matmul_bias" => {
                if nodes.len() == 4
                    && let Node {
                        op:
                            Operation::Linear(Linear::Matmul {
                                act,
                                w,
                                input_scales: None,
                                scales: None,
                                quant: None,
                                logits: false,
                                y,
                            }),
                        ..
                    } = &nodes[0]
                    && let Some((bias, out, y_out)) = poem_ir::decode_add_bias(&nodes[1..4])
                    && out == *y
                {
                    return self
                        .try_matmul_bias(*act, *w, bias, y_out)
                        .map_err(crate::error::kernel);
                }
            }
            "fused.qkv_fused_qknorm_rope_vnorm_write" => {
                if self.try_qkv_fused_write(nodes)? {
                    return Ok(true);
                }
            }
            "fused.moe_experts" => {
                if let Some((select, GluOrRelu2::Glu(glu), down, sum, gate_add)) =
                    match_moe_4_or_5(nodes, self.values())
                    && let Some(folded_gate) = self
                        .moe_experts_ordered(select, &glu, down, sum, gate_add)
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
                if nodes.len() == 10
                    && let Some(norm) = decode_hc_rmsnorm_f32(&nodes[0..9])
                    && let Some((normed, weight, mixes)) = decode_hc_matmul(&nodes[9])
                    && normed == norm.y
                    && let Some(stream_count) = infer_hc_stream_count(self.tensor(weight).rows)
                {
                    let run_it = || {
                        kernels_cuda::elemwise::hc_project::norm_project(
                            self.ctx(),
                            self.tensor(norm.streams),
                            self.tensor(weight),
                            norm.eps,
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
            }
            _ => return self.try_shared_pack_cover(sym, nodes),
        }
        Ok(false)
    }

    /// Pack covers shared between CUDA and ROCm (M9 pure-math covers).
    fn try_shared_pack_cover(
        &mut self,
        sym: &str,
        nodes: &[Node],
    ) -> Result<bool, KernelError> {
        match sym {
            "fused.softcap" => {
                if let [
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                x,
                                s: None,
                                scale: Some(inv_cap),
                                act: ActFn::Identity,
                                x_out: s_out,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                x: t_in,
                                s: None,
                                scale: None,
                                act: ActFn::Tanh,
                                x_out: t_out,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                x: c_in,
                                s: None,
                                scale: Some(cap),
                                act: ActFn::Identity,
                                x_out,
                            }),
                        ..
                    },
                ] = nodes
                    && t_in == s_out
                    && c_in == t_out
                    && (*inv_cap * *cap - 1.0).abs() < 1e-4
                {
                    let mut dst = self
                        .inplace_target("fused.softcap", *x, *x_out)
                        .map_err(crate::error::kernel)?;
                    kernels_cuda::attn::merge::logit_softcap(self.ctx(), &mut dst, *cap)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.mla_latents" => {
                if let [
                    Node {
                        op:
                            Operation::Gather(Gather::SplitRows {
                                x: kv_a,
                                width: kv_lora_rank,
                                left: kv_c_raw,
                                right: k_pe,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                x: nx,
                                weight: NormWeight::Scale(weight),
                                axis: NormAxis::Row,
                                eps,
                                y: kv_c,
                            }),
                        ..
                    },
                ] = nodes
                    && nx == kv_c_raw
                {
                    kernels_cuda::attn::mla::latents(
                        self.ctx(),
                        self.tensor(*kv_a),
                        self.tensor(*weight),
                        *eps,
                        *kv_lora_rank,
                        &mut self.tensor(*kv_c),
                        &mut self.tensor(*k_pe),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.mla_latents_rope" => {
                if let [
                    Node {
                        op:
                            Operation::Gather(Gather::SplitRows {
                                x: kv_a,
                                width: kv_lora_rank,
                                left: kv_c_raw,
                                right: k_pe_raw,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                x: nx,
                                weight: NormWeight::Scale(weight),
                                axis: NormAxis::Row,
                                eps,
                                y: kv_c,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rope {
                                q: rq,
                                k: None,
                                positions,
                                head_dim: rope_dim,
                                theta,
                                turn: poem_ir::Turn::Partial { .. },
                                freqs: None,
                                q_out: k_pe,
                                k_out: None,
                            }),
                        ..
                    },
                ] = nodes
                    && nx == kv_c_raw
                    && rq == k_pe_raw
                {
                    kernels_cuda::attn::mla::latents_rope(
                        self.ctx(),
                        self.tensor(*kv_a),
                        self.tensor(*positions),
                        self.tensor(*weight),
                        *eps,
                        *kv_lora_rank,
                        *rope_dim,
                        *theta,
                        &mut self.tensor(*kv_c),
                        &mut self.tensor(*k_pe),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_mix" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: gates, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Unary { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: normed, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Reduce {
                                axis: poem_ir::ReduceAxis::Stride(h),
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Fill { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let normed_t = self.tensor(*normed);
                    let streams = normed_t.width / *h;
                    kernels_cuda::elemwise::hc::mix(
                        self.ctx(),
                        self.tensor(*gates),
                        normed_t,
                        streams,
                        &mut self.tensor(*y),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_inject" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Iota { like: hyper, .. }),
                        ..
                    },
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Peer { x: o, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Fill { like: gates, .. }),
                        ..
                    },
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y: hyper_out, .. }),
                        ..
                    },
                ] = nodes
                {
                    let o_t = self.tensor(*o);
                    let hyper_t = self.tensor(*hyper);
                    let streams = hyper_t.width / o_t.width;
                    let mut dst = self.tensor(*hyper_out);
                    if dst.ptr != hyper_t.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[hyper_t], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::hc::inject(
                        self.ctx(),
                        o_t,
                        self.tensor(*gates),
                        streams,
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.clamp" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Fill { value: lo, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Fill { value: hi, .. }),
                        ..
                    },
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let src = self.tensor(*x);
                    let mut dst = self.tensor(*y);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::pointwise::clamp(self.ctx(), *lo, *hi, &mut dst)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { y: lo, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { y: hi, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let src = self.tensor(*x);
                    let mut dst = self.tensor(*y);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::pointwise::clamp_learned(
                        self.ctx(),
                        self.tensor(*lo),
                        self.tensor(*hi),
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.standardize" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { y: bias, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { y: scale, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let src = self.tensor(*x);
                    let mut dst = self.tensor(*y);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::norm::standardize(
                        self.ctx(),
                        self.tensor(*bias),
                        self.tensor(*scale),
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            #[cfg(not(feature = "rocm"))]
            "fused.snake" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                        ..
                    },
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { y: alpha, .. }),
                        ..
                    },
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Binary { y: beta, .. }),
                        ..
                    },
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let src = self.tensor(*x);
                    let mut dst = self.tensor(*y);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::pointwise::snake(
                        self.ctx(),
                        self.tensor(*alpha),
                        self.tensor(*beta),
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.ple_gate" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: key, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: query, .. }),
                        ..
                    },
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Peer { x: value, .. }),
                        ..
                    },
                    _,
                    _,
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let key_t = self.tensor(*key);
                    let value_t = self.tensor(*value);
                    let streams = key_t.width / value_t.width;
                    kernels_cuda::elemwise::hc::ple_gate(
                        self.ctx(),
                        key_t,
                        self.tensor(*query),
                        value_t,
                        streams,
                        &mut self.tensor(*y),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_rmsnorm_f32" => {
                if let Some(norm) = decode_hc_rmsnorm_f32(nodes) {
                    kernels_cuda::elemwise::hc::rmsnorm_f32(
                        self.ctx(),
                        self.tensor(norm.streams),
                        norm.eps,
                        &mut self.tensor(norm.y),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_collapse" => {
                if let [
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: mixes,
                                y: scale,
                                op: poem_ir::BinaryOp::Mul,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                y: base,
                                op: poem_ir::BinaryOp::Add,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                op: poem_ir::UnaryOp::Sigmoid,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Fill { value: hc_eps, .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Add,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: streams, .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Mul,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Reduce {
                                op: poem_ir::ReduceOp::Sum,
                                axis: poem_ir::ReduceAxis::Stride(h),
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let streams_t = self.tensor(*streams);
                    let stream_count = streams_t.width / *h;
                    kernels_cuda::elemwise::hc::collapse(
                        self.ctx(),
                        self.tensor(*mixes),
                        streams_t,
                        self.tensor(*scale),
                        self.tensor(*base),
                        stream_count,
                        *hc_eps,
                        &mut self.tensor(*y),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.gate_sigmoid_mul" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: gate, .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                op: poem_ir::UnaryOp::Sigmoid,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Mul,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let fan = self.plane_fan(*x);
                    let src = self.tensor(*x);
                    let mut dst = self.tensor(*y);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::gate::sigmoid_mul(
                        self.ctx(),
                        self.tensor(*gate),
                        fan,
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { x: gate, .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                op: poem_ir::UnaryOp::Sigmoid,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Fill { value: scale, .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Mul,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                op: poem_ir::BinaryOp::Mul,
                                ..
                            }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                        ..
                    },
                ] = nodes
                {
                    let src = self.tensor(*x);
                    let gate_t = self.tensor(*gate);
                    let head_dim = src.width / gate_t.width;
                    let mut dst = self.tensor(*y);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::gate::sigmoid_mul_heads(
                        self.ctx(),
                        gate_t,
                        head_dim,
                        *scale,
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.relu2" => {
                if let Some((x, y)) = decode_relu2(nodes) {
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
            }
            "fused.moe_sigmoid_gate_add" => {
                if let Some(ga) = decode_moe_sigmoid_gate_add(nodes) {
                    kernels_cuda::linear::moe::sigmoid_gate_add(
                        self.ctx(),
                        self.tensor(ga.routed),
                        self.tensor(ga.shared),
                        self.tensor(ga.gate),
                        &mut self.tensor(ga.y),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.modulate" => {
                if let Some((form, x, m, lanes, y)) = decode_modulate(nodes) {
                    let x_t = self.tensor(x);
                    let m_t = self.tensor(m);
                    let lanes_t = lanes.map(|l| self.tensor(l));
                    let mut y_t = self.tensor(y);
                    match form {
                        ModKind::ScaleShift => kernels_cuda::elemwise::modulate::scale_shift(
                            self.ctx(),
                            x_t,
                            m_t,
                            lanes_t,
                            &mut y_t,
                        ),
                        ModKind::Scale => kernels_cuda::elemwise::modulate::scale(
                            self.ctx(),
                            x_t,
                            m_t,
                            lanes_t,
                            &mut y_t,
                        ),
                        ModKind::TanhGate => kernels_cuda::elemwise::modulate::tanh_gate(
                            self.ctx(),
                            x_t,
                            m_t,
                            lanes_t,
                            &mut y_t,
                        ),
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.moe_bias_sum" => {
                if let Some((x, bias, routes, weights, y)) = decode_moe_bias_sum(nodes) {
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
            }
            "fused.glu" => {
                if let Some(m) = poem_ir::decode_glu(nodes, self.values()) {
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
                if let Some((x, y, y_out)) = poem_ir::decode_residual_add(nodes) {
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
                if let Some(m) = poem_ir::decode_gated_residual_add(nodes) {
                    let run_it = || {
                        kernels_cuda::elemwise::modulate::gated_residual_add(
                            self.ctx(),
                            self.tensor(m.y),
                            self.tensor(m.g),
                            self.tensor(m.x),
                            m.lane_of_row.map(|lanes| self.tensor(lanes)),
                            &mut self.tensor(m.y_out),
                        )
                    };
                    if self.lane_shaped(m.y_out) {
                        self.unseated(run_it)
                    } else {
                        run_it()
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.add_bias" => {
                if let Some((bias, out, out_out)) = poem_ir::decode_add_bias(nodes) {
                    let src = self.tensor(out);
                    let mut dst = self.tensor(out_out);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::elemwise::pointwise::add_bias(
                        self.ctx(),
                        self.tensor(bias),
                        &mut dst,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.gdn_gates" => {
                if let Some(m) = poem_ir::decode_gdn_gates(nodes) {
                    self.gdn_gates_op(m.ba, m.dt_bias, m.a_log, m.gates)
                        .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_gates" => {
                if let Some(g) = decode_hc_gates(nodes) {
                    kernels_cuda::elemwise::hc::gates(
                        self.ctx(),
                        self.tensor(g.normed),
                        self.tensor(g.streams),
                        self.tensor(g.scale),
                        self.tensor(g.base),
                        g.stream_count,
                        g.gate_eps,
                        g.alpha,
                        g.sinkhorn,
                        g.comb,
                        &mut self.tensor(g.x),
                        &mut self.tensor(g.post_mix),
                        &mut self.tensor(g.comb_mix),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_fold" => {
                if let Some(fold) = decode_hc_fold(nodes) {
                    kernels_cuda::elemwise::hc::fold(
                        self.ctx(),
                        self.tensor(fold.x),
                        self.tensor(fold.streams),
                        self.tensor(fold.post_mix),
                        self.tensor(fold.comb_mix),
                        &mut self.tensor(fold.y),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.merge_lse" => {
                if let Some(m) = decode_merge_lse(nodes) {
                    let o1_t = self.tensor(m.o1);
                    let lse1_t = self.tensor(m.lse1);
                    let heads = lse1_t.width;
                    let head_dim = o1_t.width / heads;
                    kernels_cuda::attn::merge::merge_lse(
                        self.ctx(),
                        o1_t,
                        lse1_t,
                        self.tensor(m.o2),
                        self.tensor(m.lse2),
                        heads,
                        head_dim,
                        &mut self.tensor(m.o),
                        &mut self.tensor(m.lse),
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.index_layernorm_rope" => {
                if nodes.len() == 47
                    && let Some((
                        17,
                        poem_ir::LayernormMatch {
                            x: k,
                            weight: Some(weight),
                            bias: Some(bias),
                            eps,
                            ..
                        },
                    )) = poem_ir::decode_layernorm_prefix(&nodes[0..17])
                    && let Some((_, positions, _, rope_dim, theta, k_out)) =
                        decode_index_rope(&nodes[17..47])
                {
                    let src = self.tensor(k);
                    let mut dst = self.tensor(k_out);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::attn::index::layernorm_rope(
                        self.ctx(),
                        &mut dst,
                        self.tensor(positions),
                        self.tensor(weight),
                        self.tensor(bias),
                        eps,
                        rope_dim,
                        theta,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.layernorm" => {
                if let Some(m) = poem_ir::decode_layernorm(nodes) {
                    if self.lane_shaped(m.y) {
                        self.unseated(|| self.layernorm_op(&m))
                    } else {
                        self.layernorm_op(&m)
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.rmsnorm_gated" => {
                if let Some(m) = poem_ir::decode_rmsnorm_gated(nodes) {
                    if self.lane_shaped(m.y) {
                        self.unseated(|| self.rmsnorm_gated_op(&m))
                    } else {
                        self.rmsnorm_gated_op(&m)
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.norm_gate" => {
                if let Some(m) = poem_ir::decode_norm_gate(nodes) {
                    if self.lane_shaped(m.y) {
                        self.unseated(|| self.norm_gate_op(&m))
                    } else {
                        self.norm_gate_op(&m)
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.res_blend" => {
                if let Some(m) = poem_ir::decode_res_blend(nodes) {
                    if self.lane_shaped(m.y) {
                        self.unseated(|| self.res_blend_op(&m))
                    } else {
                        self.res_blend_op(&m)
                    }
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.index_rope" => {
                if let Some((q, positions, head_dim, rope_dim, theta, q_out)) =
                    decode_index_rope(nodes)
                {
                    let src = self.tensor(q);
                    let heads = src.width / head_dim;
                    let mut dst = self.tensor(q_out);
                    if dst.ptr != src.ptr {
                        kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                            .map_err(crate::error::kernel)?;
                    }
                    kernels_cuda::attn::index::rope(
                        self.ctx(),
                        &mut dst,
                        self.tensor(positions),
                        heads,
                        head_dim,
                        rope_dim,
                        theta,
                    )
                    .map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            _ => {}
        }
        Ok(false)
    }

    fn try_qkv_fused_write(&mut self, nodes: &[Node]) -> Result<bool, KernelError> {
        let Some((first, rest)) = nodes.split_first() else {
            return Ok(false);
        };
        let (packed, mut cur_q, mut cur_k, mut cur_v, kv_width, explicit_kv_heads, explicit_head_dim, explicit_widths) =
            match &first.op {
                Operation::Gather(Gather::SplitQkv {
                    packed,
                    kv_width,
                    q,
                    k,
                    v,
                    ..
                }) => (*packed, *q, *k, *v, Some(*kv_width), None, None, None),
                Operation::Gather(Gather::SplitQkvPadded {
                    packed,
                    heads,
                    widths,
                    head_dim,
                    q,
                    k,
                    v,
                }) => (
                    *packed,
                    *q,
                    *k,
                    *v,
                    None,
                    Some(heads[1]),
                    Some(*head_dim),
                    Some(*widths),
                ),
                _ => return Ok(false),
            };
        let Some((last, middle)) = rest.split_last() else {
            return Ok(false);
        };
        let Operation::Attn(Attn::KvAppend {
            k: append_k,
            v: Some(append_v),
            cache,
            write_page,
            write_offset,
            ..
        }) = &last.op
        else {
            return Ok(false);
        };

        let mut q_norm_weight: Option<ValueId> = None;
        let mut k_norm_weight: Option<ValueId> = None;
        let mut v_norm = false;
        let mut qk_norm = false;
        let mut eps = 0.0f32;
        let mut head_dim = explicit_head_dim;
        let mut v_scale = 1.0f32;
        let mut positions: Option<ValueId> = None;
        let mut theta = 0.0f32;
        let mut rotary_dim = 0u32;
        let mut span_opt: Option<u32> = None;

        for node in middle {
            match &node.op {
                Operation::Elemwise(Elemwise::Rmsnorm {
                    x,
                    weight,
                    axis: NormAxis::Head(d),
                    eps: e,
                    y,
                }) => {
                    head_dim = Some(*d);
                    if *x == cur_q {
                        cur_q = *y;
                        qk_norm = true;
                        eps = *e;
                        match *weight {
                            NormWeight::Scale(w) => q_norm_weight = Some(w),
                            NormWeight::None => {}
                            NormWeight::PlusOne(_) => return Ok(false),
                        }
                    } else if *x == cur_k {
                        cur_k = *y;
                        qk_norm = true;
                        eps = *e;
                        match *weight {
                            NormWeight::Scale(w) => k_norm_weight = Some(w),
                            NormWeight::None => {}
                            NormWeight::PlusOne(_) => return Ok(false),
                        }
                    } else if *x == cur_v && matches!(weight, NormWeight::None) {
                        cur_v = *y;
                        v_norm = true;
                    } else {
                        return Ok(false);
                    }
                }
                Operation::Elemwise(Elemwise::Act {
                    x,
                    scale: Some(s),
                    s: None,
                    act: ActFn::Identity,
                    x_out,
                }) if *x == cur_v => {
                    cur_v = *x_out;
                    v_scale = *s;
                }
                Operation::Elemwise(Elemwise::Rope {
                    q,
                    positions: pos,
                    head_dim: d,
                    theta: t,
                    k: Some(k),
                    turn,
                    q_out,
                    k_out: Some(k_out),
                    ..
                }) if *q == cur_q && *k == cur_k => {
                    cur_q = *q_out;
                    cur_k = *k_out;
                    head_dim = Some(*d);
                    positions = Some(*pos);
                    theta = *t;
                    match *turn {
                        Turn::Full { interleaved: false } => {
                            rotary_dim = *d;
                            span_opt = Some(*d / 2);
                        }
                        Turn::Partial {
                            rotary_dim: r,
                            span,
                        } => {
                            rotary_dim = r;
                            span_opt = Some(span);
                        }
                        _ => return Ok(false),
                    }
                }
                _ => return Ok(false),
            }
        }
        if *append_k != cur_k || *append_v != cur_v {
            return Ok(false);
        }
        let Some(d) = head_dim else {
            return Ok(false);
        };
        if d == 0 {
            return Ok(false);
        }
        let kv_heads = match explicit_kv_heads {
            Some(h) => h,
            None => match kv_width {
                Some(w) if w % d == 0 => w / d,
                _ => return Ok(false),
            },
        };
        let span = if qk_norm {
            d / 2
        } else {
            match span_opt {
                Some(s) => s,
                None => return Ok(false),
            }
        };
        let widths = explicit_widths.unwrap_or([d, d]);
        kernels_cuda::attn::qkv_append::qkv_fused_qknorm_rope_vnorm_write(
            self.ctx(),
            self.tensor(packed),
            positions.map(|p| self.tensor(p)),
            q_norm_weight.map(|w| self.tensor(w)),
            k_norm_weight.map(|w| self.tensor(w)),
            v_norm,
            eps,
            &self.pool(*cache),
            self.tensor(*write_page),
            self.tensor(*write_offset),
            kv_heads,
            d,
            theta,
            rotary_dim,
            span,
            qk_norm,
            v_scale,
            widths,
            &mut self.tensor(cur_q),
        )
        .map_err(crate::error::kernel)?;
        Ok(true)
    }
}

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

fn decode_hc_gates(nodes: &[Node]) -> Option<HcGatesSpec> {
    let n = nodes.len();
    if n < 35 {
        return None;
    }
    let Operation::Elemwise(Elemwise::Fill { like: normed, .. }) = &nodes[0].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary { y: scale, .. }) = &nodes[1].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary { y: base, .. }) = &nodes[3].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Iota {
        width: stream_count,
        ..
    }) = &nodes[8].op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Fill {
        value: gate_eps, ..
    }) = &nodes[16].op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Fill { value: alpha, .. }) = &nodes[23].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary { z: post_scaled, .. }) = &nodes[24].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: streams, .. }) = &nodes[n - 4].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { y: x, .. }) = &nodes[n - 1].op else {
        return None;
    };
    if n == 35
        && let Operation::Elemwise(Elemwise::Binary {
            op: poem_ir::BinaryOp::Add,
            z: post_mix,
            ..
        }) = &nodes[27].op
        && let Operation::Elemwise(Elemwise::Binary {
            op: poem_ir::BinaryOp::Eq,
            z: comb_mix,
            ..
        }) = &nodes[30].op
    {
        return Some(HcGatesSpec {
            normed: *normed,
            streams: *streams,
            scale: *scale,
            base: *base,
            stream_count: *stream_count,
            gate_eps: *gate_eps,
            alpha: *alpha,
            sinkhorn: 0,
            comb: false,
            x: *x,
            post_mix: *post_mix,
            comb_mix: *comb_mix,
        });
    }
    if n >= 49
        && (n - 42).is_multiple_of(7)
        && let Operation::Elemwise(Elemwise::Binary {
            op: poem_ir::BinaryOp::Div,
            z: comb_mix,
            ..
        }) = &nodes[n - 5].op
    {
        let sinkhorn = u32::try_from((n - 42) / 7).ok()?;
        return Some(HcGatesSpec {
            normed: *normed,
            streams: *streams,
            scale: *scale,
            base: *base,
            stream_count: *stream_count,
            gate_eps: *gate_eps,
            alpha: *alpha,
            sinkhorn,
            comb: true,
            x: *x,
            post_mix: *post_scaled,
            comb_mix: *comb_mix,
        });
    }
    None
}

#[derive(Clone, Copy)]
enum ModKind {
    ScaleShift,
    Scale,
    TanhGate,
}

fn decode_modulate(
    nodes: &[Node],
) -> Option<(ModKind, ValueId, ValueId, Option<ValueId>, ValueId)> {
    let (m_orig, lanes, m_rows, rest) = match nodes.first() {
        Some(Node {
            op: Operation::Gather(Gather::Rows { x: m, rows, y: mr }),
            ..
        }) => (Some(*m), Some(*rows), Some(*mr), &nodes[1..]),
        _ => (None, None, None, nodes),
    };
    let resolve_m = |seen: ValueId| -> Option<ValueId> {
        match (m_orig, m_rows) {
            (Some(orig), Some(mr)) => (seen == mr).then_some(orig),
            _ => Some(seen),
        }
    };
    // ScaleShift (9 nodes): [Cast(x), SplitRows(m), Cast(sc), Cast(sh), Fill(1), Add, Mul, Add, Cast(y)]
    if let [
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Gather(Gather::SplitRows { x: m, left: sc, right: sh, .. }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: sc_in, y: scf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: sh_in, y: shf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Fill { like, value, width: 1, y: one }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: poem_ir::BinaryOp::Add, z: grown }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: prod }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: s0, y: s1, op: poem_ir::BinaryOp::Add, z: sum }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }), .. },
    ] = rest
        && sc_in == sc
        && sh_in == sh
        && like == xf
        && *value == 1.0
        && a0 == scf
        && a1 == one
        && m0 == xf
        && m1 == grown
        && s0 == prod
        && s1 == shf
        && c_in == sum
    {
        return resolve_m(*m).map(|m| (ModKind::ScaleShift, *x, m, lanes, *y));
    }
    // Scale (6 nodes): [Cast(x), Cast(m), Fill(1), Add, Mul, Cast(y)]
    if let [
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: m, y: scf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Fill { like, value, width: 1, y: one }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: poem_ir::BinaryOp::Add, z: grown }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: prod }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }), .. },
    ] = rest
        && like == xf
        && *value == 1.0
        && a0 == scf
        && a1 == one
        && m0 == xf
        && m1 == grown
        && c_in == prod
    {
        return resolve_m(*m).map(|m| (ModKind::Scale, *x, m, lanes, *y));
    }
    // TanhGate (5 nodes): [Cast(x), Cast(m), Unary(Tanh), Mul, Cast(y)]
    if let [
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: m, y: mf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Unary { x: t_in, op: poem_ir::UnaryOp::Tanh, y: t }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: prod }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }), .. },
    ] = rest
        && t_in == mf
        && m0 == xf
        && m1 == t
        && c_in == prod
    {
        return resolve_m(*m).map(|m| (ModKind::TanhGate, *x, m, lanes, *y));
    }
    None
}

fn decode_moe_bias_sum(
    nodes: &[Node],
) -> Option<(ValueId, ValueId, ValueId, ValueId, ValueId)> {
    let [
        Node {
            op: Operation::Gather(Gather::Embed {
                ids: routes,
                weights: Some(weights),
                table: bias,
                scales: None,
                concat: false,
                y: b,
                ..
            }),
            ..
        },
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: b_in, y: bf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: poem_ir::BinaryOp::Add, z: sum }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }), .. },
    ] = nodes
    else {
        return None;
    };
    if b_in == b && a0 == xf && a1 == bf && c_in == sum {
        Some((*x, *bias, *routes, *weights, *y))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "rocm", allow(dead_code))]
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

pub(super) fn decode_relu2(nodes: &[Node]) -> Option<(ValueId, ValueId)> {
    let [
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Fill { like, value, width: 1, y: zero }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Binary { x: mx, y: my, op: poem_ir::BinaryOp::Max, z: r }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: sq }),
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
    if like == xf && *value == 0.0 && mx == xf && my == zero && m0 == r && m1 == r && c_in == sq {
        Some((*x, *y))
    } else {
        None
    }
}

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

#[cfg(not(feature = "rocm"))]
fn match_moe_select_glu<'a>(
    nodes: &'a [Node],
    values: &[poem_ir::ValueDecl],
) -> Option<(&'a Linear, GluOrRelu2)> {
    let Node {
        op: Operation::Linear(select @ Linear::MoeSelect { .. }),
        ..
    } = nodes.first()?
    else {
        return None;
    };
    let rest = &nodes[1..];
    if let Some(glu) = poem_ir::decode_glu(rest, values) {
        return Some((select, GluOrRelu2::Glu(glu)));
    }
    if let Some((x, y)) = decode_relu2(rest) {
        return Some((select, GluOrRelu2::Relu2 { x, y }));
    }
    None
}

#[allow(clippy::type_complexity)]
fn match_moe_4_or_5<'a>(
    nodes: &'a [Node],
    values: &[poem_ir::ValueDecl],
) -> Option<(
    &'a Linear,
    GluOrRelu2,
    &'a Linear,
    &'a Linear,
    Option<MoeGateAddSpec>,
)> {
    let Node {
        op: Operation::Linear(select @ Linear::MoeSelect { .. }),
        ..
    } = nodes.first()?
    else {
        return None;
    };
    let (glu, idx) = if let Some((len, m)) = poem_ir::decode_glu_prefix(&nodes[1..], values) {
        (GluOrRelu2::Glu(m), 1 + len)
    } else {
        let (x, y) = decode_relu2(nodes.get(1..6)?)?;
        (GluOrRelu2::Relu2 { x, y }, 6usize)
    };
    let Node {
        op: Operation::Linear(down @ Linear::MoeSelect { .. }),
        ..
    } = nodes.get(idx)?
    else {
        return None;
    };
    let Node {
        op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
        ..
    } = nodes.get(idx + 1)?
    else {
        return None;
    };
    let rest = &nodes[idx + 2..];
    if rest.is_empty() {
        Some((select, glu, down, sum, None))
    } else {
        decode_moe_sigmoid_gate_add(rest).map(|ga| (select, glu, down, sum, Some(ga)))
    }
}

#[cfg(not(feature = "rocm"))]
#[allow(clippy::type_complexity)]
fn match_moe_experts<'a>(
    nodes: &'a [Node],
    values: &[poem_ir::ValueDecl],
) -> Option<(
    &'a Linear,
    GluOrRelu2,
    &'a Linear,
    Option<poem_ir::NormGateMatch>,
    &'a Linear,
    Option<MoeGateAddSpec>,
)> {
    if let Some((s, g, d, sum, ga)) = match_moe_4_or_5(nodes, values) {
        return Some((s, g, d, None, sum, ga));
    }
    let Node {
        op: Operation::Linear(select @ Linear::MoeSelect { .. }),
        ..
    } = nodes.first()?
    else {
        return None;
    };
    let (glu, idx) = if let Some((len, m)) = poem_ir::decode_glu_prefix(&nodes[1..], values) {
        (GluOrRelu2::Glu(m), 1 + len)
    } else {
        let (x, y) = decode_relu2(nodes.get(1..6)?)?;
        (GluOrRelu2::Relu2 { x, y }, 6usize)
    };
    let Node {
        op: Operation::Linear(down @ Linear::MoeSelect { .. }),
        ..
    } = nodes.get(idx)?
    else {
        return None;
    };
    let (norm_len, norm) = poem_ir::decode_norm_gate_prefix(nodes.get(idx + 1..)?)?;
    let sum_idx = idx + 1 + norm_len;
    let Node {
        op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
        ..
    } = nodes.get(sum_idx)?
    else {
        return None;
    };
    let rest = &nodes[sum_idx + 1..];
    if rest.is_empty() {
        Some((select, glu, down, Some(norm), sum, None))
    } else {
        decode_moe_sigmoid_gate_add(rest).map(|ga| (select, glu, down, Some(norm), sum, Some(ga)))
    }
}

#[cfg(not(feature = "rocm"))]
fn decode_norm_rope_tail(nodes: &[Node]) -> Option<NormRopeTailSpec> {
    let [
        Node {
            op:
                Operation::Elemwise(Elemwise::Rmsnorm {
                    x,
                    weight,
                    axis: NormAxis::Head(head_dim),
                    eps,
                    y,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Rope {
                    q,
                    positions,
                    head_dim: r_dim,
                    theta,
                    k: None,
                    turn:
                        Turn::Last {
                            rotary_dim,
                            interleaved,
                            inverse,
                            yarn,
                        },
                    ..
                }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if q != y || r_dim != head_dim {
        return None;
    }
    let w = match *weight {
        NormWeight::None => None,
        NormWeight::Scale(w) => Some(w),
        NormWeight::PlusOne(_) => return None,
    };
    Some(NormRopeTailSpec {
        x: *x,
        weight: w,
        head_dim: *head_dim,
        eps: *eps,
        positions: *positions,
        rotary_dim: *rotary_dim,
        theta: *theta,
        interleaved: *interleaved,
        inverse: *inverse,
        yarn: *yarn,
        y: *y,
    })
}

#[cfg(not(feature = "rocm"))]
fn decode_norm_rope_last_append(nodes: &[Node]) -> Option<NormRopeLastAppendSpec> {
    let [
        Node {
            op:
                Operation::Elemwise(Elemwise::Rmsnorm {
                    x,
                    weight: NormWeight::Scale(weight),
                    axis: NormAxis::Row | NormAxis::Head(_),
                    eps,
                    y,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Rope {
                    q,
                    positions,
                    head_dim,
                    theta,
                    k: None,
                    turn:
                        Turn::Last {
                            rotary_dim,
                            interleaved,
                            inverse,
                            yarn,
                        },
                    q_out,
                    ..
                }),
            ..
        },
        Node {
            op:
                Operation::Attn(Attn::KvAppend {
                    k,
                    v: None,
                    cache,
                    write_page,
                    write_offset,
                    ..
                }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if q != y || k != q_out {
        return None;
    }
    Some(NormRopeLastAppendSpec {
        x: *x,
        weight: *weight,
        head_dim: *head_dim,
        eps: *eps,
        positions: *positions,
        rotary_dim: *rotary_dim,
        theta: *theta,
        interleaved: *interleaved,
        inverse: *inverse,
        yarn: *yarn,
        y: *y,
        cache: *cache,
        write_page: *write_page,
        write_offset: *write_offset,
    })
}

#[cfg(feature = "rocm")]
#[allow(clippy::type_complexity)]
fn match_rmsnorm_residual_add(
    nodes: &[Node],
) -> Option<(
    ValueId,
    ValueId,
    f32,
    ValueId,
    ValueId,
    ValueId,
    Option<(ValueId, ValueId)>,
    Option<(ValueId, bool, f32, ValueId)>,
)> {
    if nodes.len() < 5 {
        return None;
    }
    let Operation::Elemwise(Elemwise::Rmsnorm {
        x,
        weight: NormWeight::Scale(weight),
        axis: NormAxis::Row,
        eps,
        y: t,
    }) = &nodes[0].op
    else {
        return None;
    };
    let (add_x, y, y_out) = poem_ir::decode_residual_add(&nodes[1..5])?;
    if add_x != *t {
        return None;
    }
    let rest = &nodes[5..];
    let mut cur = y_out;
    let mut scale = None;
    let mut post = None;
    let mut rem = rest;
    if let [
        Node {
            op:
                Operation::Elemwise(Elemwise::Act {
                    x: sx,
                    s: Some(by),
                    scale: None,
                    act: ActFn::Identity,
                    x_out: s_out,
                }),
            ..
        },
        tail @ ..,
    ] = rem
    {
        if *sx != cur {
            return None;
        }
        scale = Some((*by, *s_out));
        cur = *s_out;
        rem = tail;
    }
    if let [
        Node {
            op:
                Operation::Elemwise(Elemwise::Rmsnorm {
                    x: px,
                    weight: NormWeight::Scale(pw) | NormWeight::PlusOne(pw),
                    axis: NormAxis::Row,
                    eps: peps,
                    y: p_out,
                }),
            ..
        },
    ] = rem
    {
        if *px != cur {
            return None;
        }
        let plus_one = matches!(
            rem[0].op,
            Operation::Elemwise(Elemwise::Rmsnorm {
                weight: NormWeight::PlusOne(_),
                ..
            })
        );
        post = Some((*pw, plus_one, *peps, *p_out));
        rem = &[];
    }
    if !rem.is_empty() {
        return None;
    }
    Some((*x, *weight, *eps, *t, y, y_out, scale, post))
}

#[cfg(feature = "rocm")]
#[derive(Clone, Copy)]
struct HcNormSpec {
    streams: ValueId,
    eps: f32,
    y: ValueId,
}

fn decode_hc_rmsnorm_f32(nodes: &[Node]) -> Option<HcNormSpec> {
    let [
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: streams, y: xf }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sq_a,
                    y: sq_b,
                    op: poem_ir::BinaryOp::Mul,
                    z: sq,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Reduce {
                    x: ss_in,
                    op: poem_ir::ReduceOp::Sum,
                    axis: poem_ir::ReduceAxis::Row,
                    y: ss,
                }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Fill { like: inv_like, y: inv_w, .. }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: ms_a,
                    y: ms_b,
                    op: poem_ir::BinaryOp::Mul,
                    z: ms,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: eps_like,
                    value: eps,
                    y: eps_v,
                    ..
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sh_a,
                    y: sh_b,
                    op: poem_ir::BinaryOp::Add,
                    z: shifted,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: r_in,
                    op: poem_ir::UnaryOp::Rsqrt,
                    y: r,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: out_a,
                    y: out_b,
                    op: poem_ir::BinaryOp::Mul,
                    z: y,
                }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if sq_a == xf
        && sq_b == xf
        && ss_in == sq
        && inv_like == ss
        && ms_a == ss
        && ms_b == inv_w
        && eps_like == ss
        && sh_a == ms
        && sh_b == eps_v
        && r_in == shifted
        && out_a == xf
        && out_b == r
    {
        Some(HcNormSpec {
            streams: *streams,
            eps: *eps,
            y: *y,
        })
    } else {
        None
    }
}

fn decode_hc_matmul(node: &Node) -> Option<(ValueId, ValueId, ValueId)> {
    match &node.op {
        Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
            y,
        }) => Some((*act, *w, *y)),
        _ => None,
    }
}

fn infer_hc_stream_count(mix_hc: u32) -> Option<u32> {
    (1..=kernels_cuda::elemwise::hc::MAX_HC_MULT)
        .find(|&m| mix_hc == 2 * m + m * m || mix_hc == 2 * m || mix_hc == m)
}

#[cfg(feature = "rocm")]
#[derive(Clone, Copy)]
struct HcFoldSpec {
    x: ValueId,
    streams: ValueId,
    post_mix: ValueId,
    comb_mix: ValueId,
    y: ValueId,
}

#[cfg(feature = "rocm")]
#[derive(Clone, Copy)]
struct MergeLseSpec {
    o1: ValueId,
    lse1: ValueId,
    o2: ValueId,
    lse2: ValueId,
    o: ValueId,
    lse: ValueId,
}

fn decode_hc_fold(nodes: &[Node]) -> Option<HcFoldSpec> {
    if nodes.len() < 19 || !(nodes.len() - 11).is_multiple_of(8) {
        return None;
    }
    let Operation::Elemwise(Elemwise::Cast { x, .. }) = &nodes[0].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: streams, .. }) = &nodes[1].op else {
        return None;
    };
    if !matches!(nodes[2].op, Operation::Elemwise(Elemwise::Iota { .. })) {
        return None;
    }
    let Operation::Elemwise(Elemwise::Peer { x: post_mix, .. }) = &nodes[7].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Peer { x: comb_mix, .. }) = &nodes[14].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { y, .. }) = &nodes[nodes.len() - 1].op else {
        return None;
    };
    Some(HcFoldSpec {
        x: *x,
        streams: *streams,
        post_mix: *post_mix,
        comb_mix: *comb_mix,
        y: *y,
    })
}

fn decode_merge_lse(nodes: &[Node]) -> Option<MergeLseSpec> {
    if nodes.len() != 31 {
        return None;
    }
    let Operation::Elemwise(Elemwise::Cast { x: o1, .. }) = &nodes[0].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: o2, .. }) = &nodes[1].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary {
        x: lse1,
        y: lse2,
        op: poem_ir::BinaryOp::Max,
        ..
    }) = &nodes[7].op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { y: o, .. }) = &nodes[24].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Select { y: lse, .. }) = &nodes[30].op else {
        return None;
    };
    Some(MergeLseSpec {
        o1: *o1,
        lse1: *lse1,
        o2: *o2,
        lse2: *lse2,
        o: *o,
        lse: *lse,
    })
}

fn decode_index_rope(nodes: &[Node]) -> Option<(ValueId, ValueId, u32, u32, f32, ValueId)> {
    if nodes.len() != 30 {
        return None;
    }
    let Operation::Elemwise(Elemwise::Iota { like: q, .. }) = &nodes[0].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Fill {
        value: head_dim_f, ..
    }) = &nodes[1].op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Fill { value: theta, .. }) = &nodes[9].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: positions, .. }) = &nodes[11].op else {
        return None;
    };
    if !matches!(
        nodes[13].op,
        Operation::Elemwise(Elemwise::Unary {
            op: poem_ir::UnaryOp::Cos,
            ..
        })
    ) || !matches!(
        nodes[14].op,
        Operation::Elemwise(Elemwise::Unary {
            op: poem_ir::UnaryOp::Sin,
            ..
        })
    ) || !matches!(nodes[20].op, Operation::Elemwise(Elemwise::Peer { .. }))
    {
        return None;
    }
    let Operation::Elemwise(Elemwise::Fill {
        value: rope_dim_f, ..
    }) = &nodes[26].op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { y: q_out, .. }) = &nodes[29].op else {
        return None;
    };
    Some((
        *q,
        *positions,
        *head_dim_f as u32,
        *rope_dim_f as u32,
        *theta,
        *q_out,
    ))
}
