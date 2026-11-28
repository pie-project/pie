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
use poem_ir::GluAct;
use poem_ir::{
    ActFn, Attn, Binding, Cover, Elemwise, Fused, Gather, Linear, Node, NormAxis, NormWeight,
    Operation, Trace, Turn, ValueId,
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

        for cand in &cover.candidates {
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
                    let symbol = self
                        .piepack()
                        .and_then(|p| p.get(binding_id))
                        .map(|b| b.symbol.as_str());
                    if self.try_pack_cover(symbol, nodes)? {
                        self.walked(&nodes[0]);
                        return Ok(true);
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
                if let [
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::ResidualAdd {
                                x,
                                gate: None,
                                y,
                                y_out: _,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                x: _,
                                weight: NormWeight::Scale(w) | NormWeight::PlusOne(w),
                                axis: NormAxis::Row,
                                eps,
                                y: out,
                            }),
                        ..
                    },
                ] = nodes
                {
                    let plus_one = matches!(
                        nodes[1].op,
                        Operation::Elemwise(Elemwise::Rmsnorm {
                            weight: NormWeight::PlusOne(_),
                            ..
                        })
                    );
                    let run_it = || {
                        kernels_cuda::elemwise::norm::residual_rmsnorm(
                            self.ctx(),
                            self.tensor(*x),
                            &mut self.tensor(*y),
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
                if let Some((select, glu, down, sum, gate_add)) = match_moe_4_or_5(nodes) {
                    #[cfg(feature = "cuda")]
                    if self
                        .moe_mega(select, glu, down, sum)
                        .map_err(crate::error::kernel)?
                    {
                        if let Some(gate_add) = gate_add {
                            self.linear(gate_add).map_err(crate::error::kernel)?;
                        }
                        return Ok(true);
                    }
                    #[cfg(not(feature = "cuda"))]
                    let _ = (select, glu, down, sum, gate_add);
                }
            }
            "fused.moe_experts" => {
                if let Some((select, glu, down, norm, sum, gate_add)) = match_moe_experts(nodes) {
                    #[cfg(feature = "cuda")]
                    if self
                        .moe_experts(select, glu, down, norm, sum, gate_add)
                        .map_err(crate::error::kernel)?
                    {
                        return Ok(true);
                    }
                    #[cfg(not(feature = "cuda"))]
                    let _ = (select, glu, down, norm, sum, gate_add);
                }
            }
            "fused.moe_select_glu" => {
                if let [
                    Node {
                        op: Operation::Linear(select @ Linear::MoeSelect { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Linear(glu @ Linear::Glu { .. }),
                        ..
                    },
                ] = nodes
                {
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
                                hint,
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
                    let op = Fused::MatmulMoeRoute {
                        act: *act,
                        w: *w,
                        bias: *bias,
                        scale: *scale,
                        hint: *hint,
                        experts: *experts,
                        top_k: *top_k,
                        score: *score,
                        logits: *logits,
                        routes: *routes,
                        weights: *weights,
                    };
                    self.fused_linear(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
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
                    let op = Fused::MatmulSplitRows {
                        act: *act,
                        w: *w,
                        width: *width,
                        y: *y,
                        left: *left,
                        right: *right,
                    };
                    self.fused_linear(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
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
                                head_dim,
                                o_out,
                                ..
                            }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::LseSink {
                        attn: Box::new(attn.clone()),
                        sink: *sink,
                        head_dim: *head_dim,
                        o_out: *o_out,
                    };
                    self.lse_sink(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.pool_attention" => {
                let matched = match nodes {
                    [
                        Node {
                            op: Operation::Attn(w @ Attn::Prefill { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(p @ Attn::PoolLse { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(m @ Attn::MergeLse { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(s @ Attn::Sink { .. }),
                            ..
                        },
                    ] => Some((w, p, m, s, None)),
                    [
                        Node {
                            op: Operation::Attn(w @ Attn::Prefill { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(p @ Attn::PoolLse { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(m @ Attn::MergeLse { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Attn(s @ Attn::Sink { .. }),
                            ..
                        },
                        Node {
                            op: Operation::Elemwise(r @ Elemwise::Rope { .. }),
                            ..
                        },
                    ] => Some((w, p, m, s, Some(r))),
                    _ => None,
                };
                if let Some((window, pool, merge, sink, rotate)) = matched {
                    let op = Fused::PoolAttention {
                        window: Box::new(window.clone()),
                        pool: Box::new(pool.clone()),
                        merge: Box::new(merge.clone()),
                        sink: Box::new(sink.clone()),
                        rotate: rotate.map(|r| Box::new(r.clone())),
                    };
                    self.pool_attention(&op).map_err(crate::error::kernel)?;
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
                    let op = Fused::PoolCompress {
                        gather: Box::new(gather.clone()),
                        weight,
                        eps,
                        latent,
                        rotate: Box::new(rotate.clone()),
                        append: Box::new(append.clone()),
                        state: state.map(|s| Box::new(s.clone())),
                    };
                    self.pool_compress(&op).map_err(crate::error::kernel)?;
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
                    let op = Fused::MlaPrefillExpanded {
                        split: split.map(|s| Box::new(s.clone())),
                        absorb_q: Box::new(absorb_q.clone()),
                        prefill: Box::new(prefill.clone()),
                        absorb_out: Box::new(absorb_out.clone()),
                    };
                    self.mla_prefill_expanded(&op)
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
                    let op = Fused::IndexTopkRope {
                        rotate: Box::new(rotate.clone()),
                        rank: Box::new(rank.clone()),
                    };
                    self.index_topk_rope(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_prenorm_project" => {
                if let [
                    Node {
                        op: Operation::Elemwise(norm @ Elemwise::HcRmsnormF32 { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(project @ Elemwise::HcProject { .. }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::HcPrenormProject {
                        norm: Box::new(norm.clone()),
                        project: Box::new(project.clone()),
                    };
                    self.hc_prenorm_project(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_gates_norm" => {
                if let [
                    Node {
                        op: Operation::Elemwise(gates @ Elemwise::HcGates { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(norm @ Elemwise::Rmsnorm { .. }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::HcGatesNorm {
                        gates: Box::new(gates.clone()),
                        norm: Box::new(norm.clone()),
                    };
                    self.hc_gates_norm(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.res_blend_rmsnorm" => {
                if let [
                    Node {
                        op: Operation::Elemwise(blend @ Elemwise::ResBlend { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(norm @ Elemwise::Rmsnorm { .. }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::ResBlendRmsnorm {
                        blend: Box::new(blend.clone()),
                        norm: Box::new(norm.clone()),
                    };
                    self.res_blend_rmsnorm(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_pre" => {
                if let [
                    Node {
                        op: Operation::Elemwise(norm @ Elemwise::HcRmsnormF32 { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(project @ Elemwise::HcProject { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(gates @ Elemwise::HcGates { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(rmsnorm @ Elemwise::Rmsnorm { .. }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::HcPre {
                        norm: Box::new(norm.clone()),
                        project: Box::new(project.clone()),
                        gates: Box::new(gates.clone()),
                        rmsnorm: Box::new(rmsnorm.clone()),
                    };
                    self.hc_pre(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.hc_fold_pre" => {
                if let [
                    Node {
                        op: Operation::Elemwise(fold @ Elemwise::HcFold { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(norm @ Elemwise::HcRmsnormF32 { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(project @ Elemwise::HcProject { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(gates @ Elemwise::HcGates { .. }),
                        ..
                    },
                    Node {
                        op: Operation::Elemwise(rmsnorm @ Elemwise::Rmsnorm { .. }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::HcFoldPre {
                        fold: Box::new(fold.clone()),
                        norm: Box::new(norm.clone()),
                        project: Box::new(project.clone()),
                        gates: Box::new(gates.clone()),
                        rmsnorm: Box::new(rmsnorm.clone()),
                    };
                    self.hc_fold_pre(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.norm_rope_last_append" => {
                if let Some(op) = decode_norm_rope_last_append(nodes) {
                    self.norm_rope_last_append(&op)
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
                    && let Some(q) = decode_norm_rope(&nodes[0..2])
                    && let Some(kv) = decode_norm_rope_last_append(&nodes[2..5])
                {
                    let op = Fused::NormRopePair {
                        q: Box::new(q),
                        kv: Box::new(kv),
                    };
                    self.norm_rope_pair(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            _ => {}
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
                if let [
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::ResidualAdd {
                                x,
                                gate: None,
                                y,
                                y_out,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::Rmsnorm {
                                weight: NormWeight::Scale(w) | NormWeight::PlusOne(w),
                                axis: NormAxis::Row,
                                eps,
                                y: out,
                                ..
                            }),
                        ..
                    },
                ] = nodes
                {
                    let plus_one = matches!(
                        nodes[1].op,
                        Operation::Elemwise(Elemwise::Rmsnorm {
                            weight: NormWeight::PlusOne(_),
                            ..
                        })
                    );
                    let op = Fused::ResidualAddRmsnorm {
                        x: *x,
                        y: *y,
                        y_out: *y_out,
                        weight: *w,
                        plus_one,
                        eps: *eps,
                        out: *out,
                    };
                    let ran = if self.lane_shaped(*out) {
                        self.unseated(|| self.fused_elemwise(&op))
                    } else {
                        self.fused_elemwise(&op)
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.matmul_glu" => {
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
                                y: packed,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Linear(Linear::Glu {
                                packed: Some(p),
                                gate: None,
                                up: None,
                                weights: None,
                                intermediate,
                                act: GluAct::GegluTanh,
                                limit: None,
                                y,
                            }),
                        ..
                    },
                ] = nodes
                    && p == packed
                {
                    let op = Fused::MatmulGlu {
                        act: *act,
                        w: *w,
                        intermediate: *intermediate,
                        glu: GluAct::GegluTanh,
                        packed: *packed,
                        y: *y,
                    };
                    self.fused_linear(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.matmul_swiglu_matmul" => {
                if let [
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
                    Node {
                        op:
                            Operation::Linear(Linear::Glu {
                                packed: Some(p),
                                gate: None,
                                up: None,
                                weights: None,
                                intermediate,
                                act: GluAct::Swiglu,
                                limit: None,
                                y: h,
                            }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Linear(Linear::Matmul {
                                act: down_act,
                                w: down,
                                input_scales: None,
                                scales: None,
                                quant: None,
                                logits: false,
                                y,
                            }),
                        ..
                    },
                ] = nodes
                    && p == packed
                    && down_act == h
                {
                    let op = Fused::MatmulSwigluMatmul {
                        act: *act,
                        gate_up: *gate_up,
                        down: *down,
                        intermediate: *intermediate,
                        packed: *packed,
                        h: *h,
                        y: *y,
                    };
                    self.fused_linear(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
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
                        op: Operation::Elemwise(Elemwise::Softcap { x, cap, x_out }),
                        ..
                    },
                ] = nodes
                    && x == y
                {
                    let op = Fused::MatmulSoftcap {
                        act: *act,
                        w: *w,
                        cap: *cap,
                        y: *y,
                        y_out: *x_out,
                    };
                    self.fused_linear(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.matmul_bias" => {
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
                            Operation::Elemwise(Elemwise::AddBias {
                                out,
                                bias,
                                out_out,
                            }),
                        ..
                    },
                ] = nodes
                    && out == y
                {
                    let op = Fused::MatmulBias {
                        act: *act,
                        w: *w,
                        bias: *bias,
                        y: *y,
                        y_out: *out_out,
                    };
                    self.fused_linear(&op).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
            "fused.qkv_fused_qknorm_rope_vnorm_write" => {
                if self.try_qkv_fused_write(nodes)? {
                    return Ok(true);
                }
            }
            "fused.hc_norm_project" => {
                if let [
                    Node {
                        op: Operation::Elemwise(Elemwise::HcRmsnormF32 { streams, eps, .. }),
                        ..
                    },
                    Node {
                        op:
                            Operation::Elemwise(Elemwise::HcProject {
                                weight,
                                stream_count,
                                mixes,
                                ..
                            }),
                        ..
                    },
                ] = nodes
                {
                    let op = Fused::HcNormProject {
                        streams: *streams,
                        eps: *eps,
                        weight: *weight,
                        stream_count: *stream_count,
                        mixes: *mixes,
                    };
                    let ran = if self.lane_shaped(*mixes) {
                        self.unseated(|| self.fused_elemwise(&op))
                    } else {
                        self.fused_elemwise(&op)
                    };
                    ran.map_err(crate::error::kernel)?;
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

#[cfg(not(feature = "rocm"))]
fn match_moe_4_or_5(
    nodes: &[Node],
) -> Option<(&Linear, &Linear, &Linear, &Linear, Option<&Linear>)> {
    match nodes {
        [
            Node {
                op: Operation::Linear(select @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Linear(glu @ Linear::Glu { .. }),
                ..
            },
            Node {
                op: Operation::Linear(down @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
                ..
            },
        ] => Some((select, glu, down, sum, None)),
        [
            Node {
                op: Operation::Linear(select @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Linear(glu @ Linear::Glu { .. }),
                ..
            },
            Node {
                op: Operation::Linear(down @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
                ..
            },
            Node {
                op: Operation::Linear(gate_add @ Linear::MoeSigmoidGateAdd { .. }),
                ..
            },
        ] => Some((select, glu, down, sum, Some(gate_add))),
        _ => None,
    }
}

#[cfg(not(feature = "rocm"))]
#[allow(clippy::type_complexity)]
fn match_moe_experts(
    nodes: &[Node],
) -> Option<(
    &Linear,
    &Linear,
    &Linear,
    Option<&Elemwise>,
    &Linear,
    Option<&Linear>,
)> {
    if let Some((s, g, d, sum, ga)) = match_moe_4_or_5(nodes) {
        return Some((s, g, d, None, sum, ga));
    }
    match nodes {
        [
            Node {
                op: Operation::Linear(select @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Linear(glu @ Linear::Glu { .. }),
                ..
            },
            Node {
                op: Operation::Linear(down @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Elemwise(norm @ Elemwise::NormGate { .. }),
                ..
            },
            Node {
                op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
                ..
            },
        ] => Some((select, glu, down, Some(norm), sum, None)),
        [
            Node {
                op: Operation::Linear(select @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Linear(glu @ Linear::Glu { .. }),
                ..
            },
            Node {
                op: Operation::Linear(down @ Linear::MoeSelect { .. }),
                ..
            },
            Node {
                op: Operation::Elemwise(norm @ Elemwise::NormGate { .. }),
                ..
            },
            Node {
                op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
                ..
            },
            Node {
                op: Operation::Linear(gate_add @ Linear::MoeSigmoidGateAdd { .. }),
                ..
            },
        ] => Some((select, glu, down, Some(norm), sum, Some(gate_add))),
        _ => None,
    }
}

#[cfg(not(feature = "rocm"))]
fn decode_norm_rope(nodes: &[Node]) -> Option<Fused> {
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
                    turn,
                    q_out,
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
    Some(Fused::NormRope {
        x: *x,
        weight: w,
        head_dim: *head_dim,
        eps: *eps,
        positions: *positions,
        theta: *theta,
        turn: *turn,
        y: *y,
        q_out: *q_out,
    })
}

#[cfg(not(feature = "rocm"))]
fn decode_norm_rope_last_append(nodes: &[Node]) -> Option<Fused> {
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
                        poem_ir::Turn::Last {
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
    Some(Fused::NormRopeLastAppend {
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
