use poem_exec::{DispatchFused, KernelError};

use crate::run::Run;

/// The cover symbols this backend's dispatch turns away: every one but the
/// ones it fires.
#[allow(dead_code)]
pub(crate) fn refuses_symbol(symbol: &str) -> bool {
    !matches!(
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
    )
}

impl DispatchFused for Run<'_> {
    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        use poem_ir::{ActFn, Elemwise, Gather, GluAct, Linear, NormAxis, NormWeight, Operation, Turn};
        let nodes = &trace.nodes[cover.span.start as usize..cover.span.end as usize];
        // Softcap: [Act(1/cap), Act(Tanh), Act(cap)]
        if let [
            poem_ir::Node {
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
            poem_ir::Node {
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
            poem_ir::Node {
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
            && t_in == s_out
            && c_in == t_out
            && (*inv_cap * *cap - 1.0).abs() < 1e-4
        {
            let x = self.tensor(*x).map_err(crate::error::kernel)?;
            let r = kernels_metal::attn::logit_softcap(self.ctx(), x, *cap);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MlaLatents: [SplitRows, Rmsnorm]
        if let Some(poem_ir::Node {
            op:
                Operation::Gather(Gather::SplitRows {
                    x: kv_a,
                    width: kv_lora_rank,
                    left: kv_c_raw,
                    right: k_pe,
                }),
            ..
        }) = nodes.first()
            && let Some(poem_ir::RmsnormMatch {
                x: nx,
                weight: NormWeight::Scale(weight),
                axis: NormAxis::Row,
                eps,
                y: kv_c,
            }) = poem_ir::decode_rmsnorm(&nodes[1..], self.values())
            && nx == *kv_c_raw
        {
            let r = kernels_metal::attn::mla::latents(
                self.ctx(),
                self.tensor(*kv_a).map_err(crate::error::kernel)?,
                self.tensor(weight).map_err(crate::error::kernel)?,
                eps,
                *kv_lora_rank,
                self.tensor(kv_c).map_err(crate::error::kernel)?,
                self.tensor(*k_pe).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MlaLatentsRope: [SplitRows, Rmsnorm, Rope(Partial)]
        if let Some(poem_ir::Node {
            op:
                Operation::Gather(Gather::SplitRows {
                    x: kv_a,
                    width: kv_lora_rank,
                    left: kv_c_raw,
                    right: k_pe_raw,
                }),
            ..
        }) = nodes.first()
            && let Some((
                nlen,
                poem_ir::RmsnormMatch {
                    x: nx,
                    weight: NormWeight::Scale(weight),
                    axis: NormAxis::Row,
                    eps,
                    y: kv_c,
                },
            )) = poem_ir::decode_rmsnorm_ops_prefix(&nodes[1..])
            && 1 + nlen + 1 == nodes.len()
            && let Operation::Elemwise(Elemwise::Rope {
                q: rq,
                k: None,
                positions,
                head_dim: rope_dim,
                theta,
                turn: Turn::Partial { .. },
                freqs: None,
                q_out: k_pe,
                k_out: None,
            }) = &nodes[1 + nlen].op
            && nx == *kv_c_raw
            && rq == k_pe_raw
        {
            let r = kernels_metal::attn::mla::latents_rope(
                self.ctx(),
                self.tensor(*kv_a).map_err(crate::error::kernel)?,
                self.tensor(*positions).map_err(crate::error::kernel)?,
                self.tensor(weight).map_err(crate::error::kernel)?,
                eps,
                *kv_lora_rank,
                *rope_dim,
                *theta,
                self.tensor(kv_c).map_err(crate::error::kernel)?,
                self.tensor(*k_pe).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // HcMix: 8-node pattern
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: gates, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Unary { .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: normed, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { .. }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Reduce {
                        axis: poem_ir::ReduceAxis::Stride(h),
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let normed_t = self.tensor(*normed).map_err(crate::error::kernel)?;
            let streams = normed_t.width / *h;
            let r = kernels_metal::elemwise::hc::mix(
                self.ctx(),
                self.tensor(*gates).map_err(crate::error::kernel)?,
                normed_t,
                streams,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // HcInject: 15-node pattern
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Iota { like: hyper, .. }),
                ..
            },
            _,
            _,
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Peer { x: o, .. }),
                ..
            },
            poem_ir::Node {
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
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y: hyper_out, .. }),
                ..
            },
        ] = nodes
        {
            let o_t = self.tensor(*o).map_err(crate::error::kernel)?;
            let hyper_t = self.tensor(*hyper).map_err(crate::error::kernel)?;
            let dst = self.tensor(*hyper_out).map_err(crate::error::kernel)?;
            let streams = hyper_t.width / o_t.width;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[hyper_t], dst)
                .and_then(|()| {
                    kernels_metal::elemwise::hc::inject(
                        self.ctx(),
                        o_t,
                        self.tensor(*gates)?,
                        streams,
                        dst,
                    )
                });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Clamp (fixed / learned)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { value: lo, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { value: hi, .. }),
                ..
            },
            _,
            _,
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x).map_err(crate::error::kernel)?;
            let dst = self.tensor(*y).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                .and_then(|()| kernels_metal::elemwise::pointwise::clamp(self.ctx(), *lo, *hi, dst));
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    y: lo,
                    op: poem_ir::BinaryOp::Max,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    y: hi,
                    op: poem_ir::BinaryOp::Min,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x).map_err(crate::error::kernel)?;
            let dst = self.tensor(*y).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::elemwise::pointwise::clamp_learned(
                    self.ctx(),
                    self.tensor(*lo)?,
                    self.tensor(*hi)?,
                    dst,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standardize
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    y: bias,
                    op: poem_ir::BinaryOp::Sub,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    y: scale,
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x).map_err(crate::error::kernel)?;
            let dst = self.tensor(*y).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::elemwise::norm::standardize(
                    self.ctx(),
                    self.tensor(*bias)?,
                    self.tensor(*scale)?,
                    dst,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Snake: [Cast, Fill, Add(alpha), Exp, Fill, Add(beta), Exp, Fill(eps),
        // Mul, Sin, Mul, Add, Div, Add, Cast]. Every op is pinned: a 15-node
        // ResidualAddRmsnorm has the same Cast/Binary/Cast skeleton.
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { .. }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        y: alpha,
                        op: poem_ir::BinaryOp::Add,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        op: poem_ir::UnaryOp::Exp,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { .. }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        y: beta,
                        op: poem_ir::BinaryOp::Add,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        op: poem_ir::UnaryOp::Exp,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { .. }),
                ..
            },
            _,
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        op: poem_ir::UnaryOp::Sin,
                        ..
                    }),
                ..
            },
            _,
            _,
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        op: poem_ir::BinaryOp::Div,
                        ..
                    }),
                ..
            },
            _,
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x).map_err(crate::error::kernel)?;
            let dst = self.tensor(*y).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::elemwise::pointwise::snake(
                    self.ctx(),
                    dst,
                    self.tensor(*alpha)?,
                    self.tensor(*beta)?,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // PleGate
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: key, .. }),
                ..
            },
            poem_ir::Node {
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
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Peer { x: value, .. }),
                ..
            },
            _,
            _,
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let key_t = self.tensor(*key).map_err(crate::error::kernel)?;
            let value_t = self.tensor(*value).map_err(crate::error::kernel)?;
            let streams = key_t.width / value_t.width;
            let r = kernels_metal::elemwise::hc::ple_gate(
                self.ctx(),
                key_t,
                self.tensor(*query).map_err(crate::error::kernel)?,
                value_t,
                streams,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // HcRmsnormF32 (9 nodes)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: streams, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Reduce {
                    op: poem_ir::ReduceOp::Sum,
                    axis: poem_ir::ReduceAxis::Row,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { value: eps, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Add,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Unary {
                    op: poem_ir::UnaryOp::Rsqrt,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Mul,
                    z: y,
                    ..
                }),
                ..
            },
        ] = nodes
        {
            let r = kernels_metal::elemwise::hc::rmsnorm_f32(
                self.ctx(),
                self.tensor(*streams).map_err(crate::error::kernel)?,
                *eps,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // HcCollapse (9 nodes)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    x: mixes,
                    y: scale,
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    y: base,
                    op: poem_ir::BinaryOp::Add,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Unary {
                    op: poem_ir::UnaryOp::Sigmoid,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { value: hc_eps, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Add,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: streams, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary {
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Reduce {
                    op: poem_ir::ReduceOp::Sum,
                    axis: poem_ir::ReduceAxis::Stride(h),
                    ..
                }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let streams_t = self.tensor(*streams).map_err(crate::error::kernel)?;
            let stream_count = streams_t.width / *h;
            let r = kernels_metal::elemwise::hc::collapse(
                self.ctx(),
                self.tensor(*mixes).map_err(crate::error::kernel)?,
                streams_t,
                self.tensor(*scale).map_err(crate::error::kernel)?,
                self.tensor(*base).map_err(crate::error::kernel)?,
                stream_count,
                *hc_eps,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // GateSigmoidMul plain (5 nodes)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: gate, .. }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        op: poem_ir::UnaryOp::Sigmoid,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        op: poem_ir::BinaryOp::Mul,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x).map_err(crate::error::kernel)?;
            let dst = self.tensor(*y).map_err(crate::error::kernel)?;
            let gate_t = self.tensor(*gate).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                match self.producer_table(*y)? {
                    Some((table, counters)) => kernels_metal::elemwise::gate::sigmoid_mul_table(
                        self.ctx(),
                        gate_t,
                        dst,
                        table,
                        counters,
                    ),
                    None => kernels_metal::elemwise::gate::sigmoid_mul(self.ctx(), gate_t, dst),
                }
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // GateSigmoidMul heads (7 nodes)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: gate, .. }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        op: poem_ir::UnaryOp::Sigmoid,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { value: scale, .. }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        op: poem_ir::BinaryOp::Mul,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        op: poem_ir::BinaryOp::Mul,
                        ..
                    }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x).map_err(crate::error::kernel)?;
            let dst = self.tensor(*y).map_err(crate::error::kernel)?;
            let gate_t = self.tensor(*gate).map_err(crate::error::kernel)?;
            let head_dim = src.width / gate_t.width;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::elemwise::gate::sigmoid_mul_heads(
                    self.ctx(),
                    gate_t,
                    head_dim,
                    *scale,
                    dst,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Hadamard FWHT butterfly (5 + 11*stages plain, 6 + 11*stages signed)
        if nodes.len() >= 71
            && let Operation::Elemwise(Elemwise::Cast { x, .. }) = &nodes[0].op
            && let Operation::Elemwise(Elemwise::Cast { y, .. }) = &nodes[nodes.len() - 1].op
        {
            let (signs, iota_idx) = match &nodes[1].op {
                Operation::Elemwise(Elemwise::Binary {
                    y: s,
                    op: poem_ir::BinaryOp::Mul,
                    ..
                }) => (Some(*s), 2usize),
                _ => (None, 1usize),
            };
            if matches!(
                nodes.get(iota_idx).map(|n| &n.op),
                Some(Operation::Elemwise(Elemwise::Iota { .. }))
            ) && nodes.len() > iota_idx + 4
            {
                let stage_nodes = nodes.len() - (iota_idx + 1) - 3;
                let stages = stage_nodes / 11;
                if stage_nodes.is_multiple_of(11) && (6..=10).contains(&stages) {
                    let block = 1u32 << stages;
                    let src = self.tensor(*x).map_err(crate::error::kernel)?;
                    let dst = self.tensor(*y).map_err(crate::error::kernel)?;
                    let signs_t = signs
                        .map(|s| self.tensor(s))
                        .transpose()
                        .map_err(crate::error::kernel)?;
                    let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                        .and_then(|()| {
                            kernels_metal::elemwise::pointwise::hadamard(
                                self.ctx(),
                                dst,
                                block,
                                signs_t,
                            )
                        });
                    self.settled(r).map_err(crate::error::kernel)?;
                    return Ok(true);
                }
            }
        }
        // HcFold (11 + 8*m nodes)
        if nodes.len() >= 19
            && (nodes.len() - 11).is_multiple_of(8)
            && let Operation::Elemwise(Elemwise::Cast { x, .. }) = &nodes[0].op
            && let Operation::Elemwise(Elemwise::Cast { x: streams, .. }) = &nodes[1].op
            && matches!(nodes[2].op, Operation::Elemwise(Elemwise::Iota { .. }))
            && let Operation::Elemwise(Elemwise::Peer { x: post_mix, .. }) = &nodes[7].op
            && let Operation::Elemwise(Elemwise::Peer { x: comb_mix, .. }) = &nodes[14].op
            && let Operation::Elemwise(Elemwise::Cast { y, .. }) = &nodes[nodes.len() - 1].op
        {
            let r = kernels_metal::elemwise::hc::fold(
                self.ctx(),
                self.tensor(*x).map_err(crate::error::kernel)?,
                self.tensor(*streams).map_err(crate::error::kernel)?,
                self.tensor(*post_mix).map_err(crate::error::kernel)?,
                self.tensor(*comb_mix).map_err(crate::error::kernel)?,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MergeLse (31 nodes)
        if nodes.len() == 31
            && let Operation::Elemwise(Elemwise::Cast { x: o1, .. }) = &nodes[0].op
            && let Operation::Elemwise(Elemwise::Cast { x: o2, .. }) = &nodes[1].op
            && let Operation::Elemwise(Elemwise::Binary {
                x: lse1,
                y: lse2,
                op: poem_ir::BinaryOp::Max,
                ..
            }) = &nodes[7].op
            && let Operation::Elemwise(Elemwise::Cast { y: o, .. }) = &nodes[24].op
            && let Operation::Elemwise(Elemwise::Select { y: lse, .. }) = &nodes[30].op
        {
            let o1_t = self.tensor(*o1).map_err(crate::error::kernel)?;
            let lse1_t = self.tensor(*lse1).map_err(crate::error::kernel)?;
            let heads = lse1_t.width;
            let head_dim = o1_t.width / heads;
            let r = kernels_metal::attn::merge_lse(
                self.ctx(),
                o1_t,
                lse1_t,
                self.tensor(*o2).map_err(crate::error::kernel)?,
                self.tensor(*lse2).map_err(crate::error::kernel)?,
                heads,
                head_dim,
                self.tensor(*o).map_err(crate::error::kernel)?,
                self.tensor(*lse).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // IndexLayernormRope (47 nodes: 17-node layernorm + 30-node index_rope)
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
            && let Operation::Elemwise(Elemwise::Iota { .. }) = &nodes[17].op
            && let Operation::Elemwise(Elemwise::Fill { value: theta, .. }) = &nodes[26].op
            && let Operation::Elemwise(Elemwise::Cast { x: positions, .. }) = &nodes[28].op
            && matches!(
                nodes[30].op,
                Operation::Elemwise(Elemwise::Unary {
                    op: poem_ir::UnaryOp::Cos,
                    ..
                })
            )
            && let Operation::Elemwise(Elemwise::Fill {
                value: rope_dim_f, ..
            }) = &nodes[43].op
            && let Operation::Elemwise(Elemwise::Cast { y: k_out, .. }) = &nodes[46].op
        {
            let src = self.tensor(k).map_err(crate::error::kernel)?;
            let dst = self.tensor(*k_out).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::attn::index::layernorm_rope(
                    self.ctx(),
                    dst,
                    self.tensor(*positions)?,
                    self.tensor(weight)?,
                    self.tensor(bias)?,
                    eps,
                    *rope_dim_f as u32,
                    *theta,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // IndexRope (30 nodes)
        if nodes.len() == 30
            && let Operation::Elemwise(Elemwise::Iota { like: q, .. }) = &nodes[0].op
            && let Operation::Elemwise(Elemwise::Fill {
                value: head_dim_f, ..
            }) = &nodes[1].op
            && let Operation::Elemwise(Elemwise::Fill { value: theta, .. }) = &nodes[9].op
            && let Operation::Elemwise(Elemwise::Cast { x: positions, .. }) = &nodes[11].op
            && matches!(
                nodes[13].op,
                Operation::Elemwise(Elemwise::Unary {
                    op: poem_ir::UnaryOp::Cos,
                    ..
                })
            )
            && let Operation::Elemwise(Elemwise::Fill {
                value: rope_dim_f, ..
            }) = &nodes[26].op
            && let Operation::Elemwise(Elemwise::Cast { y: q_out, .. }) = &nodes[29].op
        {
            let src = self.tensor(*q).map_err(crate::error::kernel)?;
            let dst = self.tensor(*q_out).map_err(crate::error::kernel)?;
            let head_dim = *head_dim_f as u32;
            let heads = src.width / head_dim;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::attn::index::rope(
                    self.ctx(),
                    dst,
                    self.tensor(*positions)?,
                    heads,
                    head_dim,
                    *rope_dim_f as u32,
                    *theta,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Relu2 (5 nodes)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Fill { like, value, width: 1, y: zero }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { x: mx, y: my, op: poem_ir::BinaryOp::Max, z: r }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: sq }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
                ..
            },
        ] = nodes
            && like == xf
            && *value == 0.0
            && mx == xf
            && my == zero
            && m0 == r
            && m1 == r
            && c_in == sq
        {
            let r = kernels_metal::linear::mlp::relu2(
                self.ctx(),
                self.tensor(*x).map_err(crate::error::kernel)?,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MoeSigmoidGateAdd (7 nodes)
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: routed, y: rf }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: shared, y: sf }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: gate, y: gf }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Unary { x: sig_in, op: poem_ir::UnaryOp::Sigmoid, y: sig }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: poem_ir::BinaryOp::Mul, z: gs }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: poem_ir::BinaryOp::Add, z: sum }),
                ..
            },
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
                ..
            },
        ] = nodes
            && sig_in == gf
            && m0 == sig
            && m1 == sf
            && a0 == rf
            && a1 == gs
            && c_in == sum
        {
            if self.tiles_gate_add(*y).map_err(crate::error::kernel)? {
                return Ok(true);
            }
            let r = kernels_metal::linear::moe::sigmoid_gate_add(
                self.ctx(),
                self.tensor(*routed).map_err(crate::error::kernel)?,
                self.tensor(*shared).map_err(crate::error::kernel)?,
                self.tensor(*gate).map_err(crate::error::kernel)?,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Modulate (ScaleShift/Scale/TanhGate × optional Gather::Rows)
        if let Some((form, x, m, lanes, y)) = decode_modulate_metal(nodes) {
            let x_t = self.tensor(x).map_err(crate::error::kernel)?;
            let m_t = match lanes {
                Some(_) => self.uncut(m).map_err(crate::error::kernel)?,
                None => self.tensor(m).map_err(crate::error::kernel)?,
            };
            let lanes_t = lanes
                .map(|l| self.tensor(l))
                .transpose()
                .map_err(crate::error::kernel)?;
            let y_t = self.tensor(y).map_err(crate::error::kernel)?;
            let r = kernels_metal::elemwise::modulate::modulate(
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
        // MoeBiasSum (5 nodes)
        if let [
            poem_ir::Node {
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
            poem_ir::Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
            poem_ir::Node { op: Operation::Elemwise(Elemwise::Cast { x: b_in, y: bf }), .. },
            poem_ir::Node { op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: poem_ir::BinaryOp::Add, z: sum }), .. },
            poem_ir::Node { op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }), .. },
        ] = nodes
            && b_in == b
            && a0 == xf
            && a1 == bf
            && c_in == sum
        {
            let r = kernels_metal::linear::moe::bias_sum(
                self.ctx(),
                self.tensor(*x).map_err(crate::error::kernel)?,
                self.tensor(*bias).map_err(crate::error::kernel)?,
                self.tensor(*routes).map_err(crate::error::kernel)?,
                self.tensor(*weights).map_err(crate::error::kernel)?,
                self.tensor(*y).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // ResidualAdd (4 nodes ungated; 6 or 7 nodes gated)
        if let Some((x, y, y_out)) = poem_ir::decode_residual_add(nodes) {
            let src = self.tensor(y).map_err(crate::error::kernel)?;
            let dst = self.tensor(y_out).map_err(crate::error::kernel)?;
            let r = if !self.same_rows(src, dst) {
                kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
            } else {
                Ok(())
            }
            .and_then(|()| {
                kernels_metal::elemwise::pointwise::residual_add(
                    self.ctx(),
                    self.tensor(x)?,
                    dst,
                )
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_gated_residual_add(nodes) {
            let r = kernels_metal::elemwise::modulate::gated_residual_add(
                self.ctx(),
                self.tensor(m.y).map_err(crate::error::kernel)?,
                match m.lane_of_row {
                    Some(_) => self.uncut(m.g).map_err(crate::error::kernel)?,
                    None => self.tensor(m.g).map_err(crate::error::kernel)?,
                },
                self.tensor(m.x).map_err(crate::error::kernel)?,
                m.lane_of_row
                    .map(|lanes| self.tensor(lanes))
                    .transpose()
                    .map_err(crate::error::kernel)?,
                self.tensor(m.y_out).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // AddBias (3 nodes)
        if let Some((bias, out, out_out)) = poem_ir::decode_add_bias(nodes) {
            let src = self.tensor(out).map_err(crate::error::kernel)?;
            let dst = self.tensor(out_out).map_err(crate::error::kernel)?;
            let r = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst).and_then(|()| {
                kernels_metal::elemwise::pointwise::add_bias(self.ctx(), self.tensor(bias)?, dst)
            });
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // GdnGates (19 nodes)
        if let Some(m) = poem_ir::decode_gdn_gates(nodes) {
            let r = if let Some(seat) = self.rs_seat() {
                let prep = (
                    m.ba,
                    self.tensor(m.dt_bias).map_err(crate::error::kernel)?,
                    self.tensor(m.a_log).map_err(crate::error::kernel)?,
                );
                if self.read_only_by_scan(m.gates) {
                    seat.prepped.borrow_mut().insert(m.gates.0, prep);
                    Ok(())
                } else {
                    self.rs_prep(&seat, prep, m.gates)
                }
            } else {
                kernels_metal::ssm::gdn_prep(
                    self.ctx(),
                    self.tensor(m.ba).map_err(crate::error::kernel)?,
                    self.tensor(m.dt_bias).map_err(crate::error::kernel)?,
                    self.tensor(m.a_log).map_err(crate::error::kernel)?,
                    self.tensor(m.gates).map_err(crate::error::kernel)?,
                )
            };
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // HcGates (comb=false: 35 nodes, comb=true: 42 + 7*sinkhorn nodes)
        if let Some((
            normed,
            streams,
            scale,
            base,
            stream_count,
            gate_eps,
            alpha,
            sinkhorn,
            comb,
            x,
            post_mix,
            comb_mix,
        )) = decode_hc_gates_metal(nodes)
        {
            let r = kernels_metal::elemwise::hc::gates(
                self.ctx(),
                self.tensor(normed).map_err(crate::error::kernel)?,
                self.tensor(streams).map_err(crate::error::kernel)?,
                self.tensor(scale).map_err(crate::error::kernel)?,
                self.tensor(base).map_err(crate::error::kernel)?,
                stream_count,
                gate_eps,
                alpha,
                sinkhorn,
                comb,
                self.tensor(x).map_err(crate::error::kernel)?,
                self.tensor(post_mix).map_err(crate::error::kernel)?,
                self.tensor(comb_mix).map_err(crate::error::kernel)?,
            );
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // ResidualAddRmsnorm: [ResidualAdd (4 nodes), Rmsnorm (11-12 nodes)]
        if nodes.len() >= 15
            && let Some((x, y, y_out)) = poem_ir::decode_residual_add(&nodes[0..4])
            && let Some(poem_ir::RmsnormMatch {
                x: nx,
                weight: nw @ (NormWeight::Scale(w) | NormWeight::PlusOne(w)),
                axis: NormAxis::Row,
                eps,
                y: out,
            }) = poem_ir::decode_rmsnorm(&nodes[4..], self.values())
            && nx == y_out
        {
            let plus_one = matches!(nw, NormWeight::PlusOne(_));
            // The kernel folds `x` into its residual in place. A sum read only
            // by the norm here is interior, and the compiler gives it no slot:
            // where the cover lets `y_out` take `y`'s rows, it folds into `y`.
            let sum = if !self.resolvable(y_out)
                && cover
                    .candidates
                    .iter()
                    .any(|c| c.aliases.contains(&(y_out, y)))
            {
                y
            } else {
                let src = self.tensor(y).map_err(crate::error::kernel)?;
                let dst = self.tensor(y_out).map_err(crate::error::kernel)?;
                if !self.same_rows(src, dst) {
                    let copy = kernels_metal::gather::concat_cols(self.ctx(), &[src], dst);
                    self.settled(copy).map_err(crate::error::kernel)?;
                }
                y_out
            };
            let r = self.residual_add_rmsnorm(x, sum, w, plus_one, eps, out);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MatmulSwigluMatmul: [Matmul(gate_up), Glu(Swiglu, packed), Matmul(down)]
        if nodes.len() >= 7
            && let Operation::Linear(Linear::Matmul {
                act,
                w: gate_up,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y: packed,
            }) = &nodes[0].op
            && let Some((
                glu_len,
                poem_ir::GluMatch {
                    packed: Some(p),
                    gate: None,
                    up: None,
                    weights: None,
                    intermediate,
                    act: GluAct::Swiglu,
                    limit: None,
                    y: h,
                },
            )) = poem_ir::decode_glu_prefix(&nodes[1..], self.values())
            && 1 + glu_len + 1 == nodes.len()
            && let Operation::Linear(Linear::Matmul {
                act: down_act,
                w: down,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y,
            }) = &nodes[1 + glu_len].op
            && p == *packed
            && *down_act == h
        {
            let r = self.matmul_swiglu_matmul(*act, *gate_up, *down, intermediate, *packed, h, *y);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone GLU
        if let Some(m) = poem_ir::decode_glu(nodes, self.values()) {
            let r = self.glu_op(&m);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone Layernorm
        if let Some(m) = poem_ir::decode_layernorm(nodes) {
            let r = self.layernorm_op(&m);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone RmsnormGated
        if let Some(m) = poem_ir::decode_rmsnorm_gated(nodes) {
            let r = self.rmsnorm_gated_op(&m);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone Rmsnorm
        if let Some(m) = poem_ir::decode_rmsnorm(nodes, self.values()) {
            let r = self.rmsnorm_op(&m);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone NormGate
        if let Some(m) = poem_ir::decode_norm_gate(nodes) {
            let r = self.norm_gate_op(&m);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone ResBlend
        if let Some(m) = poem_ir::decode_res_blend(nodes) {
            let r = self.res_blend_op(&m);
            self.settled(r).map_err(crate::error::kernel)?;
            return Ok(true);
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
    fn spatial(&mut self, op: &poem_ir::Conv) -> Result<(), kernels_metal::Error> {
        use kernels_metal::conv;
        use poem_ir::Conv;
        match op {
            Conv::Grid { grid, rule, y } => conv::rule::derive_grid(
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
            ),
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
                time_pad,
                dilation,
                depthwise,
                cache,
                y_grid,
                y,
            } => {
                if cache.is_some() {
                    return Err(kernels_metal::Error::Unsupported {
                        op: "conv.conv3d (with a frame cache)",
                    });
                }
                conv::conv3d::conv3d(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*grid)?,
                    self.tensor(*w)?,
                    bias.map(|bias| self.tensor(bias)).transpose()?,
                    None,
                    conv::conv3d::Conv3d {
                        k: *k,
                        stride: *stride,
                        pad: *pad,
                        pad_back: *pad_back,
                        causal_t: *causal_t,
                        time_pad: match time_pad {
                            poem_ir::TimePad::Zero => conv::conv3d::TimePad::Zero,
                            poem_ir::TimePad::Replicate => conv::conv3d::TimePad::Replicate,
                        },
                        dilation: *dilation,
                        depthwise: *depthwise,
                    },
                    self.tensor(*y_grid)?,
                    self.tensor(*y)?,
                    [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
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
                let clips = self.tensor(*grid)?.rows;
                let (partials, stats) = self.spatial_moments(clips, *groups)?.ok_or_else(|| {
                    kernels_metal::Error::Backend {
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
                    self.grid_base(*grid, *x)?,
                )
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => conv::resample::upsample_nearest(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *factor,
                *keep_first_frame,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => conv::resample::pixel_shuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *r,
                *trim_t,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => conv::resample::pixel_unshuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *r,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
            Conv::AvgDown {
                x,
                grid,
                factor,
                group,
                y_grid,
                y,
            } => conv::resample::avg_down(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *factor,
                *group,
                self.tensor(*y_grid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*y_grid, *y)?],
            ),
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
                let slots = self.clip_slots()?.ok_or(kernels_metal::Error::Backend {
                    op: "conv.cache_store",
                    detail: "a frame-cache store needs the fire's clip slot table, which no \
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
            } => conv::resample::pixel_unshuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*grid)?,
                *p,
                self.tensor(*tgrid)?,
                self.tensor(*y)?,
                [self.grid_base(*grid, *x)?, self.grid_base(*tgrid, *y)?],
            ),
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => conv::resample::pixel_shuffle(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*tgrid)?,
                *p,
                0,
                self.tensor(*grid)?,
                self.tensor(*y)?,
                [self.grid_base(*tgrid, *x)?, self.grid_base(*grid, *y)?],
            ),
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => conv::rule::cells(
                self.ctx(),
                self.tensor(*tgrid)?,
                self.tensor(*positions)?,
                *axis,
                self.tensor(*y)?,
                self.grid_base(*tgrid, *y)?,
            ),
        }
    }
}

#[allow(clippy::type_complexity)]
fn decode_hc_gates_metal(
    nodes: &[poem_ir::Node],
) -> Option<(
    poem_ir::ValueId,
    poem_ir::ValueId,
    poem_ir::ValueId,
    poem_ir::ValueId,
    u32,
    f32,
    f32,
    u32,
    bool,
    poem_ir::ValueId,
    poem_ir::ValueId,
    poem_ir::ValueId,
)> {
    use poem_ir::{BinaryOp, Elemwise, Operation};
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
            op: BinaryOp::Add,
            z: post_mix,
            ..
        }) = &nodes[27].op
        && let Operation::Elemwise(Elemwise::Binary {
            op: BinaryOp::Eq,
            z: comb_mix,
            ..
        }) = &nodes[30].op
    {
        return Some((
            *normed,
            *streams,
            *scale,
            *base,
            *stream_count,
            *gate_eps,
            *alpha,
            0,
            false,
            *x,
            *post_mix,
            *comb_mix,
        ));
    }
    if n >= 49
        && (n - 42).is_multiple_of(7)
        && let Operation::Elemwise(Elemwise::Binary {
            op: BinaryOp::Div,
            z: comb_mix,
            ..
        }) = &nodes[n - 5].op
    {
        let sinkhorn = u32::try_from((n - 42) / 7).ok()?;
        return Some((
            *normed,
            *streams,
            *scale,
            *base,
            *stream_count,
            *gate_eps,
            *alpha,
            sinkhorn,
            true,
            *x,
            *post_scaled,
            *comb_mix,
        ));
    }
    None
}

fn decode_modulate_metal(
    nodes: &[poem_ir::Node],
) -> Option<(
    kernels_metal::elemwise::modulate::Form,
    poem_ir::ValueId,
    poem_ir::ValueId,
    Option<poem_ir::ValueId>,
    poem_ir::ValueId,
)> {
    use kernels_metal::elemwise::modulate::Form;
    use poem_ir::{BinaryOp, Elemwise, Gather, Node, Operation, UnaryOp};
    let (m_orig, lanes, m_rows, rest) = match nodes.first() {
        Some(Node {
            op: Operation::Gather(Gather::Rows { x: m, rows, y: mr }),
            ..
        }) => (Some(*m), Some(*rows), Some(*mr), &nodes[1..]),
        _ => (None, None, None, nodes),
    };
    let resolve_m = |seen| match (m_orig, m_rows) {
        (Some(orig), Some(mr)) => (seen == mr).then_some(orig),
        _ => Some(seen),
    };
    if let [
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Gather(Gather::SplitRows { x: m, left: sc, right: sh, .. }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: sc_in, y: scf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: sh_in, y: shf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Fill { like, value, width: 1, y: one }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: BinaryOp::Add, z: grown }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: BinaryOp::Mul, z: prod }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: s0, y: s1, op: BinaryOp::Add, z: sum }), .. },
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
        return resolve_m(*m).map(|m| (Form::ScaleShift, *x, m, lanes, *y));
    }
    if let [
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: m, y: scf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Fill { like, value, width: 1, y: one }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: BinaryOp::Add, z: grown }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: BinaryOp::Mul, z: prod }), .. },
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
        return resolve_m(*m).map(|m| (Form::Scale, *x, m, lanes, *y));
    }
    if let [
        Node { op: Operation::Elemwise(Elemwise::Cast { x, y: xf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: m, y: mf }), .. },
        Node { op: Operation::Elemwise(Elemwise::Unary { x: t_in, op: UnaryOp::Tanh, y: t }), .. },
        Node { op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: BinaryOp::Mul, z: prod }), .. },
        Node { op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }), .. },
    ] = rest
        && t_in == mf
        && m0 == xf
        && m1 == t
        && c_in == prod
    {
        return resolve_m(*m).map(|m| (Form::TanhGate, *x, m, lanes, *y));
    }
    None
}

impl poem_exec::DispatchProbe for Run<'_> {
    fn probe(&mut self, node: &poem_ir::Node) {
        use poem_ir::Operands as _;
        if !crate::diag::on().nan_check {
            return;
        }
        let Some(flags) = self.bindings().nan_flags else {
            return;
        };
        let mut outs: Vec<poem_ir::ValueId> = Vec::new();
        node.op.outputs(&mut outs);
        for id in outs {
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
            let _ = kernels_metal::runtime::nan_check::nan_check(
                self.ctx(),
                t,
                flags,
                id.0,
                crate::diag::on().nan_limit,
            );
        }
    }
}
