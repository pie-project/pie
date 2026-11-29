use kernels_xla::conv;
use kernels_xla::linear::moe::ExpertGlu;
use poem_exec::{DispatchConv, DispatchFused, DispatchProbe, KernelError};
use poem_ir::{Conv, GluAct, GridRule, Linear, Operands, TimePad};

use crate::run::Run;

impl DispatchFused for Run<'_> {
    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        use poem_ir::{ActFn, Elemwise, Gather, NormAxis, NormWeight, Operation, Turn};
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
            self.ctx().scope("fused.softcap");
            crate::lower::attn::logit_softcap(self.ctx(), self.tensor(*x), *cap)
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MlaLatents: [SplitRows, Rmsnorm]
        if let [
            poem_ir::Node {
                op:
                    Operation::Gather(Gather::SplitRows {
                        x: kv_a,
                        width: kv_lora_rank,
                        left: kv_c_raw,
                        right: k_pe,
                    }),
                ..
            },
            poem_ir::Node {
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
            self.ctx().scope("fused.mla_latents");
            crate::lower::attn::mla::latents(
                self.ctx(),
                self.tensor(*kv_a),
                self.tensor(*weight),
                *eps,
                *kv_lora_rank,
                self.tensor(*kv_c),
                self.tensor(*k_pe),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MlaLatentsRope: [SplitRows, Rmsnorm, Rope(Partial)]
        if let [
            poem_ir::Node {
                op:
                    Operation::Gather(Gather::SplitRows {
                        x: kv_a,
                        width: kv_lora_rank,
                        left: kv_c_raw,
                        right: k_pe_raw,
                    }),
                ..
            },
            poem_ir::Node {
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
            poem_ir::Node {
                op:
                    Operation::Elemwise(Elemwise::Rope {
                        q: rq,
                        k: None,
                        positions,
                        head_dim: rope_dim,
                        theta,
                        turn: Turn::Partial { .. },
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
            self.ctx().scope("fused.mla_latents_rope");
            crate::lower::attn::mla::latents_rope(
                self.ctx(),
                self.tensor(*kv_a),
                self.tensor(*positions),
                self.tensor(*weight),
                *eps,
                *kv_lora_rank,
                *rope_dim,
                *theta,
                self.tensor(*kv_c),
                self.tensor(*k_pe),
            )
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.hc_mix");
            let normed_t = self.tensor(*normed);
            let streams = normed_t.width / *h;
            crate::lower::lower(self.ctx(), |l| {
                let gates_v = l.read(self.tensor(*gates))?;
                let normed_v = l.read(normed_t)?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::hc::mix(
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
            self.ctx().scope("fused.hc_inject");
            let o_t = self.tensor(*o);
            let hyper_t = self.tensor(*hyper);
            let streams = hyper_t.width / o_t.width;
            crate::lower::lower(self.ctx(), |l| {
                let gates_v = l.read(self.tensor(*gates))?;
                let o_v = l.read(o_t)?;
                let hyper_v = l.read(hyper_t)?;
                let o_out = self.tensor(*hyper_out);
                let v = kernels_xla::elemwise::hc::inject(l.f(), o_v, gates_v, streams, hyper_v)?;
                l.land(o_out, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.clamp");
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::clip::clamp(l.f(), *lo, *hi, x_v)?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.clamp");
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let lo_v = l.read(self.tensor(*lo))?;
                let hi_v = l.read(self.tensor(*hi))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::clip::clamp_learned(l.f(), lo_v, hi_v, x_v)?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.standardize");
            crate::lower::lower(self.ctx(), |l| {
                let bias_v = l.read(self.tensor(*bias))?;
                let scale_v = l.read(self.tensor(*scale))?;
                let out_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::norm::standardize(l.f(), bias_v, scale_v, out_v)?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.ple_gate");
            let key_t = self.tensor(*key);
            let value_t = self.tensor(*value);
            let streams = key_t.width / value_t.width;
            crate::lower::lower(self.ctx(), |l| {
                let value_v = l.read(value_t)?;
                let key_v = l.read(key_t)?;
                let query_v = l.read(self.tensor(*query))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::hc::ple_gate(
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
            self.ctx().scope("fused.hc_rmsnorm_f32");
            crate::lower::lower(self.ctx(), |l| {
                let streams_v = l.read(self.tensor(*streams))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::hc::rmsnorm_f32(
                    l.f(),
                    streams_v,
                    *eps,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.hc_collapse");
            let streams_t = self.tensor(*streams);
            let stream_count = streams_t.width / *h;
            crate::lower::lower(self.ctx(), |l| {
                let mixes_v = l.read(self.tensor(*mixes))?;
                let streams_v = l.read(streams_t)?;
                let scale_v = l.read(self.tensor(*scale))?;
                let base_v = l.read(self.tensor(*base))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::hc::collapse(
                    l.f(),
                    mixes_v,
                    streams_v,
                    scale_v,
                    base_v,
                    stream_count,
                    *hc_eps,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.gate_sigmoid_mul");
            crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(self.tensor(*gate))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::gate::sigmoid_mul(l.f(), gate_v, x_v)?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.gate_sigmoid_mul");
            let x_t = self.tensor(*x);
            let gate_t = self.tensor(*gate);
            let head_dim = x_t.width / gate_t.width;
            crate::lower::lower(self.ctx(), |l| {
                let gate_v = l.read(gate_t)?;
                let x_v = l.read(x_t)?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::gate::sigmoid_mul_heads(
                    l.f(),
                    gate_v,
                    head_dim,
                    *scale,
                    x_v,
                )?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
            return Ok(true);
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
            self.ctx().scope("fused.hc_fold");
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let post_mix_v = l.read(self.tensor(*post_mix))?;
                let comb_mix_v = l.read(self.tensor(*comb_mix))?;
                let streams_v = l.read(self.tensor(*streams))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::elemwise::hc::fold(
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
            self.ctx().scope("fused.merge_lse");
            let o1_t = self.tensor(*o1);
            let lse1_t = self.tensor(*lse1);
            let heads = lse1_t.width;
            let head_dim = o1_t.width / heads;
            crate::lower::attn::merge_lse(
                self.ctx(),
                o1_t,
                lse1_t,
                self.tensor(*o2),
                self.tensor(*lse2),
                heads,
                head_dim,
                self.tensor(*o),
                self.tensor(*lse),
            )
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.index_layernorm_rope");
            crate::lower::lower(self.ctx(), |l| {
                let kv = l.read(self.tensor(k))?;
                let pv = l.read(self.tensor(*positions))?;
                let wv = l.read(self.tensor(weight))?;
                let bv = l.read(self.tensor(bias))?;
                let o_k = self.tensor(*k_out);
                let v = kernels_xla::attn::index::layernorm_rope(
                    l.f(),
                    kv,
                    pv,
                    wv,
                    bv,
                    eps,
                    *rope_dim_f as u32,
                    *theta,
                )?;
                l.land(o_k, v)
            })
            .map_err(crate::error::kernel)?;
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
            self.ctx().scope("fused.index_rope");
            let q_t = self.tensor(*q);
            let head_dim = *head_dim_f as u32;
            let heads = q_t.width / head_dim;
            crate::lower::lower(self.ctx(), |l| {
                let qv = l.read(q_t)?;
                let pv = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q_out);
                let v = kernels_xla::attn::index::rope(
                    l.f(),
                    qv,
                    pv,
                    heads,
                    head_dim,
                    *rope_dim_f as u32,
                    *theta,
                )?;
                l.land(o_q, v)
            })
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MatmulGlu: [Linear::Matmul, Glu (packed)]
        if nodes.len() >= 6
            && let Operation::Linear(Linear::Matmul {
                act,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y: packed,
            }) = &nodes[0].op
            && let Some(poem_ir::GluMatch {
                packed: Some(glu_in),
                gate: None,
                up: None,
                weights: None,
                intermediate,
                act: glu,
                limit: None,
                y,
            }) = poem_ir::decode_glu(&nodes[1..], self.values())
            && glu_in == *packed
        {
            self.ctx().scope("fused.matmul_glu");
            return self.glu_gemm(*act, *w, intermediate, glu, y);
        }
        // ResidualAdd (4 nodes ungated; 6 or 7 nodes gated)
        if let Some((x, y, y_out)) = poem_ir::decode_residual_add(nodes) {
            self.ctx().scope("fused.residual_add");
            let (x_t, y_t, out_t) = (self.tensor(x), self.tensor(y), self.tensor(y_out));
            let (y_t, out_t) = if x_t.rows < y_t.rows {
                (
                    self.handles().cut(y_t, 0, x_t.rows),
                    self.handles().cut(out_t, 0, x_t.rows),
                )
            } else {
                (y_t, out_t)
            };
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(x_t)?;
                let y_v = l.read(y_t)?;
                let v = kernels_xla::elemwise::norm::residual_add(l.f(), x_v, y_v)?;
                l.land(out_t, v)
            })
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_gated_residual_add(nodes) {
            self.ctx().scope("fused.residual_add");
            let r = self.tensor(m.y);
            let o_r_out = self.tensor(m.y_out);
            crate::lower::lower(self.ctx(), |l| {
                let r_v = l.read(r)?;
                let g_v = l.read(self.per_lane(m.g, m.lane_of_row))?;
                let y_v = l.read(self.tensor(m.x))?;
                let lane_of_row_v =
                    l.read_opt(m.lane_of_row.map(|lanes| self.tensor(lanes)))?;
                let v = kernels_xla::elemwise::act::gated_residual_add(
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
            return Ok(true);
        }
        // AddBias (3 nodes)
        if let Some((bias, out, out_out)) = poem_ir::decode_add_bias(nodes) {
            self.ctx().scope("fused.add_bias");
            crate::lower::lower(self.ctx(), |l| {
                let bias_v = l.read(self.tensor(bias))?;
                let out_v = l.read(self.tensor(out))?;
                let o_out = self.tensor(out_out);
                let v = kernels_xla::elemwise::norm::add_bias(l.f(), bias_v, out_v)?;
                l.land(o_out, v)
            })
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // GdnGates (19 nodes)
        if let Some(m) = poem_ir::decode_gdn_gates(nodes) {
            self.ctx().scope("fused.gdn_gates");
            if let Some(seat) = self.rs_seat() {
                const OP: &str = "ssm.gdn_gates";
                let ext_ba = self
                    .rs_extend(OP, &seat, m.ba)
                    .map_err(crate::error::kernel)?;
                let ext_gates = self
                    .rs_out(OP, &seat, m.gates)
                    .map_err(crate::error::kernel)?;
                self.gdn_prep(ext_ba, m.dt_bias, m.a_log, ext_gates)
                    .map_err(crate::error::kernel)?;
                self.rs_land(OP, &seat, ext_gates, m.gates)
                    .map_err(crate::error::kernel)?;
            } else {
                self.gdn_prep(self.tensor(m.ba), m.dt_bias, m.a_log, self.tensor(m.gates))
                    .map_err(crate::error::kernel)?;
            }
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
        )) = decode_hc_gates_xla(nodes)
        {
            self.ctx().scope("fused.hc_gates");
            crate::lower::lower(self.ctx(), |l| {
                let normed_v = l.read(self.tensor(normed))?;
                let scale_v = l.read(self.tensor(scale))?;
                let base_v = l.read(self.tensor(base))?;
                let streams_v = l.read(self.tensor(streams))?;
                let o_x = self.tensor(x);
                let o_post_mix = self.tensor(post_mix);
                let o_comb_mix = self.tensor(comb_mix);
                let (v0, v1, v2) = kernels_xla::elemwise::hc::gates_with(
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
        // Modulate (ScaleShift/Scale/TanhGate × optional Gather::Rows)
        if let Some((form, x, m, lanes, y)) = decode_modulate_xla(nodes) {
            self.ctx().scope("fused.modulate");
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(x))?;
                let m_v = l.read(self.per_lane(m, lanes))?;
                let lanes_v = l.read_opt(lanes.map(|id| self.tensor(id)))?;
                let o_y = self.tensor(y);
                let v = kernels_xla::elemwise::act::modulate(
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
            self.ctx().scope("fused.moe_bias_sum");
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let bias_v = l.read(self.tensor(*bias))?;
                let routes_v = l.read(self.tensor(*routes))?;
                let weights_v = l.read(self.tensor(*weights))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::linear::moe::bias_sum(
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
            self.ctx().scope("fused.relu2");
            crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = kernels_xla::linear::mlp::relu2(l.f(), x_v, o_y.landing())?;
                l.land(o_y, v)
            })
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // MoeSigmoidGateAdd (7 nodes)
        if let Some((routed, shared, gate, y)) = decode_moe_sigmoid_gate_add(nodes) {
            self.ctx().scope("fused.moe_sigmoid_gate_add");
            crate::lower::lower(self.ctx(), |l| {
                let routed_v = l.read(self.tensor(routed))?;
                let shared_v = l.read(self.tensor(shared))?;
                let gate_v = l.read(self.tensor(gate))?;
                let o_y = self.tensor(y);
                let v = kernels_xla::linear::moe::sigmoid_gate_add(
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
        // MoeExperts: [MoeSelect, Glu, MoeSelect, MoeCombine] (+ optional 7-node MoeSigmoidGateAdd)
        if nodes.len() >= 8
            && let Operation::Linear(select @ Linear::MoeSelect { .. }) = &nodes[0].op
            && let Some((glu_len, glu)) = poem_ir::decode_glu_prefix(&nodes[1..], self.values())
            && let tail = &nodes[1 + glu_len..]
            && (tail.len() == 2 || tail.len() == 9)
            && let [
                poem_ir::Node {
                    op: Operation::Linear(down @ Linear::MoeSelect { .. }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Linear(sum @ Linear::MoeCombine { .. }),
                    ..
                },
            ] = &tail[0..2]
        {
            let gate_add = if tail.len() == 2 {
                Some(None)
            } else {
                decode_moe_sigmoid_gate_add(&tail[2..9]).map(Some)
            };
            if let Some(gate_add) = gate_add {
                self.ctx().scope("fused.moe_experts");
                if self.moe_experts(select, &glu, down, sum)? {
                    if let Some((routed, shared, gate, y)) = gate_add {
                        crate::lower::lower(self.ctx(), |l| {
                            let routed_v = l.read(self.tensor(routed))?;
                            let shared_v = l.read(self.tensor(shared))?;
                            let gate_v = l.read(self.tensor(gate))?;
                            let o_y = self.tensor(y);
                            let v = kernels_xla::linear::moe::sigmoid_gate_add(
                                l.f(),
                                routed_v,
                                shared_v,
                                gate_v,
                                o_y.landing(),
                            )?;
                            l.land(o_y, v)
                        })
                        .map_err(crate::error::kernel)?;
                    }
                    return Ok(true);
                }
            }
        }
        // Standalone GLU
        if let Some(m) = poem_ir::decode_glu(nodes, self.values()) {
            self.ctx().scope("fused.glu");
            self.glu_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone Layernorm
        if let Some(m) = poem_ir::decode_layernorm(nodes) {
            self.ctx().scope("fused.layernorm");
            self.layernorm_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone RmsnormGated
        if let Some(m) = poem_ir::decode_rmsnorm_gated(nodes) {
            self.ctx().scope("fused.rmsnorm_gated");
            self.rmsnorm_gated_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone NormGate
        if let Some(m) = poem_ir::decode_norm_gate(nodes) {
            self.ctx().scope("fused.norm_gate");
            self.norm_gate_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Standalone ResBlend
        if let Some(m) = poem_ir::decode_res_blend(nodes) {
            self.ctx().scope("fused.res_blend");
            self.res_blend_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        Ok(false)
    }
}

#[allow(clippy::type_complexity)]
fn decode_hc_gates_xla(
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

fn decode_modulate_xla(
    nodes: &[poem_ir::Node],
) -> Option<(
    kernels_xla::elemwise::act::Form,
    poem_ir::ValueId,
    poem_ir::ValueId,
    Option<poem_ir::ValueId>,
    poem_ir::ValueId,
)> {
    use kernels_xla::elemwise::act::Form;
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

fn decode_moe_sigmoid_gate_add(
    nodes: &[poem_ir::Node],
) -> Option<(poem_ir::ValueId, poem_ir::ValueId, poem_ir::ValueId, poem_ir::ValueId)> {
    use poem_ir::{BinaryOp, Elemwise, Operation, UnaryOp};
    let [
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
            op: Operation::Elemwise(Elemwise::Unary { x: sig_in, op: UnaryOp::Sigmoid, y: sig }),
            ..
        },
        poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Binary { x: m0, y: m1, op: BinaryOp::Mul, z: gs }),
            ..
        },
        poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Binary { x: a0, y: a1, op: BinaryOp::Add, z: sum }),
            ..
        },
        poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if sig_in == gf && m0 == sig && m1 == sf && a0 == rf && a1 == gs && c_in == sum {
        Some((*routed, *shared, *gate, *y))
    } else {
        None
    }
}

impl Run<'_> {
    /// `kernels_xla::linear::glu_gemm` over a dense bf16 gate-up weight and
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
            match kernels_xla::linear::glu_gemm::geglu(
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

    /// `kernels_xla::linear::moe::experts` over a plain gate-up select, its
    /// packed SwiGLU or GeGLU, a plain down select on the same routes and
    /// their weighted sum; `false` (nothing lowered) for any other form, or
    /// where the kernel declines the fire.
    fn moe_experts(
        &mut self,
        select: &Linear,
        glu: &poem_ir::GluMatch,
        down: &Linear,
        sum: &Linear,
    ) -> Result<bool, KernelError> {
        let plain = |op: &Linear| match op {
            Linear::MoeSelect {
                x,
                bank,
                bias: None,
                routes,
                input_scales: None,
                quantized: false,
                quant: None,
                y,
            } => Some((*x, *bank, *routes, *y)),
            _ => None,
        };
        let (Some((x, up_bank, routes, packed)), Some((hidden, down_bank, down_routes, routed))) =
            (plain(select), plain(down))
        else {
            return Ok(false);
        };
        let poem_ir::GluMatch {
            packed: Some(glu_in),
            gate: None,
            up: None,
            weights: None,
            intermediate,
            act,
            limit: None,
            y: glu_out,
        } = glu
        else {
            return Ok(false);
        };
        let act = match act {
            GluAct::Swiglu => ExpertGlu::Swiglu,
            GluAct::GegluTanh => ExpertGlu::GegluTanh,
            _ => return Ok(false),
        };
        let Linear::MoeCombine {
            routed: summed,
            weights: Some(weights),
            shared: None,
            y,
        } = sum
        else {
            return Ok(false);
        };
        if *glu_in != packed || *glu_out != hidden || down_routes != routes || *summed != routed {
            return Ok(false);
        }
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
        let mut fused = false;
        crate::lower::lower(self.ctx(), |l| {
            let x_v = l.read(self.tensor(x))?;
            let routes_v = l.read(self.tensor(routes))?;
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
            let weights_v = l.read(self.tensor(*weights))?;
            let o_y = self.tensor(*y);
            let tuning = l.tuning();
            let v = kernels_xla::linear::moe::experts(
                l.f(),
                x_v,
                up_v,
                routes_v,
                self.tensor(packed).landing(),
                act,
                *intermediate,
                down_v,
                self.tensor(routed).landing(),
                weights_v,
                o_y.landing(),
                tuning,
            )?;
            match v {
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
                read = Some(cx.convert(v, kernels_xla::hlo::Elem::F32));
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
    /// checkpoint's natural `[C_out, C_in · taps]` (engine-cuda
    /// `voxels::relabel_conv_weights`, done per program here: the plan
    /// declares every such weight `ConvTapsMajor { c_in, taps }`).
    fn taps_major(
        &self,
        w: crate::handle::Tensor,
        c_in: u32,
        taps: u32,
    ) -> Result<crate::handle::Tensor, kernels_xla::Error> {
        if taps <= 1 || c_in <= 1 {
            return Ok(w);
        }
        if u64::from(w.width) != u64::from(c_in) * u64::from(taps) {
            return Err(kernels_xla::Error::Backend {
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
    ) -> Result<crate::handle::Tensor, kernels_xla::Error> {
        self.clip_slots()
            .ok_or_else(|| kernels_xla::Error::Backend {
                op,
                detail:
                    "a frame cache needs the fire's clip slot table, which no lane of it staged"
                        .to_string(),
            })
    }

    /// engine-cuda's `dispatch/spatial.rs`, entry for entry. The lane tables
    /// are device data, so a convolution runs the table-as-data
    /// `conv::conv3d::conv3d`; `conv3d_boxed` (clip boxes as static attributes)
    /// needs the boxes on the host, which the walk does not hold.
    fn spatial(&mut self, op: &Conv) -> Result<(), kernels_xla::Error> {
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
                time_pad,
                dilation,
                depthwise,
                cache,
                y_grid,
                y,
            } => {
                if *dilation != [1, 1, 1] || *depthwise {
                    return Err(kernels_xla::Error::Unsupported {
                        op: "conv.conv3d (dilated or depthwise)",
                    });
                }
                let conv = conv::Conv3d {
                    k: *k,
                    stride: *stride,
                    pad: *pad,
                    pad_back: *pad_back,
                    causal_t: *causal_t,
                    time_pad: match time_pad {
                        TimePad::Zero => conv::TimePad::Zero,
                        TimePad::Replicate => conv::TimePad::Replicate,
                    },
                };
                let bases = [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)];
                let x = self.tensor(*x);
                let grid = self.tensor(*grid);
                let bias = bias.map(|b| self.tensor(b));
                let w = self.taps_major(self.tensor(*w), x.width, conv.taps())?;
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
                let slot_ids = self.clip_slot_table("conv.conv3d")?;
                let frame_cache = self.temp(x.rows.saturating_mul(frames), x.width, x.dtype);
                crate::lower::lower(self.ctx(), |l| {
                    let grid_v = l.read(grid)?;
                    let slot_ids_v = l.read_slots(slot_ids, slab_pool.map)?;
                    let slab_v = l.read(slab)?;
                    let o_cache = frame_cache;
                    let v = conv::cache::cache_gather(
                        l.f(),
                        slab_v,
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
                let slot_ids = self.clip_slot_table("conv.cache_store")?;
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
        }
    }
}
