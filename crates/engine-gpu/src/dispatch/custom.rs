use poem_exec::{DispatchFused, KernelError};
use poem_ir::Operands;

use crate::backend::Backend;
use crate::run::Run;

impl<B: Backend> DispatchFused for Run<'_, B> {
    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        use poem_ir::{ActFn, Elemwise, Gather, NormAxis, NormWeight, Operation, Turn};
        let nodes = &trace.nodes[cover.span.start as usize..cover.span.end as usize];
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
            kernels_slang::attn::merge::logit_softcap(self.ctx, self.tensor(*x), *cap)
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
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
            kernels_slang::attn::mla::latents(
                self.ctx,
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
            kernels_slang::attn::mla::latents_rope(
                self.ctx,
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
            let normed_t = self.tensor(*normed);
            let streams = normed_t.width / *h;
            kernels_slang::elemwise::hc::mix(
                self.ctx,
                self.tensor(*gates),
                normed_t,
                streams,
                self.tensor(*y),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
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
            let o_t = self.tensor(*o);
            let hyper_t = self.tensor(*hyper);
            let dst = self.tensor(*hyper_out);
            let streams = hyper_t.width / o_t.width;
            kernels_slang::gather::rows::concat_cols(self.ctx, &[hyper_t], dst)
                .and_then(|()| {
                    kernels_slang::elemwise::hc::inject(
                        self.ctx,
                        o_t,
                        self.tensor(*gates),
                        streams,
                        dst,
                    )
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
            let src = self.tensor(*x);
            let dst = self.tensor(*y);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| kernels_slang::elemwise::pointwise::clamp(self.ctx, *lo, *hi, dst))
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
            let src = self.tensor(*x);
            let dst = self.tensor(*y);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::elemwise::pointwise::clamp_learned(
                        self.ctx,
                        self.tensor(*lo),
                        self.tensor(*hi),
                        dst,
                    )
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
            let src = self.tensor(*x);
            let dst = self.tensor(*y);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::elemwise::norm::standardize(
                        self.ctx,
                        self.tensor(*bias),
                        self.tensor(*scale),
                        dst,
                    )
                })
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let [
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, .. }),
                ..
            },
            _,
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Binary { y: alpha, .. }),
                ..
            },
            _,
            _,
            poem_ir::Node {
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
            poem_ir::Node {
                op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                ..
            },
        ] = nodes
        {
            let src = self.tensor(*x);
            let dst = self.tensor(*y);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::elemwise::pointwise::snake(
                        self.ctx,
                        dst,
                        self.tensor(*alpha),
                        self.tensor(*beta),
                    )
                })
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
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
            let key_t = self.tensor(*key);
            let value_t = self.tensor(*value);
            let streams = key_t.width / value_t.width;
            kernels_slang::elemwise::hc::ple_gate(
                self.ctx,
                key_t,
                self.tensor(*query),
                value_t,
                streams,
                self.tensor(*y),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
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
            kernels_slang::elemwise::hc::rmsnorm_f32(
                self.ctx,
                self.tensor(*streams),
                *eps,
                self.tensor(*y),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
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
            let streams_t = self.tensor(*streams);
            let stream_count = streams_t.width / *h;
            kernels_slang::elemwise::hc::collapse(
                self.ctx,
                self.tensor(*mixes),
                streams_t,
                self.tensor(*scale),
                self.tensor(*base),
                stream_count,
                *hc_eps,
                self.tensor(*y),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // GateSigmoidMul plain (5 nodes); heads form falls through to loop floor.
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
            let src = self.tensor(*x);
            let dst = self.tensor(*y);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::elemwise::pointwise::sigmoid_mul(
                        self.ctx,
                        self.tensor(*gate),
                        dst,
                    )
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
            kernels_slang::elemwise::hc::fold(
                self.ctx,
                self.tensor(*x),
                self.tensor(*streams),
                self.tensor(*post_mix),
                self.tensor(*comb_mix),
                self.tensor(*y),
            )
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
            let o1_t = self.tensor(*o1);
            let lse1_t = self.tensor(*lse1);
            let heads = lse1_t.width;
            let head_dim = o1_t.width / heads;
            kernels_slang::attn::merge::merge_lse(
                self.ctx,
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
            let src = self.tensor(k);
            let dst = self.tensor(*k_out);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::attn::index::layernorm_rope(
                        self.ctx,
                        dst,
                        self.tensor(*positions),
                        self.tensor(weight),
                        self.tensor(bias),
                        eps,
                        *rope_dim_f as u32,
                        *theta,
                    )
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
            let src = self.tensor(*q);
            let dst = self.tensor(*q_out);
            let head_dim = *head_dim_f as u32;
            let heads = src.width / head_dim;
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::attn::index::rope(
                        self.ctx,
                        dst,
                        self.tensor(*positions),
                        heads,
                        head_dim,
                        *rope_dim_f as u32,
                        *theta,
                    )
                })
                .map_err(crate::error::kernel)?;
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
            kernels_slang::linear::moe::combine::sigmoid_gate_add(
                self.ctx,
                self.tensor(*routed),
                self.tensor(*shared),
                self.tensor(*gate),
                self.tensor(*y),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // Modulate (ScaleShift/Scale/TanhGate × optional Gather::Rows)
        if let Some((form, x, m, lanes, y)) = decode_modulate_gpu(nodes) {
            kernels_slang::elemwise::modulate::modulate(
                self.ctx,
                form,
                self.tensor(x),
                match lanes {
                    Some(_) => self.uncut(m),
                    None => self.tensor(m),
                },
                lanes.map(|l| self.tensor(l)),
                self.tensor(y),
            )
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
            let routes_t = self.tensor(*routes);
            let r = match self
                .expert_table("linear.moe_bias_sum", None, Some(*bias), routes_t)
                .map_err(crate::error::kernel)?
            {
                Some(table) => kernels_slang::linear::moe::combine::bias_sum_tabled(
                    self.ctx,
                    self.tensor(*x),
                    &table,
                    routes_t,
                    self.tensor(*weights),
                    self.tensor(*y),
                ),
                None => kernels_slang::linear::moe::combine::bias_sum(
                    self.ctx,
                    self.tensor(*x),
                    self.tensor(*bias),
                    routes_t,
                    self.tensor(*weights),
                    self.tensor(*y),
                ),
            };
            r.map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // ResidualAdd (4 nodes ungated; 6 or 7 nodes gated)
        if let Some((x, y, y_out)) = poem_ir::decode_residual_add(nodes) {
            let src = self.tensor(y);
            let dst = self.tensor(y_out);
            if src.buf != dst.buf {
                kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                    .map_err(crate::error::kernel)?;
            }
            kernels_slang::elemwise::pointwise::residual_add(self.ctx, self.tensor(x), dst)
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_gated_residual_add(nodes) {
            let src = self.tensor(m.y);
            let dst = self.tensor(m.y_out);
            if src.buf != dst.buf {
                kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                    .map_err(crate::error::kernel)?;
            }
            kernels_slang::elemwise::modulate::gated_residual_add(
                self.ctx,
                dst,
                match m.lane_of_row {
                    Some(_) => self.uncut(m.g),
                    None => self.tensor(m.g),
                },
                self.tensor(m.x),
                m.lane_of_row.map(|lanes| self.tensor(lanes)),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // AddBias (3 nodes)
        if let Some((bias, out, out_out)) = poem_ir::decode_add_bias(nodes) {
            let src = self.tensor(out);
            let dst = self.tensor(out_out);
            kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                .and_then(|()| {
                    kernels_slang::elemwise::pointwise::add_bias(self.ctx, self.tensor(bias), dst)
                })
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // GdnGates (19 nodes)
        if let Some(m) = poem_ir::decode_gdn_gates(nodes) {
            self.gdn_gates_op(m.ba, m.dt_bias, m.a_log, m.gates)
                .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        // HcGates (comb=true: 42 + 7*sinkhorn nodes; comb=false runs on loop floor)
        if nodes.len() >= 49
            && (nodes.len() - 42).is_multiple_of(7)
            && let Operation::Elemwise(Elemwise::Fill { like: normed, .. }) = &nodes[0].op
            && let Operation::Elemwise(Elemwise::Binary { y: scale, .. }) = &nodes[1].op
            && let Operation::Elemwise(Elemwise::Binary { y: base, .. }) = &nodes[3].op
            && let Operation::Elemwise(Elemwise::Iota {
                width: stream_count,
                ..
            }) = &nodes[8].op
            && let Operation::Elemwise(Elemwise::Fill {
                value: gate_eps, ..
            }) = &nodes[16].op
            && let Operation::Elemwise(Elemwise::Fill { value: alpha, .. }) = &nodes[23].op
            && let Operation::Elemwise(Elemwise::Binary { z: post_mix, .. }) = &nodes[24].op
            && let Operation::Elemwise(Elemwise::Binary {
                op: poem_ir::BinaryOp::Div,
                z: comb_mix,
                ..
            }) = &nodes[nodes.len() - 5].op
            && let Operation::Elemwise(Elemwise::Cast { x: streams, .. }) =
                &nodes[nodes.len() - 4].op
            && let Operation::Elemwise(Elemwise::Cast { y: x, .. }) = &nodes[nodes.len() - 1].op
            && let Ok(sinkhorn) = u32::try_from((nodes.len() - 42) / 7)
        {
            kernels_slang::elemwise::hc::gates(
                self.ctx,
                self.tensor(*normed),
                self.tensor(*streams),
                self.tensor(*scale),
                self.tensor(*base),
                *stream_count,
                *gate_eps,
                *alpha,
                sinkhorn,
                self.tensor(*x),
                self.tensor(*post_mix),
                self.tensor(*comb_mix),
            )
            .map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_glu(nodes, self.values()) {
            self.glu_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_layernorm(nodes) {
            self.layernorm_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_rmsnorm_gated(nodes)
            && m.weight.is_some()
        {
            self.rmsnorm_gated_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        if let Some(m) = poem_ir::decode_res_blend(nodes) {
            self.res_blend_op(&m).map_err(crate::error::kernel)?;
            return Ok(true);
        }
        Ok(false)
    }
}

fn decode_modulate_gpu(
    nodes: &[poem_ir::Node],
) -> Option<(
    kernels_slang::elemwise::modulate::Form,
    poem_ir::ValueId,
    poem_ir::ValueId,
    Option<poem_ir::ValueId>,
    poem_ir::ValueId,
)> {
    use kernels_slang::elemwise::modulate::Form;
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

impl<B: Backend> poem_exec::DispatchConv for Run<'_, B> {
    fn dispatch(&mut self, op: &poem_ir::Conv) -> Result<(), KernelError> {
        self.conv(op).map_err(crate::error::kernel)
    }
}

impl<B: Backend> Run<'_, B> {
    fn conv(&mut self, op: &poem_ir::Conv) -> Result<(), kernels_slang::Error> {
        use kernels_slang::conv::{conv3d, group_norm, resample, rule};
        use poem_ir::Conv;
        let ctx = self.ctx;
        let t = |id: poem_ir::ValueId| self.tensor(id);
        match op {
            Conv::Grid { grid, rule, y } => rule::derive_grid(
                ctx,
                t(*grid),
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
                t(*y),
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
                    return Err(kernels_slang::Error::Unsupported {
                        op: "conv.conv3d (with a frame cache)",
                    });
                }
                conv3d::conv3d(
                    ctx,
                    t(*x),
                    t(*grid),
                    t(*w),
                    bias.map(t),
                    conv3d::Conv3d {
                        k: *k,
                        stride: *stride,
                        pad: *pad,
                        pad_back: *pad_back,
                        causal_t: *causal_t,
                        time_pad: match time_pad {
                            poem_ir::TimePad::Zero => conv3d::TimePad::Zero,
                            poem_ir::TimePad::Replicate => conv3d::TimePad::Replicate,
                        },
                        dilation: *dilation,
                        depthwise: *depthwise,
                    },
                    t(*y_grid),
                    t(*y),
                    [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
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
                let clips = self.tensor(*grid).rows;
                let (partials, stats) = self.spatial_moments(clips, *groups).ok_or_else(|| {
                    kernels_slang::Error::Backend {
                        op: "conv.group_norm",
                        detail: format!(
                            "this load reserved no moment plane for {clips} clip(s) at \
                             {groups} group(s)"
                        ),
                    }
                })?;
                group_norm::group_norm(
                    ctx,
                    t(*x),
                    t(*grid),
                    *groups,
                    t(*weight),
                    t(*bias),
                    *eps,
                    *silu,
                    partials,
                    stats,
                    t(*y),
                    self.grid_base(*grid, *x),
                )
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                y,
            } => resample::upsample_nearest(
                ctx,
                t(*x),
                t(*grid),
                *factor,
                *keep_first_frame,
                t(*y_grid),
                t(*y),
                [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
            ),
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                y,
            } => resample::pixel_shuffle(
                ctx,
                t(*x),
                t(*grid),
                *r,
                *trim_t,
                t(*y_grid),
                t(*y),
                [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
            ),
            Conv::PixelUnshuffle {
                x,
                grid,
                r,
                y_grid,
                y,
            } => resample::pixel_unshuffle(
                ctx,
                t(*x),
                t(*grid),
                *r,
                t(*y_grid),
                t(*y),
                [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
            ),
            Conv::AvgDown {
                x,
                grid,
                factor,
                group,
                y_grid,
                y,
            } => resample::avg_down(
                ctx,
                t(*x),
                t(*grid),
                *factor,
                *group,
                t(*y_grid),
                t(*y),
                [self.grid_base(*grid, *x), self.grid_base(*y_grid, *y)],
            ),
            Conv::Patchify {
                x,
                grid,
                p,
                tgrid,
                y,
            } => resample::pixel_unshuffle(
                ctx,
                t(*x),
                t(*grid),
                *p,
                t(*tgrid),
                t(*y),
                [self.grid_base(*grid, *x), self.grid_base(*tgrid, *y)],
            ),
            Conv::Unpatchify {
                x,
                tgrid,
                p,
                grid,
                y,
            } => resample::pixel_shuffle(
                ctx,
                t(*x),
                t(*tgrid),
                *p,
                0,
                t(*grid),
                t(*y),
                [self.grid_base(*tgrid, *x), self.grid_base(*grid, *y)],
            ),
            Conv::Cells {
                tgrid,
                positions,
                axis,
                y,
            } => rule::cells(
                ctx,
                t(*tgrid),
                t(*positions),
                *axis,
                t(*y),
                self.grid_base(*tgrid, *y),
            ),
            Conv::CacheStore { .. } => Err(kernels_slang::Error::Unsupported { op: op.name() }),
        }
    }
}

impl<B: Backend> poem_exec::DispatchProbe for Run<'_, B> {
    fn probe(&mut self, node: &poem_ir::Node) {
        self.split_at(node);
    }
}
