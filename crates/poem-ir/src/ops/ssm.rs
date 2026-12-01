use serde::{Deserialize, Serialize};

use crate::Op;
use crate::value::ValueId;

/// Epilogue applied to a [`Ssm::CausalConv1d`] output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ConvOut {
    /// SiLU activation (`x * sigmoid(x)`), standard for GDN / Mamba-2 / KDA.
    #[default]
    Silu,
    /// Linear / no activation (LFM2 / Inkling short conv).
    Residual,
}

/// Recurrent sequence mixers: each reads and advances a per-request state
/// held in a cache. Single-token vs. multi-token chunked execution is selected
/// by backend `.piepack` `RegimeSplit` (`lane.tokens == 1` vs. `> 1`) or
/// dynamic window dispatch, never by duplicate `*Chunked` IR ops (Poem v3.5 N4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "ssm")]
pub enum Ssm {
    /// A depthwise causal conv over the last `conv_width` rows (the state
    /// holds the earlier ones), followed by `epilogue` (SiLU by default, or
    /// linear for LFM2 / Inkling short conv).
    CausalConv1d {
        #[input]
        x: ValueId,
        #[input]
        weight: ValueId,
        #[input(CACHE)]
        state: ValueId,
        /// A bias a channel, added before the activation (Mamba-2's).
        #[input]
        bias: Option<ValueId>,
        /// Where stated, each row's own taps added to `weight`'s (Inkling
        /// 2's dynamic conv): `[rows, groups * conv_width]`, f32 or `x`'s
        /// dtype, a run of `conv_width` taps for each of `groups` equal runs
        /// of channels, laid as `weight`'s are (the last tap the row's own
        /// input), summed with the weight's in f32. The state still holds
        /// the raw inputs; the taps apply at the step.
        #[input]
        #[serde(default)]
        coeff: Option<ValueId>,
        conv_width: u32,
        dilation: u32,
        #[serde(default)]
        epilogue: ConvOut,
        #[output]
        y: ValueId,
    },
    /// A conv whose taps are computed a row (`coeff`) around a `base`
    /// kernel, over blocks of `side` rows.
    DynConv {
        #[input]
        x: ValueId,
        #[input]
        coeff: ValueId,
        #[input]
        base: ValueId,
        side: u32,
        taps: u32,
        group: u32,
        #[output]
        y: ValueId,
    },
    GatedDelta {
        #[input]
        qkv: ValueId,
        #[input]
        z: ValueId,
        #[input]
        gates: ValueId,
        #[input(CACHE)]
        state: ValueId,
        k_heads: u32,
        v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        #[output]
        y: ValueId,
    },
    /// Kimi delta attention.
    Kda {
        #[input]
        mixed: ValueId,
        #[input]
        f: ValueId,
        #[input]
        b: ValueId,
        #[input]
        dt_bias: ValueId,
        #[input]
        a_log: ValueId,
        #[input(CACHE)]
        state: ValueId,
        heads: u32,
        head_dim: u32,
        norm_eps: f32,
        gate_floor: f32,
        #[output]
        y: ValueId,
    },
    /// Mamba-2's selective scan over the convolved rows `xbc` (`x`, then
    /// `groups` of `B`, then of `C`, each `state_dim` wide): per head, `dt =
    /// softplus(dt + dt_bias)`, `S = exp(-exp(a_log) dt) S + dt x B^T`, and
    /// `(C S + d x) * silu(z)`, RMS-normed a group of heads and scaled by
    /// `norm`, landed bf16.
    Mamba2 {
        #[input]
        xbc: ValueId,
        #[input]
        dt: ValueId,
        #[input]
        z: ValueId,
        #[input]
        a_log: ValueId,
        #[input]
        dt_bias: ValueId,
        #[input]
        d: ValueId,
        #[input]
        norm: ValueId,
        eps: f32,
        #[input(CACHE)]
        state: ValueId,
        heads: u32,
        groups: u32,
        state_dim: u32,
        #[output]
        y: ValueId,
    },
}

/// Decoded operands of the 19-node pure-math `gdn_gates` expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnGatesMatch {
    pub ba: ValueId,
    pub dt_bias: ValueId,
    pub a_log: ValueId,
    pub gates: ValueId,
}

/// Decodes a contiguous 19-node slice produced by `poem::ops::ssm::gdn_gates`.
#[must_use]
fn decode_gdn_gates(nodes: &[crate::Node]) -> Option<GdnGatesMatch> {
    use crate::{BinaryOp, Elemwise, Gather, Node, Operation, UnaryOp};
    let [
        Node {
            op: Operation::Gather(Gather::SplitCols { x: ba, outs, .. }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: b_in, y: bf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: a_in, y: af }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: z0,
                    y: dt_bias,
                    op: BinaryOp::Add,
                    z,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: ez_in,
                    op: UnaryOp::Exp,
                    y: ez,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: f1,
                    value: v1,
                    width: 1,
                    y: one,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: p0,
                    y: p1,
                    op: BinaryOp::Add,
                    z: ez1,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: ln_in,
                    op: UnaryOp::Log,
                    y: sp_raw,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: f20,
                    value: v20,
                    width: 1,
                    y: twenty,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: gt0,
                    y: gt1,
                    op: BinaryOp::Gt,
                    z: over,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Select {
                    cond,
                    a: sa,
                    b: sb,
                    y: sp,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: f0,
                    value: v0,
                    width: 1,
                    y: zero,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: zm0,
                    y: zm1,
                    op: BinaryOp::Mul,
                    z: zero_af,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: al0,
                    y: a_log,
                    op: BinaryOp::Add,
                    z: al_row,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: ea_in,
                    op: UnaryOp::Exp,
                    y: exp_al,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: gm0,
                    y: gm1,
                    op: BinaryOp::Mul,
                    z: g_pos,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: ng_in,
                    op: UnaryOp::Neg,
                    y: g,
                }),
            ..
        },
        Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: sg_in,
                    op: UnaryOp::Sigmoid,
                    y: beta,
                }),
            ..
        },
        Node {
            op: Operation::Gather(Gather::ConcatCols { xs, y: gates }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    let [b, a] = outs.as_slice() else {
        return None;
    };
    if b_in == b
        && a_in == a
        && z0 == af
        && ez_in == z
        && (f1 == z || f1 == ez)
        && *v1 == 1.0
        && p0 == ez
        && p1 == one
        && ln_in == ez1
        && f20 == z
        && *v20 == 20.0
        && gt0 == z
        && gt1 == twenty
        && cond == over
        && sa == z
        && sb == sp_raw
        && f0 == af
        && *v0 == 0.0
        && zm0 == af
        && zm1 == zero
        && al0 == zero_af
        && ea_in == al_row
        && gm0 == exp_al
        && gm1 == sp
        && ng_in == g_pos
        && sg_in == bf
        && xs.as_slice() == [*g, *beta]
    {
        Some(GdnGatesMatch {
            ba: *ba,
            dt_bias: *dt_bias,
            a_log: *a_log,
            gates: *gates,
        })
    } else {
        None
    }
}

/// Finds the `gdn_gates` expansion that produces `gates`, returning
/// `(start_node_idx, end_node_idx_inclusive, GdnGatesMatch)`.
///
/// Tries the contiguous 19-node fast path first, then falls back to SSA
/// def-use graph matching so passes like `branch::split` or `cse` under
/// `--no-kernels` (when no `fused.gdn_gates` cover pins the span) still
/// resolve `ba`, `dt_bias`, and `a_log`.
#[must_use]
pub fn gdn_gates_of_slices(
    nodes: &[crate::Node],
    values: &[crate::ValueDecl],
    gates: ValueId,
) -> Option<(std::ops::RangeInclusive<usize>, GdnGatesMatch)> {
    use crate::{BinaryOp, Def, Elemwise, Gather, Operation, UnaryOp};

    let def_node = |id: ValueId| -> Option<usize> {
        if let Some(Def::Op(idx)) = values.get(id.0 as usize).map(|v| &v.def) {
            let i = *idx as usize;
            if let Some(n) = nodes.get(i) {
                let mut outs = Vec::new();
                crate::Operands::outputs(&n.op, &mut outs);
                if outs.contains(&id) {
                    return Some(i);
                }
            }
        }
        nodes.iter().position(|n| {
            let mut outs = Vec::new();
            crate::Operands::outputs(&n.op, &mut outs);
            outs.contains(&id)
        })
    };

    let end = def_node(gates)?;
    if let Some(start) = end.checked_sub(18)
        && let Some(slice) = nodes.get(start..=end)
        && let Some(m) = decode_gdn_gates(slice)
        && m.gates == gates
    {
        return Some((start..=end, m));
    }

    // SSA def-use fallback (order-independent across branch::split / cse).
    let Operation::Gather(Gather::ConcatCols { xs, y }) = &nodes.get(end)?.op else {
        return None;
    };
    if *y != gates || xs.len() != 2 {
        return None;
    }
    let (g_id, beta_id) = (xs[0], xs[1]);

    // beta = sigmoid(cast(b))
    let Operation::Elemwise(Elemwise::Unary {
        x: bf_id,
        op: UnaryOp::Sigmoid,
        ..
    }) = &nodes.get(def_node(beta_id)?)?.op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: b_id, .. }) = &nodes.get(def_node(*bf_id)?)?.op
    else {
        return None;
    };

    // g = -(exp(al_row) * sp)
    let Operation::Elemwise(Elemwise::Unary {
        x: g_pos_id,
        op: UnaryOp::Neg,
        ..
    }) = &nodes.get(def_node(g_id)?)?.op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary {
        x: exp_al_id,
        y: sp_id,
        op: BinaryOp::Mul,
        ..
    }) = &nodes.get(def_node(*g_pos_id)?)?.op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Unary {
        x: al_row_id,
        op: UnaryOp::Exp,
        ..
    }) = &nodes.get(def_node(*exp_al_id)?)?.op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary {
        y: a_log,
        op: BinaryOp::Add,
        ..
    }) = &nodes.get(def_node(*al_row_id)?)?.op
    else {
        return None;
    };

    // sp = select(over, z, sp_raw), z = af + dt_bias, af = cast(a)
    let Operation::Elemwise(Elemwise::Select { a: z_id, .. }) = &nodes.get(def_node(*sp_id)?)?.op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Binary {
        x: af_id,
        y: dt_bias,
        op: BinaryOp::Add,
        ..
    }) = &nodes.get(def_node(*z_id)?)?.op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: a_id, .. }) = &nodes.get(def_node(*af_id)?)?.op
    else {
        return None;
    };

    let split_idx = def_node(*b_id)?;
    let Operation::Gather(Gather::SplitCols { x: ba, outs, .. }) = &nodes.get(split_idx)?.op else {
        return None;
    };
    if outs.as_slice() != [*b_id, *a_id] {
        return None;
    }

    Some((
        split_idx..=end,
        GdnGatesMatch {
            ba: *ba,
            dt_bias: *dt_bias,
            a_log: *a_log,
            gates,
        },
    ))
}

/// Convenience wrapper over [`gdn_gates_of_slices`] for a [`crate::Trace`].
#[must_use]
pub fn gdn_gates_of(
    trace: &crate::Trace,
    gates: ValueId,
) -> Option<(std::ops::RangeInclusive<usize>, GdnGatesMatch)> {
    gdn_gates_of_slices(&trace.nodes, &trace.values, gates)
}
