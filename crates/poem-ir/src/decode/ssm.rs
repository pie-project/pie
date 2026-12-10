//! Pure-math GDN gates span decoder (`models/lib/ssm.poem::gdn_gates`).
//! Kept separate from IR op definitions.

use crate::value::ValueId;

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
