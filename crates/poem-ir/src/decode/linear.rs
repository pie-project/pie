//! Pure-math GLU span decoder. Kept separate from IR op definitions.

use crate::ops::linear::GluAct;
use crate::value::ValueId;

/// Decoded operands of the pure-math `glu` expansion (packed via
/// `Gather::SplitCols` or separate `(gate, up)` planes, optional `limit` clamp,
/// any [`GluAct`], optional per-row f32 `weights`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GluMatch {
    pub packed: Option<ValueId>,
    pub gate: Option<ValueId>,
    pub up: Option<ValueId>,
    pub weights: Option<ValueId>,
    pub intermediate: u32,
    pub act: GluAct,
    pub limit: Option<f32>,
    pub y: ValueId,
}

fn decode_glu_act(nodes: &[crate::Node], gf: ValueId) -> Option<(usize, GluAct, ValueId)> {
    use crate::{BinaryOp, Elemwise, Operation, UnaryOp};
    match &nodes.first()?.op {
        Operation::Elemwise(Elemwise::Unary {
            x,
            op: UnaryOp::Silu,
            y,
        }) if *x == gf => Some((1, GluAct::Swiglu, *y)),
        Operation::Elemwise(Elemwise::Unary {
            x,
            op: UnaryOp::Gelu { tanh: true },
            y,
        }) if *x == gf => Some((1, GluAct::GegluTanh, *y)),
        Operation::Elemwise(Elemwise::Fill {
            like,
            width: 1,
            value: p0,
            y: f0,
        }) if *like == gf => {
            // Distinguish `SwigluAlpha` (4 nodes) vs `Situ` (7 nodes).
            if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: m0,
                                y: m1,
                                op: BinaryOp::Mul,
                                z: ga,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                x: s_in,
                                op: UnaryOp::Sigmoid,
                                y: s,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: g0,
                                y: g1,
                                op: BinaryOp::Mul,
                                z: gated,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(1..4)
                && *m0 == gf
                && *m1 == *f0
                && *s_in == *ga
                && *g0 == gf
                && *g1 == *s
            {
                Some((4, GluAct::SwigluAlpha { alpha: *p0 }, *gated))
            } else if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: l1,
                                width: 1,
                                value: _,
                                y: ib,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: m0,
                                y: m1,
                                op: BinaryOp::Mul,
                                z: gb,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                x: t_in,
                                op: UnaryOp::Tanh,
                                y: t,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: b0,
                                y: b1,
                                op: BinaryOp::Mul,
                                z: bt,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                x: s_in,
                                op: UnaryOp::Sigmoid,
                                y: s,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: gs0,
                                y: gs1,
                                op: BinaryOp::Mul,
                                z: gated,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(1..7)
                && *l1 == gf
                && *m0 == gf
                && *m1 == *ib
                && *t_in == *gb
                && *b0 == *f0
                && *b1 == *t
                && *s_in == gf
                && *gs0 == *bt
                && *gs1 == *s
            {
                Some((
                    7,
                    GluAct::Situ {
                        beta: *p0,
                        up_cap: None,
                    },
                    *gated,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Decodes a pure-math `glu` expansion starting at `nodes[0]`, returning
/// `(consumed_nodes, GluMatch)`.
///
/// Accepts both adjacent casts (`[Cast(gate), Cast(up), Act(gf), ...]`) and
/// interleaved casts (`[Cast(gate), Act(gf), Cast(up), ...]`, which arise when
/// a DAG pattern match orders the `up` cast after the gate activation).
#[must_use]
pub fn decode_glu_prefix(
    nodes: &[crate::Node],
    values: &[crate::ValueDecl],
) -> Option<(usize, GluMatch)> {
    use crate::{BinaryOp, Dim, Elemwise, Gather, Operation, Ty};
    let mut i = 0usize;
    let (packed, known_gate, known_up, known_w) = match &nodes.get(i)?.op {
        Operation::Gather(Gather::SplitCols { x, widths, outs })
            if widths.len() == 2 && outs.len() == 2 =>
        {
            i += 1;
            (Some(*x), Some(outs[0]), Some(outs[1]), Some(widths[0]))
        }
        _ => (None, None, None, None),
    };

    let Operation::Elemwise(Elemwise::Cast {
        x: c0_in,
        y: c0_out,
    }) = nodes.get(i)?.op
    else {
        return None;
    };

    let (gate, up, uf, mut act, gated, limit) = if let Some(crate::Node {
        op:
            Operation::Elemwise(Elemwise::Cast {
                x: c1_in,
                y: c1_out,
            }),
        ..
    }) = nodes.get(i + 1)
    {
        // Adjacent casts: `[Cast(gate), Cast(up), (opt limit), Act(gf), ...]`.
        let (gate, mut gf, up, mut uf) = if let (Some(g), Some(u)) = (known_gate, known_up) {
            if c0_in == g && *c1_in == u {
                (g, c0_out, u, *c1_out)
            } else if c0_in == u && *c1_in == g {
                (g, *c1_out, u, c0_out)
            } else {
                return None;
            }
        } else {
            let next_uses_c1 = match nodes.get(i + 2).map(|n| &n.op) {
                Some(Operation::Elemwise(Elemwise::Unary { x, .. })) => *x == *c1_out,
                Some(Operation::Elemwise(Elemwise::Fill { like, .. })) => *like == *c1_out,
                _ => false,
            };
            if next_uses_c1 {
                (*c1_in, *c1_out, c0_in, c0_out)
            } else {
                (c0_in, c0_out, *c1_in, *c1_out)
            }
        };
        i += 2;

        // Optional `limit` clamp: `min(gf, lim)` and `clamp(uf, -lim, lim)`.
        let mut limit = None;
        if let Some(
            [
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like: fl0,
                            width: 1,
                            value: lim,
                            y: hi,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: mn0,
                            y: mn1,
                            op: BinaryOp::Min,
                            z: gf1,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like: fl1,
                            width: 1,
                            value: neg_lim,
                            y: lo,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: mx0,
                            y: mx1,
                            op: BinaryOp::Max,
                            z: uf1,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: umn0,
                            y: umn1,
                            op: BinaryOp::Min,
                            z: uf2,
                        }),
                    ..
                },
            ],
        ) = nodes.get(i..i + 5)
            && *fl0 == gf
            && *mn0 == gf
            && *mn1 == *hi
            && *fl1 == uf
            && (*neg_lim + *lim).abs() <= 1e-6 * lim.abs().max(1.0)
            && *mx0 == uf
            && *mx1 == *lo
            && *umn0 == *uf1
            && *umn1 == *hi
        {
            gf = *gf1;
            uf = *uf2;
            limit = Some(*lim);
            i += 5;
        }

        let (act_len, act, gated) = decode_glu_act(&nodes[i..], gf)?;
        i += act_len;
        (gate, up, uf, act, gated, limit)
    } else {
        // Interleaved cast: `[Cast(gate), (opt gate_clamp), Act(gf), Cast(up), (opt up_clamp), ...]`.
        if known_gate.is_some_and(|g| g != c0_in) {
            return None;
        }
        let gate = c0_in;
        let mut gf = c0_out;
        i += 1;

        let mut gate_lim = None;
        if let Some(
            [
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like: fl0,
                            width: 1,
                            value: lim,
                            y: hi,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: mn0,
                            y: mn1,
                            op: BinaryOp::Min,
                            z: gf1,
                        }),
                    ..
                },
            ],
        ) = nodes.get(i..i + 2)
            && *fl0 == gf
            && *mn0 == gf
            && *mn1 == *hi
        {
            gf = *gf1;
            gate_lim = Some((*lim, *hi));
            i += 2;
        }

        let (act_len, act, gated) = decode_glu_act(&nodes[i..], gf)?;
        i += act_len;

        let Operation::Elemwise(Elemwise::Cast { x: u_in, y: mut uf }) = nodes.get(i)?.op else {
            return None;
        };
        if known_up.is_some_and(|u| u != u_in) {
            return None;
        }
        i += 1;

        let mut limit = None;
        if let Some((lim, hi)) = gate_lim {
            let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: fl1,
                                width: 1,
                                value: neg_lim,
                                y: lo,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: mx0,
                                y: mx1,
                                op: BinaryOp::Max,
                                z: uf1,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: umn0,
                                y: umn1,
                                op: BinaryOp::Min,
                                z: uf2,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(i..i + 3)
            else {
                return None;
            };
            if *fl1 != uf
                || (*neg_lim + lim).abs() > 1e-6 * lim.abs().max(1.0)
                || *mx0 != uf
                || *mx1 != *lo
                || *umn0 != *uf1
                || *umn1 != hi
            {
                return None;
            }
            uf = *uf2;
            limit = Some(lim);
            i += 3;
        }
        (gate, u_in, uf, act, gated, limit)
    };

    let intermediate = match known_w {
        Some(w) => w,
        None => match &values.get(gate.0 as usize)?.ty {
            Ty::Tensor { shape, .. } => match shape.last()? {
                Dim::Const(w) => u32::try_from(*w).ok()?,
                _ => return None,
            },
            Ty::Struct(_) => return None,
        },
    };

    // Transform on `uf`.
    let up_eff = match &mut act {
        GluAct::SwigluAlpha { .. } => {
            let [
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like: l1,
                            width: 1,
                            value: one_val,
                            y: one,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: a0,
                            y: a1,
                            op: BinaryOp::Add,
                            z: up1,
                        }),
                    ..
                },
            ] = nodes.get(i..i + 2)?
            else {
                return None;
            };
            if *l1 != uf || *one_val != 1.0 || *a0 != uf || *a1 != *one {
                return None;
            }
            i += 2;
            *up1
        }
        GluAct::Situ { up_cap, .. } => {
            if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: l0,
                                width: 1,
                                value: cap,
                                y: c,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: l1,
                                width: 1,
                                value: _,
                                y: ic,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: m0,
                                y: m1,
                                op: BinaryOp::Mul,
                                z: uc,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                x: t_in,
                                op: crate::UnaryOp::Tanh,
                                y: ut,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: c0,
                                y: c1,
                                op: BinaryOp::Mul,
                                z: capped,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(i..i + 5)
                && *l0 == uf
                && *l1 == uf
                && *m0 == uf
                && *m1 == *ic
                && *t_in == *uc
                && *c0 == *c
                && *c1 == *ut
            {
                *up_cap = Some(*cap);
                i += 5;
                *capped
            } else {
                uf
            }
        }
        _ => uf,
    };

    // `prod = gated * up_eff` (accept either operand order)
    let Operation::Elemwise(Elemwise::Binary {
        x: p0,
        y: p1,
        op: BinaryOp::Mul,
        z: mut prod,
    }) = nodes.get(i)?.op
    else {
        return None;
    };
    if !((p0 == gated && p1 == up_eff) || (p0 == up_eff && p1 == gated)) {
        return None;
    }
    i += 1;

    // Optional per-row route weight scaling `prod = prod * weights`.
    let mut weights = None;
    if let Some(crate::Node {
        op:
            Operation::Elemwise(Elemwise::Binary {
                x: w0,
                y: w1,
                op: BinaryOp::Mul,
                z: prod2,
            }),
        ..
    }) = nodes.get(i)
    {
        if *w0 == prod {
            weights = Some(*w1);
            prod = *prod2;
            i += 1;
        } else if *w1 == prod {
            weights = Some(*w0);
            prod = *prod2;
            i += 1;
        }
    }

    // Final cast back to output dtype.
    let Operation::Elemwise(Elemwise::Cast { x: c_in, y }) = nodes.get(i)?.op else {
        return None;
    };
    if c_in != prod {
        return None;
    }
    i += 1;

    let (gate_out, up_out) = if packed.is_some() {
        (None, None)
    } else {
        (Some(gate), Some(up))
    };
    Some((
        i,
        GluMatch {
            packed,
            gate: gate_out,
            up: up_out,
            weights,
            intermediate,
            act,
            limit,
            y,
        },
    ))
}

/// Decodes a pure-math `glu` expansion spanning the entire `nodes` slice.
#[must_use]
pub fn decode_glu(nodes: &[crate::Node], values: &[crate::ValueDecl]) -> Option<GluMatch> {
    let (len, m) = decode_glu_prefix(nodes, values)?;
    (len == nodes.len()).then_some(m)
}
