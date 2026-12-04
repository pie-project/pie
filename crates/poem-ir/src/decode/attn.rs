//! Pure-math attention sink rescaling span decoder (`models/lib/attn.poem::sink`).
//! Kept separate from IR op definitions.

use crate::value::ValueId;

/// Decoded 12-node pure-math attention sink rescaling span
/// (`models/lib/attn.poem::sink`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinkMatch {
    pub o: ValueId,
    pub lse: ValueId,
    pub sink: ValueId,
    pub o_out: ValueId,
}

/// Decodes a 12-node pure-math `sink` prefix.
#[must_use]
pub fn decode_sink_prefix(nodes: &[crate::Node]) -> Option<(usize, SinkMatch)> {
    use crate::Operation;
    use crate::ops::{BinaryOp, Elemwise, UnaryOp};
    if nodes.len() < 12 {
        return None;
    }
    let [
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    value: v_big,
                    y: big,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u_abs,
                    op: UnaryOp::Abs,
                    y: abs_lse,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: lt_x,
                    y: lt_y,
                    op: BinaryOp::Lt,
                    z: finite,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: v_ln2,
                    y: ln2,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: lse_nat,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sx,
                    y: sink,
                    op: BinaryOp::Sub,
                    z: diff,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u_sig,
                    op: UnaryOp::Sigmoid,
                    y: sig,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l2,
                    width: 1,
                    value: v_one,
                    y: one,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Select { cond, a, b, y: r }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: o, y: of }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: scaled,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: c_in, y: o_out }),
            ..
        },
    ] = &nodes[0..12]
    else {
        return None;
    };
    if *v_big < 1.0e30
        || (*v_ln2 - std::f32::consts::LN_2).abs() > 1e-4
        || (*v_one - 1.0).abs() > 1e-5
        || u_abs != l0
        || lt_x != abs_lse
        || lt_y != big
        || l1 != l0
        || m0x != l0
        || m0y != ln2
        || sx != lse_nat
        || u_sig != diff
        || l2 != l0
        || cond != finite
        || a != sig
        || b != one
        || m1x != of
        || m1y != r
        || c_in != scaled
    {
        return None;
    }
    Some((
        12,
        SinkMatch {
            o: *o,
            lse: *l0,
            sink: *sink,
            o_out: *o_out,
        },
    ))
}

/// Decodes an exact 12-node pure-math `sink` span.
#[must_use]
pub fn decode_sink(nodes: &[crate::Node]) -> Option<SinkMatch> {
    let (len, m) = decode_sink_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}
