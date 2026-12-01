use serde::{Deserialize, Serialize};

use crate::Op;
use crate::value::ValueId;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Yarn {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position: u32,
}

/// A rotation's frequencies stated outright (a `rope_scaling` the model
/// declares: linear, dynamic NTK, YaRN, llama3, longrope): one inverse
/// frequency a turned pair, `inv_freq[i]` turning pair `i` where the plain
/// rotation would turn it at `theta^(-i/span)`, and the scale both its cos
/// and sin carry. Absent, a rotation turns at `theta` as it states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RopeFreqs {
    pub inv_freq: Vec<f32>,
    pub mscale: f32,
}

/// What an RMSNorm scales its normed rows by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormWeight {
    /// Unscaled.
    None,
    /// `* weight`.
    Scale(ValueId),
    /// `* (1 + weight)`.
    PlusOne(ValueId),
}

/// The runs of a row an RMSNorm norms on their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormAxis {
    /// The whole row.
    Row,
    /// Each `head_dim`-wide head, one weight of that width shared by all.
    Head(u32),
    /// Each `group`-wide run, the weight as wide as the row.
    Group(u32),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "elemwise")]
pub enum Elemwise {
    /// The rotary turn of each head's dims at its row's position, q and
    /// (where given) k in place. `turn` says which dims turn and how their
    /// frequencies run; `freqs` states the frequencies outright where the
    /// model's `rope_scaling` does.
    Rope {
        #[input]
        q: ValueId,
        #[input]
        k: Option<ValueId>,
        #[input(I32)]
        positions: ValueId,
        head_dim: u32,
        theta: f32,
        turn: Turn,
        #[serde(default)]
        freqs: Option<RopeFreqs>,
        #[output(alias = q)]
        q_out: ValueId,
        #[output(alias = k)]
        k_out: Option<ValueId>,
    },
    RelativeBucketBias {
        #[input]
        embedding: ValueId,
        max_len: u32,
        num_buckets: u32,
        max_distance: f32,
        bidirectional: bool,
        #[output(F32)]
        y: ValueId,
    },
    /// `x op y`, element by element.
    Binary {
        #[input]
        x: ValueId,
        #[input]
        y: ValueId,
        op: BinaryOp,
        #[output]
        z: ValueId,
    },
    RopeAxes {
        #[input]
        x: ValueId,
        #[input(F32)]
        positions: ValueId,
        dims: [u32; 4],
        thetas: [f32; 4],
        form: RopeForm,
        rotary_dim: u32,
        head_dim: u32,
        #[output(alias = x)]
        x_out: ValueId,
    },
    /// `op(x)`, element by element (out-of-place).
    Unary {
        #[input]
        x: ValueId,
        op: UnaryOp,
        #[output]
        y: ValueId,
    },
    /// `cond != 0 ? a : b`, element by element (supports broadcasting).
    Select {
        #[input]
        cond: ValueId,
        #[input]
        a: ValueId,
        #[input]
        b: ValueId,
        #[output]
        y: ValueId,
    },
    /// Constant scalar `value` broadcast to `[rows(like), width]` f32.
    Fill {
        #[input]
        like: ValueId,
        width: u32,
        value: f32,
        #[output(F32)]
        y: ValueId,
    },
    /// Convert `x` to `y`'s dtype (a lossless copy when `y.dtype == x.dtype`).
    Cast {
        #[input]
        x: ValueId,
        #[output]
        y: ValueId,
    },
    /// Reduce `x` along `axis` in f32.
    Reduce {
        #[input]
        x: ValueId,
        op: ReduceOp,
        axis: ReduceAxis,
        #[output(F32)]
        y: ValueId,
    },
    /// Column index `0..width` as f32 (`[rows(like), width]`).
    Iota {
        #[input]
        like: ValueId,
        width: u32,
        #[output(F32)]
        y: ValueId,
    },
    /// In-row gather: `y[r, c] = x[r, u32(at[r, c])]`.
    Peer {
        #[input]
        x: ValueId,
        #[input]
        at: ValueId,
        #[output]
        y: ValueId,
    },
    /// Floor atom: unpack `bits`-wide packed lanes (`1`, `2`, `4`, or `8`) from
    /// each `U8`/`U32` word of `x` into `y` (`I32` or `F32`), sign-extending
    /// when `signed` is true.
    BitUnpack {
        #[input]
        x: ValueId,
        bits: u8,
        signed: bool,
        #[output]
        y: ValueId,
    },
}

/// Decodes the 3-node pure-math `add_bias` expansion (`Cast(out -> xf)`,
/// `Binary(Add, xf, bias -> sum)`, `Cast(sum -> out_out)`), returning
/// `(bias, out, out_out)`.
#[must_use]
pub fn decode_add_bias(nodes: &[crate::Node]) -> Option<(ValueId, ValueId, ValueId)> {
    let [
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: out, y: xf }),
            ..
        },
        crate::Node {
            op:
                crate::Operation::Elemwise(Elemwise::Binary {
                    x: a0,
                    y: bias,
                    op: BinaryOp::Add,
                    z: sum,
                }),
            ..
        },
        crate::Node {
            op:
                crate::Operation::Elemwise(Elemwise::Cast {
                    x: c_in,
                    y: out_out,
                }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if a0 == xf && c_in == sum {
        Some((*bias, *out, *out_out))
    } else {
        None
    }
}

/// Decodes the 4-node pure-math ungated `residual_add` expansion
/// (`Cast(x -> xf)`, `Cast(y -> yf)`, `Binary(Add, yf, xf -> sum)`,
/// `Cast(sum -> y_out)`), returning `(x, y, y_out)`.
#[must_use]
pub fn decode_residual_add(nodes: &[crate::Node]) -> Option<(ValueId, ValueId, ValueId)> {
    let [
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x, y: xf }),
            ..
        },
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: y, y: yf }),
            ..
        },
        crate::Node {
            op:
                crate::Operation::Elemwise(Elemwise::Binary {
                    x: a0,
                    y: a1,
                    op: BinaryOp::Add,
                    z: sum,
                }),
            ..
        },
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: c_in, y: y_out }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if a0 == yf && a1 == xf && c_in == sum {
        Some((*x, *y, *y_out))
    } else {
        None
    }
}

/// Decoded operands of the 6-node (per-row) or 7-node (per-lane) pure-math
/// `gated_residual_add` expansion (`r_out = r_in + g_use * y`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedResidualAddMatch {
    /// Addend (`y` parameter of `gated_residual_add`).
    pub x: ValueId,
    /// Stream (`r_in` parameter of `gated_residual_add`).
    pub y: ValueId,
    /// Gate tensor (`[Rows, W]` or `[Lanes, W]`).
    pub g: ValueId,
    /// Optional lane map (`[Rows]` i32) when `g` is per-lane.
    pub lane_of_row: Option<ValueId>,
    /// Output stream (`r_out`).
    pub y_out: ValueId,
}

/// Decodes the 6-node or 7-node pure-math `gated_residual_add` expansion.
#[must_use]
pub fn decode_gated_residual_add(nodes: &[crate::Node]) -> Option<GatedResidualAddMatch> {
    let (g, lane_of_row, g_rows, rest) = match nodes {
        [
            crate::Node {
                op:
                    crate::Operation::Gather(crate::Gather::Rows {
                        x: g,
                        rows: lanes,
                        y: gr,
                    }),
                ..
            },
            rest @ ..,
        ] if rest.len() == 6 => (*g, Some(*lanes), Some(*gr), rest),
        rest if rest.len() == 6 => (ValueId(0), None, None, rest),
        _ => return None,
    };
    let [
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: r_in, y: rf }),
            ..
        },
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: g_in, y: gf }),
            ..
        },
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: addend, y: yf }),
            ..
        },
        crate::Node {
            op:
                crate::Operation::Elemwise(Elemwise::Binary {
                    x: m0,
                    y: m1,
                    op: BinaryOp::Mul,
                    z: scaled,
                }),
            ..
        },
        crate::Node {
            op:
                crate::Operation::Elemwise(Elemwise::Binary {
                    x: a0,
                    y: a1,
                    op: BinaryOp::Add,
                    z: sum,
                }),
            ..
        },
        crate::Node {
            op: crate::Operation::Elemwise(Elemwise::Cast { x: c_in, y: r_out }),
            ..
        },
    ] = rest
    else {
        return None;
    };
    let gate_ok = match g_rows {
        Some(gr) => *g_in == gr,
        None => true,
    };
    if gate_ok && m0 == gf && m1 == yf && a0 == rf && a1 == scaled && c_in == sum {
        Some(GatedResidualAddMatch {
            x: *addend,
            y: *r_in,
            g: if lane_of_row.is_some() { g } else { *g_in },
            lane_of_row,
            y_out: *r_out,
        })
    } else {
        None
    }
}

/// What an [`Elemwise::Binary`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    /// `x - y·floor(x / y)`: floored, the sign of `y`, as Python's `%`.
    Mod,
    Max,
    Min,
    Pow,
    Gt,
    Ge,
    Eq,
    Ne,
    Lt,
    Le,
}

impl BinaryOp {
    #[must_use]
    pub const fn is_cmp(self) -> bool {
        matches!(
            self,
            BinaryOp::Gt | BinaryOp::Ge | BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le
        )
    }
}

/// What an [`Elemwise::Unary`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UnaryOp {
    Exp,
    Log,
    Recip,
    Sin,
    Cos,
    Sqrt,
    Rsqrt,
    Tanh,
    Erf,
    Floor,
    Neg,
    Abs,
    Sign,
    Sigmoid,
    Silu,
    Gelu { tanh: bool },
}

/// What an [`Elemwise::Reduce`] combines with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// Which runs of a row an [`Elemwise::Reduce`] reduces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceAxis {
    /// Whole row `[rows, W] -> [rows, 1]`.
    Row,
    /// Contiguous heads of `d` columns `[rows, W] -> [rows, W / d]`.
    Head(u32),
    /// Strided lanes of stride `s` (`[rows, M*s] -> [rows, s]`, reducing across `M`).
    Stride(u32),
}

/// Which of a head's dims a [`Elemwise::Rope`] turns, and how.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Turn {
    /// Every pair: `(i, i + head_dim/2)`, or `(2i, 2i + 1)` interleaved.
    Full { interleaved: bool },
    /// The first `rotary_dim/2` pairs, pair `i` being `(i, i + span)` at
    /// `theta^(-i/span)`: `span` is `rotary_dim/2` for a plain partial
    /// rotary, `head_dim/2` for a proportional one (Gemma 4's global layers).
    Partial { rotary_dim: u32, span: u32 },
    /// The last `rotary_dim` dims (`inverse` turns them back), at frequencies
    /// YaRN ramps where it is given.
    Last {
        rotary_dim: u32,
        interleaved: bool,
        inverse: bool,
        yarn: Option<Yarn>,
    },
    /// Every pair at YaRN's stretched frequencies, cos and sin scaled by
    /// `attention_factor`.
    Yarn {
        yarn: Yarn,
        attention_factor: f32,
        interleaved: bool,
    },
    /// Multimodal: a `(t, h, w)` position a row, `sections` naming which
    /// pairs of the first `rotary_dim` turn by which axis.
    Mrope {
        sections: [u32; 3],
        form: MropeForm,
        rotary_dim: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RopeForm {
    Interleaved,
    Neox,
    Split,
    SplitLadder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MropeForm {
    Interleaved,
    Blocked,
    Split,
}

/// Decoded pure-math `layernorm` / `layernorm_no_scale` span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayernormMatch {
    pub x: ValueId,
    pub weight: Option<ValueId>,
    pub bias: Option<ValueId>,
    pub eps: f32,
    pub y: ValueId,
}

/// Decodes a pure-math `layernorm` prefix (13 nodes unscaled, 17 nodes weighted+biased).
#[must_use]
pub fn decode_layernorm_prefix(nodes: &[crate::Node]) -> Option<(usize, LayernormMatch)> {
    use crate::Operation;
    if nodes.len() < 13 {
        return None;
    }
    let [
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    y: inv_w,
                    ..
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Reduce {
                    x: r0,
                    op: ReduceOp::Sum,
                    axis: ReduceAxis::Row,
                    y: sum,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: mean,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: s0x,
                    y: s0y,
                    op: BinaryOp::Sub,
                    z: d,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sqx,
                    y: sqy,
                    op: BinaryOp::Mul,
                    z: sq,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Reduce {
                    x: r1,
                    op: ReduceOp::Sum,
                    axis: ReduceAxis::Row,
                    y: var_sum,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: var,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: eps,
                    y: eps_v,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: a0x,
                    y: a0y,
                    op: BinaryOp::Add,
                    z: shifted,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u0,
                    op: UnaryOp::Rsqrt,
                    y: r,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m2x,
                    y: m2y,
                    op: BinaryOp::Mul,
                    z: normed,
                }),
            ..
        },
    ] = &nodes[0..12]
    else {
        return None;
    };
    if l0 != xf
        || r0 != xf
        || m0x != sum
        || m0y != inv_w
        || s0x != xf
        || s0y != mean
        || sqx != d
        || sqy != d
        || r1 != sq
        || m1x != var_sum
        || m1y != inv_w
        || l1 != var
        || a0x != var
        || a0y != eps_v
        || u0 != shifted
        || m2x != d
        || m2y != r
    {
        return None;
    }
    if let Operation::Elemwise(Elemwise::Cast { x: c_in, y }) = &nodes[12].op
        && c_in == normed
    {
        return Some((
            13,
            LayernormMatch {
                x: *x,
                weight: None,
                bias: None,
                eps: *eps,
                y: *y,
            },
        ));
    }
    if nodes.len() >= 17
        && let [
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: weight, y: wf }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: wmx,
                        y: wmy,
                        op: BinaryOp::Mul,
                        z: scaled,
                    }),
                ..
            },
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: bias, y: bf }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: bax,
                        y: bay,
                        op: BinaryOp::Add,
                        z: biased,
                    }),
                ..
            },
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
                ..
            },
        ] = &nodes[12..17]
        && wmx == normed
        && wmy == wf
        && bax == scaled
        && bay == bf
        && c_in == biased
    {
        return Some((
            17,
            LayernormMatch {
                x: *x,
                weight: Some(*weight),
                bias: Some(*bias),
                eps: *eps,
                y: *y,
            },
        ));
    }
    None
}

/// Decodes an exact pure-math `layernorm` span.
#[must_use]
pub fn decode_layernorm(nodes: &[crate::Node]) -> Option<LayernormMatch> {
    let (len, m) = decode_layernorm_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}

/// Decoded pure-math `rmsnorm` span (Row, Head, or Group; unweighted, Scale, or PlusOne).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsnormMatch {
    pub x: ValueId,
    pub weight: NormWeight,
    pub axis: NormAxis,
    pub eps: f32,
    pub y: ValueId,
}

/// Decodes a pure-math `rmsnorm` prefix (10 nodes unweighted, 11 nodes Scale,
/// 12 nodes PlusOne) without value types (maps `ReduceAxis::Head(d)` to
/// `NormAxis::Head(d)`; use [`decode_rmsnorm_prefix`] to distinguish
/// `NormAxis::Group(d)`).
#[must_use]
pub fn decode_rmsnorm_ops_prefix(nodes: &[crate::Node]) -> Option<(usize, RmsnormMatch)> {
    use crate::Operation;
    if nodes.len() < 10 {
        return None;
    }
    let [
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sqx,
                    y: sqy,
                    op: BinaryOp::Mul,
                    z: sq,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Reduce {
                    x: r0,
                    op: ReduceOp::Sum,
                    axis: r_axis,
                    y: ss,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    y: inv_w,
                    ..
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: ms,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: eps,
                    y: eps_v,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: a0x,
                    y: a0y,
                    op: BinaryOp::Add,
                    z: shifted,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u0,
                    op: UnaryOp::Rsqrt,
                    y: r,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: normed,
                }),
            ..
        },
    ] = &nodes[0..9]
    else {
        return None;
    };
    let axis = match *r_axis {
        ReduceAxis::Row => NormAxis::Row,
        ReduceAxis::Head(d) => NormAxis::Head(d),
        ReduceAxis::Stride(_) => return None,
    };
    if sqx != xf
        || sqy != xf
        || r0 != sq
        || l0 != ss
        || m0x != ss
        || m0y != inv_w
        || l1 != ms
        || a0x != ms
        || a0y != eps_v
        || u0 != shifted
        || m1x != xf
        || m1y != r
    {
        return None;
    }
    if let Operation::Elemwise(Elemwise::Cast { x: c_in, y }) = &nodes[9].op
        && c_in == normed
    {
        return Some((
            10,
            RmsnormMatch {
                x: *x,
                weight: NormWeight::None,
                axis,
                eps: *eps,
                y: *y,
            },
        ));
    }
    if nodes.len() >= 11
        && let Operation::Elemwise(Elemwise::Binary {
            x: wmx,
            y: w,
            op: BinaryOp::Mul,
            z: scaled,
        }) = &nodes[9].op
        && wmx == normed
    {
        if let Operation::Elemwise(Elemwise::Cast { x: c_in, y }) = &nodes[10].op
            && c_in == scaled
        {
            return Some((
                11,
                RmsnormMatch {
                    x: *x,
                    weight: NormWeight::Scale(*w),
                    axis,
                    eps: *eps,
                    y: *y,
                },
            ));
        }
        if nodes.len() >= 12
            && let [
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: ax,
                            y: ay,
                            op: BinaryOp::Add,
                            z: added,
                        }),
                    ..
                },
                crate::Node {
                    op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
                    ..
                },
            ] = &nodes[10..12]
            && ax == normed
            && ay == scaled
            && c_in == added
        {
            return Some((
                12,
                RmsnormMatch {
                    x: *x,
                    weight: NormWeight::PlusOne(*w),
                    axis,
                    eps: *eps,
                    y: *y,
                },
            ));
        }
    }
    None
}

/// Decodes a pure-math `rmsnorm` prefix, distinguishing `NormAxis::Group(d)`
/// (per-row weight wider than `d`) from `NormAxis::Head(d)` (per-head weight
/// `d` wide) via `values`.
#[must_use]
pub fn decode_rmsnorm_prefix(
    nodes: &[crate::Node],
    values: &[crate::ValueDecl],
) -> Option<(usize, RmsnormMatch)> {
    let (len, mut m) = decode_rmsnorm_ops_prefix(nodes)?;
    if let NormAxis::Head(d) = m.axis
        && let NormWeight::Scale(w) | NormWeight::PlusOne(w) = m.weight
        && let Some(crate::Ty::Tensor { shape, .. }) = values.get(w.0 as usize).map(|v| &v.ty)
    {
        let flat: Option<u64> = shape
            .iter()
            .map(|dim| match dim {
                crate::Dim::Const(n) => Some(*n),
                _ => None,
            })
            .try_fold(1u64, |acc, n| acc.checked_mul(n?));
        if flat.is_some_and(|ww| ww > u64::from(d)) {
            m.axis = NormAxis::Group(d);
        }
    }
    Some((len, m))
}

/// Decodes an exact pure-math `rmsnorm` span.
#[must_use]
pub fn decode_rmsnorm(nodes: &[crate::Node], values: &[crate::ValueDecl]) -> Option<RmsnormMatch> {
    let (len, m) = decode_rmsnorm_prefix(nodes, values)?;
    (len == nodes.len()).then_some(m)
}

/// The trailing RMSNorm fused onto a pure-math `norm_gate` span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormGateNext {
    pub weight: ValueId,
    pub eps: f32,
    pub plus_one: bool,
    pub y: ValueId,
}

/// Decoded pure-math `norm_gate` span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormGateMatch {
    pub x: ValueId,
    pub scale: Option<ValueId>,
    pub res: Option<ValueId>,
    pub gate: Option<ValueId>,
    pub eps: f32,
    pub temperature: f32,
    pub y: ValueId,
    pub next: Option<NormGateNext>,
}

/// Decodes a pure-math `norm_gate` prefix (optional 4-node scale + 10-node unscaled
/// RMSNorm + optional 18-node residual gate + optional 1-node trailing RMSNorm).
/// Requires at least `scale` or `res` so plain unscaled RMSNorm is not misclassified.
#[must_use]
pub fn decode_norm_gate_prefix(nodes: &[crate::Node]) -> Option<(usize, NormGateMatch)> {
    use crate::Operation;
    let mut i = 0usize;
    let (x, scale, u) = if nodes.len() >= 14
        && let [
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                ..
            },
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: s, y: sf }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: mx,
                        y: my,
                        op: BinaryOp::Mul,
                        z: p,
                    }),
                ..
            },
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: c_in, y: u }),
                ..
            },
        ] = &nodes[0..4]
        && mx == xf
        && my == sf
        && c_in == p
    {
        i = 4;
        (*x, Some(*s), *u)
    } else if nodes.len() >= 10
        && let Operation::Elemwise(Elemwise::Cast { x, .. }) = &nodes[0].op
    {
        (*x, None, *x)
    } else {
        return None;
    };

    if nodes.len() < i + 10 {
        return None;
    }
    let [
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: u_in, y: uf }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sqx,
                    y: sqy,
                    op: BinaryOp::Mul,
                    z: sq,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Reduce {
                    x: r0,
                    op: ReduceOp::Sum,
                    axis: ReduceAxis::Row,
                    y: ss,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    y: inv_w,
                    ..
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: ms,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: eps,
                    y: eps_v,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: a0x,
                    y: a0y,
                    op: BinaryOp::Add,
                    z: shifted,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u0,
                    op: UnaryOp::Rsqrt,
                    y: r,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: n_raw,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: nc, y: n }),
            ..
        },
    ] = &nodes[i..i + 10]
    else {
        return None;
    };
    if *u_in != u
        || sqx != uf
        || sqy != uf
        || r0 != sq
        || l0 != ss
        || m0x != ss
        || m0y != inv_w
        || l1 != ms
        || a0x != ms
        || a0y != eps_v
        || u0 != shifted
        || m1x != uf
        || m1y != r
        || nc != n_raw
    {
        return None;
    }
    i += 10;

    let (res, gate, temperature, y) = if nodes.len() >= i + 18
        && let [
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: n_in, y: nf }),
                ..
            },
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: stream, y: rf }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Fill {
                        like: lt,
                        width: 1,
                        value: temp,
                        y: t_v,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: g,
                        y: dt,
                        op: BinaryOp::Div,
                        z: w,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        x: sb,
                        op: UnaryOp::Sigmoid,
                        y: beta,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        x: nw,
                        op: UnaryOp::Neg,
                        y: neg_w,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        x: sn,
                        op: UnaryOp::Sigmoid,
                        y: sig_neg,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Fill {
                        like: l_one,
                        width: 1,
                        value: v_one,
                        y: one,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: obx,
                        y: oby,
                        op: BinaryOp::Add,
                        z: one_plus_beta,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: a2x,
                        y: a2y,
                        op: BinaryOp::Mul,
                        z: a2_raw,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Fill {
                        like: lf,
                        width: 1,
                        value: v_floor,
                        y: floor,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: mxx,
                        y: mxy,
                        op: BinaryOp::Max,
                        z: a2,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        x: ra,
                        op: UnaryOp::Rsqrt,
                        y: rsqrt_a2,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: alx,
                        y: aly,
                        op: BinaryOp::Mul,
                        z: alpha,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: arx,
                        y: ary,
                        op: BinaryOp::Mul,
                        z: ar,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: bnx,
                        y: bny,
                        op: BinaryOp::Mul,
                        z: bn,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: sx,
                        y: sy,
                        op: BinaryOp::Add,
                        z: sum,
                    }),
                ..
            },
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: yc, y }),
                ..
            },
        ] = &nodes[i..i + 18]
        && n_in == n
        && lt == nf
        && dt == t_v
        && sb == w
        && nw == w
        && sn == neg_w
        && l_one == beta
        && *v_one == 1.0
        && obx == one
        && oby == beta
        && a2x == sig_neg
        && a2y == one_plus_beta
        && lf == a2_raw
        && (*v_floor - 1e-3).abs() < 1e-9
        && mxx == a2_raw
        && mxy == floor
        && ra == a2
        && alx == a2
        && aly == rsqrt_a2
        && arx == alpha
        && ary == rf
        && bnx == beta
        && bny == nf
        && sx == ar
        && sy == bn
        && yc == sum
    {
        i += 18;
        (Some(*stream), Some(*g), *temp, *y)
    } else {
        (None, None, 1.0, *n)
    };

    if scale.is_none() && res.is_none() {
        return None;
    }

    let next = if let Some((
        nlen,
        RmsnormMatch {
            x: nx,
            weight: NormWeight::Scale(w) | NormWeight::PlusOne(w),
            axis: NormAxis::Row,
            eps: next_eps,
            y: z,
        },
    )) = decode_rmsnorm_ops_prefix(&nodes[i..])
        && nx == y
    {
        let plus_one = matches!(
            decode_rmsnorm_ops_prefix(&nodes[i..]),
            Some((
                _,
                RmsnormMatch {
                    weight: NormWeight::PlusOne(_),
                    ..
                }
            ))
        );
        i += nlen;
        Some(NormGateNext {
            weight: w,
            eps: next_eps,
            plus_one,
            y: z,
        })
    } else {
        None
    };

    Some((
        i,
        NormGateMatch {
            x,
            scale,
            res,
            gate,
            eps: *eps,
            temperature,
            y,
            next,
        },
    ))
}

/// Decodes an exact pure-math `norm_gate` span.
#[must_use]
pub fn decode_norm_gate(nodes: &[crate::Node]) -> Option<NormGateMatch> {
    let (len, m) = decode_norm_gate_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}

/// Decoded pure-math `res_blend` (Kimi-K3 AttnRes) span.
#[derive(Debug, Clone, PartialEq)]
pub struct ResBlendMatch {
    pub prefix: ValueId,
    pub blocks: Vec<ValueId>,
    pub weight: ValueId,
    pub proj: ValueId,
    pub eps: f32,
    pub y: ValueId,
}

/// Decodes a pure-math `res_blend` prefix for any candidate count `N = blocks.len() + 1 >= 1`.
#[must_use]
pub fn decode_res_blend_prefix(nodes: &[crate::Node]) -> Option<(usize, ResBlendMatch)> {
    use crate::Operation;
    if nodes.len() < 19 {
        return None;
    }
    let Operation::Elemwise(Elemwise::Cast { x: weight, y: wf }) = nodes[0].op else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Cast { x: proj, y: pf }) = nodes[1].op else {
        return None;
    };
    let mut cand_in = Vec::new();
    let mut cand_f = Vec::new();
    let mut i = 2usize;
    while let Some(crate::Node {
        op: Operation::Elemwise(Elemwise::Cast { x, y }),
        ..
    }) = nodes.get(i)
    {
        cand_in.push(*x);
        cand_f.push(*y);
        i += 1;
    }
    let n = cand_in.len();
    if n == 0 || nodes.len() < i + 2 + 9 * n + (n - 1) + 2 * n + (n - 1) + (3 * n - 1) + 1 {
        return None;
    }
    let Operation::Elemwise(Elemwise::Fill {
        like: l_inv,
        width: 1,
        y: inv_w,
        ..
    }) = nodes[i].op
    else {
        return None;
    };
    let Operation::Elemwise(Elemwise::Fill {
        like: l_eps,
        width: 1,
        value: eps,
        y: eps_v,
    }) = nodes[i + 1].op
    else {
        return None;
    };
    if l_inv != cand_f[0] || l_eps != cand_f[0] {
        return None;
    }
    i += 2;

    let mut logits = Vec::with_capacity(n);
    for &xf in &cand_f {
        let [
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: sqx,
                        y: sqy,
                        op: BinaryOp::Mul,
                        z: sq,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Reduce {
                        x: rx,
                        op: ReduceOp::Sum,
                        axis: ReduceAxis::Row,
                        y: ss,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: msx,
                        y: msy,
                        op: BinaryOp::Mul,
                        z: ms,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: ax,
                        y: ay,
                        op: BinaryOp::Add,
                        z: shifted,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Unary {
                        x: ux,
                        op: UnaryOp::Rsqrt,
                        y: r,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: xwx,
                        y: xwy,
                        op: BinaryOp::Mul,
                        z: xw,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: xpx,
                        y: xpy,
                        op: BinaryOp::Mul,
                        z: xwp,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Reduce {
                        x: drx,
                        op: ReduceOp::Sum,
                        axis: ReduceAxis::Row,
                        y: dot,
                    }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: lx,
                        y: ly,
                        op: BinaryOp::Mul,
                        z: logit,
                    }),
                ..
            },
        ] = &nodes[i..i + 9]
        else {
            return None;
        };
        if *sqx != xf
            || *sqy != xf
            || rx != sq
            || msx != ss
            || *msy != inv_w
            || ax != ms
            || *ay != eps_v
            || ux != shifted
            || *xwx != xf
            || *xwy != wf
            || xpx != xw
            || *xpy != pf
            || drx != xwp
            || lx != dot
            || ly != r
        {
            return None;
        }
        logits.push(*logit);
        i += 9;
    }

    let mut most = logits[0];
    for &l in &logits[1..] {
        let Operation::Elemwise(Elemwise::Binary {
            x: mx,
            y: my,
            op: BinaryOp::Max,
            z,
        }) = nodes[i].op
        else {
            return None;
        };
        if mx != most || my != l {
            return None;
        }
        most = z;
        i += 1;
    }

    let mut exps = Vec::with_capacity(n);
    for &l in &logits {
        let Operation::Elemwise(Elemwise::Binary {
            x: sx,
            y: sy,
            op: BinaryOp::Sub,
            z: shifted,
        }) = nodes[i].op
        else {
            return None;
        };
        let Operation::Elemwise(Elemwise::Unary {
            x: ex,
            op: UnaryOp::Exp,
            y: e,
        }) = nodes[i + 1].op
        else {
            return None;
        };
        if sx != l || sy != most || ex != shifted {
            return None;
        }
        exps.push(e);
        i += 2;
    }

    let mut sum = exps[0];
    for &e in &exps[1..] {
        let Operation::Elemwise(Elemwise::Binary {
            x: ax,
            y: ay,
            op: BinaryOp::Add,
            z,
        }) = nodes[i].op
        else {
            return None;
        };
        if ax != sum || ay != e {
            return None;
        }
        sum = z;
        i += 1;
    }

    let mut blend: Option<ValueId> = None;
    for (&xf, &e) in cand_f.iter().zip(&exps) {
        let Operation::Elemwise(Elemwise::Binary {
            x: dx,
            y: dy,
            op: BinaryOp::Div,
            z: share,
        }) = nodes[i].op
        else {
            return None;
        };
        let Operation::Elemwise(Elemwise::Binary {
            x: tx,
            y: ty,
            op: BinaryOp::Mul,
            z: term,
        }) = nodes[i + 1].op
        else {
            return None;
        };
        if dx != e || dy != sum || tx != share || ty != xf {
            return None;
        }
        i += 2;
        blend = Some(match blend {
            None => term,
            Some(acc) => {
                let Operation::Elemwise(Elemwise::Binary {
                    x: ax,
                    y: ay,
                    op: BinaryOp::Add,
                    z,
                }) = nodes[i].op
                else {
                    return None;
                };
                if ax != acc || ay != term {
                    return None;
                }
                i += 1;
                z
            }
        });
    }

    let Operation::Elemwise(Elemwise::Cast { x: c_in, y }) = nodes.get(i)?.op else {
        return None;
    };
    if Some(c_in) != blend {
        return None;
    }
    i += 1;

    let prefix = *cand_in.last()?;
    let blocks = cand_in[..n - 1].to_vec();
    Some((
        i,
        ResBlendMatch {
            prefix,
            blocks,
            weight,
            proj,
            eps,
            y,
        },
    ))
}

/// Decodes an exact pure-math `res_blend` span.
#[must_use]
pub fn decode_res_blend(nodes: &[crate::Node]) -> Option<ResBlendMatch> {
    let (len, m) = decode_res_blend_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}

/// Decoded pure-math `rmsnorm_gated` / `rmsnorm_gated_by` span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsnormGatedMatch {
    pub x: ValueId,
    pub gate: ValueId,
    pub weight: Option<ValueId>,
    pub head_dim: u32,
    pub eps: f32,
    pub act: GateActivation,
    pub y: ValueId,
}

/// Decodes a pure-math `rmsnorm_gated` prefix (12 nodes unweighted, 13 nodes f32 weight,
/// 14 nodes cast weight).
#[must_use]
pub fn decode_rmsnorm_gated_prefix(nodes: &[crate::Node]) -> Option<(usize, RmsnormGatedMatch)> {
    use crate::Operation;
    if nodes.len() < 12 {
        return None;
    }
    let [
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sqx,
                    y: sqy,
                    op: BinaryOp::Mul,
                    z: sq,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Reduce {
                    x: rx,
                    op: ReduceOp::Sum,
                    axis: ReduceAxis::Head(head_dim),
                    y: ss,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    y: inv_d,
                    ..
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: ms,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: eps,
                    y: eps_v,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: a0x,
                    y: a0y,
                    op: BinaryOp::Add,
                    z: shifted,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u0,
                    op: UnaryOp::Rsqrt,
                    y: r,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: n0,
                }),
            ..
        },
    ] = &nodes[0..9]
    else {
        return None;
    };
    if sqx != xf
        || sqy != xf
        || rx != sq
        || l0 != ss
        || m0x != ss
        || m0y != inv_d
        || l1 != ms
        || a0x != ms
        || a0y != eps_v
        || u0 != shifted
        || m1x != xf
        || m1y != r
    {
        return None;
    }
    let mut i = 9usize;
    let (weight, n) = if let Some(crate::Node {
        op:
            Operation::Elemwise(Elemwise::Binary {
                x: wx,
                y: w,
                op: BinaryOp::Mul,
                z: scaled,
            }),
        ..
    }) = nodes.get(i)
        && wx == n0
    {
        i += 1;
        (Some(*w), *scaled)
    } else if nodes.len() >= i + 2
        && let [
            crate::Node {
                op: Operation::Elemwise(Elemwise::Cast { x: w, y: wf }),
                ..
            },
            crate::Node {
                op:
                    Operation::Elemwise(Elemwise::Binary {
                        x: wx,
                        y: wy,
                        op: BinaryOp::Mul,
                        z: scaled,
                    }),
                ..
            },
        ] = &nodes[i..i + 2]
        && wx == n0
        && wy == wf
    {
        i += 2;
        (Some(*w), *scaled)
    } else {
        (None, *n0)
    };
    if nodes.len() < i + 4 {
        return None;
    }
    let [
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: gate, y: gf }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: gx,
                    op: gop,
                    y: g,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: px,
                    y: py,
                    op: BinaryOp::Mul,
                    z: prod,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: cy, y }),
            ..
        },
    ] = &nodes[i..i + 4]
    else {
        return None;
    };
    let act = match gop {
        UnaryOp::Silu => GateActivation::Silu,
        UnaryOp::Sigmoid => GateActivation::Sigmoid,
        _ => return None,
    };
    if gx != gf || *px != n || py != g || cy != prod {
        return None;
    }
    Some((
        i + 4,
        RmsnormGatedMatch {
            x: *x,
            gate: *gate,
            weight,
            head_dim: *head_dim,
            eps: *eps,
            act,
            y: *y,
        },
    ))
}

/// Decodes an exact pure-math `rmsnorm_gated` span.
#[must_use]
pub fn decode_rmsnorm_gated(nodes: &[crate::Node]) -> Option<RmsnormGatedMatch> {
    let (len, m) = decode_rmsnorm_gated_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}

/// Decoded pure-math `sinusoid` span (`models/lib/elemwise.poem::sinusoid`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinusoidMatch {
    pub t: ValueId,
    pub dim: u32,
    pub max_period: f32,
    pub flip_sin_cos: bool,
    pub scale: f32,
    pub y: ValueId,
}

/// Decodes a 17-node pure-math `sinusoid` prefix.
#[must_use]
pub fn decode_sinusoid_prefix(nodes: &[crate::Node]) -> Option<(usize, SinusoidMatch)> {
    use crate::Operation;
    if nodes.len() < 17 {
        return None;
    }
    let [
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Iota {
                    like: t,
                    width: dim,
                    y: cols,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    value: half0,
                    y: half_f1,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: mx,
                    y: my,
                    op: BinaryOp::Mod,
                    z: idx,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: half1,
                    y: half_f2,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: gx,
                    y: gy,
                    op: BinaryOp::Ge,
                    z: upper,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l2,
                    width: 1,
                    value: max_period,
                    y: mp,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: lx,
                    op: UnaryOp::Log,
                    y: log_p,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l3,
                    width: 1,
                    y: neg_inv_half,
                    ..
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: neg_log_period,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: exp_arg,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: ex,
                    op: UnaryOp::Exp,
                    y: freq,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m2x,
                    y: m2y,
                    op: BinaryOp::Mul,
                    z: prod,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l4,
                    width: 1,
                    value: scale,
                    y: scale_v,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m3x,
                    y: m3y,
                    op: BinaryOp::Mul,
                    z: angle,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: sx,
                    op: UnaryOp::Sin,
                    y: s,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: cx,
                    op: UnaryOp::Cos,
                    y: c,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Select { cond, a, b, y }),
            ..
        },
    ] = &nodes[0..17]
    else {
        return None;
    };
    let expected_half = (*dim / 2) as f32;
    if l0 != cols
        || mx != cols
        || my != half_f1
        || l1 != cols
        || gx != cols
        || gy != half_f2
        || (*half0 - expected_half).abs() > 1e-4
        || (*half1 - expected_half).abs() > 1e-4
        || l2 != t
        || lx != mp
        || l3 != log_p
        || m0x != log_p
        || m0y != neg_inv_half
        || m1x != idx
        || m1y != neg_log_period
        || ex != exp_arg
        || m2x != freq
        || m2y != t
        || l4 != prod
        || m3x != prod
        || m3y != scale_v
        || sx != angle
        || cx != angle
        || cond != upper
    {
        return None;
    }
    let flip_sin_cos = if a == s && b == c {
        true
    } else if a == c && b == s {
        false
    } else {
        return None;
    };
    Some((
        17,
        SinusoidMatch {
            t: *t,
            dim: *dim,
            max_period: *max_period,
            flip_sin_cos,
            scale: *scale,
            y: *y,
        },
    ))
}

/// Decodes an exact pure-math `sinusoid` span.
#[must_use]
pub fn decode_sinusoid(nodes: &[crate::Node]) -> Option<SinusoidMatch> {
    let (len, m) = decode_sinusoid_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}
