use serde::{Deserialize, Serialize};

use crate::Op;
use crate::operands::{Part, Slot};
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

/// The norm a [`Elemwise::NormGate`] also lands over its output: `y =
/// rmsnorm(out) * weight` (`1 + weight` where `plus_one`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormNext {
    pub weight: ValueId,
    pub eps: f32,
    pub plus_one: bool,
    pub y: ValueId,
}

/// What an [`Elemwise::Rmsnorm`] scales its normed rows by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NormWeight {
    /// Unscaled.
    None,
    /// `* weight`.
    Scale(ValueId),
    /// `* (1 + weight)`.
    PlusOne(ValueId),
}

impl Slot for NormWeight {
    fn each(&self, f: &mut dyn FnMut(ValueId)) {
        match self {
            NormWeight::None => {}
            NormWeight::Scale(w) | NormWeight::PlusOne(w) => f(*w),
        }
    }
}

/// The runs of a row an [`Elemwise::Rmsnorm`] norms on their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormAxis {
    /// The whole row.
    Row,
    /// Each `head_dim`-wide head, one weight of that width shared by all.
    Head(u32),
    /// Each `group`-wide run, the weight as wide as the row.
    Group(u32),
}

impl Part for NormNext {
    fn inputs(&self, sink: &mut Vec<ValueId>) {
        sink.push(self.weight);
    }
    fn outputs(&self, sink: &mut Vec<ValueId>) {
        sink.push(self.y);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "elemwise")]
pub enum Elemwise {
    /// `x / rms(x)` over each `axis` run, times `weight`.
    Rmsnorm {
        #[input]
        x: ValueId,
        #[input]
        weight: NormWeight,
        axis: NormAxis,
        eps: f32,
        #[output]
        y: ValueId,
    },
    /// Each row's sum of squares, f32, one a row: a rank's term of the sum a
    /// row norm takes over a row the ranks split.
    SumSquares {
        #[input]
        x: ValueId,
        #[output(F32)]
        ss: ValueId,
    },
    /// `x / sqrt(ss / width + eps)`, times `weight`: a row norm whose sum
    /// of squares `ss` (f32, one a row) is stated, over a row `width` wide
    /// whole of which `x` is a share.
    RmsnormBy {
        #[input]
        x: ValueId,
        #[input(F32)]
        ss: ValueId,
        #[input]
        weight: NormWeight,
        width: u32,
        eps: f32,
        #[output]
        y: ValueId,
    },
    /// Muse Spark's post-norm and residual gate: `u = x * scale` rounded
    /// (`x` where no scale), `n = rmsnorm(u)` unscaled and rounded, and with
    /// a residual `y = alpha * res + beta * n`, `beta = sigmoid(w)` and
    /// `alpha = sqrt(max(sigmoid(-w) * (1 + beta), 1e-3))` of the gate's
    /// `w = gate / temperature` a column (f32); else `y = n`.
    NormGate {
        #[input]
        x: ValueId,
        #[input]
        scale: Option<ValueId>,
        #[input]
        res: Option<ValueId>,
        #[input]
        gate: Option<ValueId>,
        eps: f32,
        temperature: f32,
        #[output]
        y: ValueId,
        #[part]
        next: Option<NormNext>,
    },
    /// `(x - mean) / std` over the row, times `weight` plus `bias` where
    /// given.
    Layernorm {
        #[input]
        x: ValueId,
        #[input]
        weight: Option<ValueId>,
        #[input]
        bias: Option<ValueId>,
        eps: f32,
        #[output]
        y: ValueId,
    },
    RmsnormGated {
        #[input]
        x: ValueId,
        #[input]
        gate: ValueId,
        #[input]
        weight: Option<ValueId>,
        head_dim: u32,
        eps: f32,
        act: GateActivation,
        #[output]
        y: ValueId,
    },
    RmsnormGatedBy {
        #[input]
        x: ValueId,
        #[input]
        gate: ValueId,
        #[input]
        weight: ValueId,
        heads: u32,
        eps: f32,
        #[output]
        y: ValueId,
    },
    /// `act(x · k)`, in place: `k` the f32 `scale`, the first element of the
    /// device scalar `s`, or 1.
    Act {
        #[input]
        s: Option<ValueId>,
        #[input]
        x: ValueId,
        act: ActFn,
        scale: Option<f32>,
        #[output(alias = x)]
        x_out: ValueId,
    },
    ResBlend {
        #[input]
        prefix: ValueId,
        #[input]
        blocks: Vec<ValueId>,
        #[input]
        weight: ValueId,
        #[input]
        proj: ValueId,
        eps: f32,
        #[output]
        y: ValueId,
    },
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
    Sinusoid {
        #[input(F32)]
        t: ValueId,
        dim: u32,
        max_period: f32,
        flip_sin_cos: bool,
        scale: f32,
        #[output(F32)]
        y: ValueId,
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
            op: crate::Operation::Elemwise(Elemwise::Cast { x: c_in, y: out_out }),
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
            BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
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

/// The function an [`Elemwise::Act`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActFn {
    Identity,
    Silu,
    Gelu { tanh: bool },
    Tanh,
    Sqrt,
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
