use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Reads, list};
use crate::value::ValueId;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Yarn {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position: u32,
    /// Whether the ramp's ends are rounded out to whole pairs, as most
    /// releases have it.
    pub truncate: bool,
}

impl Yarn {
    /// The pairs the ramp runs between, of `dim` turned dims at `theta`: up
    /// to the first a pair keeps its frequency, from the second it is
    /// divided by the factor. What every engine turns by.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn ramp(&self, dim: u32, theta: f32) -> (f32, f32) {
        let (low, high) = yarn_ramp(
            [f64::from(self.beta_fast), f64::from(self.beta_slow)],
            f64::from(self.original_max_position),
            f64::from(dim),
            f64::from(theta),
            self.truncate,
        );
        (low as f32, high as f32)
    }
}

/// The pairs, of `dim` turned dims at `theta`, that turn `turns` times (the
/// more first) over `original` positions, within the pairs there are:
/// rounded out to whole ones where the release `truncate`s them.
#[must_use]
pub fn yarn_ramp(
    turns: [f64; 2],
    original: f64,
    dim: f64,
    theta: f64,
    truncate: bool,
) -> (f64, f64) {
    let [low, high] = turns
        .map(|turns| dim * (original / (turns * core::f64::consts::TAU)).ln() / (2.0 * theta.ln()));
    let (low, high) = if truncate {
        (low.floor(), high.ceil())
    } else {
        (low, high)
    };
    let low = low.max(0.0);
    (low, high.min(dim - 1.0).max(low))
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
}

impl Elemwise {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Own, Unrowed};
        match self {
            Elemwise::Rope {
                q, k, positions, ..
            } => {
                list(sink, Own, [*q, *positions]);
                list(sink, Own, *k);
            }
            Elemwise::RelativeBucketBias { embedding, .. } => list(sink, Unrowed, [*embedding]),
            Elemwise::Binary { x, y, .. } => list(sink, Own, [*x, *y]),
            Elemwise::RopeAxes { x, positions, .. } => list(sink, Own, [*x, *positions]),
            Elemwise::Unary { x, .. } | Elemwise::Cast { x, .. } | Elemwise::Reduce { x, .. } => {
                list(sink, Own, [*x])
            }
            Elemwise::Select { cond, a, b, .. } => list(sink, Own, [*cond, *a, *b]),
            // Only how many rows there are, no row's values.
            Elemwise::Fill { like, .. } | Elemwise::Iota { like, .. } => {
                list(sink, Unrowed, [*like]);
            }
            Elemwise::Peer { x, at, .. } => list(sink, Own, [*x, *at]),
        }
    }

    /// The output, and the inputs of whose elements each of its own reads the
    /// one in its place alone (where they have its shape): every engine's
    /// kernels read it before they write there, so the output may take such
    /// an input's bytes. `None` for an op no engine is held to that of.
    pub(super) fn over(&self) -> Option<(ValueId, Vec<ValueId>)> {
        match self {
            Elemwise::Unary { x, y, .. } | Elemwise::Cast { x, y } => Some((*y, vec![*x])),
            Elemwise::Binary { x, y, z, .. } => Some((*z, vec![*x, *y])),
            _ => None,
        }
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
    Gelu {
        tanh: bool,
    },
    /// `atan(x)`, as `atanf` computes it.
    Atan,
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
    /// pairs of the first `rotary_dim` turn by which axis, pair `i` being
    /// `(i, i + rotary_dim/2)` but where `form` says otherwise.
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
    /// [`RopeForm::Interleaved`]'s adjacent pairs, each channel `k` of an
    /// axis's `block` turning at the frequency of `k mod block/2`: the angle
    /// table tiled (`repeat`), not interleaved (`repeat_interleave`), so a
    /// pair's two channels turn at two angles (V-JEPA 2's axial turn).
    InterleavedTiled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateActivation {
    Silu,
    Sigmoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MropeForm {
    /// The head's own frequencies, the axes taking turns: pair `i` turns at
    /// `theta^(-2i / rotary_dim)`, by the row where `i % 3` is 1 and `i` is
    /// under `3 s1`, by the column where it is 2 and `i` under `3 s2`, by
    /// time elsewhere (Qwen3-VL's `apply_interleaved_mrope`).
    Interleaved,
    /// Contiguous sections, the frequencies starting over in each: pair `j`
    /// of a section of `s` turns at `theta^(-j / s)` (the axial turn of
    /// Qwen2-VL's vision tower).
    Blocked,
    /// `Blocked`'s frequencies, each section a run of `2 s` columns of its
    /// own whose pair `j` is `(j, j + s)` within it, not across the head
    /// (Gemma 4's vision tower, `apply_multidimensional_rope`).
    Split,
    /// Contiguous sections at the head's own frequencies: pair `i` turns
    /// at `theta^(-2i / rotary_dim)` by the temporal position for the first
    /// `s0` pairs, the row's for the next `s1`, the column's for the next
    /// `s2` (Qwen2-VL's text `mrope_section`).
    Sections,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// gpt-oss's ramp (heads of 64 at 150000, 4096 positions) runs between the
    /// pairs its release states, not the whole ones about them: rounded, its
    /// logits stood 5e-2 off the release's.
    #[test]
    fn a_ramp_ends_where_its_release_states() {
        let yarn = |truncate| Yarn {
            factor: 32.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position: 4096,
            truncate,
        };
        let (low, high) = yarn(false).ramp(64, 150_000.0);
        assert!((low - 8.092_779).abs() < 1e-5, "{low}");
        assert!((high - 17.398_024).abs() < 1e-5, "{high}");
        assert_eq!(yarn(true).ramp(64, 150_000.0), (8.0, 18.0));
    }
}
