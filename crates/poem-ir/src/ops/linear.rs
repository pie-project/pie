use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Reads, list};
use crate::value::ValueId;

/// The precision a product quantizes its bf16 activations to before reading
/// a weight's codes: a property of the weight's deployment (`nvfp4a4`,
/// `mxfp4a8`); activations stay bf16 between products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActQuant {
    /// NVFP4: e2m1 under an e4m3 scale a 16, the scales under the static
    /// global `1 / input_scale` the weight's `.input_scales` plane holds (one
    /// an expert, or one for a projection).
    Nvfp4,
    /// e4m3 under a scale a `gran` (1x128 blocks, or 32). The engine picks
    /// the scale's form: ue8m0 (`2^ceil(log2(amax / 448))`, DeepSeek's) or
    /// f32 (`amax / 448`, transformers' and vLLM's against f32 weight
    /// factors), whichever its matrix cores take.
    E4m3 { gran: u32 },
}

impl ActQuant {
    /// The K one scale covers.
    #[must_use]
    pub const fn gran(self) -> u32 {
        match self {
            Self::Nvfp4 => 16,
            Self::E4m3 { gran } => gran,
        }
    }

    /// Whether the scales sit under a static global the weight states.
    #[must_use]
    pub const fn global(self) -> bool {
        matches!(self, Self::Nvfp4)
    }
}

/// How a [`Linear::MoeRoute`] scores and weighs its experts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RouteScore {
    /// Softmax over the experts (times `scale`, a per-expert gain, where given).
    Softmax,
    /// Sigmoid scores, the top-k's weights renormalized where stated, then
    /// times `scaling`.
    Sigmoid { renormalize: bool, scaling: f32 },
    /// Sigmoid scores, with `sink` slots past the `top_k` routed ones (its
    /// routes and weights are `top_k + sink` wide).
    SigmoidSink { sink: u32, scaling: f32 },
    /// `sqrt(softplus(x))` scores (DeepSeek-V4).
    SqrtSoftplus { renormalize: bool, scaling: f32 },
    /// The routes a biased pick predicts; its weights are not read.
    Predict,
    /// Experts looked up by token id in `table` (`vocab` rows), weighted by
    /// their scores of `logits`.
    Hash {
        vocab: u32,
        renormalize: bool,
        scaling: f32,
    },
}

/// A route's pick limited to its best groups of experts: the experts split
/// in `count` equal groups, each scored by the sum of its two best biased
/// scores, and the top-k drawn only from the `kept` best groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteGroups {
    pub count: u32,
    pub kept: u32,
}

/// The gate's activation a [`Linear::Glu`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GluAct {
    /// `silu(gate) · up`.
    Swiglu,
    /// GPT-OSS's: `gate · sigmoid(alpha · gate) · (up + 1)`.
    SwigluAlpha { alpha: f32 },
    /// `gelu_tanh(gate) · up`.
    GegluTanh,
    /// `situ_beta(gate) · up`, `up` capped at `up_cap` where stated.
    Situ { beta: f32, up_cap: Option<f32> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "linear")]
pub enum Linear {
    /// `act · wᵀ`. `quant` states the precision `act` is quantized to
    /// before it meets `w`'s codes (under `input_scales`, the weight's static
    /// global, when the format has one; `scales` the weight's block scales
    /// when they are a plane of their own beside raw codes, `fp8b128`), else
    /// the product runs at the activations' own precision. `logits` marks the
    /// vocabulary's head, which backends tile and gather as its own product.
    Matmul {
        #[input]
        act: ValueId,
        #[input]
        w: ValueId,
        #[input(F32)]
        input_scales: Option<ValueId>,
        #[input]
        scales: Option<ValueId>,
        quant: Option<ActQuant>,
        logits: bool,
        #[output]
        y: ValueId,
    },
    RelBias {
        #[input]
        x: ValueId,
        #[input]
        w: ValueId,
        heads: u32,
        d_rel: u32,
        extent: u32,
        #[output(F32)]
        y: ValueId,
    },
    /// A token's `top_k` of `experts`: each expert's score of `logits`
    /// (`bias` added before the pick where given, `scale` the per-expert gain
    /// or post-scale, `hint` an earlier pick to keep, `groups` the groups the
    /// pick is limited to), the picked experts in `routes` and their weights;
    /// a hashed route reads its experts from `table` at the token's id
    /// instead.
    MoeRoute {
        #[input(I32)]
        ids: Option<ValueId>,
        #[input]
        table: Option<ValueId>,
        #[input]
        logits: ValueId,
        #[input]
        bias: Option<ValueId>,
        #[input]
        scale: Option<ValueId>,
        #[input]
        hint: Option<ValueId>,
        experts: u32,
        top_k: u32,
        score: RouteScore,
        groups: Option<RouteGroups>,
        #[output(I32)]
        routes: ValueId,
        #[output(F32)]
        weights: ValueId,
    },
    /// What [`Linear::MatmulGrouped`] reads its planes by: for every row,
    /// each of `groups` groups its own number.
    GroupRoutes {
        groups: u32,
        #[output(I32)]
        routes: ValueId,
    },
    /// A block-diagonal product (DeepSeek-V4's `DeepseekV4GroupedLinear`):
    /// `x` and the rows of `w` fall into `groups` equal runs, and run `g` of
    /// `y` is run `g` of `w`'s rows times run `g` of `x`.
    MatmulGrouped {
        #[input]
        x: ValueId,
        #[input]
        w: ValueId,
        #[input(I32)]
        routes: ValueId,
        groups: u32,
        #[output]
        y: ValueId,
    },
    /// Each routed row of `x` times its expert's plane of `bank` (`bias`
    /// added where given): a plain bank, or a `quantized` one (codes and
    /// their planes), whose routes are quantized as `quant` states first
    /// where it does, each under its expert's `input_scales` when the format
    /// has a static global.
    IndexedMatmul {
        #[input]
        x: ValueId,
        #[input]
        bank: ValueId,
        #[input]
        bias: Option<ValueId>,
        #[input(I32)]
        routes: ValueId,
        #[input(F32)]
        input_scales: Option<ValueId>,
        quantized: bool,
        quant: Option<ActQuant>,
        #[output]
        y: ValueId,
    },
    /// Each token's routed rows summed in f32, each times its f32 `weights`
    /// where given (else already weighted), plus its `shared` row where
    /// given, rounded once.
    WeightedSum {
        #[input]
        routed: ValueId,
        #[input(F32)]
        weights: Option<ValueId>,
        #[input]
        shared: Option<ValueId>,
        #[output]
        y: ValueId,
    },
    /// Batched head-wise contraction (`ops.einsum` with non-empty batch axis `B`):
    /// `y[t, h, n] = sum_k act[t, h, k] * w[h, n, k]` (`w_transposed = true`) or
    /// `sum_k act[t, h, k] * w[h, k, n]` (`w_transposed = false`). Shards via `Rule::Heads`.
    BatchedMatmul {
        #[input]
        act: ValueId,
        #[input]
        w: ValueId,
        heads: u32,
        k: u32,
        n: u32,
        w_transposed: bool,
        #[output]
        y: ValueId,
    },
    /// A contraction over the head axis (`ops.einsum`'s `mhd,nh->mnd` and
    /// `mhd,hn->mnd`): `y[t, n, d] = sum_h w[n, h] * act[t, h, d]` (`w`
    /// stored `[n, h]`, `w_transposed = true`) or `w` stored `[h, n]`
    /// (`w_transposed = false`), accumulated in f32. Each output row reads
    /// every head, so no rank holds a share of it: it runs whole.
    MixHeads {
        #[input]
        act: ValueId,
        #[input]
        w: ValueId,
        heads: u32,
        n: u32,
        d: u32,
        w_transposed: bool,
        #[output]
        y: ValueId,
    },
}

impl Linear {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Own, Unrowed, Whole};
        match self {
            Linear::Matmul {
                act,
                w,
                input_scales,
                scales,
                ..
            } => {
                list(sink, Own, [*act]);
                list(sink, Unrowed, [*w]);
                list(sink, Unrowed, input_scales.iter().chain(scales).copied());
            }
            Linear::RelBias { x, w, .. } => {
                list(sink, Own, [*x]);
                list(sink, Unrowed, [*w]);
            }
            Linear::MoeRoute {
                ids,
                table,
                logits,
                bias,
                scale,
                hint,
                ..
            } => {
                list(sink, Own, [*logits]);
                list(sink, Own, ids.iter().chain(hint).copied());
                list(
                    sink,
                    Unrowed,
                    [table, bias, scale].into_iter().copied().flatten(),
                );
            }
            Linear::GroupRoutes { .. } => {}
            Linear::MatmulGrouped { x, w, routes, .. } => {
                list(sink, Own, [*x, *routes]);
                list(sink, Unrowed, [*w]);
            }
            // A routed row stands under its token's, or is folded into it, by
            // a number of routes the op does not state.
            Linear::IndexedMatmul {
                x,
                bank,
                bias,
                routes,
                input_scales,
                ..
            } => {
                list(sink, Whole, [*x, *routes]);
                list(sink, Unrowed, [*bank]);
                list(sink, Unrowed, bias.iter().chain(input_scales).copied());
            }
            Linear::WeightedSum {
                routed,
                weights,
                shared,
                ..
            } => {
                list(sink, Whole, [*routed]);
                list(sink, Own, weights.iter().chain(shared).copied());
            }
            Linear::BatchedMatmul { act, w, .. } | Linear::MixHeads { act, w, .. } => {
                list(sink, Own, [*act]);
                list(sink, Unrowed, [*w]);
            }
        }
    }
}
