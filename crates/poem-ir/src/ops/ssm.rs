use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Reads, list};
use crate::value::ValueId;

/// Epilogue applied to a [`Ssm::CausalConv1d`] output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ConvOut {
    /// SiLU activation (`x * sigmoid(x)`), standard for GDN / Mamba-2 / KDA.
    #[default]
    Silu,
    /// The conv with its input added back, `conv(x) + x` (Inkling's short
    /// conv).
    Residual,
    /// The conv alone, `conv(x)` (LFM3's short conv). Its input taken off
    /// [`Self::Residual`]'s sum instead leaves that sum's rounding, which is
    /// large beside a conv much smaller than its input.
    Plain,
}

/// A gated delta rule's updates a row, where its op states none.
const fn one_update() -> u32 {
    1
}

/// Recurrent sequence mixers: each reads and advances a per-request state
/// held in a cache, cleared where the sequence starts and landed at the
/// cache's dtype when a fire ends. Single-token vs. multi-token chunked execution is selected
/// by backend `.piepack` `RegimeSplit` (`lane.tokens == 1` vs. `> 1`) or
/// dynamic window dispatch, never by duplicate `*Chunked` IR ops (Poem v3.5 N4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "ssm")]
pub enum Ssm {
    /// A depthwise causal conv over `conv_width` rows `dilation` apart, the
    /// last the row's own (the state holds the earlier ones), followed by
    /// `epilogue` (SiLU by default). `weight` is `[channels, conv_width]`.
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
    /// A conv over a drafted block, each row's taps its own (DFlash2's
    /// `GroupedDynamicCausalConv`). A row's output, a channel, is the sum
    /// over `taps` rows back from its own, nothing before the block's first,
    /// of `(base + coeff) x`: `base` a tap a channel, `coeff` a tap for each
    /// run of `group` channels. Both hold two such kernels one behind the
    /// other, before a sublayer and after it: `side`, 0 or 1, says which.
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
    /// The gated delta rule over the convolved rows `qkv` (`q`, `k`, then
    /// `v`), each head's state decayed by `exp(g)` and updated by
    /// `beta (v - S k) kᵀ` from `gates` (`[g | beta]`, f32), its `q` and `k`
    /// L2-normed (over `sqrt(sum of squares + 1e-6)`, as Qwen3-Next's
    /// `l2norm`) and `q` scaled by `1 / sqrt(k_dim)`. A key head serves a
    /// run of `v_heads / k_heads` value heads, a state each. `y` is what `q`
    /// reads. `state` is kept in f32: many heads forget less than bf16 can
    /// tell a row, so a rounding a fire adds up with the sequence's length.
    /// With `householder > 1` (Gated DeltaProduct) a row brings that many `k`, `v` and `beta` a
    /// head (`k` is `k_heads * householder * k_dim` wide, `v` and `beta`
    /// likewise, each head's run of them together): the row's decay
    /// applies once, then its updates in order, and `q` reads the state
    /// after the last.
    GatedDelta {
        #[input]
        qkv: ValueId,
        #[input]
        gates: ValueId,
        #[input(CACHE)]
        state: ValueId,
        k_heads: u32,
        v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        #[serde(default = "one_update")]
        householder: u32,
        #[output]
        y: ValueId,
    },
    /// Kimi delta attention over the convolved rows `mixed` (`q`, `k`, then
    /// `v`, each `heads * head_dim` wide): [`Ssm::GatedDelta`]'s rule at one
    /// update a row, its `beta` the sigmoid of `b`, `norm_eps` the floor of
    /// its L2 norms, and its decay a key column's own. With `z = f + dt_bias`
    /// and `r = exp(a_log)` the head's rate, the decay is
    /// `exp(gate_floor * sigmoid(r z))`, or `exp(-r softplus(z))` where
    /// `gate_floor` is 0 (Kimi Linear's rule, and its bounded gate).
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
    /// `groups` of `B`, then of `C`, each `state_dim` wide, a group serving
    /// a run of `heads / groups` heads): per head, `dt =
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

impl Ssm {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Carried, Unrowed, Whole};
        match self {
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                coeff,
                ..
            } => {
                list(sink, Carried, [*x]);
                list(sink, Carried, *coeff);
                list(sink, Unrowed, [*weight, *state]);
                list(sink, Unrowed, *bias);
            }
            Ssm::DynConv { x, coeff, base, .. } => {
                list(sink, Whole, [*x, *coeff]);
                list(sink, Unrowed, [*base]);
            }
            Ssm::GatedDelta {
                qkv, gates, state, ..
            } => {
                list(sink, Carried, [*qkv, *gates]);
                list(sink, Unrowed, [*state]);
            }
            Ssm::Kda {
                mixed,
                f,
                b,
                dt_bias,
                a_log,
                state,
                ..
            } => {
                list(sink, Carried, [*mixed, *f, *b]);
                list(sink, Unrowed, [*dt_bias, *a_log, *state]);
            }
            Ssm::Mamba2 {
                xbc,
                dt,
                z,
                a_log,
                dt_bias,
                d,
                norm,
                state,
                ..
            } => {
                list(sink, Carried, [*xbc, *dt, *z]);
                list(sink, Unrowed, [*a_log, *dt_bias, *d, *norm, *state]);
            }
        }
    }
}
