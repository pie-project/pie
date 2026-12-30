use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Reads, list};
use crate::value::ValueId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "sampling")]
pub enum Sampling {
    /// Each row's argmax over the columns of each of `xs`, a column of `y` an
    /// `x`; of equals, the first.
    Argmax {
        #[input]
        xs: Vec<ValueId>,
        #[output]
        y: ValueId,
    },
    /// Each row's `k` largest values and their columns, the largest first and
    /// of equals the first.
    TopK {
        #[input]
        x: ValueId,
        k: u32,
        #[output(F32)]
        values: ValueId,
        #[output(I32)]
        indices: ValueId,
    },
    /// DSpark's Markov head over a drafted block's readouts: the one at depth
    /// `i` (its position past `ends - block + 1`, `ends` its lane's last key)
    /// adds the bias `head . embed[t]` of the token `t` picked at depth `i - 1`
    /// (at depth 0, its own in `tokens`) and picks the argmax. `biased` holds
    /// the biased logits.
    MarkovWalk {
        #[input]
        logits: ValueId,
        #[input(I32)]
        tokens: ValueId,
        #[input(I32)]
        positions: ValueId,
        #[input(I32)]
        ends: ValueId,
        #[input]
        embed: ValueId,
        #[input]
        head: ValueId,
        /// The most readouts a lane's run holds (the drafted block's rows).
        block: u32,
        #[output]
        biased: ValueId,
        /// Each readout's pick, its biased row's argmax.
        #[output(I32)]
        picks: ValueId,
    },
    /// DFlash2's `CandidateSelector`, greedy: a drafted block's readouts in
    /// order, each picking of its candidates `cand` the one whose `unary`
    /// score plus `(pred[t] * hp) . succ[c]` is greatest (`pred[t] . succ[c]`
    /// without `hp`), `t` the token picked before it, the block's own first of
    /// `tokens` at the walk's start. The walk starts at the block's readout
    /// `first`; those before it pick nothing (-1).
    SelectorWalk {
        #[input(I32)]
        cand: ValueId,
        #[input(F32)]
        unary: ValueId,
        #[input]
        hp: Option<ValueId>,
        #[input]
        tokens: ValueId,
        #[input]
        pred: ValueId,
        #[input]
        succ: ValueId,
        first: u32,
        #[output(I32)]
        picks: ValueId,
    },
}

impl Sampling {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Own, Unrowed, Whole};
        match self {
            Sampling::Argmax { xs, .. } => list(sink, Own, xs.iter().copied()),
            Sampling::TopK { x, .. } => list(sink, Own, [*x]),
            // A row's pick hangs on the pick before it, which no state keeps.
            Sampling::MarkovWalk {
                logits,
                tokens,
                positions,
                ends,
                embed,
                head,
                ..
            } => {
                list(sink, Whole, [*logits, *tokens, *positions, *ends]);
                list(sink, Unrowed, [*embed, *head]);
            }
            Sampling::SelectorWalk {
                cand,
                unary,
                hp,
                tokens,
                pred,
                succ,
                ..
            } => {
                list(sink, Whole, [*cand, *unary, *tokens]);
                list(sink, Whole, *hp);
                list(sink, Unrowed, [*pred, *succ]);
            }
        }
    }
}
