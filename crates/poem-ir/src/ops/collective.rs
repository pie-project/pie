use serde::{Deserialize, Serialize};

use crate::Op;
use crate::value::ValueId;

/// A logical communicator: the channel a collective synchronises over,
/// shared by `poem-ir`, `comm`, the engines and `shard`.
///
/// The number names a channel; it carries no meaning for compiler rules.
/// Rules that depend on what a collective does ask the variant
/// ([`Collective::is_tp_reduce`], [`Collective::is_expert_exchange`]), never
/// the id.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct CommId(pub u32);

impl CommId {
    /// The default intra-stage tensor-parallel communicator.
    pub const DEFAULT_TP: CommId = CommId(0);
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "collective")]
pub enum Collective {
    AllReduce {
        #[input]
        buf: ValueId,
        #[output(alias = buf)]
        buf_out: ValueId,
    },
    AllGather {
        #[input]
        x: ValueId,
        #[output]
        y: ValueId,
    },
    ReduceScatter {
        #[input]
        x: ValueId,
        #[output]
        y: ValueId,
    },
    /// A rank's tokens sent to the ranks that hold their routed experts,
    /// across an expert-parallel group of `ep` ranks: each token once to
    /// each rank holding one of its `top_k` routes. `routes` are logical
    /// experts (of `experts`); the engine attaches the placement of MoE layer
    /// `layer` (logical expert → physical slots, `slots` on each rank, a
    /// replica picked per route as a pure function of the source rank, token
    /// and route) from its expert tier. This rank receives `rows`
    /// (`ep · tokens` rows, ordered by source rank and token, padding past
    /// the received ones), and in `local` the local slot each of a row's
    /// `top_k` routes takes here, -1 for a route another rank serves and on
    /// padding; `row_weights` carries `weights` in the same layout, where
    /// the experts read them. `origin` is each row's source rank times
    /// `tokens` plus its token, -1 on padding; `counts` the routes each local
    /// slot received (`slots` rows), the expert tier's load. Only the
    /// number of live received rows varies at run time.
    Dispatch {
        #[input]
        x: ValueId,
        #[input(I32)]
        routes: ValueId,
        #[input(F32)]
        weights: Option<ValueId>,
        ep: u32,
        experts: u32,
        slots: u32,
        top_k: u32,
        layer: u32,
        #[output]
        rows: ValueId,
        #[output(I32)]
        local: ValueId,
        #[output(F32)]
        row_weights: Option<ValueId>,
        #[output(I32)]
        origin: ValueId,
        #[output(I32)]
        counts: ValueId,
    },
    /// The expert outputs `y` (`top_k` rows per received row, a route's row
    /// read only where its `local` is a slot and its `origin` a token) sent
    /// back to the ranks they came from: `routed` holds each of this rank's
    /// tokens' `top_k` rows in its routes' order, unweighted, as a routed
    /// select over every expert on one rank returns them.
    Combine {
        #[input]
        y: ValueId,
        #[input(I32)]
        origin: ValueId,
        #[input(I32)]
        local: ValueId,
        ep: u32,
        top_k: u32,
        #[output]
        routed: ValueId,
    },
}

impl Collective {
    /// A tensor-parallel reduction over one stage's ranks: `AllReduce`,
    /// `AllGather` or `ReduceScatter`. Every variant is listed, so a new one
    /// (a pipeline `Send`/`Recv`, say) is classified on purpose.
    #[must_use]
    pub const fn is_tp_reduce(&self) -> bool {
        match self {
            Collective::AllReduce { .. }
            | Collective::AllGather { .. }
            | Collective::ReduceScatter { .. } => true,
            Collective::Dispatch { .. } | Collective::Combine { .. } => false,
        }
    }

    /// An expert-parallel token exchange: `Dispatch` or `Combine`. EP ranks
    /// run independent batches, so these never sit under a batch-class guard.
    #[must_use]
    pub const fn is_expert_exchange(&self) -> bool {
        match self {
            Collective::Dispatch { .. } | Collective::Combine { .. } => true,
            Collective::AllReduce { .. }
            | Collective::AllGather { .. }
            | Collective::ReduceScatter { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_variant() -> Vec<Collective> {
        let v = ValueId(0);
        vec![
            Collective::AllReduce { buf: v, buf_out: v },
            Collective::AllGather { x: v, y: v },
            Collective::ReduceScatter { x: v, y: v },
            Collective::Dispatch {
                x: v,
                routes: v,
                weights: None,
                ep: 2,
                experts: 8,
                slots: 4,
                top_k: 2,
                layer: 0,
                rows: v,
                local: v,
                row_weights: None,
                origin: v,
                counts: v,
            },
            Collective::Combine {
                y: v,
                origin: v,
                local: v,
                ep: 2,
                top_k: 2,
                routed: v,
            },
        ]
    }

    #[test]
    fn every_collective_is_a_tp_reduce_or_an_expert_exchange_never_both() {
        for c in every_variant() {
            let (tp, ep) = (c.is_tp_reduce(), c.is_expert_exchange());
            assert!(tp != ep, "{c:?}: tp_reduce={tp} expert_exchange={ep}");
            let want_ep = matches!(c, Collective::Dispatch { .. } | Collective::Combine { .. });
            assert_eq!(ep, want_ep, "{c:?}");
        }
    }

    #[test]
    fn comm_ids_are_plain_channel_numbers() {
        assert_eq!(CommId::default(), CommId::DEFAULT_TP);
        assert_eq!(CommId::DEFAULT_TP, CommId(0));
        assert!(CommId(1) < CommId(100));
    }
}
