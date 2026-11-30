use serde::{Deserialize, Serialize};

use crate::Op;
use crate::value::ValueId;

/// A logical communicator: the channel a collective synchronises over,
/// shared by `poem-ir`, `comm`, `engine`, and `shard`.
///
/// The number names a channel; it carries no meaning for compiler rules.
/// Rules that depend on what a collective does ask the variant
/// ([`Collective::is_tp_reduce`], [`Collective::is_expert_exchange`], [`Collective::is_p2p`]),
/// never the id.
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
        #[serde(default)]
        comm: CommId,
    },
    AllGather {
        #[input]
        x: ValueId,
        #[output]
        y: ValueId,
        #[serde(default)]
        comm: CommId,
    },
    ReduceScatter {
        #[input]
        x: ValueId,
        #[output]
        y: ValueId,
        #[serde(default)]
        comm: CommId,
    },
    /// Point-to-point activation / side-output send across pipeline stages or
    /// peers on `comm` (DCE liveness root; inherits the producing value's `Guard`).
    Send {
        #[input]
        x: ValueId,
        #[serde(default)]
        comm: CommId,
        dst_stage: u32,
        #[serde(default)]
        tag: u32,
    },
    /// Point-to-point activation / side-output receive from an upstream pipeline
    /// stage or peer on `comm` (inherits the matching `Send`'s `Guard`).
    Recv {
        #[serde(default)]
        comm: CommId,
        src_stage: u32,
        #[serde(default)]
        tag: u32,
        #[output]
        y: ValueId,
    },
    /// A rank's tokens sent to the ranks that hold their routed experts,
    /// across an expert-parallel group of `ep` ranks: each token once to
    /// each rank holding one of its `top_k` routes. `routes` are logical
    /// experts (of `experts`); the engine attaches the placement of MoE layer
    /// `layer` (logical expert → physical slots, `slots` on each rank, a
    /// replica picked per route as a pure function of the source rank, token,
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
        #[serde(default)]
        comm: CommId,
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
        #[serde(default)]
        comm: CommId,
        #[output]
        routed: ValueId,
    },
}

impl Collective {
    /// A tensor-parallel reduction over one stage's ranks: `AllReduce`,
    /// `AllGather` or `ReduceScatter`. Every variant is listed, so a new one
    /// (such as pipeline `Send`/`Recv`) is classified on purpose.
    #[must_use]
    pub const fn is_tp_reduce(&self) -> bool {
        match self {
            Collective::AllReduce { .. }
            | Collective::AllGather { .. }
            | Collective::ReduceScatter { .. } => true,
            Collective::Dispatch { .. }
            | Collective::Combine { .. }
            | Collective::Send { .. }
            | Collective::Recv { .. } => false,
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
            | Collective::ReduceScatter { .. }
            | Collective::Send { .. }
            | Collective::Recv { .. } => false,
        }
    }

    /// Returns the logical [`CommId`] carrying this collective or P2P operation.
    #[must_use]
    pub const fn comm(&self) -> CommId {
        match *self {
            Collective::AllReduce { comm, .. }
            | Collective::AllGather { comm, .. }
            | Collective::ReduceScatter { comm, .. }
            | Collective::Send { comm, .. }
            | Collective::Recv { comm, .. }
            | Collective::Dispatch { comm, .. }
            | Collective::Combine { comm, .. } => comm,
        }
    }

    /// True for point-to-point pipeline/peer transfers (`Send` / `Recv`).
    #[must_use]
    pub const fn is_p2p(&self) -> bool {
        matches!(self, Collective::Send { .. } | Collective::Recv { .. })
    }

    /// True if DCE must retain this node as a side-effectful liveness root.
    #[must_use]
    pub const fn is_liveness_root(&self) -> bool {
        matches!(self, Collective::Send { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_variant() -> Vec<Collective> {
        let v = ValueId(0);
        vec![
            Collective::AllReduce {
                buf: v,
                buf_out: v,
                comm: CommId::DEFAULT_TP,
            },
            Collective::AllGather {
                x: v,
                y: v,
                comm: CommId::DEFAULT_TP,
            },
            Collective::ReduceScatter {
                x: v,
                y: v,
                comm: CommId::DEFAULT_TP,
            },
            Collective::Send {
                x: v,
                comm: CommId(100),
                dst_stage: 1,
                tag: 0,
            },
            Collective::Recv {
                comm: CommId(100),
                src_stage: 0,
                tag: 0,
                y: v,
            },
            Collective::Dispatch {
                x: v,
                routes: v,
                weights: None,
                ep: 2,
                experts: 8,
                slots: 4,
                top_k: 2,
                layer: 0,
                comm: CommId(1),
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
                comm: CommId(1),
                routed: v,
            },
        ]
    }

    #[test]
    fn every_collective_variant_classification_is_disjoint() {
        for c in every_variant() {
            let (tp, ep, p2p) = (c.is_tp_reduce(), c.is_expert_exchange(), c.is_p2p());
            assert_eq!(u8::from(tp) + u8::from(ep) + u8::from(p2p), 1, "{c:?}");
        }
    }

    #[test]
    fn comm_ids_are_plain_channel_numbers() {
        assert_eq!(CommId::default(), CommId::DEFAULT_TP);
        assert_eq!(CommId::DEFAULT_TP, CommId(0));
        assert!(CommId(1) < CommId(100));
    }
}
