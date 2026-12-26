use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Reads, list};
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

impl Collective {
    /// What a row of the output reads of each input, of every rank's: the
    /// ranks share out columns and hold the same rows, so what cuts one
    /// rank's rows cuts them all alike.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Own, Whole};
        match self {
            Collective::AllReduce { buf: x, .. }
            | Collective::AllGather { x, .. }
            | Collective::ReduceScatter { x, .. }
            | Collective::Send { x, .. } => list(sink, Own, [*x]),
            Collective::Recv { .. } => {}
            // Rows go to the ranks their routes name.
            Collective::Dispatch {
                x, routes, weights, ..
            } => {
                list(sink, Whole, [*x, *routes]);
                list(sink, Whole, *weights);
            }
            Collective::Combine {
                y, origin, local, ..
            } => list(sink, Whole, [*y, *origin, *local]),
        }
    }
}
