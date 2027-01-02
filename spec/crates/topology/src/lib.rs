//! Ranks, pipeline stages, and communication groups.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Rank(pub u32);

pub struct Stage {
    pub layers: std::ops::Range<u32>,
    pub ranks: Vec<Rank>,
}

pub enum GroupKind {
    Tensor,
    Pipeline,
    Expert,
}
pub struct Group {
    pub id: u32,
    pub kind: GroupKind,
    pub participants: Vec<Rank>,
}
pub struct Topology {
    pub stages: Vec<Stage>,
    pub groups: Vec<Group>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    pub rank: Rank,
    pub local_rows: u64,
    pub incoming_bound: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub epoch: u64,
    pub group: u32,
    pub order: u64,
    pub peers: Vec<Peer>,
}

#[spec("Group membership follows the topology even when a participant has no local requests.")]
#[ensures("Reject missing, duplicate or foreign ranks and an obsolete group epoch.")]
pub fn participants(topology: &Topology, exchange: &Exchange, epoch: u64) -> Option<Vec<Rank>> {
    sketch!("Compare the full roster and return ranks in the declared exchange order.")
}

/// Static route shared by independently compiled ranks. Actual counts and
/// membership epoch belong to an Exchange for one attempt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Route {
    pub group: u32,
    pub order: u64,
    pub endpoints: Endpoints,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Endpoints {
    Pair { from: Rank, to: Rank },
    Group,
}
