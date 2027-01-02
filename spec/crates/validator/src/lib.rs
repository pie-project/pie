//! Check the rank graph against the original calls without repeating specialization.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use batch::{Argument, Batch, GraphId, Limits, Mapping};
use spec_macros::{sketch, spec};
use std::sync::Arc;
use tensor::{TensorType, parameter::Projection};
use tensor_ir::{Derivation, Graph, Value};
use topology::{Exchange, Rank, Route, Topology};

pub struct Context<'a> {
    pub id: GraphId,
    pub graph: &'a Arc<Graph>,
    pub topology: &'a Arc<Topology>,
    pub rank: Rank,
}

#[derive(Debug, Eq, PartialEq)]
pub enum Rejected {
    UnsupportedRule,
    MissingValue,
    WrongOwner,
    Effect,
    Access,
    Topology,
    Stale,
}

/// A receipt for one relation between two immutable graphs. It cannot authorize a call.
pub struct Evidence {
    id: GraphId,
    original: Arc<Graph>,
    topology: Arc<Topology>,
    rank: Rank,
    candidate: Arc<Graph>,
    assumptions: Arc<[Derivation]>,
}

impl Evidence {
    /// The same graph under a different rule can have different assumptions.
    pub fn applies(&self, cx: &Context<'_>, graph: &Arc<Graph>, proof: &Arc<[Derivation]>) -> bool {
        self.id == cx.id
            && self.rank == cx.rank
            && Arc::ptr_eq(cx.graph, &self.original)
            && Arc::ptr_eq(cx.topology, &self.topology)
            && Arc::ptr_eq(graph, &self.candidate)
            && Arc::ptr_eq(proof, &self.assumptions)
    }
}

#[spec(
    "Check the advertised options, splits, state requirements, projected coordinates, replicas and exchange obligations against the original graph. Reject missing or reordered pieces, hidden conversion and omitted rank contributions."
)]
pub fn analysis(
    cx: &Context<'_>,
    projected: &Graph,
    limits: &Limits,
    weights: &[(Value, Projection)],
    state: &[(u32, state::Requirement)],
    exchanges: &[(Route, TensorType)],
) -> Result<(), Rejected> {
    sketch!(
        "Verify the projected graph against the original. Match each state port to the advertised logical requirements. Independently verify joint bounds, split rules, read dependencies and return paths. Require whole execution for unproved cases. Check original versions, groups and destination windows including explicit fills."
    )
}

#[spec(
    "Check both graphs independently of the builder. Reconstruct each allowed rule from its original values, effects and conditions. Refuse an unknown rule, lost output or unjustified axis change.",
    "Check guards and branch coverage, state transitions, channel order, numerical rules, parameter coordinates and logical communication. No execution or native code inspection."
)]
pub fn specialization(
    cx: &Context<'_>,
    graph: Arc<Graph>,
    proof: Arc<[Derivation]>,
) -> Result<Evidence, Rejected> {
    sketch!(
        "Relate values and effects across the two graphs. Check rank projection and retain the immutable proof with all assumptions that the attempt must discharge."
    )
}

pub struct Attempt<'a> {
    pub candidate: &'a Arc<Graph>,
    pub batch: &'a Batch,
    pub exchange: &'a [Exchange],
    pub arguments: &'a [Argument],
    pub mapping: &'a Mapping,
    pub routes: &'a [(u32, Route)],
    pub weights: &'a [(Value, Projection)],
}

pub struct CheckedAttempt<'a>(Attempt<'a>, Rank);
impl CheckedAttempt<'_> {
    pub fn rank(&self) -> Rank {
        self.1
    }
    pub fn inputs(&self) -> &Attempt<'_> {
        &self.0
    }
}

#[spec(
    "Recheck every retry and hit against the caller's original authority. Trace every port and packed span back to the right call. Equal lengths do not imply equal coordinates.",
    "Check current assumptions, all state and channel grants, repeated parameter pieces, routes, membership epochs, row order and peer bounds. Keep data-dependent guards before use. Storage checks actual residence and availability later."
)]
pub fn attempt<'a>(
    cx: &Context<'_>,
    evidence: &Evidence,
    input: Attempt<'a>,
) -> Result<CheckedAttempt<'a>, Rejected> {
    if cx.id != evidence.id
        || input.batch.graph() != cx.id
        || cx.rank != evidence.rank
        || !Arc::ptr_eq(cx.graph, &evidence.original)
        || !Arc::ptr_eq(cx.topology, &evidence.topology)
        || !Arc::ptr_eq(input.candidate, &evidence.candidate)
        || input.mapping.attempt != input.batch.attempt()
    {
        return Err(Rejected::Stale);
    }
    sketch!(
        "Recheck any entire partition against the original unsliced call. Verify coverage exactly once, disjoint fragment writes to a single authorized successor version, indivisible channel effects, groups, halo, stride phase, carry, crops and settled prefix. Check selected piece and rank correspondence. Discharge the retained assumptions using the current calls, rank arguments and peer facts. Reject stale owner, version, optional-input or output correspondence before handing the attempt to the shard."
    )
}
