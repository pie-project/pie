//! Specialize one graph for the calls the runtime selected and the logical rank.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use crate::Error;
use batch::{Argument, Batch, GraphId, Limits, Mapping};
use spec_macros::{sketch, spec};
use std::sync::Arc;
use tensor::{TensorType, parameter::Projection};
use tensor_ir::{Derivation, Graph, Value};
use topology::{Exchange, Rank, Route, Topology};

pub struct Context {
    pub graph_id: GraphId,
    pub graph: Arc<Graph>,
    pub topology: Arc<Topology>,
    pub rank: Rank,
}

pub struct Analysis {
    pub graph: Arc<Graph>,
    pub limits: Limits,
    pub weights: Vec<(Value, Projection)>,
    pub state: Vec<(u32, state::Requirement)>,
    pub exchanges: Vec<(Route, TensorType)>,
}

pub struct Loaded {
    context: Context,
    analysis: Analysis,
}

/// Only the ordinary Graph represents the remaining computation.
/// The shard keeps caller correspondence and proof outside the device arguments.
pub struct Proposal {
    pub graph: Arc<Graph>,
    pub arguments: Vec<Argument>,
    pub weights: Vec<(Value, Projection)>,
    pub routes: Vec<(u32, Route)>,
    pub mapping: Mapping,
    pub evidence: Arc<[Derivation]>,
}

#[spec(
    "Derive legal options, logical state requirements, splits and rank contributions. No hardware facts, layouts for kernels, registry, timing profile or live storage enter this decision.",
    "Bound each split by the graph's actual reads. Preserve halos, complete groups, recurrent carry and shared state. Refuse an unproved split. Derive reusable split rules and joint bounds on named inputs, including multiplicities and shared buffers. Retain the original graph coordinates."
)]
pub fn load(context: Context) -> Result<Loaded, Error> {
    sketch!(
        "Project both ends of each exchange. Keep this rank's original parameter coordinates and peer obligations. Never enumerate batches or invoke the model."
    )
}

#[spec(
    "The same Graph type enters and leaves. This convenience form requires that topology and batch determine all needed peer facts."
)]
pub fn specialize(
    graph: &Graph,
    batch: &Batch,
    topology: &Topology,
    rank: Rank,
) -> Result<Graph, Error> {
    sketch!(
        "Use the same transformation as Loaded::specialize. Require explicit exchanges if peer facts cannot be derived. Return the graph alone for inspection."
    )
}

impl Loaded {
    pub fn analysis(&self) -> &Analysis {
        &self.analysis
    }

    #[spec(
        "Do not select calls, form a second batch or consume state, messages or randomness. Peer information accompanies the batch, including for an empty rank.",
        "Bind known lengths while preserving named axes, independent masks, positions, readouts, write permissions, state versions and numerical rules. Keep unresolved data-dependent choices in the graph.",
        "Derive both ends of communication from shared facts. Preserve multiplicity, global head counts, ordered tags and zero-row participation. Return checked input to the same Graph type checker.",
        "Reuse only under the facts that changed the graph. Refresh argument values, row mappings, versions and evidence for each attempt without a host walk proportional to model depth."
    )]
    pub fn specialize(&self, batch: &Batch, peers: &[Exchange]) -> Result<Proposal, Error> {
        sketch! { r#"
            Derive visibility runs directly from authorized masks. Compression is local to packing and needs no grammar service. Resolve request options per call. Preserve the registered parameter bindings. Pack only compatible paths and preserve cross-class reads.
            Resolve selected pieces in original coordinates before packing. Preserve read halos, group boundaries, strides, stable prefixes and output crops. A repeated read grants no extra write or channel effect. Bind known symbols. Preserve ordered gather mappings, segment offsets and original row identities.
            Use multiple spans or explicit gathers if one permutation cannot serve every output. Remove unreachable parameter reads and effects. Keep dynamic routes and counts as values.
            Project the rank, emit Communicate operations and preserve the logical route correspondence.
            Check the resulting definition. Return fresh input arguments and caller mapping alongside the rank graph.
        "# }
    }
}
