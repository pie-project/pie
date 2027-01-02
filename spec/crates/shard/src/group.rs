//! The group owns peer readiness and reports effects for each logical update.
use crate::{Ready, Running, Shard};
use batch::{Attempt, Batch, GraphId, Limits, Refusal, Report};
use comm::Peers;
use spec_macros::{sketch, spec};
use std::sync::Arc;
use tensor::TensorType;
use tensor_ir::Graph;
use topology::{Exchange, Rank};

pub mod distributed;

pub struct ShardGroup {
    observe_timings: bool,
    local: Vec<std::sync::Mutex<Shard>>,
    peers: Box<dyn Peers>,
    models: std::sync::Mutex<Vec<crate::rank::Loaded>>,
}

impl ShardGroup {
    /// The service passes the runtime's opt-in once before registration.
    pub fn with_timings(mut self, enabled: bool) -> Self {
        self.observe_timings = enabled;
        self
    }

    #[spec(
        "A worker can use local or remote ranks. A remote shard needs no runtime or route of its own."
    )]
    pub fn new(local: Vec<Shard>, peers: Box<dyn Peers>) -> Self {
        sketch!(
            "Start with timing disabled. Bind the application-supplied topology, devices, rank assignments and peer control handles."
        )
    }

    #[spec(
        "A registration cannot replace a live graph or snapshot. Without sources, require a graph with no parameters. Reject mismatched send and receive order, row meanings, dtypes and missing rank contributions."
    )]
    pub async fn register(
        &self,
        id: GraphId,
        graph: Arc<Graph>,
        sources: Option<Arc<dyn weights::Sources>>,
    ) -> Result<Limits, Refusal> {
        sketch!(
            "Load each rank and combine validated logical limits with device support. Intersect legal split rules and all joint bounds across participating ranks. Never silently discard the tightest constraint. Combine state requirements and agreed layouts for storage compatibility. Keep current capacity separate. Compare complete peer obligations, including return paths."
        )
    }

    #[spec(
        "Use only cached registration information. Peers never need identical performance data. Missing or incomparable advice yields no preference."
    )]
    pub fn hints(&self, graph: GraphId) -> batch::Hints {
        sketch!(
            "Combine compatible rank suggestions without changing verified limits or choosing calls."
        )
    }

    #[spec(
        "Read exact named weights from the pinned registration into host memory. The trusted service has authorized the names. Bound the total decoded size before allocating. A table may be unrelated to graph execution.",
        "Check the snapshot, range and integrity on local and remote reads. Preserve order. A missing member, cancellation or failed verification publishes no partial set. Never invoke the graph."
    )]
    pub async fn read_host(
        &self,
        id: GraphId,
        names: &[&str],
        max_bytes: u64,
    ) -> Result<Vec<Vec<u8>>, weights::Error> {
        sketch!(
            "Pin this registration, issue bounded verified reads through its sources and keep leases through completion."
        )
    }

    #[spec("Release a registration without disturbing another guest sharing its code or storage.")]
    pub async fn unregister(&self, id: GraphId) {
        sketch!(
            "Close this registration and retire its references only after the last outstanding use."
        )
    }

    #[spec(
        "Peer bounds accompany the batch. A peer invitation may require participation with zero local rows."
    )]
    #[ensures(
        "All required ranks hold reservations or all tentative reservations are released. No waiting command starts early."
    )]
    pub async fn prepare(&self, batch: Arc<Batch>) -> Result<Ready, Refusal> {
        sketch! { r#"
            Use comm to agree on membership, epoch, order and incoming bounds before specializing. Bind only matching live channels to checked routes. A cache hit still checks current counts.
            Coordinate a safe point for any build or capture that could block active communication. Preserve peer progress or defer optional recording.
            Match all sending and receiving spans, including companion planes and zero local counts. Reserve for worst-case skew and check dynamic counts before use.
            Fix exchange order, boundary layouts, reduction rules and any shared revision before local ranking. Give every shard the same unchanged batch. Check the validated mappings, prepared peer contracts, numerical obligations, layouts and collective order against agreed exchanges. Require matching code only where the protocol relies on it. Local kernel catalogs may differ. Require cold-cache capacity on every rank before any producer starts. Actual indices may arrive later.
            Release tentative reservations on refusal. No participant may enter a wait before its peers are ready.
        "# }
    }

    #[spec(
        "A readiness guarantee survives budget and recording changes until affected work drains or safely aborts."
    )]
    pub async fn submit(&self, ready: Ready) -> Running {
        sketch!(
            "Call PreparedRank::submit once per rank. A failed storage read after any start is an execution failure. Break peer waits, account for partial starts and reject new work on a broken group."
        )
    }

    #[spec(
        "Cancellation can break peer waits independently of a blocked queue. Keep tracking uncertain writes."
    )]
    pub fn cancel(&self, attempt: Attempt) {
        sketch!(
            "Interrupt peers through comm and device control paths. Isolate the group if access cannot be ruled out."
        )
    }

    #[spec(
        "Confirm each update only after every required contribution. Unrelated updates can succeed independently."
    )]
    pub async fn complete(&self, running: Running) -> Report {
        sketch!(
            "Map operation ordinals back to all affected steps. Report a private fragment separately only after its required ranks agree on the written range and version. Keep the backing pinned for assembly or discard. Never report a fragment as a whole update. Combine reports using the attempt and update identities, including staged channel actions. Deliver no state from an uncertain writer. Return no timings when disabled. If enabled, report available intervals including synchronization without summing overlapping rank times. The runtime can measure elapsed service from handoff."
        )
    }

    #[spec("A runtime grant permits eviction of these versions once all uses have ended.")]
    pub fn release(&self, grant: batch::Release) {
        sketch!(
            "Withdraw retention for these versions on every rank. Continue protecting outstanding readers."
        )
    }

    #[spec(
        "Report current physical usage and remaining debt per device, even when several ranks share one budget."
    )]
    pub fn budget(&self, device: u64, bytes: u64) -> batch::Capacity {
        sketch!(
            "Apply one effective limit. Coordinate reclamation and keep trying as reservations end."
        )
    }
}

#[spec("Matching pairs alone cannot detect a missing third contributor.")]
fn verify_exchanges(
    topology: &topology::Topology,
    expected: &[Exchange],
    actual: &[(topology::Route, TensorType)],
    mappings: &[(Rank, &batch::Mapping)],
) -> Result<(), Refusal> {
    sketch!(
        "Match complete static routes and typed endpoints to the topology and agreed exchange bounds. Check per-attempt row identities through the validated mapping."
    )
}
