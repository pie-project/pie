//! Controller ↔ Worker/Gateway/Pool control-plane wire types and RPCs.

use serde::{Deserialize, Serialize};

pub use ids::{GatewayId, MemberId, PoolId, WorkerId};

#[cfg(feature = "client")]
mod client;
#[cfg(feature = "client")]
pub use client::{ControllerLink, HEARTBEAT_INTERVAL, STARTUP_DIAL_TIMEOUT};

/// Identifier of an expert-parallel coupled fault domain (`--ep E`).
///
/// Unlike independent `--dp` replicas, all ranks sharing an [`EpGroupId`] form
/// a single atomic failure domain: losing any rank withdraws the entire group
/// from gateway routing and fails traffic over to healthy replicas/groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EpGroupId(pub u64);

impl std::fmt::Display for EpGroupId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ep-group#{}", self.0)
    }
}

/// Expert-parallel group membership carried by coupled `--ep` runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EpGroupMember {
    pub group: EpGroupId,
    pub ep_rank: u32,
    pub ep_size: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    #[serde(alias = "Prefill")]
    Prefill,
    #[serde(alias = "Decode")]
    Decode,
    #[serde(alias = "Encode")]
    Encode,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Role::Prefill => "prefill",
            Role::Decode => "decode",
            Role::Encode => "encode",
        })
    }
}

impl std::str::FromStr for Role {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "prefill" => Ok(Self::Prefill),
            "decode" => Ok(Self::Decode),
            "encode" => Ok(Self::Encode),
            other => Err(format!(
                "invalid worker role {other:?}; expected decode, prefill, or encode"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Health {
    Healthy,
    Degraded,
    Unreachable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerInfo {
    pub role: Role,
    pub model: String,
    /// The engine kind it serves on, as its config spells it (`[engine] type`).
    #[serde(default)]
    pub engine: String,
    pub addr: String,
    /// The id this worker had, registering again (a controller restarted,
    /// or one that timed it out): granted back if no one holds it, so the
    /// worker keeps its links and its turns.
    #[serde(default)]
    pub prior: Option<WorkerId>,
    /// Coupled EP group membership (`None` for independent `--dp` replicas).
    #[serde(default)]
    pub ep_group: Option<EpGroupMember>,
    /// The path prefixes its `[routes]` mount, by which a gateway routes a
    /// request that names no model.
    #[serde(default)]
    pub routes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayInfo {
    pub addr: String,
    /// The id this gateway had, registering again; as for a worker.
    #[serde(default)]
    pub prior: Option<GatewayId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolInfo {
    /// Where this pool serves its pages' bytes (`host:port`).
    pub addr: String,
    /// The id this pool had, registering again; as for a worker.
    #[serde(default)]
    pub prior: Option<PoolId>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkerStatus {
    pub kv_pressure_bucket: u8,
    pub inflight: u32,
    #[serde(default)]
    pub running: u32,
    #[serde(default)]
    pub waiting: u32,
    /// Cached KV counts as free; 0 when unknown.
    #[serde(default)]
    pub capacity_tokens: u64,
    #[serde(default)]
    pub used_tokens: u64,
    /// Taking no new turns: it is about to go, once what it runs has moved
    /// or ended.
    #[serde(default)]
    pub draining: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ack {
    Ok,
    ReRegister,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayEndpoint {
    pub id: GatewayId,
    pub addr: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolEndpoint {
    pub id: PoolId,
    pub addr: String,
}

/// What a worker hears from the controller: the gateways to link to and the
/// pools serving KV pages.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Neighbors {
    pub epoch: u64,
    pub gateways: Vec<GatewayEndpoint>,
    #[serde(default)]
    pub pools: Vec<PoolEndpoint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutableWorker {
    pub id: WorkerId,
    pub addr: String,
    pub role: Role,
    pub model: String,
    #[serde(default)]
    pub engine: String,
    pub health: Health,
    pub coarse_load: WorkerStatus,
    /// Coupled EP fault domain (`None` for independent `--dp` replicas).
    #[serde(default)]
    pub ep_group: Option<EpGroupMember>,
    /// The path prefixes it serves ([`WorkerInfo::routes`]).
    #[serde(default)]
    pub routes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingTable {
    pub epoch: u64,
    pub workers: Vec<RoutableWorker>,
    /// The gateway that authors the cluster-wide tables (replication): the
    /// live one with the lowest id. Every gateway runs its cluster policies;
    /// only this one enacts those tables.
    #[serde(default)]
    pub author: Option<GatewayId>,
}

/// What a worker holds, as it tells the controller's directory: the sealed
/// pages it gained and lost by key since its last report (all of them when
/// `full`), the runs it keeps whole from token 0 (gained in full, lost by
/// their last key), and where it serves its pages' bytes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StateReport {
    pub peer: Option<String>,
    /// Where this worker's peer link listens: other workers send it passes
    /// there.
    #[serde(default)]
    pub link: Option<String>,
    pub added: Vec<[u8; 32]>,
    pub removed: Vec<[u8; 32]>,
    pub full: bool,
    pub runs_added: Vec<Vec<[u8; 32]>>,
    pub runs_removed: Vec<[u8; 32]>,
    /// A pool: it loads no model and keeps what it is sent.
    pub pool: bool,
    /// What the worker policy published about this worker for the cluster
    /// plane, as `(name, JSON value)`; all of it, whenever any changes.
    pub published: Option<Vec<(String, String)>>,
    /// Pages the persistent disk tier gained and lost a copy of since the
    /// last report (all of it when `full`).
    #[serde(default)]
    pub disk_added: Vec<[u8; 32]>,
    #[serde(default)]
    pub disk_removed: Vec<[u8; 32]>,
    /// The tokens one kv page holds, and whether the disk tier is kept
    /// across runs; sent with a full report.
    #[serde(default)]
    pub disk_tier: Option<(u32, bool)>,
    /// The held pages that are off the device, by key, and the tier they
    /// are on; all of it, whenever any changes.
    #[serde(default)]
    pub off_device: Option<Vec<([u8; 32], OffDevice)>>,
}

/// A sealed page's key.
pub type Key = [u8; 32];

/// A run some worker keeps whole, by its last key: the workers (pools among
/// them) that hold every page of it, and those whose persistent disk tier does.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupView {
    pub keys: Vec<Key>,
    pub sites: Vec<WorkerId>,
    /// The sites whose copy is not wholly on the device: the lowest tier
    /// any of its pages is on. A site not named here holds it on the device.
    #[serde(default)]
    pub site_tiers: Vec<(WorkerId, OffDevice)>,
    pub disk_sites: Vec<WorkerId>,
}

/// Where a held page is, off the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum OffDevice {
    Host,
    Disk,
}

/// The controller's directory as the gateways read it: what each worker
/// holds, as of `epoch`. Soft state: rebuilt from the workers' reports.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DirectoryView {
    pub epoch: u64,
    pub groups: Vec<(Key, GroupView)>,
    pub pools: Vec<WorkerId>,
    /// Where each worker serves its pages' bytes.
    pub peers: Vec<(WorkerId, String)>,
    /// Where each worker that serves other workers' passes listens
    /// (`offload.listen`).
    pub links: Vec<(WorkerId, String)>,
    /// What each worker's policy published about it, as `(name, JSON value)`.
    pub published: Vec<(WorkerId, Vec<(String, String)>)>,
    /// Each worker's kv page in tokens, and whether its disk tier is kept.
    pub disk_tiers: Vec<(WorkerId, (u32, bool))>,
    /// The pages each worker's persistent disk tier keeps a copy of.
    pub disk: Vec<(WorkerId, Vec<Key>)>,
}

/// How a process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Completed,
    Failed,
    Cancelled,
}

/// Props as JSON text by name.
pub type JsonProps = Vec<(String, String)>;

/// What a gateway tells the cluster policy about its processes, in order. A
/// process is `req`, the gateway's own id for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProcessEvent {
    /// A launch at the gate: `seq` counts this gateway's arrivals. The
    /// prompt travels as the blocks its text hashes to, not as text.
    Arrived {
        req: u64,
        seq: u64,
        tenant: String,
        session: Option<String>,
        props: JsonProps,
        prompt: Option<Vec<u64>>,
        /// The client connection it came on, by the gateway's own count:
        /// none for one that came alone (an HTTP request).
        connection: Option<u64>,
        /// The worker that holds its session's handles: it can run nowhere
        /// else.
        tied: Option<WorkerId>,
    },
    Dispatched {
        req: u64,
        worker: WorkerId,
    },
    /// Its process started on its worker (the worker says so).
    Started {
        req: u64,
    },
    /// A running process moved to `worker`, or (none) could not.
    Moved {
        req: u64,
        worker: Option<WorkerId>,
        why: String,
    },
    Exited {
        req: u64,
        outcome: Outcome,
    },
    /// `<tenant>/<session>`'s props changed: `null` removes one.
    SessionProps {
        id: String,
        changes: JsonProps,
    },
    SessionClosed {
        id: String,
    },
    /// The workers linked to this gateway now.
    Workers(Vec<WorkerId>),
}

/// Where the cluster policy puts a process (`placement/workers`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PlacementView {
    /// The workers it may run on, best first: the router sends a pending
    /// process to the first that takes it. Empty holds it at the gateway;
    /// `None` (no row): the routing table's order. A running process
    /// stays while the list names its worker, and moves when it does not.
    pub workers: Option<Vec<WorkerId>>,
    /// Passed on with the process: the worker plane reads `cluster/<name>`.
    pub props: JsonProps,
    /// `placement/helpers`: the workers its prefill passes may run on, best
    /// first. Empty, or no row: the worker's own configuration decides.
    pub executors: Vec<WorkerId>,
}

/// A copy of a group a worker is to take, carried by one gateway: workers
/// dial gateways, not the controller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplicateOrder {
    pub group: String,
    pub worker: WorkerId,
    pub keys: Vec<Key>,
    /// Where a worker that holds it serves its pages.
    pub from: String,
    /// The table that wants it, for the log.
    pub table: String,
}

/// The cluster's cross-tenant share grants (pie's PLEX extension,
/// `pie:policy/share-groups`), whole.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShareGrants {
    /// Grows with every change; 0: no table yet.
    pub version: u64,
    /// (group, tenants, grant id), by group.
    pub groups: Vec<(String, Vec<String>, u64)>,
    /// The tenants of every group without a row, and the grant's id.
    pub default: Option<(Vec<String>, u64)>,
}

/// Scope of a Tier-1 cluster PLEX `memory-budgets` directive (Rev 7 §4.2).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BudgetScope {
    All,
    Shard(u32),
    Node(String),
}

/// Target of a Tier-1 cluster PLEX `memory-budgets` row.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BudgetTarget {
    /// Typed prefixed worker id (`"rt:<id>"` or `"pool:<id>"`).
    pub worker: String,
    pub scope: BudgetScope,
}

/// Memory budget directive enacted by Tier-1 cluster PLEX (`memory-budgets`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BudgetDirective {
    pub device_bytes: Option<u64>,
    pub yield_ratio: f32,
    /// Fail-closed lease TTL in milliseconds; reverting to static CLI floor on expiry.
    #[serde(default)]
    pub lease_ms: u64,
}

/// Versioned snapshot of cluster-wide `memory-budgets` directives pushed to workers/nodes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetDirectives {
    pub version: u64,
    pub rows: Vec<(BudgetTarget, BudgetDirective)>,
    pub default: Option<BudgetDirective>,
}

/// The cluster policy's decisions about one gateway's processes,
/// level-triggered, as of `epoch`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GatewayDecisions {
    pub epoch: u64,
    /// Cluster policies run: the gateway tells them of its processes.
    pub active: bool,
    /// How long a launch waits for the programs to hear it, in ms.
    pub gate_ms: u64,
    /// The highest arrival `seq` every policy has heard, its rows
    /// committed; `u64::MAX` with no policy to hear it.
    pub heard: u64,
    pub placements: Vec<(u64, PlacementView)>,
    /// Processes to end, with the reason: refused at the gate, cancelled
    /// once admitted.
    pub terminated: Vec<(u64, String)>,
    /// For the gateway that carries worker calls: the copies to ask for.
    pub replicate: Vec<ReplicateOrder>,
    /// The share grants, for every worker the gateway links.
    pub share: ShareGrants,
    /// Versioned `memory-budgets` directives (fail-closed to static CLI floor when empty/expired).
    #[serde(default)]
    pub budgets: BudgetDirectives,
}

/// The cluster policy's replication orders targeting one pool, as of `epoch`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolOrders {
    pub epoch: u64,
    pub replicate: Vec<ReplicateOrder>,
}

#[tarpc::service]
pub trait Control {
    async fn register_worker(info: WorkerInfo) -> WorkerId;

    async fn register_gateway(info: GatewayInfo) -> GatewayId;

    async fn register_pool(info: PoolInfo) -> PoolId;

    /// Cleanly deregisters a worker (or triggers atomic `EpGroup` withdrawal if coupled).
    async fn deregister_worker(id: WorkerId);

    /// Cleanly deregisters a pool and forgets the pages it held.
    async fn deregister_pool(id: PoolId);

    async fn heartbeat(id: MemberId) -> Ack;

    async fn report_worker(id: WorkerId, status: WorkerStatus);

    async fn watch_worker(id: WorkerId, since: u64) -> Neighbors;

    async fn watch_gateway(since: u64) -> RoutingTable;

    /// Replication orders for `pool` once their epoch is past `since`; long-polled.
    async fn watch_pool(id: PoolId, since: u64) -> PoolOrders;

    /// What `worker` (or a pool under `WorkerId(pool_id.0)`) holds, gained and
    /// lost since its last report: the directory's one input.
    async fn report_state(worker: WorkerId, report: StateReport);

    /// The workers other than `asker`, reachable by their peers, that hold a
    /// run of `keys` from the first: id, address and run length, longest
    /// first.
    async fn locate(asker: WorkerId, keys: Vec<Key>) -> Vec<(WorkerId, String, u32)>;

    /// Where `worker`'s peer link listens.
    async fn link(worker: WorkerId) -> Option<String>;

    /// The directory once its epoch is past `since`; long-polled.
    async fn watch_directory(since: u64) -> DirectoryView;

    /// What happened to `gateway`'s processes, in order: the cluster
    /// policy's input. A gateway sends one batch at a time.
    async fn cluster_events(gateway: GatewayId, events: Vec<ProcessEvent>);

    /// The cluster policy's decisions about `gateway`'s processes once their
    /// epoch is past `since`; long-polled.
    async fn watch_decisions(gateway: GatewayId, since: u64) -> GatewayDecisions;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_every_case() {
        role_parses_cli_spelling();
        routing_table_serde_round_trip();
        member_id_routes_every_kind();
    }

    fn role_parses_cli_spelling() {
        assert_eq!("decode".parse::<Role>().unwrap(), Role::Decode);
        assert_eq!("PREFILL".parse::<Role>().unwrap(), Role::Prefill);
        assert_eq!("encode".parse::<Role>().unwrap(), Role::Encode);
        assert!("worker".parse::<Role>().is_err());
        assert_eq!(
            serde_json::from_str::<Role>("\"Decode\"").unwrap(),
            Role::Decode
        );
        assert_eq!(
            serde_json::from_str::<Role>("\"prefill\"").unwrap(),
            Role::Prefill
        );
    }

    fn routing_table_serde_round_trip() {
        let table = RoutingTable {
            epoch: 7,
            author: Some(GatewayId(2)),
            workers: vec![RoutableWorker {
                id: WorkerId(3),
                addr: "10.0.0.4:7000".into(),
                role: Role::Decode,
                model: "llama3-8b".into(),
                engine: "cuda".into(),
                health: Health::Healthy,
                coarse_load: WorkerStatus {
                    kv_pressure_bucket: 42,
                    inflight: 5,
                    ..WorkerStatus::default()
                },
                ep_group: Some(EpGroupMember {
                    group: EpGroupId(9),
                    ep_rank: 0,
                    ep_size: 2,
                }),
                routes: vec!["/v1".into(), "/v1/images".into()],
            }],
        };

        let json = serde_json::to_string(&table).expect("serialize");
        let back: RoutingTable = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(table, back);
    }

    fn member_id_routes_every_kind() {
        assert_eq!(MemberId::from(WorkerId(1)), MemberId::Runtime(WorkerId(1)));
        assert_eq!(
            MemberId::Runtime(WorkerId(1)).plex_worker_id().as_deref(),
            Some("rt:1")
        );
        assert_eq!(
            MemberId::Pool(PoolId(4)).plex_worker_id().as_deref(),
            Some("pool:4")
        );
        assert_eq!(
            MemberId::from_plex_worker_id("rt:1"),
            Some(MemberId::Runtime(WorkerId(1)))
        );
        assert_eq!(
            MemberId::from_plex_worker_id("pool:4"),
            Some(MemberId::Pool(PoolId(4)))
        );
        assert_eq!(
            MemberId::from(GatewayId(2)),
            MemberId::Gateway(GatewayId(2))
        );
        assert_eq!(MemberId::from(PoolId(4)), MemberId::Pool(PoolId(4)));
    }
}
