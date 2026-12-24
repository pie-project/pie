//! Worker ↔ Worker and Shard ↔ Pool direct peer RPCs (metadata, hybrid P/D
//! boundary state, and `ShardLayout` negotiation for asymmetric resharding).

use ids::WorkerId;
use serde::{Deserialize, Serialize};
use state::{ModelIdentity, NumericsClass, ShardLayout, StateFormat};

/// Largest frame the peer link carries: room for one prefill's pages inline.
pub const PEER_MAX_FRAME_BYTES: usize = 1 << 30;

/// What a worker or pool says about itself when a peer link opens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Hello {
    pub worker: WorkerId,
    /// The version it was built as: another may compute a page of the same
    /// tokens otherwise, so its pages are not taken.
    #[serde(default)]
    pub build: String,
    /// None: a pool that loads no model.
    pub identity: Option<ModelIdentity>,
    pub class: Option<NumericsClass>,
    pub format: Option<StateFormat>,
    /// How another peer reads this one's kv in place; `None`: bulk link only.
    #[serde(default)]
    pub kv: Option<KvAccess>,
    /// Per-shard KV/hybrid layouts for asymmetric `state::reshard::plan` transfers.
    #[serde(default)]
    pub shard_layouts: Vec<ShardLayout>,
}

/// A worker's kv as another reads it in place: its engine's exported kv
/// handle (`engine::KvHandle`, as serde writes it in JSON) and the transfer
/// agent that reaches it (NIXL's metadata).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvAccess {
    pub handle: Vec<u8>,
    pub agent: Vec<u8>,
}

/// Prefill `tokens` and return the pages from `from_page` on that the run
/// fills completely.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prefill {
    /// The asking set's cache domain: the executor keys the tokens under it.
    pub domain: [u8; 32],
    pub tokens: Vec<u32>,
    pub from_page: u32,
    /// The asker's bulk-bytes address.
    pub home: Option<String>,
    /// How the asker takes the pages.
    #[serde(default)]
    pub delivery: Delivery,
    /// Optional TCP `pie-pool` endpoint for direct `Shard -> Pool -> Shard` KV transfer
    /// (bypasses the Runtime process completely).
    #[serde(default)]
    pub pool: Option<String>,
}

/// How an asker takes a prefill's pages.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Delivery {
    /// Fetched by key over the bulk link once the prefill is done.
    #[default]
    Fetched,
    /// Read in place: hold them on the device, and say where, until released.
    InPlace,
    /// Fetched by key at once, each layer sent as computed where supported.
    Streamed,
}

pub use state::HybridBoundarySnapshot;

/// The pages a prefill sealed, left in the executor's cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pages {
    pub start: u64,
    pub count: u32,
    pub class: NumericsClass,
    pub format: StateFormat,
    pub bulk: String,
    /// Where the pages are held for an in-place read, if they are.
    #[serde(default)]
    pub held: Option<HeldPages>,
    /// Optional hybrid recurrent/windowed boundary snapshot at `start + count * page_size`.
    #[serde(default)]
    pub hybrid: Option<HybridBoundarySnapshot>,
    /// When set, the prefill shard(s) pushed KV (+ hybrid) pages directly to this
    /// TCP `pie-pool` endpoint via `ShardMutation::ExportKvToPool`.
    #[serde(default)]
    pub pool: Option<String>,
    /// Per-shard layouts pushed to `pool` for asymmetric `state::reshard::plan` import.
    #[serde(default)]
    pub shard_layouts: Vec<ShardLayout>,
}

/// An executor's pages held for one in-place read until [`Peer::release`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldPages {
    pub lease: u64,
    pub pages: Vec<u32>,
}

#[tarpc::service]
pub trait Peer {
    async fn hello(hello: Hello) -> Result<Hello, String>;

    async fn prefill(request: Prefill) -> Result<Pages, String>;

    /// The asker has read the pages a lease held.
    async fn release(lease: u64) -> Result<(), String>;
}
