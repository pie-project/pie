//! Worker ↔ Worker and Shard ↔ Pool direct peer RPCs (metadata, hybrid P/D
//! boundary state, and `ShardLayout` negotiation for asymmetric resharding).

use ids::WorkerId;
use serde::{Deserialize, Serialize};
use state::{ModelIdentity, NumericsClass, ShardLayout, StateFormat};

/// Largest frame the peer link carries.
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
    /// Per-shard KV/hybrid layouts for asymmetric `state::reshard::plan` transfers.
    #[serde(default)]
    pub shard_layouts: Vec<ShardLayout>,
}

/// Prefill `tokens` and leave the pages from `from_page` on that the run
/// fills completely in the pool at `pool`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prefill {
    /// The asking set's cache domain: the executor keys the tokens under it.
    pub domain: [u8; 32],
    pub tokens: Vec<u32>,
    pub from_page: u32,
    /// The `pie-pool` the shards leave the pages in: no page's bytes pass a
    /// runtime.
    pub pool: String,
}

/// The pages a prefill left in the pool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pages {
    pub start: u64,
    pub count: u32,
    pub page_tokens: u32,
    /// How each shard laid its part out, for an import by shards of another
    /// split (`state::reshard::plan`).
    pub shard_layouts: Vec<ShardLayout>,
}

#[tarpc::service]
pub trait Peer {
    async fn hello(hello: Hello) -> Result<Hello, String>;

    async fn prefill(request: Prefill) -> Result<Pages, String>;
}
