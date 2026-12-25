//! Bidirectional Gateway ↔ Worker/Pool dispatch & streaming RPCs.

use ids::{ReqId, SessionId, WorkerId};

use crate::control::{BudgetDirectives, ShareGrants, WorkerStatus};

mod data;
#[cfg(feature = "links")]
mod link;

pub use crate::control::StateReport;
pub use data::{Accepted, BlobRef, Control, Priority, Request, Tokens};
#[cfg(feature = "links")]
pub use link::{
    ChannelOrIoError, LINK_MAX_FRAME_BYTES, TwoWayMessage, accept_gateway_link,
    connect_gateway_link, dispatch_codec, spawn_twoway, until_link_lost,
};

#[tarpc::service]
pub trait GatewayInbound {
    async fn register(worker_id: WorkerId);

    async fn push_tokens(req_id: ReqId, chunk: Tokens) -> Control;

    async fn push_tokens_batch(req_id: ReqId, chunks: Vec<Tokens>) -> Control;

    async fn report(worker_id: WorkerId, status: WorkerStatus);

    async fn redirect(req_id: ReqId);

    /// The process the request launched started on this worker: its
    /// execution was admitted.
    async fn started(req_id: ReqId);
}

#[tarpc::service]
pub trait WorkerControl {
    async fn dispatch(req: Request) -> Accepted;

    /// The next of the request's open body, answered once the worker has
    /// room for it, or with why it takes no more.
    async fn feed(req_id: ReqId, part: client::BodyPart) -> Result<(), String>;

    async fn cancel(req_id: ReqId);

    /// The workers the request's process may prefill on, best first, from
    /// now on (empty: the worker's own configuration decides).
    async fn set_executors(req_id: ReqId, executors: Vec<WorkerId>);

    async fn set_priority(req_id: ReqId, p: Priority);

    /// The session's client is gone: tear it down so its processes are
    /// terminated and their KV seats returned.
    async fn end_session(session: SessionId);

    async fn drain();

    /// Take the run `keys` (from token 0) from the worker whose bulk address
    /// is `from`, and keep it: the cluster policy's replication. Answers how
    /// many pages came.
    async fn replicate(keys: Vec<[u8; 32]>, from: String) -> Result<u32, String>;

    /// `changes` is a JSON object whose `null`s remove names; none closes the
    /// session.
    async fn plex_session(session: String, changes: Option<String>);

    /// The cluster's share grants as of `grants.version`, whole; an older
    /// version than the worker holds is ignored.
    async fn share_groups(grants: ShareGrants);

    /// Tier-1 cluster PLEX `memory-budgets` directives pushed to workers/pools.
    async fn memory_budgets(directives: BudgetDirectives);
}
