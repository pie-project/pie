//! Shared service messages, identifiers, and connections.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WorkerId {
    pub id: u64,
    pub generation: u64,
}
pub struct Service {
    pub worker: WorkerId,
    pub endpoint: String,
    pub name: String,
    pub version: String,
    /// Generation-scoped placement hint. Only the selected shard can reserve it.
    pub available_bytes: u64,
}
pub enum Site {
    Worker(WorkerId),
    Pool(String),
}
pub struct Envelope {
    pub destination: Site,
    pub session: u64,
    pub payload: Vec<u8>,
}
pub struct Connection {
    pub endpoint: String,
}
pub enum Error {
    Disconnected,
    Stale,
    Unsupported,
}

impl Connection {
    #[spec(
        "Forward opaque service payloads. A shard endpoint never becomes a routable worker on its own."
    )]
    pub async fn forward(&self, message: Envelope) -> Result<Envelope, Error> {
        sketch!(
            "Check destination generation and correlate replies. Leave ordered device exchanges to comm."
        )
    }
}

#[cfg(feature = "state")]
#[spec("Agree on state identity and redistribution before any cross-worker transfer.")]
pub fn negotiate(snapshot: &state::Snapshot, requested: &state::Snapshot) -> state::Compatibility {
    state::compare(snapshot, requested)
}
