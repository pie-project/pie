//! Carries peer coordination messages and ordered data exchanges.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use topology::{Exchange, Rank, Topology};

pub struct Round {
    pub attempt: u64,
    pub epoch: u64,
    pub order: u64,
    pub group: u32,
}
pub struct Counts {
    pub rows: u64,
    pub incoming_bound: u64,
}
pub enum Failure {
    MissingRank(Rank),
    Stale,
    Inconsistent,
    LostContact,
    Unsupported,
}

#[spec(
    "Validate each directed transport, access mode and peer handshake for this group epoch. A local device description cannot promise peer access. The control path can interrupt a blocked submission queue. A local count of zero still participates."
)]
pub trait Peers {
    fn agree(&self, round: &Round, local: Counts) -> Result<Exchange, Failure>;
    fn ready(&self, round: &Round) -> Result<(), Failure>;
    fn abort(&self, round: &Round) -> Result<(), Failure>;
    fn next_invitation(
        &self,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<Round, Failure>> + '_>>;
}

#[spec("Match roster, epoch, order and size bounds before allowing an exchange.")]
pub fn check(topology: &Topology, round: &Round, exchange: &Exchange) -> Result<(), Failure> {
    sketch!(
        "Reject incomplete membership and stale counts. Reuse a guarantee only while all promises remain valid."
    )
}
