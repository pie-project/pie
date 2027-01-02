//! Registers buffers and moves cached state between machines.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use std::ops::Range;

pub trait Registration {
    fn bytes(&self) -> u64;
    fn close(&mut self);
}
pub enum Status {
    Pending,
    Verified,
    Stopped,
    Unknown,
}
pub enum Error {
    Bounds,
    Closed,
    Unavailable,
    Incompatible,
}
pub struct Transfer {
    pub id: u64,
    pub range: Range<u64>,
}

#[spec(
    "Registration protects the backing allocation. Each active transfer separately protects its range."
)]
pub trait Transport {
    fn register(&self, allocation: u64, bytes: u64) -> Result<Box<dyn Registration>, Error>;
    fn begin(
        &self,
        region: &dyn Registration,
        range: Range<u64>,
        peer: &str,
    ) -> Result<Transfer, Error>;
    fn status(&self, transfer: &Transfer) -> Status;
    fn exclude(&self, transfer: &Transfer) -> Status;
}

#[spec(
    "Only confirmed completion or exclusion of further access permits reuse. A timeout is inconclusive."
)]
pub fn drain(
    region: &mut dyn Registration,
    transfers: &[Transfer],
    transport: &dyn Transport,
) -> Status {
    sketch!(
        "Stop new transfers. Finish or fence every outstanding range before unregistering the allocation."
    )
}
