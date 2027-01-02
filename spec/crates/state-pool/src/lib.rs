//! Stores reusable inference state independently of model execution.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use state::{Snapshot, Version};
use state_transfer::{Transfer, Transport};

pub struct Pool {
    entries: Vec<Snapshot>,
    transport: Box<dyn Transport>,
}
pub enum Error {
    Denied,
    Incompatible,
    Incomplete,
    Missing,
}
pub struct Permission {
    pub owner: u64,
    pub version: Version,
    pub expires: std::time::Instant,
}

impl Pool {
    pub fn new(transport: Box<dyn Transport>) -> Self {
        Self {
            entries: Vec::new(),
            transport,
        }
    }

    #[spec(
        "The pool stores reusable state without owning a graph, request or device. Only verified copies become visible."
    )]
    pub fn publish(
        &mut self,
        grant: &Permission,
        snapshot: Snapshot,
        received: Transfer,
    ) -> Result<(), Error> {
        sketch!(
            "Verify the grant, identity, full range and final transport outcome. Keep partial writes isolated."
        )
    }

    #[spec("Authorize each lookup independently of tensor compatibility.")]
    pub fn lookup(&self, grant: &Permission, required: &Snapshot) -> Result<&Snapshot, Error> {
        sketch!(
            "Match a live grant to a committed generation. Compare exact projected rows with trusted input and history evidence. Unknown evidence is a miss. Recheck parameter versions, numerical rules and compatible layout."
        )
    }
}
