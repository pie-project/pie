//! Runs policies in isolation, enforces deadlines, and validates decisions.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use std::time::Instant;

pub struct Host {
    component: Vec<u8>,
    max_memory_bytes: u64,
}
pub struct Snapshot {
    pub epoch: u64,
    pub encoded: Vec<u8>,
    pub eligible: Vec<u64>,
}
pub struct Decision {
    pub epoch: u64,
    pub priorities: Vec<(u64, i64)>,
    pub target_bytes: Option<u64>,
    pub expires: Instant,
}
pub enum Error {
    Unsupported,
    Invalid,
    Late,
    Trap,
}

impl Host {
    #[spec(
        "Run policies in isolation only where deadlines can be enforced. Keep policy and inferlet lifetimes independent."
    )]
    pub fn load(component: Vec<u8>, max_memory_bytes: u64) -> Result<Self, Error> {
        sketch!(
            "Validate the selected policy component and configure a bounded store with no runtime access."
        )
    }

    #[spec(
        "Discard a late, malformed or unauthorized response in full. Never apply a partial decision."
    )]
    pub async fn evaluate(
        &self,
        snapshot: &Snapshot,
        deadline: Instant,
    ) -> Result<Decision, Error> {
        sketch!(
            "Invoke the guest against a fixed observation epoch. Validate all priorities, limits and expiry before returning."
        )
    }
}
