//! Guest SDK for writing policies against a shared interface.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

pub struct Observation {
    pub service: String,
    pub completed_rows: u64,
    pub accepted_tokens: Option<u64>,
    pub resident_bytes: u64,
    pub waiting: u64,
}
pub struct Advice {
    pub priorities: Vec<(u64, i64)>,
    pub target_bytes: Option<u64>,
    pub valid_for_ms: u64,
}

#[spec("Applications report token acceptance. A missing report is different from zero.")]
pub trait Policy {
    fn decide(&self, snapshot: &[Observation]) -> Advice;
}

#[spec(
    "Use the versioned guest interface. Policies propose bounded changes and own no service resources."
)]
pub fn encode(advice: Advice) -> Vec<u8> {
    sketch!(
        "Serialize the complete response for the host to validate. Include its validity period."
    )
}
