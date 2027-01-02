//! Apple GPU and Neural Engine execution.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use device::{Device, Error, Memory};
use program::Entry;

pub struct Config {
    pub registry_id: u64,
    pub budget_bytes: u64,
    pub allow_ane: bool,
}

/// Open the selected device and derive [target::metal::Target] from the live context.
#[spec(
    "Probe the Apple GPU family. Guard family-specific register layouts independently of tuning. Check pipeline width, thread limit and static storage after build. Register ANE implementations only with working service access and permission.",
    "Validate indirect group counts against the declared maximum and the 12-byte control read after its producer. Preserve direct thread tails and skip empty local work. Use Apple's MSL compiler. Treat shared physical memory and accelerator allocations as one budget."
)]
pub fn open(config: Config, installed: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch!(
        "Use sparse buffers over shared placement heaps where supported. Otherwise allocate ordinary buffers or heaps."
    )
}

#[spec(
    "Include accelerator storage outside the GPU pool. Surface accelerator loss even when GPU commands succeeded."
)]
pub fn account(gpu: Memory, other_resident_bytes: u64) -> Result<Memory, Error> {
    sketch!(
        "Count shared pages once. Report what is pinned and what the system can actually reclaim."
    )
}
