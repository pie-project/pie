//! Vulkan command recording and submission.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use command::CommandGraph;
use device::{Bound, Device, Error};
use program::Entry;

pub struct Config {
    pub physical_device: u32,
    pub budget_bytes: u64,
}
/// Open the selected device and derive [target::vulkan::Target] from the live context.
#[spec(
    "Query the enabled logical device. Distinguish storage widths from arithmetic, the minimum width from the default and explicit width control and exact cooperative matrix tuples from their component types. Check shader int64 independently of storage. Check maximum allocation, buffer and descriptor window separately. Apply known unsafe driver exclusions before pipeline creation, including affected PowerVR paths. Keep numerical probes specific to the tested code and shape.",
    "Enforce driver-specific live command buffer and mapping ceilings before allocation, even with no profile. Preserve a direct execution path when a recording cannot fit. Publish any watchdog constraints to compilation.",
    "Load SPIR-V compatible with the selected device features. Memory classes have independent lifetimes."
)]
pub fn open(config: Config, installed: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch!(
        "Back distinct buffers with disjoint ranges of shared allocations. Use sparse residency only when available."
    )
}

#[spec("Unchanged addresses alone never justify command buffer reuse.")]
pub fn reusable(
    graph: &CommandGraph,
    kernels: &[program::Kernel],
    previous: &[Bound],
    current: &[Bound],
) -> bool {
    sketch!(
        "Compare code revisions, descriptor ranges, dynamic offsets, scalar arguments, dependencies and visibility before resubmission."
    )
}
