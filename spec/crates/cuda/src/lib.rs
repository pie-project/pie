//! NVIDIA GPU execution, memory, and graph replay.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use command::CommandGraph;
use device::{Bound, Device, Error};
use program::Entry;
use program::Revision;
use target::cuda::Target;
use tensor::Layout;

pub struct Config {
    pub ordinal: u32,
    pub budget_bytes: u64,
    pub enable_vmm: bool,
}
pub struct Recording {
    code: Vec<Revision>,
    generation: u64,
}
pub enum Path {
    Replay(Recording),
    Direct,
}

/// Open the selected device and derive [target::cuda::Target] from the live context.
#[spec(
    "Query the selected context for exact SM and supported build modes and opt-in limits. Never reuse the first ordinal or failed probe globally. Check NVRTC, headers, library revisions, cluster size, occupancy and shared-memory opt-in on the actual function.",
    "Publish verified revision and mode guarantees in the target. Keep full entry contracts separate. Check actual NVRTC or PTX build mode, toolkit minimum, static plus dynamic shared bytes, cluster divisibility, cooperative residency and dependent launch attributes. Coordinate a quiet point before compilation or capture that could stall an active exchange."
)]
pub fn open(config: Config, installed: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch!(
        "Use separate virtual ranges for weights, state and workspace where VMM is supported. Share one physical budget."
    )
}

#[spec(
    "Capture is optional. A miss must allow direct submission without guessing future paths or executing twice."
)]
#[ensures("Never invalidate peer guarantees or mutate bindings of an in-flight replay.")]
pub fn select(
    graph: &CommandGraph,
    kernels: &[program::Kernel],
    bindings: &[Bound],
    cached: Option<Recording>,
) -> Result<Path, Error> {
    sketch! { r#"
        Check context, the exact ordered kernel table, graph, alignment, addresses, offsets, scalar values and lifetime dependencies.
        Patch safe changes. On a miss run directly and consider recording frequent graphs within budget.
        Prefer building the graph from known commands. Capture opaque library launches only where safe.
        Coordinate collective changes before recording. Evict idle recordings without pinning movable buffers.
    "# }
}

#[spec(
    "Advertise the actual storage layout and scratch requirements of each native implementation."
)]
pub fn native(target: &Target, layouts: &[Layout]) -> Vec<Entry> {
    sketch!(
        "List compatible candidates. Only the opened device can confirm the installed revisions. Do not choose a graph cover."
    )
}
