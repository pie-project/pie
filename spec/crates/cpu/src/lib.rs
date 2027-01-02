//! CPU execution and vector operations.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use command::CommandGraph;
use device::{Device, Error};
use program::Entry;

pub struct Config {
    pub threads: usize,
    pub budget_bytes: u64,
}

/// Open the selected device and derive [target::cpu::Target] from the live context.
#[spec(
    "Confirm offline code assumptions against this process before use. Probe the execution ISA and OS-enabled vector state across eligible cores. Host codec dispatch is independent. Never widen a stored weight implicitly.",
    "Publish microkernel contracts including vector features. Keep the reference evaluator independent."
)]
pub fn open(config: Config, routines: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch!(
        "Map immutable weights, page retained state and reuse arenas for temporary work. Bind the supplied thread pool size."
    )
}

#[spec(
    "Compile CLIF to native code on demand without requiring LLVM. Honor every selected routine and dependency."
)]
pub fn distribute(
    graph: &CommandGraph,
    tiles: u64,
    threads: usize,
) -> Result<Vec<std::ops::Range<u64>>, Error> {
    sketch!(
        "Assign disjoint tile ranges to workers. Include the final partial vector and avoid splitting ordered reductions."
    )
}
