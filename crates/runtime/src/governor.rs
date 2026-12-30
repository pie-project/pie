//! How much of the device's memory a deployment leaves to others, read from
//! its configuration. Holding the pool to it is the shard's
//! (`shard::vm_pool`).

pub use ::engine::pressure::{Yield, YieldOutOfRange};

/// The yield a load runs at, and the line its load log states it in. A
/// deployment's `[engine.memory] yield` is kept as configured; unset, it is
/// `0`: the pool holds the device budget the deployment states, and gives
/// none of it back to the system's pressure unless asked to.
#[must_use]
pub fn yield_for(configured: Option<Yield>) -> (Yield, String) {
    match configured {
        Some(yields) => (
            yields,
            format!("engine.memory.yield = {}: as configured", yields.share()),
        ),
        None => (
            Yield::NONE,
            "engine.memory.yield = 0: unset, the pool holds its budget".to_string(),
        ),
    }
}
