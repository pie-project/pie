pub mod alloc;
pub mod ctx;
pub mod elastic;
pub mod handles;
pub(crate) mod host_service;
#[cfg(target_vendor = "apple")]
pub(crate) mod iokit;
pub mod library;
mod models;
#[cfg(target_vendor = "apple")]
pub mod sparse;

pub use alloc::Buffer;
#[cfg(feature = "fault-injection")]
pub use ctx::fail_next_frame;
pub use ctx::{Context, CoresFrom, Pending, RESIDENT_PER_CORE, present, reservations};
#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
pub use ctx::{hold_next_frame, release_held_frame, release_held_frame_after};
pub use elastic::Arena as ElasticArena;
#[cfg(target_vendor = "apple")]
pub use elastic::Elastic;
pub use handles::{Binding, Handles};
pub use library::Pipelines;
#[cfg(target_vendor = "apple")]
pub use sparse::Sparse;

#[derive(Clone, Copy)]
pub(crate) struct GpuMemory {
    pub(crate) allocated: Option<u64>,
    pub(crate) in_use: Option<u64>,
    pub(crate) this_process: u64,
}

impl GpuMemory {
    pub(crate) fn read(device: &Context) -> Self {
        #[cfg(target_vendor = "apple")]
        let [allocated, in_use] =
            iokit::gpu_memory_stats([c"Alloc system memory", c"In use system memory"]);
        #[cfg(not(target_vendor = "apple"))]
        let [allocated, in_use] = [None; 2];
        Self {
            allocated,
            in_use,
            this_process: device.allocated(),
        }
    }

    pub(crate) fn others(self) -> u64 {
        let allocated = self.allocated.unwrap_or(0);
        let own = self.this_process;
        self.in_use.unwrap_or(allocated.saturating_sub(own))
    }
}
