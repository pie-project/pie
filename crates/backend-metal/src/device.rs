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
pub use ctx::land_fills_late;
#[cfg(feature = "fault-injection")]
pub(crate) use ctx::late_fills;
pub use ctx::{Context, CoresFrom, Pending, RESIDENT_PER_CORE, present, reservations};
#[cfg(feature = "fault-injection")]
pub use ctx::{fail_next_frame, lose_next_frame, refuse_buffers_from};
#[cfg(all(target_vendor = "apple", feature = "fault-injection"))]
pub use ctx::{hold_next_frame, release_held_frame, release_held_frame_after};
pub use elastic::Arena as ElasticArena;
#[cfg(target_vendor = "apple")]
pub use elastic::Elastic;
pub use handles::{Binding, Handles};
pub use library::Pipelines;
#[cfg(target_vendor = "apple")]
pub use sparse::Sparse;
