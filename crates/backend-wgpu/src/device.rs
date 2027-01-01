#[cfg(feature = "wgpu")]
pub mod alloc;
#[cfg(feature = "wgpu")]
pub mod ctx;
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub mod host;
#[cfg(feature = "wgpu")]
pub(crate) mod making;
#[cfg(feature = "wgpu")]
pub mod memory;
#[cfg(feature = "wgpu")]
mod pace;
#[cfg(feature = "wgpu")]
pub mod pipelines;
#[cfg(feature = "wgpu")]
mod shuffles;

#[cfg(feature = "wgpu")]
pub use alloc::{Buffer, FileWriter, Memory};
#[cfg(feature = "wgpu")]
pub use ctx::{
    Context, Enabled, Frame, Handed, OnDone, Pending, Stamps, present, request, request_device,
    reservations, wanted_features,
};
#[cfg(feature = "wgpu")]
pub use pipelines::{Pipeline, Pipelines};

#[cfg(not(feature = "wgpu"))]
mod stub;

#[cfg(not(feature = "wgpu"))]
pub mod ctx {
    pub use super::stub::{
        Context, Enabled, Frame, Handed, OnDone, Pending, Stamps, present, reservations,
    };
}
#[cfg(not(feature = "wgpu"))]
pub mod alloc {
    pub use super::stub::{Buffer, FileWriter, Memory};
}
#[cfg(not(feature = "wgpu"))]
pub mod pipelines {
    pub use super::stub::{Pipeline, Pipelines};
}

#[cfg(not(feature = "wgpu"))]
pub use stub::{
    Buffer, Context, Enabled, FileWriter, Frame, Handed, Memory, OnDone, Pending, Pipeline,
    Pipelines, Stamps, present, reservations,
};

/// The shared engine's view of this API.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Api;

mod gpu;
