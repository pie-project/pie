//! The shared GPU suite (`crates/backend-gpu/suite`) on the first wgpu
//! adapter (lavapipe through wgpu's Vulkan backend will do).

#![cfg(feature = "wgpu")]

/// What the suite takes from this backend.
mod backend {
    pub use backend_gpu::serve::{Clips, Lane};
    pub use backend_wgpu::api::DeviceBoot;
    pub use backend_wgpu::device::{Api, Buffer, Context, Pipelines};
    pub use backend_wgpu::encode::Sink;

    pub type Handles = backend_gpu::Handles<Api>;
    pub type Shell = backend_gpu::serve::Shell<Api>;
    pub type Boot<'a> = backend_gpu::serve::Boot<'a, Api>;
    pub type Seated<'a> = backend_gpu::serve::Seated<'a, Api>;
    /// The backend's engine.
    pub type Engine = backend_gpu::api::Gpu<Api>;

    /// wgpu times no frame apart from its own fires here: nothing to watch.
    pub fn watch_frames(_on: bool) {}

    /// `None`: wgpu keeps no longest frame span.
    pub fn longest_frame_ns() -> Option<u64> {
        None
    }

    pub const NAME: &str = "wgpu";
    pub const PLATFORM: poem::Platform = poem::Platform::Wgpu;
    /// Kernels compile to WGSL: no register-tiled or cooperative-matrix
    /// rung, and the subgroup tiers only where every subgroup is 32 lanes.
    pub const SPIRV: bool = false;

    /// Where the logits gates write their rows, keep their fixtures, and
    /// read the pool's chunk size.
    pub const LOGITS: &str = "PIE_WGPU_LOGITS";
    pub const FIXTURES: &str = "PIE_WGPU_FIXTURES";
    pub const CHUNK: &str = "PIE_WGPU_CHUNK";

    /// What a test's load takes: `[engine.memory] budget_device` is
    /// stated, so a test takes no more than this of a device it shares.
    pub const ALLOWANCE: engine::Allowance = engine::Allowance {
        budget: Some(8 << 30),
    };

    /// The narrowest subgroup the adapter runs (0 without subgroups).
    pub fn subgroup(device: &Context) -> u32 {
        device.chip().subgroup_min.unwrap_or(0)
    }

    pub fn coopmat(_: &Context) -> bool {
        false
    }

    /// The adapter profile's moe tile rows and sorted rows for `pairs`
    /// routes over `experts`, and its sort's lanes.
    pub fn moe_rows(device: &Context, pairs: u32, experts: u32) -> (u32, u32, u32) {
        use backend_gpu::backend::Tactics as _;
        let (profile, _) = backend_wgpu::chip::resolve(&device.chip(), None);
        let tuning = backend_wgpu::tuning::Tuning::new(profile);
        (
            tuning.moe_tile_rows(pairs, experts),
            tuning.moe_sorted_rows(pairs, experts),
            256,
        )
    }
}

/// A test of a SPIR-V-only form: reported skipped here.
macro_rules! spirv_only {
    ($test:item) => {
        #[ignore = "SPIR-V only: it folds through subgroups WGSL does not have"]
        $test
    };
}

#[path = "../../../backend-gpu/suite/attn/mod.rs"]
mod attn;
mod built_at_load;
#[path = "../../../backend-gpu/suite/collective/mod.rs"]
mod collective;
#[path = "../../../backend-gpu/suite/conv/mod.rs"]
mod conv;
mod deferred_passes;
#[path = "../../../backend-gpu/suite/elemwise/mod.rs"]
mod elemwise;
#[path = "../../../backend-gpu/suite/folds.rs"]
mod folds;
#[path = "../../../backend-gpu/suite/gather/mod.rs"]
mod gather;
#[path = "../../../backend-gpu/suite/gpu.rs"]
mod gpu;
#[path = "../../../backend-gpu/suite/linear/mod.rs"]
mod linear;
#[path = "../../../backend-gpu/suite/model_logits.rs"]
mod model_logits;
#[path = "../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;
mod outbox;
#[path = "../../../backend-gpu/suite/paired.rs"]
mod paired;
#[path = "../../../backend-gpu/suite/runtime/mod.rs"]
mod runtime;
#[path = "../../../backend-gpu/suite/sampling/mod.rs"]
mod sampling;
#[path = "../../../backend-gpu/suite/ssm/mod.rs"]
mod ssm;
