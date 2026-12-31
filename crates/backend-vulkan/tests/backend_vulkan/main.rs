//! The shared GPU suite (`crates/backend-gpu/suite`) on the first Vulkan
//! device (a software one such as lavapipe will do).

#![cfg(feature = "vulkan")]

/// What the suite takes from this backend.
mod backend {
    pub use backend_gpu::serve::{Clips, Lane};
    pub use backend_vulkan::api::DeviceBoot;
    pub use backend_vulkan::device::{Api, Buffer, Context, Pipelines};
    pub use backend_vulkan::encode::Sink;

    pub type Handles = backend_gpu::Handles<Api>;
    pub type Shell = backend_gpu::serve::Shell<Api>;
    pub type Boot<'a> = backend_gpu::serve::Boot<'a, Api>;
    pub type Seated<'a> = backend_gpu::serve::Seated<'a, Api>;
    /// The backend's engine.
    pub type Engine = backend_gpu::api::Gpu<Api>;

    /// Every frame this thread waits on from here timed by the device's
    /// timestamps (`on`), or no longer.
    pub fn watch_frames(on: bool) {
        backend_vulkan::encode::profile_kernels(on);
        let _ = backend_vulkan::encode::take_longest_frame_span_ns();
    }

    /// The longest device span of a frame this thread waited on since
    /// [`watch_frames`]; `None` where the backend times none.
    pub fn longest_frame_ns() -> Option<u64> {
        Some(backend_vulkan::encode::take_longest_frame_span_ns())
    }

    pub const NAME: &str = "vulkan";
    pub const PLATFORM: poem::Platform = poem::Platform::Vulkan;
    /// Kernels compile to SPIR-V: the register-tiled and cooperative-matrix
    /// rungs, and the subgroup tiers everywhere, are its own.
    pub const SPIRV: bool = true;

    /// Where the logits gates write their rows, keep their fixtures, and
    /// read the pool's chunk size.
    pub const LOGITS: &str = "PIE_VK_LOGITS";
    pub const FIXTURES: &str = "PIE_VK_FIXTURES";
    pub const CHUNK: &str = "PIE_VK_CHUNK";

    /// What a test's load takes: the whole device.
    pub const ALLOWANCE: engine::Allowance = engine::Allowance::WHOLE;

    /// `boot` for the device `PIE_VK_VIEW_ALIGN` states, where it is set: one
    /// that asks that many bytes of where a storage view starts.
    pub fn asked_of(boot: DeviceBoot) -> DeviceBoot {
        let view_align = std::env::var("PIE_VK_VIEW_ALIGN").ok();
        DeviceBoot {
            view_align: view_align.map(|said| said.parse().expect("a count of bytes")),
            ..boot
        }
    }

    /// The narrowest subgroup the device runs.
    pub fn subgroup(device: &Context) -> u32 {
        device.chip().subgroup
    }

    pub fn coopmat(device: &Context) -> bool {
        device.chip().coopmat
    }

    pub fn coopmat_bf16(device: &Context) -> bool {
        device.chip().coopmat_bf16
    }

    /// The device profile's moe tile rows and sorted rows for `pairs` routes
    /// over `experts`, and its sort's lanes.
    pub fn moe_rows(device: &Context, pairs: u32, experts: u32) -> (u32, u32, u32) {
        use backend_gpu::backend::Tactics as _;
        let (profile, _) = backend_vulkan::chip::resolve(&device.chip(), None);
        let tuning =
            backend_vulkan::tuning::Tuning::new(profile, backend_vulkan::tuning::Limits::ASSUMED);
        (
            tuning.moe_tile_rows(pairs, experts),
            tuning.moe_sorted_rows(pairs, experts),
            tuning.sort_lanes(),
        )
    }

    /// The tuning of a device whose rates are committed, none open.
    pub fn tuning() -> backend_vulkan::tuning::Tuning {
        tuning_of("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)")
    }

    /// The tuning a load resolves on the device so named.
    pub fn tuning_of(device: &str) -> backend_vulkan::tuning::Tuning {
        let facts = profile::Facts::of(backend_vulkan::chip::registry());
        let (profile, _) = backend_vulkan::chip::resolve_facts(device, &facts, None);
        backend_vulkan::tuning::Tuning::new(profile, backend_vulkan::tuning::Limits::ASSUMED)
    }

    /// The tactic a load on `device` attends heads `head_dim` wide by.
    pub fn sdpa(device: &Context, head_dim: u32) -> backend_gpu::kernels_slang::attn::sdpa::Tactic {
        use backend_gpu::backend::Tactics as _;
        use backend_gpu::serve::Serve as _;
        let (profile, _) = backend_vulkan::chip::resolve(&device.chip(), None);
        backend_vulkan::tuning::Tuning::new(profile, device.limits())
            .sdpa(Api::tier(device), head_dim)
    }
}

/// A test of a SPIR-V-only form: it runs here.
macro_rules! spirv_only {
    ($test:item) => {
        $test
    };
}

#[path = "../../../backend-gpu/suite/attn/mod.rs"]
mod attn;
#[path = "../../../backend-gpu/suite/coded.rs"]
mod coded;
#[path = "../../../backend-gpu/suite/collective/mod.rs"]
mod collective;
#[path = "../../../backend-gpu/suite/conv/mod.rs"]
mod conv;
mod deferred_passes;
mod dense_tier;
mod descriptor_stock;
#[path = "../../../backend-gpu/suite/elemwise/mod.rs"]
mod elemwise;
mod fills_verified;
#[path = "../../../backend-gpu/suite/folds.rs"]
mod folds;
#[path = "../../../backend-gpu/suite/forks.rs"]
mod forks;
#[path = "../../../backend-gpu/suite/gather/mod.rs"]
mod gather;
#[path = "../../../backend-gpu/suite/gpu.rs"]
mod gpu;
#[path = "../../../backend-gpu/suite/linear/mod.rs"]
mod linear;
#[path = "../../../backend-gpu/suite/model_logits.rs"]
mod model_logits;
#[path = "../../../backend-gpu/suite/named.rs"]
mod named;
#[path = "../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;
#[path = "../../../backend-gpu/suite/pageless.rs"]
mod pageless;
#[path = "../../../backend-gpu/suite/paired.rs"]
mod paired;
mod rates_bound;
mod replay;
#[path = "../../../backend-gpu/suite/runtime/mod.rs"]
mod runtime;
#[path = "../../../backend-gpu/suite/sampling/mod.rs"]
mod sampling;
#[path = "../../../backend-gpu/suite/served.rs"]
mod served;
#[path = "../../../backend-gpu/suite/ssm/mod.rs"]
mod ssm;
