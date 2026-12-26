//! A program whose state is the frames its convolutions carry has its slots
//! fitted to the device's memory. The pass that sizes every load's staged
//! inputs runs on a device that states none.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Shell};
use poem::{Dtype, Platform};

/// A dry load of the Wan autoencoder, at `slots` where it states any.
fn load(slots: u32) -> backend_xla::Result<Shell> {
    let trace = poem_compiler::catalog::trace_of("wan2", Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let slots = poem_compiler::state_slots(slots, &trace, backend_xla::api::DEFAULT_STATE_SLOTS);
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 64);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(64, 2608),
            patches: None,
            page_size: 16,
            context: 4096,
            slots,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        voxels,
        false,
    )
}

#[test]
fn a_video_autoencoder_loads() {
    load(0).unwrap_or_else(|why| panic!("wan2 loads: {why}"));
}

#[test]
fn a_pool_past_its_chunks_numbers_is_refused() {
    let Err(why) = load(u32::MAX) else {
        panic!("a pool of 2^32 slots was laid");
    };
    assert!(why.to_string().contains("32-bit word"), "{why}");
}
