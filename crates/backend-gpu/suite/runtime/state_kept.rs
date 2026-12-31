//! A load keeps half of the room for its state where its lanes hold some
//! between their fires, and where its state is a prompt encoder's alone, let
//! go of with the pass that fills it, a pass's worth: the voxel ceiling takes
//! the rest, and nothing else the load has moves. No device is opened.

use backend_gpu::named::Facts;
use backend_gpu::serve::Seats;
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, StateRows, fact, trace_hybrid};
use poem_compiler::VoxelLadder;

use super::declared_context::{Layer, layer_stored};
use crate::backend;

/// The attention layer beside a sound, a reading each.
struct LayerAndSound;

impl ForwardHybrid for LayerAndSound {
    fn states(&self) -> StateRows {
        Layer.states()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "hear"]);
        let sound = inputs.on(fact::switch_is("reading", "hear"));
        Layer.forward(inputs.on(fact::switch_is("reading", "text")));
        let mut x = sound.input("sound", Dtype::F32, InputAxis::Voxel, 1, None);
        // (computed wide, as a decoder does: what a fire holds of a sample is
        // its arena's, not the planes it is read and read back through)
        while x.width() < 32 {
            x = gather::concat_cols(&[&x, &x]);
        }
        let x = gather::slice(&elemwise::add(&x, &x), 0, 1);
        poem::output("heard", &x, Some(&sound.grid()));
    }
}

/// What a load of it serves on `device`, which holds `taken` bytes more once
/// the load is named, its state its prompts' (`prompts`) or a conversation's,
/// of a model that declares `declared`.
fn seats(prompts: bool, device: (Facts, u64), declared: Option<u32>) -> Result<Seats, String> {
    let mut trace = trace_hybrid("kept", &LayerAndSound, backend::PLATFORM);
    assert!(!trace.facts.prompt_state, "no program of the kind says so");
    trace.facts.prompt_state = prompts;
    let sound = Some(VoxelLadder::new(0, 1));
    layer_stored().seats(trace, sound, device, 1024, declared)
}

/// A device of `mib` MiB, no more held by the time the load is raised.
fn of(mib: u64) -> (Facts, u64) {
    (Facts::roomy().of_capacity(mib << 20), 0)
}

/// What a load has beside its voxel ceiling.
fn beside(seats: &Seats) -> (u32, u32, u32) {
    (seats.context, seats.top, seats.lanes)
}

#[test]
fn a_ceiling_takes_what_a_prompt_s_state_leaves_and_nothing_else() {
    for mib in [256, 1024] {
        let [chat, prompts] = [false, true].map(|own| seats(own, of(mib), None).expect("a load"));
        assert!(
            u64::from(prompts.voxels) * 4 >= u64::from(chat.voxels) * 5,
            "{mib} MiB: {} voxel rows, {} beside a conversation's half",
            prompts.voxels,
            chat.voxels
        );
        assert_eq!(beside(&prompts), beside(&chat), "{mib} MiB");
    }
}

/// The ceiling is the default context's, whatever the model declares: a longer
/// one is served of what a prompt's state and the ceiling leave.
#[test]
fn a_prompt_s_ceiling_is_the_default_context_s() {
    let declared = Some(32_768);
    for mib in [256, 1024] {
        let chat = seats(false, of(mib), declared).expect("a load");
        assert_eq!(chat.context, 32_768, "{mib} MiB seats it beside others");
        let [today, prompts] =
            [None, declared].map(|declared| seats(true, of(mib), declared).expect("a load"));
        assert_eq!(prompts.voxels, today.voxels, "{mib} MiB");
        assert_eq!((prompts.top, prompts.lanes), (today.top, today.lanes));
        assert!(prompts.context >= today.context, "{mib} MiB");
    }
}

/// Less room at the raise than at the naming, a driver's for its pipelines: a
/// load that stood at the half stands, with all it has there.
#[test]
fn a_ceiling_gives_the_half_back_where_the_device_holds_more_by_then() {
    let mut given_back = 0;
    for taken in (0..=7).map(|parts| parts * (16 << 20)) {
        let device = || (of(256).0, taken);
        let [chat, prompts] = [false, true].map(|own| seats(own, device(), None));
        let Ok(chat) = chat else { continue };
        let prompts = prompts.unwrap_or_else(|why| panic!("{} MiB more: {why}", taken >> 20));
        assert_eq!(beside(&prompts), beside(&chat), "{} MiB more", taken >> 20);
        assert!(prompts.voxels >= chat.voxels, "{} MiB more", taken >> 20);
        given_back += u32::from(taken > 0 && prompts.voxels == chat.voxels);
    }
    assert!(given_back > 0, "some load goes back to the half");
}
