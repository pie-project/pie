//! A program's readings each cut their clips by the token patch they read, and
//! one that reads none leaves its clip whole: VGGT patches a picture by 14 and
//! then resizes a plane of 37 by 37 patches. Over a dry
//! device: the fires are staged and lowered, none is run.

use std::path::Path;

use backend_xla::dit::Clips;
use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell};
use poem::{Dtype, Platform, Request};

#[test]
fn a_reading_of_no_patches_takes_its_clip_whole() {
    let name = "vggt";
    let trace = poem_compiler::catalog::trace_of(name, Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let facts = trace.facts.clone();
    let inputs: Vec<String> = trace.inputs.iter().map(|held| held.name.clone()).collect();
    let voxels = poem_compiler::VoxelLadder::of(&trace, None, None, 8);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let mut shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(8, 2608),
            patches: None,
            page_size: 16,
            context: 2048,
            slots: 8,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        voxels,
        false,
    )
    .unwrap_or_else(|why| panic!("{name} loads: {why}"));
    for (reading, input, clip) in [
        ("patch", "pixels", [1, 518, 518]),
        ("depth", "pyramid", [1, 37, 37]),
    ] {
        let rows = if reading == "patch" { 37 * 37 } else { 1 };
        let decls = shell.input_decls();
        let decl = decls.iter().find(|decl| decl.name == input);
        let decl = decl.expect("the program reads it");
        let element = if decl.dtype == Dtype::Bf16 { 2 } else { 4 };
        let voxels = clip.iter().product::<u32>();
        let payload = vec![0u8; (voxels * decl.width * element) as usize];
        let tokens = vec![0; rows as usize];
        let word = facts.word(&Request::new(rows, false).switched("reading", reading));
        let lane = Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot: 0,
                word,
                tokens: &tokens,
            })
        };
        let clips = Clips {
            lane: 0,
            clips: &[clip],
            payload: &payload,
            input: inputs.iter().position(|held| held == input).unwrap() as u32,
        };
        shell
            .fire_full_with(&[lane], &[clips])
            .unwrap_or_else(|why| panic!("{reading} fires: {why}"));
    }
}
