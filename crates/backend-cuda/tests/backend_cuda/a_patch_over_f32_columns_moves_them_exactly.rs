#![cfg(feature = "device")]

//! A patch moves f32 columns as they are: a clip's f32 voxels, patched
//! into blocks of `R` and back, answer every value exactly, values a bf16
//! would round among them.

use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

const R: [u32; 3] = [1, 2, 2];
const C: u32 = 3;
const BOX: [u32; 3] = [2, 4, 6];

/// The clip patched into blocks of `R` and back.
struct Patched;

impl ForwardHybrid for Patched {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::F32, InputAxis::Voxel, C, None);
        let (p, gp) = conv::pixel_unshuffle(&x, &g, R);
        let (y, gy) = conv::pixel_shuffle(&p, &gp, R);
        poem::output("voxels", &y, Some(&gy));
    }
}

#[test]
fn a_patch_over_f32_columns_moves_them_exactly() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-patch-f32-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let trace = trace_hybrid("patch-f32", &Patched, Platform::Cuda);
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, Platform::Cuda)
            .build()
            .expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(256, 1)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("an f32 patch binds");
    shell.open(0).expect("slot 0 opens");

    let [t, h, w] = BOX.map(|d| d as usize);
    let c = C as usize;
    // 1 + k/1000: past 1, a bf16 rounds each
    let x: Vec<f32> = (0..t * h * w * c)
        .map(|k| 1.0 + k as f32 / 1000.0)
        .collect();
    let payload: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let clips = [Clips {
        lane: 0,
        input: 0,
        clips: &[BOX],
        payload: &payload,
    }];
    let answered = shell.fire_voxels(&lanes, &clips).expect("the patch fires");
    let (got, _) = &answered[0];

    assert_eq!(got, &x, "the clip, patched and back");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
