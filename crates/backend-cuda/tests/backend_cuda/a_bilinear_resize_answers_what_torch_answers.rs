#![cfg(feature = "device")]
//! `conv.resize_bilinear` on the card: a 2 x 3 plane resized to twice its
//! extent, corners aligned, against torch's `interpolate` (the host's test's
//! table).

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::InputAxis;

struct Resize;

impl ForwardHybrid for Resize {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, 1, None);
        let to = conv::upsample_grid(&g, [1, 2, 2], false);
        let y = conv::resize_bilinear(&x, &g, &to, true);
        poem::output("y", &y, Some(&to));
    }
}

#[rustfmt::skip]
const ALIGNED: [f32; 24] = [
    0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 1.0, 1.4, 1.8, 2.4, 3.2, 4.0,
    2.0, 2.4, 2.8, 3.6, 4.8, 6.0, 3.0, 3.4, 3.8, 4.8, 6.4, 8.0,
];

#[test]
fn a_bilinear_resize_answers_what_torch_answers() {
    if !crate::common::require_device() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-bilinear-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    writer
        .add("__none__", vec![1], ztensor::Leaf::BF16, &[0u8; 2])
        .expect("a placeholder");
    writer.finish().expect("the container closes");

    let trace = trace_hybrid("bilinear", &Resize, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = poem::import::Builder::new(&source, 1, Platform::Cuda)
        .build()
        .expect("the contract builds");
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(256, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the resize loads");
    shell.open(0).expect("slot 0 opens");

    let payload: Vec<u8> = [0.0f32, 1.0, 2.0, 3.0, 4.0, 8.0]
        .iter()
        .flat_map(|&x| bf16_bits(x).to_le_bytes())
        .collect();
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let boxes = [[1u32, 2, 3]];
    let fired = [Clips {
        lane: 0,
        clips: &boxes,
        payload: &payload,
        input: 0,
    }];
    let answered = shell.fire_voxels(&lanes, &fired).expect("the resize fires");
    let (got, _) = &answered[0];
    assert_eq!(got.len(), ALIGNED.len());
    for (g, w) in got.iter().zip(ALIGNED) {
        assert!((g - w).abs() <= 0.02 * w.abs().max(1.0), "{got:?}");
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
