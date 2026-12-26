#![cfg(feature = "device")]
//! On the card: a conv reflecting every axis, and one reflecting only past its
//! far sides (`pad_back` alone), alike at stride 2, against torch's answers
//! (the host's test's tables, its every-axis case at pads keeping the
//! extent); and a clip with a reflected side as wide as its axis is refused
//! before it fires. Without the clips a load lays mirrored, the first two
//! fail at load.

use crate::common::bf16_bits;
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, PadMode};

const C_IN: usize = 2;
const C_OUT: usize = 1;

/// Torch's `conv3d` over `F.pad(x, (2, 0, 0, 2, 1, 1), mode="reflect")` of a
/// `3x4x3` clip, taps `3x3x3`, `[t, h, w, c]`: time reflected front and back,
/// height behind alone and width in front alone, each axis padded `k - 1` in
/// all. (The host's case pads past that, a grid grown, which CUDA carves no
/// rows for whatever its pads read: [`poem_ir::GridRule::row_scale`].)
const EVERY: [f32; 36] = [
    -18.0, 13.0, -7.0, -8.0, -2.0, 3.0, 7.0, -7.0, -2.0, -8.0, -2.0, 3.0, -13.0, 8.0, -2.0, -8.0,
    3.0, -2.0, -8.0, -2.0, 3.0, -8.0, 3.0, -2.0, -13.0, 13.0, -7.0, -18.0, 8.0, -2.0, -18.0, 8.0,
    -7.0, -18.0, 8.0, -2.0,
];
/// Torch's `conv3d` over `F.pad(x, (0, 1, 0, 2), mode="reflect")` of a `1x4x3`
/// clip, taps `1x3x3`.
const BACK: [f32; 8] = [1.0, 4.0, 1.0, -1.0, 6.0, -6.0, 1.0, -1.0];
/// Torch's `conv3d` at stride `[1, 2, 2]` over `F.pad(x, (0, 1, 0, 1),
/// mode="reflect")` of a `1x6x7` clip, taps `1x3x3`: a downsampling's read.
/// The height is even, and its last window reads the row reflected behind;
/// the width is odd, and its last window ends at the edge, reading none.
const STRIDED: [f32; 9] = [1.0, 1.0, 1.0, 1.0, 1.0, -4.0, -4.0, 1.0, -4.0];

struct Reflect {
    w: Weight,
    shape: ConvShape,
}

impl ForwardHybrid for Reflect {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::Bf16, InputAxis::Voxel, C_IN as u32, None);
        let (y, to) = conv::conv3d(&x, &g, &self.w, None, self.shape, None);
        poem::output("y", &y, Some(&to));
    }
}

fn every() -> Reflect {
    let shape = ConvShape::conv3d([3, 3, 3], [1, 1, 1], [1, 0, 2])
        .pad_back([1, 2, 0])
        .time_pad(PadMode::Reflect)
        .space_pad(PadMode::Reflect);
    reflect(shape, 27)
}

fn back() -> Reflect {
    let shape = ConvShape::conv3d([1, 3, 3], [1, 1, 1], [0, 0, 0])
        .pad_back([0, 2, 1])
        .space_pad(PadMode::Reflect);
    reflect(shape, 9)
}

fn strided() -> Reflect {
    let shape = ConvShape::conv3d([1, 3, 3], [1, 2, 2], [0, 0, 0])
        .pad_back([0, 1, 1])
        .space_pad(PadMode::Reflect);
    reflect(shape, 9)
}

fn reflect(shape: ConvShape, taps: u32) -> Reflect {
    let w = Weight::sym(
        "w",
        [C_OUT as u64, C_IN as u64 * u64::from(taps)],
        Dtype::Bf16,
    )
    .conv_taps_major(C_IN as u32, taps);
    Reflect { w, shape }
}

fn bf16_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| bf16_bits(v).to_le_bytes())
        .collect()
}

/// The model's answer to one clip, or the words it refuses it in.
fn fire(model: &Reflect, taps: usize, clip: [u32; 3]) -> Result<Vec<f32>, String> {
    // A directory of this call's own: the tests of one process fire beside
    // each other, and each clears its directory before it writes.
    static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let call = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("pie-reflect-{}-{call}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("w.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    let weight = (0..C_OUT * C_IN * taps).map(|n| {
        let (o, i, tap) = (n / (C_IN * taps), n / taps % C_IN, n % taps);
        ((o + 2 * i + tap) % 3) as f32 - 1.0
    });
    writer
        .add(
            "w",
            vec![C_OUT as u64, (C_IN * taps) as u64],
            ztensor::Leaf::BF16,
            &bf16_bytes(weight),
        )
        .expect("the weight");
    writer.finish().expect("the container closes");

    let trace = trace_hybrid("reflect", model, Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        b.read_own(&model.w).expect("the weight reads");
        b.build().expect("the contract builds")
    };
    drop(source);
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(256, 4)),
        knobs: Knobs {
            pin: Some((Graphs::Off, Some(Recording::Off))),
            ..Knobs::default()
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the model loads");
    shell.open(0).expect("slot 0 opens");
    let voxels = (clip[0] * clip[1] * clip[2]) as usize;
    let payload = bf16_bytes((0..voxels * C_IN).map(|n| (n % 5) as f32 - 2.0));
    let tokens = [0u32];
    let lanes = [Seated::of(Lane {
        slot: 0,
        word: 0,
        tokens: &tokens,
    })];
    let boxes = [clip];
    let fired = [Clips {
        lane: 0,
        clips: &boxes,
        payload: &payload,
        input: 0,
    }];
    let answered = shell.fire_voxels(&lanes, &fired).map_err(|e| e.to_string());
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    answered.map(|a| a[0].0.clone())
}

fn answers(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 0.02 * w.abs().max(1.0), "{got:?}");
    }
}

#[test]
fn a_conv_reflecting_every_axis_answers_what_torch_answers() {
    if !crate::common::require_device() {
        return;
    }
    answers(
        &fire(&every(), 27, [3, 4, 3]).expect("the model fires"),
        &EVERY,
    );
}

#[test]
fn a_conv_reflecting_past_its_far_sides_alone_answers_what_torch_answers() {
    if !crate::common::require_device() {
        return;
    }
    answers(
        &fire(&back(), 9, [1, 4, 3]).expect("the model fires"),
        &BACK,
    );
}

#[test]
fn a_conv_striding_over_a_side_reflected_behind_answers_what_torch_answers() {
    if !crate::common::require_device() {
        return;
    }
    answers(
        &fire(&strided(), 9, [1, 6, 7]).expect("the model fires"),
        &STRIDED,
    );
}

#[test]
fn a_clip_with_a_reflected_side_as_wide_as_its_axis_is_refused_before_it_fires() {
    if !crate::common::require_device() {
        return;
    }
    // The height reflects 2 behind a clip 2 high: torch refuses it.
    let why = fire(&back(), 9, [1, 2, 3]).expect_err("a clip it can't mirror");
    assert!(why.contains("height") && why.contains("2 long"), "{why}");
}
