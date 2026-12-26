//! On the host: a conv reflecting every axis, and one reflecting only past its
//! far sides (`pad_back` alone), alike at stride 2, against torch's `conv3d`
//! over `F.pad(x, ..., mode="reflect")`; and a clip with a reflected side as
//! wide as its axis is refused, as torch refuses it.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::{InputAxis, PadMode};

const C_IN: usize = 2;
const C_OUT: usize = 1;

/// Torch's `conv3d` over `F.pad(x, (2, 1, 1, 2, 1, 1), mode="reflect")` of a
/// `3x4x3` clip, taps `3x3x3`, `[t, h, w, c]`.
const EVERY: [f32; 60] = [
    -33.0, 18.0, -2.0, 17.0, -18.0, 13.0, -7.0, 12.0, -8.0, -2.0, 3.0, 7.0, 7.0, -7.0, -2.0, 2.0,
    -8.0, -2.0, 3.0, 7.0, -13.0, 13.0, -7.0, 7.0, -13.0, 8.0, -2.0, 7.0, -8.0, 3.0, -2.0, 7.0,
    -8.0, -2.0, 3.0, 7.0, -8.0, 3.0, -2.0, 7.0, -13.0, 13.0, -2.0, 2.0, -13.0, 13.0, -7.0, 7.0,
    -18.0, 8.0, -2.0, 12.0, -18.0, 8.0, -7.0, 17.0, -18.0, 8.0, -2.0, 12.0,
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
    let shape = ConvShape::conv3d([3, 3, 3], [1, 1, 1], [1, 1, 2])
        .pad_back([1, 2, 1])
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

fn run(model: &Reflect, taps: usize, clip: [u32; 3]) -> Result<Vec<f32>, String> {
    let trace = poem::trace_hybrid("reflect", model, Platform::Cuda);
    let weight: Vec<f32> = (0..C_OUT * C_IN * taps)
        .map(|n| {
            let (o, i, tap) = (n / (C_IN * taps), n / taps % C_IN, n % taps);
            ((o + 2 * i + tap) % 3) as f32 - 1.0
        })
        .collect();
    let mut forward = Forward::new(trace, None, &|name: &str, _: usize| {
        if name == "w" {
            weight.clone()
        } else {
            Vec::new()
        }
    })
    .expect("the weight loads");
    let voxels = (clip[0] * clip[1] * clip[2]) as usize;
    let x = (0..voxels * C_IN).map(|n| (n % 5) as f32 - 2.0).collect();
    let outs = forward
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: 0,
                rows: voxels,
                clip: Some(clip),
            }],
            inputs: vec![("voxels", x)],
            tokens: Vec::new(),
        })
        .map_err(|e| e.to_string())?;
    match &outs.iter().find(|o| o.name == "y").expect("a `y`").values {
        Values::F32(y) => Ok(y.clone()),
        Values::I32(_) => panic!("`y` is a float output"),
    }
}

fn answers(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{got:?}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 0.02 * w.abs().max(1.0), "{got:?}");
    }
}

#[test]
fn a_conv_reflecting_every_axis_answers_what_torch_answers() {
    answers(
        &run(&every(), 27, [3, 4, 3]).expect("the step runs"),
        &EVERY,
    );
}

#[test]
fn a_conv_reflecting_past_its_far_sides_alone_answers_what_torch_answers() {
    answers(&run(&back(), 9, [1, 4, 3]).expect("the step runs"), &BACK);
}

#[test]
fn a_conv_striding_over_a_side_reflected_behind_answers_what_torch_answers() {
    answers(
        &run(&strided(), 9, [1, 6, 7]).expect("the step runs"),
        &STRIDED,
    );
}

#[test]
fn a_clip_with_a_reflected_side_as_wide_as_its_axis_is_refused() {
    // The height reflects 2 behind a clip 2 high: torch refuses it.
    let why = run(&back(), 9, [1, 2, 3]).expect_err("a clip it can't mirror");
    assert!(why.contains("height") && why.contains("2 long"), "{why}");
}
