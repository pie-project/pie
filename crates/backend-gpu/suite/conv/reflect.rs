//! Served by the shell on the first device: a conv reflecting every axis, and
//! one reflecting only past its far sides (`pad_back` alone), alike at stride
//! 2, against torch's `conv3d` over `F.pad(x, ..., mode="reflect")`
//! (CUDA's test's numbers); and a clip with a reflected side as wide as
//! its axis refused before its fire, as torch refuses it.

use super::pads::{fire, near};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, StateRows, Weight};
use poem_ir::{InputAxis, PadMode};

const C_IN: usize = 2;
const C_OUT: usize = 1;

/// Torch's `conv3d` over `F.pad(x, (2, 0, 0, 2, 1, 1), mode="reflect")` of a
/// `3x4x3` clip, taps `3x3x3`, `[t, h, w, c]`: time reflected front and back,
/// height behind alone and width in front alone, each axis padded `k - 1` in
/// all, so the plane is the clip's size (a grid grown has no rows carved:
/// [`poem_ir::GridRule::row_scale`]).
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
        poem::output("pixels", &y, Some(&to));
    }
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

fn run(model: &Reflect, taps: usize, clip: [u32; 3]) -> Option<Result<Vec<f32>, String>> {
    let voxels = (clip[0] * clip[1] * clip[2]) as usize;
    let x: Vec<f32> = (0..voxels * C_IN).map(|n| (n % 5) as f32 - 2.0).collect();
    fire(model, Some(&model.w), [C_OUT, C_IN, taps], clip, &x)
}

#[test]
fn a_conv_reflecting_every_axis_answers_what_torch_answers() {
    let Some(got) = run(&every(), 27, [3, 4, 3]) else {
        return;
    };
    let got = got.expect("the model fires");
    assert!(got.len() >= EVERY.len(), "{got:?}");
    near(&got, EVERY);
}

#[test]
fn a_conv_reflecting_past_its_far_sides_alone_answers_what_torch_answers() {
    let Some(got) = run(&back(), 9, [1, 4, 3]) else {
        return;
    };
    let got = got.expect("the model fires");
    assert!(got.len() >= BACK.len(), "{got:?}");
    near(&got, BACK);
}

#[test]
fn a_conv_striding_over_a_side_reflected_behind_answers_what_torch_answers() {
    let Some(got) = run(&strided(), 9, [1, 6, 7]) else {
        return;
    };
    let got = got.expect("the model fires");
    assert!(got.len() >= STRIDED.len(), "{got:?}");
    near(&got, STRIDED);
}

#[test]
fn a_clip_with_a_reflected_side_as_wide_as_its_axis_is_refused() {
    // The height reflects 2 behind a clip 2 high: torch refuses it.
    let Some(got) = run(&back(), 9, [1, 2, 3]) else {
        return;
    };
    let why = got.expect_err("a clip it can't mirror");
    assert!(why.contains("height") && why.contains("2 long"), "{why}");
}
