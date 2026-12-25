//! On the host: a depthwise conv along time whose taps are spaced 2 apart,
//! reading its first and last frames past both ends of the clip (time
//! padded "replicate" front and back, not causally), against the sum each
//! output frame is: each channel's taps over the frames it reads, a frame
//! past an end its edge frame. As an anti-aliased resampler's filter
//! reads a clip of sound.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::{InputAxis, PadMode};

const C: usize = 3;
const K: usize = 4;
const DILATION: usize = 2;
/// Frames read past the front and past the back.
const FRONT: usize = 2;
const BACK: usize = 4;
const T: usize = 9;

struct Filter(Weight);

impl ForwardHybrid for Filter {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, C as u32, None);
        let shape = ConvShape::conv3d([K as u32, 1, 1], [1, 1, 1], [FRONT as u32, 0, 0])
            .pad_back([BACK as u32, 0, 0])
            .time_pad(PadMode::Replicate)
            .dilated([DILATION as u32, 1, 1])
            .depthwise();
        let (y, to) = conv::conv3d(&x, &g, &self.0, None, shape, None);
        poem::output("y", &y, Some(&to));
    }
}

fn w(c: usize, k: usize) -> f32 {
    ((c + 2 * k) % 3) as f32 - 1.0
}

fn x(t: usize, c: usize) -> f32 {
    ((3 * t + c) % 7) as f32 - 3.0
}

#[test]
fn a_depthwise_conv_replicating_both_ends_of_time_answers_its_reference() {
    let weight = Weight::sym("w", [C as u64, K as u64], Dtype::Bf16);
    let trace = poem::trace_hybrid("replicate both ends", &Filter(weight), Platform::Cuda);
    let mut forward = Forward::new(trace, None, &|name: &str, _: usize| {
        if name == "w" {
            (0..C * K).map(|n| w(n / K, n % K)).collect()
        } else {
            Vec::new()
        }
    })
    .expect("the weight loads");
    let outs = forward
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: 0,
                rows: T,
                clip: Some([T as u32, 1, 1]),
            }],
            inputs: vec![("x", (0..T * C).map(|n| x(n / C, n % C)).collect())],
            tokens: Vec::new(),
        })
        .expect("the step runs");
    let got = match &outs.iter().find(|o| o.name == "y").expect("a `y`").values {
        Values::F32(y) => y.clone(),
        Values::I32(_) => panic!("`y` is a float output"),
    };
    // The clip and both pads, less the taps' spread, one frame a place the
    // kernel stands: 9 + 2 + 4 - 7 + 1 = 9, as many as the clip's (a
    // stride-1 conv keeping its extent), the first reading past the front
    // and the last past the back, the ends padded unalike.
    let frames = T + FRONT + BACK - ((K - 1) * DILATION + 1) + 1;
    assert_eq!(frames, T);
    let want: Vec<f32> = (0..frames * C)
        .map(|n| {
            let (t, c) = (n / C, n % C);
            (0..K)
                .map(|k| {
                    let at = (t + k * DILATION).saturating_sub(FRONT).min(T - 1);
                    w(c, k) * x(at, c)
                })
                .sum()
        })
        .collect();
    assert_eq!(got, want);
}
