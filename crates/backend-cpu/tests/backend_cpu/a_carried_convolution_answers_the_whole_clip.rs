//! A causal convolution that keeps its last frames between fires answers, a
//! clip cut into fires beside another of its own size, what one that keeps
//! none answers over the clip whole.

use backend_cpu::Forward;
use backend_cpu::forward::{Fire, StreamLane, StreamStep, Values};
use poem::ops::conv::{self, ConvShape};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::{InputAxis, PadMode};

const C: usize = 2;
const KEPT: usize = 2;
const PLANES: [[u32; 2]; 2] = [[3, 4], [2, 5]];
/// Each fire's frames of each clip: fewer than are kept, as many, and more.
const FIRES: [[u32; 2]; 3] = [[1, 3], [2, 1], [3, 1]];

struct Carried(bool);

impl ForwardHybrid for Carried {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        rows.state("frames", [(KEPT * 12) as u64, C as u64], Dtype::F32);
        rows
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("voxels", Dtype::F32, InputAxis::Voxel, C as u32, None);
        let w = Weight::sym("w", [3, (C * 27) as u64], Dtype::F32).conv_taps_major(C as u32, 27);
        let shape = ConvShape::conv3d([3; 3], [1; 3], [0, 1, 1]).causal_pad(2, PadMode::Zero);
        let cache = self.0.then(|| inputs.state("frames"));
        let (y, to) = conv::conv3d(&x, &g, &w, None, shape, cache);
        poem::output("y", &y, Some(&to));
    }
}

fn drawn(_: &str, n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 37) % 61) as f32 - 30.0).collect()
}

/// Each clip's answer, cut into `fires`.
fn run(carried: bool, fires: &[[u32; 2]]) -> [Vec<f32>; 2] {
    let trace = poem::trace_hybrid("carried", &Carried(carried), Platform::Cuda);
    let word = trace.facts.word(&poem_ir::Request::new(1, false));
    let mut forward = Forward::new(trace, None, &drawn).expect("the forward builds");
    let (mut out, mut done) = ([vec![], vec![]], [0; 2]);
    for (at, frames) in fires.iter().enumerate() {
        let (mut lanes, mut fed, mut made) = (vec![], vec![], [0; 2]);
        for clip in 0..2 {
            let [h, w] = PLANES[clip];
            let rows = |frames: u32| (frames * h * w) as usize;
            let whole = drawn("", rows(6) * C);
            fed.extend_from_slice(&whole[rows(done[clip]) * C..][..rows(frames[clip]) * C]);
            made[clip] = rows(frames[clip]) * 3;
            done[clip] += frames[clip];
            lanes.push(StreamLane {
                word,
                rows: 1,
                clip: Some([frames[clip], h, w]),
            });
        }
        let step = StreamStep {
            lanes,
            inputs: vec![("voxels", fed)],
            tokens: vec![0; 2],
        };
        let positions = [at as i32; 2];
        let fire = Fire {
            positions: Some(&positions),
            ..Fire::default()
        };
        let got = forward.stream_fire(&step, &fire).expect("the fire runs");
        let Values::F32(y) = &got[0].values else {
            panic!("floats are read out");
        };
        let (first, second) = y.split_at(made[0]);
        out[0].extend_from_slice(first);
        out[1].extend_from_slice(second);
    }
    out
}

#[test]
fn a_carried_convolution_answers_the_whole_clip() {
    let whole = std::array::from_fn(|clip| FIRES.iter().map(|fire| fire[clip]).sum());
    assert_eq!(run(true, &FIRES), run(false, &[whole]));
}
