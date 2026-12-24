//! A convolution over f16 rows with an f16 bias, on the host, as torch runs
//! a half model's `Conv1d`: the sums land rounded to f16, then the bias adds
//! and the sum rounds to f16 again (the bias an f16 weight, added after the
//! convolution as `cudnn_convolution` then `add_` do), not once inside the
//! sums.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv::{self, ConvShape};
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::InputAxis;
use poem_loop::skeleton::round_f16;

const C: usize = 4;
const FRAMES: usize = 6;

struct Depthwise;

impl ForwardHybrid for Depthwise {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let g = inputs.grid();
        let x = inputs.input("x", Dtype::F32, InputAxis::Voxel, C as u32, None);
        let x = elemwise::cast(&x, Dtype::F16);
        let w = Weight::sym("w", [C as u64, 3], Dtype::F16).conv_taps_major(1, 3);
        let b = Weight::sym("b", [C as u64], Dtype::F16);
        let shape = ConvShape::conv3d([3, 1, 1], [1, 1, 1], [1, 0, 0]).depthwise();
        let (y, to) = conv::conv3d(&x, &g, &w, Some(&b), shape, None);
        poem::output("y", &elemwise::cast(&y, Dtype::F32), Some(&to));
    }
}

#[test]
fn an_f16_conv_adds_its_f16_bias_after_it_lands() {
    let trace = poem::trace_hybrid("half-conv", &Depthwise, Platform::Cuda);
    // Neither the rows nor the weights are held exactly at f16.
    let w: Vec<f32> = (0..C * 3).map(|i| (i as f32 * 0.71).sin() * 0.9).collect();
    let b: Vec<f32> = (0..C).map(|i| 0.1 + i as f32 * 0.07).collect();
    let x: Vec<f32> = (0..FRAMES * C)
        .map(|i| (i as f32 * 1.3).cos() * 310.0)
        .collect();
    let planes = |name: &str, _: usize| if name == "w" { w.clone() } else { b.clone() };
    let mut forward = Forward::new(trace, None, &planes).expect("the weights load");
    let outs = forward
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: 0,
                rows: FRAMES,
                clip: Some([FRAMES as u32, 1, 1]),
            }],
            inputs: vec![("x", x.clone())],
            tokens: Vec::new(),
        })
        .expect("the step runs");
    let Values::F32(got) = &outs.iter().find(|o| o.name == "y").expect("a `y`").values else {
        panic!("`y` is a float output");
    };
    let mut apart = 0;
    for t in 0..FRAMES {
        for c in 0..C {
            let mut sum = 0f64;
            for tap in 0..3 {
                // frame t + tap - 1, the pad's zeros past either end
                if let Some(s) = (t + tap).checked_sub(1).filter(|&s| s < FRAMES) {
                    sum +=
                        f64::from(round_f16(x[s * C + c])) * f64::from(round_f16(w[c * 3 + tap]));
                }
            }
            let landed = round_f16(sum as f32);
            let want = round_f16(landed + round_f16(b[c]));
            assert_eq!(got[t * C + c], want, "frame {t}, channel {c}");
            apart += usize::from(want != round_f16(sum as f32 + round_f16(b[c])));
        }
    }
    assert!(apart > 0, "some element tells two roundings from one");
}
