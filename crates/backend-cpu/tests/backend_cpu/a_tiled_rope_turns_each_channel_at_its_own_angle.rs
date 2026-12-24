//! `elemwise.rope_axes` in the `interleaved_tiled` form on the host: two
//! axes of four channels, a channel `k` of each turning with its neighbour
//! `k ^ 1` at the frequency of `k mod 2` (the angle table tiled), the pad
//! past the rotated channels untouched.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, Platform, RopeForm, StateRows};
use poem_ir::InputAxis;

const THETA: f32 = 100.0;

struct Turn;

impl ForwardHybrid for Turn {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("x", Dtype::F32, InputAxis::Voxel, 10, None);
        let pos = inputs.input("pos", Dtype::F32, InputAxis::Voxel, 2, None);
        let thetas = [THETA; 4];
        let y = elemwise::rope_axes(
            &x,
            &pos,
            [4, 4, 0, 0],
            thetas,
            RopeForm::InterleavedTiled,
            8,
            10,
        );
        poem::output("y", &y, None);
    }
}

#[test]
fn a_tiled_rope_turns_each_channel_at_its_own_angle() {
    let trace = poem::trace_hybrid("tiled-rope", &Turn, Platform::Cuda);
    let mut forward =
        Forward::new(trace, None, &|_: &str, _: usize| Vec::new()).expect("no weights to load");
    let x: Vec<f32> = (1..=10).map(|v| v as f32).collect();
    let pos = [3.0f32, 5.0];
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: 0,
            rows: 1,
            clip: Some([1, 1, 1]),
        }],
        inputs: vec![("x", x.clone()), ("pos", pos.to_vec())],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    let y = outs.iter().find(|o| o.name == "y").expect("read out y");
    let Values::F32(got) = &y.values else {
        panic!("a float output")
    };
    // torch: x * cos.repeat(2) + stack((-x[1::2], x[::2])) * sin.repeat(2), per axis
    let mut want = x.clone();
    for (axis, p) in pos.iter().enumerate() {
        let at = |k: usize| p * THETA.powf(-((k % 2) as f32) / 2.0);
        for k in 0..4 {
            let c = axis * 4 + k;
            let other = if k % 2 == 0 { -x[c + 1] } else { x[c - 1] };
            want[c] = x[c] * at(k).cos() + other * at(k).sin();
        }
    }
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-4, "{got:?} vs {want:?}");
    }
}
