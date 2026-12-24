//! `conv.resize_bilinear` on the host: a 2 x 3 plane resized to twice its
//! extent, corners aligned and not, against torch's `interpolate`.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::conv;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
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
        let aligned = conv::resize_bilinear(&x, &g, &to, true);
        let centred = conv::resize_bilinear(&x, &g, &to, false);
        poem::output("aligned", &aligned, Some(&to));
        poem::output("centred", &centred, Some(&to));
    }
}

#[rustfmt::skip]
const ALIGNED: [f32; 24] = [
    0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 1.0, 1.4, 1.8, 2.4, 3.2, 4.0,
    2.0, 2.4, 2.8, 3.6, 4.8, 6.0, 3.0, 3.4, 3.8, 4.8, 6.4, 8.0,
];
#[rustfmt::skip]
const CENTRED: [f32; 24] = [
    0.0, 0.25, 0.75, 1.25, 1.75, 2.0, 0.75, 1.0, 1.5, 2.1875, 3.0625, 3.5,
    2.25, 2.5, 3.0, 4.0625, 5.6875, 6.5, 3.0, 3.25, 3.75, 5.0, 7.0, 8.0,
];

#[test]
fn a_bilinear_resize_answers_what_torch_answers() {
    let trace = poem::trace_hybrid("resize", &Resize, Platform::Cuda);
    let mut forward =
        Forward::new(trace, None, &|_: &str, _: usize| Vec::new()).expect("no weights to load");
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: 0,
            rows: 6,
            clip: Some([1, 2, 3]),
        }],
        inputs: vec![("voxels", vec![0.0, 1.0, 2.0, 3.0, 4.0, 8.0])],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    for (name, want) in [("aligned", ALIGNED), ("centred", CENTRED)] {
        let out = outs.iter().find(|o| o.name == name).expect("read out");
        let Values::F32(got) = &out.values else {
            panic!("a float output")
        };
        assert_eq!(got.len(), want.len(), "{name}");
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 0.02 * w.abs().max(1.0), "{name}: {got:?}");
        }
    }
}
