//! A cast to an integer dtype on the host lands integers: floats
//! truncated toward zero, as a device's conversion does, readable where an
//! op takes ints (a gather's ids) and read back as ints.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows};
use poem_ir::InputAxis;

const C: usize = 2;

struct Cast;

impl ForwardHybrid for Cast {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("voxels", Dtype::F32, InputAxis::Voxel, C as u32, None);
        let ids = elemwise::cast(&x, Dtype::I32);
        poem::output("ids", &ids, None);
    }
}

#[test]
fn a_cast_to_ints_lands_ints() {
    let trace = poem::trace_hybrid("cast", &Cast, Platform::Cuda);
    let mut forward =
        Forward::new(trace, None, &|_: &str, _: usize| Vec::new()).expect("no weights to load");
    let x = vec![2.75, -2.75, 0.5, -0.5, 7.0, 3.25];
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: 0,
            rows: 3,
            clip: Some([1, 1, 3]),
        }],
        inputs: vec![("voxels", x)],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    let ids = outs
        .iter()
        .find(|o| o.name == "ids")
        .expect("the step reads out ids");
    let Values::I32(got) = &ids.values else {
        panic!("an integer output, not {:?}", ids.values)
    };
    assert_eq!(got, &[2, -2, 0, 0, 7, 3]);
}
