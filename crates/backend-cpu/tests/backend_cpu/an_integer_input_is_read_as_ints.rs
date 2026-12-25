//! An input declared an integer is held as integers on the host: a table is
//! read at the ids it feeds, a row each.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::ops::gather;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight};
use poem_ir::InputAxis;

struct Classes;

impl ForwardHybrid for Classes {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let class = inputs.input("class", Dtype::I32, InputAxis::Voxel, 1, None);
        let table = Weight::sym("table", [3, 2], Dtype::F32);
        poem::output("y", &gather::embed(&class, &table, 3), None);
    }
}

#[test]
fn an_integer_input_is_read_as_ints() {
    let trace = poem::trace_hybrid("classes", &Classes, Platform::Cuda);
    let table = |_: &str, len: usize| (0..len).map(|i| i as f32).collect();
    let mut forward = Forward::new(trace, None, &table).expect("the table loads");
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: 0,
            rows: 2,
            clip: Some([1, 1, 2]),
        }],
        inputs: vec![("class", vec![2.0, 0.0])],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the step runs");
    let Values::F32(got) = &outs[0].values else {
        panic!("a float output, not {:?}", outs[0].values)
    };
    assert_eq!(got, &[4.0, 5.0, 0.0, 1.0]);
}
