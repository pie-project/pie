//! An op whose guard holds for a lane, and that nothing the lane writes is
//! made from, is not run: what it reads may be what no op of that lane
//! makes, and the compiler, which plans each class by what it needs, takes
//! such a program.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::ops::{self, conv};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, fact};
use poem_ir::{Conv, Guard, InputAxis, Operation, Request};

const VOCAB: u32 = 8;
const WIDTH: u64 = 4;

/// A text reading, and one of a picture, pooled and then doubled.
struct TwoReadings;

impl ForwardHybrid for TwoReadings {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let readings = ["text", "vision"];
        inputs.recorder().declare_switch("reading", &readings);
        let [text, vision] = readings.map(|reading| inputs.on(fact::switch_is("reading", reading)));
        let table = Weight::sym("embed", [u64::from(VOCAB), WIDTH], Dtype::F32);
        let x = ops::gather::embed(&text.tokens(), &table, VOCAB);
        poem::output("text", &x, None);
        let pixels = vision.input("pixels", Dtype::F32, InputAxis::Voxel, 3, None);
        let (y, yg) = conv::max_down(&pixels, &vision.grid(), [1, 2, 2]);
        poem::output("doubled", &ops::elemwise::residual_add(&y, &y), Some(&yg));
    }
}

#[test]
fn an_op_a_lane_s_class_does_not_need_is_not_run() {
    let mut trace = poem::trace_hybrid("two-readings", &TwoReadings, Platform::Cuda);
    let word = (trace.facts).word(&Request::new(3, false).switched("reading", "text"));
    // The pooling runs under any word; what reads it, under the picture's alone.
    let pooling = (trace.nodes.iter_mut())
        .find(|node| matches!(node.op, Operation::Conv(Conv::MaxDown { .. })))
        .expect("the picture is pooled");
    pooling.guard = Guard::Always;
    let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(1, 16))
        .with_voxels(poem_compiler::VoxelLadder::new(64, 1));
    poem_compiler::compile_axes(&trace, &budgets, &poem_compiler::DeviceProfile::default())
        .unwrap_or_else(|why| panic!("the compiler takes the program: {why}"));

    let table: Vec<f32> = (0..VOCAB * WIDTH as u32).map(|i| i as f32).collect();
    let mut forward =
        Forward::new(trace, None, &|_, _| table.clone()).expect("the host builds the model");
    let tokens = [1u32, 5, 2];
    let want: Vec<f32> = (tokens.iter())
        .flat_map(|&t| table[(t * WIDTH as u32) as usize..][..WIDTH as usize].to_vec())
        .collect();
    let holds = |outs: Vec<Output>, how: &str| {
        let [text] = outs.as_slice() else {
            panic!("{how}: the text reading writes one output");
        };
        assert_eq!(text.name, "text", "{how}");
        assert!(
            matches!(&text.values, Values::F32(rows) if *rows == want),
            "{how}"
        );
    };
    let stepped = forward.step(&tokens, 0, word);
    holds(
        stepped.unwrap_or_else(|why| panic!("a step: {why}")),
        "a step",
    );
    let lane = StreamLane {
        word,
        rows: tokens.len(),
        clip: None,
    };
    let streamed = forward.stream(&StreamStep {
        lanes: vec![lane],
        inputs: Vec::new(),
        tokens: tokens.to_vec(),
    });
    let streamed = streamed.unwrap_or_else(|why| panic!("a stream step: {why}"));
    holds(streamed, "a stream step");
}
