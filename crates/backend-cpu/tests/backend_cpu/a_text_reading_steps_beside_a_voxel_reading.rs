//! A lane steps its own reading's inputs alone: a text reading of a model
//! whose other reading reads voxels (a tower's pixels and their grid) runs
//! on the host, the pixels it never reads left unbound.

use backend_cpu::Forward;
use backend_cpu::forward::Values;
use poem::ops::{self, conv};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, fact};
use poem_ir::{InputAxis, Request};

const VOCAB: u32 = 8;
const WIDTH: u64 = 4;

struct TwoReadings;

impl ForwardHybrid for TwoReadings {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["text", "vision"]);
        let text = inputs.on(fact::switch_is("reading", "text"));
        let vision = inputs.on(fact::switch_is("reading", "vision"));
        let table = Weight::sym("embed", [u64::from(VOCAB), WIDTH], Dtype::F32);
        let x = ops::gather::embed(&text.tokens(), &table, VOCAB);
        poem::output("text", &x, None);
        let g = vision.grid();
        let pixels = vision.input("pixels", Dtype::Bf16, InputAxis::Voxel, 3, None);
        let (y, yg) = conv::max_down(&pixels, &g, [1, 2, 2]);
        poem::output("pooled", &y, Some(&yg));
    }
}

#[test]
fn a_text_reading_steps_beside_a_voxel_reading() {
    let trace = poem::trace_hybrid("two-readings", &TwoReadings, Platform::Cuda);
    let word = trace
        .facts
        .word(&Request::new(3, false).switched("reading", "text"));
    let table: Vec<f32> = (0..VOCAB as usize * WIDTH as usize)
        .map(|i| i as f32)
        .collect();
    let mut forward =
        Forward::new(trace, None, &|_, _| table.clone()).expect("the host builds the model");
    let outs = forward
        .step(&[1, 5, 2], 0, word)
        .unwrap_or_else(|why| panic!("the text reading steps without the pixels: {why}"));
    let text = outs
        .iter()
        .find(|out| out.name == "text")
        .expect("the text reading writes its rows");
    let Values::F32(rows) = &text.values else {
        panic!("the embedded rows are floats");
    };
    let want: Vec<f32> = [1usize, 5, 2]
        .iter()
        .flat_map(|&t| table[t * WIDTH as usize..(t + 1) * WIDTH as usize].to_vec())
        .collect();
    assert_eq!(rows, &want);
    assert!(outs.iter().all(|out| out.name != "pooled"));
}
