//! `inputs.reversed()` names, at each row of a lane, the row it changes
//! places with: by where its rows lie, whatever positions the lane states.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Platform, RuntimeInput};

const PROGRAM: &str = r#"
def forward(s, inputs):
    x = inputs.input("x", "row", 1, dtype.f32)
    output("turned", ops.gather.rows(x, inputs.reversed()))

def model():
    return program(struct(), forward)
"#;

#[test]
fn each_lane_s_rows_turn_end_for_end() {
    let trace = Source::files([("turned.poem", PROGRAM)])
        .and_then(|source| Program::open(&source, "turned.poem"))
        .and_then(|p| p.trace("turned", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    assert!(
        !(trace.values.iter()).any(|v| matches!(v.def, Def::Input(RuntimeInput::Positions))),
        "a row's place is no position"
    );
    let mut forward = Forward::new(trace, None, &|_: &str, _: usize| Vec::new())
        .expect("the host forward builds");
    let step = StreamStep {
        lanes: [3, 1, 4]
            .map(|rows| StreamLane {
                word: 0,
                rows,
                clip: None,
            })
            .into(),
        inputs: vec![("x", (0..8u8).map(f32::from).collect())],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the fire runs");
    let Values::F32(got) = &outs[0].values else {
        panic!("a float output")
    };
    assert_eq!(*got, [2.0, 1.0, 0.0, 3.0, 7.0, 6.0, 5.0, 4.0]);
}
