//! A program that makes a value no output reads (a codec's residual after
//! its last codebook) loads, and answers what it is read for: the nodes
//! that make it belong to no class of lanes, so no fire runs them.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows};

use super::outputs::{Loaded, loaded_boot};

const ROWS: u32 = 5;

struct UnreadTail;

impl ForwardHybrid for UnreadTail {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let at = elemwise::cast(&inputs.positions(), Dtype::F32);
        let twice = elemwise::add(&at, &at);
        poem::output(
            "logits",
            &gather::gather_rows(&twice, &inputs.readout_rows()),
            None,
        );
        let left = elemwise::sub(&twice, &at);
        elemwise::mul(&left, &left);
    }
}

#[test]
fn a_program_with_an_unread_tail_loads_and_answers() {
    let Some(Loaded {
        mut engine,
        trace,
        dir,
        ..
    }) = loaded_boot("unread-tail", &UnreadTail, 2, crate::gpu::device_boot())
    else {
        return;
    };
    let template = engine.shell_mut().expect("loaded").compiled_model();
    assert!(
        (template.template().iter()).any(|region| region.mask.is_empty()),
        "the tail is a region of no class"
    );
    let mut ticket = engine
        .submit(&FrameSubmission::of(
            engine::fire::TOP_RUNG,
            Step {
                lanes: vec![Lane {
                    word: trace.facts.word(&Request::new(ROWS, false)),
                    tokens: vec![0; ROWS as usize],
                    readout: Readout::Rows((0..ROWS).collect()),
                    kv_less: true,
                    ..Lane::default()
                }],
                attachments: Vec::new(),
                media: Vec::new(),
                voxels: Vec::new(),
                shape: None,
            },
        ))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    let want: Vec<f32> = (0..ROWS).map(|row| 2.0 * row as f32).collect();
    assert_eq!(ticket.steps[0].readouts[0].values, want);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
