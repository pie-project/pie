//! Two token classes in one fire, a prompt beside a decode, whose rows meet
//! in one output: each lane reads out its own last token's row, wherever the
//! classes merge.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_boot};

const STREAMS: [&str; 2] = ["prompt", "decode"];

#[derive(Clone, Copy, Debug)]
enum Form {
    /// Each class gathers its own readouts; the readouts merge.
    GatheredThenMerged,
    /// The classes' rows merge; one gather reads out every lane.
    MergedThenGathered,
    /// As `MergedThenGathered`, with no cast ahead of the merge.
    MergedUncast,
}

struct TwoStreams(Form);

impl ForwardHybrid for TwoStreams {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let arms = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = gather::embed(&own.tokens(), &table, VOCAB);
            match self.0 {
                Form::GatheredThenMerged => {
                    gather::gather_rows(&elemwise::cast(&x, Dtype::F32), &own.readout_rows())
                }
                Form::MergedThenGathered => elemwise::cast(&x, Dtype::F32),
                Form::MergedUncast => x,
            }
        });
        let y = Value::merge(arms.to_vec());
        let y = match self.0 {
            Form::GatheredThenMerged => y,
            Form::MergedThenGathered => gather::gather_rows(&y, &inputs.readout_rows()),
            Form::MergedUncast => {
                elemwise::cast(&gather::gather_rows(&y, &inputs.readout_rows()), Dtype::F32)
            }
        };
        poem::output("logits", &y, None);
    }
}

/// Lane `s`'s tokens: each row its own, the streams apart.
fn tokens(s: usize, rows: u32) -> Vec<u32> {
    (0..rows)
        .map(|r| (r * 5 + 3 + 7 * s as u32) % VOCAB)
        .collect()
}

fn reads_its_own(form: Form) {
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_boot(
        &format!("two-streams-{form:?}"),
        &TwoStreams(form),
        12,
        crate::gpu::device_boot(),
    )
    else {
        return;
    };
    let table = &planes["embed"].1;
    let mut wrong = Vec::new();
    for shape in [[31u32, 1], [20, 1], [1, 20]] {
        let lanes = (0..2)
            .map(|s| Lane {
                slot: s as u32,
                word: trace
                    .facts
                    .word(&Request::new(shape[s], false).switched("stream", STREAMS[s])),
                tokens: tokens(s, shape[s]),
                readout: Readout::Last,
                ..Lane::default()
            })
            .collect();
        let mut ticket = engine
            .submit(&FrameSubmission::of(Step {
                lanes,
                attachments: Vec::new(),
                media: Vec::new(),
                voxels: Vec::new(),
                shape: None,
            }))
            .expect("the fire runs");
        engine.settle_frame(&mut ticket).expect("the frame settles");
        for s in 0..2 {
            let want = *tokens(s, shape[s]).last().expect("a row");
            let row = |t: u32| &table[(t * WIDTH) as usize..][..WIDTH as usize];
            let got = &ticket.steps[0].readouts[s].values;
            if got != row(want) {
                let read = (0..VOCAB).find(|&t| got == row(t));
                wrong.push(format!(
                    "{shape:?} {}: token {read:?}'s row, not {want}'s",
                    STREAMS[s]
                ));
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{form:?}: {}", wrong.join("; "));
}

#[test]
fn each_class_gathers_its_own_readouts_into_one_output() {
    reads_its_own(Form::GatheredThenMerged);
}

#[test]
fn one_gather_reads_out_the_rows_two_classes_merged() {
    reads_its_own(Form::MergedThenGathered);
}

#[test]
fn one_gather_reads_out_the_rows_two_classes_merged_uncast() {
    reads_its_own(Form::MergedUncast);
}
