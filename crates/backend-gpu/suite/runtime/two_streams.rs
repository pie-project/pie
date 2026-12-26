//! Two token classes in one fire, a prompt beside a decode, whose rows meet
//! in one output: each lane reads out its own last token's row, wherever the
//! classes merge. The second class's rows are a window of the fire's planes
//! that starts where the first class's end, so it moves with the prompt's
//! length: a body recorded with it elsewhere must not answer it. Fires of a
//! composition the load armed replay; one whose windows lie where no body's
//! do walks live, counted apart.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::live::Tally;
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
            let x = elemwise::cast(&gather::embed(&own.tokens(), &table, VOCAB), Dtype::F32);
            match self.0 {
                Form::GatheredThenMerged => gather::gather_rows(&x, &own.readout_rows()),
                Form::MergedThenGathered => x,
            }
        });
        let y = Value::merge(arms.to_vec());
        let y = match self.0 {
            Form::GatheredThenMerged => y,
            Form::MergedThenGathered => gather::gather_rows(&y, &inputs.readout_rows()),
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

/// Each fire: the rows of the prompt's lane and of the decode's, and whether
/// the decode's lane comes first. A prompt beside one decode lays at 32
/// rows (its 31 the arm walk's composition), and at 16; 20, 17 and 33 it
/// lays none of, and a decode of 5 rows neither. 20 comes again after
/// another length: what its walk left must not stand in for it.
const FIRES: [(u32, u32, bool); 12] = [
    (31, 1, false),
    (20, 1, false),
    (20, 1, false),
    (31, 1, false),
    (20, 1, false),
    (20, 1, true),
    (31, 1, true),
    (15, 1, false),
    (16, 1, false),
    (32, 1, false),
    (20, 5, false),
    (20, 1, false),
];

/// What a serving fire moved: walked live for its windows, walked with no
/// body, filled by a walk, walked as stated eager.
const TALLIES: [Tally; 4] = [
    Tally::WalkedForWindow,
    Tally::Unrecorded,
    Tally::FilledInFire,
    Tally::Eager,
];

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
    let row = |t: u32| &table[(t * WIDTH) as usize..][..WIDTH as usize];
    let mut wrong = Vec::new();
    let mut moved = Vec::new();
    for (prompt, decode, decode_first) in FIRES {
        let rows = [prompt, decode];
        let order: [usize; 2] = if decode_first { [1, 0] } else { [0, 1] };
        let lanes = order
            .iter()
            .enumerate()
            .map(|(slot, &s)| Lane {
                slot: slot as u32,
                word: trace
                    .facts
                    .word(&Request::new(rows[s], false).switched("stream", STREAMS[s])),
                tokens: tokens(s, rows[s]),
                readout: Readout::Last,
                ..Lane::default()
            })
            .collect();
        let before = TALLIES.map(|t| engine.live().tallied(t));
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
        let after = TALLIES.map(|t| engine.live().tallied(t));
        let fire = format!(
            "{rows:?}{}",
            if decode_first { " decode first" } else { "" }
        );
        moved.push((
            fire.clone(),
            std::array::from_fn::<u64, 4, _>(|at| after[at] - before[at]),
        ));
        for (slot, &s) in order.iter().enumerate() {
            let want = *tokens(s, rows[s]).last().expect("a row");
            let got = &ticket.steps[0].readouts[slot].values;
            if got != row(want) {
                let read = (0..VOCAB).find(|&t| got == row(t));
                wrong.push(format!(
                    "{fire} {}: token {read:?}'s row, not {want}'s",
                    STREAMS[s]
                ));
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{form:?}: {}", wrong.join("; "));
    if <crate::backend::Api as backend_gpu::serve::Serve>::RECORDS {
        for (fire, [windowed, unrecorded, filled, eager]) in &moved {
            assert_eq!(
                [*unrecorded, *filled, *eager],
                [0, 0, 0],
                "{form:?} {fire}: a fire walked with no body, for its fill, or stated eager"
            );
            assert!(
                *windowed <= 1,
                "{form:?} {fire}: walked for its windows twice"
            );
        }
        let windowed = |fire: &str| moved.iter().find(|(f, _)| f == fire).map(|(_, m)| m[0]);
        assert_eq!(
            windowed("[31, 1]"),
            Some(0),
            "{form:?}: the composition the arm walk laid replays its body"
        );
        assert_eq!(
            windowed("[20, 1]"),
            Some(1),
            "{form:?}: the decode's window behind 20 rows lies where no body's does, and walks"
        );
    }
}

#[test]
fn each_class_gathers_its_own_readouts_into_one_output() {
    reads_its_own(Form::GatheredThenMerged);
}

#[test]
fn one_gather_reads_out_the_rows_two_classes_merged() {
    reads_its_own(Form::MergedThenGathered);
}
