//! Two token classes in one fire, a prompt beside a decode, whose rows meet
//! in one output: each lane reads out its own last token's row, wherever the
//! classes merge. The second class's rows are a window of the fire's planes
//! that starts where the first class's end, so it moves with the prompt's
//! length: a body recorded with it elsewhere must not answer it. Fires of a
//! composition the load armed replay; one whose windows lie where no body's
//! do walks live, counted apart. Each class runs a short convolution over a
//! state of its own, its taps zero, so its lanes are seated as the runtime
//! seats a stateful lane's (a class reading neither kv nor state is stated
//! eager and replays nothing) while its rows stay the embedded ones.

use crate::backend::Seated;
use poem::ops::{elemwise, gather, ssm};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_over, planes};

const STREAMS: [&str; 2] = ["prompt", "decode"];

/// The short convolution's taps.
const TAPS: u32 = 4;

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
        let mut states = StateRows::new();
        for stream in STREAMS {
            states.state(
                format!("{stream}.conv"),
                [u64::from(TAPS), u64::from(WIDTH)],
                Dtype::Bf16,
            );
        }
        states
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let table = Weight::sym("embed", [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16);
        let arms = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = gather::embed(&own.tokens(), &table, VOCAB);
            // (taps of zero: silu(0) is 0, so the rows stay the embedded ones)
            let taps = Weight::sym(
                format!("{stream}.taps"),
                [u64::from(WIDTH), u64::from(TAPS)],
                Dtype::Bf16,
            );
            let conv =
                ssm::causal_conv1d(&x, &taps, None, own.state(&format!("{stream}.conv")), TAPS);
            let x = elemwise::cast(&elemwise::add(&x, &conv), Dtype::F32);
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

fn reads_its_own(form: Form) {
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_over(
        &format!("two-streams-{form:?}"),
        &TwoStreams(form),
        {
            let mut planes = planes();
            for stream in STREAMS {
                let taps = vec![0.0; (WIDTH * TAPS) as usize];
                planes.insert(
                    format!("{stream}.taps"),
                    (vec![u64::from(WIDTH), u64::from(TAPS)], taps),
                );
            }
            planes
        },
        12,
        None,
        crate::gpu::device_boot(),
        1,
    )
    else {
        return;
    };
    let table = &planes["embed"].1;
    let row = |t: u32| &table[(t * WIDTH) as usize..][..WIDTH as usize];
    // Fired on the shell, as the runtime seats a stateful lane: each lane
    // its own seat's record.
    let shell = engine.shell_mut().expect("loaded");
    let counts = |shell: &mut crate::backend::Shell| {
        [
            shell.walked_for_window_serving(),
            shell.unkept_serving(),
            shell.filled_serving(),
            shell.eager_serving(),
        ]
    };
    shell.recorded_serving();
    let _ = counts(shell);
    let mut wrong = Vec::new();
    let mut moved = Vec::new();
    for (prompt, decode, decode_first) in FIRES {
        let rows = [prompt, decode];
        let order: [usize; 2] = if decode_first { [1, 0] } else { [0, 1] };
        let streams: Vec<Vec<u32>> = (0..2).map(|s| tokens(s, rows[s])).collect();
        let seats: Vec<Seated<'_>> = order
            .iter()
            .enumerate()
            .map(|(slot, &s)| Seated {
                held: Some(0),
                ..Seated::of(crate::backend::Lane {
                    slot: slot as u32,
                    word: trace
                        .facts
                        .word(&Request::new(rows[s], false).switched("stream", STREAMS[s])),
                    tokens: &streams[s],
                })
            })
            .collect();
        let got = shell.fire_seated(&seats).expect("the fire runs");
        let fire = format!(
            "{rows:?}{}",
            if decode_first { " decode first" } else { "" }
        );
        moved.push((fire.clone(), counts(shell)));
        for (slot, &s) in order.iter().enumerate() {
            let want = *streams[s].last().expect("a row");
            let got = got.get(slot).map(Vec::as_slice).unwrap_or_default();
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
        for (fire, [windowed, unkept, filled, eager]) in &moved {
            assert_eq!(
                [*unkept, *filled, *eager],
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
