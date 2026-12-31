//! Two token classes in one fire, a prompt beside a decode, whose rows meet
//! in one output: each lane reads out its own last token's row, wherever the
//! classes merge. The second class's rows are a window of the fire's planes
//! that starts where the first class's end, so it moves with the prompt's
//! length: a body recorded with it elsewhere answers it from where it starts in
//! the fire. Fires of a composition the load armed replay; one whose windows
//! lie where no body's do walks live, counted apart. Each class runs a short convolution over a
//! state of its own, its taps zero, so its lanes are seated as the runtime
//! seats a stateful lane's (a class reading neither kv nor state is stated
//! eager and replays nothing) while its rows stay the embedded ones. Beside
//! each row lies its argmax, taken over the class's own token rows.

use crate::backend::Seated;
use poem::ops::{elemwise, gather, sampling, ssm};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_over, planes};

const STREAMS: [&str; 2] = ["prompt", "decode"];

/// What the decode's readouts are scaled by where each class gathers its
/// own: a class that lands them over the prompt's shows, though the row it
/// read there was the prompt's.
const APART: f32 = -2.0;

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
            // (each of the class's own rows beside its largest's index)
            let pick = elemwise::cast(&sampling::argmax(&[&x]), Dtype::F32);
            let x = gather::concat_cols(&[&x, &pick]);
            match self.0 {
                Form::GatheredThenMerged => {
                    let h = gather::gather_rows(&x, &own.readout_rows());
                    if stream == STREAMS[0] {
                        h
                    } else {
                        // (through a plane of another width than the prompt's)
                        let zero = elemwise::sub(&h, &h);
                        let wide = gather::concat_cols(&[&zero, &h]);
                        elemwise::mul_scalar(APART, &gather::slice(&wide, WIDTH + 1, WIDTH + 1))
                    }
                }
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

/// Lane `s`'s tokens in fire `at`: each row its own, the streams apart, and
/// another fire's elsewhere, so what one left in a plane answers no other.
fn tokens(s: usize, rows: u32, at: usize) -> Vec<u32> {
    (0..rows)
        .map(|r| (r * 5 + 3 + 7 * s as u32 + 11 * at as u32) % VOCAB)
        .collect()
}

/// The `reads` rows a lane of `rows` reads out: its last, and every other
/// one before it.
fn read_of(rows: u32, reads: u32) -> Vec<u32> {
    (0..reads).rev().map(|i| rows - 1 - 2 * i).collect()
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

/// A fire as [`FIRES`] states one, and the rows read out of each lane.
type Fired = ((u32, u32, bool), [u32; 2]);

/// Fires that read out several rows a lane, as many of one class as of the
/// other or not: a fire's rows, then the rows read out of each lane. At
/// equal rows the counts change, so that a class's readouts start and end
/// elsewhere behind the same tokens.
const READS: [Fired; 14] = [
    ((31, 1, false), [1, 1]),
    ((31, 1, false), [3, 1]),
    ((31, 1, false), [1, 1]),
    ((31, 1, false), [9, 1]),
    ((31, 1, true), [3, 1]),
    ((31, 1, true), [1, 1]),
    ((20, 5, false), [1, 1]),
    ((20, 5, false), [2, 3]),
    ((20, 5, false), [3, 2]),
    ((20, 5, false), [1, 3]),
    ((20, 5, true), [2, 3]),
    ((20, 5, true), [3, 1]),
    ((20, 5, true), [1, 3]),
    ((31, 1, false), [3, 1]),
];

fn reads_its_own(form: Form, tag: &str, fires: &[Fired]) {
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_over(
        &format!("two-streams-{form:?}-{tag}"),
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
    // Token `t`'s row, and its first largest value's index.
    let row = |t: u32| {
        let row = &table[(t * WIDTH) as usize..][..WIDTH as usize];
        let top = row.iter().copied().fold(f32::MIN, f32::max);
        let pick = row.iter().position(|&v| v == top).expect("a value");
        row.iter()
            .copied()
            .chain([pick as f32])
            .collect::<Vec<f32>>()
    };
    // Fired on the shell, as the runtime seats a stateful lane: each lane
    // its own seat's record.
    let shell = engine.shell_mut().expect("loaded");
    let counts = |shell: &mut crate::backend::Shell| {
        [
            shell.walked_for_window_serving() + shell.walked_for_mix_serving(),
            shell.unkept_serving(),
            shell.filled_serving(),
            shell.eager_serving(),
        ]
    };
    shell.recorded_serving();
    let _ = counts(shell);
    let mut wrong = Vec::new();
    let mut moved = Vec::new();
    for (at, &((prompt, decode, decode_first), reads)) in fires.iter().enumerate() {
        let rows = [prompt, decode];
        let order: [usize; 2] = if decode_first { [1, 0] } else { [0, 1] };
        let streams: Vec<Vec<u32>> = (0..2).map(|s| tokens(s, rows[s], at)).collect();
        let read: Vec<Vec<u32>> = (0..2).map(|s| read_of(rows[s], reads[s])).collect();
        let seats: Vec<Seated<'_>> = order
            .iter()
            .enumerate()
            .map(|(slot, &s)| Seated {
                held: Some(0),
                readout: (reads != [1, 1]).then_some(&read[s][..]),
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
            "{rows:?}{}{}",
            if reads == [1, 1] {
                String::new()
            } else {
                format!(" reading {reads:?}")
            },
            if decode_first { " decode first" } else { "" }
        );
        moved.push((fire.clone(), counts(shell)));
        for (slot, &s) in order.iter().enumerate() {
            let got = got.get(slot).map(Vec::as_slice).unwrap_or_default();
            let want: Vec<u32> = read[s].iter().map(|&r| streams[s][r as usize]).collect();
            if got.len() != want.len() * (WIDTH + 1) as usize {
                wrong.push(format!("{fire} {}: {} values", STREAMS[s], got.len()));
                continue;
            }
            for (got, want) in got.chunks((WIDTH + 1) as usize).zip(want) {
                let scale = match form {
                    Form::GatheredThenMerged if s == 1 => APART,
                    _ => 1.0,
                };
                let is = |t: u32, scale: f32| got.iter().zip(&row(t)).all(|(g, x)| *g == scale * x);
                if !is(want, scale) {
                    let read = (0..VOCAB)
                        .flat_map(|t| [(t, 1.0), (t, APART)])
                        .find(|&(t, scale)| is(t, scale));
                    wrong.push(format!(
                        "{fire} {}: token and scale {read:?}, not {want}'s at {scale}",
                        STREAMS[s]
                    ));
                }
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{form:?}: {}", wrong.join("; "));
    // (where a class's readouts start is part of what a body is found by:
    // behind another count than its load recorded, each class gathering its
    // own, a fire walks live)
    let several = fires.iter().any(|(_, reads)| *reads != [1, 1]);
    if <crate::backend::Api as backend_gpu::serve::Serve>::RECORDS
        && !(several && matches!(form, Form::GatheredThenMerged))
    {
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
        if several {
            for (fire, [windowed, ..]) in &moved {
                assert!(
                    *windowed == 0 || !fire.starts_with("[31, 1] reading"),
                    "{form:?} {fire}: the rows read out are the fire's data, and its body replays"
                );
            }
        } else {
            assert_eq!(
                windowed("[20, 1]"),
                Some(0),
                "{form:?}: where the decode's window starts is the fire's data, and its body replays"
            );
        }
    }
}

/// [`FIRES`], each lane reading out its last row.
fn last_rows() -> Vec<Fired> {
    FIRES.iter().map(|&fire| (fire, [1, 1])).collect()
}

#[test]
fn each_class_gathers_its_own_readouts_into_one_output() {
    reads_its_own(Form::GatheredThenMerged, "last", &last_rows());
}

#[test]
fn one_gather_reads_out_the_rows_two_classes_merged() {
    reads_its_own(Form::MergedThenGathered, "last", &last_rows());
}

/// A class's readouts are its lanes', however many each reads out and
/// however many the class before it does: a body recorded behind other
/// counts must not answer the fire.
#[test]
fn each_class_gathers_several_rows_of_its_own_into_one_output() {
    reads_its_own(Form::GatheredThenMerged, "several", &READS);
}

#[test]
fn one_gather_reads_out_several_rows_of_each_class() {
    reads_its_own(Form::MergedThenGathered, "several", &READS);
}
