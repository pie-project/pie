//! A one-wide value's rows of a class laid behind an odd number of another
//! class's rows start mid-word once cast to bf16: the cast lands them from
//! there, and the cast back reads them from there, where a binding of words
//! named no such window and the fire was refused. Two classes each cast
//! their rows f32 to bf16 and back; the bf16 plane is also read whole after
//! both landed, so a value of either class the other's cast tore shows. So
//! too where rows of nine columns take a bias between the casts, in place or
//! beside the rows it read, and where they are cut, joined, turned and picked.

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use poem::ops::{conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, loaded_boot, loaded_over};

// (the front stream read first: a fire lays the classes in the order the
// program reads them, so its rows lie before the back's)
const STREAMS: [&str; 2] = ["front", "back"];
/// The front lane's rows, a fire each: odd to odd, odd to even, even to
/// even.
const FRONT: [u32; 6] = [3, 5, 3, 4, 2, 4];
/// The back lane's rows.
const BACK: u32 = 6;

struct RoundTrip;

impl ForwardHybrid for RoundTrip {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let [front, back] = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, 1, None);
            let one = [1, 1, 1];
            let rows = conv::patchify(&x, &own.grid(), one, &own.token_grid(one));
            let halves = elemwise::cast(&rows, Dtype::Bf16);
            let back = elemwise::cast(&halves, Dtype::F32);
            (halves, back)
        });
        let own = Value::merge(vec![front.1, back.1]);
        let whole = elemwise::cast(&Value::merge(vec![front.0, back.0]), Dtype::F32);
        poem::output(
            "logits",
            &gather::gather_rows(
                &gather::concat_cols(&[&own, &whole]),
                &inputs.readout_rows(),
            ),
            None,
        );
    }
}

/// The columns of [`Biased`]'s rows.
const COLUMNS: u32 = 9;

/// Each class's rows cast to bf16 and given a bias of its own, `beside` the
/// unbiased rows where they are read after it.
struct Biased {
    beside: bool,
}

impl ForwardHybrid for Biased {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let [front, back] = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, COLUMNS, None);
            let one = [1, 1, 1];
            let rows = conv::patchify(&x, &own.grid(), one, &own.token_grid(one));
            let halves = elemwise::cast(&rows, Dtype::Bf16);
            let bias = Weight::sym(stream, [u64::from(COLUMNS)], Dtype::Bf16);
            let biased = elemwise::add_bias(&bias, &halves);
            let read = elemwise::cast(&biased, Dtype::F32);
            let read = match self.beside {
                true => elemwise::add(&read, &elemwise::cast(&halves, Dtype::F32)),
                false => read,
            };
            (biased, read)
        });
        let own = Value::merge(vec![front.1, back.1]);
        let whole = elemwise::cast(&Value::merge(vec![front.0, back.0]), Dtype::F32);
        let both = gather::concat_cols(&[&own, &whole]);
        poem::output(
            "logits",
            &gather::gather_rows(&both, &inputs.readout_rows()),
            None,
        );
    }
}

/// Stream `s`'s bias.
fn bias(s: usize) -> Vec<f32> {
    (0..COLUMNS)
        .map(|c| bf(0.31 * c as f32 - 0.9 + s as f32))
        .collect()
}

/// Each class's rows of nine bf16 columns cut, joined, turned and picked:
/// `[r[1..6], r[4..9], r[0..4], transposed 3 x 3]`, 23 columns.
struct Moved;

const MOVED: usize = 23;

impl ForwardHybrid for Moved {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let read = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, COLUMNS, None);
            let one = [1, 1, 1];
            let rows = conv::patchify(&x, &own.grid(), one, &own.token_grid(one));
            let halves = elemwise::cast(&rows, Dtype::Bf16);
            let slice = gather::slice(&halves, 1, 5);
            let parts = gather::split_cols(&halves, &[4, 5]);
            let turned = gather::transpose(&gather::reshape(&halves, &[3, 3]), &[1, 0]);
            let turned = gather::reshape(&turned, &[u64::from(COLUMNS)]);
            gather::concat_cols(&[&slice, &parts[1], &parts[0], &turned])
        });
        let picked = gather::gather_rows(&Value::merge(read.to_vec()), &inputs.readout_rows());
        poem::output("logits", &elemwise::cast(&picked, Dtype::F32), None);
    }
}

/// Each lane's rows as [`Moved`] answers them.
fn want_moved(front: u32) -> Vec<Vec<f32>> {
    [front, BACK]
        .iter()
        .enumerate()
        .map(|(s, &rows)| {
            (0..rows)
                .flat_map(|r| {
                    let held = |c: u32| bf(value(s, r * COLUMNS + c));
                    let row: Vec<f32> = (1..6)
                        .chain(4..9)
                        .chain(0..4)
                        .chain((0..3).flat_map(|c| (0..3).map(move |r| 3 * r + c)))
                        .map(held)
                        .collect();
                    assert_eq!(row.len(), MOVED);
                    row
                })
                .collect()
        })
        .collect()
}

/// bf16's rounding of `x`, to nearest even.
fn bf(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) << 16)
}

/// Value `r` of stream `s`: no bf16 value, each its own.
fn value(s: usize, r: u32) -> f32 {
    0.1 + 0.0123 * r as f32 + 1.7 * s as f32
}

/// One fire of a front lane of `front` rows and a back lane of [`BACK`],
/// `columns` values each:
/// each lane's rows read back, and the back lane's first row in the fire as
/// the composition lays it.
fn fire(
    engine: &mut crate::backend::Engine,
    trace: &poem_ir::Trace,
    front: u32,
    columns: u32,
) -> (Vec<Vec<f32>>, u32) {
    let rows = [front, BACK];
    let word = |s: usize| {
        trace
            .facts
            .word(&Request::new(rows[s], false).switched("stream", STREAMS[s]))
    };
    let lanes = (0..2)
        .map(|s| Lane {
            slot: s as u32,
            word: word(s),
            tokens: vec![0; rows[s] as usize],
            readout: Readout::Rows((0..rows[s]).collect()),
            kv_less: true,
            ..Lane::default()
        })
        .collect();
    let voxels = (0..2)
        .map(|s| StepVoxels {
            lane: s as u32,
            clips: vec![[1, 1, rows[s]]],
            payload: (0..rows[s] * columns).map(|r| value(s, r)).collect(),
            input: s as u32,
        })
        .collect();
    let laid: Vec<poem_exec::fire::Lane> = (0..2)
        .map(|s| poem_exec::fire::Lane {
            clips: 1,
            voxels: rows[s],
            ..poem_exec::fire::Lane::new(word(s), rows[s])
        })
        .collect();
    let shell = engine.shell_mut().expect("loaded");
    let composition = poem_exec::fire::compose_axes(shell.compiled_model(), shell.budgets(), &laid)
        .expect("the lanes compose");
    let offset = (composition.lanes().iter())
        .find(|row| row.source == 1)
        .map_or(u32::MAX, |row| row.row_offset);
    let mut ticket = engine
        .submit(&FrameSubmission::of(
            engine::fire::TOP_RUNG,
            Step {
                lanes,
                attachments: Vec::new(),
                media: Vec::new(),
                voxels,
                shape: None,
            },
        ))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    let readouts = (ticket.steps[0].readouts.iter())
        .map(|r| r.values.clone())
        .collect();
    (readouts, offset)
}

/// Each lane's rows as the round trip answers them, and twice: cast back
/// by its own class, and read from the bf16 plane whole.
fn want(front: u32) -> Vec<Vec<f32>> {
    [front, BACK]
        .iter()
        .enumerate()
        .map(|(s, &rows)| (0..rows).flat_map(|r| [bf(value(s, r)); 2]).collect())
        .collect()
}

#[test]
fn a_one_wide_bf16_window_past_an_odd_row_lands_and_reads_its_own_halves() {
    let Some(Loaded {
        mut engine,
        trace,
        dir,
        ..
    }) = loaded_boot("halves-cast", &RoundTrip, 2, crate::gpu::device_boot())
    else {
        return;
    };
    let walked = fire(&mut engine, &trace, FRONT[0], 1);

    // Then served from the bodies the load arms: the back lane's window
    // moves between fires of like kernels (an odd count in front for
    // another, an even one for another), so a body replayed with the view
    // it was recorded with answers another fire's rows.
    let shell = engine.shell_mut().expect("loaded");
    shell.record_bodies(None).expect("the load arms its bodies");
    let counts = |shell: &mut crate::backend::Shell| {
        [
            shell.recorded_serving(),
            shell.unkept_serving(),
            shell.eager_serving(),
            shell.filled_serving(),
            shell.laid_serving(),
        ]
    };
    let _ = counts(shell);
    shell.serving = true;
    let served: Vec<_> = FRONT
        .iter()
        .map(|&front| {
            let got = fire(&mut engine, &trace, front, 1);
            let counted = counts(engine.shell_mut().expect("loaded"));
            (front, got, counted)
        })
        .collect();
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(
        walked,
        (want(FRONT[0]), FRONT[0]),
        "walked: each row of each lane, the back lane's first row the front's odd count"
    );
    for (front, (got, offset), [recorded, unkept, eager, filled, laid]) in served {
        eprintln!(
            "{front} in front: recorded {recorded} unkept {unkept} eager {eager} filled \
             {filled} laid {laid}"
        );
        assert_eq!(offset, front, "the back lane's first row");
        assert_eq!(
            got,
            want(front),
            "served behind {front} rows: each row of each lane"
        );
    }
}

/// Each lane's rows as [`Biased`] answers them: what its class reads, then
/// the biased plane read whole.
fn want_biased(front: u32, beside: bool) -> Vec<Vec<f32>> {
    [front, BACK]
        .iter()
        .enumerate()
        .map(|(s, &rows)| {
            let bias = bias(s);
            (0..rows)
                .flat_map(|r| {
                    let held: Vec<f32> = (0..COLUMNS)
                        .map(|c| bf(value(s, r * COLUMNS + c)))
                        .collect();
                    let biased: Vec<f32> = held.iter().zip(&bias).map(|(x, b)| bf(x + b)).collect();
                    let read = biased.iter().zip(&held);
                    let read = read.map(|(y, x)| if beside { y + x } else { *y });
                    read.chain(biased.iter().copied()).collect::<Vec<f32>>()
                })
                .collect()
        })
        .collect()
}

/// `model`'s fires behind each count of [`FRONT`], walked and then served
/// from the bodies the load arms, against `want`'s.
fn answers(
    tag: &str,
    model: &impl ForwardHybrid,
    planes: std::collections::BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    want: impl Fn(u32) -> Vec<Vec<f32>>,
) {
    let boot = crate::gpu::device_boot();
    let Some(Loaded {
        mut engine,
        trace,
        dir,
        ..
    }) = loaded_over(tag, model, planes, 2, None, boot, 1)
    else {
        return;
    };
    let check = |engine: &mut crate::backend::Engine, front: u32, how: &str| {
        let (got, offset) = fire(engine, &trace, front, COLUMNS);
        assert_eq!(offset, front, "the back lane's first row");
        assert_eq!(got, want(front), "{tag}, {how} behind {front} rows");
    };
    check(&mut engine, FRONT[0], "walked");
    let shell = engine.shell_mut().expect("loaded");
    shell.record_bodies(None).expect("the load arms its bodies");
    shell.serving = true;
    for front in FRONT {
        check(&mut engine, front, "served");
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_bias_lands_on_rows_that_start_inside_a_word() {
    for (tag, beside) in [("bias-within", false), ("bias-beside", true)] {
        let planes = (STREAMS.iter().enumerate())
            .map(|(s, name)| ((*name).to_string(), (vec![u64::from(COLUMNS)], bias(s))))
            .collect();
        answers(tag, &Biased { beside }, planes, |front| {
            want_biased(front, beside)
        });
    }
}

#[test]
fn rows_that_start_inside_a_word_are_cut_joined_turned_and_picked() {
    answers("moved", &Moved, super::outputs::planes(), want_moved);
}
