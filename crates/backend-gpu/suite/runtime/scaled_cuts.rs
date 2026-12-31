//! Two classes' rows of a plane strided down, whose clips leave rows of their
//! share unused: 9/16 of a clip of 60 voxels is 33.75, and the clip has 15.
//! A class's cut of the plane is its clips' scaled voxels rounded outward, so
//! its last row is the next class's first (34 rows cut, the second's from row
//! 33): a step landing there writes over it. And a grid over both classes
//! lays the second's clip at row 15, behind the rows the first has, where its
//! class wrote none. Each clip's rows are to be as the clip answers alone,
//! whichever class is laid first and whichever lands last.

use std::collections::BTreeMap;

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step, StepVoxels};
use poem::ops::conv::ConvShape;
use poem::ops::{conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, loaded_over};

const STREAMS: [&str; 2] = ["front", "back"];
const C: u32 = 4;

/// How two classes' rows of a strided plane meet.
#[derive(Clone, Copy, Debug)]
enum Landing {
    /// They merge, and one step runs over both.
    Together,
    /// Each class's last step lands where they merge, the first laid first.
    InTurn,
    /// So too, the first laid last: past its own rows lies the next's.
    FirstLast,
    /// Each class steps over its rows of the merged plane, in place.
    OnMerged,
    /// They merge, and one grid over both reads the plane.
    OneGrid,
}

/// Each class convolves its clip down by two and steps over the rows that
/// are left; the classes' rows meet as `landed` says, and every one is read
/// out.
#[derive(Clone, Copy, Debug)]
struct Halved {
    /// Each clip's height and width.
    clip: [u32; 2],
    /// How often each class halves them.
    times: u32,
    /// The square of halved rows a token reads.
    square: u32,
    /// How the classes' rows meet.
    landed: Landing,
}

impl Halved {
    /// A clip of 60 voxels, 34 rows of it cut where 33.75 are.
    const SMALL: Halved = Halved {
        clip: [6, 10],
        times: 1,
        square: 1,
        landed: Landing::Together,
    };
    /// One of 57,600 halved three times, 10,252 rows of it cut where
    /// 10,251.6 are (an image encoder's picture of 240 by 240).
    const PICTURE: Halved = Halved {
        clip: [240, 240],
        times: 3,
        square: 10,
        landed: Landing::Together,
    };

    /// The voxels a side of a token's square.
    fn side(&self) -> u32 {
        self.square << self.times
    }

    /// A clip's tokens.
    fn rows(&self) -> u32 {
        self.clip.iter().map(|n| n / self.side()).product()
    }
}

/// The middle of three taps by three, from every other row and column.
fn halving() -> ConvShape {
    ConvShape::conv2d([3, 3], [2, 2], [1, 1]).depthwise()
}

impl ForwardHybrid for Halved {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let taps = Weight::sym("taps", [u64::from(C), 9], Dtype::Bf16);
        let arms = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, C, None);
            let x = elemwise::cast(&x, Dtype::Bf16);
            let (mut y, mut grid) = (x, own.grid());
            for _ in 0..self.times {
                (y, grid) = conv::conv3d(&y, &grid, &taps, None, halving(), None);
            }
            // (each doubles: a row stepped over twice is off by a power of two)
            let y = elemwise::add(&y, &y);
            elemwise::mul_scalar(if stream == STREAMS[0] { 1.0 } else { -1.0 }, &y)
        });
        let landing = |y: &Value| elemwise::cast(&elemwise::mul_scalar(2.0, y), Dtype::F32);
        let y = match self.landed {
            Landing::Together | Landing::OneGrid => landing(&Value::merge(arms.to_vec())),
            Landing::InTurn => Value::merge(arms.iter().map(landing).collect()),
            Landing::FirstLast => {
                let back = landing(&arms[1]);
                Value::merge(vec![landing(&arms[0]), back])
            }
            Landing::OnMerged => {
                let y = elemwise::cast(&Value::merge(arms.to_vec()), Dtype::F32);
                let parts = STREAMS.map(|stream| {
                    let part = y.on(fact::switch_is("stream", stream));
                    elemwise::residual_add(&elemwise::mul_scalar(1.0, &part), &part)
                });
                Value::merge(parts.to_vec())
            }
        };
        let y = elemwise::mul_scalar(2.0, &y);
        if matches!(self.landed, Landing::OneGrid) {
            let halved =
                (0..self.times).fold(inputs.grid(), |grid, _| conv::grid(&grid, halving().rule()));
            let tokens = inputs.token_grid([1, self.side(), self.side()]);
            let rows = conv::patchify(&y, &halved, [1, self.square, self.square], &tokens);
            let rows = gather::gather_rows(&rows, &inputs.readout_rows());
            poem::output("logits", &rows, None);
            return;
        }
        // Each class's rows are read through its own grid: they lie from its
        // cut's first row on, whatever the clips before it left unused.
        let square = [1, self.square, self.square];
        let rows = STREAMS.map(|stream| {
            let own = inputs.on(fact::switch_is("stream", stream));
            let mut halved = own.grid();
            for _ in 0..self.times {
                halved = conv::grid(&halved, halving().rule());
            }
            let tokens = own.token_grid([1, self.side(), self.side()]);
            let rows = y.on(fact::switch_is("stream", stream));
            conv::patchify(&rows, &halved, square, &tokens)
        });
        let rows = Value::merge(rows.to_vec());
        poem::output(
            "logits",
            &gather::gather_rows(&rows, &inputs.readout_rows()),
            None,
        );
    }
}

/// Channel `c` of voxel `v` of stream `s`: a bf16 value of its own.
fn value(s: usize, v: u32, c: u32) -> f32 {
    (1 + 4 * (v % 30) + c) as f32 + 128.0 * s as f32
}

/// Stream `s`'s rows as `form` answers them.
fn want(form: Halved, s: usize) -> Vec<f32> {
    let [h, w] = form.clip;
    let (step, side) = (1 << form.times, form.side());
    let of = move |n: u32, at: u32| (0..form.square).map(move |i| n * side + i * step + at);
    // (each halving keeps the middle of its three: the first of every `step`;
    // a token holds its square a channel at a time)
    (0..h / side)
        .flat_map(|ty| (0..w / side).map(move |tx| (ty, tx)))
        .flat_map(|(ty, tx)| (0..C).map(move |c| (ty, tx, c)))
        .flat_map(|(ty, tx, c)| of(ty, 0).flat_map(move |y| of(tx, 0).map(move |x| (y * w + x, c))))
        .map(|(v, c)| [8.0, -8.0][s] * value(s, v, c))
        .collect()
}

fn fire(
    engine: &mut crate::backend::Engine,
    trace: &poem_ir::Trace,
    form: Halved,
    streams: &[usize],
) -> Vec<Vec<f32>> {
    let [h, w] = form.clip;
    let rows = form.rows();
    let step = Step {
        lanes: (streams.iter().enumerate())
            .map(|(lane, &s)| Lane {
                slot: lane as u32,
                word: (trace.facts).word(&Request::new(rows, false).switched("stream", STREAMS[s])),
                tokens: vec![0; rows as usize],
                readout: Readout::Rows((0..rows).collect()),
                kv_less: true,
                ..Lane::default()
            })
            .collect(),
        attachments: Vec::new(),
        media: Vec::new(),
        voxels: (streams.iter().enumerate())
            .map(|(lane, &s)| StepVoxels {
                lane: lane as u32,
                clips: vec![[1, h, w]],
                payload: (0..h * w)
                    .flat_map(|v| (0..C).map(move |c| value(s, v, c)))
                    .collect(),
                input: s as u32,
            })
            .collect(),
        shape: None,
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    (ticket.steps[0].readouts.iter())
        .map(|readout| readout.values.clone())
        .collect()
}

#[test]
fn two_classes_strided_rows_lie_apart_and_are_read_where_they_lie() {
    let mut taps = vec![0.0; (C * 9) as usize];
    for c in 0..C as usize {
        taps[c * 9 + 4] = 1.0;
    }
    let planes: BTreeMap<String, (Vec<u64>, Vec<f32>)> =
        [("taps".to_string(), (vec![u64::from(C), 9], taps))].into();
    let mut wrong = Vec::new();
    let forms = [Halved::SMALL, Halved::PICTURE]
        .into_iter()
        .flat_map(|form| {
            [
                Landing::Together,
                Landing::InTurn,
                Landing::FirstLast,
                Landing::OnMerged,
                Landing::OneGrid,
            ]
            .map(|landed| Halved { landed, ..form })
        });
    for form in forms {
        let Some(Loaded {
            mut engine,
            trace,
            dir,
            ..
        }) = loaded_over(
            &format!("scaled-cuts-{}-{:?}", form.times, form.landed),
            &form,
            planes.clone(),
            // (a load of as many lanes holds both clips' tokens)
            2 * form.rows(),
            None,
            crate::gpu::device_boot(),
            1,
        )
        else {
            return;
        };
        // The first class's cut and the second's share a row.
        let [h, w] = form.clip;
        let (num, den) = (0..form.times).fold((1, 1), |(n, d), _| {
            let (by, of) = halving().rule().row_scale();
            (n * by, d * of)
        });
        let (_, rows) = poem_ir::value::scaled_span(num, den, 0, h * w);
        let (next, _) = poem_ir::value::scaled_span(num, den, h * w, h * w);
        assert!(
            rows > next,
            "{form:?}: {rows} rows cut, the next class from {next}"
        );
        for streams in [&[0][..], &[1], &[0, 1], &[1, 0]] {
            let got = fire(&mut engine, &trace, form, streams);
            for (&s, got) in streams.iter().zip(&got) {
                let want = want(form, s);
                assert_eq!(got.len(), want.len(), "{form:?} {streams:?}");
                for (row, (got, want)) in
                    (got.chunks(C as usize).zip(want.chunks(C as usize))).enumerate()
                {
                    if got != want {
                        wrong.push(format!(
                            "{form:?}, streams {streams:?}, {} row {row}: {got:?}, not {want:?}",
                            STREAMS[s]
                        ));
                    }
                }
            }
        }
        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }
    let mut by = BTreeMap::<String, usize>::new();
    for line in &wrong {
        *by.entry(line.split(" row ").next().unwrap_or_default().to_string())
            .or_default() += 1;
    }
    for (what, rows) in &by {
        eprintln!("WRONG {rows} rows: {what}");
    }
    assert!(
        wrong.is_empty(),
        "{} rows wrong, the first:\n{}",
        wrong.len(),
        wrong[..wrong.len().min(12)].join("\n")
    );
}
