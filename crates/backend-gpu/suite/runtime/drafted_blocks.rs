//! Two classes of one fire, each convolving its lanes' rows by taps of its
//! own and reading where its lanes' keys end: the first class's rows lie
//! ahead of the second's, by a count that changes between fires, in either
//! order, over lanes that hold keys of earlier fires. A fire replays the body
//! the load recorded whatever rows lie ahead.

use crate::backend::Seated;
use poem::ops::{attn, elemwise, gather, ssm};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_over, planes};
use crate::ssm::dyn_conv::{Base, reference};

const STREAMS: [&str; 2] = ["front", "back"];
const TAPS: u32 = 2;
/// Each stream's channels a tap of a row's own covers, and its side.
const GROUP: [u32; 2] = [8, 4];
const SIDE: [u32; 2] = [0, 1];
/// Each fire's rows of the front lane and of the back's, the keys each held
/// before it, and whether the back's lane is given first.
const FIRES: [([u32; 2], [u32; 2], bool); 7] = [
    ([3, 8], [0, 0], false),
    ([8, 5], [3, 8], false),
    ([1, 8], [11, 13], false),
    ([1, 3], [12, 21], false),
    ([5, 6], [13, 24], true),
    ([7, 2], [18, 30], false),
    ([3, 8], [0, 0], false),
];

fn pitch(s: usize) -> u32 {
    2 * TAPS * (WIDTH / GROUP[s])
}

struct Blocks;

impl ForwardHybrid for Blocks {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        for stream in STREAMS {
            let planes = [u64::from(WIDTH); 2];
            states.kv(format!("{stream}.kv"), Dtype::Bf16, planes, WIDTH);
        }
        states
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let arms = [0, 1].map(|s| {
            let stream = STREAMS[s];
            let own = inputs.on(fact::switch_is("stream", stream));
            let weight = |what: &str, rows: u32, width: u32| {
                let shape = [u64::from(rows), u64::from(width)];
                Weight::sym(format!("{stream}.{what}"), shape, Dtype::Bf16)
            };
            let x = gather::embed(&own.tokens(), &weight("rows", VOCAB, WIDTH), VOCAB);
            let taps = weight("taps", VOCAB, pitch(s));
            let taps = gather::embed(&own.tokens(), &taps, VOCAB);
            let base = weight("base", 2 * TAPS, WIDTH);
            let y = ssm::dyn_conv(&x, &taps, &base, SIDE[s], TAPS, GROUP[s]);
            let row = format!("{stream}.kv");
            let (page, offset) = (own.write_page(&row), own.write_offset(&row));
            attn::kv_append(&x, Some(&x), own.kv(&row), &page, &offset);
            let ends = attn::kv_ends(&own.request_of_token(), own.kv(&row));
            [&y, &ends].map(|v| elemwise::cast(v, Dtype::F32))
        });
        let [[front, front_ends], [back, back_ends]] = arms;
        let landed = [
            Value::merge(vec![front, back]),
            Value::merge(vec![front_ends, back_ends]),
        ];
        let rows = gather::concat_cols(&[&landed[0], &landed[1]]);
        let read = gather::gather_rows(&rows, &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

fn tokens(s: usize, rows: u32) -> Vec<u32> {
    (0..rows)
        .map(|r| (r * 5 + 3 + 7 * s as u32) % VOCAB)
        .collect()
}

#[test]
fn two_classes_convolve_and_end_on_their_own_rows_wherever_the_other_s_lie() {
    let mut weights = planes();
    let (_, seed) = weights.remove("embed").expect("the miniature's table");
    for s in [0, 1] {
        let tables = [
            ("rows", VOCAB, WIDTH),
            ("taps", VOCAB, pitch(s)),
            ("base", 2 * TAPS, WIDTH),
        ];
        for (at, (name, rows, width)) in tables.into_iter().enumerate() {
            let turn = 2 * (3 * s + at) + 3;
            let values = (0..(rows * width) as usize)
                .map(|i| seed[(i * turn + 17 * turn) % seed.len()])
                .collect();
            let shape = vec![u64::from(rows), u64::from(width)];
            weights.insert(format!("{}.{name}", STREAMS[s]), (shape, values));
        }
    }
    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_over(
        "drafted-blocks",
        &Blocks,
        weights,
        4,
        None,
        crate::gpu::device_boot(),
        1,
    )
    else {
        return;
    };
    let want = |s: usize, tokens: &[u32], held: u32| -> Vec<Vec<f64>> {
        let rows_of = |what: &str| -> Vec<Vec<f32>> {
            let (shape, values) = &planes[&format!("{}.{what}", STREAMS[s])];
            let width = shape[1] as usize;
            (tokens.iter())
                .map(|&t| values[t as usize * width..][..width].to_vec())
                .collect()
        };
        let base = Base {
            taps_of: &planes[&format!("{}.base", STREAMS[s])].1,
            side: SIDE[s] as usize,
            taps: TAPS as usize,
            group: GROUP[s] as usize,
        };
        let mut rows = reference(&rows_of("rows"), &rows_of("taps"), &base);
        for row in &mut rows {
            row.push(f64::from(held + tokens.len() as u32 - 1));
        }
        rows
    };
    let shell = engine.shell_mut().expect("loaded");
    let counts = |shell: &mut crate::backend::Shell| {
        [
            shell.walked_for_window_serving() + shell.walked_for_mix_serving(),
            shell.unkept_serving(),
            shell.filled_serving(),
            shell.eager_serving(),
        ]
    };
    let _ = counts(shell);
    let every: Vec<u32> = (0..8).collect();
    let mut wrong = Vec::new();
    let mut walked = Vec::new();
    for (rows, held, back_first) in FIRES {
        let order: [usize; 2] = if back_first { [1, 0] } else { [0, 1] };
        let streams = [0, 1].map(|s| tokens(s, rows[s]));
        let seats: Vec<Seated<'_>> = (order.iter())
            .map(|&s| Seated {
                held: Some(held[s]),
                readout: Some(&every[..rows[s] as usize]),
                ..Seated::of(crate::backend::Lane {
                    slot: s as u32,
                    word: (trace.facts)
                        .word(&Request::new(rows[s], false).switched("stream", STREAMS[s])),
                    tokens: &streams[s],
                })
            })
            .collect();
        let got = shell.fire_seated(&seats).expect("the fire runs");
        walked.push((rows, counts(shell)));
        for (got, &s) in got.iter().zip(&order) {
            let want = want(s, &streams[s], held[s]);
            assert_eq!(got.len(), want.concat().len(), "{rows:?}: every row read");
            for (r, (got, want)) in got.chunks(want[0].len()).zip(&want).enumerate() {
                let (end, want_end) = (got[got.len() - 1], want[want.len() - 1]);
                let near =
                    |(g, w): (&f32, &f64)| (f64::from(*g) - w).abs() <= w.abs() / 256.0 + 1e-4;
                if f64::from(end) != want_end || !got.iter().zip(want).all(near) {
                    wrong.push(format!(
                        "{rows:?} over {held:?}, {} row {r}: {got:?}, not {want:?}",
                        STREAMS[s]
                    ));
                }
            }
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    if <crate::backend::Api as backend_gpu::serve::Serve>::RECORDS {
        for (rows, counts) in walked {
            assert_eq!(
                counts, [0; 4],
                "{rows:?}: walked for its windows, with no recording, for its fill, or eager"
            );
        }
    }
}
