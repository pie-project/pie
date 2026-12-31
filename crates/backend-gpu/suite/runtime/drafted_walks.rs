//! Two classes of one fire, each drafting over its own readouts: the first
//! class's rows lie ahead of the second's, by a count that changes between
//! fires, in either order. Each class picks its own candidates and walks them
//! by a selector, and walks its logits by a Markov head, over weights and
//! forms of its own, so a class's row the other's launch wrote is no answer of
//! its own. Every plane a launch lands is read back whole.

use crate::backend::Seated;
use poem::ops::{elemwise, gather, sampling, ssm};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight, fact};

use super::outputs::{Loaded, VOCAB, WIDTH, loaded_over, planes};
use crate::sampling::{markov_walk, selector_walk, topk};

const STREAMS: [&str; 2] = ["front", "back"];
/// Each stream's scored rows start here, and its block's rows in the
/// Markov walk; every block ends at position [`END`].
const FIRST: [u32; 2] = [1, 0];
const BLOCK: [u32; 2] = [8, 4];
const END: u32 = 7;
/// The taps, zero, of a short convolution over each stream's own state: a
/// lane that keeps none is seated in no body.
const TAPS: u32 = 4;
const K: u32 = 4;
/// Each fire's rows of the front lane and of the back's, and whether the
/// back's lane is given first. Behind one row the back's lie where the load
/// recorded them, and its fires replay that at other counts; behind more
/// they lie where no recording's do.
const FIRES: [([u32; 2], bool); 10] = [
    ([3, 8], false),
    ([8, 8], false),
    ([8, 5], false),
    ([1, 8], false),
    ([1, 3], false),
    ([1, 6], false),
    ([5, 6], true),
    ([8, 8], true),
    ([2, 7], false),
    ([3, 8], false),
];

fn table(name: String) -> Weight {
    Weight::sym(name, [u64::from(VOCAB), u64::from(WIDTH)], Dtype::Bf16)
}

struct Drafts;

impl ForwardHybrid for Drafts {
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
        let rows = inputs.readout_rows();
        let read = |v: &Value| gather::gather_rows(v, &rows);
        let logits = read(&Value::merge(
            STREAMS
                .map(|s| {
                    let own = inputs.on(fact::switch_is("stream", s));
                    let x = gather::embed(&own.tokens(), &table(format!("{s}.logits")), VOCAB);
                    let taps = Weight::sym(
                        format!("{s}.taps"),
                        [u64::from(WIDTH), u64::from(TAPS)],
                        Dtype::Bf16,
                    );
                    let state = own.state(&format!("{s}.conv"));
                    elemwise::add(&x, &ssm::causal_conv1d(&x, &taps, None, state, TAPS))
                })
                .to_vec(),
        ));
        let ends = sampling::argmax(&[&gather::embed(
            &inputs.tokens(),
            &table("ends".into()),
            VOCAB,
        )]);
        let (tokens, positions, ends) = (
            read(&inputs.tokens()),
            read(&inputs.positions()),
            read(&ends),
        );
        let arms = [0, 1].map(|s| {
            let own = |v: &Value| v.on(fact::switch_is("stream", STREAMS[s]));
            let weight = |what: &str| table(format!("{}.{what}", STREAMS[s]));
            let x = own(&logits);
            let (unary, cand) = sampling::top_k(&x, K);
            let selected = sampling::selector_walk(
                &cand,
                &unary,
                (s == 0).then_some(&x),
                &own(&tokens),
                &weight("pred"),
                &weight("succ"),
                FIRST[s],
            );
            let (biased, picks) = sampling::markov_walk(
                &x,
                &own(&tokens),
                &own(&positions),
                &own(&ends),
                &weight("embed"),
                &weight("head"),
                BLOCK[s],
            );
            let [cand, selected, biased, picks] =
                [&cand, &selected, &biased, &picks].map(|v| elemwise::cast(v, Dtype::F32));
            [unary, cand, selected, picks, biased]
        });
        let [front, back] = arms;
        let landed: Vec<Value> = front
            .into_iter()
            .zip(back)
            .map(|(f, b)| Value::merge(vec![f, b]))
            .collect();
        poem::output(
            "logits",
            &gather::concat_cols(&landed.iter().collect::<Vec<_>>()),
            None,
        );
    }
}

fn tokens(s: usize, rows: u32) -> Vec<u32> {
    (0..rows)
        .map(|r| (r * 5 + 3 + 7 * s as u32) % VOCAB)
        .collect()
}

#[test]
fn two_classes_draft_over_their_own_rows_wherever_the_other_s_lie() {
    let mut weights = planes();
    let (_, seed) = weights.remove("embed").expect("the miniature's table");
    let shape = vec![u64::from(VOCAB), u64::from(WIDTH)];
    for (at, name) in STREAMS
        .iter()
        .flat_map(|s| ["logits", "pred", "succ", "embed", "head"].map(|w| format!("{s}.{w}")))
        .enumerate()
    {
        // Each table the miniature's, turned and signed its own way.
        let sign = |i: usize| {
            if (i * (at + 3) / 7).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let turned = (0..seed.len())
            .map(|i| seed[(i * (2 * at + 3) + 17 * at) % seed.len()] * sign(i))
            .collect();
        weights.insert(name, (shape.clone(), turned));
    }
    let ends = (0..VOCAB * WIDTH)
        .map(|i| f32::from(u8::from(i % WIDTH == END)))
        .collect();
    weights.insert("ends".into(), (shape, ends));
    for stream in STREAMS {
        let taps = vec![0.0; (WIDTH * TAPS) as usize];
        let shape = vec![u64::from(WIDTH), u64::from(TAPS)];
        weights.insert(format!("{stream}.taps"), (shape, taps));
    }

    let Some(Loaded {
        mut engine,
        trace,
        planes,
        dir,
        ..
    }) = loaded_over(
        "drafted-walks",
        &Drafts,
        weights,
        4,
        None,
        crate::gpu::device_boot(),
        1,
    )
    else {
        return;
    };
    let width = WIDTH as usize;
    let want = |s: usize, tokens: &[u32]| -> Vec<Vec<f32>> {
        let plane = |what: &str| planes[&format!("{}.{what}", STREAMS[s])].1.as_slice();
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let logits: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| plane("logits")[t as usize * width..][..width].to_vec())
            .collect();
        let (unary, cand): (Vec<Vec<f32>>, Vec<Vec<i32>>) = logits
            .iter()
            .map(|row| topk::reference(row, K as usize).into_iter().unzip())
            .unzip();
        let selected = selector_walk::reference(
            &cand,
            &unary,
            (s == 0).then_some(&logits),
            ids[0],
            &selector_walk::Books {
                pred: plane("pred"),
                succ: plane("succ"),
                rank: width,
            },
            FIRST[s] as usize,
        );
        let positions: Vec<i32> = (0..ids.len() as i32).collect();
        let (biased, picks) = markov_walk::reference(
            &logits,
            &ids,
            &positions,
            &vec![END as i32; ids.len()],
            &markov_walk::Head {
                embed: plane("embed"),
                head: plane("head"),
                rank: width,
            },
            BLOCK[s] as i32,
        );
        (0..ids.len())
            .map(|r| {
                let mut row = unary[r].clone();
                row.extend(cand[r].iter().map(|&c| c as f32));
                row.extend([selected[r] as f32, picks[r] as f32]);
                row.extend(&biased[r]);
                row
            })
            .collect()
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
    let fire =
        |shell: &mut crate::backend::Shell, rows: [u32; 2], back_first, read: [&[u32]; 2]| {
            let order: [usize; 2] = if back_first { [1, 0] } else { [0, 1] };
            let streams = [0, 1].map(|s| tokens(s, rows[s]));
            let seats: Vec<Seated<'_>> = (order.iter().enumerate())
                .map(|(slot, &s)| Seated {
                    held: Some(0),
                    readout: Some(read[s]),
                    ..Seated::of(crate::backend::Lane {
                        slot: slot as u32,
                        word: (trace.facts)
                            .word(&Request::new(rows[s], false).switched("stream", STREAMS[s])),
                        tokens: &streams[s],
                    })
                })
                .collect();
            shell.fire_seated(&seats)
        };
    let every: Vec<u32> = (0..8).collect();
    let exact = 2 * K as usize + 2;
    let mut wrong = Vec::new();
    let mut walked = Vec::new();
    for (rows, back_first) in FIRES {
        let order: [usize; 2] = if back_first { [1, 0] } else { [0, 1] };
        let streams = [0, 1].map(|s| tokens(s, rows[s]));
        let read = rows.map(|rows| &every[..rows as usize]);
        let got = fire(shell, rows, back_first, read).expect("the fire runs");
        walked.push((rows, counts(shell)));
        for (slot, &s) in order.iter().enumerate() {
            let got = &got[slot];
            let want = want(s, &streams[s]);
            assert_eq!(got.len(), want.concat().len(), "{rows:?}: every row read");
            for (r, (got, want)) in got.chunks(want[0].len()).zip(&want).enumerate() {
                let near = |(g, w): (&f32, &f32)| (g - w).abs() <= w.abs() / 256.0 + 1e-4;
                if got[..exact] != want[..exact]
                    || !got[exact..].iter().zip(&want[exact..]).all(near)
                {
                    wrong.push(format!(
                        "{rows:?} back first {back_first}, {} row {r}: {got:?}, not {want:?}",
                        STREAMS[s]
                    ));
                }
            }
        }
    }
    let partial = fire(shell, [8, 8], false, [&every, &every[7..]]);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    if <crate::backend::Api as backend_gpu::serve::Serve>::RECORDS {
        for (rows, [windowed, unkept, filled, eager]) in walked {
            assert_eq!([unkept, filled, eager], [0; 3], "{rows:?}: no recording");
            assert!(
                rows[0] > 1 || windowed == 0,
                "{rows:?}: walked, not replayed"
            );
        }
    }
    let why = partial
        .expect_err("a block read out in part is refused")
        .to_string();
    assert!(why.contains("a drafted block's lane reads out"), "{why}");
}
