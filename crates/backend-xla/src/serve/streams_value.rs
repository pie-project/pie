//! Two streams of unequal width through whole fires, with values: the wide
//! one's lane keeps a recurrent state beside attention under a window, both
//! in one record, the narrow one's a state alone. Each gathers its own
//! readouts and projects them before the two merge into the output's ring: a
//! class that read the whole fire's readouts, or a record whose pieces lay
//! over one another, would answer another row's values.

use poem::ops::{attn, elemwise, gather, linear, ssm};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Value, Weight, fact};

use super::whole_fires::Fires;
use super::{Lane, Seated};
use crate::bench::round_bf16;

const STREAMS: [&str; 2] = ["wide", "narrow"];
const WIDTHS: [usize; 2] = [128, 64];
const OUT: usize = 32;
const VOCAB: usize = 64;
const TAPS: usize = 4;
const HEAD: usize = 64;
const WINDOW: usize = 20;
const SCALE: f32 = 0.25;

struct Streams;

impl ForwardHybrid for Streams {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        for (stream, width) in STREAMS.into_iter().zip(WIDTHS) {
            let slab = [TAPS as u64, width as u64];
            states.state(format!("{stream}.taps"), slab, Dtype::Bf16);
        }
        let plane = WIDTHS[0] as u64;
        (states.kv("kv", Dtype::Bf16, [plane, plane], HEAD as u32)).window(WINDOW as u32);
        states
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        let arms = [0, 1].map(|s| {
            let (stream, width) = (STREAMS[s], WIDTHS[s] as u64);
            let arm = inputs.on(fact::switch_is("stream", stream));
            let w = |name: &str, shape: [u64; 2]| {
                Weight::sym(format!("{stream}.{name}"), shape, Dtype::Bf16)
            };
            let table = w("embed", [VOCAB as u64, width]);
            let x = gather::embed(&arm.tokens(), &table, VOCAB as u32);
            let (taps, state) = (w("conv", [width, TAPS as u64]), format!("{stream}.taps"));
            let conv = ssm::causal_conv1d(&x, &taps, None, arm.state(&state), TAPS as u32);
            let mut x = elemwise::add(&x, &conv);
            if s == 0 {
                let of = |name: &str| linear::matmul(&x, &w(name, [width; 2]));
                let (page, at) = (arm.write_page("kv"), arm.write_offset("kv"));
                attn::kv_append(&of("k"), Some(&of("v")), arm.kv("kv"), &page, &at);
                let (heads, head) = ((WIDTHS[0] / HEAD) as u32, HEAD as u32);
                let window = Some(WINDOW as u32);
                let plan = attn::plan(&arm, heads, heads, head, window);
                let opts = attn::PagedOpts {
                    causal: true,
                    window,
                    ..Default::default()
                };
                let (o, _) =
                    attn::paged(&of("q"), &plan, arm.kv("kv"), head, heads, SCALE, opts).unwrap();
                x = elemwise::add(&x, &o);
            }
            let read = gather::gather_rows(&x, &arm.readout_rows());
            linear::matmul(&read, &w("out", [OUT as u64, width]))
        });
        poem::output("rows", &Value::merge(arms.to_vec()), None);
    }
}

fn weight(name: &str, n: usize) -> Vec<f32> {
    let gain = match name.split_once('.').map(|(_, of)| of) {
        Some("embed") => 48.0,
        Some("conv") => 30.0,
        Some("out") => 12.0,
        _ => 3.0,
    };
    let v = backend_cpu::deterministic_weights(23)(name, n);
    v.iter().map(|x| round_bf16(x * gain)).collect()
}

fn through(x: &[f32], w: &[f32]) -> Vec<f32> {
    let dot = |row: &[f32]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
    w.chunks(x.len()).map(|row| round_bf16(dot(row))).collect()
}

fn sum(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| round_bf16(a + b)).collect()
}

/// Every row the stream `s` answers over `tokens`, as its program says it.
fn written(s: usize, tokens: &[u32]) -> Vec<Vec<f32>> {
    let width = WIDTHS[s];
    let w = |name: &str, n: usize| weight(&format!("{}.{name}", STREAMS[s]), n);
    let (embed, taps) = (w("embed", VOCAB * width), w("conv", width * TAPS));
    let rows: Vec<&[f32]> = (tokens.iter())
        .map(|&t| &embed[t as usize * width..][..width])
        .collect();
    let mut held: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    (0..tokens.len())
        .map(|at| {
            // (the row and the three before it, the oldest at the first tap)
            let conv = |c: usize| {
                let of = |k: usize| {
                    (at + k + 1)
                        .checked_sub(TAPS)
                        .map_or(0.0, |row| rows[row][c])
                };
                let v: f32 = (0..TAPS).map(|k| taps[c * TAPS + k] * of(k)).sum();
                round_bf16(v / (1.0 + (-v).exp()))
            };
            let mut x = sum(rows[at], &(0..width).map(conv).collect::<Vec<_>>());
            if s == 0 {
                let of = |name: &str| through(&x, &w(name, width * width));
                held.push((of("k"), of("v")));
                let seen = &held[held.len().saturating_sub(WINDOW)..];
                x = sum(&x, &attends(&of("q"), seen));
            }
            through(&x, &w("out", OUT * width))
        })
        .collect()
}

/// `q`'s row over the keys and values `held`, every one.
fn attends(q: &[f32], held: &[(Vec<f32>, Vec<f32>)]) -> Vec<f32> {
    let mut out = Vec::with_capacity(q.len());
    for cut in (0..q.len() / HEAD).map(|h| h * HEAD..(h + 1) * HEAD) {
        let score = |k: &[f32]| -> f32 {
            let (q, k) = (&q[cut.clone()], &k[cut.clone()]);
            SCALE * q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>()
        };
        let scores: Vec<f32> = held.iter().map(|(k, _)| score(k)).collect();
        let top = scores.iter().copied().fold(f32::MIN, f32::max);
        let share: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let all: f32 = share.iter().sum();
        for c in cut {
            let mixed: f32 = held.iter().zip(&share).map(|((_, v), p)| p * v[c]).sum();
            out.push(round_bf16(mixed / all));
        }
    }
    out
}

/// A lane of a fire: its stream, its rows and those it reads out (one of the
/// wide stream's: a lane that keeps a kv reads its further ones by a program
/// of their own).
type Asked<'a> = (usize, usize, &'a [u32]);

#[test]
fn each_stream_reads_its_own_readouts_and_its_record_s_every_piece() {
    let trace = poem::trace_hybrid("two streams", &Streams, Platform::Xla);
    let mut fires = Fires::of(&trace, 64, &weight);
    let records = fires.records(2);
    assert!(records[0].len() > 1, "one record, a ring and a state");
    let tokens = [0, 1].map(|s: u32| -> Vec<u32> {
        (0..60)
            .map(|i| (i * 13 + 5 * s + 7) % VOCAB as u32)
            .collect()
    });
    let want = [0, 1].map(|s| written(s, &tokens[s]));
    // (an entry is a sum of bf16 products as large as its row's largest: two
    // steps of that, 2^-8 of it each, are its rounding)
    let bound = |row: &[f32]| row.iter().fold(0f32, |most, v| most.max(v.abs())) / 128.0;
    let apart = |a: &[f32], b: &[f32]| {
        let far = 20.0 * bound(a).max(bound(b));
        a.iter().zip(b).any(|(a, b)| (a - b).abs() > far)
    };
    let every: Vec<&Vec<f32>> = want.iter().flatten().collect();
    assert!(
        (0..every.len()).all(|i| (0..i).all(|j| apart(every[i], every[j]))),
        "every row of both streams tells itself from every other"
    );

    let prompts: &[Asked<'_>] = &[(0, 33, &[32]), (1, 7, &[2, 6])];
    let steps: &[Asked<'_>] = &[(1, 1, &[0]), (0, 1, &[0])];
    // The wide lane's 19 rows from row 34 span more pages than its ring: they
    // lie on pages of the fire's own, the first filled from the ring, and the
    // last of them reads back to row 33 there.
    let few: &[Asked<'_>] = &[(1, 3, &[0, 2]), (0, 19, &[18])];
    let alone: &[Asked<'_>] = &[(1, 1, &[0])];
    let turned: &[Asked<'_>] = &[(0, 1, &[0]), (1, 1, &[0])];
    let mut held = [0usize; 2];
    for (n, fire) in [prompts, steps, few, alone, turned, steps]
        .into_iter()
        .enumerate()
    {
        let lanes: Vec<Seated<'_>> = (fire.iter())
            .map(|&(s, rows, read)| {
                let request = Request::new(rows as u32, false).switched("stream", STREAMS[s]);
                Seated {
                    held: Some(held[s] as u32),
                    folded: held[s] as u32,
                    fixed: &records[s],
                    readout: Some(read),
                    ..Seated::of(Lane {
                        slot: s as u32,
                        word: trace.facts.word(&request),
                        tokens: &tokens[s][held[s]..held[s] + rows],
                    })
                }
            })
            .collect();
        let Some((got, handed)) = fires.fire(&lanes) else {
            return;
        };
        // Each lane is handed its own rows, in the order it names them.
        assert_eq!(handed.len(), fire.len());
        for (&(s, _, read), rows) in fire.iter().zip(&handed) {
            assert_eq!(rows.len(), read.len(), "fire {n}, {}", STREAMS[s]);
            for (&r, &row) in read.iter().zip(rows) {
                let (at, got) = (held[s] + r as usize, &got[row as usize * OUT..][..OUT]);
                let want = &want[s][at];
                for (c, (got, wanted)) in got.iter().zip(want).enumerate() {
                    assert!(
                        (got - wanted).abs() <= bound(want),
                        "fire {n}, {} row {at} column {c}: {got}, not {wanted}",
                        STREAMS[s]
                    );
                }
            }
        }
        for &(s, rows, _) in fire {
            held[s] += rows;
        }
    }
}
