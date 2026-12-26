#![cfg(feature = "device")]
//! A row reads its keys between its floor and its ceiling (`attn.paged`'s
//! `floor` and `ceiling`, its last key outright): an encoder-decoder's token
//! reads the tokens past its memory, and the memory before it, both from one
//! kv. Its bounds ride each fire's rows, so a replayed body reads the next
//! fire's.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::{Masking, Readout};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Trace, Weight, ops};
use poem_compiler::Budget;

const VOCAB: u32 = 128;
const WIDTH: u64 = 128;
const HEADS: u32 = 2;
const SM_SCALE: f32 = 4.0;
const KV_ROW: &str = "kv";
/// A row's floor: this many keys behind its own.
const BEHIND: u32 = 5;
/// A row's ceiling, where its position holds it: this many keys behind its own.
const SHORT: u32 = 2;

/// One attention layer whose rows read from a floor to a ceiling behind them.
#[derive(Clone, Copy, Debug)]
struct Micro {
    head_dim: u32,
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS * self.head_dim);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], self.head_dim);
        spec
    }

    fn forward(&self, inputs: Input) {
        use ops::elemwise::{cast, fill, ge, max, select, sub};
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS * self.head_dim);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let ids = inputs.tokens();
        let x = ops::gather::embed(&ids, &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        let pages = inputs.kv(KV_ROW);
        ops::attn::kv_append(
            &k,
            Some(&v),
            pages,
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let p = cast(&inputs.positions(), Dtype::F32);
        let zero = fill(&p, 0.0);
        let floor = cast(&max(&sub(&p, &fill(&p, BEHIND as f32)), &zero), Dtype::I32);
        let short = fill(&p, SHORT as f32);
        let ceiling = cast(
            &select(&ge(&p, &short), &sub(&p, &short), &fill(&p, -1.0)),
            Dtype::I32,
        );
        let plan = ops::attn::plan(&inputs, HEADS, HEADS, self.head_dim, None);
        let a = ops::attn::paged(
            &q,
            &plan,
            pages,
            self.head_dim,
            HEADS,
            SM_SCALE,
            ops::attn::PagedOpts {
                causal: true,
                floor: Some(&floor),
                ceiling: Some(&ceiling),
                ..Default::default()
            },
        )
        .unwrap()
        .0;
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

fn tokens(rows: u32) -> Vec<u32> {
    (0..rows).map(|at| (at * 5 + at / 7) % VOCAB).collect()
}

/// Each lane's fires on the device, every row read out.
fn device(
    trace: &Trace,
    path: &Path,
    graphs: Graphs,
    lanes: &[(Vec<u32>, Vec<u32>)],
    masks: &[Option<Masking>],
) -> Vec<Vec<f32>> {
    let contract = contract_for(trace, path).expect("the random planes fit the trace");
    let longest = lanes.iter().map(|(tokens, _)| tokens.len() as u32);
    let context = longest.max().unwrap_or(0).next_power_of_two().max(64);
    let mut shell = Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((graphs, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(
            trace.clone(),
            &contract,
            path,
            Budget::new(lanes.len() as u32, context),
            context,
            lanes.len() as u32,
        )
    })
    .expect("the shell loads");
    for slot in 0..lanes.len() {
        shell.open(slot as u32).expect("the slot opens");
    }
    let mut out = vec![Vec::new(); lanes.len()];
    let mut held = vec![0usize; lanes.len()];
    for fire in 0..lanes[0].1.len() {
        let rows: Vec<&[u32]> = (lanes.iter().zip(&held))
            .map(|((tokens, fires), &held)| &tokens[held..held + fires[fire] as usize])
            .collect();
        let every: Vec<Vec<u32>> = rows.iter().map(|r| (0..r.len() as u32).collect()).collect();
        let seated: Vec<Seated<'_>> = (rows.iter().zip(&every).enumerate())
            .map(|(slot, (rows, every))| {
                let mask = masks.get(slot).and_then(Option::as_ref);
                let lane = Lane {
                    slot: slot as u32,
                    word: (trace.facts).word(&Request::new(rows.len() as u32, mask.is_some())),
                    tokens: rows,
                };
                Seated {
                    readout: Some(every),
                    ..match mask {
                        Some(mask) => Seated::masked(lane, mask),
                        None => Seated::of(lane),
                    }
                }
            })
            .collect();
        let reads: Vec<Readout> = every.iter().cloned().map(Readout::Rows).collect();
        let got = shell.fire_rows(&seated, &reads).expect("the fire runs");
        for (lane, got) in got.into_iter().enumerate() {
            out[lane].extend(got);
            held[lane] += rows[lane].len();
        }
    }
    out
}

/// A lane's fires written out: row `i` reads key `j` where `reads(i, j)`.
fn written(
    weights: &Weights,
    head_dim: usize,
    tokens: &[u32],
    fires: &[u32],
    reads: &dyn Fn(usize, usize) -> bool,
) -> Vec<f32> {
    let (width, vocab, heads) = (WIDTH as usize, VOCAB as usize, HEADS as usize);
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let embed = weights.get("embed");
    let through = |plane: &str| -> Vec<Vec<f32>> {
        let w = weights.get(plane);
        (tokens.iter())
            .map(|&t| {
                let x = &embed[t as usize * width..][..width];
                w.chunks(width).map(|w| dot(x, w)).collect()
            })
            .collect()
    };
    let (q, k, v) = (through("q"), through("k"), through("v"));
    let (mut out, mut at, mut held) = (Vec::new(), 0usize, 0usize);
    for &fire in fires {
        held += fire as usize;
        while at < held {
            let mut a = vec![0f32; heads * head_dim];
            let keys: Vec<usize> = (0..held).filter(|&j| reads(at, j)).collect();
            for h in 0..heads {
                let span = h * head_dim..(h + 1) * head_dim;
                let score: Vec<f32> = (keys.iter())
                    .map(|&j| SM_SCALE * dot(&q[at][span.clone()], &k[j][span.clone()]))
                    .collect();
                let top = score.iter().copied().fold(f32::MIN, f32::max);
                let sum: f32 = score.iter().map(|s| (s - top).exp()).sum();
                for (&j, s) in keys.iter().zip(&score) {
                    let p = (s - top).exp() / sum;
                    for (a, v) in a[span.clone()].iter_mut().zip(&v[j][span.clone()]) {
                        *a += p * v;
                    }
                }
            }
            let h: Vec<f32> = (weights.get("o").chunks(heads * head_dim))
                .map(|w| dot(&a, w))
                .collect();
            out.extend((0..vocab).map(|t| dot(&h, &embed[t * width..][..width])));
            at += 1;
        }
    }
    out
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0f32, |worst, (a, b)| worst.max((a - b).abs()))
}

const NEAR: f32 = 1e-4;

// Two lanes of three fires each, a prompt then shorter steps, at a head width
// FA2 serves and at one the split kernel does: each row reads from its floor
// to its ceiling, and reads none it would causally past them.
#[test]
fn a_row_reads_from_its_floor_to_its_ceiling() {
    if !crate::common::require_device() {
        return;
    }
    let lanes = [(tokens(40), vec![24, 8, 8]), (tokens(33), vec![17, 8, 8])];
    for head_dim in [64, 32] {
        let micro = Micro { head_dim };
        let trace = poem::trace_hybrid("bounds-micro", &micro, Platform::Cuda);
        let dir = tempfile::tempdir().expect("a scratch directory");
        let weights = Weights::random(&trace, 4421);
        let path = weights.write(dir.path());
        let masks = vec![None, None];
        let got = device(&trace, &path, Graphs::Off, &lanes, &masks);
        let replayed = device(&trace, &path, Graphs::On, &lanes, &masks);
        for (((tokens, fires), got), replayed) in lanes.iter().zip(&got).zip(&replayed) {
            let bounded = |i: usize, j: usize| {
                let floor = i.saturating_sub(BEHIND as usize);
                let last = if i >= SHORT as usize {
                    i - SHORT as usize
                } else {
                    i
                };
                floor <= j && j <= last
            };
            let want = written(&weights, head_dim as usize, tokens, fires, &bounded);
            let off = worst(got, &want).max(worst(replayed, &want));
            assert!(off <= NEAR, "{micro:?} {fires:?}: the device is {off} away");
        }
    }
}
