#![cfg(feature = "device")]
//! A causal row reads on to its ceiling (`attn.paged`'s `ceiling`): a
//! picture's rows read one another, its window still behind each row. Its
//! ceilings ride each fire's rows, so a replayed body reads the next fire's.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::{Mask, Masking, Readout};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Trace, Weight, ops};
use poem_compiler::Budget;

const VOCAB: u32 = 128;
const WIDTH: u64 = 128;
const HEADS: u32 = 2;
const SM_SCALE: f32 = 4.0;
const KV_ROW: &str = "kv";
const WINDOW: u32 = 16;
/// A token at or past this is a picture's row, its distance to the
/// picture's last row past it.
const PICTURE: u32 = 64;

/// One windowed attention layer whose rows read on to a ceiling the tokens
/// state.
#[derive(Clone, Copy, Debug)]
struct Micro {
    head_dim: u32,
    /// Whether its lanes may state which keys they read: a fire one lane
    /// of which states a mask reads every lane's bits.
    masked: bool,
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS * self.head_dim);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], self.head_dim);
        spec
    }

    fn forward(&self, inputs: Input) {
        use ops::elemwise::{add, cast, fill, ge, select, sub};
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
        let t = cast(&ids, Dtype::F32);
        let first = fill(&t, PICTURE as f32);
        let past = select(&ge(&t, &first), &sub(&t, &first), &fill(&t, 0.0));
        let ceiling = cast(
            &add(&cast(&inputs.positions(), Dtype::F32), &past),
            Dtype::I32,
        );
        let plan = ops::attn::plan(&inputs, HEADS, HEADS, self.head_dim, Some(WINDOW));
        let mask = self.masked.then(|| inputs.whole_mask());
        let a = ops::attn::paged(
            &q,
            &plan,
            pages,
            self.head_dim,
            HEADS,
            SM_SCALE,
            ops::attn::PagedOpts {
                window: Some(WINDOW),
                mask: mask.as_ref(),
                causal: true,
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

/// A lane's rows: text, but in its pictures `[from, to)`, whose rows count
/// down to their last.
fn tokens(rows: u32, pictures: &[(u32, u32)]) -> Vec<u32> {
    (0..rows)
        .map(|at| {
            match pictures
                .iter()
                .find(|&&(from, to)| (from..to).contains(&at))
            {
                Some(&(_, to)) => PICTURE + (to - 1 - at),
                None => (at * 5 + at / 7) % PICTURE,
            }
        })
        .collect()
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

// Two lanes, the first with two pictures and text between, one of them longer
// than the window; a second fire of each the same length with its pictures
// elsewhere, which a replayed body reads as its own. At a head width FA2
// serves and at one the split kernel does; and again with the first lane
// stating a mask that admits every key, which its ceilings still bound.
#[test]
fn a_picture_reads_on_to_its_last_row_within_its_window() {
    if !crate::common::require_device() {
        return;
    }
    let pictured = [
        (
            tokens(96, &[(5, 29), (33, 41), (52, 60), (70, 90)]),
            vec![48, 48],
        ),
        (tokens(80, &[(3, 20), (44, 75)]), vec![40, 40]),
    ];
    // A text lane stating a mask of every key: the fire reads its pictured
    // lanes' bounds through the masked arm.
    let stated = Masking::Extent(Mask::new(vec![0, 64], 64));
    for (head_dim, masked) in [(64, false), (32, false), (64, true), (32, true)] {
        let micro = Micro { head_dim, masked };
        let mut lanes = pictured.to_vec();
        let mut masks = vec![None, None];
        if masked {
            lanes.push((tokens(64, &[]), vec![32, 32]));
            masks.push(Some(stated.clone()));
        }
        let trace = poem::trace_hybrid("ceiling-micro", &micro, Platform::Cuda);
        let dir = tempfile::tempdir().expect("a scratch directory");
        let weights = Weights::random(&trace, 2213);
        let path = weights.write(dir.path());
        let got = device(&trace, &path, Graphs::Off, &lanes, &masks);
        let replayed = device(&trace, &path, Graphs::On, &lanes, &masks);
        for (((tokens, fires), got), replayed) in lanes.iter().zip(&got).zip(&replayed) {
            let last = |i: usize| match tokens[i] {
                t if t >= PICTURE => i + (t - PICTURE) as usize,
                _ => i,
            };
            let window = WINDOW as usize;
            let want = written(&weights, head_dim as usize, tokens, fires, &|i, j| {
                j <= last(i) && i < j + window
            });
            let off = worst(got, &want).max(worst(replayed, &want));
            assert!(off <= NEAR, "{micro:?} {fires:?}: the device is {off} away");
            let causal = written(&weights, head_dim as usize, tokens, fires, &|i, j| {
                j <= i && i < j + window
            });
            let apart = worst(got, &causal);
            assert!(
                !tokens.iter().any(|&t| t >= PICTURE) || apart > 5.0 * NEAR,
                "{micro:?}: reading causally is only {apart} away"
            );
        }
    }
}
