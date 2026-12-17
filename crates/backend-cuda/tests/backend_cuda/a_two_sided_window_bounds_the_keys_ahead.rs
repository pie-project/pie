#![cfg(feature = "device")]

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cpu::forward::{Forward, Values};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::{Mask, Masking, Readout};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Trace, Weight, fact, ops};
use poem_compiler::Budget;

const VOCAB: u32 = 128;
const WIDTH: u64 = 128;
const HEADS: u32 = 2;
const SM_SCALE: f32 = 4.0;
const KV_ROW: &str = "kv";

/// One attention layer.
#[derive(Clone, Copy, Debug)]
struct Micro {
    head_dim: u32,
    window: Option<u32>,
    ahead: Option<u32>,
    causal: bool,
    /// Whether its lanes state which keys they read.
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
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS * self.head_dim);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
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
        let lanes = if self.masked {
            inputs.on(fact::has(fact::Mask))
        } else {
            inputs.clone()
        };
        let q = if self.masked {
            q.on(fact::has(fact::Mask))
        } else {
            q
        };
        let plan = ops::attn::plan(&lanes, HEADS, HEADS, self.head_dim, self.window);
        let mask = self.masked.then(|| lanes.mask());
        let a = ops::attn::paged(
            &q,
            &plan,
            pages,
            self.head_dim,
            HEADS,
            SM_SCALE,
            ops::attn::PagedOpts {
                window: self.window,
                mask: mask.as_ref(),
                causal: self.causal,
                ahead: self.ahead,
                ..Default::default()
            },
        )
        .unwrap()
        .0;
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

/// The tokens at `from`: each 128 positions hold eight of their own, so a lane
/// that loses some of its keys loses what no other key says.
fn tokens(from: u32, rows: u32) -> Vec<u32> {
    (from..from + rows)
        .map(|at| (at / 128 * 8 + at * 5 % 8) % VOCAB)
        .collect()
}

/// Each fire's rows on the device: `lanes` state their own fires' lengths.
fn device(
    trace: &Trace,
    path: &Path,
    graphs: Graphs,
    lanes: &[&[u32]],
    mask: Option<&Masking>,
) -> Vec<Vec<f32>> {
    let contract = contract_for(trace, path).expect("the random planes fit the trace");
    let longest = lanes.iter().map(|fires| fires.iter().sum::<u32>());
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
    let mut out = vec![Vec::new(); lanes.len()];
    let mut held = vec![0; lanes.len()];
    for slot in 0..lanes.len() {
        shell.open(slot as u32).expect("the slot opens");
    }
    for fire in 0..lanes[0].len() {
        let rows: Vec<Vec<u32>> = (lanes.iter().zip(&held))
            .map(|(lane, &held)| tokens(held, lane[fire]))
            .collect();
        let every: Vec<Vec<u32>> = rows.iter().map(|r| (0..r.len() as u32).collect()).collect();
        let seated: Vec<Seated<'_>> = (rows.iter().zip(&every).enumerate())
            .map(|(slot, (rows, every))| {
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
            held[lane] += rows[lane].len() as u32;
        }
    }
    out
}

/// The same fires on the host.
fn host(trace: &Trace, weights: &Weights, fires: &[u32]) -> Vec<f32> {
    let mut forward = Forward::new(trace.clone(), None, &|name, _| weights.get(name).to_vec())
        .expect("the host builds");
    let (mut out, mut held) = (Vec::new(), 0);
    for &rows in fires {
        let word = trace.facts.word(&Request::new(rows, false));
        let outs = forward
            .step(&tokens(held, rows), held, word)
            .expect("the host steps");
        let logits = (outs.into_iter().find(|out| out.name == "logits")).expect("the logits");
        let Values::F32(values) = logits.values else {
            panic!("the logits are floats")
        };
        out.extend(values);
        held += rows;
    }
    out
}

/// The same fires written out: row `i` reads key `j` where `reads(i, j)`.
fn written(
    weights: &Weights,
    head_dim: usize,
    fires: &[u32],
    reads: &dyn Fn(i64, i64) -> bool,
) -> Vec<f32> {
    let (width, vocab, heads) = (WIDTH as usize, VOCAB as usize, HEADS as usize);
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let rows = fires.iter().sum::<u32>();
    let embed = weights.get("embed");
    let through = |plane: &str| -> Vec<Vec<f32>> {
        let w = weights.get(plane);
        (tokens(0, rows).iter())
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
            for h in 0..heads {
                let span = h * head_dim..(h + 1) * head_dim;
                let keys: Vec<usize> = (0..held).filter(|&j| reads(at as i64, j as i64)).collect();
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

/// Every reading of `micro` over `lanes` agrees, and one a key wider or
/// narrower, or with no bound ahead, is told apart.
fn agree(micro: Micro, lanes: &[&[u32]]) {
    let trace = poem::trace_hybrid("two-sided-micro", &micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let weights = Weights::random(&trace, 2209);
    let path = weights.write(dir.path());
    let behind = micro.window.map_or(i64::MAX, i64::from);
    let ahead = match micro.ahead {
        _ if micro.causal => 0,
        Some(keys) => i64::from(keys),
        None => i64::MAX,
    };
    let head_dim = micro.head_dim as usize;
    let got = device(&trace, &path, Graphs::Off, lanes, None);
    let replayed = device(&trace, &path, Graphs::On, lanes, None);
    for ((fires, got), replayed) in lanes.iter().zip(&got).zip(&replayed) {
        let reads = |behind: i64, ahead: i64| {
            written(&weights, head_dim, fires, &|i, j| {
                i - j < behind && j - i <= ahead
            })
        };
        let want = reads(behind, ahead);
        let on_host = worst(&host(&trace, &weights, fires), &want);
        assert!(
            on_host <= NEAR,
            "{micro:?} {fires:?}: the host is {on_host} away"
        );
        let off = worst(got, &want).max(worst(replayed, &want));
        assert!(off <= NEAR, "{micro:?} {fires:?}: the device is {off} away");
        // (one key in a hundred moves a row less than this test can tell)
        let past = |bound: i64| fires.iter().any(|&rows| i64::from(rows) > bound);
        let mut others = Vec::new();
        if ahead <= 8 && past(ahead + 1) {
            others.extend([
                ("a key more ahead", behind, ahead + 1),
                ("a key fewer ahead", behind, ahead - 1),
            ]);
        }
        if behind <= 16 && past(behind + 1) {
            others.extend([
                ("a key more behind", behind + 1, ahead),
                ("a key fewer behind", behind - 1, ahead),
            ]);
        }
        if ahead < i64::MAX && past(3 * ahead) {
            others.push(("every key ahead", behind, i64::MAX));
        }
        for (what, behind, ahead) in others {
            let apart = worst(got, &reads(behind, ahead));
            assert!(
                apart > 5.0 * NEAR,
                "{micro:?} {fires:?}: {what} is only {apart} away"
            );
        }
    }
}

// Transformers' local attention of `width` reads `|i - j| <= width // 2`: the
// row's own key, as many behind it and as many ahead, an odd width's last key
// dropped. At lengths under the window, at it and well past it, at a head
// width FA2 serves and at one the split kernel does.
#[test]
fn a_two_sided_window_reads_as_far_ahead_as_behind() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    for head_dim in [64, 32] {
        for width in [16u32, 17, 128] {
            let half = width / 2;
            let micro = Micro {
                head_dim,
                window: Some(half + 1),
                ahead: Some(half),
                causal: false,
                masked: false,
            };
            for rows in [
                half - 1,
                half + 1,
                half + 2,
                width,
                width + 1,
                3 * width + 5,
            ] {
                agree(micro, &[&[rows]]);
            }
            // lanes of their own lengths, then a second prompt and a single row
            agree(micro, &[&[width + 3, half + 9, 1], &[5, 2 * width + 1, 1]]);
        }
    }
}

// A causal window ends at its row, whatever a two-sided one does.
#[test]
fn a_causal_window_reads_no_key_ahead() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    for head_dim in [64, 32] {
        let micro = Micro {
            head_dim,
            window: Some(16),
            ahead: None,
            causal: true,
            masked: false,
        };
        for rows in [8, 16, 17, 300] {
            agree(micro, &[&[rows]]);
        }
        agree(micro, &[&[40, 8, 1]]);
    }
}

// A window with no bound ahead (a block drafter's) reads every key its lane
// holds past the row.
#[test]
fn a_window_with_no_bound_ahead_reads_every_key_ahead() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    for head_dim in [64, 32] {
        let micro = Micro {
            head_dim,
            window: Some(16),
            ahead: None,
            causal: false,
            masked: false,
        };
        for rows in [8, 16, 17, 100, 256] {
            agree(micro, &[&[rows]]);
        }
        agree(micro, &[&[40, 8, 1]]);
    }
}

// Past the window and a tile, where FA2 cuts a tile's keys over more than one
// block: every key ahead is in some block's share.
#[test]
fn a_window_with_no_bound_ahead_loses_no_key_of_a_long_lane() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let micro = Micro {
        head_dim: 64,
        window: Some(16),
        ahead: None,
        causal: false,
        masked: false,
    };
    for rows in [257, 272, 300, 400] {
        agree(micro, &[&[rows]]);
    }
    // DiffusionGemma's: a canvas of 256 rows behind a prompt past the window
    agree(
        Micro {
            head_dim: 256,
            window: Some(1024),
            ahead: None,
            causal: false,
            masked: false,
        },
        &[&[1100, 256]],
    );
}

// A causal lane's mask shows it no key ahead: one that admits every key, the
// rows' own later ones among them, reads what the window alone does, and one
// with gaps reads the window less its gaps.
#[test]
fn a_mask_shows_a_causal_window_no_key_ahead() {
    if !backend_cuda::device::present() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let rows = 300u32;
    for head_dim in [64, 32] {
        let micro = Micro {
            head_dim,
            window: Some(16),
            ahead: None,
            causal: true,
            masked: true,
        };
        let trace = poem::trace_hybrid("two-sided-micro", &micro, Platform::Cuda);
        let dir = tempfile::tempdir().expect("a scratch directory");
        let weights = Weights::random(&trace, 2209);
        let path = weights.write(dir.path());
        // runs of keys left out and kept, in turn: five kept of every eight
        let gaps: Vec<u32> = [0, 5]
            .into_iter()
            .chain([3, 5].repeat(36))
            .chain([3, 4])
            .collect();
        assert_eq!(gaps.iter().sum::<u32>(), rows);
        for (runs, kept) in [(vec![0, rows], 8), (gaps, 5)] {
            let shows = |j: i64| j % 8 < kept;
            let mask = Masking::Extent(Mask::new(runs, u64::from(rows)));
            let causal = written(&weights, head_dim as usize, &[rows], &|i, j| {
                j <= i && i - j < 16 && shows(j)
            });
            let open = written(&weights, head_dim as usize, &[rows], &|i, j| {
                i - j < 16 && shows(j)
            });
            for graphs in [Graphs::Off, Graphs::On] {
                let got = device(&trace, &path, graphs, &[&[rows]], Some(&mask));
                let off = worst(&got[0], &causal);
                assert!(
                    off <= NEAR,
                    "{micro:?} {graphs:?}: the device is {off} away"
                );
                let apart = worst(&got[0], &open);
                assert!(
                    apart > 5.0 * NEAR,
                    "{micro:?}: a key ahead is only {apart} away"
                );
            }
        }
    }
}
