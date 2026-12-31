#![cfg(feature = "device")]
//! `attn.paged` reads each row's keys as its program bounds them: a window
//! behind it and ahead, a floor and a ceiling of the row's own, and a lane's
//! mask beside them. Bounds ride each fire's rows, so a replayed body reads
//! the next fire's. Each answers the attention written out here, on the
//! walked road and the replayed one.

use crate::common::Weights;
use crate::common::micro::{self, KV_ROW, WIDTH, w};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Seated, Shell};
use engine::fire::{Mask, Masking, Readout};
use poem::ops::elemwise::{add, cast, fill, ge, max, select, sub};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, ops};
use poem_compiler::Budget;
use poem_compiler::testing::worst;

const VOCAB: u32 = 128;
const HEADS: u32 = 2;
/// Large enough that a key read or missed moves its row.
const SM_SCALE: f32 = 4.0;

/// The keys a row reads.
#[derive(Clone, Copy, Debug)]
enum Bounds {
    /// Every key its lane holds, those past it too.
    Every,
    /// `behind` rows to its own, itself among them, and `ahead` past it (none
    /// where causal; every one the lane holds where none is stated).
    Window {
        behind: u32,
        ahead: Option<u32>,
        causal: bool,
    },
    /// From five behind it to two behind it, or to its own where it has no two.
    Behind,
    /// The first rows alone, for a row past them, beside a causal read of
    /// every key and one of the rows past them; summed.
    Memory(u32),
    /// A window of 16 behind it, and to its picture's last row; where `masks`,
    /// under a lane's mask.
    Picture { masks: bool },
}

/// Tokens from here on are a picture's, each counting the rows to its last.
const PICTURE: u32 = 64;

#[derive(Clone, Copy, Debug)]
struct Micro {
    head_dim: u32,
    bounds: Bounds,
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        micro::kv(&mut spec, HEADS, self.head_dim);
        spec
    }

    fn forward(&self, inputs: Input) {
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let ids = inputs.tokens();
        let x = ops::gather::embed(&ids, &table, VOCAB);
        let q = micro::projected(&inputs, &x, HEADS * self.head_dim);
        let window = match self.bounds {
            Bounds::Window { behind, .. } => Some(behind),
            Bounds::Picture { .. } => Some(16),
            Bounds::Every | Bounds::Behind | Bounds::Memory(_) => None,
        };
        let plan = ops::attn::plan(&inputs, HEADS, HEADS, self.head_dim, window);
        let read = |opts: ops::attn::PagedOpts<'_>| {
            let opts = ops::attn::PagedOpts { window, ..opts };
            let pages = inputs.kv(KV_ROW);
            let read = ops::attn::paged(&q, &plan, pages, self.head_dim, HEADS, SM_SCALE, opts);
            read.expect("recorded").0
        };
        let bounded = |floor, ceiling| {
            read(ops::attn::PagedOpts {
                causal: true,
                floor,
                ceiling,
                ..Default::default()
            })
        };
        let p = cast(&inputs.positions(), Dtype::F32);
        let at = |value: f32| fill(&p, value);
        let whole = |x| cast(&x, Dtype::I32);
        let a = match self.bounds {
            Bounds::Every => read(ops::attn::PagedOpts {
                causal: false,
                ..Default::default()
            }),
            Bounds::Window { ahead, causal, .. } => read(ops::attn::PagedOpts {
                causal,
                ahead,
                ..Default::default()
            }),
            Bounds::Behind => {
                let floor = whole(max(&sub(&p, &at(5.0)), &at(0.0)));
                let ceiling = select(&ge(&p, &at(2.0)), &sub(&p, &at(2.0)), &at(-1.0));
                bounded(Some(&floor), Some(&whole(ceiling)))
            }
            Bounds::Memory(rows) => {
                let past = ge(&p, &at(rows as f32));
                let ceiling = whole(select(&past, &at((rows - 1) as f32), &at(-1.0)));
                let own = whole(select(&past, &at(rows as f32), &at(0.0)));
                let first = whole(at(0.0));
                let memory = bounded(Some(&first), Some(&ceiling));
                add(
                    &add(&bounded(None, None), &bounded(Some(&own), None)),
                    &memory,
                )
            }
            Bounds::Picture { masks } => {
                let t = cast(&ids, Dtype::F32);
                let first = fill(&t, PICTURE as f32);
                let left = select(&ge(&t, &first), &sub(&t, &first), &fill(&t, 0.0));
                let ceiling = whole(add(&p, &left));
                let mask = masks.then(|| inputs.whole_mask());
                read(ops::attn::PagedOpts {
                    causal: true,
                    mask: mask.as_ref(),
                    ceiling: Some(&ceiling),
                    ..Default::default()
                })
            }
        };
        let h = ops::linear::matmul(&a, &w("o", WIDTH, u64::from(HEADS * self.head_dim)));
        poem::output("logits", &ops::linear::lm_head(&h, &table), None);
    }
}

/// A lane: its tokens, and how many of them each fire brings.
struct Rows {
    tokens: Vec<u32>,
    fires: Vec<u32>,
    mask: Option<Masking>,
}

impl Micro {
    /// The sets of keys row `i` of `tokens` reads, by the last row its lane
    /// holds: each read apart.
    fn reads(self, tokens: &[u32], i: usize, held: usize) -> Vec<(usize, usize)> {
        match self.bounds {
            Bounds::Window {
                behind,
                ahead,
                causal,
            } => {
                let last = match ahead {
                    _ if causal => i + 1,
                    Some(keys) => i + 1 + keys as usize,
                    None => held,
                };
                vec![((i + 1).saturating_sub(behind as usize), last.min(held))]
            }
            Bounds::Every => vec![(0, held)],
            Bounds::Behind if i < 2 => vec![(0, i + 1)],
            Bounds::Behind => vec![(i.saturating_sub(5), i - 1)],
            Bounds::Memory(rows) if i < rows as usize => vec![(0, i + 1); 3],
            Bounds::Memory(rows) => {
                let rows = rows as usize;
                vec![(0, i + 1), (rows, i + 1), (0, rows)]
            }
            Bounds::Picture { .. } => {
                let left = tokens[i].saturating_sub(PICTURE) as usize;
                vec![((i + 1).saturating_sub(16), i + 1 + left)]
            }
        }
    }

    /// Each row's logits, the attention written out.
    fn written(self, weights: &Weights, rows: &Rows) -> Vec<f32> {
        let (width, heads, d) = (WIDTH as usize, HEADS as usize, self.head_dim as usize);
        let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        let embed = weights.get("embed");
        let through = |plane: &str| -> Vec<Vec<f32>> {
            (rows.tokens.iter())
                .map(|&t| {
                    let x = &embed[t as usize * width..][..width];
                    let w = weights.get(plane).chunks(width);
                    w.map(|w| dot(x, w)).collect()
                })
                .collect()
        };
        let (q, k, v) = (through("q"), through("k"), through("v"));
        let (mut out, mut held) = (Vec::new(), 0);
        for &fire in &rows.fires {
            let first = held;
            held += fire as usize;
            for (i, q) in q.iter().enumerate().take(held).skip(first) {
                let mut a = vec![0f32; heads * d];
                for (from, to) in self.reads(&rows.tokens, i, held) {
                    for h in 0..heads {
                        let own = h * d..(h + 1) * d;
                        let scores: Vec<f32> = (from..to)
                            .map(|j| SM_SCALE * dot(&q[own.clone()], &k[j][own.clone()]))
                            .collect();
                        let top = scores.iter().copied().fold(f32::MIN, f32::max);
                        let sum: f32 = scores.iter().map(|s| (s - top).exp()).sum();
                        for (j, s) in (from..to).zip(&scores) {
                            let p = (s - top).exp() / sum;
                            for (a, v) in a[own.clone()].iter_mut().zip(&v[j][own.clone()]) {
                                *a += p * v;
                            }
                        }
                    }
                }
                let back = weights.get("o").chunks(heads * d);
                let h: Vec<f32> = back.map(|w| dot(&a, w)).collect();
                out.extend(embed.chunks(width).map(|w| dot(&h, w)));
            }
        }
        out
    }
}

/// Every row each of `sittings` read out on the card, its lanes' rows fire by
/// fire, one sitting after another on one load.
fn fired(
    (trace, path): (&poem::Trace, &std::path::Path),
    graphs: Graphs,
    chip: Option<&str>,
    sittings: &[Vec<Rows>],
) -> Vec<Vec<Vec<f32>>> {
    let contract = crate::common::contract_of(path, trace);
    let n = sittings.iter().map(|lanes| lanes.len() as u32).max();
    let n = n.expect("a sitting");
    let longest = (sittings.iter().flatten())
        .map(|lane| lane.tokens.len() as u32)
        .max();
    let context = longest.unwrap_or(0).next_power_of_two().max(64);
    let mut shell = Shell::load(Boot {
        knobs: Knobs {
            chip: chip.map(backend_cuda::chip::profile),
            ..micro::pinned(graphs)
        },
        ..crate::common::boot(
            trace.clone(),
            &contract,
            path,
            Budget::new(n, context),
            context,
            n,
        )
    })
    .expect("the layer loads");
    let mut sat = Vec::new();
    for lanes in sittings {
        for slot in 0..lanes.len() as u32 {
            shell.open(slot).expect("a slot opens");
        }
        let (mut out, mut held) = (vec![Vec::new(); lanes.len()], vec![0; lanes.len()]);
        for fire in 0..lanes[0].fires.len() {
            let every: Vec<Vec<u32>> = (lanes.iter())
                .map(|lane| (0..lane.fires[fire]).collect())
                .collect();
            let seated: Vec<Seated<'_>> = (lanes.iter().zip(&every).zip(&held).enumerate())
                .map(|(slot, ((lane, every), &held))| {
                    let request = Request::new(every.len() as u32, lane.mask.is_some());
                    let of = Lane {
                        slot: slot as u32,
                        word: trace.facts.word(&request),
                        tokens: &lane.tokens[held..held + every.len()],
                    };
                    Seated {
                        readout: Some(every),
                        ..match &lane.mask {
                            Some(mask) => Seated::masked(of, mask),
                            None => Seated::of(of),
                        }
                    }
                })
                .collect();
            let reads: Vec<Readout> = every.iter().cloned().map(Readout::Rows).collect();
            let got = shell.fire_rows(&seated, &reads).expect("the fire runs");
            for (lane, got) in got.into_iter().enumerate() {
                out[lane].extend(got);
                held[lane] += every[lane].len();
            }
        }
        sat.push(out);
    }
    sat
}

/// The lanes of each of `sittings` of `micro` answer the attention written
/// out, within `near`; and, where `others` misread a row, not theirs.
fn agree(
    micro: Micro,
    seed: u64,
    chip: Option<&str>,
    sittings: &[Vec<Rows>],
    near: f32,
    others: &[Bounds],
) {
    let trace = poem::trace_hybrid("bounds-micro", &micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let weights = Weights::random(&trace, seed);
    let path = weights.write(dir.path());
    let [walked, replayed] =
        [Graphs::Off, Graphs::On].map(|graphs| fired((&trace, &path), graphs, chip, sittings));
    let lanes = (sittings.iter().flatten())
        .zip(walked.iter().flatten())
        .zip(replayed.iter().flatten());
    for ((lane, walked), replayed) in lanes {
        let what = format!("{micro:?} {chip:?} {:?}", lane.fires);
        let want = micro.written(&weights, lane);
        let off = worst(walked, &want).max(worst(replayed, &want));
        assert!(off <= near, "{what}: the card is {off} away");
        for &bounds in others {
            let other = Micro { bounds, ..micro };
            let mut held = 0;
            let told = lane.fires.iter().any(|&fire| {
                let first = held;
                held += fire as usize;
                (first..held).any(|i| {
                    let [this, that] = [micro, other].map(|m| m.reads(&lane.tokens, i, held));
                    this != that
                })
            });
            let apart = worst(walked, &other.written(&weights, lane));
            assert!(!told || apart > near, "{what}: {bounds:?} is {apart} away");
        }
    }
}

/// Each 128 positions hold eight tokens of their own, so a lane that loses
/// some of its keys loses what no other key says.
fn spread(fires: &[u32]) -> Rows {
    Rows {
        tokens: (0..fires.iter().sum())
            .map(|at| (at / 128 * 8 + at * 5 % 8) % VOCAB)
            .collect(),
        fires: fires.to_vec(),
        mask: None,
    }
}

fn mixed(fires: &[u32]) -> Rows {
    Rows {
        tokens: (0..fires.iter().sum())
            .map(|at| (at * 5 + at / 7) % VOCAB)
            .collect(),
        fires: fires.to_vec(),
        mask: None,
    }
}

#[test]
fn a_window_reads_as_far_behind_and_ahead_as_stated() {
    if !crate::common::require_device() {
        return;
    }
    let window = |behind, ahead, causal| Bounds::Window {
        behind,
        ahead,
        causal,
    };
    for head_dim in [64, 32] {
        for width in [16u32, 17, 128] {
            let half = width / 2;
            let bounds = window(half + 1, Some(half), false);
            // (a key's part of a wide window is below what rounding moves)
            let others = match width {
                128 => vec![window(half + 1, None, false)],
                _ => vec![
                    window(half + 1, Some(half + 1), false),
                    window(half + 1, Some(half - 1), false),
                    window(half + 2, Some(half), false),
                    window(half, Some(half), false),
                    window(half + 1, None, false),
                ],
            };
            let micro = Micro { head_dim, bounds };
            let whole = [
                half - 1,
                half + 1,
                half + 2,
                width,
                width + 1,
                3 * width + 5,
            ];
            let mut sittings: Vec<_> = whole.map(|rows| vec![spread(&[rows])]).into();
            sittings.push(vec![
                spread(&[width + 3, half + 9, 1]),
                spread(&[5, 2 * width + 1, 1]),
            ]);
            agree(micro, 2209, None, &sittings, 1e-4, &others);
        }
        let bounds = window(16, None, true);
        let others = [window(17, None, true), window(15, None, true)];
        let sittings = [&[8][..], &[16], &[17], &[300], &[40, 8, 1]].map(|f| vec![spread(f)]);
        let micro = Micro { head_dim, bounds };
        agree(micro, 2209, None, &sittings, 1e-4, &others);
    }
    // No bound ahead: every key of a lane longer than a tile is read.
    let sittings = [257, 272, 300, 400].map(|rows| vec![spread(&[rows])]);
    let micro = Micro {
        head_dim: 64,
        bounds: window(16, None, false),
    };
    agree(micro, 2209, None, &sittings, 1e-4, &[]);
    let bounds = Bounds::Every;
    let causal = window(u32::MAX, None, true);
    let micro = Micro {
        head_dim: 64,
        bounds,
    };
    agree(micro, 1103, None, &[vec![mixed(&[7])]], 1e-4, &[causal]);
    let micro = Micro {
        head_dim: 256,
        bounds: window(1024, None, false),
    };
    agree(micro, 2209, None, &[vec![spread(&[1100, 256])]], 1e-4, &[]);
}

/// An encoder-decoder's token reads its memory, and the tokens past it, both
/// from one kv.
#[test]
fn a_row_reads_from_its_floor_to_its_ceiling() {
    if !crate::common::require_device() {
        return;
    }
    for head_dim in [64, 32] {
        let micro = Micro {
            head_dim,
            bounds: Bounds::Behind,
        };
        let lanes = vec![mixed(&[24, 8, 8]), mixed(&[17, 8, 8])];
        agree(micro, 4421, None, &[lanes], 2.5e-4, &[]);
    }
    // A lone row, and a short verify, over a long memory: read in splits.
    for head_dim in [64, 128] {
        for rows in [60u32, 590, 1500] {
            for chip in [None, Some("[kernel]\nsdpa.decode.gqa = true\n")] {
                let bounds = Bounds::Memory(rows);
                let sittings = [1, 8].map(|n| vec![mixed(&[rows + 2, n, n, n, n])]);
                agree(Micro { head_dim, bounds }, 4423, chip, &sittings, 5e-4, &[]);
            }
        }
    }
}

#[test]
fn a_picture_reads_on_to_its_last_row_within_its_window() {
    if !crate::common::require_device() {
        return;
    }
    // A picture's rows count down to its last, the rest are text.
    let pictured = |fires: &[u32], pictures: &[std::ops::Range<u32>]| Rows {
        tokens: (0..fires.iter().sum())
            .map(|at| match pictures.iter().find(|rows| rows.contains(&at)) {
                Some(rows) => PICTURE + (rows.end - 1 - at),
                None => (at * 5 + at / 7) % PICTURE,
            })
            .collect(),
        fires: fires.to_vec(),
        mask: None,
    };
    for (head_dim, masks) in [(64, false), (32, false), (64, true), (32, true)] {
        let mut lanes = vec![
            pictured(&[48, 48], &[5..29, 33..41, 52..60, 70..90]),
            pictured(&[40, 40], &[3..20, 44..75]),
        ];
        if masks {
            let stated = Masking::Extent(Mask::new(vec![0, 64], 64));
            lanes.push(Rows {
                mask: Some(stated),
                ..pictured(&[32, 32], &[])
            });
        }
        let causal = Bounds::Window {
            behind: 16,
            ahead: None,
            causal: true,
        };
        let bounds = Bounds::Picture { masks };
        agree(
            Micro { head_dim, bounds },
            2213,
            None,
            &[lanes],
            1e-4,
            &[causal],
        );
    }
}
