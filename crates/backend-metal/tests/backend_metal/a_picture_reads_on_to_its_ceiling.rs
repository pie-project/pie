#![cfg(target_vendor = "apple")]

//! A causal row reads on to its ceiling (`attn.paged`'s `ceiling`): a
//! picture's rows read one another, its window still behind each row, and a
//! second fire reads its own ceilings, not the first's.

use std::collections::HashMap;

use backend_metal::Lane;
use backend_metal::serve::Seated;
use engine::fire::{Mask, Masking};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops};

use super::a_scattered_pool_serves_the_same_logits::{fixture_from, load_with, seeded};

pub(crate) const VOCAB: u32 = 128;
pub(crate) const WIDTH: u64 = 128;
pub(crate) const HEADS: u32 = 2;
pub(crate) const KV_ROW: &str = "kv";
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

/// A scale at which the seeded planes' scores spread by about one: every
/// key read weighs.
pub(crate) fn sm_scale(head_dim: u32) -> f32 {
    4.0e4 / (head_dim as f32).sqrt()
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
            sm_scale(self.head_dim),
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

/// Row `at` of a lane of which `held` keys are written, reading key `j`
/// where `reads(j)`.
pub(crate) fn written(
    planes: &HashMap<String, Vec<f32>>,
    head_dim: usize,
    tokens: &[u32],
    at: usize,
    held: usize,
    reads: &dyn Fn(usize) -> bool,
) -> Vec<f32> {
    let width = WIDTH as usize;
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let embed = &planes["embed"];
    let through = |plane: &str, at: usize| -> Vec<f32> {
        let x = &embed[tokens[at] as usize * width..][..width];
        planes[plane].chunks(width).map(|w| dot(x, w)).collect()
    };
    let q = through("q", at);
    let keys: Vec<(Vec<f32>, Vec<f32>)> = (0..held)
        .filter(|&j| reads(j))
        .map(|j| (through("k", j), through("v", j)))
        .collect();
    let mut a = vec![0f32; HEADS as usize * head_dim];
    for span in (0..HEADS as usize).map(|h| h * head_dim..(h + 1) * head_dim) {
        let score: Vec<f32> = (keys.iter())
            .map(|(k, _)| sm_scale(head_dim as u32) * dot(&q[span.clone()], &k[span.clone()]))
            .collect();
        let top = score.iter().copied().fold(f32::MIN, f32::max);
        let sum: f32 = score.iter().map(|s| (s - top).exp()).sum();
        for ((_, v), s) in keys.iter().zip(&score) {
            let p = (s - top).exp() / sum;
            for (a, v) in a[span.clone()].iter_mut().zip(&v[span.clone()]) {
                *a += p * v;
            }
        }
    }
    let h: Vec<f32> = (planes["o"].chunks(a.len())).map(|w| dot(&a, w)).collect();
    embed.chunks(width).map(|w| dot(&h, w)).collect()
}

/// `a` from `b`, over `b`'s length.
pub(crate) fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    norm(&mut a.iter().zip(b).map(|(a, b)| a - b)) / norm(&mut b.iter().copied())
}

// Two lanes whose fires read out a row inside a picture, whose keys ahead
// the same fire writes; the second fires' pictures lie elsewhere. At each
// stamped head width, beside a text lane stating a mask of every key, so the
// pictured lanes' bounds hold where a fire carries masks; and without one.
#[test]
fn a_picture_reads_on_to_its_last_row_within_its_window() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let pictured = [
        (tokens(96, &[(20, 48), (70, 96)]), [48usize, 48]),
        (tokens(80, &[(3, 20), (28, 40), (44, 80)]), [40, 40]),
    ];
    let stated = Masking::Extent(Mask::new(vec![0, 64], 64));
    let widths = [
        (64, false),
        (64, true),
        (128, true),
        (256, true),
        (512, true),
    ];
    for (head_dim, masked) in widths {
        let micro = Micro { head_dim, masked };
        let trace = poem::trace_hybrid("ceiling-micro", &micro, Platform::Metal);
        let fixture = fixture_from(trace, "ceiling-micro");
        let planes: HashMap<String, Vec<f32>> = seeded(&fixture.trace)
            .into_iter()
            .map(|(name, _, _, bytes)| (name, crate::common::bf16_floats(&bytes)))
            .collect();
        let mut lanes = pictured.to_vec();
        if masked {
            lanes.push((tokens(64, &[]), [32, 32]));
        }
        let mut shell = load_with(&fixture, 256);
        for slot in 0..lanes.len() {
            shell.open(slot as u32).expect("the slot opens");
        }
        // Each fire's rows read out: its last, and one in a picture.
        for fire in 0..2 {
            let from = |lane: &(Vec<u32>, [usize; 2])| lane.1[..fire].iter().sum::<usize>();
            let inside = 6u32;
            let reads: Vec<[u32; 1]> = (lanes.iter())
                .map(|lane| [lane.1[fire] as u32 - inside])
                .collect();
            let seated: Vec<Seated<'_>> = (lanes.iter().enumerate())
                .map(|(slot, lane)| {
                    let mask = (slot == 2).then_some(&stated);
                    let rows = &lane.0[from(lane)..][..lane.1[fire]];
                    Seated {
                        mask,
                        readout: Some(&reads[slot]),
                        ..Seated::of(Lane {
                            slot: slot as u32,
                            word: (fixture.trace.facts)
                                .word(&Request::new(rows.len() as u32, mask.is_some())),
                            tokens: rows,
                        })
                    }
                })
                .collect();
            let got = shell.fire_seated(&seated).expect("the fire runs");
            for (lane, got) in lanes.iter().zip(&got) {
                let held = from(lane) + lane.1[fire];
                let at = held - inside as usize;
                let last = at + lane.0[at].saturating_sub(PICTURE) as usize;
                let near = |j: usize| at < j + WINDOW as usize;
                let answer = |reads: &dyn Fn(usize) -> bool| {
                    written(&planes, head_dim as usize, &lane.0, at, held, reads)
                };
                let got = &got[..VOCAB as usize];
                let off = apart(got, &answer(&|j| j <= last && near(j)));
                let causal = apart(got, &answer(&|j| j <= at && near(j)));
                assert!(off < 0.02, "{micro:?} fire {fire}: {off} away");
                assert!(
                    last == at || causal > 5.0 * off.max(0.01),
                    "{micro:?} fire {fire}: reading causally is only {causal} away"
                );
            }
        }
    }
}
