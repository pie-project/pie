//! A row reads its keys between its floor and its ceiling (`attn.paged`'s
//! `floor` and `ceiling`, its last key outright; below 0 its own): an
//! encoder-decoder's token reads the tokens past its memory, and the memory
//! before it, from one kv. The bounds of CUDA's test, on the host.

use backend_cpu::Forward;
use backend_cpu::forward::Values;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops};

const VOCAB: u32 = 32;
const WIDTH: u64 = 16;
const HEADS: u32 = 2;
const HEAD_DIM: u32 = 8;
const SM_SCALE: f32 = 0.5;
/// A row's floor: this many keys behind its own.
const BEHIND: u32 = 5;
/// A row's ceiling, where its position holds it: this many keys behind its own.
const SHORT: u32 = 2;

struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS * HEAD_DIM);
        spec.kv("kv", Dtype::F32, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        use ops::elemwise::{cast, fill, ge, max, select, sub};
        let plane = u64::from(HEADS * HEAD_DIM);
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::F32);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        let pages = inputs.kv("kv");
        ops::attn::kv_append(
            &k,
            Some(&v),
            pages,
            &inputs.write_page("kv"),
            &inputs.write_offset("kv"),
        );
        let p = cast(&inputs.positions(), Dtype::F32);
        let zero = fill(&p, 0.0);
        let floor = cast(&max(&sub(&p, &fill(&p, BEHIND as f32)), &zero), Dtype::I32);
        let short = fill(&p, SHORT as f32);
        let ceiling = cast(
            &select(&ge(&p, &short), &sub(&p, &short), &fill(&p, -1.0)),
            Dtype::I32,
        );
        let plan = ops::attn::plan(&inputs, HEADS, HEADS, HEAD_DIM, None);
        let a = ops::attn::paged(
            &q,
            &plan,
            pages,
            HEAD_DIM,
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
        poem::output("a", &a, None);
    }
}

fn plane(name: &str, len: usize) -> Vec<f32> {
    let salt = name
        .bytes()
        .fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
    (0..len)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt);
            ((h >> 8) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

#[test]
fn a_row_reads_from_its_floor_to_its_ceiling() {
    let trace = poem::trace_hybrid("bounds-micro", &Micro, Platform::Cuda);
    let mut forward = Forward::new(trace, None, &plane).expect("the miniature loads");
    let tokens: Vec<u32> = (0..20).map(|at| (at * 5 + at / 7) % VOCAB).collect();
    let mut got = Vec::new();
    let mut held = 0usize;
    for fire in [12usize, 4, 4] {
        let outs = forward
            .step(&tokens[held..held + fire], held as u32, 0)
            .expect("the step runs");
        let a = outs.iter().find(|o| o.name == "a").expect("read out a");
        let Values::F32(v) = &a.values else {
            panic!("a float output")
        };
        got.extend_from_slice(v);
        held += fire;
    }
    // On the host: each row against keys [max(0, p - BEHIND), p - SHORT (p below SHORT: p)].
    let (width, plane_w, hd) = (
        WIDTH as usize,
        (HEADS * HEAD_DIM) as usize,
        HEAD_DIM as usize,
    );
    let (embed, wq, wk, wv) = (
        plane("embed", VOCAB as usize * width),
        plane("q", plane_w * width),
        plane("k", plane_w * width),
        plane("v", plane_w * width),
    );
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    let through = |w: &[f32]| -> Vec<Vec<f32>> {
        tokens
            .iter()
            .map(|&t| {
                let x = &embed[t as usize * width..][..width];
                w.chunks(width).map(|w| dot(x, w)).collect()
            })
            .collect()
    };
    let (q, k, v) = (through(&wq), through(&wk), through(&wv));
    for (i, row) in got.chunks(plane_w).enumerate() {
        let first = i.saturating_sub(BEHIND as usize);
        let last = if i >= SHORT as usize {
            i - SHORT as usize
        } else {
            i
        };
        for h in 0..HEADS as usize {
            let span = h * hd..(h + 1) * hd;
            let scores: Vec<f32> = (first..=last)
                .map(|j| SM_SCALE * dot(&q[i][span.clone()], &k[j][span.clone()]))
                .collect();
            let top = scores.iter().copied().fold(f32::MIN, f32::max);
            let sum: f32 = scores.iter().map(|s| (s - top).exp()).sum();
            for d in 0..hd {
                let want: f32 = (first..=last)
                    .zip(&scores)
                    .map(|(j, s)| (s - top).exp() / sum * v[j][h * hd + d])
                    .sum();
                let off = (row[h * hd + d] - want).abs();
                assert!(
                    off < 1e-4,
                    "row {i} head {h} dim {d}: {} against {want}",
                    row[h * hd + d]
                );
            }
        }
    }
}
