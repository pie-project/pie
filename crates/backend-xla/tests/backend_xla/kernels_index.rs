//! The sparse-attention indexer against host references.

use backend_xla::bench::{Bench, round_bf16};
use backend_xla::handle::{KvPool, Tensor};
use backend_xla::lower::attn::index;
use dtype::Dtype;

const PS: usize = 4;
/// Request 0 holds pages 3, 1, 4; request 1 pages 0, 2.
const PAGES: [&[u32]; 2] = [&[3, 1, 4], &[0, 2]];
const CELLS: usize = 5 * PS;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf16s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| round_bf16(self.next() * scale)).collect()
    }
}

fn cell(req: usize, pos: usize) -> usize {
    PAGES[req][pos / PS] as usize * PS + pos % PS
}

fn kv_pool(b: &mut Bench, keys: Tensor) -> KvPool {
    let indices: Vec<u32> = PAGES.iter().flat_map(|p| p.iter().copied()).collect();
    let pi = b.u32(indices.len() as u32, 1, &indices);
    let pp = b.u32(3, 1, &[0, 3, 5]);
    KvPool {
        keys,
        values: keys,
        page_indices: pi,
        page_indptr: pp,
        page_size: PS as i32,
        max_pages: 3,
        seq_stride: u64::from(keys.width),
        head_stride: u64::from(keys.width),
        keys_map: backend_xla::lower::stablehlo::tensor::PageMap::IDENTITY,
        values_map: backend_xla::lower::stablehlo::tensor::PageMap::IDENTITY,
    }
}

/// The GPU's bisected pick (kernels-slang's `attn/index.slang` top-k).
fn bisect_select(scores: &[f32], topk: usize) -> Vec<i32> {
    let nkeys = scores.len();
    if nkeys <= topk {
        return (0..topk)
            .map(|n| if n < nkeys { n as i32 } else { -1 })
            .collect();
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for s in scores {
        lo = lo.min(*s);
        hi = hi.max(*s);
    }
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        let cnt = scores.iter().filter(|s| **s >= mid).count();
        if cnt > topk {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut out: Vec<i32> = (0..nkeys)
        .filter(|&j| scores[j] >= hi)
        .map(|j| j as i32)
        .take(topk)
        .collect();
    out.resize(topk, -1);
    out
}

#[test]
fn the_index_ranks_cached_keys_and_keeps_the_top_k() {
    let (heads, d, top_k) = (3usize, 8usize, 3usize);
    let mut rng = Rng(5);
    let keys0 = rng.bf16s(CELLS * d, 1.0);
    let rows = 5usize;
    let positions = [1i32, 11, 6, 7, 0];
    let reqs = [0i32, 0, 1, 1, 1];
    let q = rng.bf16s(rows * heads * d, 1.0);
    let w = rng.bf16s(rows * heads, 1.0);
    for (ratio, weighted) in [(1usize, true), (2, false)] {
        let mut b = Bench::new();
        let qt = b.bf16(rows as u32, (heads * d) as u32, &q);
        let wt = b.bf16(rows as u32, heads as u32, &w);
        let keys = b.bf16(CELLS as u32, d as u32, &keys0);
        let pt = b.i32(rows as u32, 1, &positions);
        let rt = b.i32(rows as u32, 1, &reqs);
        let sel = b.zeros(Dtype::I32, rows as u32, top_k as u32);
        let pool = kv_pool(&mut b, keys);
        if !b
            .run(|ctx| {
                index::topk(
                    ctx,
                    qt,
                    weighted.then_some(wt),
                    &pool,
                    pt,
                    rt,
                    heads as u32,
                    d as u32,
                    top_k as u32,
                    ratio as u32,
                    false,
                    sel,
                )
            })
            .unwrap()
        {
            return;
        }
        let got = b.read_i32(sel);
        for r in 0..rows {
            let nkeys = ((positions[r] + 1) as usize / ratio).min(3 * PS / ratio);
            let scores: Vec<f32> = (0..nkeys)
                .map(|j| {
                    let c = cell(reqs[r] as usize, (j + 1) * ratio - 1);
                    (0..heads)
                        .map(|h| {
                            let qh = &q[(r * heads + h) * d..(r * heads + h + 1) * d];
                            let dot: f32 = qh
                                .iter()
                                .zip(&keys0[c * d..(c + 1) * d])
                                .map(|(a, b)| a * b)
                                .sum();
                            dot.max(0.0) * if weighted { w[r * heads + h] } else { 1.0 }
                        })
                        .sum()
                })
                .collect();
            assert_eq!(
                &got[r * top_k..(r + 1) * top_k],
                &bisect_select(&scores, top_k)[..],
                "ratio {ratio} row {r} scores {scores:?}"
            );
        }
    }
}
