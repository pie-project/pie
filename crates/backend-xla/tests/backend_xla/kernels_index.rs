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

/// The rule every engine picks by: the k-th largest score, then every key
/// above it and the earliest of its equals until `topk` are taken,
/// ascending; a row of no more than `topk` keys takes every one.
fn ranked_select(scores: &[f32], topk: usize) -> Vec<i32> {
    let nkeys = scores.len();
    if nkeys <= topk {
        return (0..topk)
            .map(|n| if n < nkeys { n as i32 } else { -1 })
            .collect();
    }
    let mut sorted = scores.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let kth = sorted[topk - 1];
    let mut ties = topk - scores.iter().filter(|s| **s > kth).count();
    let mut out: Vec<i32> = (0..nkeys)
        .filter(|&j| {
            let tie = scores[j] == kth && ties > 0;
            ties -= usize::from(tie);
            scores[j] > kth || tie
        })
        .map(|j| j as i32)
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
                &ranked_select(&scores, top_k)[..],
                "ratio {ratio} row {r} scores {scores:?}"
            );
        }
    }
}

/// Keys tied at the cut fill the budget by index: scores 3 0 0 0 0 keep the
/// first two zeros beside the three; scores all equal keep the first three;
/// 3 1 2 1 0 keep the first of the two ones; two keys keep both.
#[test]
fn tied_keys_fill_the_budget_by_index() {
    let (d, top_k) = (8usize, 3usize);
    // Request 0's first five positions score 3 0 0 0 0 by their first
    // feature, request 1's 3 1 2 1 0.
    let mut keys0 = vec![0.0f32; CELLS * d];
    for (req, scores) in [[3.0f32, 0.0, 0.0, 0.0, 0.0], [3.0, 1.0, 2.0, 1.0, 0.0]]
        .iter()
        .enumerate()
    {
        for (pos, s) in scores.iter().enumerate() {
            keys0[cell(req, pos) * d] = *s;
        }
    }
    // (each row's query: +1 or -1 on the first feature; -1 scores every
    // key 0 after the relu; and its head's weight: an infinite one scores a
    // key of 0 NaN (0 · inf), a NaN one every key NaN, never taken: none is
    // named past those taken)
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let rows: [(i32, i32, f32, f32, [i32; 3]); 8] = [
        (4, 0, 1.0, 1.0, [0, 1, 2]),
        (4, 0, -1.0, 1.0, [0, 1, 2]),
        (4, 1, 1.0, 1.0, [0, 1, 2]),
        (1, 1, 1.0, 1.0, [0, 1, -1]),
        (4, 0, 1.0, inf, [0, -1, -1]),
        (4, 0, 1.0, -inf, [0, -1, -1]),
        (4, 0, 1.0, nan, [-1, -1, -1]),
        (4, 0, 1.0, -nan, [-1, -1, -1]),
    ];
    let mut q = vec![0.0f32; rows.len() * d];
    for (r, row) in rows.iter().enumerate() {
        q[r * d] = row.2;
    }
    let w: Vec<f32> = rows.iter().map(|r| r.3).collect();
    let n = rows.len();
    let positions: Vec<i32> = rows.iter().map(|r| r.0).collect();
    let reqs: Vec<i32> = rows.iter().map(|r| r.1).collect();
    let mut b = Bench::new();
    let qt = b.bf16(n as u32, d as u32, &q);
    let wt = b.bf16(n as u32, 1, &w);
    let keys = b.bf16(CELLS as u32, d as u32, &keys0);
    let pt = b.i32(n as u32, 1, &positions);
    let rt = b.i32(n as u32, 1, &reqs);
    let sel = b.zeros(Dtype::I32, n as u32, top_k as u32);
    let pool = kv_pool(&mut b, keys);
    if !b
        .run(|ctx| {
            index::topk(
                ctx,
                qt,
                Some(wt),
                &pool,
                pt,
                rt,
                1,
                d as u32,
                top_k as u32,
                1,
                false,
                sel,
            )
        })
        .unwrap()
    {
        return;
    }
    let want: Vec<i32> = rows.iter().flat_map(|r| r.4).collect();
    assert_eq!(b.read_i32(sel), want);
}
