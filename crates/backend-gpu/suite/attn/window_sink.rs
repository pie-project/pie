//! `attn.window_sink` against its reference in f64: each row the `window`
//! keys of its request that end at the key its entry names (its own, one past
//! it as a drafted block's rows read, one before it, or none), a learned sink
//! a head in the denominator, one that takes most of a row and one that takes
//! next to nothing among them. The rows land whole and cut into two windows.

use backend_gpu::kernels_slang::attn::sdpa;
use backend_gpu::kernels_slang::ssm::RowSpan;
use backend_gpu::kernels_slang::{Tensor, Tier};
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, noise};

const QH: usize = 4;
const HD: usize = 512;
const PAGE: usize = 8;
/// Request 0 reads pages [3, 0, 5], request 1 pages [1, 2].
const PAGES: [u32; 5] = [3, 0, 5, 1, 2];
const INDPTR: [u32; 3] = [0, 3, 5];
const SINKS: [f32; QH] = [-20.0, 0.5, 2.0, 12.0];

#[test]
fn a_row_reads_the_window_that_ends_at_its_key_and_its_head_s_sink() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    // Causal rows, then a block of five that ends at its last, a request
    // each; the last row reads no key.
    let ends: Vec<i32> = (0..15).chain([19; 5]).chain([3, 9, 9, 7, -1]).collect();
    let owner: Vec<usize> = (0..ends.len()).map(|r| usize::from(r >= 20)).collect();
    let rows = ends.len();
    let slots = 6 * PAGE;
    let one = gpu.one_segment();
    let ((keys, kr), (values, vr)) = gpu.up_planes(&noise(1, slots * HD), &noise(2, slots * HD));
    let pool = crate::gpu::kv_planes(
        one,
        t(keys, slots, HD, Dtype::Bf16),
        t(values, slots, HD, Dtype::Bf16),
        t(gpu.up_u32(&PAGES), PAGES.len(), 1, Dtype::U32),
        t(gpu.up_u32(&INDPTR), 3, 1, Dtype::U32),
        PAGE as i32,
        HD as u64,
        HD as u64,
    );
    let (q, qr) = gpu.up(&noise(3, rows * QH * HD));
    let (sinks, sr) = gpu.up(&SINKS);
    let at = t(gpu.up_i32(&ends), rows, 1, Dtype::I32);
    let of: Vec<i32> = owner.iter().map(|&of| of as i32).collect();
    let of = t(gpu.up_i32(&of), rows, 1, Dtype::I32);
    let scale = 1.0 / (HD as f64).sqrt();
    let n = rows * QH * HD;
    for window in [6usize, 64] {
        let mut want = vec![0.0f64; n];
        for (r, row) in want.chunks_mut(QH * HD).enumerate() {
            let read = (ends[r] + 1 - window as i32).max(0)..ends[r] + 1;
            let cells: Vec<usize> = read
                .map(|key| {
                    let key = key as usize;
                    let page = PAGES[INDPTR[owner[r]] as usize + key / PAGE] as usize;
                    (page * PAGE + key % PAGE) * HD
                })
                .collect();
            for (h, head) in row.chunks_mut(HD).enumerate() {
                let query = &qr[(r * QH + h) * HD..][..HD];
                let weights: Vec<f64> = cells
                    .iter()
                    .map(|&cell| {
                        let dot: f64 = (query.iter().zip(&kr[cell..][..HD]))
                            .map(|(q, k)| f64::from(*q) * f64::from(*k))
                            .sum();
                        (dot * scale).exp()
                    })
                    .collect();
                let total = weights.iter().sum::<f64>() + f64::from(sr[h]).exp();
                for (d, out) in head.iter_mut().enumerate() {
                    *out = (cells.iter().zip(&weights))
                        .map(|(&cell, weight)| weight * f64::from(vr[cell + d]))
                        .sum::<f64>()
                        / total;
                }
            }
        }
        for tier in [Tier::Baseline, Tier::Subgroup] {
            if tier == Tier::Subgroup && !crate::backend::SPIRV {
                continue;
            }
            let tactic = sdpa::Tactic {
                tier,
                narrow: gpu.subgroup() < 32,
                decode_threads: 256,
                tile_rows: 32,
                tile_lanes: if gpu.subgroup() >= 16 { 16 } else { 32 },
                split_groups: 1,
                split_min_keys: 1,
                prefill_work: 0,
            };
            for cuts in [vec![(0, rows)], vec![(7, rows - 7), (0, 7)]] {
                let o = gpu.zeros(n);
                for &(row0, held) in &cuts {
                    gpu.run(|c| {
                        sdpa::window_sink(
                            c,
                            tactic,
                            t(q, rows, QH * HD, Dtype::Bf16),
                            at,
                            of,
                            &pool,
                            t(sinks, 1, QH, Dtype::Bf16),
                            window as u32,
                            HD as u32,
                            scale as f32,
                            t(o, rows, QH * HD, Dtype::Bf16),
                            RowSpan {
                                row0: row0 as u32,
                                rows: held as u32,
                            },
                        )
                    });
                }
                close(
                    &gpu.down(o, n),
                    &want,
                    &format!("window {window} {tier:?} windows {cuts:?}"),
                );
            }
        }
    }
}
