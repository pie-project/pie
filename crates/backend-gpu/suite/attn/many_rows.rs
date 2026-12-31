//! Many rows of two lanes over their own pages, each attending every key of
//! its lane: the prefill tile, the walk a row a workgroup and the walk split
//! into key ranges each land the exact sum rounded once, at keys of which a
//! few outweigh the rest and channels many times the others.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::sdpa;
use backend_gpu::mask::row_table;
use poem_ir::Dtype;

use crate::gpu::{Gpu, held_to_one_rounding, noise};

const PAGE: usize = 16;
const HEAD: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const Q_WIDTH: usize = Q_HEADS * HEAD;
const KV_WIDTH: usize = KV_HEADS * HEAD;
/// Each lane's keys, and its rows in the fire, its last.
const LANES: [(usize, usize); 2] = [(2_085, 37), (700, 5)];

/// Heads as a normed projection has them: a few channels many times the
/// rest, of one sign in every row, each row of one size.
fn normed(plane: &mut [f32]) {
    for head in plane.chunks_mut(HEAD) {
        for (channel, times) in [(5, 9.0), (41, -14.0), (59, 6.0)] {
            head[channel] = times * (1.0 + 0.08 * head[channel]);
        }
        let rms = (head.iter().map(|v| v * v).sum::<f32>() / HEAD as f32).sqrt();
        head.iter_mut().for_each(|v| *v *= 1.6 / rms);
    }
}

#[test]
fn many_rows_of_two_lanes_land_one_rounding_of_their_sums() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let pages = LANES.map(|(keys, _)| keys.div_ceil(PAGE));
    let slots = (pages[0] + pages[1]) * PAGE;
    let rows: usize = LANES.iter().map(|(_, rows)| rows).sum();
    // (lane, key) of each row
    let asked: Vec<(usize, usize)> = (LANES.iter().enumerate())
        .flat_map(|(lane, &(keys, rows))| (keys - rows..keys).map(move |key| (lane, key)))
        .collect();
    let mut q = noise(73, rows * Q_WIDTH);
    let (mut k, v) = (noise(71, slots * KV_WIDTH), noise(72, slots * KV_WIDTH));
    normed(&mut q);
    normed(&mut k);
    // Every 97th slot holds a key some row asks for.
    for slot in (0..slots).step_by(97) {
        let row = slot / 97 % rows;
        for d in 0..KV_WIDTH {
            let head = d / HEAD * (Q_HEADS / KV_HEADS);
            let own = &mut k[slot * KV_WIDTH + d];
            *own = 0.9 * q[row * Q_WIDTH + head * HEAD + d % HEAD] + 0.1 * *own;
        }
    }
    let ((q, qr), one) = (gpu.up(&q), gpu.one_segment());
    let ((keys, kr), (values, vr)) = gpu.up_planes(&k, &v);

    // The lanes' pages lie by turns, the longer lane's rest behind.
    let mut lists = [Vec::new(), Vec::new()];
    for page in 0..(pages[0] + pages[1]) as u32 {
        let lane = usize::from(page % 2 == 1 && lists[1].len() < pages[1]);
        lists[lane].push(page);
    }
    let slot = |(lane, key): (usize, usize)| lists[lane][key / PAGE] as usize * PAGE + key % PAGE;
    let ends = [0, pages[0] as u32, (pages[0] + pages[1]) as u32];
    let pool = crate::gpu::kv_planes(
        one,
        t(keys, slots, KV_WIDTH, Dtype::Bf16),
        t(values, slots, KV_WIDTH, Dtype::Bf16),
        t(gpu.up_u32(&lists.concat()), slots / PAGE, 1, Dtype::U32),
        t(gpu.up_u32(&ends), 3, 1, Dtype::U32),
        PAGE as i32,
        KV_WIDTH as u64,
        HEAD as u64,
    );
    let scale = 1.0 / (HEAD as f64).sqrt();
    let mut want = Vec::with_capacity(rows * Q_WIDTH);
    for (row, &(lane, last)) in asked.iter().enumerate() {
        for head in 0..Q_HEADS {
            let own = &qr[(row * Q_HEADS + head) * HEAD..][..HEAD];
            let at = |key: usize| {
                let from = slot((lane, key)) * KV_WIDTH + head / (Q_HEADS / KV_HEADS) * HEAD;
                from..from + HEAD
            };
            let scores: Vec<f64> = (0..=last)
                .map(|key| {
                    let both = own.iter().zip(&kr[at(key)]);
                    both.map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut sums, mut total) = ([0.0f64; HEAD], 0.0);
            for (key, score) in scores.iter().enumerate() {
                let weight = (score - top).exp();
                total += weight;
                for (sum, value) in sums.iter_mut().zip(&vr[at(key)]) {
                    *sum += weight * f64::from(*value);
                }
            }
            want.extend(sums.map(|sum| sum / total));
        }
    }

    let positions: Vec<i32> = asked.iter().map(|&(_, key)| key as i32).collect();
    let owners: Vec<i32> = asked.iter().map(|&(lane, _)| lane as i32).collect();
    let tables = sdpa::Tables {
        row_table: t(
            gpu.up_i32(&row_table(&positions, &owners, None)),
            rows,
            4,
            Dtype::U32,
        ),
        mask: t(gpu.up_u32(&[0]), 1, 4, Dtype::U8),
        row0: 0,
        table0: 0,
        rows: rows as u32,
    };
    let qt = t(q, rows, Q_WIDTH, Dtype::Bf16);
    let tactic = sdpa::Tactic {
        split_groups: 4 * (rows * Q_HEADS) as u32,
        ..crate::backend::sdpa(&gpu.device, HEAD as u32)
    };
    const SPLITS: usize = 4;
    let split = sdpa::Split {
        part_out: t(
            gpu.up_f32(&vec![0.0; SPLITS * rows * Q_WIDTH]),
            SPLITS * rows * Q_HEADS,
            HEAD,
            Dtype::F32,
        ),
        part_lse: t(
            gpu.up_f32(&vec![0.0; SPLITS * rows * Q_HEADS]),
            SPLITS * rows,
            Q_HEADS,
            Dtype::F32,
        ),
    };
    let (head, scale) = (HEAD as u32, scale as f32);
    for what in ["the tile", "the walk", "the split walk"] {
        let landed = gpu.zeros(rows * Q_WIDTH);
        let o = t(landed, rows, Q_WIDTH, Dtype::Bf16);
        gpu.run(|c| {
            if what == "the tile" {
                let reach = sdpa::Reach::Causal;
                sdpa::prefill(
                    c, tactic, qt, &tables, &pool, None, reach, None, head, scale, o, None,
                )
            } else {
                let split = (what == "the split walk").then_some(split);
                sdpa::decode(
                    c, tactic, qt, &tables, &pool, None, None, head, scale, o, None, split,
                )
            }
        });
        let got = gpu.down(landed, rows * Q_WIDTH);
        held_to_one_rounding(what, &got, &want, Q_WIDTH, [1.01, 0.02]);
    }
}
