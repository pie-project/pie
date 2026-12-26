//! The blocks of cached keys each head of a row ranks best, against a host
//! reference: more blocks than it keeps, as many, fewer, and a row whose own
//! block is open; and the tokens of the blocks a row's heads rank together
//! by each one's last key, its open block's after them.

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::attn::index;
use poem_ir::Dtype;

use crate::gpu::{Gpu, noise};

const PAGE: usize = 16;
const HEADS: usize = 3;
const HD: usize = 64;
const RATIO: usize = 4;
const TOP_K: usize = 5;
/// A row's tokens of `TOP_K` blocks and its open one.
const TOKENS: usize = TOP_K * RATIO + RATIO - 1;

/// Request 0 reads pages [3, 0, 5], request 1 pages [1, 2].
const PAGES: [u32; 5] = [3, 0, 5, 1, 2];
const INDPTR: [u32; 3] = [0, 3, 5];

#[test]
fn ranked_blocks_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let t = |b: u32, r: usize, w: usize, d: Dtype| Tensor::new(b, r as u32, w as u32, d);
    let positions = [41i32, 24, 19, 6, 47];
    let owner = [0i32, 1, 0, 1, 0];
    let (rows, slots) = (positions.len(), 6 * PAGE);
    let one = gpu.one_segment();
    let ((keys, kr), (values, _)) = gpu.up_planes(&noise(5, slots * HD), &noise(6, slots * HD));
    let pool = crate::gpu::kv_planes(
        one,
        t(keys, slots, HD, Dtype::Bf16),
        t(values, slots, HD, Dtype::Bf16),
        t(gpu.up_u32(&PAGES), PAGES.len(), 1, Dtype::U32),
        t(gpu.up_u32(&INDPTR), INDPTR.len(), 1, Dtype::U32),
        PAGE as i32,
        HD as u64,
        HD as u64,
    );
    let (q, qr) = gpu.up(&noise(7, rows * HEADS * HD));
    let (mut want, mut want_tokens) = (Vec::new(), Vec::new());
    for r in 0..rows {
        let last = positions[r] as usize;
        let own = last / RATIO;
        let dot = |h: usize, kp: usize| {
            let page = PAGES[INDPTR[owner[r] as usize] as usize + kp / PAGE] as usize;
            let k = &kr[(page * PAGE + kp % PAGE) * HD..][..HD];
            (qr[(r * HEADS + h) * HD..][..HD].iter().zip(k))
                .map(|(a, b)| f64::from(a * b))
                .sum::<f64>()
        };
        for h in 0..HEADS {
            let score = |b: usize| {
                (b * RATIO..(b + 1) * RATIO)
                    .map(|kp| dot(h, kp))
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            let mut best: Vec<usize> = (0..own).collect();
            best.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
            best.truncate(TOP_K - 1);
            best.push(own);
            best.sort_unstable();
            want.extend(best.iter().map(|&b| b as i32));
            want.resize((r * HEADS + h + 1) * TOP_K, -1);
        }
        let closed = (last + 1) / RATIO;
        let score = |b: usize| -> f64 {
            (0..HEADS)
                .map(|h| dot(h, (b + 1) * RATIO - 1).max(0.0))
                .sum()
        };
        let mut best: Vec<usize> = (0..closed).collect();
        best.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
        best.truncate(TOP_K);
        best.sort_unstable();
        want_tokens
            .extend((best.iter()).flat_map(|b| (b * RATIO..(b + 1) * RATIO).map(|t| t as i32)));
        want_tokens.resize(r * TOKENS + TOP_K * RATIO, -1);
        want_tokens.extend((closed * RATIO..=last).map(|t| t as i32));
        want_tokens.resize((r + 1) * TOKENS, -1);
    }
    let blocks = (3 * PAGE).div_ceil(RATIO);
    let qt = t(q, rows, HEADS * HD, Dtype::Bf16);
    let pos = t(gpu.up_i32(&positions), rows, 1, Dtype::I32);
    let own = t(gpu.up_i32(&owner), rows, 1, Dtype::I32);
    let scores = t(
        gpu.up_f32(&vec![0.0; rows * HEADS * blocks]),
        rows,
        HEADS * blocks,
        Dtype::F32,
    );
    let n = rows * HEADS * TOP_K;
    let picked = gpu.up_i32(&vec![-9; n]);
    let out = t(picked, rows, HEADS * TOP_K, Dtype::I32);
    gpu.run(|c| {
        index::topk_block_max(
            c,
            qt,
            &pool,
            pos,
            own,
            scores,
            HEADS as u32,
            HD as u32,
            TOP_K as u32,
            RATIO as u32,
            out,
        )
    });
    let keys = t(
        gpu.up_f32(&vec![0.0; rows * 3 * PAGE]),
        rows,
        3 * PAGE,
        Dtype::F32,
    );
    let read = gpu.up_i32(&vec![-9; rows * TOKENS]);
    let tokens = t(read, rows, TOKENS, Dtype::I32);
    gpu.run(|c| {
        index::topk(
            c,
            qt,
            None,
            &pool,
            pos,
            own,
            keys,
            HEADS as u32,
            HD as u32,
            TOP_K as u32,
            RATIO as u32,
            true,
            tokens,
        )
    });
    for (what, at, want) in [("blocks", picked, want), ("tokens", read, want_tokens)] {
        let got: Vec<i32> = (gpu.down_f32(at, want.len()).iter())
            .map(|v| v.to_bits() as i32)
            .collect();
        assert_eq!(got, want, "{what}");
    }
}
