#![cfg(feature = "cuda")]

//! Phase N1 CUDA kernel verification: `batched_matmul` (both `w_transposed = true`
//! and `false`), `gather::slice`, and `gather::transpose` against host reference.

use crate::common::{Gpu, Lcg, from_bf16, to_bf16};
use dtype::Dtype;
use kernels_cuda::{attn::mla, gather, linear::moe, tensor::Tensor};

#[test]
fn batched_matmul_slice_and_transpose_match_host_reference() {
    let mut gpu = Gpu::open();
    let mut rng = Lcg::seeded(0x4e31_0001);

    // 1. BatchedMatmul: [T=5, H=4, K=16] x [H=4, N=12, K=16] (w_transposed=true)
    //    and [H=4, K=16, N=12] (w_transposed=false)
    let (t, h, k, n) = (5usize, 4usize, 16usize, 12usize);
    let (a_raw, a_f32) = rng.row(t * h * k);
    let (w_raw, w_f32) = rng.row(h * n * k);
    let a_t = Tensor::new(gpu.up(&a_raw), t as u32, (h * k) as u32, Dtype::Bf16);
    let w_t = Tensor::new(gpu.up(&w_raw), (h * n) as u32, k as u32, Dtype::Bf16);

    for w_transposed in [true, false] {
        let y_ptr = gpu.zeros(t * h * n * 2);
        let mut y_t = Tensor::new(y_ptr, t as u32, (h * n) as u32, Dtype::Bf16);
        mla::batched_matmul(
            &gpu.ctx(),
            a_t,
            w_t,
            h as u32,
            k as u32,
            n as u32,
            w_transposed,
            &mut y_t,
        )
        .expect("batched_matmul fires");
        gpu.sync();
        let got: Vec<u16> = gpu.down(y_ptr, t * h * n);
        for ti in 0..t {
            for hi in 0..h {
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        let av = a_f32[(ti * h + hi) * k + ki];
                        let wv = if w_transposed {
                            w_f32[(hi * n + ni) * k + ki]
                        } else {
                            w_f32[(hi * k + ki) * n + ni]
                        };
                        acc += av * wv;
                    }
                    let have = from_bf16(got[(ti * h + hi) * n + ni]);
                    assert!(
                        (have - acc).abs() <= 0.05 + 0.02 * acc.abs(),
                        "w_transposed={w_transposed} [{ti},{hi},{ni}]: {have} vs {acc}"
                    );
                }
            }
        }
    }

    // 2. Gather::Slice: slice [T=5, 64] at offset=12, width=20
    let (x_raw, _) = rng.row(t * 64);
    let x_t = Tensor::new(gpu.up(&x_raw), t as u32, 64, Dtype::Bf16);
    let s_ptr = gpu.zeros(t * 20 * 2);
    let mut s_t = Tensor::new(s_ptr, t as u32, 20, Dtype::Bf16);
    gather::slice(&gpu.ctx(), x_t, 12, 20, &mut s_t).expect("gather::slice fires");
    gpu.sync();
    let s_got: Vec<u16> = gpu.down(s_ptr, t * 20);
    for ti in 0..t {
        assert_eq!(
            &s_got[ti * 20..(ti + 1) * 20],
            &x_raw[ti * 64 + 12..ti * 64 + 32],
            "slice row {ti}"
        );
    }

    // 3. Gather::Transpose: [T=5, 2, 4, 8] with perm=[2, 0, 1] -> [T=5, 8, 2, 4]
    let tr_ptr = gpu.zeros(t * 64 * 2);
    let mut tr_t = Tensor::new(tr_ptr, t as u32, 64, Dtype::Bf16);
    gather::transpose(&gpu.ctx(), x_t, &[2, 4, 8], &[2, 0, 1], &mut tr_t)
        .expect("gather::transpose fires");
    gpu.sync();
    let tr_got: Vec<u16> = gpu.down(tr_ptr, t * 64);
    for ti in 0..t {
        for d2 in 0..8 {
            for d0 in 0..2 {
                for d1 in 0..4 {
                    let src = ti * 64 + (d0 * 4 + d1) * 8 + d2;
                    let dst = ti * 64 + (d2 * 2 + d0) * 4 + d1;
                    assert_eq!(tr_got[dst], x_raw[src], "transpose [{ti},{d2},{d0},{d1}]");
                }
            }
        }
    }
    let _ = to_bf16(0.0);
}

#[test]
fn matmul_indexed_bank_and_weighted_sum_match_host_reference() {
    let mut gpu = Gpu::open();
    let mut rng = Lcg::seeded(0x4e35_0005);

    // Multi-slot Def::Bank matmul: T=4 tokens, K=64, N=32, S=6 slots, top_k=2.
    let (t, k, n, slots, top_k) = (4usize, 64usize, 32usize, 6usize, 2usize);
    let (x_raw, x_f32) = rng.row(t * k);
    let (bank_raw, bank_f32) = rng.row(slots * n * k);
    let routes: Vec<i32> = vec![0, 3, 2, 5, 1, 4, 3, 0];
    let weights: Vec<f32> = vec![0.6, 0.4, 0.75, 0.25, 0.5, 0.5, 0.8, 0.2];

    let x_t = Tensor::new(gpu.up(&x_raw), t as u32, k as u32, Dtype::Bf16);
    let bank_t = Tensor::new(gpu.up(&bank_raw), slots as u32, (n * k) as u32, Dtype::Bf16);
    let routes_t = Tensor::new(gpu.up(&routes), t as u32, top_k as u32, Dtype::I32);
    let weights_t = Tensor::new(gpu.up(&weights), t as u32, top_k as u32, Dtype::F32);

    let per_slot_ptr = gpu.zeros(t * top_k * n * 2);
    let mut per_slot_t = Tensor::new(per_slot_ptr, (t * top_k) as u32, n as u32, Dtype::Bf16);
    let ctx = gpu.ctx();
    gpu.laid(&ctx, |ctx| {
        moe::matmul_select(
            ctx,
            x_t,
            bank_t,
            routes_t,
            &mut per_slot_t,
            moe::ExpertTable::RESIDENT,
        )
    })
    .expect("matmul_select fires");

    let y_ptr = gpu.zeros(t * n * 2);
    let mut y_t = Tensor::new(y_ptr, t as u32, n as u32, Dtype::Bf16);
    moe::weighted_sum(&ctx, per_slot_t, weights_t, &mut y_t).expect("weighted_sum fires");
    gpu.sync();

    let got: Vec<u16> = gpu.down(y_ptr, t * n);
    for ti in 0..t {
        for ni in 0..n {
            let mut acc = 0.0f32;
            for ki_slot in 0..top_k {
                let s = routes[ti * top_k + ki_slot] as usize;
                let w = weights[ti * top_k + ki_slot];
                let mut dot = 0.0f32;
                for kk in 0..k {
                    dot += x_f32[ti * k + kk] * bank_f32[(s * n + ni) * k + kk];
                }
                acc += w * dot;
            }
            let have = from_bf16(got[ti * n + ni]);
            assert!(
                (have - acc).abs() <= 0.1 + 0.03 * acc.abs(),
                "indexed bank [{ti},{ni}]: {have} vs {acc}"
            );
        }
    }
}
