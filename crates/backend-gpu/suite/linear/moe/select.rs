//! The batched routed matmul on the first device: routes sorted into
//! expert tiles, gathered, multiplied a tile an expert and scattered back,
//! against an f64 host reference, for an
//! affine bank with an expert bias and an MXFP4 bank without, at the tile
//! rows the device's profile picks (and the cooperative-matrix tier where
//! the device has one).

use backend_gpu::kernels_slang::Tier;
use backend_gpu::kernels_slang::linear::moe::select::{self, Batch, RoutedScratch};
use backend_gpu::kernels_slang::{Bank, Tensor};
use poem_ir::Dtype;

use crate::gpu::{Gpu, landed, noise};

fn t(b: u32, r: usize, w: usize, d: Dtype) -> Tensor {
    Tensor::new(b, r as u32, w as u32, d)
}

fn words(seed: u64, n: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        })
        .collect()
}

fn e2m1(nibble: u32) -> f64 {
    let e = (nibble >> 1) & 3;
    let mant = f64::from(nibble & 1);
    let mag = if e == 0 {
        0.5 * mant
    } else {
        (1.0 + 0.5 * mant) * 2f64.powi(e as i32 - 1)
    };
    if nibble & 8 != 0 { -mag } else { mag }
}

/// A bank, its expert bias, and its weights to f64.
type Case<'a> = (
    &'a str,
    Bank,
    Option<Tensor>,
    &'a dyn Fn(usize, usize, usize) -> f64,
);

const TOKENS: usize = 40;
const TOP_K: usize = 2;
const EXPERTS: usize = 3;
const K: usize = 64;
const N: usize = 40;

#[test]
fn the_batched_route_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let pairs = TOKENS * TOP_K;
    let (tile, padded, sort_lanes) =
        crate::backend::moe_rows(&gpu.device, pairs as u32, EXPERTS as u32);
    let padded = padded as usize;
    assert!(
        tile > 1,
        "the profile sorts {pairs} routes over {EXPERTS} experts"
    );
    let ids: Vec<i32> = (0..pairs)
        .map(|i| {
            if i % 7 == 3 {
                -1
            } else {
                ((i * 5 + i / 3) % EXPERTS) as i32
            }
        })
        .collect();
    let routes = t(gpu.up_i32(&ids), TOKENS, TOP_K, Dtype::I32);
    let (x, xr) = gpu.up(&noise(1, TOKENS * K));
    let xt = t(x, TOKENS, K, Dtype::Bf16);
    let (bias, biasr) = gpu.up(&noise(2, EXPERTS * N));
    let biast = t(bias, EXPERTS, N, Dtype::Bf16);

    // An affine 64/4 bank and an MXFP4 one.
    let cw = words(3, EXPERTS * N * K / 8);
    let w4 = gpu.up_u32(&cw);
    let groups = EXPERTS * N * K / 64;
    let (sc, scr) = gpu.up(&noise(4, groups)
        .iter()
        .map(|v| v * 0.05)
        .collect::<Vec<_>>());
    let (zp, zpr) = gpu.up(&noise(5, groups).iter().map(|v| v * 0.1).collect::<Vec<_>>());
    let affine = Bank {
        codes: t(w4, EXPERTS * N, K / 8, Dtype::U32),
        scales: t(sc, EXPERTS * N, K / 64, Dtype::Bf16),
        biases: Some(t(zp, EXPERTS * N, K / 64, Dtype::Bf16)),
        group: 64,
        bits: 4,
    };
    let affine_w = |e: usize, n: usize, k: usize| {
        let i = (e * N + n) * K + k;
        let code = (cw[i / 8] >> ((k % 8) as u32 * 4)) & 0xf;
        let g = (e * N + n) * (K / 64) + k / 64;
        f64::from(scr[g]) * f64::from(code) + f64::from(zpr[g])
    };
    let blocks = EXPERTS * N * K / 32;
    let exps: Vec<u8> = words(6, blocks)
        .iter()
        .map(|v| 122 + (v % 6) as u8)
        .collect();
    let mut packed = exps.clone();
    packed.resize(blocks.next_multiple_of(4), 0);
    let mx_sc = gpu.up_u32(
        &packed
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect::<Vec<_>>(),
    );
    let mxfp4 = Bank {
        codes: t(w4, EXPERTS * N, K / 8, Dtype::U32),
        scales: t(mx_sc, EXPERTS * N, K / 32, Dtype::U8),
        biases: None,
        group: 32,
        bits: 4,
    };
    let mxfp4_w = |e: usize, n: usize, k: usize| {
        let i = (e * N + n) * K + k;
        e2m1((cw[i / 8] >> ((k % 8) as u32 * 4)) & 0xf) * 2f64.powi(i32::from(exps[i / 32]) - 127)
    };

    let scratch = RoutedScratch {
        perm: t(gpu.zeros(2 * padded), padded, 1, Dtype::I32),
        row_expert: t(gpu.zeros(2 * padded), padded, 1, Dtype::I32),
        tile_expert: t(gpu.zeros(2 * padded), padded, 1, Dtype::I32),
        inv: t(gpu.zeros(2 * pairs), pairs, 1, Dtype::I32),
        x: t(gpu.zeros(padded * K), padded, K, Dtype::Bf16),
        y: t(gpu.zeros(padded * N), padded, N, Dtype::Bf16),
    };
    let mut tiers = vec![Tier::Baseline];
    if gpu.coopmat() {
        tiers.push(Tier::Coopmat);
    }
    let cases: [Case<'_>; 2] = [
        ("affine 64/4 biased", affine, Some(biast), &affine_w),
        ("mxfp4", mxfp4, None, &mxfp4_w),
    ];
    for (what, bank, bias, weight) in cases {
        let coopmat = |tier: Tier| tier == Tier::Coopmat;
        for &tier in &tiers {
            let half = |v: f64| {
                if v == 0.0 || !coopmat(tier) {
                    return v;
                }
                let quantum = 2f64.powi((v.abs().log2().floor() as i32).max(-14) - 10);
                (v / quantum).round_ties_even() * quantum
            };
            let want: Vec<f64> = (0..pairs * N)
                .map(|i| {
                    let (route, n) = (i / N, i % N);
                    let Ok(e) = usize::try_from(ids[route]) else {
                        return 0.0;
                    };
                    let row = route / TOP_K;
                    (0..K)
                        .map(|k| half(f64::from(xr[row * K + k])) * half(weight(e, n, k)))
                        .sum::<f64>()
                        + bias.map_or(0.0, |_| f64::from(biasr[e * N + n]))
                })
                .collect();
            let label = format!("batched {what} at {}, {tile}-row tiles", tier.name());
            let fires = |g: &Gpu, o: &[crate::gpu::Out]| {
                let y = t(o[0].0, pairs, N, Dtype::Bf16);
                g.run(|c| {
                    let ran = select::matmul_select_batched(
                        c,
                        "linear.indexed_matmul",
                        xt,
                        bank,
                        bias,
                        routes,
                        EXPERTS as u32,
                        scratch,
                        y,
                        Batch {
                            tile,
                            padded: padded as u32,
                            tier,
                            sort_lanes,
                        },
                    )?;
                    assert!(ran, "the route serves the shape");
                    Ok(())
                });
            };
            landed(
                &mut gpu,
                &label,
                &|g| vec![(g.zeros(pairs * N), pairs * N, false)],
                std::slice::from_ref(&want),
                &fires,
            );
        }
    }
}
