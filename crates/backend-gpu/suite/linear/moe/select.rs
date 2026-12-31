//! The batched routed matmul on the first device: routes sorted into
//! expert tiles, gathered, multiplied a tile an expert and scattered back,
//! against an f64 host reference, for affine banks (64/4 with an expert
//! bias, 32/4, 32/8 with and without one) and an MXFP4 bank, at the tile
//! rows the device's profile picks (and the cooperative-matrix tier where
//! the device has one); an unbiased bank through the one-pass select too.

use backend_gpu::kernels_slang::Tier;
use backend_gpu::kernels_slang::linear::moe::select::{self, Batch, First, RoutedScratch};
use backend_gpu::kernels_slang::{Bank, Segments, Tensor};
use poem_ir::Dtype;

use crate::gpu::{Gpu, bf16, landed, noise, widen};

fn t(b: u32, r: usize, w: usize, d: Dtype) -> Tensor {
    Tensor::new(b, r as u32, w as u32, d)
}

/// The fire's tokens in one window, and in two whose second starts at an odd
/// token: `(first, tokens)` each, over the same planes bound whole.
fn windows(tokens: usize) -> [Vec<(usize, usize)>; 2] {
    let cut = (tokens / 3) | 1;
    [vec![(0, tokens)], vec![(0, cut), (cut, tokens - cut)]]
}

/// `plane`, bound whole, as a launch over `rows` of its rows is handed it.
fn of_rows(plane: Tensor, rows: usize) -> Tensor {
    Tensor::new(plane.buf, rows as u32, plane.width, plane.dtype)
}

fn at(token: usize) -> First {
    First {
        row: token as u32,
        route: token as u32,
    }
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
    // Affine banks in groups of 32 at 4 and 8 bits (GGUF's Q4_0, Q4_K, Q8_0).
    let mut affine_of = |group: usize, bits: u32, seed: u64| {
        let per = 32 / bits as usize;
        let cw = words(seed, EXPERTS * N * K / per);
        let codes = gpu.up_u32(&cw);
        let groups = EXPERTS * N * K / group;
        let (sc, scr) = gpu.up(&noise(seed + 1, groups)
            .iter()
            .map(|v| v * 0.05)
            .collect::<Vec<_>>());
        let (zp, zpr) = gpu.up(&noise(seed + 2, groups)
            .iter()
            .map(|v| v * 0.1)
            .collect::<Vec<_>>());
        let bank = Bank {
            codes: t(codes, EXPERTS * N, K / per, Dtype::U32),
            scales: t(sc, EXPERTS * N, K / group, Dtype::Bf16),
            biases: Some(t(zp, EXPERTS * N, K / group, Dtype::Bf16)),
            group: group as u32,
            bits,
        };
        let weights: Vec<f64> = (0..EXPERTS * N * K)
            .map(|i| {
                let (row, k) = (i / K, i % K);
                let code = (cw[i / per] >> ((k % per) as u32 * bits)) & ((1 << bits) - 1);
                let g = row * (K / group) + k / group;
                f64::from(scr[g]) * f64::from(code) + f64::from(zpr[g])
            })
            .collect();
        (bank, weights)
    };
    let (a32_4, a32_4w) = affine_of(32, 4, 11);
    let (a32_8, a32_8w) = affine_of(32, 8, 21);
    let (a64_2, a64_2w) = affine_of(64, 2, 31);
    let a64_2_w = |e: usize, n: usize, k: usize| a64_2w[(e * N + n) * K + k];
    let a32_4_w = |e: usize, n: usize, k: usize| a32_4w[(e * N + n) * K + k];
    let a32_8_w = |e: usize, n: usize, k: usize| a32_8w[(e * N + n) * K + k];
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
    if gpu.coopmat_bf16() {
        tiers.push(Tier::Bf16Matrix);
    }
    let cases: [Case<'_>; 6] = [
        ("affine 64/4 biased", affine, Some(biast), &affine_w),
        ("affine 64/2", a64_2, None, &a64_2_w),
        ("affine 32/4", a32_4, None, &a32_4_w),
        ("affine 32/8", a32_8, None, &a32_8_w),
        ("affine 32/8 biased", a32_8, Some(biast), &a32_8_w),
        ("mxfp4", mxfp4, None, &mxfp4_w),
    ];
    for (what, bank, bias, weight) in cases {
        let coopmat = |tier: Tier| tier.multiplies();
        // (an affine bank is multiplied as halves at either)
        let halves = |tier: Tier| {
            tier == Tier::Coopmat || (tier == Tier::Bf16Matrix && bank.biases.is_some())
        };
        for &tier in &tiers {
            let half = |v: f64| {
                if v == 0.0 || !halves(tier) {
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
            for cuts in windows(TOKENS) {
                let label = format!(
                    "batched {what} at {}, {tile}-row tiles, windows {}",
                    tier.name(),
                    cuts.len()
                );
                let fires = |g: &Gpu, o: &[crate::gpu::Out]| {
                    let y = t(o[0].0, pairs, N, Dtype::Bf16);
                    for &(first, tokens) in &cuts {
                        g.run(|c| {
                            let ran = select::matmul_select_batched(
                                c,
                                "linear.indexed_matmul",
                                of_rows(xt, tokens),
                                bank,
                                bias,
                                of_rows(routes, tokens),
                                EXPERTS as u32,
                                scratch,
                                of_rows(y, tokens * TOP_K),
                                at(first),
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
                    }
                };
                landed(
                    &mut gpu,
                    &label,
                    &|g| vec![(g.zeros(pairs * N), pairs * N, false)],
                    std::slice::from_ref(&want),
                    &fires,
                );
            }
            // The same routes through the one-pass select, where no expert
            // bias rides it.
            if bias.is_none() && !coopmat(tier) {
                let plain = |g: &Gpu, o: &[crate::gpu::Out]| {
                    let y = t(o[0].0, pairs, N, Dtype::Bf16);
                    g.run(|c| select::matmul_select_quant(c, tier, xt, bank, routes, y, at(0)));
                };
                landed(
                    &mut gpu,
                    &format!("select {what} at {}", tier.name()),
                    &|g| vec![(g.zeros(pairs * N), pairs * N, false)],
                    std::slice::from_ref(&want),
                    &plain,
                );
            }
        }
    }
}

/// The workgroup memory a tabled select takes at the tier it is held at:
/// WGSL's subgroup form stages 4,096 words of activations, SPIR-V's folds
/// eight strips of 32 lanes.
const TABLED: (Tier, u32) = if crate::backend::SPIRV {
    (Tier::Baseline, 1024)
} else {
    (Tier::Subgroup, 16_384)
};

/// Every tabled select runs on a device that gives a workgroup the memory it
/// shares and no more (WebGPU's default for WGSL's subgroup form); with a
/// word less each is refused by its name and both numbers.
#[test]
fn a_tabled_select_is_held_to_the_workgroup_memory_it_takes() {
    use backend_gpu::serve::Serve;
    let (tier, bytes) = TABLED;
    let (Some(gives), Some(short)) = (Gpu::giving(bytes), Gpu::giving(bytes - 4)) else {
        eprintln!("not asked: no device");
        return;
    };
    for entry in [
        "linear_moe_select_tabled_dense_bf16",
        "linear_moe_select_tabled_affine_bf16_gs_64_b_4",
        "linear_moe_select_tabled_affine_bf16_gs_64_b_2",
        "linear_moe_select_tabled_mxfp4_bf16_gs_32_b_4",
    ] {
        let key = backend_gpu::kernels_slang::key(entry, tier).expect("instantiated");
        let hold = |gpu: &Gpu| {
            <crate::backend::Api as Serve>::hold(&gpu.device, "linear/moe/select.slang", key)
        };
        // Subgroups narrower than the form's strips refuse it for that alone.
        let narrow = tier == Tier::Subgroup && gives.subgroup() < 32;
        match hold(&gives) {
            Ok(()) => assert!(!narrow, "{key} folds 32 lanes of a subgroup"),
            Err(why) => assert!(
                narrow && why.to_string().contains("folds over 32 lanes"),
                "{why}"
            ),
        }
        let refused = hold(&short).expect_err("a word short");
        assert_eq!(
            refused.to_string(),
            format!(
                "`{key}` takes {bytes} bytes of workgroup memory and this device gives a \
                 workgroup {} (Vulkan's `maxComputeSharedMemorySize`, WebGPU's \
                 `maxComputeWorkgroupStorageSize`)",
                bytes - 4
            )
        );
    }
}

/// A tabled select, dense and affine, answers the reference at the tier the
/// device serves, on a device that gives a workgroup the memory it takes and
/// no more: two experts read from the pool's slots, one from the stage, each
/// route counted once.
#[test]
fn a_tabled_select_answers_the_reference_at_the_memory_it_takes() {
    use backend_gpu::serve::Serve;
    let Some(mut gpu) = Gpu::giving(TABLED.1) else {
        eprintln!("not asked: no device");
        return;
    };
    let tier = <crate::backend::Api as Serve>::tier(&gpu.device);
    let pairs = TOKENS * TOP_K;
    let ids: Vec<i32> = (0..pairs)
        .map(|i| {
            if i % 7 == 3 {
                -1
            } else {
                (i * 5 % EXPERTS) as i32
            }
        })
        .collect();
    let routes = t(gpu.up_i32(&ids), TOKENS, TOP_K, Dtype::I32);
    let (x, xr) = gpu.up(&noise(1, TOKENS * K));
    let xt = t(x, TOKENS, K, Dtype::Bf16);

    let halves = |values: &[f32]| -> Vec<u32> {
        (values.as_chunks::<2>().0.iter())
            .map(|p| u32::from(bf16(p[0])) | u32::from(bf16(p[1])) << 16)
            .collect()
    };
    let held = |v: f32| f64::from(widen(bf16(v)));
    let dense = noise(31, EXPERTS * N * K);
    let codes = words(32, EXPERTS * N * K / 8);
    let scales: Vec<f32> = noise(33, EXPERTS * N).iter().map(|v| v * 0.05).collect();
    let zeros: Vec<f32> = noise(34, EXPERTS * N).iter().map(|v| v * 0.1).collect();
    let dense_w = |e: usize, n: usize, k: usize| held(dense[(e * N + n) * K + k]);
    let affine_w = |e: usize, n: usize, k: usize| {
        let row = e * N + n;
        let code = (codes[(row * K + k) / 8] >> ((k % 8) as u32 * 4)) & 0xf;
        held(scales[row]) * f64::from(code) + held(zeros[row])
    };
    let dense_atom = |e: usize| halves(&dense[e * N * K..(e + 1) * N * K]);
    let affine_atom = |e: usize| {
        let rows = e * N..(e + 1) * N;
        let mut atom = codes[e * N * K / 8..(e + 1) * N * K / 8].to_vec();
        atom.extend(halves(&scales[rows.clone()]));
        atom.extend(halves(&zeros[rows]));
        atom
    };
    let scheme = Bank {
        codes: t(routes.buf, EXPERTS * N, K / 8, Dtype::U32),
        scales: t(routes.buf, EXPERTS * N, K / 64, Dtype::Bf16),
        biases: Some(t(routes.buf, EXPERTS * N, K / 64, Dtype::Bf16)),
        group: 64,
        bits: 4,
    };
    let (coded, scaled) = ((N * K / 8) as u32, (N / 2) as u32);
    type Tabled<'a> = (
        &'a str,
        Option<Bank>,
        [u32; 4],
        &'a dyn Fn(usize) -> Vec<u32>,
        &'a dyn Fn(usize, usize, usize) -> f64,
    );
    let cases: [Tabled<'_>; 2] = [
        ("dense", None, [0; 4], &dense_atom, &dense_w),
        (
            "affine 64/4",
            Some(scheme),
            [0, coded, coded + scaled, 0],
            &affine_atom,
            &affine_w,
        ),
    ];
    // The second window's routes, a pass's own.
    let [_, cuts] = windows(TOKENS);
    let apart = gpu.up_i32(&ids[cuts[1].0 * TOP_K..]);
    for (what, bank, origins, atom, weight) in cases {
        // Experts 2 and 0 in the pool's slots, 1 staged.
        let pool = [atom(2), atom(0)].concat();
        let stage = atom(1);
        let atom_words = stage.len() as u32;
        let units = gpu.up_u32(&[1, u32::MAX, 0]);
        let staged = gpu.up_u32(&[u32::MAX, 0, u32::MAX]);
        let hits = gpu.up_u32(&[0; EXPERTS]);
        let pool_words = pool.len() as u32;
        let table = select::ExpertTable {
            units: t(units, EXPERTS, 1, Dtype::U32),
            staged: t(staged, EXPERTS, 1, Dtype::U32),
            stage: t(gpu.up_u32(&stage), stage.len(), 1, Dtype::U32),
            hits: t(hits, EXPERTS, 1, Dtype::U32),
            pool: Segments::one(gpu.up_u32(&pool), pool_words),
            unit_words: atom_words,
            atom_words,
            atom_first: 0,
            origins,
            count: true,
        };
        let want: Vec<f64> = (0..pairs * N)
            .map(|i| {
                let (route, n) = (i / N, i % N);
                let Ok(e) = usize::try_from(ids[route]) else {
                    return 0.0;
                };
                let row = route / TOP_K;
                (0..K)
                    .map(|k| f64::from(xr[row * K + k]) * weight(e, n, k))
                    .sum()
            })
            .collect();
        landed(
            &mut gpu,
            &format!("tabled select {what} at {}", tier.name()),
            &|g| vec![(g.zeros(pairs * N), pairs * N, false)],
            std::slice::from_ref(&want),
            &|g, o| {
                let y = t(o[0].0, pairs, N, Dtype::Bf16);
                // The routes of a pass of their own start at 0 whatever
                // token the window does.
                let [_, cuts] = windows(TOKENS);
                for (nth, (first, tokens)) in cuts.into_iter().enumerate() {
                    let (routes, first) = if nth == 0 {
                        (of_rows(routes, tokens), at(first))
                    } else {
                        let row = first as u32;
                        (t(apart, tokens, TOP_K, Dtype::I32), First { row, route: 0 })
                    };
                    let (x, y) = (of_rows(xt, tokens), of_rows(y, tokens * TOP_K));
                    g.run(|c| match bank {
                        None => select::matmul_select_tabled(c, tier, x, &table, routes, y, first),
                        Some(bank) => select::matmul_select_quant_tabled(
                            c, tier, x, bank, false, &table, routes, y, first,
                        ),
                    });
                }
            },
        );
        let routed = |e: i32| ids.iter().filter(|&&id| id == e).count() as u32;
        assert_eq!(
            gpu.down_u32(hits, EXPERTS),
            [routed(0), routed(1), routed(2)],
            "{what}: each route counts its expert once"
        );
    }
}

/// A route's shape and its rows: `(what, tokens, columns, each token's
/// experts)`.
type Routed<'a> = (&'a str, usize, usize, &'a dyn Fn(usize) -> [usize; 4]);

/// MXFP4 banks of 32 experts 2,880 codes wide, each token's row to four of
/// them, sorted into tiles and one route at a time, with the expert bias and
/// without, whole and read through an expert table, against the reference:
/// every token to the same four, one token to most of them, and as many as
/// sort into the larger tiles. A row holds one value hundreds of times the
/// rest, one row values past f16's range; the blocks' scales run over ten
/// powers of two, and one expert's codes all lie below f16's normal range.
#[test]
fn a_wide_mxfp4_route_answers_the_reference() {
    const TOP: usize = 4;
    const EXPERTS: usize = 32;
    const K: usize = 2880;
    /// The expert whose every block scales by 2^-17.
    const SMALL: usize = 3;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let mut tiers = vec![Tier::Baseline];
    if gpu.coopmat() {
        tiers.push(Tier::Coopmat);
    }
    if gpu.coopmat_bf16() {
        tiers.push(Tier::Bf16Matrix);
    }
    let shapes: [Routed<'_>; 3] = [
        ("every token to the same four", 24, 200, &|_| {
            [SMALL, 31, 0, 17]
        }),
        ("one token to most", 24, 200, &|token| {
            [0, 1, 2, 3].map(|slot| (token * 4 + slot * 9) % EXPERTS)
        }),
        ("the larger tiles", 264, 72, &|token| {
            [0, 1, 2, 3].map(|slot| (token * token + slot * 11) % EXPERTS)
        }),
    ];
    for (what, tokens, n, experts) in shapes {
        let pairs = tokens * TOP;
        let (tile, padded, sort_lanes) =
            crate::backend::moe_rows(&gpu.device, pairs as u32, EXPERTS as u32);
        let padded = padded as usize;
        assert!(tile > 1, "the profile sorts {pairs} routes");
        let ids: Vec<i32> = (0..tokens)
            .flat_map(|token| experts(token).map(|e| e as i32))
            .collect();
        let routes = t(gpu.up_i32(&ids), tokens, TOP, Dtype::I32);

        let mut rows = noise(41, tokens * K);
        for (token, row) in rows.chunks_mut(K).enumerate() {
            row[(token * 977) % K] = 700.0;
            if token == 5 {
                row.iter_mut().for_each(|v| *v *= 1e3);
            }
        }
        let (x, xr) = gpu.up(&rows);
        let xt = t(x, tokens, K, Dtype::Bf16);
        let (_, biasr) = gpu.up(&noise(42, EXPERTS * n));

        // An expert's planes: its codes, its blocks' exponents, its bias.
        let (atom_codes, atom_scales) = (n * K / 8, (n * K / 32).div_ceil(4));
        let codes = words(43, EXPERTS * atom_codes);
        let exps: Vec<u8> = words(44, EXPERTS * n * K / 32)
            .iter()
            .enumerate()
            .map(|(at, v)| {
                if at / (n * K / 32) == SMALL {
                    127 - 17
                } else {
                    (127 - 14 + v % 10) as u8
                }
            })
            .collect();
        let packed = |bytes: &[u8]| -> Vec<u32> {
            let mut bytes = bytes.to_vec();
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            (bytes.as_chunks::<4>().0.iter())
                .map(|c| u32::from_le_bytes(*c))
                .collect()
        };
        let halves = |values: &[f32]| -> Vec<u32> {
            (values.as_chunks::<2>().0.iter())
                .map(|p| u32::from(bf16(p[0])) | u32::from(bf16(p[1])) << 16)
                .collect()
        };
        let bank = Bank {
            codes: t(gpu.up_u32(&codes), EXPERTS * n, K / 8, Dtype::U32),
            scales: t(gpu.up_u32(&packed(&exps)), EXPERTS * n, K / 32, Dtype::U8),
            biases: None,
            group: 32,
            bits: 4,
        };
        let bias = t(gpu.up_u32(&halves(&biasr)), EXPERTS, n, Dtype::Bf16);

        // The same experts through a table: the odd in the pool's slots, the
        // last first, the even staged.
        let atom = |e: usize| {
            let mut atom = codes[e * atom_codes..][..atom_codes].to_vec();
            atom.extend(packed(&exps[e * n * K / 32..][..n * K / 32]));
            atom.extend(halves(&biasr[e * n..][..n]));
            atom
        };
        let (mut pool, mut stage) = (Vec::new(), Vec::new());
        let mut units = [u32::MAX; EXPERTS];
        let mut staged = [u32::MAX; EXPERTS];
        for e in (0..EXPERTS).rev() {
            if e % 2 == 1 {
                units[e] = (EXPERTS - 1 - e) as u32 / 2;
                pool.extend(atom(e));
            } else {
                staged[e] = (EXPERTS - 1 - e) as u32 / 2;
                stage.extend(atom(e));
            }
        }
        let atom_words = atom(0).len() as u32;
        let pool_words = pool.len() as u32;
        let table = select::ExpertTable {
            units: t(gpu.up_u32(&units), EXPERTS, 1, Dtype::U32),
            staged: t(gpu.up_u32(&staged), EXPERTS, 1, Dtype::U32),
            stage: t(gpu.up_u32(&stage), stage.len(), 1, Dtype::U32),
            hits: t(gpu.up_u32(&[0; EXPERTS]), EXPERTS, 1, Dtype::U32),
            pool: Segments::one(gpu.up_u32(&pool), pool_words),
            unit_words: atom_words,
            atom_words,
            atom_first: 0,
            origins: [0, atom_codes as u32, 0, (atom_codes + atom_scales) as u32],
            count: false,
        };

        let sums: Vec<f64> = (0..pairs * n)
            .map(|i| {
                let (route, col) = (i / n, i % n);
                let first = (ids[route] as usize * n + col) * K;
                let row = &xr[route / TOP * K..][..K];
                (row.iter().enumerate())
                    .map(|(k, v)| {
                        let at = first + k;
                        let code = (codes[at / 8] >> ((at % 8) as u32 * 4)) & 0xf;
                        f64::from(*v) * e2m1(code) * 2f64.powi(i32::from(exps[at / 32]) - 127)
                    })
                    .sum()
            })
            .collect();
        let scratch = RoutedScratch {
            perm: t(gpu.zeros(2 * padded), padded, 1, Dtype::I32),
            row_expert: t(gpu.zeros(2 * padded), padded, 1, Dtype::I32),
            tile_expert: t(gpu.zeros(2 * padded), padded, 1, Dtype::I32),
            inv: t(gpu.zeros(2 * pairs), pairs, 1, Dtype::I32),
            x: t(gpu.zeros(padded * K), padded, K, Dtype::Bf16),
            y: t(gpu.zeros(padded * n), padded, n, Dtype::Bf16),
        };
        const OP: &str = "linear.indexed_matmul";
        for biased in [false, true] {
            let want: Vec<f64> = (sums.iter().enumerate())
                .map(|(i, sum)| {
                    let (route, col) = (i / n, i % n);
                    let own = f64::from(biasr[ids[route] as usize * n + col]);
                    sum + if biased { own } else { 0.0 }
                })
                .collect();
            for tabled in [false, true] {
                for tier in tiers.iter().map(|&tier| Some(tier)).chain([None]) {
                    let label = format!(
                        "{what}, bias {biased}, table {tabled}, {}",
                        tier.map_or("a route at a time".to_string(), |tier| {
                            format!("{tile}-row tiles at {}", tier.name())
                        })
                    );
                    let fires = |g: &Gpu, o: &[crate::gpu::Out]| {
                        let whole = t(o[0].0, pairs, n, Dtype::Bf16);
                        let [_, cuts] = windows(tokens);
                        for (first, tokens) in cuts {
                            let (xt, routes) = (of_rows(xt, tokens), of_rows(routes, tokens));
                            let (y, first) = (of_rows(whole, tokens * TOP), at(first));
                            g.run(|c| {
                                let Some(tier) = tier else {
                                    return match (tabled, biased) {
                                        (true, _) => select::matmul_select_quant_tabled(
                                            c,
                                            Tier::Baseline,
                                            xt,
                                            bank,
                                            biased,
                                            &table,
                                            routes,
                                            y,
                                            first,
                                        ),
                                        (false, true) => select::matmul_select_bias(
                                            c,
                                            Tier::Baseline,
                                            xt,
                                            bank,
                                            bias,
                                            routes,
                                            y,
                                            first,
                                        ),
                                        (false, false) => select::matmul_select_quant(
                                            c,
                                            Tier::Baseline,
                                            xt,
                                            bank,
                                            routes,
                                            y,
                                            first,
                                        ),
                                    };
                                };
                                let batch = Batch {
                                    tile,
                                    padded: padded as u32,
                                    tier,
                                    sort_lanes,
                                };
                                let experts = EXPERTS as u32;
                                let ran = if tabled {
                                    select::matmul_select_batched_tabled(
                                        c, OP, xt, bank, biased, &table, routes, experts, scratch,
                                        y, first, batch, false,
                                    )?
                                } else {
                                    select::matmul_select_batched(
                                        c,
                                        OP,
                                        xt,
                                        bank,
                                        biased.then_some(bias),
                                        routes,
                                        experts,
                                        scratch,
                                        y,
                                        first,
                                        batch,
                                    )?
                                };
                                assert!(ran, "the route serves the shape");
                                Ok(())
                            });
                        }
                    };
                    landed(
                        &mut gpu,
                        &label,
                        &|g| vec![(g.zeros(pairs * n), pairs * n, false)],
                        std::slice::from_ref(&want),
                        &fires,
                    );
                }
            }
        }
    }
}

/// Each token's sum of its routed rows lands on its row of the plane bound
/// whole, in one window and in two.
#[test]
fn a_windows_routed_rows_sum_by_their_weights() {
    use backend_gpu::kernels_slang::linear::moe::combine::weighted_sum;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const TOKENS: usize = 7;
    const TOP: usize = 3;
    const WIDTH: usize = 34;
    let (routed, rows) = gpu.up(&noise(81, TOKENS * TOP * WIDTH));
    let shares: Vec<f32> = (0..TOKENS * TOP).map(|i| 0.1 + 0.05 * i as f32).collect();
    let weights = t(gpu.up_f32(&shares), TOKENS, TOP, Dtype::F32);
    let routed = t(routed, TOKENS * TOP, WIDTH, Dtype::Bf16);
    let want: Vec<f64> = (0..TOKENS * WIDTH)
        .map(|i| {
            let (token, column) = (i / WIDTH, i % WIDTH);
            let own = token * TOP..(token + 1) * TOP;
            own.map(|route| f64::from(shares[route]) * f64::from(rows[route * WIDTH + column]))
                .sum()
        })
        .collect();
    for cuts in windows(TOKENS) {
        landed(
            &mut gpu,
            &format!("routed sum, windows {}", cuts.len()),
            &|g| vec![(g.zeros(TOKENS * WIDTH), TOKENS * WIDTH, false)],
            std::slice::from_ref(&want),
            &|g, o| {
                let y = t(o[0].0, TOKENS, WIDTH, Dtype::Bf16);
                for &(first, tokens) in &cuts {
                    let (routed, weights) =
                        (of_rows(routed, tokens * TOP), of_rows(weights, tokens));
                    let y = of_rows(y, tokens);
                    g.run(|c| weighted_sum(c, routed, weights, y, first as u32));
                }
            },
        );
    }
}

/// Each token's row cut into groups, a group projected by the plane its route
/// names: the same over the fire's tokens in one window and in two.
#[test]
fn a_windows_grouped_rows_answer_the_reference() {
    use backend_gpu::kernels_slang::linear::moe::select::{GroupedPlane, matmul_grouped};
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const TOKENS: usize = 7;
    const GROUPS: usize = 4;
    const DEEP: usize = 32;
    const WIDE: usize = 10;
    let (x, rows) = gpu.up(&noise(82, TOKENS * GROUPS * DEEP));
    let (planes, held) = gpu.up(&noise(83, GROUPS * WIDE * DEEP));
    // (each token its groups' planes from another on)
    let named: Vec<i32> = (0..TOKENS * GROUPS)
        .map(|i| ((i / GROUPS + i) % GROUPS) as i32)
        .collect();
    let x = t(x, TOKENS, GROUPS * DEEP, Dtype::Bf16);
    let planes = t(planes, GROUPS, WIDE * DEEP, Dtype::Bf16);
    let routes = t(gpu.up_i32(&named), TOKENS, GROUPS, Dtype::I32);
    let want: Vec<f64> = (0..TOKENS * GROUPS * WIDE)
        .map(|i| {
            let (slice, column) = (i / WIDE, i % WIDE);
            let plane = &held[(named[slice] as usize * WIDE + column) * DEEP..][..DEEP];
            let own = &rows[slice * DEEP..][..DEEP];
            let both = own.iter().zip(plane);
            both.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
        })
        .collect();
    for &tier in crate::gpu::tiers() {
        for cuts in windows(TOKENS) {
            landed(
                &mut gpu,
                &format!("grouped at {}, windows {}", tier.name(), cuts.len()),
                &|g| {
                    let elems = TOKENS * GROUPS * WIDE;
                    vec![(g.zeros(elems), elems, false)]
                },
                std::slice::from_ref(&want),
                &|g, o| {
                    let y = t(o[0].0, TOKENS, GROUPS * WIDE, Dtype::Bf16);
                    for &(first, tokens) in &cuts {
                        let [x, routes, y] = [x, routes, y].map(|of| of_rows(of, tokens));
                        let plane = GroupedPlane::Dense(planes);
                        let groups = GROUPS as u32;
                        g.run(|c| matmul_grouped(c, tier, x, plane, routes, groups, y, at(first)));
                    }
                },
            );
        }
    }
}
