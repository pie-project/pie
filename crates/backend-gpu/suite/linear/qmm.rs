//! The tiled points of the affine-quantized matmul on the first device
//! against an f64 host reference: the tiled rung at every row tile (one
//! part-filled included) and landed column tiles, the
//! register-tiled rung (SPIR-V's) at landed row tiles and landed K steps,
//! and the cooperative-matrix rung where the device has cooperative
//! matrices, over rows within f16's range and rows past it.

use backend_gpu::kernels_slang::linear::qmm::{self, Qmm};
use backend_gpu::kernels_slang::{Bank, Tensor};
use poem_ir::Dtype;

use crate::gpu::{Gpu, close, landed, noise};

fn t(b: u32, r: usize, w: usize, d: Dtype) -> Tensor {
    Tensor::new(b, r as u32, w as u32, d)
}

fn codes(seed: u64, words: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..words)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as u32
        })
        .collect()
}

/// `v` rounded to the nearest IEEE half: the cooperative-matrix tier
/// multiplies halves, so its reference does too.
fn half(v: f64) -> f64 {
    if v == 0.0 {
        return 0.0;
    }
    let quantum = 2f64.powi((v.abs().log2().floor() as i32).max(-14) - 10);
    (v / quantum).round_ties_even() * quantum
}

#[test]
fn the_tiled_points_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let coopmat = gpu.coopmat();
    // (over 70 rows the cooperative tiles run down the rows first at 8 bits,
    // along the columns below)
    let (k, n) = (256usize, 192usize);
    for (bits, group) in [(4u32, 64usize), (2, 32), (8, 128)] {
        let per = 32 / bits as usize;
        let cw = codes(u64::from(bits), n * k / per);
        let w = gpu.up_u32(&cw);
        let groups = n * k / group;
        let (sc, scr) = gpu.up(&noise(5, groups)
            .iter()
            .map(|v| v * 0.05)
            .collect::<Vec<_>>());
        let (bi, bir) = gpu.up(&noise(6, groups).iter().map(|v| v * 0.1).collect::<Vec<_>>());
        let weight = |i: usize| {
            let (row, j) = (i / k, i % k);
            let code = (cw[i / per] >> ((j % per) as u32 * bits)) & ((1 << bits) - 1);
            let g = row * (k / group) + j / group;
            f64::from(scr[g]) * f64::from(code) + f64::from(bir[g])
        };
        let bank = Bank {
            codes: t(w, n, k * bits as usize / 32, Dtype::U32),
            scales: t(sc, n, k / group, Dtype::Bf16),
            biases: Some(t(bi, n, k / group, Dtype::Bf16)),
            group: group as u32,
            bits,
        };
        // (rows, capacity, the rung, every how many rows one is past f16's
        // range)
        let mut cases: Vec<(usize, usize, Qmm, Option<usize>)> = Vec::new();
        // Row tiles of 8, 16, 32 and 64 (the second padded into its
        // capacity), at landed column tiles.
        for (m, cap) in [(8usize, 8usize), (20, 32), (32, 32), (70, 128)] {
            for crossover in [1u32, u32::MAX] {
                cases.push((
                    m,
                    cap,
                    Qmm::Tiled {
                        crossover_tg: crossover,
                    },
                    None,
                ));
            }
        }
        // The register-tiled rung is SPIR-V's.
        let register: &[(usize, u32, bool)] = if crate::backend::SPIRV {
            &[
                (40, 32, false),
                (40, 32, true),
                (70, 64, false),
                (70, 64, true),
            ]
        } else {
            &[]
        };
        for &(m, bm, k16) in register {
            cases.push((m, m, Qmm::RegisterTiled { bm, k16 }, None));
        }
        if coopmat {
            // (every third row past the range, then the first tile's second alone)
            for past in [None, Some(3), Some(100)] {
                cases.push((70, 70, Qmm::Coopmat, past));
            }
        }
        for (m, cap, rung, past) in cases {
            let mut xv = noise(7 + m as u64, m * k);
            for row in (0..m).skip(1).step_by(past.unwrap_or(m)) {
                if past.is_some() {
                    xv[row * k..][..k].iter_mut().for_each(|v| *v *= 1e5);
                }
            }
            xv.resize(cap * k, 0.0);
            let (x, xr) = gpu.up(&xv);
            let xt = t(x, m, k, Dtype::Bf16);
            let operand = |v: f64| {
                // A row past f16's range is scaled into it, which rounds no
                // bf16 value.
                if rung == Qmm::Coopmat && v.abs() < 32768.0 {
                    half(v)
                } else {
                    v
                }
            };
            let want: Vec<f64> = (0..m * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    (0..k)
                        .map(|j| operand(f64::from(xr[r * k + j])) * operand(weight(c * k + j)))
                        .sum()
                })
                .collect();
            landed(
                &mut gpu,
                &format!("qmm {rung:?} {bits} bits, group {group}, {m} x {n}, past {past:?}"),
                &|g| vec![(g.zeros(cap * n), m * n, false)],
                std::slice::from_ref(&want),
                &|g, o| {
                    let y = t(o[0].0, m, n, Dtype::Bf16);
                    g.run(|c| qmm::matmul(c, &[rung], xt, bank, y, cap as u32));
                },
            );
        }
    }
}

/// Rows of a window behind two others and ahead of three, whatever share of
/// their last tile they fill, land the reference; no row beside them is read,
/// each held NaN, or written.
#[test]
fn a_part_filled_tile_leaves_the_rows_beside_it() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    const REST: f32 = 7.0;
    let (k, n, ahead, behind) = (128usize, 192usize, 2usize, 3usize);
    for bits in [4u32, 8] {
        let per = 32 / bits as usize;
        let held = codes(u64::from(bits), n * k / per);
        let groups = n * k / 64;
        let (sc, scales) = gpu.up(&noise(5, groups));
        let (bi, biases) = gpu.up(&noise(6, groups));
        let bank = Bank {
            codes: t(gpu.up_u32(&held), n, k / per, Dtype::U32),
            scales: t(sc, n, k / 64, Dtype::Bf16),
            biases: Some(t(bi, n, k / 64, Dtype::Bf16)),
            group: 64,
            bits,
        };
        let weights: Vec<f64> = (0..n * k)
            .map(|i| {
                let code = (held[i / per] >> ((i % per) as u32 * bits)) & ((1 << bits) - 1);
                f64::from(scales[i / 64]) * f64::from(code) + f64::from(biases[i / 64])
            })
            .collect();
        for m in [12usize, 17, 33, 65, 100, 4_097] {
            let mut rows = vec![f32::NAN; (ahead + m + behind) * k];
            rows[ahead * k..][..m * k].copy_from_slice(&noise(7 + m as u64, m * k));
            let (x, rows) = gpu.up(&rows);
            let (y, _) = gpu.up(&vec![REST; (ahead + m + behind) * n]);
            let (own, land) = (
                gpu.window(x, ahead * k, m * k),
                gpu.window(y, ahead * n, m * n),
            );
            let (act, to) = (t(own, m, k, Dtype::Bf16), t(land, m, n, Dtype::Bf16));
            let tiled = [Qmm::Tiled { crossover_tg: 1 }];
            gpu.run_windowed(|c| qmm::matmul(c, &tiled, act, bank, to, m as u32 + 64));
            let got = gpu.down(y, (ahead + m + behind) * n);
            let beside = (got[..ahead * n].iter()).chain(&got[(ahead + m) * n..]);
            let what = format!("{bits} bits, {m} rows");
            assert!(
                beside.clone().all(|v| *v == REST),
                "{what}: a row beside them is written"
            );
            let want: Vec<f64> = (0..m * n)
                .map(|i| {
                    let own = &rows[(ahead + i / n) * k..][..k];
                    let weight = &weights[i % n * k..][..k];
                    own.iter().zip(weight).map(|(a, w)| f64::from(*a) * w).sum()
                })
                .collect();
            close(&got[ahead * n..][..m * n], &want, &what);
        }
    }
}
