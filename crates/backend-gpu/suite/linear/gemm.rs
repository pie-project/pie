//! The dense matmuls on the first device against an f64 host reference: the
//! vector kernels at 1 to 16 rows on each workgroup's rows (an even
//! contraction in eight-wide loads, an odd one; odd column counts, one
//! column among them; at the subgroup tier too where every subgroup is 32 lanes), the
//! tiled kernel over ragged tiles, the register tile part-filled and past one at its
//! 64- and 32-column forms, the cooperative-matrix tier where the device has
//! one, and the f32 lane form at every weight and result dtype (f32 results
//! only on WGSL).

use backend_gpu::kernels_slang::Tensor;
use backend_gpu::kernels_slang::linear::gemm::{self, Tactic};
use poem_ir::Dtype;

use crate::gpu::{Gpu, landed, noise};

fn t(b: u32, r: usize, w: usize, d: Dtype) -> Tensor {
    Tensor::new(b, r as u32, w as u32, d)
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

fn reference(
    x: &[f32],
    w: &[f32],
    (m, n, k): (usize, usize, usize),
    op: fn(f64) -> f64,
) -> Vec<f64> {
    (0..m * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            (0..k)
                .map(|j| op(f64::from(x[r * k + j])) * op(f64::from(w[c * k + j])))
                .sum()
        })
        .collect()
}

#[test]
fn the_dense_matmuls_answer_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    // (rows, columns, contraction, tier, vector rows a workgroup (0 tiled),
    // the wide tile)
    let mut cases = vec![
        (
            3usize,
            21usize,
            60usize,
            backend_gpu::kernels_slang::Tier::Baseline,
            4u32,
            false,
        ),
        (
            2,
            22,
            61,
            backend_gpu::kernels_slang::Tier::Baseline,
            4,
            false,
        ),
        (
            5,
            1,
            64,
            backend_gpu::kernels_slang::Tier::Baseline,
            4,
            false,
        ),
        // The plain vector kernel past four rows.
        (
            9,
            22,
            61,
            backend_gpu::kernels_slang::Tier::Baseline,
            16,
            false,
        ),
        (
            40,
            50,
            70,
            backend_gpu::kernels_slang::Tier::Baseline,
            0,
            false,
        ),
        (
            70,
            66,
            33,
            backend_gpu::kernels_slang::Tier::Baseline,
            0,
            false,
        ),
        // The register tile, part-filled and past one tile: its 64- and
        // 32-column forms; the 32 x 32 tile past one register tile.
        (
            130,
            70,
            48,
            backend_gpu::kernels_slang::Tier::Baseline,
            0,
            true,
        ),
        (
            5,
            96,
            32,
            backend_gpu::kernels_slang::Tier::Baseline,
            0,
            true,
        ),
        (
            300,
            96,
            32,
            backend_gpu::kernels_slang::Tier::Baseline,
            0,
            true,
        ),
        (
            300,
            66,
            32,
            backend_gpu::kernels_slang::Tier::Baseline,
            0,
            false,
        ),
    ];
    // The eight-column kernel at 1 to 16 rows on each workgroup's rows:
    // a block of them, the last part-filled, past them.
    for m in 1..=16 {
        for vector in backend_gpu::kernels_slang::linear::gemm::VECTOR_ROWS {
            cases.push((
                m,
                22,
                64,
                backend_gpu::kernels_slang::Tier::Baseline,
                vector,
                false,
            ));
        }
    }
    if gpu.subgroup() >= 32 {
        cases.push((
            3,
            22,
            64,
            backend_gpu::kernels_slang::Tier::Subgroup,
            4,
            false,
        ));
    }
    if gpu.coopmat() {
        cases.push((
            70,
            64,
            96,
            backend_gpu::kernels_slang::Tier::Coopmat,
            0,
            false,
        ));
    }
    if gpu.coopmat_bf16() {
        // Whole tiles, and rows, columns and a last block of the contraction
        // that end inside one, an odd column count among them.
        for (m, n, k) in [(128, 64, 96), (70, 77, 104), (3, 130, 8), (65, 1, 40)] {
            let tier = backend_gpu::kernels_slang::Tier::Bf16Matrix;
            cases.push((m, n, k, tier, 0, false));
        }
    }
    for (m, n, k, tier, vector, wide) in cases {
        let bf16 = tier == backend_gpu::kernels_slang::Tier::Bf16Matrix;
        let mut x = noise(1 + m as u64, m * k);
        if bf16 {
            // (every third row past what a half holds)
            for row in x.chunks_mut(k).step_by(3) {
                row.iter_mut().for_each(|v| *v *= 524_288.0);
            }
        }
        let (x, xr) = gpu.up(&x);
        let (w, wr) = gpu.up(&noise(2 + n as u64, n * k));
        let (xt, wt) = (t(x, m, k, Dtype::Bf16), t(w, n, k, Dtype::Bf16));
        let op: fn(f64) -> f64 = if tier == backend_gpu::kernels_slang::Tier::Coopmat {
            half
        } else {
            |v| v
        };
        let want = reference(&xr, &wr, (m, n, k), op);
        landed(
            &mut gpu,
            &format!(
                "gemm {m} x {n} x {k} at {} (vector {vector}, wide {wide})",
                tier.name()
            ),
            &|g| vec![(g.zeros(m * n), m * n, false)],
            std::slice::from_ref(&want),
            &|g, o| {
                let y = t(o[0].0, m, n, Dtype::Bf16);
                let tactic = Tactic { tier, vector, wide };
                g.run(|c| {
                    gemm::matmul(
                        c,
                        tactic,
                        xt,
                        wt,
                        y,
                        backend_gpu::kernels_slang::ssm::RowSpan::whole(xt),
                    )
                });
            },
        );
    }
    // The lane form, of an f32 activation or landing.
    let (m, n, k) = (3usize, 20usize, 33usize);
    let xv = noise(3, m * k);
    let (wide, (narrow, narrowed)) = (gpu.up_f32(&xv), gpu.up(&xv));
    for (xd, wd, yd) in [
        (Dtype::F32, Dtype::Bf16, Dtype::F32),
        (Dtype::F32, Dtype::F32, Dtype::F32),
        (Dtype::Bf16, Dtype::Bf16, Dtype::F32),
        (Dtype::Bf16, Dtype::F32, Dtype::F32),
        (Dtype::F32, Dtype::Bf16, Dtype::Bf16),
        (Dtype::F32, Dtype::F32, Dtype::Bf16),
    ] {
        let (x, xv) = match xd {
            Dtype::F32 => (wide, &xv),
            _ => (narrow, &narrowed),
        };
        let xt = t(x, m, k, xd);
        // The bf16 lane outputs are SPIR-V's.
        if yd == Dtype::Bf16 && !crate::backend::SPIRV {
            continue;
        }
        let wv = noise(4, n * k);
        let (w, held) = if wd == Dtype::Bf16 {
            gpu.up(&wv)
        } else {
            (gpu.up_f32(&wv), wv.clone())
        };
        let wt = t(w, n, k, wd);
        let want = reference(xv, &held, (m, n, k), |v| v);
        let f32_out = yd == Dtype::F32;
        landed(
            &mut gpu,
            &format!("gemm lane {xd:?} by a {wd:?} weight into {yd:?}"),
            &|g| vec![(g.zeros(2 * m * n), m * n, f32_out)],
            std::slice::from_ref(&want),
            &|g, o| {
                let y = t(o[0].0, m, n, yd);
                // The first row in a window of its own, the others behind it.
                for (first, rows) in [(0, 1), (1, m - 1)] {
                    let from = |of: Tensor| -> backend_gpu::kernels_slang::tensor::Placed {
                        let own = t(of.buf, rows, of.width as usize, of.dtype);
                        (own, first * of.width).into()
                    };
                    g.run(|c| gemm::lane(c, "linear.matmul", from(xt), wt, from(y)));
                }
            },
        );
    }
}

/// A window of rows of an odd column count, whose first and last values
/// share a word with the rows beside it: they answer as the whole's do, and
/// the rows beside them keep every bit.
#[test]
fn an_odd_matmul_over_a_window_keeps_the_rows_beside_it() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    use backend_gpu::kernels_slang::Tier;
    const KEPT: f32 = 1234.0;
    let (m, k) = (6usize, 64usize);
    let mut cases = vec![(1usize, Tier::Baseline, 4u32), (5, Tier::Baseline, 4)];
    if gpu.coopmat_bf16() {
        cases.extend([(5, Tier::Bf16Matrix, 0), (67, Tier::Bf16Matrix, 0)]);
    }
    for (n, tier, vector) in cases {
        let (x, xr) = gpu.up(&noise(1, m * k));
        let (w, wr) = gpu.up(&noise(2, n * k));
        let want = reference(&xr, &wr, (m, n, k), |v| v);
        let (y, kept) = gpu.up(&vec![KEPT; m * n]);
        let tactic = Tactic {
            tier,
            vector,
            wide: false,
        };
        let window = backend_gpu::kernels_slang::ssm::RowSpan { row0: 1, rows: 3 };
        gpu.run(|c| {
            gemm::matmul(
                c,
                tactic,
                t(x, m, k, Dtype::Bf16),
                t(w, n, k, Dtype::Bf16),
                t(y, m, n, Dtype::Bf16),
                window,
            )
        });
        let got = gpu.down(y, m * n);
        crate::gpu::close(
            &got[n..4 * n],
            &want[n..4 * n],
            &format!("{n} columns at {}", tier.name()),
        );
        assert_eq!((&got[..n], &got[4 * n..]), (&kept[..n], &kept[4 * n..]));
    }
}

/// Long products at every tile the device has: a contraction of 12,288 with a
/// few columns of the activation hundreds of times the rest; one whose second
/// half answers the first but for a hundredth; and one of 20,480 whose terms
/// are all above zero. Their error is held to one rounding of the exact sum:
/// an f32 sum that cuts off as it adds falls short by its length, and one that
/// cancels keeps what its parts lost. The tile of bf16 matrices adds its sums
/// up in pieces and is held to no more than the rounding.
#[test]
fn a_long_product_s_error_is_one_rounding_s() {
    use backend_gpu::kernels_slang::Tier;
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
    let large = |x: &mut [f32], _: &mut [f32], k: usize| {
        for row in x.chunks_mut(k) {
            for (at, times) in [(11, 50.0), (3_000, -150.0), (7_777, 280.0), (12_000, 500.0)] {
                row[at] = times * (1.0 + 0.05 * row[at]);
            }
        }
    };
    let cancel = |x: &mut [f32], w: &mut [f32], k: usize| {
        for row in x.chunks_mut(k) {
            let (first, second) = row.split_at_mut(k / 2);
            for (a, b) in first.iter().zip(second) {
                *b = 0.01 * *b - a;
            }
        }
        for row in w.chunks_mut(k) {
            let (first, second) = row.split_at_mut(k / 2);
            second.copy_from_slice(first);
        }
    };
    let one_sign = |x: &mut [f32], w: &mut [f32], _: usize| {
        x.iter_mut().chain(w).for_each(|v| *v = 1.0 + 0.25 * *v);
    };
    // (rows, columns, contraction, bounds; fewer rows than columns, and more:
    // each order of the tiles. The bounds are wide where the matrix unit's own
    // sums are off, an L40S's by a quarter and an eighth: each device says its
    // figures)
    type Shaped<'a> = &'a dyn Fn(&mut [f32], &mut [f32], usize);
    let cases: [(&str, [usize; 3], Shaped<'_>, [f64; 2]); 3] = [
        (
            "a few large columns",
            [64, 96, 12_288],
            &large,
            [1.05, 0.05],
        ),
        ("sums that cancel", [96, 64, 12_288], &cancel, [2.0, 0.2]),
        ("terms of one sign", [64, 65, 20_480], &one_sign, [1.2, 0.5]),
    ];
    for (what, [m, n, k], shape, bounds) in cases {
        let (mut x, mut w) = (noise(71, m * k), noise(72, n * k));
        shape(&mut x, &mut w, k);
        let ((x, xr), (w, wr)) = (gpu.up(&x), gpu.up(&w));
        let (xt, wt) = (t(x, m, k, Dtype::Bf16), t(w, n, k, Dtype::Bf16));
        let want = reference(&xr, &wr, (m, n, k), |v| v);
        for &tier in &tiers {
            let y = gpu.zeros(m * n);
            let yt = t(y, m, n, Dtype::Bf16);
            let tactic = Tactic {
                tier,
                vector: 0,
                wide: false,
            };
            gpu.run(|c| {
                gemm::matmul(
                    c,
                    tactic,
                    xt,
                    wt,
                    yt,
                    backend_gpu::kernels_slang::ssm::RowSpan::whole(xt),
                )
            });
            crate::gpu::held_to_one_rounding(
                &format!("{what} at {}", tier.name()),
                &gpu.down(y, m * n),
                &want,
                n,
                match tier {
                    Tier::Bf16Matrix => [1.05, 0.05],
                    _ => bounds,
                },
            );
        }
    }
}
