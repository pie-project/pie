//! The vector points of the affine-quantized matmul on the first device
//! against an f64 host reference. The vector point at 2, 4 and 8 bits,
//! groups of 32 to 128, one to eight activation rows a workgroup over row
//! counts that leave a workgroup part full (eight a workgroup at 8, 9, 17
//! and 25 rows: past 128 held floats a lane, the Adreno 840 read back half
//! zeros), and an odd column count. One column, and an odd count, window by
//! window over rows that share words. The one-row
//! point (SPIR-V's) at every lane split the device's subgroups hold, one
//! and two columns a lane.

use backend_gpu::kernels_slang::encode::Target;
use backend_gpu::kernels_slang::linear::qmm::{self, Qmm};
use backend_gpu::kernels_slang::{Bank, Tensor};
use poem_ir::Dtype;

use crate::gpu::{Gpu, landed, noise};

fn t(b: u32, r: usize, w: usize, d: Dtype) -> Tensor {
    Tensor::new(b, r as u32, w as u32, d)
}

/// Random codes, packed low first.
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

/// An `n x k` bank of `bits`-bit codes in groups of `group`, and its
/// weights to f64, row by row.
fn bank(gpu: &mut Gpu, (bits, group, n, k): (u32, usize, usize, usize)) -> (Bank, Vec<f64>) {
    let per = 32 / bits as usize;
    let cw = codes(u64::from(bits), n * k / per);
    let w = gpu.up_u32(&cw);
    let groups = n * k / group;
    let (sc, scr) = gpu.up(&noise(5, groups)
        .iter()
        .map(|v| v * 0.05)
        .collect::<Vec<_>>());
    let (bi, bir) = gpu.up(&noise(6, groups).iter().map(|v| v * 0.1).collect::<Vec<_>>());
    let weights = (0..n * k)
        .map(|i| {
            let (row, j) = (i / k, i % k);
            let code = (cw[i / per] >> ((j % per) as u32 * bits)) & ((1 << bits) - 1);
            let g = row * (k / group) + j / group;
            f64::from(scr[g]) * f64::from(code) + f64::from(bir[g])
        })
        .collect();
    let bank = Bank {
        codes: t(w, n, k * bits as usize / 32, Dtype::U32),
        scales: t(sc, n, k / group, Dtype::Bf16),
        biases: Some(t(bi, n, k / group, Dtype::Bf16)),
        group: group as u32,
        bits,
    };
    (bank, weights)
}

fn reference(x: &[f32], weights: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    (0..m * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            (0..k)
                .map(|j| f64::from(x[r * k + j]) * weights[c * k + j])
                .sum()
        })
        .collect()
}

#[test]
fn the_vector_point_answers_the_reference() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let k = 256usize;
    for (bits, group, n) in [
        (4u32, 64usize, 24usize),
        (2, 32, 16),
        (8, 128, 21),
        (8, 128, 22),
    ] {
        let (w, weights) = bank(&mut gpu, (bits, group, n, k));
        for (m, vecs) in [
            (1usize, 1u32),
            (3, 2),
            (5, 4),
            (6, 4),
            (8, 8),
            (9, 8),
            (17, 8),
            (25, 8),
        ] {
            let (x, xr) = gpu.up(&noise(7 + m as u64, m * k));
            let xt = t(x, m, k, Dtype::Bf16);
            let want = reference(&xr, &weights, m, n, k);
            landed(
                &mut gpu,
                &format!("qmv {bits} bits, group {group}, {m} x {n}, {vecs} a workgroup"),
                &|g| vec![(g.zeros(m * n), m * n, false)],
                std::slice::from_ref(&want),
                &|g, o| {
                    let y = t(o[0].0, m, n, Dtype::Bf16);
                    g.run(|c| qmm::matmul(c, &[Qmm::Qmv { vecs }], xt, w, y, m as u32));
                },
            );
        }
    }
}

/// A product that lands one column (a gate), or an odd count, over two
/// classes' windows of one plane, in either order: rows share bf16 words, the
/// second window starts inside one, and each window leaves what is not its own.
#[test]
fn rows_that_share_words_land_window_by_window() {
    use backend_gpu::kernels_slang::ssm::RowSpan;
    const HELD: f32 = -7.0;
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let target = if crate::backend::SPIRV {
        Target::Spirv
    } else {
        Target::Wgsl
    };
    if !qmm::shares_words(target, 1) {
        eprintln!("a bf16 value is a slot of its own here");
        return;
    }
    let (k, m) = (256usize, 12usize);
    for (bits, group, n) in [
        (8u32, 64usize, 1usize),
        (4, 64, 1),
        (8, 128, 21),
        (2, 32, 3),
    ] {
        let (w, weights) = bank(&mut gpu, (bits, group, n, k));
        let (x, xr) = gpu.up(&noise(7, m * k));
        let want = reference(&xr, &weights, m, n, k);
        for windows in [[(0usize, 5usize), (5, 11)], [(5, 11), (0, 5)]] {
            let (y, _) = gpu.up(&vec![HELD; m * n]);
            let mut held: Vec<f64> = vec![f64::from(HELD); m * n];
            for (first, end) in windows {
                let span = RowSpan {
                    row0: first as u32,
                    rows: (end - first) as u32,
                };
                let (x, y_t) = (t(x, m, k, Dtype::Bf16), t(y, m, n, Dtype::Bf16));
                gpu.run(|c| qmm::halves(c, x, w, y_t, span));
                held[first * n..end * n].copy_from_slice(&want[first * n..end * n]);
                for (at, (got, want)) in gpu.down(y, m * n).iter().zip(&held).enumerate() {
                    let off = (f64::from(*got) - want).abs();
                    assert!(
                        off <= want.abs() / 128.0 + 1e-3,
                        "{bits} bits, {n} columns, {windows:?} at {first}: row {}, column {}: \
                         {got}, not {want}",
                        at / n,
                        at % n
                    );
                }
            }
        }
    }
}

spirv_only! {
    #[test]
    fn the_one_row_point_answers_the_reference() {
        let Some(mut gpu) = Gpu::open() else {
            eprintln!("not asked: no device");
            return;
        };
        let width = gpu.subgroup();
        let k = 512usize;
        for (bits, group, n) in [(4u32, 64usize, 24usize), (8, 128, 21), (4, 32, 40)] {
            let (w, weights) = bank(&mut gpu, (bits, group, n, k));
            let (x, xr) = gpu.up(&noise(9, k));
            let xt = t(x, 1, k, Dtype::Bf16);
            let want = reference(&xr, &weights, 1, n, k);
            for (lanes, rows) in [(32u32, 1u32), (32, 2), (16, 1), (16, 2), (8, 1), (8, 2)] {
                if lanes > width {
                    continue;
                }
                landed(
                    &mut gpu,
                    &format!(
                        "qmv row {bits} bits, group {group}, {n} columns, {lanes} lanes, {rows} a lane"
                    ),
                    &|g| vec![(g.zeros(n), n, false)],
                    std::slice::from_ref(&want),
                    &|g, o| {
                        let y = t(o[0].0, 1, n, Dtype::Bf16);
                        g.run(|c| qmm::matmul(c, &[Qmm::OneRow { lanes, rows }], xt, w, y, 1));
                    },
                );
            }
        }
    }
}

/// A bank under a product that lands f32 (a router's), of an f32 activation
/// and of a bf16 one, at every width and group a bank is stated at.
#[test]
fn a_bank_answers_a_product_that_lands_f32() {
    let Some(mut gpu) = Gpu::open() else {
        eprintln!("not asked: no device");
        return;
    };
    let (m, n, k) = (5usize, 67usize, 256usize);
    let wide = noise(9, m * k);
    let (halves, narrowed) = gpu.up(&wide);
    let words = gpu.up_f32(&wide);
    for bits in [2u32, 4, 8] {
        for group in [32usize, 64, 128] {
            let (w, weights) = bank(&mut gpu, (bits, group, n, k));
            for (x, xr, of) in [(words, &wide, Dtype::F32), (halves, &narrowed, Dtype::Bf16)] {
                let want = reference(xr, &weights, m, n, k);
                landed(
                    &mut gpu,
                    &format!("bank of {bits} bits, group {group}, {of:?} rows into f32"),
                    &|g| vec![(g.zeros(2 * m * n), m * n, true)],
                    std::slice::from_ref(&want),
                    &|g, o| {
                        let y = t(o[0].0, m, n, Dtype::F32);
                        // The first row in a window of its own, the others behind it.
                        for (first, rows) in [(0, 1), (1, m - 1)] {
                            let act = (t(x, rows, k, of), (first * k) as u32);
                            let to = (t(y.buf, rows, n, Dtype::F32), (first * n) as u32);
                            g.run(|c| qmm::lane(c, act, w, to));
                        }
                    },
                );
            }
        }
    }
}
