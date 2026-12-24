//! Bicubic resizing as torch's `F.interpolate(mode="bicubic",
//! align_corners=False)` computes it on a CPU: Keys' cubic (A = -0.75) over
//! the four nearest samples of each axis, an index past the border taking
//! the edge sample. Its arithmetic is f32 and fused as torch's AVX2 build
//! fuses it (bit for bit what that build answers): the source coordinate
//! `fma(in / out, dst + 0.5, -0.5)`, the weights unfused, and each axis's
//! four taps `fma(x3, w3, fma(x2, w2, fma(x0, w0, x1 * w1)))`, the columns
//! interpolated within each tapped row and the rows over those.

/// The four source indices and weights of each of `out` samples over `len`.
fn taps(len: usize, out: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    #[allow(clippy::cast_precision_loss)]
    let scale = len as f32 / out as f32;
    (0..out)
        .map(|dst| {
            #[allow(clippy::cast_precision_loss)]
            let real = scale.mul_add(dst as f32 + 0.5, -0.5);
            let floor = real.floor();
            let t = real - floor;
            #[allow(clippy::cast_possible_truncation)]
            let at = floor as i64;
            let last = len as i64 - 1;
            let idx =
                [0, 1, 2, 3].map(|j| usize::try_from((at - 1 + j).clamp(0, last)).unwrap_or(0));
            (
                idx,
                [far(t + 1.0), near(t), near(1.0 - t), far((1.0 - t) + 1.0)],
            )
        })
        .collect()
}

fn combine(x: [f32; 4], w: [f32; 4]) -> f32 {
    x[3].mul_add(w[3], x[2].mul_add(w[2], x[0].mul_add(w[0], x[1] * w[1])))
}

/// `batch` planes of `[rows, cols]` (`values`, plane after plane) resized
/// to `[to_rows, to_cols]` each.
///
/// # Panics
///
/// If `values` is not `batch` planes of `[rows, cols]`, or an extent is 0.
#[must_use]
pub fn resize(
    values: &[f32],
    batch: usize,
    [rows, cols]: [usize; 2],
    [to_rows, to_cols]: [usize; 2],
) -> Vec<f32> {
    assert!(
        rows > 0 && cols > 0 && to_rows > 0 && to_cols > 0,
        "a bicubic resize of [{rows}, {cols}] to [{to_rows}, {to_cols}] has an empty axis"
    );
    assert_eq!(
        values.len(),
        batch * rows * cols,
        "{batch} planes of [{rows}, {cols}]"
    );
    let (down, across) = (taps(rows, to_rows), taps(cols, to_cols));
    let mut out = Vec::with_capacity(batch * to_rows * to_cols);
    for plane in values.chunks_exact(rows * cols) {
        for (iy, wy) in &down {
            for (ix, wx) in &across {
                let row = |r: usize| combine(ix.map(|c| plane[r * cols + c]), *wx);
                out.push(combine(iy.map(row), *wy));
            }
        }
    }
    out
}

/// The taps of each of `out` samples over `len` as torch's antialiased
/// bicubic (`antialias=True`) computes them: Keys' cubic (A = -0.5)
/// stretched by the scale where it shrinks, over the samples it covers
/// (none past the border), normalised to sum to one.
fn antialiased_taps(len: usize, out: usize) -> Vec<(usize, Vec<f32>)> {
    const A: f32 = -0.5;
    let cubic = |x: f32| {
        let x = x.abs();
        if x < 1.0 {
            ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
        } else {
            0.0
        }
    };
    #[allow(clippy::cast_precision_loss)]
    let scale = len as f32 / out as f32;
    let (support, inv) = if scale >= 1.0 {
        (2.0 * scale, 1.0 / scale)
    } else {
        (2.0, 1.0)
    };
    (0..out)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let center = scale * (i as f32 + 0.5);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let lo = ((center - support + 0.5).max(0.0)) as usize;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let hi = ((center + support + 0.5) as usize).min(len);
            #[allow(clippy::cast_precision_loss)]
            let mut w: Vec<f32> = (lo..hi)
                .map(|j| cubic((j as f32 - center + 0.5) * inv))
                .collect();
            let total: f32 = w.iter().sum();
            if total != 0.0 {
                for x in &mut w {
                    *x /= total;
                }
            }
            (lo, w)
        })
        .collect()
}

/// [`resize`] as torch's `antialias=True` resizes: the columns of each row
/// first, then the rows.
///
/// # Panics
///
/// If `values` is not `batch` planes of `[rows, cols]`, or an extent is 0.
#[must_use]
pub fn resize_antialiased(
    values: &[f32],
    batch: usize,
    [rows, cols]: [usize; 2],
    [to_rows, to_cols]: [usize; 2],
) -> Vec<f32> {
    assert!(
        rows > 0 && cols > 0 && to_rows > 0 && to_cols > 0,
        "a bicubic resize of [{rows}, {cols}] to [{to_rows}, {to_cols}] has an empty axis"
    );
    assert_eq!(
        values.len(),
        batch * rows * cols,
        "{batch} planes of [{rows}, {cols}]"
    );
    let (down, across) = (
        antialiased_taps(rows, to_rows),
        antialiased_taps(cols, to_cols),
    );
    let mut out = Vec::with_capacity(batch * to_rows * to_cols);
    for plane in values.chunks_exact(rows * cols) {
        let wide: Vec<f32> = (0..rows)
            .flat_map(|r| {
                across.iter().map(move |(lo, w)| {
                    (w.iter().enumerate())
                        .map(|(j, w)| plane[r * cols + lo + j] * w)
                        .sum::<f32>()
                })
            })
            .collect();
        for (lo, w) in &down {
            for c in 0..to_cols {
                out.push(
                    (w.iter().enumerate())
                        .map(|(j, w)| wide[(lo + j) * to_cols + c] * w)
                        .sum(),
                );
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{resize, resize_antialiased};

    #[test]
    fn an_antialiased_resize_answers_torch() {
        // torch 2.11 (CPU): F.interpolate(x, (4, 3), mode="bicubic",
        // align_corners=False, antialias=True) over the drawn 6 x 6 x.
        let down = resize_antialiased(&drawn(36, 9), 1, [6, 6], [4, 3]);
        for (got, want) in down.iter().zip(AA_DOWN) {
            assert!((got - want).abs() < 1e-5, "{down:?}");
        }
    }

    /// The exact f32 values `((i * 37 + salt) % 97 - 48) / 16` of the
    /// generator the torch values below were computed from.
    fn drawn(n: usize, salt: usize) -> Vec<f32> {
        #[allow(clippy::cast_precision_loss)]
        (0..n)
            .map(|i| ((i * 37 + salt) % 97) as f32 / 16.0 - 3.0)
            .collect()
    }

    #[test]
    fn a_bicubic_resize_answers_torch_bit_for_bit() {
        // torch 2.8 (CPU): F.interpolate(x, size, mode="bicubic",
        // align_corners=False) over each case's drawn x, as f32 bits.
        let up = resize(&drawn(2 * 3 * 5, 1), 2, [3, 5], [4, 11]);
        let down = resize(&drawn(36, 9), 1, [6, 6], [4, 3]);
        assert_eq!(bits(&up), UP.to_vec());
        assert_eq!(bits(&down), DOWN.to_vec());
        // SAM 2's background: 7 x 7 to Hiera's 256 x 256 stage-0 grid, two
        // channels, as an FNV-1a hash of the 131072 values' bits.
        let big = resize(&drawn(2 * 49, 5), 2, [7, 7], [256, 256]);
        let hash = bits(&big).iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        assert_eq!(hash, BIG);
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    const UP: [u32; 88] = [
        0xc0684a68, 0xc03c74fc, 0xbfe5dd72, 0xbe733beb, 0x3fa6b3cd, 0x3fdd2b00, 0x3dab1cf8,
        0xbfee5239, 0xbfd0e0f0, 0xbe1b0e09, 0x3f0a6244, 0x3f4fccf1, 0x3eb21e64, 0xbf2245c3,
        0xbf50b07e, 0x3f2abfd3, 0x3fb1db00, 0xbf1c30be, 0xc036b0f2, 0xc01e9a2b, 0xbf1bd04b,
        0x3e8c6976, 0x405c46c3, 0x400dffbe, 0xbe2f5834, 0xbfc2ac28, 0xbec8bfa3, 0x3f5c4a00,
        0x3ec358cb, 0xbf154c4c, 0xbf55511e, 0xbf210457, 0xbf102b5d, 0x401761a7, 0x3fa8ea27,
        0xbf3dc61a, 0xbfec4aa3, 0xbf8e49d8, 0x3f05aa00, 0x401601ea, 0x40542dc9, 0x4007835e,
        0xbe4a7ebc, 0xbfaf1ff0, 0x3ff11950, 0x3f56804f, 0xbf9c8d0e, 0xc014d227, 0xbfc64d98,
        0x3d256000, 0x3fd0a39c, 0x4019fd28, 0x3fa6e30e, 0xbf41d45c, 0xbfe6c342, 0x3fcf028f,
        0x3ec2e70f, 0xc004703c, 0xc05459fc, 0xc00f8be4, 0xbe989400, 0x3fadf943, 0x400492a4,
        0x3f77261e, 0xbf8c3a2e, 0xc00909a1, 0x3f47a4f0, 0x3eb87f15, 0xbed952be, 0xbf85f83c,
        0xbfa0293a, 0xbf53b600, 0x3f0a81b1, 0x3fc360f5, 0x3edf7444, 0xbfcff030, 0xc02ae4a0,
        0xbccdf68e, 0x3f4aa441, 0x4021ad4f, 0x403684bd, 0x3f3608c3, 0xbf952b00, 0xbe706e33,
        0x3f94f4a0, 0x3dc8d127, 0xbffb4030, 0xc0408c9e,
    ];
    const DOWN: [u32; 12] = [
        0xbf686380, 0xbe550800, 0xbee4b500, 0xbf369b80, 0x3f535d00, 0xbf459180, 0x3f2ea700,
        0xbf990a80, 0x3faa3700, 0x3fab0ac0, 0xbf1f1c80, 0xbfb92080,
    ];
    const BIG: u64 = 0x5c1d5471dbc9231c;
    const AA_DOWN: [f32; 12] = [
        -0.493_614_05,
        0.225_482_02,
        -0.593_708_3,
        -0.315_867_25,
        -0.078_288_11,
        0.160_693_85,
        0.324_825_3,
        -0.829_284_2,
        0.361_5,
        0.451_902_54,
        -0.429_258_94,
        -0.880_377_65,
    ];
}
