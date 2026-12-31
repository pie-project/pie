#![allow(unsafe_code)]
use super::e8m0::{encode_e8m0, exp2_e8m0};
use super::invalid;
use super::mxfp8::e8m0_scale;
use super::nvfp4::E2M1;
use crate::error::Error;

/// The weights `codes` hold, 32 a block of 16 bytes (low nibble first), each
/// `e2m1(code)` times its block's power of two (`scales`, an e8m0 byte a
/// block).
pub fn decode(codes: &[u8], scales: &[u8]) -> Result<Vec<f32>, Error> {
    let (blocks, rest) = codes.as_chunks::<16>();
    if !rest.is_empty() || blocks.len() != scales.len() {
        return Err(invalid(format!(
            "{} MXFP4 code bytes are not a 16-byte block for each of {} scales",
            codes.len(),
            scales.len()
        )));
    }
    Ok((blocks.iter().zip(scales))
        .flat_map(|(block, &scale)| {
            let scale = e8m0_scale(scale);
            (block.iter()).flat_map(move |&pair| {
                [pair & 0xF, pair >> 4].map(|code| E2M1[usize::from(code)] * scale)
            })
        })
        .collect())
}

pub fn encode_mxfp4_group(group: &[f32; 32], out: &mut [u8; 16]) -> u8 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: avx2 was just detected, and the array types fix both lengths.
        return unsafe { avx2::encode_mxfp4_group(group, out) };
    }
    encode_mxfp4_group_scalar(group, out)
}

pub fn encode_mxfp4_group_scalar(group: &[f32; 32], out: &mut [u8; 16]) -> u8 {
    let mut absmax = 0.0f32;
    for &v in group {
        absmax = absmax.max(v.abs());
    }
    let sb = encode_e8m0(absmax);
    let inv_s = 1.0 / exp2_e8m0(sb);
    let mut codes = [0u8; 32];
    for (v, code) in group.iter().zip(codes.iter_mut()) {
        *code = encode_fp4_e2m1(v * inv_s);
    }
    for (k, pair) in codes.as_chunks::<2>().0.iter().enumerate() {
        out[k] = (pair[1] << 4) | pair[0];
    }
    sb
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn encode_fp4_e2m1(x: f32) -> u8 {
    let a = x.abs();
    let mag = u8::from(!(a < 0.25))
        + u8::from(!(a < 0.75))
        + u8::from(!(a < 1.25))
        + u8::from(!(a < 1.75))
        + u8::from(!(a < 2.5))
        + u8::from(!(a < 3.5))
        + u8::from(!(a < 5.0));
    let sign = u8::from(x < 0.0) << 3;
    (mag | sign) * u8::from(mag != 0)
}

#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use std::arch::x86_64::*;

    /// # Safety
    ///
    /// The caller must have verified AVX2 support, and `row` must hold
    /// exactly `out.len() * 2` bytes.
    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_bf16_row(row: &[u8], out: &mut [f32]) {
        debug_assert!(row.len() == out.len() * 2);
        let n = out.len();
        let mut at = 0;
        // SAFETY: AVX2 is present per this fn's contract. Each pass reads the
        // 16 bytes at `2 * at` and writes the 8 floats at `at`, with
        // `at + 8 <= n`; `row` holds `2 * n` bytes and `out` holds `n`.
        unsafe {
            while at + 8 <= n {
                let half = _mm_loadu_si128(row.as_ptr().add(at * 2).cast());
                let wide = _mm256_cvtepu16_epi32(half);
                let bits = _mm256_slli_epi32::<16>(wide);
                _mm256_storeu_ps(out.as_mut_ptr().add(at), _mm256_castsi256_ps(bits));
                at += 8;
            }
        }
        for k in at..n {
            let bits = u16::from_le_bytes([row[2 * k], row[2 * k + 1]]);
            out[k] = f32::from_bits(u32::from(bits) << 16);
        }
    }

    /// # Safety
    ///
    /// The caller must have verified AVX2 support.
    #[target_feature(enable = "avx2")]
    pub unsafe fn encode_mxfp4_group(group: &[f32; 32], out: &mut [u8; 16]) -> u8 {
        // SAFETY: AVX2 is present per this fn's contract. The four loads read
        // `group`'s 32 floats and the four stores write `codes`' 32 ints, eight
        // at a time at `i * 8` for `i < 4`.
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));

            let mut lanes = [_mm256_setzero_ps(); 4];
            let mut acc = _mm256_setzero_ps();
            for (i, chunk) in lanes.iter_mut().enumerate() {
                let v = _mm256_loadu_ps(group.as_ptr().add(i * 8));
                *chunk = v;
                acc = _mm256_max_ps(_mm256_and_ps(v, abs_mask), acc);
            }
            let quad = _mm_max_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
            let pair = _mm_max_ps(quad, _mm_movehl_ps(quad, quad));
            let one = _mm_max_ss(pair, _mm_shuffle_ps::<1>(pair, pair));
            let absmax = _mm_cvtss_f32(one);

            let sb = super::encode_e8m0(absmax);
            let inv_s = _mm256_set1_ps(1.0 / super::exp2_e8m0(sb));

            let thresholds = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
            let zero_ps = _mm256_setzero_ps();
            let zero_si = _mm256_setzero_si256();
            let low_bit = _mm256_set1_epi32(1);
            let mut codes = [0i32; 32];
            for (i, &chunk) in lanes.iter().enumerate() {
                let x = _mm256_mul_ps(chunk, inv_s);
                let a = _mm256_and_ps(x, abs_mask);
                let mut mag = zero_si;
                for t in thresholds {
                    let not_below = _mm256_cmp_ps::<_CMP_NLT_UQ>(a, _mm256_set1_ps(t));
                    mag = _mm256_sub_epi32(mag, _mm256_castps_si256(not_below));
                }
                let negative = _mm256_cmp_ps::<_CMP_LT_OQ>(x, zero_ps);
                let sign = _mm256_slli_epi32::<3>(_mm256_and_si256(
                    _mm256_castps_si256(negative),
                    low_bit,
                ));
                let nonzero = _mm256_cmpgt_epi32(mag, zero_si);
                let code = _mm256_and_si256(_mm256_or_si256(mag, sign), nonzero);
                _mm256_storeu_si256(codes.as_mut_ptr().add(i * 8).cast(), code);
            }
            for (k, pair) in codes.as_chunks::<2>().0.iter().enumerate() {
                out[k] = ((pair[1] as u8) << 4) | pair[0] as u8;
            }
            sb
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{encode_mxfp4_group, encode_mxfp4_group_scalar};

    /// A block's scale is its largest value's power of two, less two, at
    /// every end of the exponent, and what stands past six scales clips.
    #[test]
    fn a_blocks_scale_is_its_largest_values_exponent_less_two() {
        let under = |v: f32| f32::from_bits(v.to_bits() - 1);
        for (largest, other, scale, codes) in [
            (0.0, 0.0, 0, [0, 0]),
            (f32::from_bits(1), 0.0, 0, [0, 0]),
            (under(f32::MIN_POSITIVE), 0.0, 0, [4, 0]),
            (2f32.powi(-125), 2f32.powi(-126), 0, [6, 4]),
            (2f32.powi(-124), 2f32.powi(-126), 1, [6, 2]),
            (4.0, 1.0, 127, [6, 2]),
            // 6 to 8: one scale, clipped, and the rest no coarser.
            (6.0, 0.5, 127, [7, 1]),
            (7.0, -0.5, 127, [7, 9]),
            (under(8.0), 1.5, 127, [7, 3]),
            (8.0, 1.5, 128, [6, 2]),
            // Halfway between two codes: the larger.
            (5.0, 2.5, 127, [7, 5]),
            (f32::MAX, 0.0, 252, [7, 0]),
        ] {
            let mut block = [0f32; 32];
            (block[3], block[30]) = (largest, other);
            let mut want = [0u8; 16];
            (want[1], want[15]) = (codes[0] << 4, codes[1]);
            for encode in [encode_mxfp4_group, encode_mxfp4_group_scalar] {
                let mut got = [0u8; 16];
                assert_eq!(encode(&block, &mut got), scale, "{largest:e}'s scale");
                assert_eq!(got, want, "{largest:e} and {other:e}'s codes");
            }
        }
    }
}
