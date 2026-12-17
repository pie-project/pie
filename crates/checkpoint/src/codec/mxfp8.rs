//! MXFP8 as the OCP microscaling spec writes it: e4m3 codes one to a byte,
//! one e8m0 scale per 32 codes. A weight is `e4m3(code) · 2^(scale - 127)`;
//! an e4m3 code `S.1111.111` and the e8m0 scale `0xFF` are NaN, and e4m3
//! holds no infinity.

use super::e8m0::exp2_e8m0;
use super::fp8::fp8_e4m3_to_f32;
use super::invalid;
use crate::error::Error;

pub const GROUP: usize = 32;

/// The e8m0 scale the spec reads as NaN.
const E8M0_NAN: u8 = 0xFF;

/// The power of two an e8m0 scale holds, NaN for `0xFF`.
#[must_use]
pub fn e8m0_scale(scale: u8) -> f32 {
    if scale == E8M0_NAN {
        f32::NAN
    } else {
        exp2_e8m0(scale)
    }
}

/// `rows` rows of `k` weights, decoded: `codes` is `rows · k` e4m3 bytes,
/// `scales` `rows · k / 32` e8m0 bytes.
pub fn decode(codes: &[u8], scales: &[u8], rows: usize, k: usize) -> Result<Vec<f32>, Error> {
    if k == 0 || !k.is_multiple_of(GROUP) {
        return Err(invalid(format!(
            "an MXFP8 row is whole {GROUP}-code blocks, and this one is {k} wide"
        )));
    }
    let blocks = k / GROUP;
    if codes.len() != rows * k || scales.len() != rows * blocks {
        return Err(invalid(format!(
            "{rows} MXFP8 rows of {k} are {} code bytes and {} scale bytes, and these are {} \
             and {}",
            rows * k,
            rows * blocks,
            codes.len(),
            scales.len()
        )));
    }
    Ok(codes
        .as_chunks::<GROUP>()
        .0
        .iter()
        .zip(scales)
        .flat_map(|(block, &scale)| {
            let scale = e8m0_scale(scale);
            block.iter().map(move |&code| fp8_e4m3_to_f32(code) * scale)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp8_every_case() {
        a_code_is_its_e4m3_times_its_blocks_power_of_two();
        the_scales_extremes_are_the_specs();
        a_nan_code_or_scale_decodes_nan();
        a_short_plane_is_refused();
    }

    fn a_code_is_its_e4m3_times_its_blocks_power_of_two() {
        // 0x38 is 1.0, 0x7e 448, 0x01 the least subnormal 2^-9, 0xb8 -1.0.
        let mut codes = vec![0u8; 64];
        codes[..4].copy_from_slice(&[0x38, 0x7e, 0x01, 0xb8]);
        codes[32] = 0x38;
        let out = decode(&codes, &[127 + 3, 127 - 2], 1, 64).expect("one row decodes");
        assert_eq!(&out[..4], &[8.0, 448.0 * 8.0, 2f32.powi(-9) * 8.0, -8.0]);
        assert_eq!(out[32], 0.25);
    }

    fn the_scales_extremes_are_the_specs() {
        assert_eq!(e8m0_scale(0), 2f32.powi(-127));
        assert_eq!(e8m0_scale(127), 1.0);
        assert_eq!(e8m0_scale(254), 2f32.powi(127));
    }

    fn a_nan_code_or_scale_decodes_nan() {
        let mut codes = vec![0x38u8; 64];
        codes[0] = 0x7f;
        codes[1] = 0xff;
        let out = decode(&codes, &[127, E8M0_NAN], 1, 64).expect("one row decodes");
        assert!(out[0].is_nan() && out[1].is_nan());
        assert_eq!(out[2], 1.0);
        assert!(out[32..].iter().all(|v| v.is_nan()));
    }

    fn a_short_plane_is_refused() {
        assert!(decode(&[0; 32], &[127], 1, 48).is_err());
        assert!(decode(&[0; 31], &[127], 1, 32).is_err());
        assert!(decode(&[0; 32], &[], 1, 32).is_err());
    }
}
