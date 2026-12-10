//! Exact IEEE / OCP minifloat floor codecs (`e4m3`, `e5m2`, `e2m1`, `ue8m0`).
//!
//! Used by `poem-loop::interp` (host oracle), `backend-cpu`, and load-time
//! constant evaluation to guarantee bit-exact agreement on OCP MX/FP8/NVFP4
//! formats across all backends.

use dtype::Dtype;

/// IEEE / OCP minifloat storage format supported by [`crate::Op::MinifloatCast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MinifloatFmt {
    /// OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa, no inf, 0x7F/0xFF NaN).
    E4m3,
    /// IEEE-like FP8 E5M2 (1 sign, 5 exp bias 15, 2 mantissa, inf + NaN).
    E5m2,
    /// OCP FP4 E2M1 (1 sign, 2 exp bias 1, 1 mantissa, max 6.0, no inf/NaN).
    E2m1,
    /// OCP UE8M0 shared scale exponent (unsigned 8-bit exponent, bias 127; 0xFF NaN).
    E8m0,
}

impl MinifloatFmt {
    /// Converts a [`Dtype`] to its [`MinifloatFmt`], if it is one of the 4 minifloats.
    #[must_use]
    pub const fn from_dtype(d: Dtype) -> Option<Self> {
        match d {
            Dtype::E4m3 => Some(Self::E4m3),
            Dtype::E5m2 => Some(Self::E5m2),
            Dtype::E2m1 => Some(Self::E2m1),
            Dtype::E8m0 => Some(Self::E8m0),
            _ => None,
        }
    }

    #[must_use]
    pub const fn to_dtype(self) -> Dtype {
        match self {
            Self::E4m3 => Dtype::E4m3,
            Self::E5m2 => Dtype::E5m2,
            Self::E2m1 => Dtype::E2m1,
            Self::E8m0 => Dtype::E8m0,
        }
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        match self {
            Self::E2m1 => 4,
            Self::E4m3 | Self::E5m2 | Self::E8m0 => 8,
        }
    }
}

/// Decode raw minifloat bits (in low bits of `bits`) into `f32`.
#[must_use]
pub fn decode(fmt: MinifloatFmt, bits: u32) -> f32 {
    match fmt {
        MinifloatFmt::E4m3 => decode_e4m3(bits as u8),
        MinifloatFmt::E5m2 => decode_e5m2(bits as u8),
        MinifloatFmt::E2m1 => decode_e2m1((bits & 0x0F) as u8),
        MinifloatFmt::E8m0 => decode_e8m0(bits as u8),
    }
}

/// Encode an `f32` into raw minifloat bits (returned in low bits of `u32`).
#[must_use]
pub fn encode(fmt: MinifloatFmt, value: f32) -> u32 {
    match fmt {
        MinifloatFmt::E4m3 => u32::from(encode_e4m3(value)),
        MinifloatFmt::E5m2 => u32::from(encode_e5m2(value)),
        MinifloatFmt::E2m1 => u32::from(encode_e2m1(value)),
        MinifloatFmt::E8m0 => u32::from(encode_e8m0(value)),
    }
}

#[must_use]
pub fn decode_e4m3(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let man = b & 0x07;
    if exp == 0x0F && man == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal: (-1)^s * 2^-6 * (man / 8) = man * 2^-9
        return sign * (f32::from(man) * (1.0f32 / 512.0f32));
    }
    let f_exp = i32::from(exp) - 7;
    let val = (1.0f32 + f32::from(man) * 0.125f32) * f32::from_bits(((f_exp + 127) as u32) << 23);
    sign * val
}

#[must_use]
pub fn encode_e4m3(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs().min(448.0);
    // Brute-force nearest-even over the 127 positive codes is 100% exact and
    // branch-free for reference / load-time const eval.
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..127 {
        let v = decode_e4m3(code);
        let err = (ax - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best = code;
        }
    }
    sign | best
}

#[must_use]
pub fn decode_e5m2(b: u8) -> f32 {
    let sign = u32::from((b >> 7) & 1) << 31;
    let exp = (b >> 2) & 0x1F;
    let man = b & 0x03;
    if exp == 0x1F {
        if man == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::NAN;
    }
    if exp == 0 {
        let mag = f32::from(man) * f32::from_bits(((127 - 16) as u32) << 23);
        return if sign != 0 { -mag } else { mag };
    }
    let f_exp = (u32::from(exp) + (127 - 15)) << 23;
    let f_man = u32::from(man) << 21;
    f32::from_bits(sign | f_exp | f_man)
}

#[must_use]
pub fn encode_e5m2(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    if x.is_infinite() {
        return sign | 0x7C;
    }
    let ax = x.abs().min(57344.0);
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..0x7C {
        let v = decode_e5m2(code);
        let err = (ax - v).abs();
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best = code;
        }
    }
    sign | best
}

/// OCP FP4 E2M1 lookup table for magnitudes `0..8`.
pub const E2M1_MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[must_use]
pub fn decode_e2m1(nibble: u8) -> f32 {
    let mag = E2M1_MAG[(nibble & 0x07) as usize];
    if (nibble & 0x08) != 0 { -mag } else { mag }
}

#[must_use]
pub fn encode_e2m1(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x08u8 } else { 0u8 };
    let ax = x.abs().min(6.0);
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for (idx, &v) in E2M1_MAG.iter().enumerate() {
        let err = (ax - v).abs();
        let code = idx as u8;
        if err < best_err || (err == best_err && (code & 1) == 0) {
            best_err = err;
            best = code;
        }
    }
    sign | best
}

#[must_use]
pub fn decode_e8m0(b: u8) -> f32 {
    if b == 0xFF {
        return f32::NAN;
    }
    if b == 0 {
        return f32::from_bits(1u32 << 22); // 2^-127
    }
    f32::from_bits(u32::from(b) << 23)
}

#[must_use]
pub fn encode_e8m0(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return if x.is_nan() { 0xFF } else { 0 };
    }
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    exp.min(0xFE) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minifloat_round_trips_exact_values() {
        for nibble in 0u8..16 {
            let v = decode_e2m1(nibble);
            let back = encode_e2m1(v);
            assert_eq!(decode_e2m1(back), v, "e2m1 nibble {nibble}");
        }
        assert_eq!(decode_e4m3(0x38), 1.0);
        assert_eq!(decode_e4m3(0x7E), 448.0);
        assert!(decode_e4m3(0x7F).is_nan());
        assert_eq!(encode_e4m3(1.5), 0x3C);
        assert_eq!(decode_e5m2(0x3C), 1.0);
        assert_eq!(encode_e5m2(2.0), 0x40);
        assert_eq!(decode_e8m0(127), 1.0);
        assert_eq!(decode_e8m0(129), 4.0);
        assert_eq!(encode_e8m0(4.0), 129);
    }
}
