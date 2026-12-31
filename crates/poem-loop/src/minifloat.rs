//! The exact OCP `e4m3` codec, which engines' tests hold their kernels to.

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_round_trips_exact_values() {
        assert_eq!(decode_e4m3(0x38), 1.0);
        assert_eq!(decode_e4m3(0x7E), 448.0);
        assert!(decode_e4m3(0x7F).is_nan());
        assert_eq!(encode_e4m3(1.5), 0x3C);
    }
}
