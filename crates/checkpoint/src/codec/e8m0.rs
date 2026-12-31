/// The scale byte of a block of e2m1 codes whose largest magnitude is
/// `absmax`, by the OCP rule: `floor(log2(absmax)) - 2`, two being the
/// exponent of the largest code. The block's magnitudes past 6 scales clip to
/// 6: a scale twice as wide holds them, and rounds every other value coarser.
pub fn encode_e8m0(absmax: f32) -> u8 {
    if absmax.is_nan() {
        return 0;
    }
    // The biased exponent, read from the bits: a log2 rounds up just under a
    // power of two.
    let exponent = (absmax.abs().to_bits() >> 23) as u8;
    exponent.saturating_sub(2)
}

pub fn exp2_e8m0(sb: u8) -> f32 {
    if sb == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(u32::from(sb) << 23)
    }
}

pub fn exp2i(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}
