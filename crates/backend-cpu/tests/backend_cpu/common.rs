//! What the host's integration tests share.

/// `x` rounded to the nearest bf16, held as the f32 it is.
pub fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}
