//! GGUF's Q4_0 and Q8_0 blocks landed as the offset-binary codes and f16
//! gains they are (`Int4B8`, `Int8B128`), every weight kept, and its Q4_1
//! blocks as the affine codes they are (`MlxAffineU4`, groups of 32), every
//! code kept and its two factors rounded once to the bf16 that scheme states;
//! Q4_K's blocks of 256 weights too, eight such groups each.
//!
//! A Q4_0 block is its f16 gain `d`, then 16 bytes: element `j < 16` the low
//! nibble of byte `j`, element `j + 16` its high nibble, `w = d·(q − 8)`.
//! Int4B8 holds two neighbours a byte, the first in the low nibble, under the
//! same `− 8`. A Q8_0 block is `d`, then 32 two's-complement bytes,
//! `w = d·q`; Int8B128 holds each as `q + 128`. A Q4_1 block is `d`, its f16
//! minimum `m`, then nibbles as Q4_0's, `w = d·q + m`. A Q4_K block is two f16
//! units, 6-bit multiples of each a group of 32 (its scale, and what its
//! minimum is below zero), then each two groups' nibbles as a Q4_0 block's of
//! twice the weights: the first group the low ones.

/// Weights a block holds.
pub const GROUP: usize = 32;

/// A Q4_0 block's bytes: its gain, then 16 bytes of nibbles.
pub const Q4_0_BYTES: usize = 2 + GROUP / 2;

/// A Q4_1 block's bytes: its gain, its minimum, then 16 bytes of nibbles.
pub const Q4_1_BYTES: usize = 4 + GROUP / 2;

/// A Q4_K block's bytes: two units, twelve of multiples, 256 nibbles.
pub const Q4_K_BYTES: usize = 16 + 8 * GROUP / 2;

/// A Q8_0 block's bytes: its gain, then 32 codes.
pub const Q8_0_BYTES: usize = 2 + GROUP;

/// The Q4_0 block `block` as 16 bytes of neighbouring nibbles and its gain.
pub fn q4_0(block: &[u8], codes: &mut [u8], factors: &mut [[u8; 2]]) {
    factors[0].copy_from_slice(&block[..2]);
    neighbouring(&block[2..], codes);
}

/// The Q4_1 block `block` as 16 bytes of neighbouring nibbles, its gain and
/// its minimum, each in bf16.
pub fn q4_1(block: &[u8], codes: &mut [u8], factors: &mut [[u8; 2]]) {
    for (factor, stored) in factors.iter_mut().zip(block.as_chunks::<2>().0) {
        let held = half::f16::from_le_bytes(*stored);
        *factor = half::bf16::from_f32(held.to_f32()).to_le_bytes();
    }
    neighbouring(&block[4..], codes);
}

/// The Q4_K block `block` as its eight groups' codes, neighbouring nibbles,
/// their scales, then their minimums, each in bf16.
pub fn q4_k(block: &[u8], codes: &mut [u8], factors: &mut [[u8; 2]]) {
    let unit = |at: usize| half::f16::from_le_bytes([block[at], block[at + 1]]).to_f32();
    let multiples: &[u8; 12] = block[4..16].try_into().expect("twelve bytes of multiples");
    let (scales, minimums) = factors.split_at_mut(8);
    for (group, (scale, minimum)) in scales.iter_mut().zip(minimums).enumerate() {
        let (up, down) = crate::executor::walk::gguf_k_scale_min(group, multiples);
        let bf16 = |v: f32| half::bf16::from_f32(v).to_le_bytes();
        *scale = bf16(unit(0) * f32::from(up));
        *minimum = bf16(-(unit(2) * f32::from(down)));
    }
    let nibble = |j: usize| {
        let byte = block[16 + j / 64 * GROUP + j % GROUP];
        if j % 64 < GROUP {
            byte & 0xF
        } else {
            byte >> 4
        }
    };
    for (i, code) in codes.iter_mut().enumerate() {
        *code = nibble(2 * i) | (nibble(2 * i + 1) << 4);
    }
}

/// A block's nibbles, weight `j < 16` the low one of byte `j` and `j + 16`
/// its high one, laid two neighbours a byte.
fn neighbouring(nibbles: &[u8], codes: &mut [u8]) {
    let nibble = |j: usize| {
        let byte = nibbles[j % 16];
        if j < 16 { byte & 0xF } else { byte >> 4 }
    };
    for (i, code) in codes.iter_mut().enumerate() {
        *code = nibble(2 * i) | (nibble(2 * i + 1) << 4);
    }
}

/// The Q8_0 block `block` as 32 offset-binary codes and its gain.
pub fn q8_0(block: &[u8], codes: &mut [u8], factors: &mut [[u8; 2]]) {
    factors[0].copy_from_slice(&block[..2]);
    for (code, &q) in codes.iter_mut().zip(&block[2..]) {
        *code = q ^ 0x80;
    }
}

#[cfg(test)]
mod tests {
    use super::{GROUP, Q4_0_BYTES, Q8_0_BYTES, q4_0, q8_0};

    /// Each weight's code as GGUF reads it: `q − 8` of a Q4_0 nibble.
    fn q4_0_weights(block: &[u8]) -> Vec<i32> {
        (0..GROUP)
            .map(|j| {
                let byte = block[2 + j % 16];
                i32::from(if j < 16 { byte & 0xF } else { byte >> 4 }) - 8
            })
            .collect()
    }

    #[test]
    fn a_q4_0_block_lands_each_weight_s_code_beside_its_neighbour() {
        for seed in 0..=255u8 {
            let block: Vec<u8> = (0..Q4_0_BYTES)
                .map(|i| {
                    seed.wrapping_mul(31)
                        .wrapping_add((i as u8).wrapping_mul(97))
                })
                .collect();
            let (mut codes, mut gain) = ([0u8; GROUP / 2], [[0u8; 2]]);
            q4_0(&block, &mut codes, &mut gain);
            let landed: Vec<i32> = codes
                .iter()
                .flat_map(|&c| [i32::from(c & 0xF) - 8, i32::from(c >> 4) - 8])
                .collect();
            assert_eq!(landed, q4_0_weights(&block), "block {block:02x?}");
            assert_eq!(gain[0], block[..2]);
        }
    }

    #[test]
    fn a_q8_0_block_lands_each_code_128_up() {
        for seed in 0..=255u8 {
            let block: Vec<u8> = (0..Q8_0_BYTES)
                .map(|i| seed.wrapping_add((i as u8).wrapping_mul(37)))
                .collect();
            let (mut codes, mut gain) = ([0u8; GROUP], [[0u8; 2]]);
            q8_0(&block, &mut codes, &mut gain);
            for (j, &c) in codes.iter().enumerate() {
                assert_eq!(i32::from(c) - 128, i32::from(block[2 + j] as i8));
            }
            assert_eq!(gain[0], block[..2]);
        }
    }
}
