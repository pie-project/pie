//! GGUF's Q4_0 and Q8_0 blocks landed as the offset-binary codes and f16
//! gains they are (`Int4B8`, `Int8B128`), every weight kept.
//!
//! A Q4_0 block is its f16 gain `d`, then 16 bytes: element `j < 16` the low
//! nibble of byte `j`, element `j + 16` its high nibble, `w = d·(q − 8)`.
//! Int4B8 holds two neighbours a byte, the first in the low nibble, under the
//! same `− 8`. A Q8_0 block is `d`, then 32 two's-complement bytes,
//! `w = d·q`; Int8B128 holds each as `q + 128`.

/// Weights a block holds.
pub const GROUP: usize = 32;

/// A Q4_0 block's bytes: its gain, then 16 bytes of nibbles.
pub const Q4_0_BYTES: usize = 2 + GROUP / 2;

/// A Q8_0 block's bytes: its gain, then 32 codes.
pub const Q8_0_BYTES: usize = 2 + GROUP;

/// The Q4_0 block `block` as 16 bytes of neighbouring nibbles and its gain.
pub fn q4_0(block: &[u8], codes: &mut [u8], gain: &mut [u8; 2]) {
    gain.copy_from_slice(&block[..2]);
    let nibble = |j: usize| {
        let byte = block[2 + j % 16];
        if j < 16 { byte & 0xF } else { byte >> 4 }
    };
    for (i, code) in codes.iter_mut().enumerate() {
        *code = nibble(2 * i) | (nibble(2 * i + 1) << 4);
    }
}

/// The Q8_0 block `block` as 32 offset-binary codes and its gain.
pub fn q8_0(block: &[u8], codes: &mut [u8], gain: &mut [u8; 2]) {
    gain.copy_from_slice(&block[..2]);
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
            let (mut codes, mut gain) = ([0u8; GROUP / 2], [0u8; 2]);
            q4_0(&block, &mut codes, &mut gain);
            let landed: Vec<i32> = codes
                .iter()
                .flat_map(|&c| [i32::from(c & 0xF) - 8, i32::from(c >> 4) - 8])
                .collect();
            assert_eq!(landed, q4_0_weights(&block), "block {block:02x?}");
            assert_eq!(gain, block[..2]);
        }
    }

    #[test]
    fn a_q8_0_block_lands_each_code_128_up() {
        for seed in 0..=255u8 {
            let block: Vec<u8> = (0..Q8_0_BYTES)
                .map(|i| seed.wrapping_add((i as u8).wrapping_mul(37)))
                .collect();
            let (mut codes, mut gain) = ([0u8; GROUP], [0u8; 2]);
            q8_0(&block, &mut codes, &mut gain);
            for (j, &c) in codes.iter().enumerate() {
                assert_eq!(i32::from(c) - 128, i32::from(block[2 + j] as i8));
            }
            assert_eq!(gain, block[..2]);
        }
    }
}
