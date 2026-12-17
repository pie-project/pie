//! Host (CPU) codec for ggml's TQ1_0 ternary block (ggml type 34,
//! `QuantScheme::GgufTq1_0`), and its exact transcode into the PTQ1_0 block
//! Metal serves (`codec::ptq1_0`).
//!
//! A TQ1_0 block is 54 bytes for 256 weights (1.6875 bpw): `qs[48]` (5 base-3
//! trits per byte) + `qh[4]` (4 trits per byte) + an fp16 scale `d` at the end.
//! A weight is `(trit - 1) * d`, trit in {0, 1, 2} -> {-1, 0, +1}. The bytes
//! stage the elements as ggml's `dequantize_row_tq1_0` reads them: a 32-byte
//! chunk (elements 0..159, trit `n` of byte `m` is element `n * 32 + m`), a
//! 16-byte chunk (160..239), then `qh` (240..255, trit `n` of byte `j` is
//! element `240 + n * 4 + j`).
//!
//! PTQ1_0 packs trits with the same arithmetic, 128 to a block under one fp16
//! scale. Both halves of a TQ1_0 block share its scale, so each half lands as a
//! PTQ1_0 block holding that scale and the same trits: the weights are the same
//! numbers, only their bytes move.

use super::ptq1_0;

/// Weights per block.
pub const QK_TQ1_0: usize = 256;
/// Bytes per block: `qs[48]` + `qh[4]` + fp16 `d` = 54.
pub const BLOCK_BYTES: usize = 54;

const QS_LEN: usize = 48;
const QH_LEN: usize = 4;
/// The `qs` chunk widths, in the order ggml walks them.
const STAGES: [usize; 2] = [32, 16];
const POW3: [u16; 5] = [1, 3, 9, 27, 81];

/// Trit `n` of a packed byte: `q = (byte * 3^n) mod 256; (q * 3) >> 8`, 0..=2.
#[inline]
fn trit(byte: u8, n: usize) -> u8 {
    let q = u16::from(byte).wrapping_mul(POW3[n]) & 0xff;
    ((q * 3) >> 8) as u8
}

/// The 256 trits of a TQ1_0 block in natural element order, and its scale bits.
fn trits(block: &[u8]) -> ([u8; QK_TQ1_0], [u8; 2]) {
    assert_eq!(block.len(), BLOCK_BYTES, "a TQ1_0 block is 54 bytes");
    let qs = &block[..QS_LEN];
    let qh = &block[QS_LEN..QS_LEN + QH_LEN];
    let mut out = [0u8; QK_TQ1_0];
    let mut idx = 0usize;
    let mut j = 0usize;
    for &c in &STAGES {
        for n in 0..5 {
            for m in 0..c {
                out[idx] = trit(qs[j + m], n);
                idx += 1;
            }
        }
        j += c;
    }
    debug_assert_eq!(j, QS_LEN);
    for n in 0..4 {
        for &byte in qh {
            out[idx] = trit(byte, n);
            idx += 1;
        }
    }
    debug_assert_eq!(idx, QK_TQ1_0);
    (out, [block[52], block[53]])
}

/// Decode one 54-byte TQ1_0 block into its 256 f32 weights in natural order,
/// as ggml's `dequantize_row_tq1_0` does.
pub fn decode_block_into(block: &[u8], values: &mut [f32]) {
    assert_eq!(values.len(), QK_TQ1_0, "a TQ1_0 block holds 256 weights");
    let (t, d) = trits(block);
    let d = half::f16::from_bits(u16::from_le_bytes(d)).to_f32();
    for (value, t) in values.iter_mut().zip(t) {
        *value = f32::from(i16::from(t) - 1) * d;
    }
}

/// Five trits, the first the most significant, as the byte ggml's packers
/// write: `ceil(q * 256 / 243)`, whose leading base-3 digits read back as them.
fn packed(trits: impl Iterator<Item = u8>) -> u8 {
    let q = trits.fold(0u16, |q, t| q * 3 + u16::from(t));
    debug_assert!(q < 243);
    ((q * 256).div_ceil(243)) as u8
}

/// One PTQ1_0 block of `t` (128 trits, natural order) under the scale bits `d`.
pub fn ptq1_0_block(t: &[u8], d: [u8; 2]) -> [u8; ptq1_0::BLOCK_BYTES] {
    assert_eq!(
        t.len(),
        ptq1_0::QK_PTQ1_0,
        "a PTQ1_0 block holds 128 weights"
    );
    let mut out = [0u8; ptq1_0::BLOCK_BYTES];
    // `qs[0..16]`: elements 0..79, trit `n` of byte `m` is element `n * 16 + m`;
    // `qs[16..24]`: elements 80..119, trit `n` of byte `m` is `80 + n * 8 + m`.
    let mut at = 0usize;
    let mut byte = 0usize;
    for c in [16usize, 8] {
        for m in 0..c {
            out[byte + m] = packed((0..5).map(|n| t[at + n * c + m]));
        }
        at += 5 * c;
        byte += c;
    }
    // `qh[0..2]`: elements 120..127, trit `n` of byte `j` is `120 + n * 2 + j`,
    // four trits shifted up one place so the first is the most significant.
    for j in 0..2 {
        out[24 + j] = packed((0..4).map(|n| t[at + n * 2 + j]).chain([0]));
    }
    out[26..28].copy_from_slice(&d);
    out
}

/// One TQ1_0 block as the two PTQ1_0 blocks of its halves, the same weights.
pub fn transcode_to_ptq1_0(block: &[u8], out: &mut [u8]) {
    assert_eq!(
        out.len(),
        2 * ptq1_0::BLOCK_BYTES,
        "a TQ1_0 block lands as two PTQ1_0 blocks"
    );
    let (t, d) = trits(block);
    let (first, second) = out.split_at_mut(ptq1_0::BLOCK_BYTES);
    first.copy_from_slice(&ptq1_0_block(&t[..ptq1_0::QK_PTQ1_0], d));
    second.copy_from_slice(&ptq1_0_block(&t[ptq1_0::QK_PTQ1_0..], d));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A TQ1_0 block of `t` under `d`, packed as ggml's `quantize_row_tq1_0_ref`.
    fn tq1_0_block(t: &[u8; QK_TQ1_0], d: f32) -> [u8; BLOCK_BYTES] {
        let mut out = [0u8; BLOCK_BYTES];
        for m in 0..32 {
            out[m] = packed((0..5).map(|n| t[n * 32 + m]));
        }
        for m in 0..16 {
            out[32 + m] = packed((0..5).map(|n| t[160 + n * 16 + m]));
        }
        for j in 0..4 {
            out[48 + j] = packed((0..4).map(|n| t[240 + n * 4 + j]).chain([0]));
        }
        out[52..54].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        out
    }

    /// A deterministic spread of trits: no RNG crate, the same every run.
    fn sample(seed: u32) -> [u8; QK_TQ1_0] {
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let mut t = [0u8; QK_TQ1_0];
        for v in &mut t {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            *v = (x % 3) as u8;
        }
        t
    }

    #[test]
    fn a_block_decodes_to_the_trits_it_was_packed_from() {
        for seed in 0..64 {
            let t = sample(seed);
            let d = 0.013_671_875 * (1.0 + seed as f32);
            let block = tq1_0_block(&t, d);
            let mut got = [0f32; QK_TQ1_0];
            decode_block_into(&block, &mut got);
            let d = half::f16::from_f32(d).to_f32();
            for (i, (g, t)) in got.iter().zip(t).enumerate() {
                assert_eq!(
                    *g,
                    f32::from(i16::from(t) - 1) * d,
                    "seed {seed} element {i}"
                );
            }
        }
    }

    /// Element `r` lies where ggml's CUDA reader looks for it: `r < 160` in
    /// `qs[r % 32]`, trit `r / 32`; `r < 240` in `qs[32 + (r - 160) % 16]`, trit
    /// `(r - 160) / 16`; else `qh[(r - 240) % 4]`, trit `(r - 240) / 4`.
    #[test]
    fn each_element_lies_in_the_byte_and_trit_ggml_reads() {
        let t = sample(7);
        let block = tq1_0_block(&t, 1.0);
        for (r, &want) in t.iter().enumerate() {
            let (byte, n) = if r < 160 {
                (r % 32, r / 32)
            } else if r < 240 {
                (32 + (r - 160) % 16, (r - 160) / 16)
            } else {
                (48 + (r - 240) % 4, (r - 240) / 4)
            };
            assert_eq!(trit(block[byte], n), want, "element {r}");
        }
    }

    #[test]
    fn the_transcode_keeps_every_weight() {
        for seed in 0..256 {
            let t = sample(seed);
            let d = if seed % 5 == 0 {
                -0.5
            } else {
                0.001 * (seed + 1) as f32
            };
            let block = tq1_0_block(&t, d);
            let mut want = [0f32; QK_TQ1_0];
            decode_block_into(&block, &mut want);
            let mut two = [0u8; 2 * ptq1_0::BLOCK_BYTES];
            transcode_to_ptq1_0(&block, &mut two);
            let (a, b) = two.split_at(ptq1_0::BLOCK_BYTES);
            let got: Vec<f32> = ptq1_0::decode_block(a)
                .into_iter()
                .chain(ptq1_0::decode_block(b))
                .collect();
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "seed {seed} element {i}");
            }
        }
    }

    /// Any byte, not only one ggml's packer wrote, reads back as the same trits.
    #[test]
    fn every_byte_value_transcodes_to_the_same_weights() {
        for fill in 0..=255u8 {
            let mut block = [fill; BLOCK_BYTES];
            block[52..54].copy_from_slice(&half::f16::from_f32(0.25).to_bits().to_le_bytes());
            let mut want = [0f32; QK_TQ1_0];
            decode_block_into(&block, &mut want);
            let mut two = [0u8; 2 * ptq1_0::BLOCK_BYTES];
            transcode_to_ptq1_0(&block, &mut two);
            let (a, b) = two.split_at(ptq1_0::BLOCK_BYTES);
            let got: Vec<f32> = ptq1_0::decode_block(a)
                .into_iter()
                .chain(ptq1_0::decode_block(b))
                .collect();
            assert_eq!(got, want.to_vec(), "byte {fill:#04x}");
        }
    }
}
