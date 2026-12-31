//! One Q2_K and one Q3_K block of fixed bytes, read at weights worked out by
//! hand from ggml's `block_q2_K` and `block_q3_K`.

use checkpoint::executor::walk::decode_gguf_block_into;
use checkpoint::types::QuantScheme;

const AT: [usize; 8] = [0, 17, 33, 70, 100, 129, 200, 255];

fn read(scheme: QuantScheme, block: &[u8]) -> [f32; 8] {
    let mut held = [0.0; 256];
    decode_gguf_block_into(scheme, block, &mut held);
    AT.map(|at| held[at])
}

#[test]
fn a_k_quant_block_holds_what_its_description_says() {
    let codes = || (0..64u8).map(|i| 0xE4 ^ i);
    // a scale and a minimum a 16, the codes, 0.5 and 0.25 in f16
    let scales = (0..16u8).map(|s| s | (15 - s) << 4);
    let q2: Vec<u8> = scales.chain(codes()).chain([0, 0x38, 0, 0x34]).collect();
    let want = [-3.75, -3.0, -2.25, 1.25, 6.75, 2.25, -0.75, 22.5];
    assert_eq!(read(QuantScheme::GgufQ2K, &q2), want);
    // the codes' high bits, their low two, six-bit scales, 0.5 in f16
    let low = (0..8u8).map(|s| s | (15 - s) << 4);
    let scales = low.chain((0..4).map(|s| 0xE4 ^ s));
    let q3 = (0..32u8).map(|i| 0xA5 + i).chain(codes()).chain(scales);
    let q3: Vec<u8> = q3.chain([0, 0x38]).collect();
    let want = [0.0, 22.5, 1.0, 12.0, -15.0, -22.5, -54.0, 36.0];
    assert_eq!(read(QuantScheme::GgufQ3K, &q3), want);
}
