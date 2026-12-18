//! A split-plane bank decoded to a dense bf16 plane (MLA's absorbed `kv_b`,
//! kernels-cuda `decoded_plane`) against a host reference.

use backend_xla::bench::{Bench, assert_close, round_bf16};
use backend_xla::handle::{Bank, Tensor};
use dtype::Dtype;

fn hash(i: usize, seed: u32) -> u32 {
    (i as u32)
        .wrapping_mul(2_654_435_761)
        .wrapping_add(seed.wrapping_mul(40503))
        .rotate_left(13)
        .wrapping_mul(2_246_822_519)
        .rotate_left(5)
}

fn data(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| round_bf16(((hash(i, seed) >> 8) % 2000) as f32 / 1000.0 - 1.0))
        .collect()
}

/// Codes `[n, k]` packed LSB-first, `bits` each, into bytes `[n, k·bits/8]`.
fn pack(codes: &[u32], bits: u32) -> Vec<u8> {
    let per = (8 / bits) as usize;
    codes
        .chunks(per)
        .map(|c| {
            c.iter()
                .enumerate()
                .fold(0u8, |acc, (i, &v)| acc | ((v as u8) << (i as u32 * bits)))
        })
        .collect()
}

fn retype(t: Tensor, rows: u32, width: u32, dtype: Dtype) -> Tensor {
    Tensor::new(t.buf, rows, width, dtype)
}

#[test]
fn a_bank_decodes_to_the_plane_its_codes_and_factors_state() {
    let (n, k) = (24usize, 256usize);
    let mut b = Bench::new();
    let mut cases: Vec<(Bank, Tensor, Vec<f32>, String)> = Vec::new();
    for (at, &(group, bits, dtype)) in [
        (64u32, 4u32, Dtype::U4g64),
        (32, 4, Dtype::U4g32),
        (32, 2, Dtype::U2g32),
        (128, 2, Dtype::U2g128),
        (64, 8, Dtype::U8g64),
    ]
    .iter()
    .enumerate()
    {
        let seed = 10 + at as u32 * 5;
        let groups = k / group as usize;
        let codes: Vec<u32> = (0..n * k)
            .map(|i| hash(i, seed) >> 7 & ((1 << bits) - 1))
            .collect();
        let scales: Vec<f32> = data(n * groups, seed + 1)
            .iter()
            .map(|v| round_bf16((v.abs() + 0.1) / (1 << bits) as f32))
            .collect();
        let biases: Vec<f32> = data(n * groups, seed + 2)
            .iter()
            .map(|v| round_bf16(v * 0.3))
            .collect();
        let want: Vec<f32> = (0..n * k)
            .map(|i| {
                let g = (i / k) * groups + (i % k) / group as usize;
                round_bf16(scales[g] * codes[i] as f32 + biases[g])
            })
            .collect();
        let bytes = b.u8(n as u32, (k as u32) * bits / 8, &pack(&codes, bits));
        // Both code views: the bank's packed dtype and the raw bytes.
        let codes_t = if at % 2 == 0 {
            retype(bytes, n as u32, k as u32, dtype)
        } else {
            bytes
        };
        let bank = Bank {
            codes: codes_t,
            scales: b.bf16(n as u32, groups as u32, &scales),
            biases: Some(b.bf16(n as u32, groups as u32, &biases)),
            group,
            bits,
        };
        let out = b.zeros(Dtype::Bf16, n as u32, k as u32);
        cases.push((bank, out, want, format!("affine g{group} b{bits}")));
    }
    // mxfp4: symmetric, e8m0 scales per 32 codes.
    let lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let codes: Vec<u32> = (0..n * k).map(|i| hash(i, 90) >> 9 & 15).collect();
    let exps: Vec<u8> = (0..n * k / 32)
        .map(|i| 122 + (hash(i, 91) % 8) as u8)
        .collect();
    let want: Vec<f32> = (0..n * k)
        .map(|i| {
            let c = codes[i];
            let v = lut[(c & 7) as usize] * if c & 8 != 0 { -1.0 } else { 1.0 };
            round_bf16(v * 2f32.powi(i32::from(exps[(i / k) * (k / 32) + (i % k) / 32]) - 127))
        })
        .collect();
    let mc = b.u8(n as u32, (k / 2) as u32, &pack(&codes, 4));
    let ms = b.u8(n as u32, (k / 32) as u32, &exps);
    let bank = Bank {
        codes: retype(mc, n as u32, k as u32, Dtype::Mxfp4),
        scales: retype(ms, n as u32, (k / 32) as u32, Dtype::E8m0),
        biases: None,
        group: 32,
        bits: 4,
    };
    let out = b.zeros(Dtype::Bf16, n as u32, k as u32);
    cases.push((bank, out, want, "mxfp4".into()));

    let ran = b
        .run(|ctx| {
            for (bank, out, _, _) in &cases {
                backend_xla::lower::linear::decoded_plane(ctx, "attn.mla_absorb_q", *bank, *out)?;
            }
            Ok(())
        })
        .unwrap();
    if !ran {
        return;
    }
    for (_, out, want, label) in &cases {
        eprintln!("{label}");
        assert_close(&b.read_f32(*out), want, 0.0, 0.0);
    }
}
