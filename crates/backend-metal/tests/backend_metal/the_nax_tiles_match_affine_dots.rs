#![cfg(target_vendor = "apple")]

use crate::common::{bf16, bf16_bytes, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::qmm;
use backend_metal::kernels_metal::{Bank, Tensor};
use poem_ir::Dtype;

/// The device, where it is an Apple10 GPU: the tile feeds its tensor ops in
/// that family's register layout and runs nowhere else.
fn apple10() -> Option<Context> {
    let device = Context::bind().ok()?;
    if device.family() < 10 {
        return None;
    }
    Some(device)
}

#[test]
fn every_nax_tile_answers_an_affine_reference() {
    let _device = crate::device_alone();
    let Some(device) = apple10() else {
        return;
    };
    let tuning = backend_metal::chip::tuning("[kernel]\nqmm = [\"nax\", \"qmv\"]", false);
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // (contraction, columns): one step and one tile, then many of each.
    let cases = [(64u32, 64u32), (128, 192), (1024, 320), (5120, 1280)];
    for exact in [true, false] {
        for &(k, n) in &cases {
            let groups = k / 64;
            let codes: Vec<u8> = (0..u64::from(k) * u64::from(n) / 2).map(noise).collect();
            let stored = |value: f32| f32::from_bits(value.to_bits() & 0xffff0000);
            let scale = |at: u32| {
                if exact {
                    ((at % 7) + 1) as f32 / 128.0
                } else {
                    stored(0.0031 + f32::from(noise(u64::from(at))) * 0.000173)
                }
            };
            let bias = |at: u32| {
                if exact {
                    ((at % 9) as i32 - 4) as f32 / 64.0
                } else {
                    stored((f32::from(noise(u64::from(at) ^ 0x5678)) - 127.0) * 0.00157)
                }
            };
            let activation = |row: u32, at: u32| {
                if exact {
                    (((row * 17 + at * 3) % 29) as i32 - 14) as f32 / 16.0
                } else {
                    stored((f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) * 0.0197)
                }
            };
            let scales: Vec<u8> = (0..n * groups).flat_map(|at| bf16(scale(at))).collect();
            let biases: Vec<u8> = (0..n * groups).flat_map(|at| bf16(bias(at))).collect();
            let upload = |bytes: &[u8]| {
                let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
                buffer.write(0, bytes).expect("upload");
                buffer
            };
            let codes_b = upload(&codes);
            let scales_b = upload(&scales);
            let biases_b = upload(&biases);
            let bind = |b: &Buffer| handles.bind(b, 0, b.bytes()).expect("bind");
            let bank = Bank {
                mpp_codes: None,
                gains: None,
                codes: Tensor::new(bind(&codes_b), n, k, Dtype::U4g64),
                scales: Tensor::new(bind(&scales_b), n, groups, Dtype::Bf16),
                biases: Some(Tensor::new(bind(&biases_b), n, groups, Dtype::Bf16)),
                group: 64,
                bits: 4,
                ld: k,
            };
            // Whole 64-row tiles take the aligned entry; the rest clamp
            // their reads and land only their own rows.
            for m in [1u32, 37, 64, 130] {
                let cap = m;
                let inputs: Vec<u8> = (0..cap)
                    .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
                    .collect();
                let act_b = upload(&inputs);
                let output_bytes = u64::from(m) * u64::from(n) * 2;
                let out_b = upload(&vec![0xa5; output_bytes as usize + 64]);
                let (ha, ho) = (bind(&act_b), bind(&out_b));
                let precast = |_rows, _width| None;
                let partial_bytes = u64::from(cap) * 8 * u64::from(n) * 4;
                let partial_buffer = upload(&vec![0xa5; partial_bytes as usize + 64]);
                let ph = bind(&partial_buffer);
                let partials = |rows, width| {
                    (rows <= cap * 8 && width == n)
                        .then(|| Tensor::new(ph, rows, width, Dtype::F32))
                };
                let frame = device.frame().expect("frame");
                let sink = Sink::new(&device, &frame, &pipelines, &handles);
                qmm::matmul(
                    &sink,
                    &tuning,
                    Tensor::new(ha, m, k, Dtype::Bf16),
                    bank,
                    Tensor::new(ho, m, n, Dtype::Bf16),
                    qmm::Scratch {
                        precast: &precast,
                        partials: &partials,
                        table: None,
                    },
                    cap,
                )
                .expect("nax");
                frame.commit().expect("commit");
                let got = handles.read(ho, output_bytes + 64).expect("read");
                assert!(
                    got[output_bytes as usize..].iter().all(|&b| b == 0xa5),
                    "write beyond output at M={m}, K={k}, N={n}"
                );
                for row in 0..m {
                    for col in (0..n).step_by(if n > 1024 { (n / 64) as usize } else { 1 }) {
                        let mut want = 0.0f64;
                        let mut absolute_sum = 0.0f64;
                        for at in 0..k {
                            let code_at = col * k + at;
                            let q = (codes[(code_at / 2) as usize] >> ((code_at % 2) * 4)) & 15;
                            let factor = col * groups + at / 64;
                            // The tile multiplies the weight as the bfloat its
                            // decode rounds it to, as MLX's staged tile does.
                            let weight = f32::from(q).mul_add(scale(factor), bias(factor));
                            let product = f64::from(activation(row, at))
                                * f64::from(f32::from_bits(
                                    u32::from(u16::from_le_bytes(
                                        bf16_bytes(&[weight])[..].try_into().expect("two bytes"),
                                    )) << 16,
                                ));
                            want += product;
                            absolute_sum += product.abs();
                        }
                        let bits = (want as f32).to_bits();
                        let rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                        let offset = ((row * n + col) * 2) as usize;
                        let actual = u16::from_le_bytes([got[offset], got[offset + 1]]);
                        let actual_f32 = f32::from_bits(u32::from(actual) << 16);
                        if exact {
                            assert_eq!(
                                actual, rounded,
                                "M={m} K={k} N={n} row={row} col={col}: {actual_f32} vs {want}"
                            );
                        } else {
                            let allowance = 0.00002 + 0.001 * absolute_sum / f64::from(k).sqrt();
                            assert!(
                                (f64::from(actual_f32) - want).abs()
                                    <= 0.004 * want.abs() + allowance,
                                "random M={m} K={k} N={n} row={row} col={col}: {actual_f32} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}
