#![cfg(target_vendor = "apple")]

//! A projection whose weight a release stores in block codes (FP8 under each
//! block it scales, MXFP8, NVFP4, MXFP4) answers its rows with the weight's
//! decoded values: on the vector kernel, the tensor-op tile, and the
//! simdgroup tile past whole tiles, whose rows and columns end part way
//! through a tile and a block.

use crate::common::{bf16, bf16_round, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::qmm::block::{Kernel, fire_kernel};
use backend_metal::kernels_metal::{Bank, BankFormat, Tensor};
use checkpoint::codec::fp8::fp8_e4m3_to_f32;
use checkpoint::codec::mxfp8::e8m0_scale;
use poem_ir::Dtype;

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// A format, the rows and columns one scale covers, and the scale's dtype.
const FORMATS: [(BankFormat, u32, u32, Dtype); 7] = [
    (BankFormat::Mxfp4, 1, 32, Dtype::E8m0),
    (BankFormat::Nvfp4, 1, 16, Dtype::E4m3),
    (BankFormat::Mxfp8, 1, 32, Dtype::E8m0),
    (BankFormat::TileFp8, 128, 128, Dtype::F32),
    (BankFormat::RowFp8, 1, 128, Dtype::F32),
    (BankFormat::Fp8b128, 128, 128, Dtype::E8m0),
    (BankFormat::Fp8b32, 32, 32, Dtype::E8m0),
];

#[test]
fn a_weight_in_block_codes_multiplies_as_stored() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let upload = |bytes: Vec<u8>| {
        let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
        buffer.write(0, &bytes).expect("upload");
        buffer
    };
    let mut cases = vec![
        (Kernel::Vector, 3u32, 130u32, 352u32),
        (Kernel::Simdgroup, 70, 130, 352),
    ];
    if device.family() >= 10 {
        cases.push((Kernel::Nax, 70, 192, 320));
    }
    for (format, block_rows, block_columns, scale) in FORMATS {
        for &(kernel, m, n, k) in &cases {
            let packed = matches!(format, BankFormat::Mxfp4 | BankFormat::Nvfp4);
            // (e4m3's all-ones codes are NaN)
            let code = |at: u32| {
                let code = noise(u64::from(at));
                if !packed && code & 0x7f == 0x7f {
                    code ^ 1
                } else {
                    code
                }
            };
            let across = k.div_ceil(block_columns);
            let scales = n.div_ceil(block_rows) * across;
            let exponent = |at: u32| 118 + noise(u64::from(at) ^ 0x55) % 5;
            let factor = |at: u32| 0.003 * (1.0 + f32::from(exponent(at)) / 7.0);
            let gain = |row: u32| 0.001 * (1.0 + (row % 9) as f32);
            let weight = |row: u32, col: u32| {
                let at = row / block_rows * across + col / block_columns;
                let scale = match (format, scale) {
                    (BankFormat::Nvfp4, _) => fp8_e4m3_to_f32(exponent(at) % 0x60) * gain(row),
                    (_, Dtype::F32) => factor(at),
                    _ => e8m0_scale(exponent(at)),
                };
                let at = row * k + col;
                scale
                    * if packed {
                        let nibble = (code(at / 2) >> (4 * (at % 2))) & 15;
                        let size = E2M1[usize::from(nibble & 7)];
                        if nibble & 8 == 0 { size } else { -size }
                    } else {
                        fp8_e4m3_to_f32(code(at))
                    }
            };
            let activation = |row: u32, at: u32| {
                (f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) / 64.0
            };
            let bytes = n * k / if packed { 2 } else { 1 };
            let planes = [
                upload((0..bytes).map(code).collect()),
                upload(match (format, scale) {
                    (_, Dtype::F32) => (0..scales)
                        .flat_map(|at| factor(at).to_le_bytes())
                        .collect(),
                    (BankFormat::Nvfp4, _) => (0..scales).map(|at| exponent(at) % 0x60).collect(),
                    _ => (0..scales).map(exponent).collect(),
                }),
                upload((0..n).flat_map(|row| gain(row).to_le_bytes()).collect()),
                upload(
                    (0..m * k)
                        .flat_map(|at| bf16(activation(at / k, at % k)))
                        .collect(),
                ),
                Buffer::zeroed(&device, u64::from(m * n * 2)).expect("the answer"),
            ];
            let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
                let buffer = &planes[plane];
                let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
                Tensor::new(handle, rows, width, dtype)
            };
            let codes = match format {
                BankFormat::Mxfp4 => Dtype::Mxfp4,
                BankFormat::Nvfp4 => Dtype::Nvfp4,
                _ => Dtype::E4m3,
            };
            let bank = Bank {
                codes: at(0, n, k, codes),
                mpp_codes: None,
                scales: at(1, n.div_ceil(block_rows), across, scale),
                biases: None,
                gains: (format == BankFormat::Nvfp4).then(|| at(2, n, 1, Dtype::F32)),
                group: block_columns,
                bits: if packed { 4 } else { 8 },
                ld: k,
            };
            assert_eq!(bank.format(), Some(format));
            let (x, y) = (at(3, m, k, Dtype::Bf16), at(4, m, n, Dtype::Bf16));
            let frame = device.frame().expect("frame");
            let sink = Sink::new(&device, &frame, &pipelines, &handles);
            fire_kernel(&sink, kernel, "linear.matmul", (x, bank, y), (m, n, k)).expect("fires");
            frame.commit().expect("commit");
            let got = handles.read(y.buf, u64::from(m * n * 2)).expect("read");
            for (row, col) in (0..m).flat_map(|row| (0..n).map(move |col| (row, col))) {
                let (mut want, mut size) = (0.0f64, 0.0f64);
                for at in 0..k {
                    let input = bf16(activation(row, at));
                    let input = f32::from_le_bytes([0, 0, input[0], input[1]]);
                    let weight = weight(col, at);
                    // The tiles round a decoded weight once.
                    let weight = match kernel {
                        Kernel::Vector => weight,
                        _ => bf16_round(weight),
                    };
                    let product = f64::from(weight) * f64::from(input);
                    want += product;
                    size += product.abs();
                }
                let o = ((row * n + col) * 2) as usize;
                let have = f64::from(f32::from_le_bytes([0, 0, got[o], got[o + 1]]));
                assert!(
                    (have - want).abs() <= 0.005 * want.abs() + 1e-5 * size,
                    "{format:?} on {kernel:?}, row {row}, column {col}: {have}, not {want}"
                );
            }
        }
    }
}
