#![cfg(target_vendor = "apple")]

//! Inkling-2-Mini's routed experts as released: NVFP4 (e2m1 codes, an e4m3
//! scale a 16-code block, an f32 tensor scale a row) and MXFP8 (e4m3 codes,
//! an e8m0 exponent a 32-code block), read in place. Every routed row, by
//! each kernel that reads them (the per-route matvec a decode takes, the MPP
//! and the simdgroup tensor-op kernels a prompt takes), answers its expert's
//! dots over the weights the host's decoders land: scales across e4m3's range
//! (its subnormals and its largest, 448) and e8m0's (its least, 2^-127),
//! partial row tiles and column slices, and the spec's NaNs (an e4m3 scale or
//! code `S.1111.111`, the e8m0 exponent `0xFF`) poisoning their rows alone.

use crate::common::{bf16, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch};
use backend_metal::kernels_metal::{Bank, Tensor};
use checkpoint::codec::{mxfp8, nvfp4};
use poem_ir::Dtype;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Nvfp4,
    Mxfp8,
}

#[derive(Clone, Copy, Debug)]
enum Path {
    /// `matmul_select_quant`: one matvec a route.
    Matvec,
    /// `matmul_select_batched` on the MPP kernel.
    Mpp,
    /// `matmul_select_batched` on the simdgroup tensor-op kernel.
    Nax,
}

/// The bank column whose second block's scale is NaN, and the one holding a
/// NaN code (MXFP8 only: e2m1 holds none).
const NAN_SCALE_COLUMN: u32 = 5;
const NAN_CODE_COLUMN: u32 = 9;

struct Expert {
    codes: Vec<u8>,
    scales: Vec<u8>,
    gains: Vec<f32>,
    /// The host decoder's weights, `columns · k`.
    weights: Vec<f32>,
}

fn experts(format: Format, columns: u32, k: u32) -> Expert {
    let (columns, k) = (columns as usize, k as usize);
    match format {
        Format::Nvfp4 => {
            let blocks = k / nvfp4::GROUP;
            let codes: Vec<u8> = (0..columns * k / 2).map(|at| noise(at as u64)).collect();
            // Scales across e4m3: its subnormals (0x01..0x07), its least normal (0x08), 1.0
            // (0x38), its largest (0x7e) and noise between.
            const EDGES: [u8; 6] = [0x01, 0x05, 0x08, 0x38, 0x7e, 0x07];
            let scales: Vec<u8> = (0..columns * blocks)
                .map(|at| {
                    if at % 7 == 3 {
                        EDGES[(at / 7) % EDGES.len()]
                    } else if at == NAN_SCALE_COLUMN as usize * blocks + 1 {
                        0x7f
                    } else {
                        // A positive normal or subnormal, never the NaN 0x7f.
                        noise(at as u64 ^ 0x3c) % 0x7f
                    }
                })
                .collect();
            let gains: Vec<f32> = (0..columns)
                .map(|row| {
                    2f32.powi(-((row % 9) as i32))
                        * (1.0 + f32::from(noise(row as u64 ^ 0x91)) / 256.0)
                })
                .collect();
            let weights =
                nvfp4::decode(&codes, &scales, &gains, columns, k).expect("the host decodes");
            Expert {
                codes,
                scales,
                gains,
                weights,
            }
        }
        Format::Mxfp8 => {
            let blocks = k / mxfp8::GROUP;
            let codes: Vec<u8> = (0..columns * k)
                .map(|at| {
                    if at == NAN_CODE_COLUMN as usize * k + 3 {
                        0xff
                    } else {
                        // Every code but the two NaNs.
                        let code = noise(at as u64 ^ 0x17);
                        if code & 0x7f == 0x7f { code ^ 1 } else { code }
                    }
                })
                .collect();
            // Exponents 2^-20 to 2^+10, the least (2^-127), and the NaN.
            let scales: Vec<u8> = (0..columns * blocks)
                .map(|at| {
                    if at == NAN_SCALE_COLUMN as usize * blocks + 1 {
                        0xff
                    } else if at % 11 == 4 {
                        0
                    } else {
                        107 + noise(at as u64 ^ 0x5e) % 31
                    }
                })
                .collect();
            let weights = mxfp8::decode(&codes, &scales, columns, k).expect("the host decodes");
            Expert {
                codes,
                scales,
                gains: Vec::new(),
                weights,
            }
        }
    }
}

#[test]
fn every_routed_row_answers_the_host_decoders_dots() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let mpp = backend_metal::chip::tuning(
        r#"
[kernel]
moe.path = "mpp"
moe.tile_rows = [
  { when = "per_expert >= 64", value = 64 },
  { when = "per_expert < 16", value = 16 },
  { value = 32 },
]
"#,
        false,
    );
    let nax = backend_metal::chip::tuning(
        r#"
[kernel]
moe.path = "nax"
moe.tile_rows = [{ value = 64 }]
"#,
        false,
    );
    // (experts, tokens, fan-out, K, N, codes as one row an expert, as a load lays a bank):
    // tiles whole and partial, two and three 64-column slices of the tensor-op kernel, a lone
    // token's decode.
    let cases = [
        (16u32, 12u32, 2u32, 128u32, 64u32, false, Path::Matvec),
        (12, 1, 4, 256, 128, true, Path::Matvec),
        (4, 160, 2, 128, 128, false, Path::Mpp),
        (16, 40, 2, 256, 128, true, Path::Mpp),
        (12, 60, 2, 128, 192, false, Path::Mpp),
        (4, 160, 2, 128, 128, true, Path::Nax),
        (6, 70, 2, 256, 192, false, Path::Nax),
        (5, 45, 3, 64, 128, true, Path::Nax),
    ];
    for format in [Format::Nvfp4, Format::Mxfp8] {
        for &(experts_n, tokens, top_k, k, n, flat, path) in &cases {
            let pairs = tokens * top_k;
            let columns = experts_n * n;
            let bank_planes = experts(format, columns, k);
            let stored = |value: f32| f32::from_bits(value.to_bits() & 0xffff0000);
            let activation = |row: u32, at: u32| {
                stored((f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) * 0.0197)
            };
            // Lopsided routes: expert 0 takes most, so tiles fill whole and in part.
            let routes_of = |token: u32| {
                let mut picked: Vec<u32> = Vec::new();
                for slot in 0..top_k {
                    let mut e = if slot == 0 && !token.is_multiple_of(3) {
                        0
                    } else {
                        (token * 3 + slot * 5 + token / 7) % experts_n
                    };
                    while picked.contains(&e) {
                        e = (e + 1) % experts_n;
                    }
                    picked.push(e);
                }
                picked
            };
            let upload = |bytes: &[u8]| {
                let mut buffer =
                    Buffer::zeroed(&device, bytes.len().max(4) as u64).expect("a plane");
                buffer.write(0, bytes).expect("upload");
                buffer
            };
            let inputs: Vec<u8> = (0..tokens)
                .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
                .collect();
            let routes: Vec<u8> = (0..tokens)
                .flat_map(|token| routes_of(token).into_iter().flat_map(|e| e.to_le_bytes()))
                .collect();
            let tuning = if matches!(path, Path::Nax) {
                &nax
            } else {
                &mpp
            };
            let sorted = moe::sorted_rows(pairs, experts_n, tuning).max(pairs);
            let output_bytes = u64::from(pairs) * u64::from(n) * 2;
            let gain_bytes: Vec<u8> = bank_planes
                .gains
                .iter()
                .flat_map(|g| g.to_le_bytes())
                .collect();
            let planes = [
                upload(&bank_planes.codes),
                upload(&bank_planes.scales),
                upload(&gain_bytes),
                upload(&inputs),
                upload(&routes),
                upload(&vec![0xa5; output_bytes as usize + 64]),
                Buffer::zeroed(&device, u64::from(sorted) * 4).expect("perm"),
                Buffer::zeroed(&device, u64::from(sorted) * 4).expect("row experts"),
                Buffer::zeroed(&device, u64::from(sorted) * 4).expect("tile experts"),
                Buffer::zeroed(&device, u64::from(pairs) * 4).expect("inverse"),
                Buffer::zeroed(&device, u64::from(sorted) * u64::from(k) * 2).expect("sorted x"),
                Buffer::zeroed(&device, u64::from(sorted) * u64::from(n) * 2).expect("sorted y"),
                Buffer::zeroed(&device, u64::from(sorted) * u64::from(k / 64) * 4).expect("sums"),
            ];
            let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
                let buffer = &planes[plane];
                let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
                Tensor::new(handle, rows, width, dtype)
            };
            // Codes as K-wide expert columns, or as one row an expert, its width in codes.
            let (code_rows, ld) = if flat {
                (experts_n, n * k)
            } else {
                (columns, k)
            };
            let bank = match format {
                Format::Nvfp4 => Bank {
                    mpp_codes: None,
                    codes: at(0, code_rows, ld, Dtype::Nvfp4),
                    scales: at(1, columns, k / 16, Dtype::E4m3),
                    biases: None,
                    gains: Some(at(2, 1, columns, Dtype::F32)),
                    group: 16,
                    bits: 4,
                    ld,
                },
                Format::Mxfp8 => Bank {
                    mpp_codes: None,
                    codes: at(0, code_rows, ld, Dtype::E4m3),
                    scales: at(1, columns, k / 32, Dtype::E8m0),
                    biases: None,
                    gains: None,
                    group: 32,
                    bits: 8,
                    ld,
                },
            };
            let x = at(3, tokens, k, Dtype::Bf16);
            let route_plane = at(4, tokens, top_k, Dtype::I32);
            let y = at(5, pairs, n, Dtype::Bf16);
            let frame = device.frame().expect("frame");
            let sink = Sink::new(&device, &frame, &pipelines, &handles);
            match path {
                Path::Matvec => {
                    moe::matmul_select_quant(&sink, x, bank, None, route_plane, y, None)
                        .expect("the routed matvec fires");
                }
                Path::Mpp | Path::Nax => {
                    let batched = moe::matmul_select_batched(
                        &sink,
                        "the routed matmul",
                        x,
                        bank,
                        None,
                        None,
                        route_plane,
                        experts_n,
                        RoutedScratch {
                            perm: at(6, 1, sorted, Dtype::I32),
                            row_expert: at(7, 1, sorted, Dtype::I32),
                            tile_expert: at(8, 1, sorted, Dtype::I32),
                            inv: at(9, 1, pairs, Dtype::I32),
                            x: at(10, sorted, k, Dtype::Bf16),
                            y: at(11, sorted, n, Dtype::Bf16),
                            sums: at(12, sorted, k / 64, Dtype::F32),
                        },
                        y,
                        tuning,
                        moe::Sorted::default(),
                    )
                    .expect("the routed matmul fires");
                    assert!(
                        batched,
                        "{format:?} {path:?} flat={flat}: these routes batch"
                    );
                }
            }
            frame.commit().expect("commit");
            let got = handles.read(y.buf, output_bytes + 64).expect("read");
            assert!(
                got[output_bytes as usize..].iter().all(|&b| b == 0xa5),
                "{format:?} {path:?}: a write beyond the routed rows at K={k}, N={n}"
            );
            for token in 0..tokens {
                for (slot, expert) in routes_of(token).into_iter().enumerate() {
                    for col in 0..n {
                        let bank_col = expert * n + col;
                        let row = &bank_planes.weights
                            [(bank_col * k) as usize..((bank_col + 1) * k) as usize];
                        let (mut want, mut absolute_sum) = (0.0f64, 0.0f64);
                        for (at, &weight) in (0..k).zip(row) {
                            let product = f64::from(activation(token, at)) * f64::from(weight);
                            want += product;
                            absolute_sum += product.abs();
                        }
                        let offset = ((token * top_k + slot as u32) * n + col) as usize * 2;
                        let actual = f32::from_bits(
                            u32::from(u16::from_le_bytes([got[offset], got[offset + 1]])) << 16,
                        );
                        let what = format!(
                            "{format:?} {path:?} experts={experts_n} K={k} N={n} token={token} slot={slot} col={col}: {actual} vs {want}"
                        );
                        if want.is_nan() {
                            assert!(actual.is_nan(), "{what}: a NaN weight's row is NaN");
                            continue;
                        }
                        // A prompt kernel rounds each decoded weight to bfloat once (half a
                        // step of its 8 bits), and the output rounds once more.
                        let allowance = 1e-30 + absolute_sum / 256.0;
                        assert!(
                            (f64::from(actual) - want).abs() <= want.abs() / 128.0 + allowance,
                            "{what}"
                        );
                    }
                }
            }
            // The poisoned columns are poisoned: some route reads them.
            let nan_columns: &[u32] = match format {
                Format::Nvfp4 => &[NAN_SCALE_COLUMN],
                Format::Mxfp8 => &[NAN_SCALE_COLUMN, NAN_CODE_COLUMN],
            };
            for &column in nan_columns {
                if column < n {
                    let row =
                        &bank_planes.weights[(column * k) as usize..((column + 1) * k) as usize];
                    assert!(
                        row.iter().any(|w| w.is_nan()),
                        "{format:?}: column {column} holds a NaN"
                    );
                }
            }
        }
    }
}
