#![cfg(target_vendor = "apple")]

//! The routed prompt matmul's rate at a prompt's routes per expert: a
//! measurement, not a check (`--ignored`). Uniform routes of `PIE_ROUTED_RATE_TOKENS`
//! tokens (5216) over 128 experts, eight apiece, over Inkling-2-Mini's gate-up
//! (K 2304, N 2304) and down (K 1152, N 2304) banks, NVFP4 and MXFP8: the
//! kernel alone (the rows sorted once before), its sort and copies apart, best
//! of eight, as `mx.gather_qmm(..., sorted_indices=True)` is timed beside it.

use crate::common::noise;
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch};
use backend_metal::kernels_metal::{Bank, Tensor};
use poem_ir::Dtype;

#[test]
#[ignore = "a measurement: run with --ignored --nocapture"]
fn the_routed_matmul_rate() {
    let _device = crate::device_alone();
    let device = Context::bind().expect("a device");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let tuning = backend_metal::chip::tuning(
        r#"
[kernel]
moe.path = "nax"
moe.tile_rows = [{ value = 64 }]
"#,
        false,
    );
    let tokens: u32 = std::env::var("PIE_ROUTED_RATE_TOKENS")
        .ok()
        .and_then(|t| t.parse().ok())
        .unwrap_or(5216);
    let (experts, top_k) = (128u32, 8u32);
    let pairs = tokens * top_k;
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len().max(4) as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    // Uniform routes, eight distinct experts a token (a 64-bit LCG).
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let mut routes = Vec::with_capacity((pairs * 4) as usize);
    for _ in 0..tokens {
        let mut picked: Vec<u32> = Vec::new();
        while picked.len() < top_k as usize {
            let e = next() % experts;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        routes.extend(picked.into_iter().flat_map(u32::to_le_bytes));
    }
    for (k, n) in [(2304u32, 2304u32), (1152, 2304)] {
        for format in ["nvfp4", "mxfp8", "affine"] {
            let nvfp4 = format == "nvfp4";
            let columns = experts * n;
            let bits = if format == "mxfp8" { 8 } else { 4 };
            let codes: Vec<u8> = (0..u64::from(columns) * u64::from(k) * bits / 8)
                .map(|at| noise(at) & 0x77)
                .collect();
            // Scales of one (E4M3 0x38, E8M0 127, bfloat 0x3f80), NVFP4 gains of one and
            // affine zero points of minus eight.
            let block = match format {
                "nvfp4" => 16,
                "mxfp8" => 32,
                _ => 64,
            };
            let scales: Vec<u8> = match format {
                "nvfp4" => vec![0x38; (columns * (k / block)) as usize],
                "mxfp8" => vec![127; (columns * (k / block)) as usize],
                _ => (0..columns * (k / block))
                    .flat_map(|_| 0x3f80u16.to_le_bytes())
                    .collect(),
            };
            let biases: Vec<u8> = (0..columns * (k / 64))
                .flat_map(|_| 0xc100u16.to_le_bytes())
                .collect();
            let gains: Vec<u8> = (0..columns).flat_map(|_| 1.0f32.to_le_bytes()).collect();
            let inputs: Vec<u8> = (0..u64::from(tokens) * u64::from(k))
                .flat_map(|at| {
                    let v = (f32::from(noise(at ^ 0xabcd)) - 127.0) * 0.0197;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            let sorted = moe::sorted_rows(pairs, experts, &tuning).max(pairs);
            let planes = [
                upload(&codes),
                upload(&scales),
                upload(if format == "affine" { &biases } else { &gains }),
                upload(&inputs),
                upload(&routes),
                Buffer::zeroed(&device, u64::from(pairs) * u64::from(n) * 2).expect("y"),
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
            let bank = if format == "affine" {
                Bank {
                    mpp_codes: None,
                    codes: at(0, columns, k, Dtype::U4g64),
                    scales: at(1, columns, k / 64, Dtype::Bf16),
                    biases: Some(at(2, columns, k / 64, Dtype::Bf16)),
                    gains: None,
                    group: 64,
                    bits: 4,
                    ld: k,
                }
            } else if nvfp4 {
                Bank {
                    mpp_codes: None,
                    codes: at(0, columns, k, Dtype::Nvfp4),
                    scales: at(1, columns, k / 16, Dtype::E4m3),
                    biases: None,
                    gains: Some(at(2, 1, columns, Dtype::F32)),
                    group: 16,
                    bits: 4,
                    ld: k,
                }
            } else {
                Bank {
                    mpp_codes: None,
                    codes: at(0, columns, k, Dtype::E4m3),
                    scales: at(1, columns, k / 32, Dtype::E8m0),
                    biases: None,
                    gains: None,
                    group: 32,
                    bits: 8,
                    ld: k,
                }
            };
            let fire = |sorted_rows: moe::Sorted| {
                let frame = device.frame().expect("frame");
                let batched = moe::matmul_select_batched(
                    &Sink::new(&device, &frame, &pipelines, &handles),
                    "the routed matmul",
                    at(3, tokens, k, Dtype::Bf16),
                    bank,
                    None,
                    None,
                    at(4, tokens, top_k, Dtype::I32),
                    experts,
                    RoutedScratch {
                        perm: at(6, 1, sorted, Dtype::I32),
                        row_expert: at(7, 1, sorted, Dtype::I32),
                        tile_expert: at(8, 1, sorted, Dtype::I32),
                        inv: at(9, 1, pairs, Dtype::I32),
                        x: at(10, sorted, k, Dtype::Bf16),
                        y: at(11, sorted, n, Dtype::Bf16),
                        sums: at(12, sorted, k / 64, Dtype::F32),
                    },
                    at(5, pairs, n, Dtype::Bf16),
                    &tuning,
                    sorted_rows,
                )
                .expect("the routed matmul fires");
                assert!(batched, "these routes batch");
                frame.commit_timed().expect("commit")
            };
            let whole = (0..8)
                .map(|_| fire(moe::Sorted::default()))
                .fold(f64::MAX, f64::min);
            let alone = (0..8)
                .map(|_| {
                    fire(moe::Sorted {
                        input: true,
                        output: true,
                        sums: false,
                    })
                })
                .fold(f64::MAX, f64::min);
            let flops = 2.0 * f64::from(pairs) * f64::from(k) * f64::from(n);
            println!(
                "pie {} K={k} N={n}: kernel {:.2} ms ({:.1} TFLOPS), with sort and copies {:.2} ms",
                format,
                alone * 1e3,
                flops / alone / 1e12,
                whole * 1e3,
            );
        }
    }
}
