#![cfg(target_vendor = "apple")]

//! A routed 4-bit affine bank of 32-code groups (what a GGUF's Q4_0 is
//! imported to) answers each route's dot with its expert's decoded rows: a
//! route at a time, under an expert bias and without, and sorted at each row
//! tile its batched kernels take.

use crate::common::{bf16, bf16_round, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch, Sorted};
use backend_metal::kernels_metal::{Bank, Tensor};
use poem_ir::Dtype;

const K: u32 = 256;
const N: u32 = 192;
const TOP_K: u32 = 2;

const GROUP: u32 = 32;

/// The 4-bit code of weight `at`.
fn code(at: u64) -> u8 {
    noise(at) % 16
}

#[test]
fn a_q4_0_bank_s_routed_rows_answer_their_dots() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // (row tile, experts, tokens); a tile of one is the per-route select.
    let cases = [(1u32, 5u32, 7u32), (16, 6, 40), (32, 4, 80), (64, 3, 200)];
    for (tile, experts, tokens) in cases {
        for biased in [false, true] {
            let tuning = backend_metal::chip::tuning(
                &format!(
                    "[kernel]\nmoe.tile_rows = [{{ value = {} }}]\n",
                    tile.max(8)
                ),
                false,
            )
            .with_family(device.family());
            let pairs = tokens * TOP_K;
            let scale = |group: u64| bf16_round(0.003 + f32::from(noise(group ^ 0x55)) * 1e-5);
            let zero = |group: u64| -8.0 * scale(group);
            let bias = |at: u32| bf16_round((f32::from(noise(u64::from(at) ^ 0x77)) - 127.0) / 9.0);
            let activation = |row: u32, at: u32| {
                (f32::from(noise(u64::from(row * K + at) ^ 0xabcd)) - 127.0) / 64.0
            };
            let route = |token: u32, slot: u32| (token * 3 + slot * 2 + token / 7) % experts;
            let upload = |bytes: Vec<u8>| {
                let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
                buffer.write(0, &bytes).expect("upload");
                buffer
            };
            let groups = u64::from(experts * N * (K / GROUP));
            let sorted = moe::sorted_rows(pairs, experts, &tuning).max(pairs);
            let zeroed =
                |bytes: u32| Buffer::zeroed(&device, u64::from(bytes)).expect("a scratch plane");
            let planes = [
                upload(
                    (0..u64::from(experts * N * K / 2))
                        .map(|at| code(2 * at) | code(2 * at + 1) << 4)
                        .collect(),
                ),
                upload((0..groups).flat_map(|at| bf16(scale(at))).collect()),
                upload(
                    (0..tokens * K)
                        .flat_map(|at| bf16(activation(at / K, at % K)))
                        .collect(),
                ),
                upload(
                    (0..pairs)
                        .flat_map(|at| route(at / TOP_K, at % TOP_K).to_le_bytes())
                        .collect(),
                ),
                zeroed(pairs * N * 2),
                zeroed(sorted * 4),
                zeroed(sorted * 4),
                zeroed(sorted * 4),
                zeroed(pairs * 4),
                zeroed(sorted * K * 2),
                zeroed(sorted * N * 2),
                zeroed(sorted * K),
                upload((0..groups).flat_map(|at| bf16(zero(at))).collect()),
                upload((0..experts * N).flat_map(|at| bf16(bias(at))).collect()),
            ];
            let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
                let buffer = &planes[plane];
                let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
                Tensor::new(handle, rows, width, dtype)
            };
            let bank = Bank {
                codes: at(0, experts * N, K, Dtype::U4g32),
                mpp_codes: None,
                scales: at(1, experts * N, K / GROUP, Dtype::Bf16),
                biases: Some(at(12, experts * N, K / GROUP, Dtype::Bf16)),
                gains: None,
                group: GROUP,
                bits: 4,
                ld: K,
            };
            let x = at(2, tokens, K, Dtype::Bf16);
            let routes = at(3, tokens, TOP_K, Dtype::I32);
            let y = at(4, pairs, N, Dtype::Bf16);
            let frame = device.frame().expect("frame");
            let sink = Sink::new(&device, &frame, &pipelines, &handles);
            let scratch = RoutedScratch {
                perm: at(5, 1, sorted, Dtype::I32),
                row_expert: at(6, 1, sorted, Dtype::I32),
                tile_expert: at(7, 1, sorted, Dtype::I32),
                inv: at(8, 1, pairs, Dtype::I32),
                x: at(9, sorted, K, Dtype::Bf16),
                y: at(10, sorted, N, Dtype::Bf16),
                sums: at(11, sorted, K / 4, Dtype::F32),
            };
            let expert_bias = biased.then(|| at(13, experts, N, Dtype::Bf16));
            let batched = tile > 1
                && moe::matmul_select_batched(
                    &sink,
                    "linear.indexed_matmul",
                    x,
                    bank,
                    None,
                    expert_bias,
                    routes,
                    experts,
                    scratch,
                    y,
                    &tuning,
                    Sorted::default(),
                )
                .expect("the sorted rows fire");
            assert_eq!(batched, tile > 1 && !biased, "a {tile}-row tile batches");
            if !batched {
                match expert_bias {
                    None => moe::matmul_select_quant(&sink, x, bank, None, routes, y, None),
                    Some(bias) => {
                        moe::matmul_select_bias(&sink, x, bank, None, bias, routes, y, None)
                    }
                }
                .expect("the select fires");
            }
            frame.commit().expect("commit");
            let got = handles.read(y.buf, u64::from(pairs * N * 2)).expect("read");
            for at in 0..pairs * N {
                let (pair, col) = (at / N, at % N);
                let (token, expert) = (pair / TOP_K, route(pair / TOP_K, pair % TOP_K));
                let (mut want, mut size) = (0.0f64, 0.0f64);
                if biased {
                    want += f64::from(bias(expert * N + col));
                }
                for k in 0..K {
                    let at = u64::from((expert * N + col) * K + k);
                    let group = at / u64::from(GROUP);
                    let weight = f32::from(code(at)) * scale(group) + zero(group);
                    let input = f32::from_le_bytes([
                        0,
                        0,
                        bf16(activation(token, k))[0],
                        bf16(activation(token, k))[1],
                    ]);
                    let product = f64::from(weight) * f64::from(input);
                    want += product;
                    size += product.abs();
                }
                let o = (at * 2) as usize;
                let have = f64::from(f32::from_le_bytes([0, 0, got[o], got[o + 1]]));
                // The per-route select sums a row's inputs four at a time in
                // bf16, and a sorted one decodes each weight to it.
                assert!(
                    (have - want).abs() <= 0.005 * want.abs() + 1e-3 * size,
                    "tile {tile}, biased {biased}, route {pair} of expert {expert}, \
                     column {col}: {have}, not {want}"
                );
            }
        }
    }
}
