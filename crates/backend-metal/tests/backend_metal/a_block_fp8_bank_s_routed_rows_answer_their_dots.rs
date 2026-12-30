#![cfg(target_vendor = "apple")]

//! A routed block FP8 bank (e4m3 codes, an f32 factor a tile of 128 rows by
//! 128 codes) answers each route's dot with its expert's decoded rows: a
//! route at a time, and sorted at each row tile its batched kernels take. A
//! row may end part way through a tile, whose factor covers what is left, as
//! Nemotron-3 Nano's experts (1856 wide) do.

use crate::common::{bf16, bf16_round, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch, Sorted};
use backend_metal::kernels_metal::{Bank, Tensor};
use checkpoint::codec::fp8::fp8_e4m3_to_f32;
use poem_ir::Dtype;

const TOP_K: u32 = 2;

fn code(at: u64) -> u8 {
    let code = noise(at) % 254;
    if code >= 0x7f { code + 1 } else { code }
}

#[test]
fn a_block_fp8_bank_s_routed_rows_answer_their_dots() {
    // (an expert's rows end inside a tile of factors)
    answers(
        256,
        192,
        [(1, 5, 7), (16, 6, 40), (32, 4, 80), (64, 3, 200)],
    );
}

#[test]
fn a_block_fp8_row_ends_part_way_through_a_tile() {
    let cases = [(1, 3, 3), (16, 3, 12), (32, 2, 20), (64, 2, 40)];
    answers(2688, 1856, cases);
    answers(1856, 2688, cases);
}

/// Banks of `n` rows by `k` codes an expert, each case's row tile, experts
/// and tokens; a tile of one is the per-route select.
#[allow(non_snake_case)]
fn answers(K: u32, N: u32, cases: [(u32, u32, u32); 4]) {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    for (tile, experts, tokens) in cases {
        for path in ["mpp", "nax"] {
            let tuning = backend_metal::chip::tuning(
                &format!(
                    "[kernel]\nmoe.path = \"{path}\"\nmoe.tile_rows = [{{ value = {} }}]\n",
                    tile.max(8)
                ),
                false,
            )
            .with_family(device.family());
            let pairs = tokens * TOP_K;
            let factor = |tile: u64| 0.0003 + f32::from(noise(tile ^ 0x55)) * 1e-6;
            let activation = |row: u32, at: u32| {
                (f32::from(noise(u64::from(row * K + at) ^ 0xabcd)) - 127.0) / 64.0
            };
            let route = |token: u32, slot: u32| (token * 3 + slot * 2 + token / 7) % experts;
            let upload = |bytes: Vec<u8>| {
                let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
                buffer.write(0, &bytes).expect("upload");
                buffer
            };
            let factors = u64::from(experts * N.div_ceil(128) * K.div_ceil(128));
            let sorted = moe::sorted_rows(pairs, experts, &tuning).max(pairs);
            let zeroed =
                |bytes: u32| Buffer::zeroed(&device, u64::from(bytes)).expect("a scratch plane");
            let planes = [
                upload((0..u64::from(experts * N * K)).map(code).collect()),
                upload(
                    (0..factors)
                        .flat_map(|at| factor(at).to_le_bytes())
                        .collect(),
                ),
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
            ];
            let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
                let buffer = &planes[plane];
                let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
                Tensor::new(handle, rows, width, dtype)
            };
            let bank = Bank {
                codes: at(0, experts * N, K, Dtype::E4m3),
                mpp_codes: None,
                scales: at(1, experts * N.div_ceil(128), K.div_ceil(128), Dtype::F32),
                biases: None,
                gains: None,
                group: 128,
                bits: 8,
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
            let batched = tile > 1
                && moe::matmul_select_batched(
                    &sink,
                    "linear.indexed_matmul",
                    x,
                    bank,
                    None,
                    None,
                    routes,
                    experts,
                    scratch,
                    y,
                    &tuning,
                    Sorted::default(),
                )
                .expect("the sorted rows fire");
            if device.family() >= 10 {
                assert_eq!(batched, tile > 1, "a {tile}-row tile batches");
            }
            if !batched {
                moe::matmul_select_quant(&sink, x, bank, None, routes, y, None)
                    .expect("the select fires");
            }
            frame.commit().expect("commit");
            let got = handles.read(y.buf, u64::from(pairs * N * 2)).expect("read");
            for at in 0..pairs * N {
                let (pair, col) = (at / N, at % N);
                // (of a wide bank, a column in 61 and the last tile's edges)
                if N > 1024 && col % 61 != 0 && ![N - 1, N - 64, N / 128 * 128].contains(&col) {
                    continue;
                }
                let (token, expert) = (pair / TOP_K, route(pair / TOP_K, pair % TOP_K));
                let (mut want, mut size) = (0.0f64, 0.0f64);
                for k in 0..K {
                    let tile = (expert * N.div_ceil(128) + col / 128) * K.div_ceil(128) + k / 128;
                    let weight = fp8_e4m3_to_f32(code(u64::from((expert * N + col) * K + k)))
                        * factor(u64::from(tile));
                    // The batched kernels round a decoded weight once.
                    let weight = if batched { bf16_round(weight) } else { weight };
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
                assert!(
                    (have - want).abs() <= 0.005 * want.abs() + 1e-5 * size,
                    "tile {tile}, path {path}, route {pair} of expert {expert}, \
                     column {col}: {have}, not {want}"
                );
            }
        }
    }
}
