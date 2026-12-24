#![cfg(target_vendor = "apple")]

//! A routed affine bank of 4-bit codes in 32-code groups (what a GGUF's Q4_0
//! is imported to) or 8-bit ones in 64-code groups (its Q6_K) answers each route's dot with its expert's decoded rows: a
//! route at a time, under an expert bias and without, and sorted at each row
//! tile its batched kernels take, with tensor ops and without; and one
//! expert's rows, a dense weight, answer a prompt's.

use crate::common::{bf16, bf16_round, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch, Sorted};
use backend_metal::kernels_metal::linear::qmm;
use backend_metal::kernels_metal::{Bank, Tensor};
use poem_ir::Dtype;

const K: u32 = 256;
const N: u32 = 192;
const TOP_K: u32 = 2;

#[test]
fn a_q4_0_bank_s_routed_rows_answer_their_dots() {
    answer(4, 32);
}

#[test]
fn an_8_bit_bank_s_rows_answer_their_dots() {
    answer(8, 64);
    answer(8, 32);
}

/// The bank's codes `bits` wide, `group` of them under a scale. The routed
/// kernels read 8-bit codes in 64-code groups alone.
fn answer(bits: u32, group: u32) {
    let routed = (bits, group) != (8, 32);
    let code = |at: u64| noise(at) & (0xff >> (8 - bits));
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // (row tile, experts, tokens); a tile of one is the per-route select.
    let cases = [(1u32, 5u32, 7u32), (16, 6, 40), (32, 4, 80), (64, 3, 200)];
    for (tile, experts, tokens) in cases {
        for (biased, family) in [false, true]
            .into_iter()
            .flat_map(|biased| [(biased, device.family()), (biased, 9)])
        {
            let ops = if family >= 10 {
                "moe.path = \"nax\"\n\
                 qmm = [{ when = \"rows <= 8\", use = \"staged\" }, \"nax\", \"qmv\"]"
            } else {
                "qmm = [{ use = \"tiled\", crossover_tg = 160 }, \"qmv\"]"
            };
            let tiles = format!("moe.tile_rows = [{{ value = {} }}]", tile.max(8));
            let tuning = backend_metal::chip::tuning(&format!("[kernel]\n{tiles}\n{ops}\n"), false)
                .with_family(family);
            let pairs = tokens * TOP_K;
            let scale = |at: u64| {
                bf16_round(
                    (0.003 + f32::from(noise(at ^ 0x55)) * 1e-5) / f32::from(1u8 << (bits - 4)),
                )
            };
            let zero = |at: u64| -f32::from(1u8 << (bits - 1)) * scale(at);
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
            let groups = u64::from(experts * N * (K / group));
            let sorted = moe::sorted_rows(pairs, experts, &tuning).max(pairs);
            let zeroed =
                |bytes: u32| Buffer::zeroed(&device, u64::from(bytes)).expect("a scratch plane");
            let planes = [
                upload(
                    (0..u64::from(experts * N * K * bits / 8))
                        .map(|at| match bits {
                            4 => code(2 * at) | code(2 * at + 1) << 4,
                            _ => code(at),
                        })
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
                codes: at(
                    0,
                    experts * N,
                    K,
                    if bits == 4 {
                        Dtype::U4g32
                    } else {
                        Dtype::U8g64
                    },
                ),
                mpp_codes: None,
                scales: at(1, experts * N, K / group, Dtype::Bf16),
                biases: Some(at(12, experts * N, K / group, Dtype::Bf16)),
                gains: None,
                group,
                bits,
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
            let batched = routed
                && tile > 1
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
            // The tensor-op tile alone lands an expert's bias.
            let nax = tile == 64 && tuning.tensor_ops();
            assert_eq!(
                batched,
                routed && tile > 1 && (nax || !biased),
                "a {tile}-row tile"
            );
            if routed && !batched {
                match expert_bias {
                    None => moe::matmul_select_quant(&sink, x, bank, None, routes, y, None),
                    Some(bias) => {
                        moe::matmul_select_bias(&sink, x, bank, None, bias, routes, y, None)
                    }
                }
                .expect("the select fires");
            }
            frame.commit().expect("commit");
            // `token`'s dot with row `col` of `expert`, and its terms' size.
            let dot = |token: u32, expert: u32, col: u32| {
                let (mut want, mut size) = (0.0f64, 0.0f64);
                for k in 0..K {
                    let at = u64::from((expert * N + col) * K + k);
                    let factor = at / u64::from(group);
                    let weight = f32::from(code(at)) * scale(factor) + zero(factor);
                    let input = bf16_round(activation(token, k));
                    let product = f64::from(weight) * f64::from(input);
                    want += product;
                    size += product.abs();
                }
                (want, size)
            };
            let read = |rows: u32| {
                let bytes = handles.read(y.buf, u64::from(rows * N * 2)).expect("read");
                let value = |b: &[u8; 2]| f64::from(f32::from_le_bytes([0, 0, b[0], b[1]]));
                (bytes.as_chunks::<2>().0.iter().map(value)).collect::<Vec<_>>()
            };
            // A sorted route's weights and a prompt's are decoded to bf16; the
            // per-route select's sums are f32.
            let rounded = if batched { 1e-3 } else { 1e-5 };
            let near = |have: f64, (want, size): (f64, f64), rounded: f64| {
                (have - want).abs() <= 0.005 * want.abs() + rounded * size
            };
            let pairs = if routed { pairs } else { 0 };
            for (at, have) in (0..).zip(read(pairs)) {
                let (pair, col) = (at / N, at % N);
                let expert = route(pair / TOP_K, pair % TOP_K);
                let (mut want, size) = dot(pair / TOP_K, expert, col);
                if biased {
                    want += f64::from(bias(expert * N + col));
                }
                assert!(
                    near(have, (want, size), rounded),
                    "tile {tile}, biased {biased}, family {family}, route {pair} of expert \
                     {expert}, column {col}: {have}, not {want}"
                );
            }

            // The first expert's rows as a dense weight: a prompt's rows whole
            // tiles and not, and with tensor ops a few on the eight-row tiles.
            let staged = "linear/qmm_staged.metal";
            let prompt = ["linear/qmm_t.metal", "linear/qmm_nax.metal"][usize::from(nax)];
            let few = [(5, staged, false), (8, staged, false), (8, staged, true)];
            for (rows, file, coop) in [(tokens, prompt, false), (tokens / 64 * 64, prompt, false)]
                .into_iter()
                .chain(few.into_iter().filter(|_| nax && bits == 4))
            {
                if tile != 64 || biased {
                    continue;
                }
                let _ = backend_metal::encode::record_fired(true);
                let frame = device.frame().expect("frame");
                let x = at(2, rows, K, Dtype::Bf16);
                let y = at(4, rows, N, Dtype::Bf16);
                let sink = Sink::new(&device, &frame, &pipelines, &handles);
                if coop {
                    let zeros = bank.biases.expect("an affine bank");
                    let [m, n, k] = [rows, N, K].map(u32::cast_signed);
                    qmm::staged::coop(&sink, x, bank, zeros, y, (m, n, k, n, k), 1)
                } else {
                    let scratch = qmm::Scratch {
                        precast: &|_, _| None,
                        partials: &|_, _| None,
                        table: None,
                    };
                    qmm::matmul(&sink, &tuning, x, bank, y, scratch, rows.max(8))
                }
                .expect("the product fires");
                frame.commit().expect("commit");
                let fired = backend_metal::encode::record_fired(false);
                assert_eq!(fired, [file], "{rows} rows");
                for (at, have) in (0..).zip(read(rows)) {
                    let want = dot(at / N, 0, at % N);
                    assert!(
                        near(have, want, 1e-3),
                        "dense, family {family}, row {} of {rows}, column {}: {have}, not {want:?}",
                        at / N,
                        at % N
                    );
                }
            }
        }
    }
}
