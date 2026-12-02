#![cfg(target_vendor = "apple")]
//! A routed NVFP4 bank (`dtype::Nvfp4`: e2m1 codes, an e4m3 scale a 16, an
//! f32 tensor scale a row) multiplies as `checkpoint::codec::nvfp4` decodes
//! it. A token reading one input column reads back each routed expert's
//! weight there: the per-route kernel lands the codec's value rounded once to
//! bf16, bit for bit, over every code, every scale edge (zero, the
//! subnormals, the least normal, 448, a negative) and tensor scales far from
//! one; the batched kernel, which stages its tile in half, lands it within
//! half's rounding. Tokens of mixed activations land the f64 dot of the
//! decoded weights on both kernels.

use crate::common::{bf16, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch};
use backend_metal::kernels_metal::{Bank, Tensor};
use checkpoint::codec::nvfp4;
use poem_ir::Dtype;

/// The e4m3 scales the bank cycles through: zero, the least and largest
/// subnormals, the least normal, one, 448, a negative, and ordinary ones.
const SCALES: [u8; 10] = [0x00, 0x01, 0x07, 0x08, 0x38, 0x7e, 0xb8, 0x30, 0x41, 0x2c];

/// The tensor scales the rows cycle through.
const GAINS: [f32; 5] = [1.0, 0.5, 3.75, 1.0e-3, 2.0e-5];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Path {
    PerRoute,
    Batched,
}

struct Bankful {
    experts: u32,
    k: u32,
    n: u32,
    codes: Vec<u8>,
    scales: Vec<u8>,
    gains: Vec<f32>,
    /// The codec's weights, `[experts * n, k]`.
    weights: Vec<f32>,
}

fn bankful(experts: u32, k: u32, n: u32) -> Bankful {
    let rows = (experts * n) as usize;
    let codes: Vec<u8> = (0..rows * k as usize / 2)
        .map(|at| noise(at as u64))
        .collect();
    let groups = (k / 16) as usize;
    let scales: Vec<u8> = (0..rows * groups)
        .map(|at| {
            let pick = (at + usize::from(noise(at as u64 ^ 0x51))) % SCALES.len();
            SCALES[pick]
        })
        .collect();
    let gains: Vec<f32> = (0..rows).map(|row| GAINS[row % GAINS.len()]).collect();
    let weights =
        nvfp4::decode(&codes, &scales, &gains, rows, k as usize).expect("the codec decodes");
    Bankful {
        experts,
        k,
        n,
        codes,
        scales,
        gains,
        weights,
    }
}

/// `tokens` rows of `activation` routed `top_k` each by `route`, multiplied
/// by `b` on `path`: the output's bf16 values.
fn multiply(
    b: &Bankful,
    path: Path,
    tokens: u32,
    top_k: u32,
    activation: &dyn Fn(u32, u32) -> f32,
    route: &dyn Fn(u32, u32) -> u32,
) -> Option<Vec<u16>> {
    let Ok(device) = Context::bind() else {
        return None;
    };
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let tuning = backend_metal::chip::tuning("", false);
    let (experts, k, n) = (b.experts, b.k, b.n);
    let pairs = tokens * top_k;
    let upload = |bytes: &[u8]| {
        let mut buffer = Buffer::zeroed(&device, bytes.len().max(16) as u64).expect("a plane");
        buffer.write(0, bytes).expect("upload");
        buffer
    };
    let inputs: Vec<u8> = (0..tokens)
        .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
        .collect();
    let routes: Vec<u8> = (0..tokens)
        .flat_map(|token| (0..top_k).flat_map(move |slot| route(token, slot).to_le_bytes()))
        .collect();
    let gains: Vec<u8> = b.gains.iter().flat_map(|g| g.to_le_bytes()).collect();
    let sorted = moe::sorted_rows(pairs, experts, &tuning).max(pairs);
    let output_bytes = u64::from(pairs) * u64::from(n) * 2;
    let planes = [
        upload(&b.codes),
        upload(&b.scales),
        upload(&gains),
        upload(&inputs),
        upload(&routes),
        upload(&vec![0xa5; output_bytes as usize + 64]),
        Buffer::zeroed(&device, u64::from(sorted) * 4).expect("perm"),
        Buffer::zeroed(&device, u64::from(sorted) * 4).expect("row experts"),
        Buffer::zeroed(&device, u64::from(sorted) * 4).expect("tile experts"),
        Buffer::zeroed(&device, u64::from(pairs) * 4).expect("inverse"),
        Buffer::zeroed(&device, u64::from(sorted) * u64::from(k) * 2).expect("sorted x"),
        Buffer::zeroed(&device, u64::from(sorted) * u64::from(n) * 2).expect("sorted y"),
        Buffer::zeroed(&device, u64::from(sorted) * u64::from(k / 64).max(1) * 4).expect("sums"),
    ];
    let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
        let buffer = &planes[plane];
        let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
        Tensor::new(handle, rows, width, dtype)
    };
    let columns = experts * n;
    let bank = Bank {
        mpp_codes: None,
        codes: at(0, columns, k, Dtype::Nvfp4),
        scales: at(1, columns, k / 16, Dtype::E4m3),
        biases: Some(at(2, experts, n, Dtype::F32)),
        group: 16,
        bits: 4,
        ld: k,
    };
    assert!(bank.nvfp4() && !bank.affine(), "the bank reads as NVFP4");
    let x = at(3, tokens, k, Dtype::Bf16);
    let routes = at(4, tokens, top_k, Dtype::I32);
    let y = at(5, pairs, n, Dtype::Bf16);
    let frame = device.frame().expect("frame");
    let sink = Sink::new(&device, &frame, &pipelines, &handles);
    match path {
        Path::PerRoute => {
            moe::matmul_select_quant(&sink, x, bank, None, routes, y)
                .expect("the routed qmv fires");
        }
        Path::Batched => {
            let batched = moe::matmul_select_batched(
                &sink,
                "the routed matmul",
                x,
                bank,
                None,
                None,
                routes,
                experts,
                RoutedScratch {
                    perm: at(6, 1, sorted, Dtype::I32),
                    row_expert: at(7, 1, sorted, Dtype::I32),
                    tile_expert: at(8, 1, sorted, Dtype::I32),
                    inv: at(9, 1, pairs, Dtype::I32),
                    x: at(10, sorted, k, Dtype::Bf16),
                    y: at(11, sorted, n, Dtype::Bf16),
                    sums: at(12, sorted, (k / 64).max(1), Dtype::F32),
                },
                y,
                &tuning,
                moe::Sorted::default(),
            )
            .expect("the batched routed matmul fires");
            assert!(batched, "these routes are wide enough to batch");
        }
    }
    frame.commit().expect("commit");
    let got = handles.read(y.buf, output_bytes + 64).expect("read");
    assert!(
        got[output_bytes as usize..].iter().all(|&b| b == 0xa5),
        "{path:?} wrote past the routed rows"
    );
    Some(
        got[..output_bytes as usize]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect(),
    )
}

fn rounded(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn widened(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[test]
fn the_routed_nvfp4_matmul_answers_the_codec() {
    let _device = crate::device_alone();
    if Context::bind().is_err() {
        return;
    }
    let (experts, k, n) = (3u32, 256u32, 64u32);
    let b = bankful(experts, k, n);
    // Every code value and every scale reaches the planes.
    for nibble in 0..16u8 {
        assert!(
            b.codes.iter().any(|c| c & 15 == nibble || c >> 4 == nibble),
            "code {nibble} is read"
        );
    }
    for scale in SCALES {
        assert!(b.scales.contains(&scale), "scale {scale:#04x} is read");
    }

    // One token a column, routed to every expert: each reads back the
    // codec's weight at its column.
    let tokens = k;
    let one_hot = |row: u32, at: u32| if at == row { 1.0 } else { 0.0 };
    let every = |_: u32, slot: u32| slot;
    for path in [Path::PerRoute, Path::Batched] {
        let Some(got) = multiply(&b, path, tokens, experts, &one_hot, &every) else {
            return;
        };
        for token in 0..tokens {
            for expert in 0..experts {
                for col in 0..n {
                    let row = (expert * n + col) as usize;
                    let want = b.weights[row * k as usize + token as usize];
                    let actual = got[((token * experts + expert) * n + col) as usize];
                    let at = format!("{path:?} expert {expert} row {col} column {token}");
                    match path {
                        // Signed zeros sum to +0 on the kernel.
                        Path::PerRoute if want == 0.0 => {
                            assert_eq!(widened(actual), 0.0, "{at}: {}", widened(actual));
                        }
                        Path::PerRoute => {
                            assert_eq!(
                                actual,
                                rounded(want),
                                "{at}: {} vs the codec's {want}",
                                widened(actual)
                            );
                        }
                        // Half holds eleven bits down to 2^-14, then fewer.
                        Path::Batched => {
                            let close =
                                (widened(actual) - want).abs() <= want.abs() / 256.0 + 6.0e-8;
                            assert!(close, "{at}: {} vs the codec's {want}", widened(actual));
                        }
                    }
                }
            }
        }
    }

    // Mixed tokens over a spread of routes: the f64 dot of the decoded
    // weights, on both kernels.
    let tokens = 96u32;
    let top_k = 2u32;
    let activation = |row: u32, at: u32| {
        let v = (f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.5) / 64.0;
        widened(rounded(v))
    };
    let route = |token: u32, slot: u32| (token * 3 + slot * 5 + token / 7) % experts;
    for path in [Path::PerRoute, Path::Batched] {
        let Some(got) = multiply(&b, path, tokens, top_k, &activation, &route) else {
            return;
        };
        for token in 0..tokens {
            for slot in 0..top_k {
                let expert = route(token, slot);
                for col in 0..n {
                    let row = (expert * n + col) as usize;
                    let (mut want, mut mass) = (0.0f64, 0.0f64);
                    for at in 0..k {
                        let p = f64::from(activation(token, at))
                            * f64::from(b.weights[row * k as usize + at as usize]);
                        want += p;
                        mass += p.abs();
                    }
                    let actual =
                        f64::from(widened(got[((token * top_k + slot) * n + col) as usize]));
                    let allowance = match path {
                        Path::PerRoute => 1.0e-5 * mass,
                        Path::Batched => 2.0e-3 * mass,
                    };
                    assert!(
                        (actual - want).abs() <= want.abs() / 128.0 + allowance + 1.0e-12,
                        "{path:?} token {token} slot {slot} col {col}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}
