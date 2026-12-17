#![cfg(target_vendor = "apple")]

use crate::common::{bf16, bf16_round, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch};
use backend_metal::kernels_metal::{Bank, Tensor};
use poem_ir::Dtype;

const LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The simdgroup tensor-op routed kernel decodes each weight to bfloat (an affine code times
/// its scale plus its zero point, rounded once; an MXFP4 code times its power of two, exact)
/// and sums its products in float: every routed row answers its expert's dots over those
/// decoded weights, its padding rows and the tiles no expert claims untouched, over 64-row
/// tiles, partial ones too (their padding skipped 16 rows at a time), and every column slice
/// of an expert.
#[test]
fn every_routed_row_answers_its_experts_decoded_dots() {
    let _device = crate::device_alone();
    let Ok(device) = Context::bind() else {
        return;
    };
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
    // (experts, tokens, fan-out, K, N, MXFP4, bias): experts whose last tile is part padding,
    // a half and one and a half column slices.
    let cases = [
        (4u32, 160u32, 2u32, 128u32, 128u32, false, false),
        (6, 70, 2, 192, 192, false, false),
        (3, 150, 2, 256, 64, false, true),
        (4, 160, 2, 128, 128, true, false),
        (6, 120, 2, 256, 192, true, true),
        (5, 45, 3, 64, 128, true, true),
    ];
    for &(experts, tokens, top_k, k, n, mxfp4, biased) in &cases {
        let pairs = tokens * top_k;
        let columns = experts * n;
        let group = if mxfp4 { 32 } else { 64 };
        let groups = k / group;
        let codes: Vec<u8> = (0..u64::from(k) * u64::from(columns) / 2)
            .map(noise)
            .collect();
        let stored = |value: f32| f32::from_bits(value.to_bits() & 0xffff0000);
        let scale = |at: u32| stored(0.0031 + f32::from(noise(u64::from(at))) * 0.000173);
        let zero = |at: u32| stored((f32::from(noise(u64::from(at) ^ 0x5678)) - 127.0) * 0.00157);
        let exponent = |at: u32| 127 - 3 + (u32::from(noise(u64::from(at) ^ 0x77)) % 9) as u8;
        let bias = |at: u32| stored((f32::from(noise(u64::from(at) ^ 0x9abc)) - 127.0) * 0.0157);
        let activation = |row: u32, at: u32| {
            stored((f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) * 0.0197)
        };
        // Lopsided routes: expert 0 takes most, so tiles fill whole and in part.
        let route = |token: u32, slot: u32| {
            if slot == 0 && !token.is_multiple_of(3) {
                0
            } else {
                (token * 3 + slot * 5 + token / 7) % experts
            }
        };
        let routes_of = |token: u32| {
            let mut picked: Vec<u32> = Vec::new();
            for slot in 0..top_k {
                let mut e = route(token, slot);
                while picked.contains(&e) {
                    e = (e + 1) % experts;
                }
                picked.push(e);
            }
            picked
        };
        let upload = |bytes: &[u8]| {
            let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
            buffer.write(0, bytes).expect("upload");
            buffer
        };
        let scale_bytes: Vec<u8> = if mxfp4 {
            (0..columns * groups).map(exponent).collect()
        } else {
            (0..columns * groups)
                .flat_map(|at| bf16(scale(at)))
                .collect()
        };
        let zero_bytes: Vec<u8> = (0..columns * groups)
            .flat_map(|at| bf16(zero(at)))
            .collect();
        let bias_bytes: Vec<u8> = (0..columns).flat_map(|at| bf16(bias(at))).collect();
        let inputs: Vec<u8> = (0..tokens)
            .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
            .collect();
        let routes: Vec<u8> = (0..tokens)
            .flat_map(|token| routes_of(token).into_iter().flat_map(|e| e.to_le_bytes()))
            .collect();
        let sorted = moe::sorted_rows(pairs, experts, &tuning);
        let output_bytes = u64::from(pairs) * u64::from(n) * 2;
        let planes = [
            upload(&codes),
            upload(&scale_bytes),
            upload(&zero_bytes),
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
            upload(&bias_bytes),
        ];
        let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
            let buffer = &planes[plane];
            let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
            Tensor::new(handle, rows, width, dtype)
        };
        let bank = Bank {
            mpp_codes: None,
            gains: None,
            codes: at(0, columns, k, Dtype::U4g64),
            scales: if mxfp4 {
                at(1, columns, groups, Dtype::E8m0)
            } else {
                at(1, columns, groups, Dtype::Bf16)
            },
            biases: (!mxfp4).then(|| at(2, columns, groups, Dtype::Bf16)),
            group,
            bits: 4,
            ld: k,
        };
        let y = at(5, pairs, n, Dtype::Bf16);
        let frame = device.frame().expect("frame");
        let batched = moe::matmul_select_batched(
            &Sink::new(&device, &frame, &pipelines, &handles),
            "the routed matmul",
            at(3, tokens, k, Dtype::Bf16),
            bank,
            None,
            biased.then(|| at(13, experts, n, Dtype::Bf16)),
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
            y,
            &tuning,
            moe::Sorted::default(),
        )
        .expect("the routed matmul fires");
        assert!(batched, "these routes are wide enough to batch");
        frame.commit().expect("commit");
        let got = handles.read(y.buf, output_bytes + 64).expect("read");
        assert!(
            got[output_bytes as usize..].iter().all(|&b| b == 0xa5),
            "write beyond the routed rows at K={k}, N={n}"
        );
        for token in 0..tokens {
            for (slot, expert) in routes_of(token).into_iter().enumerate() {
                for col in 0..n {
                    let bank_col = expert * n + col;
                    let mut want = 0.0f64;
                    let mut absolute_sum = 0.0f64;
                    for at in 0..k {
                        let code_at = bank_col * k + at;
                        let q = (codes[(code_at / 2) as usize] >> ((code_at % 2) * 4)) & 15;
                        let factor = bank_col * groups + at / group;
                        let weight = if mxfp4 {
                            f64::from(LUT[q as usize])
                                * 2f64.powi(i32::from(exponent(factor)) - 127)
                        } else {
                            f64::from(bf16_round(f32::from(q) * scale(factor) + zero(factor)))
                        };
                        let product = f64::from(activation(token, at)) * weight;
                        want += product;
                        absolute_sum += product.abs();
                    }
                    if biased {
                        want += f64::from(bias(bank_col));
                    }
                    let offset = ((token * top_k + slot as u32) * n + col) as usize * 2;
                    let actual = f32::from_bits(
                        u32::from(u16::from_le_bytes([got[offset], got[offset + 1]])) << 16,
                    );
                    let allowance = 1e-5 + 1e-4 * absolute_sum;
                    assert!(
                        (f64::from(actual) - want).abs() <= 0.004 * want.abs() + allowance,
                        "experts={experts} mxfp4={mxfp4} bias={biased} token={token} slot={slot} col={col}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}
