use crate::common::{bf16, noise};
use backend_metal::device::{Buffer, Context, Handles, Pipelines};
use backend_metal::encode::Sink;
use backend_metal::kernels_metal::Tensor;
use backend_metal::kernels_metal::linear::moe::{self, RoutedScratch};
use poem_ir::Dtype;

/// A bf16 bank's routed rows, sorted and batched a row tile an expert, land
/// each route's dot with its expert's rows, at every tile the sort takes.
#[test]
fn every_routed_row_answers_its_experts_dense_dots() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let device = Context::bind().expect("the device binds");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    let plain = backend_metal::chip::tuning(
        r#"
[kernel]
moe.tile_rows = [
  { when = "per_expert >= 64", value = 64 },
  { when = "per_expert >= 32", value = 32 },
  { when = "per_expert >= 8", value = 16 },
  { value = 8 },
]
"#,
        false,
    );
    // (experts, tokens, fan-out, K, N): tiles of 64 (the tensor-op tile
    // alone; the simdgroup tiles narrow it to 32), 32, 16 and 8; a K with a
    // tail past the 64-wide step; columns of whole 128s, 64s and neither.
    let cases = [
        (3u32, 200u32, 2u32, 256u32, 192u32),
        (4, 200, 2, 256, 128),
        (6, 40, 2, 192, 64),
        (6, 40, 2, 160, 64),
        (16, 12, 1, 128, 96),
    ];
    // Without tensor ops, then with them where the GPU has them.
    for (tuning, &(experts, tokens, top_k, k, n)) in
        [plain.clone(), plain.with_family(device.family())]
            .iter()
            .flat_map(|tuning| cases.iter().map(move |case| (tuning, case)))
    {
        let pairs = tokens * top_k;
        let stored = |value: f32| f32::from_bits(value.to_bits() & 0xffff0000);
        let weight = |at: u64| stored((f32::from(noise(at)) - 127.0) * 0.0041);
        let activation = |row: u32, at: u32| {
            stored((f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) * 0.0197)
        };
        let route = |token: u32, slot: u32| (token * 3 + slot * 5 + token / 7) % experts;
        let upload = |bytes: &[u8]| {
            let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
            buffer.write(0, bytes).expect("upload");
            buffer
        };
        let bank: Vec<u8> = (0..u64::from(experts) * u64::from(n) * u64::from(k))
            .flat_map(|at| bf16(weight(at)))
            .collect();
        let inputs: Vec<u8> = (0..tokens)
            .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
            .collect();
        let routes: Vec<u8> = (0..tokens)
            .flat_map(|token| (0..top_k).flat_map(move |slot| route(token, slot).to_le_bytes()))
            .collect();
        let sorted = moe::sorted_rows(pairs, experts, tuning);
        let output_bytes = u64::from(pairs) * u64::from(n) * 2;
        let planes = [
            upload(&bank),
            upload(&inputs),
            upload(&routes),
            upload(&vec![0xa5; output_bytes as usize + 64]),
            Buffer::zeroed(&device, u64::from(sorted) * 4).expect("perm"),
            Buffer::zeroed(&device, u64::from(sorted) * 4).expect("row experts"),
            Buffer::zeroed(&device, u64::from(sorted) * 4).expect("tile experts"),
            Buffer::zeroed(&device, u64::from(pairs) * 4).expect("inverse"),
            Buffer::zeroed(&device, u64::from(sorted) * u64::from(k) * 2).expect("sorted x"),
            Buffer::zeroed(&device, u64::from(sorted) * u64::from(n) * 2).expect("sorted y"),
            Buffer::zeroed(&device, 4).expect("sums"),
        ];
        let at = |plane: usize, rows: u32, width: u32, dtype: Dtype| {
            let buffer = &planes[plane];
            let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
            Tensor::new(handle, rows, width, dtype)
        };
        let y = at(3, pairs, n, Dtype::Bf16);
        let frame = device.frame().expect("frame");
        let batched = moe::matmul_select_dense_batched(
            &Sink::new(&device, &frame, &pipelines, &handles),
            at(1, tokens, k, Dtype::Bf16),
            at(0, experts * n, k, Dtype::Bf16),
            None,
            at(2, tokens, top_k, Dtype::I32),
            experts,
            RoutedScratch {
                perm: at(4, 1, sorted, Dtype::I32),
                row_expert: at(5, 1, sorted, Dtype::I32),
                tile_expert: at(6, 1, sorted, Dtype::I32),
                inv: at(7, 1, pairs, Dtype::I32),
                x: at(8, sorted, k, Dtype::Bf16),
                y: at(9, sorted, n, Dtype::Bf16),
                sums: at(10, 1, 1, Dtype::F32),
            },
            y,
            tuning,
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
            for slot in 0..top_k {
                let expert = route(token, slot);
                for col in 0..n {
                    let row = u64::from(expert * n + col) * u64::from(k);
                    let (mut want, mut absolute) = (0.0f64, 0.0f64);
                    for at in 0..k {
                        let product = f64::from(activation(token, at))
                            * f64::from(weight(row + u64::from(at)));
                        want += product;
                        absolute += product.abs();
                    }
                    let offset = (((token * top_k + slot) * n + col) * 2) as usize;
                    let actual = f32::from_bits(
                        u32::from(u16::from_le_bytes([got[offset], got[offset + 1]])) << 16,
                    );
                    assert!(
                        (f64::from(actual) - want).abs()
                            <= 0.008 * want.abs() + 1e-5 + 1e-6 * absolute,
                        "experts={experts} token={token} slot={slot} col={col}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}

/// A bf16 bank the weight cache cuts into pieces on its output rows, read
/// through its expert table: where each piece holds whole 32-column tiles,
/// the batched rows read every column from the piece its table names; a cut
/// that splits a column tile keeps the per-route path, which reads a row at
/// a time.
#[test]
fn a_cut_banks_routed_rows_read_each_piece_where_its_table_says() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let device = Context::bind().expect("the device binds");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // 16-row tiles take 32-wide tensor-op tiles, 64-row ones up to 128-wide.
    let tunings: Vec<_> = [16, 64]
        .into_iter()
        .map(|rows| {
            backend_metal::chip::tuning(
                &format!("[kernel]\nmoe.tile_rows = [{{ value = {rows} }}]\n"),
                false,
            )
        })
        .flat_map(|plain| [plain.clone(), plain.with_family(device.family())])
        .collect();
    let (experts, tokens, top_k, k) = (6u32, 40u32, 2u32, 128u32);
    // (columns, rows a piece, batched); on a GPU with tensor ops the tensor-op
    // tile takes the widest of 128, 64 or 32 columns that tiles the columns,
    // and a tile across a piece's edge (as Qwen3-30B-A3B's 224-row gate-up
    // pieces) lands as tiles inside one piece each: the edge's two sides
    // (160- and 224-row pieces, an edge 32, 64 or 96 into a 128-wide tile),
    // else 32 at a time (96-row pieces).
    let cases = [
        (96u32, 64u32, true),
        (96, 32, true),
        (96, 48, false),
        (128, 128, true),
        (128, 64, true),
        (224, 96, true),
        (256, 96, true),
        (192, 96, true),
        (384, 160, true),
        (384, 224, true),
    ];
    for (tuning, (n, piece_rows, batches)) in tunings
        .iter()
        .flat_map(|tuning| cases.map(|case| (tuning.clone(), case)))
    {
        let pieces = n.div_ceil(piece_rows);
        let pairs = tokens * top_k;
        let stored = |value: f32| f32::from_bits(value.to_bits() & 0xffff0000);
        let weight = |e: u32, row: u32, at: u32| {
            let at = u64::from((e * n + row) * k + at);
            stored((f32::from(noise(at)) - 127.0) * 0.0041)
        };
        let activation = |row: u32, at: u32| {
            stored((f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) * 0.0197)
        };
        let route = |token: u32, slot: u32| (token * 3 + slot * 5 + token / 7) % experts;
        // The activations, then each expert's pieces in reverse order: one
        // buffer, bound as the activations, so the pieces are resident.
        let inputs: Vec<u8> = (0..tokens)
            .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
            .collect();
        let pieces_at = (inputs.len() as u64).next_multiple_of(256);
        let mut packed = inputs.clone();
        packed.resize(pieces_at as usize, 0);
        let mut offsets = vec![0u64; (experts * pieces) as usize];
        for entry in (0..experts * pieces).rev() {
            let (e, p) = (entry / pieces, entry % pieces);
            offsets[entry as usize] = packed.len() as u64;
            for row in p * piece_rows..((p + 1) * piece_rows).min(n) {
                packed.extend((0..k).flat_map(|at| bf16(weight(e, row, at))));
            }
        }
        let upload = |bytes: &[u8]| {
            let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
            buffer.write(0, bytes).expect("upload");
            buffer
        };
        let held = upload(&packed);
        let table: Vec<u8> = offsets
            .iter()
            .flat_map(|at| held.address_at(*at).expect("an address").to_le_bytes())
            .collect();
        let routes: Vec<u8> = (0..tokens)
            .flat_map(|token| (0..top_k).flat_map(move |slot| route(token, slot).to_le_bytes()))
            .collect();
        let sorted = moe::sorted_rows(pairs, experts, &tuning);
        let output_bytes = u64::from(pairs) * u64::from(n) * 2;
        let planes = [
            upload(&table),
            upload(&routes),
            upload(&vec![0xa5; output_bytes as usize]),
            Buffer::zeroed(&device, u64::from(sorted) * 4).expect("perm"),
            Buffer::zeroed(&device, u64::from(sorted) * 4).expect("row experts"),
            Buffer::zeroed(&device, u64::from(sorted) * 4).expect("tile experts"),
            Buffer::zeroed(&device, u64::from(pairs) * 4).expect("inverse"),
            Buffer::zeroed(&device, u64::from(sorted) * u64::from(k) * 2).expect("sorted x"),
            Buffer::zeroed(&device, u64::from(sorted) * u64::from(n) * 2).expect("sorted y"),
            Buffer::zeroed(&device, 4).expect("sums"),
        ];
        let at = |buffer: &Buffer, rows: u32, width: u32, dtype: Dtype| {
            let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
            Tensor::new(handle, rows, width, dtype)
        };
        let y = at(&planes[2], pairs, n, Dtype::Bf16);
        let frame = device.frame().expect("frame");
        let batched = moe::matmul_select_dense_batched(
            &Sink::new(&device, &frame, &pipelines, &handles),
            at(&held, tokens, k, Dtype::Bf16),
            at(&held, experts * n, k, Dtype::Bf16),
            Some(moe::ExpertTable {
                at: at(&planes[0], experts * pieces, 1, Dtype::I64),
                pieces,
                piece_rows,
                hits: None,
            }),
            at(&planes[1], tokens, top_k, Dtype::I32),
            experts,
            RoutedScratch {
                perm: at(&planes[3], 1, sorted, Dtype::I32),
                row_expert: at(&planes[4], 1, sorted, Dtype::I32),
                tile_expert: at(&planes[5], 1, sorted, Dtype::I32),
                inv: at(&planes[6], 1, pairs, Dtype::I32),
                x: at(&planes[7], sorted, k, Dtype::Bf16),
                y: at(&planes[8], sorted, n, Dtype::Bf16),
                sums: at(&planes[9], 1, 1, Dtype::F32),
            },
            y,
            &tuning,
        )
        .expect("the routed matmul fires");
        assert_eq!(batched, batches, "pieces of {piece_rows} rows: batched");
        frame.commit().expect("commit");
        if !batched {
            continue;
        }
        let got = handles.read(y.buf, output_bytes).expect("read");
        for token in 0..tokens {
            for slot in 0..top_k {
                let expert = route(token, slot);
                for col in 0..n {
                    let (mut want, mut absolute) = (0.0f64, 0.0f64);
                    for at in 0..k {
                        let product =
                            f64::from(activation(token, at)) * f64::from(weight(expert, col, at));
                        want += product;
                        absolute += product.abs();
                    }
                    let offset = (((token * top_k + slot) * n + col) * 2) as usize;
                    let actual = f32::from_bits(
                        u32::from(u16::from_le_bytes([got[offset], got[offset + 1]])) << 16,
                    );
                    assert!(
                        (f64::from(actual) - want).abs()
                            <= 0.008 * want.abs() + 1e-5 + 1e-6 * absolute,
                        "pieces of {piece_rows}: token={token} slot={slot} col={col}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}

/// A bf16 bank's routed rows a route at a time (a decode's few routes) land
/// each route's dot with its expert's rows: eight inputs a load where the
/// width is whole eights, one at a time where it is not, over one input row
/// a token and over one a route.
#[test]
fn every_route_of_a_decode_answers_its_experts_dense_dots() {
    let Some(_device) = crate::device_alone() else {
        return;
    };
    let device = Context::bind().expect("the device binds");
    let handles = Handles::new();
    let pipelines = Pipelines::new();
    // (experts, tokens, fan-out, K, N, a row a route)
    let cases = [
        (8u32, 3u32, 2u32, 2048u32, 96u32, false),
        (8, 2, 4, 768, 64, true),
        (5, 4, 2, 264, 40, false),
        (5, 2, 3, 100, 24, true),
    ];
    for &(experts, tokens, top_k, k, n, per_route) in &cases {
        let routed = tokens * top_k;
        let rows = if per_route { routed } else { tokens };
        let stored = |value: f32| f32::from_bits(value.to_bits() & 0xffff0000);
        let weight = |at: u64| stored((f32::from(noise(at)) - 127.0) * 0.0041);
        let activation = |row: u32, at: u32| {
            stored((f32::from(noise(u64::from(row * k + at) ^ 0xabcd)) - 127.0) * 0.0197)
        };
        let route = |token: u32, slot: u32| (token * 3 + slot * 5 + token / 7) % experts;
        let upload = |bytes: &[u8]| {
            let mut buffer = Buffer::zeroed(&device, bytes.len() as u64).expect("a plane");
            buffer.write(0, bytes).expect("upload");
            buffer
        };
        let bank = upload(
            &(0..u64::from(experts) * u64::from(n) * u64::from(k))
                .flat_map(|at| bf16(weight(at)))
                .collect::<Vec<u8>>(),
        );
        let inputs = upload(
            &(0..rows)
                .flat_map(|row| (0..k).flat_map(move |at| bf16(activation(row, at))))
                .collect::<Vec<u8>>(),
        );
        let routes = upload(
            &(0..tokens)
                .flat_map(|token| (0..top_k).flat_map(move |slot| route(token, slot).to_le_bytes()))
                .collect::<Vec<u8>>(),
        );
        let output_bytes = u64::from(routed) * u64::from(n) * 2;
        let out = upload(&vec![0xa5; output_bytes as usize + 64]);
        let at = |buffer: &Buffer, rows: u32, width: u32, dtype: Dtype| {
            let handle = handles.bind(buffer, 0, buffer.bytes()).expect("bind");
            Tensor::new(handle, rows, width, dtype)
        };
        let y = at(&out, routed, n, Dtype::Bf16);
        let frame = device.frame().expect("frame");
        moe::matmul_select(
            &Sink::new(&device, &frame, &pipelines, &handles),
            at(&inputs, rows, k, Dtype::Bf16),
            at(&bank, experts * n, k, Dtype::Bf16),
            at(&routes, tokens, top_k, Dtype::I32),
            y,
        )
        .expect("the routed matmul fires");
        frame.commit().expect("commit");
        let got = handles.read(y.buf, output_bytes + 64).expect("read");
        assert!(
            got[output_bytes as usize..].iter().all(|&b| b == 0xa5),
            "write beyond the routed rows at K={k}, N={n}"
        );
        for token in 0..tokens {
            for slot in 0..top_k {
                let expert = route(token, slot);
                let input = if per_route {
                    token * top_k + slot
                } else {
                    token
                };
                for col in 0..n {
                    let row = u64::from(expert * n + col) * u64::from(k);
                    let (mut want, mut absolute) = (0.0f64, 0.0f64);
                    for at in 0..k {
                        let product = f64::from(activation(input, at))
                            * f64::from(weight(row + u64::from(at)));
                        want += product;
                        absolute += product.abs();
                    }
                    let offset = (((token * top_k + slot) * n + col) * 2) as usize;
                    let actual = f32::from_bits(
                        u32::from(u16::from_le_bytes([got[offset], got[offset + 1]])) << 16,
                    );
                    assert!(
                        (f64::from(actual) - want).abs()
                            <= 0.008 * want.abs() + 1e-5 + 1e-6 * absolute,
                        "K={k} token={token} slot={slot} col={col}: {actual} vs {want}"
                    );
                }
            }
        }
    }
}
