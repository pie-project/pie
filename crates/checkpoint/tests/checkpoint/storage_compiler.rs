use checkpoint::contract::{Expr, ModelContract, Scales, TensorContract, TensorType, UnaryOp};
use checkpoint::file::{File, Metadata, RawTensor};
use checkpoint::plan::compile as compile_load_plan;
use checkpoint::plan::{StorageInstr, StorageTarget, TileMapKind};
use checkpoint::types::{
    Axis, BackendKind, CheckpointFormat, DType, Encoding, FileId, QuantGranularity, QuantScheme,
    QuantSpec, RepackLayout, ScaleForm, TensorId,
};

#[test]
fn storage_compiler_every_case() {
    a_serving_target_refuses_the_encode_a_conversion_target_runs();
    a_coalesced_row_shard_bank_stays_internal_and_keeps_the_members_scales();
    a_sharded_block_scaled_dequant_scales_only_its_own_rank();
    a_padded_head_dim_materializes_zeros_where_no_source_covers();
    a_unary_takes_the_logarithm_of_a_negated_plane();
    the_tiled_repack_is_the_documented_permutation_at_every_shipped_shape();
}

fn a_serving_target_refuses_the_encode_a_conversion_target_runs() {
    let int8 = Encoding::Quant(QuantSpec {
        scheme: QuantScheme::Int8Symmetric,
        logical_dtype: DType::Bf16,
        bits_per_element: 8,
        group_size: 32,
        channel_axis: Some(Axis(1)),
    });
    let mut contract = block_scaled_contract("scales", "s", vec![4, 1]);
    contract.tensors[1] = contract.tensors[1].clone().internal();
    contract.tensors.push(TensorContract::new(
        "w_int8",
        Expr::out("w").cast(int8.clone()),
        vec![4, 32],
        int8,
    ));

    for backend in [
        BackendKind::Cuda,
        BackendKind::Metal,
        BackendKind::Vulkan,
        BackendKind::Wgpu,
        BackendKind::Unknown,
    ] {
        let refused = compile_load_plan(
            &block_scaled_metadata(),
            &contract,
            StorageTarget::for_backend(backend, 0, 1),
        )
        .expect_err("a serving plan does not convert");
        let said = refused.to_string();
        assert!(
            said.contains("ztensor import"),
            "{backend:?} refuses the encode without naming the command that \
             runs it: {said}"
        );
    }

    let converting = compile_load_plan(
        &block_scaled_metadata(),
        &contract,
        StorageTarget {
            tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
            ..StorageTarget::default()
        },
    )
    .expect("conversion still runs it");
    let encodes = converting
        .instrs
        .iter()
        .filter(|instr| {
            matches!(
                instr,
                StorageInstr::TileMap {
                    kind: TileMapKind::Encode,
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        encodes, 1,
        "the conversion plan carries the encode, so `ztensor import` writes \
         the codes the load now insists on"
    );
}

fn a_coalesced_row_shard_bank_stays_internal_and_keeps_the_members_scales() {
    // sixteen same-shape bf16 planes cut on axis 0 are coalesced into one
    // `__pie.row_shard_bank.N` at tp>1; the bank is the compiler's staging
    // buffer and no plan names it, so it must stay internal (backend-cuda's
    // sink refused the published name on the GLM mini), and a member that
    // carried `scaling(...)` must still carry it afterwards
    const N: usize = 16;
    let rows = 8_i64;
    let cols = 4_i64;
    let bytes = (rows * cols * 2) as u64;
    let mut tensors = Vec::new();
    for i in 0..N as u32 {
        tensors.push(sized_raw(
            i,
            &format!("w{i}"),
            u64::from(i) * bytes,
            bytes,
            &[rows, cols],
            DType::Bf16,
        ));
    }
    // verify_plan reads the file back, so the planes need a real backing file
    let dir = std::env::temp_dir().join(format!("pie-row-shard-bank-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    std::fs::write(&path, vec![0u8; (bytes * N as u64) as usize]).unwrap();
    let metadata = Metadata {
        files: vec![File {
            id: FileId(0),
            path: path.to_string_lossy().into_owned(),
            size_bytes: bytes * N as u64,
            format: CheckpointFormat::Safetensors,
        }],
        tensors,
    };
    let scaling = Scales {
        of: "w3".to_string(),
        granularity: QuantGranularity::PerGroup,
        group_size: 2,
        channel_axis: 1,
        form: ScaleForm::Bf16AffineFactors,
    };
    let contract = ModelContract {
        alignment: 256,
        tensors: (0..N)
            .map(|i| {
                let t = TensorContract::new(
                    format!("w{i}"),
                    Expr::src(format!("w{i}")).shard(0),
                    vec![rows, cols],
                    Encoding::Raw(DType::Bf16),
                );
                if i == 3 {
                    t.scaling(scaling.clone())
                } else {
                    t
                }
            })
            .collect(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let target = StorageTarget {
        tp_rank: 1,
        tp_size: 2,
        ..StorageTarget::default()
    };
    let plan = compile_load_plan(&metadata, &contract, target).unwrap();
    let view = checkpoint::verify::ContractView::of(&contract);
    checkpoint::verify::verify_plan(&plan, Some(&view))
        .unwrap_or_else(|violations| panic!("the coalesced plan does not verify: {violations:#?}"));
    let published: Vec<&str> = plan
        .tensors
        .iter()
        .filter(|t| t.visibility == checkpoint::types::Visibility::Public)
        .map(|t| t.name.as_str())
        .collect();
    assert!(
        !published
            .iter()
            .any(|name| name.starts_with("__pie.row_shard_bank")),
        "the bank is published: {published:?}"
    );
    assert!(
        plan.tensors
            .iter()
            .any(|t| t.name.starts_with("__pie.row_shard_bank")),
        "the coalescer did not fire, so this test covers nothing"
    );
}

fn block_scaled_metadata() -> Metadata {
    Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: 256,
            format: CheckpointFormat::Safetensors,
        }],
        tensors: vec![
            sized_raw(0, "w", 0, 64, &[4, 16], DType::U8),
            sized_raw(1, "s", 64, 4, &[4, 1], DType::U8),
        ],
    }
}

fn mxfp4(channel_axis: u8) -> QuantSpec {
    QuantSpec {
        channel_axis: Some(Axis(channel_axis)),
        ..quant(QuantScheme::Mxfp4E2M1E8M0, DType::Bf16)
    }
}

fn block_scaled_contract(factors: &str, from: &str, shape: Vec<i64>) -> ModelContract {
    ModelContract {
        alignment: 256,
        tensors: vec![
            TensorContract::new(
                "scales",
                Expr::src(from).transmute(TensorType {
                    shape: shape.clone(),
                    encoding: Encoding::Raw(DType::E8m0),
                }),
                shape,
                Encoding::Raw(DType::E8m0),
            ),
            TensorContract::new(
                "w",
                Expr::src("w")
                    .transmute(TensorType {
                        shape: vec![4, 32],
                        encoding: Encoding::Quant(mxfp4(1)),
                    })
                    .scale_per_block(Expr::out(factors)),
                vec![4, 32],
                Encoding::Raw(DType::Bf16),
            ),
        ],
        groups: Vec::new(),
        factors: Default::default(),
    }
}

fn a_sharded_block_scaled_dequant_scales_only_its_own_rank() {
    let contract = ModelContract {
        alignment: 256,
        tensors: vec![
            TensorContract::new(
                "scales",
                Expr::src("s")
                    .transmute(TensorType {
                        shape: vec![4, 1],
                        encoding: Encoding::Raw(DType::E8m0),
                    })
                    .shard(0),
                vec![4, 1],
                Encoding::Raw(DType::E8m0),
            ),
            TensorContract::new(
                "w",
                Expr::src("w")
                    .transmute(TensorType {
                        shape: vec![4, 32],
                        encoding: Encoding::Quant(mxfp4(1)),
                    })
                    .shard(0)
                    .scale_per_block(Expr::out("scales")),
                vec![4, 32],
                Encoding::Raw(DType::Bf16),
            ),
        ],
        groups: Vec::new(),
        factors: Default::default(),
    };
    let target = StorageTarget {
        tp_size: 2,
        tp_rank: 1,
        ..StorageTarget::default()
    };
    let plan = compile_load_plan(&block_scaled_metadata(), &contract, target)
        .expect("a sharded block-scaled dequant should compile");

    let scale = plan
        .instrs
        .iter()
        .find_map(|instr| match instr {
            StorageInstr::TileMap {
                kind: TileMapKind::Scale,
                source,
                inputs,
                transform,
                ..
            } => Some((source.clone(), inputs.clone(), transform.clone())),
            _ => None,
        })
        .unwrap_or_else(|| panic!("no Scale instruction: {:#?}", plan.instrs));
    let (source, inputs, transform) = scale;
    assert_eq!(transform.scale_blocks, vec![1, 32]);
    assert_eq!(inputs.len(), 1, "the one operand is the factors");
    let source = source.expect("rank 1's rows are contiguous, so they stay a source read");
    assert_eq!(
        source.span_bytes, 32,
        "only rank 1's half of the packed bytes is read"
    );
    let out = plan
        .tensors
        .iter()
        .find(|tensor| tensor.name == "w")
        .expect("the contract publishes 'w'");
    assert_eq!(
        out.shape,
        vec![2, 32],
        "the output is this rank's rows, dequantized"
    );
}

fn raw(id: u32, name: &str, offset: u64, shape: &[i64], dtype: DType) -> RawTensor {
    RawTensor {
        id: TensorId(id),
        name: name.to_string(),
        file_id: FileId(0),
        file_offset: offset,
        span_bytes: 8,
        shape: shape.to_vec(),
        encoding: Encoding::Raw(dtype),
        profile: None,
        factors: None,
    }
}

fn sized_raw(
    id: u32,
    name: &str,
    offset: u64,
    span_bytes: u64,
    shape: &[i64],
    dtype: DType,
) -> RawTensor {
    RawTensor {
        span_bytes,
        ..raw(id, name, offset, shape, dtype)
    }
}

fn quant(scheme: QuantScheme, dtype: DType) -> QuantSpec {
    QuantSpec {
        scheme,
        logical_dtype: dtype,
        bits_per_element: scheme.default_bits(),
        group_size: scheme.default_group_size(),
        channel_axis: None,
    }
}

fn a_padded_head_dim_materializes_zeros_where_no_source_covers() {
    let dir = std::env::temp_dir().join(format!("pie_fill_replay_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let snapshot = dir.join("model.safetensors");

    let source: Vec<u8> = (0..32).map(|i| (i as u8) | 0x80).collect();
    std::fs::write(&snapshot, &source).unwrap();

    let metadata = Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: source.len() as u64,
            format: CheckpointFormat::Safetensors,
        }],
        tensors: vec![RawTensor {
            id: TensorId(0),
            name: "q_proj.weight".to_string(),
            file_id: FileId(0),
            file_offset: 0,
            span_bytes: 32,
            shape: vec![4, 4],
            encoding: Encoding::Raw(DType::Bf16),
            profile: None,
            factors: None,
        }],
    };
    let contract = ModelContract {
        groups: Vec::new(),
        alignment: 1,
        tensors: vec![TensorContract::new(
            "q_proj.weight",
            Expr::concat(
                1,
                vec![
                    Expr::src("q_proj.weight"),
                    Expr::fill(0.0, TensorType::raw(vec![4, 1], DType::Bf16)),
                ],
            ),
            vec![4, 5],
            Encoding::Raw(DType::Bf16),
        )],
        factors: Default::default(),
    };

    let plan = compile_load_plan(&metadata, &contract, StorageTarget::default()).unwrap();
    let storage = checkpoint::executor::Execution::new(&plan, &dir)
        .run()
        .expect("the padded plan does not execute");
    let got = storage.tensors.get("q_proj.weight").expect("materialized");

    assert_eq!(got.len(), 40, "four rows of five bf16 elements");
    for row in 0..4 {
        let at = row * 10;
        assert_eq!(
            &got[at..at + 8],
            &source[row * 8..row * 8 + 8],
            "row {row} did not get its source bytes"
        );
        assert_eq!(
            &got[at + 8..at + 10],
            &[0, 0],
            "row {row}'s padded column is not zero"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

fn negative_plane(dir: &std::path::Path, values: &[f32]) -> Metadata {
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
    Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: bytes.len() as u64,
            format: CheckpointFormat::Safetensors,
        }],
        tensors: vec![RawTensor {
            id: TensorId(0),
            name: "ssm_a".to_string(),
            file_id: FileId(0),
            file_offset: 0,
            span_bytes: bytes.len() as u64,
            shape: vec![values.len() as i64],
            encoding: Encoding::Raw(DType::F32),
            profile: None,
            factors: None,
        }],
    }
}

fn neg_ln_contract() -> ModelContract {
    ModelContract {
        groups: Vec::new(),
        alignment: 1,
        tensors: vec![TensorContract::new(
            "a_log",
            Expr::src("ssm_a").unary(UnaryOp::NegLn),
            vec![4],
            Encoding::Raw(DType::F32),
        )],
        factors: Default::default(),
    }
}

fn a_unary_takes_the_logarithm_of_a_negated_plane() {
    let dir = std::env::temp_dir().join(format!("pie_unary_{}", std::process::id()));
    let stored = [-1.294_096_f32, -0.131_171, -0.119_433, -0.567_561];
    let metadata = negative_plane(&dir, &stored);

    let plan = compile_load_plan(&metadata, &neg_ln_contract(), StorageTarget::default()).unwrap();
    let storage = checkpoint::executor::Execution::new(&plan, &dir)
        .run()
        .expect("the unary plan executes");
    let got = storage.tensors.get("a_log").expect("materialized");

    let read: Vec<f32> = got
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    for (at, (&raw, &want)) in stored
        .iter()
        .zip([0.257_812_f32, -2.031_253, -2.125, -0.566_407].iter())
        .enumerate()
    {
        assert!(
            (read[at] - want).abs() < 1e-4,
            "element {at}: ln(-{raw}) read as {} not {want}",
            read[at]
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

const TILED_ROWS: [(usize, usize); 4] = [(32, 1024), (1024, 2048), (7168, 1024), (1024, 3584)];

fn tiled_codes(dir: &std::path::Path, rows: usize, k: usize) -> Metadata {
    let mut bytes = vec![0u8; rows * k / 2];
    let mut state = 0x2545_f491_4f6c_dd1d_u64 ^ (rows as u64) << 32 ^ k as u64;
    for byte in &mut bytes {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *byte = (state >> 24) as u8;
    }
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
    Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: bytes.len() as u64,
            format: CheckpointFormat::Safetensors,
        }],
        tensors: vec![RawTensor {
            id: TensorId(0),
            name: "proj".to_string(),
            file_id: FileId(0),
            file_offset: 0,
            span_bytes: bytes.len() as u64,
            shape: vec![rows as i64, k as i64],
            encoding: tiled_u4(),
            profile: None,
            factors: None,
        }],
    }
}

fn tiled_u4() -> Encoding {
    Encoding::Quant(
        QuantSpec {
            scheme: QuantScheme::MlxAffineU4,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: 64,
            channel_axis: Some(Axis(1)),
        }
        .normalized(),
    )
}

fn the_tiled_repack_is_the_documented_permutation_at_every_shipped_shape() {
    const BAND: usize = 16;
    const STEP: usize = 64;
    for (rows, k) in TILED_ROWS {
        let dir = std::env::temp_dir().join(format!("pie_tiled_{}_{rows}x{k}", std::process::id()));
        let metadata = tiled_codes(&dir, rows, k);
        let banded = rows.div_ceil(BAND) * BAND;
        let contract = ModelContract {
            groups: Vec::new(),
            alignment: 1,
            tensors: vec![TensorContract::new(
                "proj.tiled",
                Expr::src("proj").repack(
                    RepackLayout::TiledAffineU4Weight,
                    TensorType::new(vec![banded as i64, k as i64], tiled_u4()),
                ),
                vec![banded as i64, k as i64],
                tiled_u4(),
            )],
            factors: Default::default(),
        };

        let plan = compile_load_plan(
            &metadata,
            &contract,
            StorageTarget {
                tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
                ..StorageTarget::default()
            },
        )
        .unwrap_or_else(|err| panic!("{rows}x{k}: the repack plan compiles: {err}"));
        let storage = checkpoint::executor::Execution::new(&plan, &dir)
            .run()
            .unwrap_or_else(|err| panic!("{rows}x{k}: the repack executes: {err}"));
        let got = storage
            .tensors
            .get("proj.tiled")
            .unwrap_or_else(|| panic!("{rows}x{k}: materialized"));

        let source = std::fs::read(dir.join("model.safetensors")).unwrap();
        let row_bytes = k / 2;
        assert_eq!(
            got.len(),
            banded * row_bytes,
            "{rows}x{k}: the placed plane is the banded rectangle"
        );
        assert_ne!(
            &got[..source.len()],
            &source[..],
            "{rows}x{k}: the placed plane is the source verbatim -- no repack ran"
        );

        let mut seen = vec![0u8; rows * k];
        let mut back = vec![0u8; rows * k];
        let quad = STEP / BAND;
        let quads = (k / BAND) / quad;
        let mut at = 0usize;
        for b in 0..banded / BAND {
            for kq in 0..quads {
                for lane in 0..32usize {
                    for word in 0..quad {
                        let kt = kq * quad + word;
                        let k_base = kt * BAND + 2 * (lane % 4);
                        let res = u32::from_le_bytes(
                            got[at * 4..at * 4 + 4].try_into().expect("four bytes"),
                        );
                        at += 1;
                        for s in 0..4usize {
                            let col = b * BAND + lane / 4 + usize::from(s >= 2) * 8;
                            for h in 0..2usize {
                                if col >= rows {
                                    continue;
                                }
                                let kk = k_base + usize::from(s % 2 == 1) * 8 + h;
                                let flat = col * k + kk;
                                back[flat] = ((res >> (4 * (s + 4 * h))) & 0xF) as u8;
                                seen[flat] += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            at * 4,
            got.len(),
            "{rows}x{k}: the word walk covers the placed plane exactly"
        );
        if let Some(flat) = seen.iter().position(|&n| n != 1) {
            panic!(
                "{rows}x{k}: code at (n {}, k {}) is written {} times, not once",
                flat / k,
                flat % k,
                seen[flat]
            );
        }
        for flat in 0..rows * k {
            let byte = source[flat / 2];
            let want = if flat % 2 == 0 { byte & 0xF } else { byte >> 4 };
            assert_eq!(
                back[flat],
                want,
                "{rows}x{k}: code at (n {}, k {}) came back as {} not {want}",
                flat / k,
                flat % k,
                back[flat]
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
