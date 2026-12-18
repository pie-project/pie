use checkpoint::contract::{Expr, GroupContract, ModelContract, TensorContract};
use checkpoint::file::{File, Metadata, RawTensor};
use checkpoint::plan::{StorageInstr, StorageTarget, compile};
use checkpoint::types::{BackendKind, CheckpointFormat, DType, Encoding, FileId, TensorId};

const EXPERTS: u32 = 4;
const ROWS: i64 = 8;
const COLS: i64 = 16;

fn target() -> StorageTarget {
    StorageTarget {
        backend: BackendKind::Cuda,
        tile_map_mask: checkpoint::plan::CUDA_TILE_MAP_MASK,
        ..StorageTarget::default()
    }
}

fn tensor(id: u32, name: &str, offset: u64, shape: &[i64]) -> RawTensor {
    let span = shape.iter().product::<i64>() as u64 * DType::Bf16.bytes_ceil();
    RawTensor {
        id: TensorId(id),
        name: name.to_string(),
        file_id: FileId(0),
        file_offset: offset,
        span_bytes: span,
        shape: shape.to_vec(),
        encoding: Encoding::Raw(DType::Bf16),
        profile: None,
        factors: None,
    }
}

fn checkpoint(tensors: Vec<RawTensor>) -> Metadata {
    let size = tensors
        .iter()
        .map(|t| t.file_offset + t.span_bytes)
        .max()
        .unwrap_or(0);
    Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: size,
            format: CheckpointFormat::Safetensors,
        }],
        tensors,
    }
}

fn fused_checkpoint() -> Metadata {
    checkpoint(vec![tensor(
        0,
        "experts.bank",
        0,
        &[EXPERTS as i64, ROWS, COLS],
    )])
}

fn named_checkpoint() -> Metadata {
    let span = (ROWS * COLS) as u64 * DType::Bf16.bytes_ceil();
    checkpoint(
        (0..EXPERTS)
            .map(|e| {
                tensor(
                    e,
                    &format!("experts.{e}.w"),
                    u64::from(e) * span,
                    &[ROWS, COLS],
                )
            })
            .collect(),
    )
}

fn group(expr: Expr) -> GroupContract {
    GroupContract {
        name: "experts".to_string(),
        arity: EXPERTS,
        tensors: vec![TensorContract::new(
            "w",
            expr,
            vec![ROWS, COLS],
            Encoding::Raw(DType::Bf16),
        )],
    }
}

fn banded(expr: Expr) -> GroupContract {
    let mut g = group(expr);
    g.tensors[0].shape = Some(vec![1, ROWS, COLS]);
    g
}

fn contract(group: GroupContract) -> ModelContract {
    ModelContract {
        alignment: 256,
        tensors: Vec::new(),
        groups: vec![group],
        factors: Default::default(),
    }
}

#[test]
fn groups_every_case() {
    a_selected_band_of_a_fused_bank_is_one_plan_and_a_table_of_offsets();
    both_spellings_of_a_group_compile_to_the_same_program();
    an_instance_that_reads_past_its_file_is_rejected();
    a_group_composes_with_a_shard();
}

fn a_selected_band_of_a_fused_bank_is_one_plan_and_a_table_of_offsets() {
    let expr = Expr::src("experts.bank").select(0, 1, 1);
    let plan = compile(&fused_checkpoint(), &contract(banded(expr)), target()).unwrap();

    assert_eq!(plan.tensors.len(), 0, "a group publishes nothing resident");
    assert_eq!(plan.groups.len(), 1);
    let group = &plan.groups[0];
    assert_eq!(group.name, "experts");
    assert_eq!(group.arity, EXPERTS);
    assert_eq!(group.bindings.len(), EXPERTS as usize);

    let band = (ROWS * COLS) as u64 * DType::Bf16.bytes_ceil();
    for (index, binding) in group.bindings.iter().enumerate() {
        assert_eq!(binding.len(), 1, "index {index} reads once");
        assert_eq!(binding[0].tensor_id, TensorId(0));
        assert_eq!(binding[0].file_offset, index as u64 * band);
    }

    assert!(
        group
            .plan
            .instrs
            .iter()
            .any(|i| matches!(i, StorageInstr::Finalize { name, .. } if name == "w")),
        "{:#?}",
        group.plan.instrs
    );
}

fn both_spellings_of_a_group_compile_to_the_same_program() {
    let fused = compile(
        &fused_checkpoint(),
        &contract(banded(Expr::src("experts.bank").select(0, 1, 1))),
        target(),
    )
    .unwrap();
    let named = compile(
        &named_checkpoint(),
        &contract(group(Expr::src_indexed("experts.{}.w"))),
        target(),
    )
    .unwrap();

    let fused_buffers = &fused.groups[0].plan.buffers;
    let named_buffers = &named.groups[0].plan.buffers;
    assert_eq!(fused_buffers.len(), named_buffers.len());
    for (fused, named) in fused_buffers.iter().zip(named_buffers) {
        assert_eq!(
            (
                fused.id,
                fused.tensor,
                fused.bytes,
                fused.alignment,
                fused.temporary,
                fused.persistent_offset,
                fused.scratch_offset,
                &fused.ty.encoding,
            ),
            (
                named.id,
                named.tensor,
                named.bytes,
                named.alignment,
                named.temporary,
                named.persistent_offset,
                named.scratch_offset,
                &named.ty.encoding,
            ),
            "the same tensor needs the same buffer either way"
        );
        assert_eq!(
            fused.ty.element_count().unwrap(),
            named.ty.element_count().unwrap(),
            "and the two ranks describe the same elements"
        );
    }
    assert_eq!(fused.groups[0].plan.memory, named.groups[0].plan.memory);
}

fn on_disk(mut meta: Metadata, tag: &str) -> (Metadata, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("pie-loader-groups-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    std::fs::write(&path, vec![0u8; meta.files[0].size_bytes as usize]).unwrap();
    meta.files[0].path = path.to_string_lossy().into_owned();
    (meta, dir)
}

fn an_instance_that_reads_past_its_file_is_rejected() {
    use checkpoint::verify::verify_plan;

    let (meta, dir) = on_disk(named_checkpoint(), "past-end");
    let mut plan = compile(
        &meta,
        &contract(group(Expr::src_indexed("experts.{}.w"))),
        target(),
    )
    .unwrap();
    let last = plan.groups[0].bindings.last_mut().unwrap();
    last[0].file_offset = 1 << 40;

    let violations = verify_plan(&plan, None).unwrap_err();
    let text = violations
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ");
    assert!(text.contains("index 3"), "{text}");
    let _ = std::fs::remove_dir_all(dir);
}

fn a_group_composes_with_a_shard() {
    let expr = Expr::src_indexed("experts.{}.w").shard(0);
    let contract = ModelContract {
        alignment: 256,
        tensors: Vec::new(),
        groups: vec![GroupContract {
            name: "experts".to_string(),
            arity: EXPERTS,
            tensors: vec![TensorContract::new(
                "w",
                expr,
                vec![ROWS, COLS],
                Encoding::Raw(DType::Bf16),
            )],
        }],
        factors: Default::default(),
    };
    let rank1 = StorageTarget {
        tp_rank: 1,
        tp_size: 2,
        ..target()
    };
    let plan = compile(&named_checkpoint(), &contract, rank1).unwrap();

    let half = (ROWS / 2 * COLS) as u64 * DType::Bf16.bytes_ceil();
    let span = (ROWS * COLS) as u64 * DType::Bf16.bytes_ceil();
    for (index, binding) in plan.groups[0].bindings.iter().enumerate() {
        assert_eq!(binding[0].tensor_id, TensorId(index as u32));
        assert_eq!(binding[0].file_offset, index as u64 * span + half);
    }
}
