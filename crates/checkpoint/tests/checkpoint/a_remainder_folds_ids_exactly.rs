//! `UnaryOp::Rem`: a table of expert ids folded into a cut's first experts,
//! each id exactly, past what an f32 holds: an i64 table as the signed ids
//! it holds, a u64 one as unsigned.

use checkpoint::contract::{Expr, ModelContract, TensorContract, UnaryOp};
use checkpoint::file::{File, Metadata, RawTensor};
use checkpoint::plan::StorageTarget;
use checkpoint::plan::compile as compile_load_plan;
use checkpoint::types::{CheckpointFormat, DType, Encoding, FileId, TensorId};

/// The 8-byte ids `bytes` (`dtype`, three rows of two) folded modulo
/// `modulus`, as their little-endian words.
fn folded(label: &str, bytes: &[u8], dtype: DType, modulus: u32) -> Vec<[u8; 8]> {
    let dir = std::env::temp_dir().join(format!("pie_rem_{label}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    let metadata = Metadata {
        files: vec![File {
            id: FileId(0),
            path: "model.safetensors".to_string(),
            size_bytes: bytes.len() as u64,
            format: CheckpointFormat::Safetensors,
        }],
        tensors: vec![RawTensor {
            id: TensorId(0),
            name: "tid2eid".to_string(),
            file_id: FileId(0),
            file_offset: 0,
            span_bytes: bytes.len() as u64,
            shape: vec![3, 2],
            encoding: Encoding::Raw(dtype),
            profile: None,
            factors: None,
        }],
    };
    let plan = compile_load_plan(
        &metadata,
        &ModelContract {
            groups: Vec::new(),
            alignment: 1,
            tensors: vec![TensorContract::new(
                "folded",
                Expr::src("tid2eid").unary(UnaryOp::Rem(modulus)),
                vec![3, 2],
                Encoding::Raw(dtype),
            )],
            factors: Default::default(),
        },
        StorageTarget::default(),
    )
    .unwrap();
    let storage = checkpoint::executor::Execution::new(&plan, &dir)
        .run()
        .expect("the remainder executes");
    let words = storage.tensors["folded"].as_chunks::<8>().0.to_vec();
    std::fs::remove_dir_all(&dir).ok();
    words
}

#[test]
fn a_remainder_folds_i64_ids_exactly() {
    let ids: [i64; 6] = [0, 7, 15, 16, 255, (1 << 40) + 3];
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let got: Vec<i64> = folded("i64", &bytes, DType::I64, 16)
        .into_iter()
        .map(i64::from_le_bytes)
        .collect();
    assert_eq!(got, vec![0, 7, 15, 0, 15, 3]);
}

#[test]
fn a_remainder_folds_u64_ids_as_unsigned() {
    // 2^63 + 5 is 3 modulo 10 as a u64; as the i64 its bits spell, 7.
    let ids: [u64; 6] = [0, 9, 10, 99, (1 << 40) + 3, (1 << 63) + 5];
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    let got: Vec<u64> = folded("u64", &bytes, DType::U64, 10)
        .into_iter()
        .map(u64::from_le_bytes)
        .collect();
    assert_eq!(got, vec![0, 9, 0, 9, ((1u64 << 40) + 3) % 10, 3]);
}
