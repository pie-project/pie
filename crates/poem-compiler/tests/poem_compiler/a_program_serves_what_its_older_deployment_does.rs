//! The equivalence gate run on the programs that replace the catalog's
//! older packages, one deployment each, and on itself: a program that
//! computes or reads otherwise is caught, by the lane or the tensor field
//! that differs.

use crate::equivalence::{Qwen35, Scratch, contract_difference, gate, qwen35_hf};

const QWEN35_TINY: Qwen35 = Qwen35 {
    vocab: 248_320,
    hidden: 256,
    layers: 4,
    attn_every: 4,
    q_heads: 4,
    kv_heads: 2,
    head_dim: 64,
    k_heads: 4,
    v_heads: 8,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 512,
    tied: true,
};

#[test]
fn qwen35_tiny_serves_as_its_older_deployment_does() {
    let dir = Scratch::new("qwen35-tiny");
    let src = qwen35_hf(dir.path(), &QWEN35_TINY);
    let alike = gate("qwen35-tiny-u4g64-kv-bf16", "qwen35_tiny.poem", Some(&src))
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
    assert!(alike.lanes >= 1);
}

#[test]
fn a_program_against_another_deployment_is_caught() {
    // The tiny program is no 0.8B: their graphs part at once.
    let why = gate("qwen35-d0.8b-bf16-kv-bf16", "qwen35_tiny.poem", None).unwrap_err();
    assert!(
        why.contains("qwen35_tiny.poem") && why.contains("differs"),
        "{why}"
    );
}

#[test]
fn a_contract_that_reads_otherwise_is_named_by_its_first_field() {
    use checkpoint::contract::{Expr, ModelContract, TensorContract};
    use checkpoint::types::{DType, Encoding};
    let tensor = |name: &str, from: &str, rows: i64| {
        TensorContract::new(
            name.to_string(),
            Expr::Src(from.to_string()),
            vec![rows, 16],
            Encoding::Raw(DType::Bf16),
        )
    };
    let contract = |tensors| ModelContract {
        alignment: 256,
        tensors,
        groups: vec![],
    };
    let a = contract(vec![tensor("embed", "e", 64), tensor("head", "h", 64)]);
    // Listed in another order: the same.
    let b = contract(vec![tensor("head", "h", 64), tensor("embed", "e", 64)]);
    assert_eq!(contract_difference(&a, &b), None);
    let c = contract(vec![
        tensor("embed", "e", 64),
        tensor("head", "lm_head", 64),
    ]);
    let how = contract_difference(&a, &c).unwrap();
    assert!(how.starts_with("contract.tensors[head].expr"), "{how}");
    let d = contract(vec![tensor("embed", "e", 64)]);
    let how = contract_difference(&a, &d).unwrap();
    assert_eq!(
        how,
        "contract.tensors[head]: held by the older deployment only"
    );
}
