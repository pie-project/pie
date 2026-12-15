//! The equivalence gate run on the programs that replace the catalog's
//! older packages, one deployment each, and on itself: a program that
//! computes or reads otherwise is caught, by the lane or the tensor field
//! that differs.

use crate::equivalence::{
    Layout, Qwen35, Scratch, added_tokens, contract_difference, gate, gate_with, qwen35_checkpoint,
    qwen35_hf,
};

pub(crate) const QWEN35_TINY: Qwen35 = Qwen35 {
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
    vision: None,
    mtp: false,
    eagle: false,
    routed: None,
    dflash: None,
};

#[test]
fn qwen35_tiny_serves_as_its_older_deployment_does() {
    let dir = Scratch::new("qwen35-tiny");
    let src = qwen35_hf(dir.path(), &QWEN35_TINY);
    let alike = gate(
        "qwen35-tiny-u4g64-kv-bf16",
        "qwen35_tiny.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
    assert!(alike.lanes >= 1);
}

#[test]
fn a_program_against_another_deployment_is_caught() {
    // The tiny program is no 0.8B: their graphs part at once.
    let why = gate("qwen35-d0.8b-bf16-kv-bf16", "qwen35_tiny.poem", None, None).unwrap_err();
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

pub(crate) const QWEN35_D0P8B: Qwen35 = Qwen35 {
    vocab: 248_320,
    hidden: 1024,
    layers: 24,
    attn_every: 4,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 256,
    k_heads: 16,
    v_heads: 16,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 3584,
    tied: true,
    vision: Some((12, 768, 3072)),
    mtp: false,
    eagle: false,
    routed: None,
    dflash: None,
};

#[test]
fn qwen35_0p8b_serves_as_its_older_deployments_do_with_its_tower_and_without() {
    let dir = Scratch::new("qwen35-d0p8b");
    let src = qwen35_hf(dir.path(), &QWEN35_D0P8B);
    let ids = added_tokens("qwen35_added_tokens");
    let text = gate(
        "qwen35-d0.8b-bf16-kv-bf16",
        "qwen35_d0p8b.poem",
        Some(&src),
        Some(&ids),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(text.contract && text.media.is_empty(), "{text:?}");
    let vision = gate(
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "qwen35_d0p8b.poem",
        Some(&src),
        Some(&ids),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(vision.contract, "{vision:?}");
    assert_eq!(vision.media, ["vision"]);
    // The checkpoint holds the tower: the program finds the part in it, and
    // drafting by itself, which holds no weight.
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen35_d0p8b.poem",
    )
    .unwrap();
    let live = program.live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["self", "vision"]);
}

#[test]
fn a_program_serving_without_the_tower_its_deployment_serves_is_caught() {
    let why = gate_with(
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "qwen35_d0p8b.poem",
        None,
        Some(&added_tokens("qwen35_added_tokens")),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_marker_pinned_off_the_release_s_id_is_caught() {
    let mut ids = added_tokens("qwen35_added_tokens");
    ids.insert("<|image_pad|>".to_string(), 1);
    let why = gate(
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "qwen35_d0p8b.poem",
        None,
        Some(&ids),
    )
    .unwrap_err();
    assert!(
        why.contains("\"<|image_pad|>\" is pinned at 248056 and the release spells it at Some(1)"),
        "{why}"
    );
}

/// The released Qwen 3.5 0.8B, where a machine holds it (the end-to-end
/// suite's sources): its tokenizer reads as the program's spec states, and
/// its checkpoint into the older deployment's contract.
#[test]
#[ignore = "reads the released checkpoint from the end-to-end suite's sources"]
fn qwen35_0p8b_reads_its_release_as_its_older_deployment_does() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let release = std::path::Path::new(&home).join(".cache/pie-e2e/sources/Qwen--Qwen3.5-0.8B");
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen35_d0p8b.poem",
    )
    .unwrap();
    let (spec, _) = &program.tokenizers()["tokenizer"];
    tokenizer::Tokenizer::from_spec_file(spec, &release.join("tokenizer.json"))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let src = ztensor_compat::index(release.join("model.safetensors-00001-of-00001.safetensors"))
        .unwrap();
    let ids = added_tokens("qwen35_added_tokens");
    // The release ships its MTP head: drafting by it reads it.
    for deployment in [
        "qwen35-d0.8b-bf16-kv-bf16",
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "qwen35-d0.8b-mtp-bf16-kv-bf16",
        "qwen35-d0.8b-vision-mtp-bf16-kv-bf16",
    ] {
        let alike = gate(deployment, "qwen35_d0p8b.poem", Some(&src), Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn qwen35_0p8b_reads_an_mlx_checkpoint_as_its_older_deployments_do() {
    // MLX's spelling: its norms stored less one, its tower's patch
    // embedding channels last, read through a gather.
    let dir = Scratch::new("qwen35-d0p8b-mlx");
    let src = qwen35_checkpoint(dir.path(), &QWEN35_D0P8B, Layout::Mlx);
    let ids = added_tokens("qwen35_added_tokens");
    for deployment in [
        "qwen35-d0.8b-bf16-kv-bf16",
        "qwen35-d0.8b-vision-bf16-kv-bf16",
    ] {
        let alike = gate(deployment, "qwen35_d0p8b.poem", Some(&src), Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn qwen35_0p8b_drafts_as_its_older_deployments_do_by_itself_by_mtp_and_by_eagle() {
    let ids = added_tokens("qwen35_added_tokens");
    // The release holds the MTP head: drafting by itself or by it.
    let dir = Scratch::new("qwen35-d0p8b-mtp");
    let mtp = Qwen35 {
        mtp: true,
        ..QWEN35_D0P8B
    };
    let src = qwen35_hf(dir.path(), &mtp);
    for deployment in [
        "qwen35-d0.8b-bf16-kv-bf16",
        "qwen35-d0.8b-mtp-bf16-kv-bf16",
        "qwen35-d0.8b-vision-mtp-bf16-kv-bf16",
    ] {
        let alike = gate(deployment, "qwen35_d0p8b.poem", Some(&src), Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "qwen35_d0p8b.poem",
    )
    .unwrap();
    assert_eq!(program.exclusive(), [vec!["mtp", "eagle", "self"]]);
    let held = program.live_parts(&src).unwrap();
    assert_eq!(
        held.into_iter().collect::<Vec<_>>(),
        ["mtp", "self", "vision"]
    );
    // A checkpoint shipping MTP's head drafts by it; one asked to, by itself.
    let served = program.serving_parts(&src, None, None).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["mtp", "vision"]);
    let served = program.serving_parts(&src, None, Some("self")).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["self", "vision"]);
    let served = program.serving_parts(&src, None, Some("mtp")).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["mtp", "vision"]);

    // An EAGLE head merged in under `aux.`.
    let dir = Scratch::new("qwen35-d0p8b-eagle");
    let eagle = Qwen35 {
        eagle: true,
        ..QWEN35_D0P8B
    };
    let src = qwen35_hf(dir.path(), &eagle);
    for deployment in [
        "qwen35-d0.8b-eagle-bf16-kv-bf16",
        "qwen35-d0.8b-vision-eagle-bf16-kv-bf16",
    ] {
        let alike = gate(deployment, "qwen35_d0p8b.poem", Some(&src), Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn a_program_drafting_otherwise_than_its_deployment_is_caught() {
    // Served by itself where the deployment drafts by MTP.
    let why = gate_with(
        "qwen35-d0.8b-mtp-bf16-kv-bf16",
        "qwen35_d0p8b.poem",
        None,
        None,
        |knobs| {
            let parts = knobs.parts.get_or_insert_with(Default::default);
            parts.remove("mtp");
            parts.insert("self".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
