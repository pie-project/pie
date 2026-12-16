//! The Qwen 3.5 family's programs over the checkpoints its releases store:
//! Transformers' and MLX's spelling, with the tower and without, each read
//! whole and its load planned; a still framed by the markers its tokenizer
//! pins, at the ids the release spells them.

use poem::Dtype;

use crate::equivalence::{
    Layout, Qwen35, Scratch, added_tokens, contract_difference, gate, imported, loads, program,
    qwen35_checkpoint, qwen35_hf, read_of, served,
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
fn qwen35_tiny_reads_its_checkpoint_as_stored_and_at_a_target() {
    let dir = Scratch::new("qwen35-tiny");
    let src = qwen35_hf(dir.path(), &QWEN35_TINY);
    let stored = served("qwen35(size=tiny).poem", &src).unwrap_or_else(|e| panic!("{e}"));
    let contract = loads(&stored, &src).unwrap_or_else(|e| panic!("{e}"));
    // The release spells a GDN's q, k and v in one tensor, and one table,
    // which the head ties to.
    let p = "model.language_model";
    let reads = format!("{:?}", contract.tensors);
    assert!(reads.contains(&format!("{p}.layers.0.linear_attn.in_proj_qkv.weight")));
    assert!(read_of(&contract, "embed").contains(&format!("{p}.embed_tokens.weight")));
    let u4 = imported("qwen35(size=tiny).poem", Dtype::U4g64.into(), &[], None)
        .unwrap_or_else(|e| panic!("{e}"));
    loads(&u4, &src).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_program_against_another_family_s_deployment_is_caught() {
    // The tiny program is no Bonsai: their graphs part at once, told by
    // their first difference while the older package is here and by their
    // digests after it.
    let why = gate(
        "qwen36-27b-bonsai-mini-bf16-kv-bf16",
        "qwen35(size=tiny).poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(
        why.contains("qwen35(size=tiny).poem")
            && (why.contains("differs") || why.contains("the graph is")),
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

/// Qwen 3.5 0.8B drafting by `drafter`, or by none.
fn d0p8b(drafter: Option<&str>) -> String {
    match drafter {
        Some(d) => format!("qwen35(drafter={d},size=d0p8b)"),
        None => "qwen35(size=d0p8b)".to_string(),
    }
}

#[test]
fn qwen35_0p8b_serves_the_tower_its_checkpoint_holds() {
    let dir = Scratch::new("qwen35-d0p8b");
    let src = qwen35_hf(dir.path(), &QWEN35_D0P8B);
    let whole = served("qwen35(size=d0p8b).poem", &src).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(whole.deploy.parts, ["vision"]);
    loads(&whole, &src).unwrap_or_else(|e| panic!("{e}"));
    // The checkpoint holds the tower: the program finds the part in it; and,
    // drafting by itself, that drafter too, which holds no weight.
    let live = program("qwen35(size=d0p8b).poem").live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["vision"]);
    let live = program(&d0p8b(Some("self"))).live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["self", "vision"]);
    // Text alone reads nothing of the tower.
    let text = imported("qwen35(size=d0p8b).poem", Dtype::Bf16.into(), &[], None)
        .unwrap_or_else(|e| panic!("{e}"));
    let contract = loads(&text, &src).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        !contract
            .tensors
            .iter()
            .any(|t| t.name.starts_with("tower."))
    );
}

#[test]
fn a_still_s_markers_are_pinned_at_the_release_s_ids() {
    let program = program("qwen35(size=d0p8b).poem");
    let released = added_tokens("qwen35_added_tokens");
    let (spec, _) = &program.tokenizers()["tokenizer"];
    for marker in ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"] {
        assert_eq!(spec.specials.get(marker), released.get(marker), "{marker}");
        assert!(released.contains_key(marker), "{marker}");
    }
    let knobs = |parts: &[&str]| poem::star::Knobs {
        parts: Some(parts.iter().map(|p| (*p).to_string()).collect()),
        ..poem::star::Knobs::default()
    };
    assert_eq!(program.media(&knobs(&["vision"])).len(), 1);
    assert!(program.media(&knobs(&[])).is_empty(), "no tower, no still");
}

/// The released Qwen 3.5 0.8B, where a machine holds it (the end-to-end
/// suite's sources): its tokenizer reads as the program's spec states, and
/// its checkpoint is read whole, by itself and by the MTP head it ships.
#[test]
#[ignore = "reads the released checkpoint from the end-to-end suite's sources"]
fn qwen35_0p8b_reads_its_release() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let release = std::path::Path::new(&home).join(".cache/pie-e2e/sources/Qwen--Qwen3.5-0.8B");
    let program = program("qwen35(size=d0p8b).poem");
    let (spec, _) = &program.tokenizers()["tokenizer"];
    tokenizer::Tokenizer::from_spec_file(spec, &release.join("tokenizer.json"))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let src = ztensor_compat::index(release.join("model.safetensors-00001-of-00001.safetensors"))
        .unwrap();
    for (parts, drafter) in [
        (&[][..], None),
        (&["vision"], None),
        (&[], Some("mtp")),
        (&["vision"], Some("mtp")),
    ] {
        let d = imported(&d0p8b(drafter), Dtype::Bf16.into(), parts, drafter)
            .unwrap_or_else(|e| panic!("{parts:?} {drafter:?}: {e}"));
        loads(&d, &src).unwrap_or_else(|e| panic!("{parts:?} {drafter:?}: {e}"));
    }
}

#[test]
fn qwen35_0p8b_reads_an_mlx_checkpoint() {
    // MLX's spelling: its norms stored less one, its tower's patch
    // embedding channels last, read through a gather.
    let dir = Scratch::new("qwen35-d0p8b-mlx");
    let src = qwen35_checkpoint(dir.path(), &QWEN35_D0P8B, Layout::Mlx);
    let d = served("qwen35(size=d0p8b).poem", &src).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d.deploy.parts, ["vision"]);
    let contract = loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
    assert!(read_of(&contract, "final_norm.w").contains("Bias"));
    assert!(read_of(&contract, "tower.patch_embed.w").contains("Gather"));
    let hf = Scratch::new("qwen35-d0p8b-mlx-hf");
    let src = qwen35_hf(hf.path(), &QWEN35_D0P8B);
    let d = served("qwen35(size=d0p8b).poem", &src).unwrap_or_else(|e| panic!("{e}"));
    let contract = loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
    assert!(!read_of(&contract, "final_norm.w").contains("Bias"));
}

#[test]
fn qwen35_0p8b_drafts_by_itself_by_mtp_and_by_eagle() {
    // The release holds the MTP head: drafting by itself or by it.
    let dir = Scratch::new("qwen35-d0p8b-mtp");
    let mtp = Qwen35 {
        mtp: true,
        ..QWEN35_D0P8B
    };
    let src = qwen35_hf(dir.path(), &mtp);
    for (parts, drafter) in [
        (&[][..], None),
        (&[], Some("mtp")),
        (&["vision"], Some("mtp")),
    ] {
        let d = imported(&d0p8b(drafter), Dtype::Bf16.into(), parts, drafter)
            .unwrap_or_else(|e| panic!("{parts:?} {drafter:?}: {e}"));
        let contract = loads(&d, &src).unwrap_or_else(|e| panic!("{parts:?} {drafter:?}: {e}"));
        assert_eq!(
            contract.tensors.iter().any(|t| t.name.starts_with("mtp.")),
            drafter.is_some(),
            "{parts:?} {drafter:?}"
        );
    }
    // Each program declares the one drafter its argument names.
    let by_mtp = program(&d0p8b(Some("mtp")));
    assert_eq!(by_mtp.exclusive(), [vec!["mtp"]]);
    let held = by_mtp.live_parts(&src).unwrap();
    assert_eq!(held.into_iter().collect::<Vec<_>>(), ["mtp", "vision"]);
    // A checkpoint shipping MTP's head drafts by it; one asked to, by itself.
    let served = by_mtp.serving_parts(&src, None, None).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["mtp", "vision"]);
    let by_itself = program(&d0p8b(Some("self")));
    let served = by_itself.serving_parts(&src, None, Some("self")).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["self", "vision"]);

    // An EAGLE head merged in under `aux.`.
    let dir = Scratch::new("qwen35-d0p8b-eagle");
    let eagle = Qwen35 {
        eagle: true,
        ..QWEN35_D0P8B
    };
    let src = qwen35_hf(dir.path(), &eagle);
    for parts in [&[][..], &["vision"]] {
        let d = imported(
            &d0p8b(Some("eagle")),
            Dtype::Bf16.into(),
            parts,
            Some("eagle"),
        )
        .unwrap_or_else(|e| panic!("{parts:?}: {e}"));
        let contract = loads(&d, &src).unwrap_or_else(|e| panic!("{parts:?}: {e}"));
        let aux = format!("{:?}", contract.tensors);
        assert!(aux.contains("\"aux."), "{parts:?}: the head is read");
    }
}
