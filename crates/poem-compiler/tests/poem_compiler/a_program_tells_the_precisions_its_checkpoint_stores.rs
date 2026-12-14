//! A program serving a checkpoint as it is stored tells each weight's
//! precision from what the checkpoint holds (`Program::stored_precisions`),
//! not from the deployment: a release's bf16, MLX's affine codes, ModelOpt's
//! NVFP4 and FP8. Gated so, each older deployment serving its checkpoint as
//! stored reads alike.

use crate::equivalence::{
    Layout, Qwen35, Scratch, added_tokens, gate_as_stored, qwen35_checkpoint,
    qwen35_checkpoint_with,
};

const D0P8B: Qwen35 = Qwen35 {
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
    mtp: true,
    eagle: false,
    routed: None,
    dflash: None,
};

const A3B_MINI: Qwen35 = Qwen35 {
    vocab: 248_320,
    hidden: 2048,
    layers: 5,
    attn_every: 4,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    k_heads: 16,
    v_heads: 32,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 512,
    tied: false,
    vision: None,
    mtp: false,
    eagle: false,
    routed: Some((16, 512)),
    dflash: None,
};

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap()
}

#[test]
fn a_release_s_bf16_serves_as_its_bf16_deployments_do() {
    let ids = added_tokens("qwen35_added_tokens");
    let dir = Scratch::new("stored-bf16");
    let src = qwen35_checkpoint(dir.path(), &D0P8B, Layout::Hf);
    for deployment in [
        "qwen35-d0.8b-bf16-kv-bf16",
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "qwen35-d0.8b-mtp-bf16-kv-bf16",
        "qwen35-d0.8b-vision-mtp-bf16-kv-bf16",
    ] {
        let alike = gate_as_stored(deployment, "qwen35_d0p8b.poem", &src, Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn mlx_s_affine_codes_serve_as_the_u4g64_deployments_do() {
    // Its projections 4-bit, its router and shared gate 8-bit.
    let text = Qwen35 {
        vision: None,
        mtp: false,
        ..D0P8B
    };
    for (entry, c, deployment) in [
        ("qwen35_d0p8b.poem", &text, "qwen35-d0.8b-u4g64-kv-bf16"),
        (
            "qwen36_35b_a3b_mini.poem",
            &A3B_MINI,
            "qwen36-35b-a3b-mini-u4g64-kv-bf16",
        ),
    ] {
        let dir = Scratch::new("stored-mlx");
        let src = qwen35_checkpoint(dir.path(), c, Layout::MlxU4);
        let alike = gate_as_stored(deployment, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn modelopt_s_mix_serves_as_its_deployments_do() {
    let dir = Scratch::new("stored-modelopt");
    let src = qwen35_checkpoint(dir.path(), &A3B_MINI, Layout::ModelOpt);
    let stored = program("qwen36_35b_a3b_mini.poem")
        .stored_precisions(&src)
        .unwrap();
    assert_eq!(stored["layers.0.mlp.gate"].dtype, poem::Dtype::Nvfp4);
    assert_eq!(stored["layers.0.mlp.shared.up"].dtype, poem::Dtype::Nvfp4);
    assert_eq!(
        stored["layers.3.attn.o_proj"].dtype,
        poem::Dtype::E4m3tile128
    );
    assert_eq!(stored["layers.0.mlp.router"].dtype, poem::Dtype::Bf16);
    // A weight stating its own dtype holds it, whatever is stored.
    assert!(!stored.contains_key("layers.0.gdn.norm"));
    for deployment in [
        "qwen36-35b-a3b-mini-bf16-nvfp4-e4m3tile128a8-kv-e4m3",
        "qwen36-35b-a3b-mini-bf16-nvfp4-e4m3tile128a8-kv-bf16",
        "qwen36-35b-a3b-mini-bf16-nvfp4a4-e4m3tile128a8-kv-e4m3",
    ] {
        let alike = gate_as_stored(deployment, "qwen36_35b_a3b_mini.poem", &src, None)
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn a_checkpoint_stored_otherwise_than_its_deployment_serves_is_caught() {
    // bf16 where the deployment serves 4-bit codes: an import's to make.
    let dir = Scratch::new("stored-otherwise");
    let text = Qwen35 {
        vision: None,
        mtp: false,
        ..D0P8B
    };
    let src = qwen35_checkpoint(dir.path(), &text, Layout::Hf);
    let why = gate_as_stored(
        "qwen35-d0.8b-u4g64-kv-bf16",
        "qwen35_d0p8b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen35_d0p8b.poem"), "{why}");
}

#[test]
fn a_weight_whose_legs_are_stored_at_two_dtypes_is_refused() {
    // One expert's leg plain bf16 among NVFP4 ones.
    let dir = Scratch::new("stored-two");
    let leg = "model.language_model.layers.0.mlp.experts.3.up_proj";
    let src = qwen35_checkpoint_with(dir.path(), &A3B_MINI, Layout::ModelOpt, |tensors| {
        tensors.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        tensors.push((format!("{leg}.weight"), vec![512, 2048], "BF16"));
    });
    let why = program("qwen36_35b_a3b_mini.poem")
        .stored_precisions(&src)
        .unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}

#[test]
fn a_checkpoint_no_format_reads_tells_no_precision() {
    let dir = Scratch::new("stored-none");
    let src = qwen35_checkpoint_with(dir.path(), &A3B_MINI, Layout::Hf, |tensors| {
        for t in tensors.iter_mut() {
            t.0 = format!("elsewhere.{}", t.0);
        }
    });
    let why = program("qwen36_35b_a3b_mini.poem")
        .stored_precisions(&src)
        .unwrap_err();
    assert!(format!("{why:#}").contains("no format"), "{why:#}");
}

/// Where the end-to-end suite's sources are at hand: the released 0.8B
/// served as stored, by itself and by its MTP head.
#[test]
#[ignore = "reads the released checkpoint from the end-to-end suite's sources"]
fn the_released_0p8b_serves_as_stored_as_its_bf16_deployments_do() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let release = std::path::Path::new(&home).join(".cache/pie-e2e/sources/Qwen--Qwen3.5-0.8B");
    let src = ztensor_compat::index(release.join("model.safetensors-00001-of-00001.safetensors"))
        .unwrap();
    let ids = added_tokens("qwen35_added_tokens");
    for deployment in [
        "qwen35-d0.8b-bf16-kv-bf16",
        "qwen35-d0.8b-vision-bf16-kv-bf16",
        "qwen35-d0.8b-mtp-bf16-kv-bf16",
        "qwen35-d0.8b-vision-mtp-bf16-kv-bf16",
    ] {
        let alike = gate_as_stored(deployment, "qwen35_d0p8b.poem", &src, Some(&ids))
            .unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}
