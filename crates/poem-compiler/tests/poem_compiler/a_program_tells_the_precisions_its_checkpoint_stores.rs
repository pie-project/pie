//! A program serving a checkpoint as it is stored tells each weight's
//! precision from what the checkpoint holds (`Program::stored_precisions`),
//! not from what is asked: a release's bf16, MLX's affine codes, ModelOpt's
//! NVFP4 and FP8, each served so.

use poem::Dtype;

use crate::equivalence::{
    Layout, Qwen35, Scratch, loads, program, qwen35_checkpoint, qwen35_checkpoint_with, served,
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

#[test]
fn a_release_s_bf16_is_served_as_bf16() {
    let dir = Scratch::new("stored-bf16");
    let src = qwen35_checkpoint(dir.path(), &D0P8B, Layout::Hf);
    let d = served("qwen35(drafter=mtp,size=d0p8b).poem", &src).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(d.deploy.weights, [Dtype::Bf16]);
    assert_eq!(d.deploy.parts, ["vision"]);
    assert_eq!(d.deploy.drafter.as_deref(), Some("mtp"));
    loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn mlx_s_affine_codes_are_served_as_u4g64() {
    // Its projections 4-bit, its router and shared gate 8-bit.
    let text = Qwen35 {
        vision: None,
        mtp: false,
        ..D0P8B
    };
    for (entry, c) in [
        ("qwen35(size=d0p8b).poem", &text),
        ("qwen36_35b_a3b_mini.poem", &A3B_MINI),
    ] {
        let dir = Scratch::new("stored-mlx");
        let src = qwen35_checkpoint(dir.path(), c, Layout::MlxU4);
        let stored = program(entry).stored_precisions(&src).unwrap();
        assert_eq!(
            stored["layers.3.attn.o_proj"].dtype,
            Dtype::U4g64,
            "{entry}"
        );
        if c.routed.is_some() {
            assert_eq!(stored["layers.0.mlp.router"].dtype, Dtype::U8g64);
        }
        let d = served(entry, &src).unwrap_or_else(|e| panic!("{entry}: {e}"));
        loads(&d, &src).unwrap_or_else(|e| panic!("{entry}: {e}"));
    }
}

#[test]
fn modelopt_s_mix_is_served_weight_by_weight() {
    let dir = Scratch::new("stored-modelopt");
    let src = qwen35_checkpoint(dir.path(), &A3B_MINI, Layout::ModelOpt);
    let stored = program("qwen36_35b_a3b_mini.poem")
        .stored_precisions(&src)
        .unwrap();
    assert_eq!(stored["layers.0.mlp.gate"].dtype, Dtype::Nvfp4);
    assert_eq!(stored["layers.0.mlp.shared.up"].dtype, Dtype::Nvfp4);
    assert_eq!(stored["layers.3.attn.o_proj"].dtype, Dtype::E4m3tile128);
    assert_eq!(stored["layers.0.mlp.router"].dtype, Dtype::Bf16);
    // A weight stating its own dtype holds it, whatever is stored.
    assert!(!stored.contains_key("layers.0.gdn.norm"));
    let d = served("qwen36_35b_a3b_mini.poem", &src).unwrap_or_else(|e| panic!("{e}"));
    loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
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
