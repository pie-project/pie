//! The Qwen 2.5 family as programs (`models/lib/qwen25.poem`, an entry a
//! size): every older deployment of the `qwen25` package served by its
//! size's program, gated weight by weight and imported to its one dtype; a
//! release's layouts read into the older contracts and served as stored;
//! and a program that computes, reads or stores otherwise caught.

use crate::equivalence::qwen::{Qwen, QwenLayout, closure, qwen_checkpoint, qwen_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 10] = [
    ("qwen25-0.5b", "qwen25_0p5b.poem"),
    ("qwen25-1.5b", "qwen25_1p5b.poem"),
    ("r1-distill-qwen-1.5b", "r1_distill_qwen_1p5b.poem"),
    ("qwen25-3b", "qwen25_3b.poem"),
    ("qwen25-7b", "qwen25_7b.poem"),
    ("qwen25-14b", "qwen25_14b.poem"),
    ("qwen25-32b", "qwen25_32b.poem"),
    ("qwen25-72b", "qwen25_72b.poem"),
    ("qwen25-mini", "qwen25_mini.poem"),
    ("qwen25-sim", "qwen25_sim.poem"),
];

const D0P5B: Qwen = Qwen {
    vocab: 151_936,
    hidden: 896,
    layers: 24,
    q_heads: 14,
    kv_heads: 2,
    head_dim: 64,
    inter: 4864,
    tied: true,
    biased: true,
    qk_norm: false,
    experts: None,
    mtp: false,
    prefix: "model.",
};

const D7B: Qwen = Qwen {
    vocab: 152_064,
    hidden: 3584,
    layers: 28,
    q_heads: 28,
    kv_heads: 4,
    head_dim: 128,
    inter: 18944,
    tied: false,
    ..D0P5B
};

const R1_DISTILL: Qwen = Qwen {
    vocab: 151_936,
    hidden: 1536,
    layers: 28,
    q_heads: 12,
    kv_heads: 2,
    head_dim: 128,
    inter: 8960,
    tied: false,
    ..D0P5B
};

#[test]
fn every_older_qwen25_deployment_is_served_by_its_size_s_program() {
    assert_eq!(closure("qwen25", &MOVED), (33, 33));
}

#[test]
fn a_release_reads_into_the_older_contracts() {
    let cases: [(&str, &Qwen, QwenLayout, &[&str]); 4] = [
        (
            "qwen25_0p5b.poem",
            &D0P5B,
            QwenLayout::Hf,
            &[
                "qwen25-0.5b-bf16-kv-bf16",
                "qwen25-0.5b-bf16-kv-e4m3",
                "qwen25-0.5b-u4g64-kv-bf16",
            ],
        ),
        (
            "qwen25_7b.poem",
            &D7B,
            QwenLayout::Hf,
            &["qwen25-7b-bf16-kv-bf16", "qwen25-7b-u4g64-kv-bf16"],
        ),
        (
            "qwen25_7b.poem",
            &D7B,
            QwenLayout::BlockFp8,
            &["qwen25-7b-e4m3tile128a8-kv-e4m3"],
        ),
        (
            "qwen25_7b.poem",
            &D7B,
            QwenLayout::ChannelFp8,
            &["qwen25-7b-e4m3g128a8-kv-e4m3"],
        ),
    ];
    for (entry, c, layout, deployments) in cases {
        let dir = Scratch::new("qwen25");
        let src = qwen_checkpoint(dir.path(), c, layout);
        for deployment in deployments {
            let alike = gate(deployment, entry, Some(&src), None)
                .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            if layout == QwenLayout::Hf {
                let alike = gate_by_target(deployment, entry, Some(&src), None)
                    .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
            if layout != QwenLayout::Hf || !deployment.contains("u4g64") {
                let alike = gate_as_stored(deployment, entry, &src, None)
                    .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
}

#[test]
fn r1_distill_reads_its_layout_as_its_older_deployment_does() {
    let dir = Scratch::new("r1-distill");
    let src = qwen_checkpoint(dir.path(), &R1_DISTILL, QwenLayout::Hf);
    let entry = "r1_distill_qwen_1p5b.poem";
    let deployment = "r1-distill-qwen-1.5b-bf16-kv-bf16";
    for alike in [
        gate(deployment, entry, Some(&src), None),
        gate_by_target(deployment, entry, Some(&src), None),
        gate_as_stored(deployment, entry, &src, None),
    ] {
        let alike = alike.unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{alike:?}");
    }
}

/// The released DeepSeek-R1-Distill-Qwen-1.5B, where a machine holds it
/// (the end-to-end suite's sources): its tokenizer reads as the program's
/// spec states, and its checkpoint into the older deployment's contract.
#[test]
#[ignore = "reads the released checkpoint from the end-to-end suite's sources"]
fn r1_distill_reads_its_release_as_its_older_deployment_does() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let release = std::path::Path::new(&home)
        .join(".cache/pie-e2e/sources/deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B");
    let entry = "r1_distill_qwen_1p5b.poem";
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap();
    let (spec, _) = &program.tokenizers()["tokenizer"];
    tokenizer::Tokenizer::from_spec_file(spec, &release.join("tokenizer.json"))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let src = ztensor_compat::index(release.join("model.safetensors")).unwrap();
    let deployment = "r1-distill-qwen-1.5b-bf16-kv-bf16";
    for alike in [
        gate(deployment, entry, Some(&src), None),
        gate_as_stored(deployment, entry, &src, None),
    ] {
        assert!(alike.unwrap_or_else(|e| panic!("{e}")).contract);
    }
}

#[test]
fn a_wrong_width_in_the_entry_is_caught() {
    // The 0.5B's program against the 1.5B's deployment: every width differs.
    let why = gate("qwen25-1.5b-bf16-kv-bf16", "qwen25_0p5b.poem", None, None).unwrap_err();
    assert!(why.contains("qwen25_0p5b.poem"), "{why}");
    // And the checkpoint a width short: the import names the tensor.
    let dir = Scratch::new("qwen25-misshapen");
    let src = qwen_checkpoint_with(dir.path(), &D0P5B, QwenLayout::Hf, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == "model.layers.3.mlp.up_proj.weight")
            .unwrap();
        held.1 = vec![4800, 896];
    });
    let why = gate(
        "qwen25-0.5b-bf16-kv-bf16",
        "qwen25_0p5b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("up_proj"), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let deployment = "qwen25-7b-e4m3tile128a8-kv-e4m3";
    let why = gate_with(deployment, "qwen25_7b.poem", None, None, |knobs| {
        knobs.act.get_or_insert_default().remove("proj");
    })
    .unwrap_err();
    assert!(why.contains("qwen25_7b.poem"), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "model.layers.2.self_attn.o_proj";
    for (name, shape, layout, deployment) in [
        (
            format!("{p}.weight_scale_inv"),
            vec![14, 14],
            QwenLayout::BlockFp8,
            "qwen25-7b-e4m3tile128a8-kv-e4m3",
        ),
        (
            format!("{p}.weight"),
            vec![3584, 1792],
            QwenLayout::BlockFp8,
            "qwen25-7b-e4m3tile128a8-kv-e4m3",
        ),
        (
            format!("{p}.weight_scale"),
            vec![1792, 1],
            QwenLayout::ChannelFp8,
            "qwen25-7b-e4m3g128a8-kv-e4m3",
        ),
    ] {
        let dir = Scratch::new("qwen25-plane");
        let src = qwen_checkpoint_with(dir.path(), &D7B, layout, |tensors| {
            let held = tensors.iter_mut().find(|t| t.0 == name).unwrap();
            held.1 = shape.clone();
        });
        let why = gate(deployment, "qwen25_7b.poem", Some(&src), None).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("qwen25-otherwise");
    let src = qwen_checkpoint(dir.path(), &D7B, QwenLayout::Hf);
    for deployment in ["qwen25-7b-u4g64-kv-bf16", "qwen25-7b-e4m3tile128a8-kv-e4m3"] {
        let why = gate_as_stored(deployment, "qwen25_7b.poem", &src, None).unwrap_err();
        assert!(why.contains("qwen25_7b.poem"), "{deployment}: {why}");
    }
}

#[test]
fn a_projection_stored_bf16_among_fp8_ones_is_caught() {
    // Qwen 2.5 reads each weight from one leg, so no weight's legs can
    // differ; one projection stored bf16 in an FP8 release is served bf16
    // as stored, which the FP8 deployment does not.
    let dir = Scratch::new("qwen25-two");
    let leg = "model.layers.2.self_attn.o_proj";
    let src = qwen_checkpoint_with(dir.path(), &D7B, QwenLayout::BlockFp8, |tensors| {
        tensors.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        tensors.push((format!("{leg}.weight"), vec![3584, 3584], "BF16"));
    });
    let why = gate_as_stored(
        "qwen25-7b-e4m3tile128a8-kv-e4m3",
        "qwen25_7b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen25_7b.poem"), "{why}");
}
