//! The Qwen 3 MoE family as programs (`models/lib/qwen3_moe.poem`, an entry
//! a size): every older deployment of the `qwen3_moe` package served by its
//! size's program, gated weight by weight and, where it states one dtype,
//! imported to it; a release's layouts (bf16, Qwen's block FP8, ModelOpt's
//! NVFP4, mlx_lm's stacked experts and mlx-community's 4-bit) read into the
//! older contracts and served as stored; and a program that computes,
//! quantizes, reads or stores otherwise caught.

use checkpoint::plan::{CONVERT_TILE_MAP_MASK, StorageTarget, compile};
use poem::Platform;
use poem_compiler::catalog::Deployment;
use poem_ir::ActQuant;

use crate::equivalence::qwen::{Qwen, QwenLayout, closure, qwen_checkpoint, qwen_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 9] = [
    ("qwen3-30b-a3b", "qwen3_30b_a3b.poem"),
    ("qwen3-30b-a3b-2507", "qwen3_30b_a3b_2507.poem"),
    ("qwen3-30b-a3b-mini", "qwen3_30b_a3b_mini.poem"),
    ("qwen3-235b-a22b", "qwen3_235b_a22b.poem"),
    ("qwen3-235b-a22b-2507", "qwen3_235b_a22b_2507.poem"),
    (
        "qwen3-235b-a22b-2507-mini",
        "qwen3_235b_a22b_2507_mini.poem",
    ),
    ("qwen3-coder-480b-a35b", "qwen3_coder_480b_a35b.poem"),
    (
        "qwen3-coder-480b-a35b-mini",
        "qwen3_coder_480b_a35b_mini.poem",
    ),
    ("qwen3-coder-30b-a3b", "qwen3_coder_30b_a3b.poem"),
];

const ENTRY: &str = "qwen3_30b_a3b_mini.poem";

/// The miniature's dimensions: four layers, sixteen experts, at 30B-A3B's
/// widths.
const MINI: Qwen = Qwen {
    vocab: 151_936,
    hidden: 2048,
    layers: 4,
    q_heads: 32,
    kv_heads: 4,
    head_dim: 128,
    inter: 768,
    tied: false,
    biased: false,
    qk_norm: true,
    experts: Some(16),
    mtp: false,
    prefix: "model.",
};

/// ModelOpt's NVFP4: experts against NVFP4 activations, against bf16 ones,
/// and the projections NVFP4 too.
const NVFP4: [&str; 3] = [
    "qwen3-30b-a3b-mini-nvfp4-nvfp4a4-kv-bf16",
    "qwen3-30b-a3b-mini-nvfp4-nvfp4a4-kv-e4m3",
    "qwen3-30b-a3b-mini-nvfp4-nvfp4-kv-bf16",
];

#[test]
fn every_older_qwen3_moe_deployment_is_served_by_its_size_s_program() {
    assert_eq!(closure("qwen3_moe", &MOVED), (60, 33));
}

#[test]
fn a_release_reads_into_the_older_contracts() {
    let cases: [(QwenLayout, &[&str]); 3] = [
        (QwenLayout::Hf, &["qwen3-30b-a3b-mini-bf16-kv-bf16"]),
        (
            QwenLayout::BlockFp8,
            &[
                "qwen3-30b-a3b-mini-e4m3tile128a8-kv-bf16",
                "qwen3-30b-a3b-mini-e4m3tile128a8-kv-e4m3",
            ],
        ),
        (QwenLayout::Nvfp4, &NVFP4),
    ];
    for (layout, deployments) in cases {
        let dir = Scratch::new("qwen3-moe");
        let src = qwen_checkpoint(dir.path(), &MINI, layout);
        for deployment in deployments {
            let alike = gate(deployment, ENTRY, Some(&src), None)
                .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            let alike = gate_as_stored(deployment, ENTRY, &src, None)
                .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            if layout != QwenLayout::Nvfp4 {
                let alike = gate_by_target(deployment, ENTRY, Some(&src), None)
                    .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
}

#[test]
fn an_mlx_conversion_reads_as_the_older_deployments_do() {
    // The 30B-A3B's own u4g64 deployment: its experts stacked under
    // `switch_mlp`, bf16 imported to 4-bit, or mlx-community's 4-bit as stored.
    let a3b = Qwen {
        layers: 48,
        experts: Some(128),
        ..MINI
    };
    let entry = "qwen3_30b_a3b.poem";
    let deployment = "qwen3-30b-a3b-u4g64-kv-bf16";
    let dir = Scratch::new("qwen3-moe-mlx");
    let src = qwen_checkpoint(dir.path(), &a3b, QwenLayout::Mlx);
    for alike in [
        gate(deployment, entry, Some(&src), None),
        gate_by_target(deployment, entry, Some(&src), None),
    ] {
        assert!(alike.unwrap_or_else(|e| panic!("{e}")).contract);
    }
    let dir = Scratch::new("qwen3-moe-mlx-u4");
    let src = qwen_checkpoint(dir.path(), &a3b, QwenLayout::MlxU4);
    let alike = gate(deployment, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_routed_program_declares_its_groups() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY,
    )
    .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.gate"], "experts");
    assert_eq!(groups["layers.0.down"], "experts");
    assert_eq!(groups["layers.0.router"], "router");
    assert_eq!(groups["layers.0.attn.q"], "proj");
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    assert!(!groups.contains_key("final_norm.w"));
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    // NVFP4 experts read against bf16 activations where the deployment
    // quantizes them to NVFP4.
    let why = gate_with(NVFP4[0], ENTRY, None, None, |knobs| {
        knobs.act.remove("experts");
    })
    .unwrap_err();
    assert!(why.contains(ENTRY), "{why}");
    // And quantized where it reads them as they are.
    let why = gate_with(NVFP4[2], ENTRY, None, None, |knobs| {
        knobs.act.insert("experts".to_string(), ActQuant::Nvfp4);
    })
    .unwrap_err();
    assert!(why.contains(ENTRY), "{why}");
}

#[test]
fn a_wrong_width_in_the_entry_is_caught() {
    // The 2507's program turns at another theta than the original's.
    let why = gate(
        "qwen3-30b-a3b-bf16-kv-bf16",
        "qwen3_30b_a3b_2507.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen3_30b_a3b_2507.poem"), "{why}");
    let dir = Scratch::new("qwen3-moe-misshapen");
    let src = qwen_checkpoint_with(dir.path(), &MINI, QwenLayout::Hf, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == "model.layers.1.mlp.experts.5.down_proj.weight")
            .unwrap();
        held.1 = vec![2048, 512];
    });
    // One expert's leg of the stacked bank is short: its load does not
    // plan, the bank's bytes not filling its extents.
    let why = gate("qwen3-30b-a3b-mini-bf16-kv-bf16", ENTRY, Some(&src), None).unwrap_err();
    assert!(
        why.contains(ENTRY) && why.contains("layers.1.down"),
        "{why}"
    );
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "model.layers.0.mlp.experts.3.up_proj";
    for (name, shape, layout, deployment) in [
        (
            format!("{p}.weight"),
            vec![768, 2048],
            QwenLayout::Nvfp4,
            NVFP4[0],
        ),
        (
            format!("{p}.weight_scale"),
            vec![768, 64],
            QwenLayout::Nvfp4,
            NVFP4[0],
        ),
        (
            format!("{p}.weight_scale_2"),
            vec![2],
            QwenLayout::Nvfp4,
            NVFP4[0],
        ),
        (
            format!("{p}.weight_scale_inv"),
            vec![3, 16],
            QwenLayout::BlockFp8,
            "qwen3-30b-a3b-mini-e4m3tile128a8-kv-e4m3",
        ),
    ] {
        let dir = Scratch::new("qwen3-moe-plane");
        let src = qwen_checkpoint_with(dir.path(), &MINI, layout, |tensors| {
            let held = tensors.iter_mut().find(|t| t.0 == name).unwrap();
            held.1 = shape.clone();
        });
        let why = gate(deployment, ENTRY, Some(&src), None).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("qwen3-moe-otherwise");
    let src = qwen_checkpoint(dir.path(), &MINI, QwenLayout::Hf);
    for deployment in [NVFP4[0], "qwen3-30b-a3b-mini-e4m3tile128a8-kv-e4m3"] {
        let why = gate_as_stored(deployment, ENTRY, &src, None).unwrap_err();
        assert!(why.contains(ENTRY), "{deployment}: {why}");
    }
}

#[test]
fn a_bank_whose_legs_are_stored_at_two_dtypes_is_refused() {
    // One expert's leg plain bf16 among NVFP4 ones.
    let dir = Scratch::new("qwen3-moe-two");
    let leg = "model.layers.0.mlp.experts.3.up_proj";
    let src = qwen_checkpoint_with(dir.path(), &MINI, QwenLayout::Nvfp4, |tensors| {
        tensors.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        tensors.push((format!("{leg}.weight"), vec![768, 2048], "BF16"));
    });
    let why = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY,
    )
    .unwrap()
    .stored_precisions(&src)
    .unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}

/// A release whose experts are stored at another plain float than the bf16
/// its banks are joined at is refused, naming the leg and its dtype, before
/// any byte is read: f16 is as wide as bf16, and its bytes would land as
/// other values.
#[test]
fn a_bank_whose_legs_are_stored_f32_or_f16_is_refused_by_name() {
    let compiled = |stored: &'static str| {
        let dir = Scratch::new("qwen3-moe-wide");
        let src = qwen_checkpoint_with(dir.path(), &MINI, QwenLayout::Hf, |tensors| {
            for t in tensors.iter_mut() {
                t.2 = stored;
            }
        });
        let program = poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            ENTRY,
        )
        .unwrap();
        let contract = Deployment::of_program(program, "default", &src, None, None, 1, 1)
            .unwrap_or_else(|e| panic!("stored {stored}: {e}"))
            .contract(&src, Platform::Cuda)
            .unwrap_or_else(|e| panic!("stored {stored}: {e}"));
        let metadata = checkpoint::file::read::parse_metadata(dir.path()).unwrap();
        let target = StorageTarget {
            tile_map_mask: CONVERT_TILE_MAP_MASK,
            ..StorageTarget::default()
        };
        compile(&metadata, &contract, target)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    compiled("BF16").expect("the bf16 release compiles");
    for (stored, named) in [("F32", "stored F32"), ("F16", "stored F16")] {
        let why = compiled(stored).expect_err(stored);
        assert!(
            why.contains("model.layers.0.mlp.experts.0.") && why.contains(named),
            "{why}"
        );
    }
}
