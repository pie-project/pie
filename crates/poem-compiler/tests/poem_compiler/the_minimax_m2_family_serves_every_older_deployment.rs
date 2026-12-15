//! The MiniMax-M2 family's closure: every older deployment of the
//! `minimax_m2` package is served by the program of its size, gated weight
//! by weight (`gate`) and, where it states one dtype, imported to it as its
//! target (`gate_by_target`); the miniature reads its checkpoints, as
//! released (block FP8) and as ModelOpt exports them, served as stored.

use std::collections::BTreeMap;

use poem_ir::ActQuant;

use crate::equivalence::minimax_m2::{
    M25_MINI, MinimaxM2Layout, minimax_m2_checkpoint, minimax_m2_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const MOVED: [(&str, &str); 3] = [
    ("minimax-m25", "minimax_m25.poem"),
    ("minimax-m27", "minimax_m27.poem"),
    ("minimax-m25-mini", "minimax_m25_mini.poem"),
];

const MINI: &str = "minimax_m25_mini.poem";

/// The release's FP8, against e4m3 activations.
const FP8: [&str; 2] = [
    "minimax-m25-mini-e4m3tile128a8-kv-e4m3",
    "minimax-m25-mini-e4m3tile128a8-kv-bf16",
];

/// ModelOpt's: attention bf16, experts NVFP4 against NVFP4 activations or
/// not.
const MIXES: [&str; 3] = [
    "minimax-m25-mini-bf16-nvfp4a4-kv-e4m3",
    "minimax-m25-mini-bf16-nvfp4a4-kv-bf16",
    "minimax-m25-mini-bf16-nvfp4-kv-bf16",
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "minimax_m2"))
    {
        let id = d.model.id.as_str();
        let entry = moved
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        gate(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
    }
    // Five deployments a size; the ModelOpt mixes are a release's, served
    // as stored, not by a target.
    assert_eq!((weighed, targeted), (15, 6));
}

#[test]
fn the_miniature_reads_its_releases_as_its_older_deployments_do() {
    let dir = Scratch::new("minimax-m2-fp8");
    let src = minimax_m2_checkpoint(dir.path(), &M25_MINI, MinimaxM2Layout::Fp8);
    for deployment in FP8 {
        for alike in [
            gate(deployment, MINI, Some(&src), None),
            gate_by_target(deployment, MINI, Some(&src), None),
            gate_as_stored(deployment, MINI, &src, None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
    let dir = Scratch::new("minimax-m2-modelopt");
    let src = minimax_m2_checkpoint(dir.path(), &M25_MINI, MinimaxM2Layout::ModelOpt);
    for deployment in MIXES {
        for alike in [
            gate(deployment, MINI, Some(&src), None),
            gate_as_stored(deployment, MINI, &src, None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
}

#[test]
fn a_program_declares_its_groups_and_keeps_its_kv_e4m3() {
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.attn.q"], "proj");
    assert_eq!(groups["layers.0.gate"], "experts");
    assert_eq!(groups["layers.0.router"], "router");
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    for ungrouped in ["layers.0.bias", "layers.0.attn.q_norm.w", "final_norm.w"] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
    assert_eq!(program.kv(), Some(poem::Dtype::E4m3));
}

#[test]
fn a_width_stated_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("minimax-m2-misshapen");
    let name = "model.layers.2.self_attn.k_norm.weight";
    let src = minimax_m2_checkpoint_with(dir.path(), &M25_MINI, MinimaxM2Layout::Fp8, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![512];
    });
    let why = gate(FP8[1], MINI, Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(FP8[1], MINI, None, None, |knobs| {
        knobs.act.remove("proj");
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
    let why = gate_with(MIXES[2], MINI, None, None, |knobs| {
        knobs.act.insert("experts".to_string(), ActQuant::Nvfp4);
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    for (layout, deployment, name, shape) in [
        (
            MinimaxM2Layout::Fp8,
            FP8[1],
            "model.layers.1.self_attn.o_proj.weight_scale_inv",
            vec![48, 24],
        ),
        (
            MinimaxM2Layout::Fp8,
            FP8[1],
            "model.layers.1.block_sparse_moe.experts.3.w2.weight_scale_inv",
            vec![24, 24],
        ),
        (
            MinimaxM2Layout::ModelOpt,
            MIXES[1],
            "model.layers.1.block_sparse_moe.experts.3.w1.weight_scale",
            vec![1536, 96],
        ),
        (
            MinimaxM2Layout::ModelOpt,
            MIXES[1],
            "model.layers.1.block_sparse_moe.experts.3.w1.weight",
            vec![1536, 3072],
        ),
    ] {
        let dir = Scratch::new("minimax-m2-misshapen-q");
        let src = minimax_m2_checkpoint_with(dir.path(), &M25_MINI, layout, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(deployment, MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_checkpoint_stored_otherwise_than_its_deployment_serves_is_caught() {
    // bf16 where the deployment serves the release's FP8.
    let dir = Scratch::new("minimax-m2-stored-otherwise");
    let src = minimax_m2_checkpoint(dir.path(), &M25_MINI, MinimaxM2Layout::Bf16);
    let why = gate_as_stored(FP8[1], MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("minimax-m2-stored-two");
    let leg = "model.layers.0.block_sparse_moe.experts.4.w3";
    let src = minimax_m2_checkpoint_with(dir.path(), &M25_MINI, MinimaxM2Layout::ModelOpt, |t| {
        t.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        t.push((format!("{leg}.weight"), vec![1536, 3072], "BF16"));
    });
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}

#[test]
fn experts_read_at_a_dtype_the_release_does_not_keep_are_refused() {
    // The older package's refusal: the release's experts are FP8 or NVFP4,
    // never read at another dtype (the export's attention bf16, so the
    // experts are what is refused).
    let dir = Scratch::new("minimax-m2-refused");
    let src = minimax_m2_checkpoint(dir.path(), &M25_MINI, MinimaxM2Layout::ModelOpt);
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let knobs = poem::star::Knobs {
        weights: Some(poem::Dtype::Bf16),
        ..poem::star::Knobs::default()
    };
    let why = program
        .import(&src, poem::Platform::Cuda, &knobs)
        .unwrap_err()
        .to_string();
    assert!(why.contains("is released FP8 and exported NVFP4"), "{why}");
}
