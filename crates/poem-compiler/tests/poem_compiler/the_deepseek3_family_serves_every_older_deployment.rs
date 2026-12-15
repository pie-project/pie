//! The DeepSeek-V3 family's closure: every older deployment of the
//! `deepseek3` package is served by the program of its size, gated weight
//! by weight (`gate`) and, where it states one dtype, imported to it as its
//! target (`gate_by_target`); the miniatures read their checkpoints, bf16
//! and the release's block FP8, served as stored. On an e4m3 kv the latent
//! rows are one fp8 row a token (`state(..., by_kv = ...)`).

use std::collections::BTreeMap;

use crate::equivalence::deepseek3::{
    Deepseek3Layout, V3_MINI, V32_MINI, deepseek3_checkpoint, deepseek3_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const MOVED: [(&str, &str); 5] = [
    ("deepseek-v3", "deepseek_v3.poem"),
    ("deepseek-r1", "deepseek_r1.poem"),
    ("deepseek-v3.2", "deepseek_v3p2.poem"),
    ("deepseek-v3-mini", "deepseek_v3_mini.poem"),
    ("deepseek-v3.2-mini", "deepseek_v3p2_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "deepseek3"))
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
    // Five deployments a full size, four a miniature; those keeping the
    // projections bf16 beside u4 experts state two dtypes, which an import
    // to one target is not.
    assert_eq!((weighed, targeted), (23, 18));
}

#[test]
fn the_miniatures_read_their_checkpoints_as_their_older_deployments_do() {
    for (id, entry, c) in [
        ("deepseek-v3-mini", "deepseek_v3_mini.poem", &V3_MINI),
        ("deepseek-v3.2-mini", "deepseek_v3p2_mini.poem", &V32_MINI),
    ] {
        for (layout, stored) in [
            (Deepseek3Layout::Bf16, "bf16"),
            (Deepseek3Layout::Fp8, "e4m3tile128a8"),
        ] {
            let dir = Scratch::new("deepseek3");
            let src = deepseek3_checkpoint(dir.path(), c, layout);
            for weights in ["bf16", "u4g64", "bf16-u4g64", "e4m3tile128a8"] {
                let deployment = format!("{id}-{weights}-kv-bf16");
                // The release's FP8 widens to whatever a deployment reads
                // plainly; bf16 is no FP8 a deployment keeps.
                if layout == Deepseek3Layout::Bf16 && weights == "e4m3tile128a8" {
                    continue;
                }
                let alike =
                    gate(&deployment, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
                if !weights.contains('-') {
                    let alike = gate_by_target(&deployment, entry, Some(&src), None)
                        .unwrap_or_else(|e| panic!("{e}"));
                    assert!(alike.contract, "{deployment}: {alike:?}");
                }
                if weights == stored {
                    let alike = gate_as_stored(&deployment, entry, &src, None)
                        .unwrap_or_else(|e| panic!("{e}"));
                    assert!(alike.contract, "{deployment}: {alike:?}");
                }
            }
        }
    }
}

#[test]
fn an_e4m3_kv_packs_the_latent_into_one_fp8_row() {
    // The older deployment's fp8 rows, the program's by its kv knob.
    for deployment in [
        "deepseek-v3.2-e4m3tile128a8-kv-e4m3",
        "deepseek-v3-e4m3tile128a8-kv-e4m3",
    ] {
        let entry = if deployment.contains("v3.2") {
            "deepseek_v3p2.poem"
        } else {
            "deepseek_v3.poem"
        };
        gate(deployment, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        // The same program on a bf16 kv is no e4m3 deployment.
        let why = gate_with(deployment, entry, None, None, |knobs| {
            knobs.kv = Some(poem::Dtype::Bf16);
        })
        .unwrap_err();
        assert!(why.contains(entry), "{why}");
    }
}

#[test]
fn a_program_lays_out_its_groups() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "deepseek_v3p2_mini.poem",
    )
    .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.attn.q_a_proj"], "proj");
    assert_eq!(groups["layers.0.attn.indexer.q_proj"], "proj");
    assert_eq!(groups["layers.0.mlp.gate"], "proj");
    assert_eq!(groups["layers.1.mlp.shared.down"], "proj");
    assert_eq!(groups["layers.1.mlp.up"], "experts");
    // Weights stating their dtype are in no group.
    for ungrouped in [
        "embed",
        "head",
        "layers.0.attn.kv_b_proj",
        "layers.1.mlp.router",
        "layers.0.attn.indexer.weights_proj",
    ] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn a_v3_program_against_a_v3_2_deployment_is_caught() {
    // No indexer where the deployment ranks its keys.
    let why = gate(
        "deepseek-v3.2-mini-bf16-kv-bf16",
        "deepseek_v3_mini.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("deepseek_v3_mini.poem"), "{why}");
}

#[test]
fn a_width_stated_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("deepseek3-misshapen");
    let name = "model.layers.2.self_attn.kv_a_layernorm.weight";
    let src = deepseek3_checkpoint_with(dir.path(), &V3_MINI, Deepseek3Layout::Bf16, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![256];
    });
    let why = gate(
        "deepseek-v3-mini-bf16-kv-bf16",
        "deepseek_v3_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(
        "deepseek-v3-mini-e4m3tile128a8-kv-bf16",
        "deepseek_v3_mini.poem",
        None,
        None,
        |knobs| {
            knobs.act.remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains("deepseek_v3_mini.poem"), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    for (name, shape) in [
        (
            "model.layers.0.self_attn.q_b_proj.weight_scale_inv",
            vec![4, 4],
        ),
        (
            "model.layers.2.mlp.experts.5.down_proj.weight_scale_inv",
            vec![8, 8],
        ),
        (
            "model.layers.2.mlp.experts.5.down_proj.weight",
            vec![2048, 512],
        ),
    ] {
        let dir = Scratch::new("deepseek3-misshapen-q");
        let src = deepseek3_checkpoint_with(dir.path(), &V3_MINI, Deepseek3Layout::Fp8, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "deepseek-v3-mini-e4m3tile128a8-kv-bf16",
            "deepseek_v3_mini.poem",
            Some(&src),
            None,
        )
        .expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_checkpoint_served_as_the_release_s_fp8_is_caught() {
    let dir = Scratch::new("deepseek3-stored-otherwise");
    let src = deepseek3_checkpoint(dir.path(), &V3_MINI, Deepseek3Layout::Bf16);
    let why = gate_as_stored(
        "deepseek-v3-mini-e4m3tile128a8-kv-bf16",
        "deepseek_v3_mini.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("deepseek_v3_mini.poem"), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("deepseek3-stored-two");
    let leg = "model.layers.1.mlp.experts.3.gate_proj.weight";
    let src = deepseek3_checkpoint_with(dir.path(), &V3_MINI, Deepseek3Layout::Fp8, |t| {
        t.retain(|t| !t.0.starts_with(leg));
        t.push((leg.to_string(), vec![1024, 2048], "BF16"));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "deepseek_v3_mini.poem",
    )
    .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
