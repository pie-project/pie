//! The GLM-4.5 family's closure: every older deployment of the `glm4`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, where it states one dtype, imported to it as its target
//! (`gate_by_target`); the miniatures read their checkpoints, as released
//! and as ModelOpt exports them, served as stored (`gate_as_stored`).

use std::collections::BTreeMap;

use poem_ir::ActQuant;

use crate::equivalence::glm4::{Glm4, Glm4Layout, glm4_checkpoint, glm4_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each model id and the entry serving it.
const MOVED: [(&str, &str); 6] = [
    ("glm47", "glm47.poem"),
    ("glm47-mini", "glm47_mini.poem"),
    ("glm46", "glm46.poem"),
    ("glm45", "glm45.poem"),
    ("glm45-air", "glm45_air.poem"),
    ("glm45-air-mini", "glm45_air_mini.poem"),
];

/// GLM-4.7's miniature: three dense layers and two routed, sixteen experts.
const GLM47_MINI: Glm4 = Glm4 {
    vocab: 151_552,
    hidden: 5120,
    layers: 5,
    q_heads: 96,
    kv_heads: 8,
    head_dim: 128,
    qk_norm: true,
    experts: 16,
    inter: 1536,
    shared_inter: 1536,
    dense_layers: 3,
    dense_inter: 12288,
};

/// GLM-4.5-Air's: one dense layer and three routed, no q/k norms.
const AIR_MINI: Glm4 = Glm4 {
    vocab: 151_552,
    hidden: 4096,
    layers: 4,
    q_heads: 96,
    kv_heads: 8,
    head_dim: 128,
    qk_norm: false,
    experts: 16,
    inter: 1408,
    shared_inter: 1408,
    dense_layers: 1,
    dense_inter: 10944,
};

/// ModelOpt's mixes: attention bf16, experts NVFP4 against NVFP4
/// activations or not, the dense MLPs and the shared expert NVFP4.
const MIXES: [&str; 3] = [
    "bf16-nvfp4a4-nvfp4-kv-bf16",
    "bf16-nvfp4a4-nvfp4-kv-e4m3",
    "bf16-nvfp4-nvfp4-kv-bf16",
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in crate::equivalence::retired::older_of("glm4") {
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
    // The older package's 28 deployments; its 16 ModelOpt mixes are a
    // release's, served as stored, not by a target.
    assert_eq!((weighed, targeted), (28, 10));
}

#[test]
fn the_miniatures_read_their_releases_as_their_older_deployments_do() {
    for (id, entry, c) in [
        ("glm47-mini", "glm47_mini.poem", &GLM47_MINI),
        ("glm45-air-mini", "glm45_air_mini.poem", &AIR_MINI),
    ] {
        let dir = Scratch::new("glm4-hf");
        let src = glm4_checkpoint(dir.path(), c, Glm4Layout::Hf);
        let bf16 = format!("{id}-bf16-kv-bf16");
        for check in [gate, gate_by_target] {
            let alike = check(&bf16, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{bf16}: {alike:?}");
        }
        let alike = gate_as_stored(&bf16, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{bf16}: {alike:?}");

        let dir = Scratch::new("glm4-modelopt");
        let src = glm4_checkpoint(dir.path(), c, Glm4Layout::ModelOpt);
        for mix in MIXES {
            let deployment = format!("{id}-{mix}");
            for alike in [
                gate(&deployment, entry, Some(&src), None),
                gate_as_stored(&deployment, entry, &src, None),
            ] {
                let alike = alike.unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
}

#[test]
fn a_program_lays_out_its_groups() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "glm47_mini.poem",
    )
    .unwrap();
    let groups = program.groups();
    // A biased projection by its materialized weight.
    assert_eq!(groups["layers.0.attn.q.w"], "proj");
    // The adapted output projection, by the path its weight is named by.
    assert_eq!(groups["layers.0.attn.o"], "proj");
    assert_eq!(groups["layers.0.mlp.gate"], "mlp");
    assert_eq!(groups["layers.3.mlp.gate"], "experts");
    assert_eq!(groups["layers.3.mlp.shared.down"], "mlp");
    assert_eq!(groups["layers.3.mlp.router"], "router");
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    for ungrouped in ["final_norm.w", "layers.0.attn_norm.w", "layers.3.mlp.bias"] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn a_size_stated_otherwise_than_its_deployment_is_caught() {
    // The Air's program is no 4.7: their widths part at once.
    let why = gate("glm47-mini-bf16-kv-bf16", "glm45_air_mini.poem", None, None).unwrap_err();
    assert!(why.contains("glm45_air_mini.poem"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_naming_the_tensor() {
    let dir = Scratch::new("glm4-misshapen");
    let name = "model.layers.1.self_attn.k_proj.weight";
    let src = glm4_checkpoint_with(dir.path(), &GLM47_MINI, Glm4Layout::Hf, |tensors| {
        let held = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        held.1 = vec![512, 5120];
    });
    let why = gate(
        "glm47-mini-bf16-kv-bf16",
        "glm47_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(
        "glm47-mini-bf16-nvfp4a4-nvfp4-kv-bf16",
        "glm47_mini.poem",
        None,
        None,
        |knobs| {
            knobs.act.get_or_insert_default().remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains("glm47_mini.poem"), "{why}");
    let why = gate_with(
        "glm47-mini-bf16-nvfp4-nvfp4-kv-bf16",
        "glm47_mini.poem",
        None,
        None,
        |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .insert("mlp".to_string(), ActQuant::Nvfp4);
        },
    )
    .unwrap_err();
    assert!(why.contains("glm47_mini.poem"), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "model.layers";
    for (name, shape) in [
        (
            format!("{p}.3.mlp.experts.5.up_proj.weight"),
            vec![1536, 5120],
        ),
        (
            format!("{p}.3.mlp.experts.5.up_proj.weight_scale"),
            vec![1536, 160],
        ),
        (format!("{p}.0.mlp.down_proj.weight_scale"), vec![5120, 384]),
        (
            format!("{p}.4.mlp.shared_experts.gate_proj.weight_scale_2"),
            vec![2],
        ),
    ] {
        let dir = Scratch::new("glm4-misshapen-nvfp4");
        let src = glm4_checkpoint_with(dir.path(), &GLM47_MINI, Glm4Layout::ModelOpt, |tensors| {
            let held = tensors.iter_mut().find(|t| t.0 == name).unwrap();
            held.1 = shape.clone();
        });
        let why = gate(
            "glm47-mini-bf16-nvfp4-nvfp4-kv-bf16",
            "glm47_mini.poem",
            Some(&src),
            None,
        )
        .expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_release_served_as_a_modelopt_mix_is_caught() {
    let dir = Scratch::new("glm4-stored-otherwise");
    let src = glm4_checkpoint(dir.path(), &GLM47_MINI, Glm4Layout::Hf);
    let why = gate_as_stored(
        "glm47-mini-bf16-nvfp4-nvfp4-kv-bf16",
        "glm47_mini.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("glm47_mini.poem"), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("glm4-stored-two");
    let leg = "model.layers.3.mlp.experts.7.up_proj";
    let src = glm4_checkpoint_with(dir.path(), &GLM47_MINI, Glm4Layout::ModelOpt, |tensors| {
        tensors.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        tensors.push((format!("{leg}.weight"), vec![1536, 5120], "BF16"));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "glm47_mini.poem",
    )
    .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
