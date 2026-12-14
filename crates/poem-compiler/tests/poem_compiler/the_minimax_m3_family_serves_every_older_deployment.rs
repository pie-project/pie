//! The MiniMax-M3 family's closure: every older deployment of the
//! `minimax_m3` package is served by the program of its size, gated weight
//! by weight (`gate`) and, where it states one dtype, imported to it as its
//! target (`gate_by_target`); the miniatures read their checkpoints, as
//! released in bf16, MXFP8 and M3.1-Flash's mix, served as stored.
//!
//! The older `minimax-m3` spec serves M3.1-Flash's mixed release (MXFP8
//! projections, NVFP4 experts) as a deployment of M3 turning its rope at
//! M3.1-Flash's 1e7: it is M3.1-Flash's program that serves it.

use poem_ir::ActQuant;

use crate::equivalence::minimax_m3::{
    M3_MINI, MinimaxM3Layout, minimax_m3_checkpoint, minimax_m3_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const MINI: &str = "minimax_m3_mini.poem";
const FLASH_MINI: &str = "minimax_m31_flash_mini.poem";

/// The entry serving the older deployment `name` of the model `id`.
fn entry(id: &str, name: &str) -> &'static str {
    // M3.1-Flash's mixed release, deployed under M3's spec.
    let flash = name.contains("-mxfp8a8g32-nvfp4a4-");
    match id {
        "minimax-m3" if flash => "minimax_m31_flash.poem",
        "minimax-m3-mini" if flash => FLASH_MINI,
        "minimax-m3" => "minimax_m3_lm.poem",
        "minimax-m3-mini" => MINI,
        "minimax-m31-flash" => "minimax_m31_flash.poem",
        "minimax-m31-flash-mini" => FLASH_MINI,
        other => panic!("`{name}`: no program serves `{other}`"),
    }
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package.name() == "minimax_m3")
    {
        let entry = entry(&d.model.id, &d.name);
        gate(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
    }
    // The mixed release, deployed twice, is served as stored, not by a
    // target.
    assert_eq!((weighed, targeted), (10, 8));
}

#[test]
fn the_miniatures_read_their_releases_as_their_older_deployments_do() {
    let dir = Scratch::new("minimax-m3-bf16");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Bf16);
    for deployment in [
        "minimax-m3-mini-bf16-kv-bf16",
        "minimax-m3-mini-u4g64-kv-bf16",
    ] {
        for alike in [
            gate(deployment, MINI, Some(&src), None),
            gate_by_target(deployment, MINI, Some(&src), None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
    let bf16 = "minimax-m3-mini-bf16-kv-bf16";
    let alike = gate_as_stored(bf16, MINI, &src, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{bf16}: {alike:?}");

    let dir = Scratch::new("minimax-m3-mxfp8");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Mxfp8);
    let mx = "minimax-m3-mini-mxfp8a8g32-kv-bf16";
    for alike in [
        gate(mx, MINI, Some(&src), None),
        gate_by_target(mx, MINI, Some(&src), None),
        gate_as_stored(mx, MINI, &src, None),
    ] {
        let alike = alike.unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{mx}: {alike:?}");
    }

    let dir = Scratch::new("minimax-m3-flash");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Flash);
    let mixed = "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16";
    for alike in [
        gate(mixed, FLASH_MINI, Some(&src), None),
        gate_as_stored(mixed, FLASH_MINI, &src, None),
    ] {
        let alike = alike.unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{mixed}: {alike:?}");
    }
}

#[test]
fn the_releases_tell_their_precisions() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        FLASH_MINI,
    )
    .unwrap();
    let dir = Scratch::new("minimax-m3-flash-stored");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Flash);
    let stored = program.stored_precisions(&src).unwrap();
    // MXFP8 exponents stored `_scale_inv`, not block FP8's factors; the
    // experts compressed-tensors NVFP4.
    assert_eq!(stored["layers.0.attn.q_proj"].dtype, poem::Dtype::Mxfp8);
    assert_eq!(stored["layers.3.indexer.k_proj"].dtype, poem::Dtype::Mxfp8);
    assert_eq!(stored["layers.3.mlp.gate"].dtype, poem::Dtype::Nvfp4);
    assert_eq!(stored["layers.3.mlp.router"].dtype, poem::Dtype::Bf16);
}

#[test]
fn a_program_lays_out_its_groups() {
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.attn.o_proj"], "proj");
    assert_eq!(groups["layers.0.dense.gate"], "proj");
    assert_eq!(groups["layers.3.mlp.shared.up"], "proj");
    assert_eq!(groups["layers.3.indexer.q_proj"], "index");
    assert_eq!(groups["layers.3.mlp.down"], "experts");
    assert_eq!(groups["layers.3.mlp.router"], "router");
    for ungrouped in [
        "layers.3.mlp.bias",
        "layers.3.indexer.q_norm.w",
        "final_norm.w",
    ] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn m3_s_program_is_no_m3_1_flash() {
    // Their ropes turn at other bases: the mixed release on M3's program is
    // caught.
    let why = gate(
        "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16",
        MINI,
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_width_stated_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("minimax-m3-misshapen");
    let name = "language_model.model.layers.4.self_attn.index_q_norm.weight";
    let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, MinimaxM3Layout::Bf16, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![64];
    });
    let why = gate("minimax-m3-mini-bf16-kv-bf16", MINI, Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(
        "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16",
        FLASH_MINI,
        None,
        None,
        |knobs| {
            knobs.act.remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains(FLASH_MINI), "{why}");
    let why = gate_with("minimax-m3-mini-bf16-kv-bf16", MINI, None, None, |knobs| {
        knobs.act.insert("proj".to_string(), ActQuant::Nvfp4);
    })
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "language_model.model.layers";
    for (layout, deployment, entry, name, shape) in [
        (
            MinimaxM3Layout::Mxfp8,
            "minimax-m3-mini-mxfp8a8g32-kv-bf16",
            MINI,
            format!("{p}.0.self_attn.o_proj.weight_scale_inv"),
            vec![6144, 128],
        ),
        (
            MinimaxM3Layout::Mxfp8,
            "minimax-m3-mini-mxfp8a8g32-kv-bf16",
            MINI,
            format!("{p}.4.block_sparse_moe.experts.2.w2.weight_scale_inv"),
            vec![6144, 48],
        ),
        (
            MinimaxM3Layout::Flash,
            "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16",
            FLASH_MINI,
            format!("{p}.4.block_sparse_moe.experts.2.w1.weight_scale"),
            vec![3072, 192],
        ),
        (
            MinimaxM3Layout::Flash,
            "minimax-m3-mini-mxfp8a8g32-nvfp4a4-kv-bf16",
            FLASH_MINI,
            format!("{p}.4.block_sparse_moe.experts.2.w1.weight_packed"),
            vec![3072, 6144],
        ),
    ] {
        let dir = Scratch::new("minimax-m3-misshapen-q");
        let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, layout, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(deployment, entry, Some(&src), None).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_release_served_as_mxfp8_is_caught() {
    let dir = Scratch::new("minimax-m3-stored-otherwise");
    let src = minimax_m3_checkpoint(dir.path(), &M3_MINI, MinimaxM3Layout::Bf16);
    let why = gate_as_stored("minimax-m3-mini-mxfp8a8g32-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("minimax-m3-stored-two");
    let leg = "language_model.model.layers.3.block_sparse_moe.experts.1.w3";
    let src = minimax_m3_checkpoint_with(dir.path(), &M3_MINI, MinimaxM3Layout::Flash, |t| {
        t.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        t.push((format!("{leg}.weight"), vec![3072, 6144], "BF16"));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        FLASH_MINI,
    )
    .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
