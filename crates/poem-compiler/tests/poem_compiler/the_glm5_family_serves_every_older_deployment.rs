//! The GLM-5 family's closure: every older deployment of the `glm5`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, where it states one dtype, imported to it as its target
//! (`gate_by_target`); GLM-5.3's miniature reads bf16, the release's FP8
//! and ModelOpt's export, served as stored; GLM-5.3 drafts by its MTP head,
//! the part `mtp`, where its checkpoint holds it.

use std::collections::BTreeMap;

use crate::equivalence::glm5::{
    GLM53_MINI, Glm5, Glm5Layout, glm5_checkpoint, glm5_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

const MOVED: [(&str, &str); 3] = [
    ("glm5-a12b", "glm5_a12b.poem"),
    ("glm53", "glm53.poem"),
    ("glm53-mini", "glm53_mini.poem"),
];

const MINI: &str = "glm53_mini.poem";

/// GLM-5.3 whole, its draft head held.
const GLM53: Glm5 = Glm5 {
    layers: 78,
    experts: 256,
    mtp: true,
    ..GLM53_MINI
};

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in crate::equivalence::retired::older_of("glm5") {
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
    assert_eq!((weighed, targeted), (21, 6));
}

/// Each miniature deployment, the layout of the release it reads, and
/// whether that release is what it serves as stored.
const MINI_ROWS: [(&str, Glm5Layout, bool); 11] = [
    ("bf16-kv-bf16", Glm5Layout::Bf16, true),
    ("bf16-u4g64-kv-bf16", Glm5Layout::Bf16, false),
    ("bf16-e4m3tile128a8-kv-bf16", Glm5Layout::Fp8, false),
    ("e4m3tile128a8-e4m3tile128a8-kv-bf16", Glm5Layout::Fp8, true),
    ("e4m3tile128a8-kv-bf16", Glm5Layout::Fp8, true),
    ("e4m3tile128-kv-bf16", Glm5Layout::Fp8, true),
    ("bf16-nvfp4a4-kv-bf16", Glm5Layout::ModelOpt, false),
    (
        "bf16-nvfp4a4-e4m3tile128a8-kv-bf16",
        Glm5Layout::ModelOpt,
        true,
    ),
    ("bf16-nvfp4-kv-bf16", Glm5Layout::ModelOpt, false),
    (
        "bf16-nvfp4-e4m3tile128a8-kv-bf16",
        Glm5Layout::ModelOpt,
        true,
    ),
    (
        "bf16-nvfp4a4-e4m3tile128a8-kv-e4m3",
        Glm5Layout::ModelOpt,
        true,
    ),
];

#[test]
fn the_miniature_reads_its_releases_as_its_older_deployments_do() {
    for layout in [Glm5Layout::Bf16, Glm5Layout::Fp8, Glm5Layout::ModelOpt] {
        let dir = Scratch::new("glm5-mini");
        let src = glm5_checkpoint(dir.path(), &GLM53_MINI, layout);
        for (weights, _, stored) in MINI_ROWS.iter().filter(|r| r.1 == layout) {
            let deployment = format!("glm53-mini-{weights}");
            let alike = gate(&deployment, MINI, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            if !weights.trim_end_matches("-kv-bf16").contains('-') {
                let alike = gate_by_target(&deployment, MINI, Some(&src), None)
                    .unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
            if *stored {
                let alike =
                    gate_as_stored(&deployment, MINI, &src, None).unwrap_or_else(|e| panic!("{e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
}

#[test]
fn glm53_drafts_by_its_mtp_head_where_its_checkpoint_holds_it() {
    let dir = Scratch::new("glm53-mtp");
    let src = glm5_checkpoint(dir.path(), &GLM53, Glm5Layout::Bf16);
    for deployment in [
        "glm53-mtp-bf16-u4g64-u4g64-kv-bf16",
        "glm53-bf16-u4g64-kv-bf16",
    ] {
        let alike =
            gate(deployment, "glm53.poem", Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "glm53.poem",
    )
    .unwrap();
    assert_eq!(
        program
            .live_parts(&src)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        ["mtp"]
    );
    // Without its draft layer the head is cut; with half of it, refused.
    let dir = Scratch::new("glm53-no-mtp");
    let src = glm5_checkpoint(
        dir.path(),
        &Glm5 {
            mtp: false,
            ..GLM53
        },
        Glm5Layout::Bf16,
    );
    assert!(program.live_parts(&src).unwrap().is_empty());
    let dir = Scratch::new("glm53-half-mtp");
    let src = glm5_checkpoint_with(dir.path(), &GLM53, Glm5Layout::Bf16, |t| {
        t.retain(|t| !t.0.starts_with("model.layers.78.mlp."));
    });
    let why = program.live_parts(&src).unwrap_err();
    assert!(format!("{why:#}").contains("mtp"), "{why:#}");
}

/// GLM-5.3's release in its own FP8, its draft head stored beside it: the
/// head's attention, shared expert and experts e4m3 as the trunk's, `eh_proj`
/// bf16.
#[test]
fn glm53_drafts_from_its_fp8_release_as_stored() {
    let dir = Scratch::new("glm53-mtp-fp8");
    let src = glm5_checkpoint(dir.path(), &GLM53, Glm5Layout::Fp8);
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "glm53.poem",
    )
    .unwrap();
    let d =
        poem_compiler::catalog::Deployment::of_program(program, "glm53", &src, None, None, 1, 1)
            .unwrap_or_else(|e| panic!("{e}"));
    let served = d.program().expect("served by a program");
    assert!(
        served
            .knobs
            .parts
            .as_ref()
            .is_some_and(|p| p.contains("mtp")),
        "{:?}",
        served.knobs.parts
    );
    for name in ["mtp.attn.q_a_proj", "mtp.attn.o_proj", "mtp.mlp.down"] {
        assert_eq!(
            served.knobs.precisions[name].dtype,
            poem::Dtype::E4m3tile128,
            "{name}"
        );
    }
    crate::equivalence::loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_program_serving_its_draft_head_where_the_deployment_does_not_is_caught() {
    let why = gate_with(
        "glm53-bf16-u4g64-kv-bf16",
        "glm53.poem",
        None,
        None,
        |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .insert("mtp".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains("glm53.poem"), "{why}");
}

#[test]
fn a_program_lays_out_its_groups() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "glm53.poem",
    )
    .unwrap();
    let groups = program.groups();
    assert_eq!(groups["layers.0.attn.q_a_proj"], "proj");
    assert_eq!(groups["layers.0.attn.indexer.k_proj"], "proj");
    // The adapted output projection, by the path its weight is named by.
    assert_eq!(groups["layers.0.attn.o_proj"], "proj");
    assert_eq!(groups["layers.0.mlp.gate"], "dense");
    assert_eq!(groups["layers.3.mlp.shared.up"], "proj");
    assert_eq!(groups["layers.3.mlp.down"], "experts");
    assert_eq!(groups["mtp.mlp.down"], "draft");
    for ungrouped in [
        "embed",
        "head",
        "layers.3.mlp.router",
        "layers.0.attn.kv_b_proj",
        "mtp.e_proj",
    ] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
}

#[test]
fn a_width_stated_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("glm5-misshapen");
    let name = "model.layers.6.self_attn.indexer.wk.weight";
    let src = glm5_checkpoint_with(dir.path(), &GLM53_MINI, Glm5Layout::Bf16, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![64, 6144];
    });
    let why = gate("glm53-mini-bf16-kv-bf16", MINI, Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(
        "glm53-mini-bf16-nvfp4a4-kv-bf16",
        MINI,
        None,
        None,
        |knobs| {
            knobs.act.get_or_insert_default().remove("experts");
        },
    )
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
    let why = gate_with(
        "glm53-mini-bf16-nvfp4-e4m3tile128a8-kv-bf16",
        MINI,
        None,
        None,
        |knobs| {
            knobs.act.get_or_insert_default().remove("dense");
        },
    )
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    for (layout, weights, name, shape) in [
        (
            Glm5Layout::Fp8,
            "e4m3tile128a8-kv-bf16",
            "model.layers.0.self_attn.q_b_proj.weight_scale_inv",
            vec![16, 16],
        ),
        (
            Glm5Layout::ModelOpt,
            "bf16-nvfp4a4-e4m3tile128a8-kv-bf16",
            "model.layers.4.mlp.experts.1.up_proj.weight_scale",
            vec![2048, 192],
        ),
        (
            Glm5Layout::ModelOpt,
            "bf16-nvfp4a4-e4m3tile128a8-kv-bf16",
            "model.layers.1.mlp.down_proj.weight",
            vec![6144, 6144],
        ),
    ] {
        let dir = Scratch::new("glm5-misshapen-q");
        let src = glm5_checkpoint_with(dir.path(), &GLM53_MINI, layout, |t| {
            t.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(&format!("glm53-mini-{weights}"), MINI, Some(&src), None).expect_err(name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_checkpoint_served_as_the_release_s_fp8_is_caught() {
    let dir = Scratch::new("glm5-stored-otherwise");
    let src = glm5_checkpoint(dir.path(), &GLM53_MINI, Glm5Layout::Bf16);
    let why = gate_as_stored("glm53-mini-e4m3tile128a8-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn an_expert_whose_legs_are_stored_at_two_dtypes_is_refused() {
    let dir = Scratch::new("glm5-stored-two");
    let leg = "model.layers.5.mlp.experts.2.gate_proj.weight";
    let src = glm5_checkpoint_with(dir.path(), &GLM53_MINI, Glm5Layout::Fp8, |t| {
        t.retain(|t| !t.0.starts_with(leg));
        t.push((leg.to_string(), vec![2048, 6144], "BF16"));
    });
    let program =
        poem::star::Program::open(&poem::star::Source::dir(crate::equivalence::models()), MINI)
            .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
