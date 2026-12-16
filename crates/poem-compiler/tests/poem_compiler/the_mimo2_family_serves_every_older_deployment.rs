//! The MiMo-V2.6 family's closure: every older deployment of the `mimo2`
//! package is served by the program of its size, read from a checkpoint of
//! the size's widths and depth as the release stores it (FP8 projections,
//! MXFP4 experts), gated weight by weight (`gate`) and, where it serves the
//! release's own encodings, served as stored (`gate_as_stored`). No
//! deployment imports to one dtype: each states its experts' beside its
//! trunk's.

use poem::star::{Program, Source};
use poem_ir::ActQuant;

use crate::equivalence::gpt2::{program_edited, traced_difference};
use crate::equivalence::mimo2::{Mimo2, mimo2_checkpoint, mimo2_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_with};

fn flash(layers: u64, full: &[u64], experts: u64) -> Mimo2 {
    Mimo2 {
        layers,
        hidden: 4096,
        full: full.to_vec(),
        q_heads: 64,
        full_kv_heads: 4,
        window_kv_heads: 8,
        experts,
        shards: 4,
    }
}

fn pro(layers: u64, full: &[u64], experts: u64) -> Mimo2 {
    Mimo2 {
        layers,
        hidden: 6144,
        full: full.to_vec(),
        q_heads: 128,
        full_kv_heads: 8,
        window_kv_heads: 8,
        experts,
        shards: 8,
    }
}

fn sizes(id: &str) -> Option<(&'static str, Mimo2)> {
    Some(match id {
        "mimo26-flash" => (
            "mimo2_flash.poem",
            flash(48, &[0, 5, 11, 17, 23, 29, 35, 41, 47], 256),
        ),
        "mimo26-flash-mini" => ("mimo2_flash_mini.poem", flash(6, &[0, 5], 8)),
        "mimo26-flash-l6" => ("mimo2_flash_l6.poem", flash(6, &[0, 5], 256)),
        "mimo26-pro" => (
            "mimo2_pro.poem",
            pro(70, &[0, 7, 15, 23, 31, 39, 47, 55, 62, 69], 384),
        ),
        "mimo26-pro-mini" => ("mimo2_pro_mini.poem", pro(4, &[0, 3], 8)),
        _ => return None,
    })
}

const MINI: &str = "mimo2_flash_mini.poem";

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(crate::equivalence::models()), entry).unwrap()
}

#[test]
fn every_older_mimo2_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut stored) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "mimo2"))
    {
        let (entry, dims) = sizes(&d.model.id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{}`", d.name, d.model.id));
        let dir = Scratch::new("mimo2");
        let src = mimo2_checkpoint(dir.path(), &dims);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract && alike.lanes >= 1, "{}: {alike:?}", d.name);
        weighed += 1;
        // The release's own FP8 and MXFP4; a bf16 trunk is an import's.
        if d.deploy.weights[0].dtype != poem::Dtype::Bf16 {
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            stored += 1;
        }
    }
    assert_eq!((weighed, stored), (12, 5));
}

#[test]
fn mimo2_declares_its_groups() {
    let program = program(MINI);
    let groups = program.groups();
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    assert_eq!(groups["layers.0.attn.qkv"], "proj");
    assert_eq!(groups["layers.0.mlp.gate"], "proj");
    assert_eq!(groups["layers.1.mlp.gate"], "experts");
    assert_eq!(groups["layers.1.mlp.router"], "router");
    assert!(program.parts().next().is_none());
}

#[test]
fn a_mimo2_entry_stating_a_wrong_width_is_caught() {
    let program = program_edited(MINI, "value_scale = 0.707", "value_scale = 0.5");
    assert!(traced_difference("mimo26-flash-mini-bf16-mxfp4-kv-bf16", &program).is_some());
    let program = program_edited(MINI, "window_kv_heads = 8", "window_kv_heads = 4");
    assert!(traced_difference("mimo26-flash-mini-bf16-mxfp4-kv-bf16", &program).is_some());
}

#[test]
fn mimo2_activations_quantized_otherwise_than_its_deployment_are_caught() {
    // Its experts against bf16 activations where the deployment quantizes
    // them, and the reverse.
    let why = gate_with(
        "mimo26-flash-mini-bf16-mxfp4a8-kv-bf16",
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
        "mimo26-flash-mini-bf16-mxfp4-kv-bf16",
        MINI,
        None,
        None,
        |knobs| {
            knobs
                .act
                .get_or_insert_default()
                .insert("experts".to_string(), ActQuant::E4m3 { gran: 32 });
        },
    )
    .unwrap_err();
    assert!(why.contains(MINI), "{why}");
}

#[test]
fn a_mimo2_checkpoint_missing_an_expert_is_refused() {
    let (_, dims) = sizes("mimo26-flash-mini").unwrap();
    let dir = Scratch::new("mimo2-missing");
    let src = mimo2_checkpoint_with(dir.path(), &dims, |tensors| {
        tensors.retain(|t| !t.0.starts_with("model.layers.3.mlp.experts.5.up_proj."));
    });
    let why = gate(
        "mimo26-flash-mini-bf16-mxfp4-kv-bf16",
        MINI,
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("experts.5.up_proj"), "{why}");
}

#[test]
fn a_mimo2_quantized_plane_stored_at_other_extents_is_caught() {
    let (_, dims) = sizes("mimo26-flash-mini").unwrap();
    for (name, shape) in [
        // An expert's exponents a 16, not a 32.
        (
            "model.layers.2.mlp.experts.3.down_proj.weight_scale",
            vec![4096, 128],
        ),
        // The dense MLP's block factors a block short.
        ("model.layers.0.mlp.up_proj.weight_scale_inv", vec![127, 32]),
    ] {
        let dir = Scratch::new("mimo2-misshapen");
        let src = mimo2_checkpoint_with(dir.path(), &dims, |tensors| {
            tensors.iter_mut().find(|t| t.0 == name).unwrap().1 = shape.clone();
        });
        let why = gate(
            "mimo26-flash-mini-e4m3g128a8-mxfp4a8-kv-bf16",
            MINI,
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
fn the_fp8_release_served_as_a_bf16_trunk_deployment_is_caught() {
    let (_, dims) = sizes("mimo26-flash-mini").unwrap();
    let dir = Scratch::new("mimo2-stored-otherwise");
    let src = mimo2_checkpoint(dir.path(), &dims);
    let why = gate_as_stored("mimo26-flash-mini-bf16-mxfp4-kv-bf16", MINI, &src, None).unwrap_err();
    assert!(why.contains(MINI), "{why}");
}
