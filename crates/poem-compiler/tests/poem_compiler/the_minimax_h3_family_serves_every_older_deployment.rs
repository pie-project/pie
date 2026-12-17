//! The MiniMax H3 family's closure: every older deployment of the
//! `minimax_h3` package is served by the program of its size, gated weight
//! by weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`) and serving its bf16 release as stored
//! (`gate_as_stored`), each over a fixture of that release: a pipeline's
//! `dit.` and `te.` components, or, for a miniature (which carries no text
//! encoder), its bare transformer as well. Both sides read out the same
//! `schedule` lane: the video grid and each other stream's own.

use crate::equivalence::family::edited;
use crate::equivalence::minimax_h3::{h3_checkpoint, h3_checkpoint_with};
use crate::equivalence::retired::older_of;
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};
use poem::star::same_lanes;

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 4] = [
    ("minimax-h3-fl2va", "minimax_h3_fl2va.poem"),
    ("minimax-h3-image", "minimax_h3_image.poem"),
    ("minimax-h3-mini", "minimax_h3_mini.poem"),
    ("minimax-h3-image-mini", "minimax_h3_image_mini.poem"),
];

const MINI: &str = "minimax-h3-mini-bf16-kv-bf16";
const IMAGE_MINI: &str = "minimax-h3-image-mini-bf16-kv-bf16";

fn entry_of(id: &str) -> &'static str {
    MOVED
        .iter()
        .find(|(m, _)| *m == id)
        .map(|(_, e)| *e)
        .unwrap_or_else(|| panic!("no program serves `{id}`"))
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in older_of("minimax_h3") {
        let entry = entry_of(d.model.id.as_str());
        // A miniature's release is its bare transformer, read also as a
        // pipeline's `dit.`; a full size's is its pipeline.
        let mini = d.model.id.ends_with("mini");
        let layouts: &[bool] = if mini { &[false, true] } else { &[true] };
        for &pipeline in layouts {
            let dir = Scratch::new("minimax-h3");
            let src = h3_checkpoint(dir.path(), entry, pipeline);
            for (kind, alike) in [
                ("gate", gate(&d.name, entry, Some(&src), None)),
                (
                    "gate_by_target",
                    gate_by_target(&d.name, entry, Some(&src), None),
                ),
                ("gate_as_stored", gate_as_stored(&d.name, entry, &src, None)),
            ] {
                let alike = alike.unwrap_or_else(|e| panic!("{kind}: {e}"));
                assert!(alike.contract, "{kind} {}: {alike:?}", d.name);
            }
        }
        weighed += 1;
        assert_eq!(d.deploy.weights.len(), 1, "{}", d.name);
        targeted += 1;
        stored += 1;
    }
    assert_eq!((weighed, targeted, stored), (4, 4, 4));
}

#[test]
fn an_fl2va_program_against_an_image_deployment_is_caught() {
    // No audio stream, head or schedule rows where the deployment has them,
    // and the other way about.
    for (deployment, entry) in [
        (IMAGE_MINI, "minimax_h3_mini.poem"),
        (MINI, "minimax_h3_image_mini.poem"),
    ] {
        let why = gate(deployment, entry, None, None).unwrap_err();
        assert!(why.contains(entry), "{why}");
    }
}

#[test]
fn a_width_stored_otherwise_is_caught_naming_the_tensor() {
    let dir = Scratch::new("minimax-h3-misshapen");
    let name = "blocks.1.attn.q_norm.weight";
    let src = h3_checkpoint_with(dir.path(), "minimax_h3_mini.poem", false, |t| {
        t.iter_mut().find(|t| t.0 == name).unwrap().1 = vec![32];
    });
    let why = gate(MINI, "minimax_h3_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn a_release_missing_a_weight_is_refused() {
    let dir = Scratch::new("minimax-h3-missing");
    let name = "blocks.1.mlp.fc2.weight";
    let src = h3_checkpoint_with(dir.path(), "minimax_h3_mini.poem", false, |t| {
        t.retain(|t| t.0 != name)
    });
    let why = gate(MINI, "minimax_h3_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn activations_quantized_otherwise_are_other_lanes() {
    // Held at NVFP4: the deployment's own bf16 weights have no product over
    // quantized activations, and read them as they are whatever is stated.
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "minimax_h3_mini.poem",
    )
    .unwrap();
    let d = poem_compiler::testing::deployment("minimax_h3_mini-bf16-kv-bf16");
    let mut plain = d.program().expect("a program serves it").knobs.clone();
    for (name, group) in program.groups() {
        if group == "proj" {
            (plain.precisions).insert(name.clone(), poem::Precision::of(poem::Dtype::Nvfp4));
        }
    }
    let mut acted = plain.clone();
    acted
        .act
        .get_or_insert_default()
        .insert("proj".into(), poem_ir::ActQuant::Nvfp4);
    let traced = |knobs| {
        program
            .trace("m", poem::Platform::Cuda, knobs)
            .unwrap_or_else(|e| panic!("{e:#}"))
    };
    let (plain, acted) = (traced(&plain), traced(&acted));
    same_lanes(&plain, &plain).expect("a trace has its own lanes");
    same_lanes(&plain, &acted).unwrap_err();
}

#[test]
fn an_f16_release_as_stored_is_the_bf16_deployment() {
    // A weight stored f32 or f16 is read over at load to the dtype the
    // deployment computes in.
    let dir = Scratch::new("minimax-h3-f16");
    let src = h3_checkpoint_with(dir.path(), "minimax_h3_mini.poem", false, |t| {
        for t in t.iter_mut().filter(|t| t.2 == "BF16") {
            t.2 = "F16";
        }
    });
    let alike = gate_as_stored(MINI, "minimax_h3_mini.poem", &src, None);
    assert!(alike.unwrap_or_else(|e| panic!("{e}")).contract);
}

#[test]
fn the_projections_are_one_group_and_the_rope_constants_none() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "minimax_h3_fl2va.poem",
    )
    .unwrap();
    let groups = program.groups();
    for grouped in [
        "dit.blocks.0.attn.qkv",
        "dit.blocks.0.adaln.2.w",
        "dit.video_patch.w",
        "te.embed",
        "te.layers.0.mlp.up",
    ] {
        assert_eq!(groups[grouped], "proj", "{grouped}");
    }
    assert!(!groups.contains_key("dit.rope.four"), "{groups:?}");
    let meta: serde_json::Value = serde_json::from_str(&program.meta()).expect("meta is JSON");
    assert!(
        meta.pointer("/latent/channels").is_some(),
        "it publishes its latent space: {meta}"
    );
}

#[test]
fn rotary_axes_wider_than_a_head_are_refused() {
    // A head 64 wide: three axes of `2 * rope_freqs` each.
    let entry = "minimax_h3_mini.poem";
    let of = |freqs: &str| edited(entry, "rope_freqs = 8,", freqs).map(drop);
    of("rope_freqs = 10,").unwrap_or_else(|e| panic!("60 of 64: {e}"));
    let why = of("rope_freqs = 11,").unwrap_err();
    assert!(
        why.contains("the three rotary axes cover 66 of a 64-wide head"),
        "{why}"
    );
}
