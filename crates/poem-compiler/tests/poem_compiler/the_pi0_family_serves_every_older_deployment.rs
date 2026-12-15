//! The Pi0 family's closure: every older deployment of the `pi0`
//! package is served by the program of its size, gated weight by weight, by
//! its one dtype as the import's target, and, where the release stores it
//! so, as stored; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::pi0::{Pi0, pi0_hf, pi0_hf_with};
use crate::equivalence::{Scratch, added_tokens, gate_as_stored, gate_with, models};

const BASE: Pi0 = Pi0 {
    vocab: 257152,
    hidden: 2048,
    layers: 18,
    q_heads: 8,
    kv_heads: 1,
    head_dim: 256,
    inter: 16384,
    expert_hidden: 1024,
    expert_inter: 4096,
    vision: Some((27, 1152, 4304, 16)),
};

const MINI: Pi0 = Pi0 {
    vocab: 16384,
    hidden: 512,
    layers: 2,
    q_heads: 4,
    kv_heads: 1,
    head_dim: 128,
    inter: 1024,
    expert_hidden: 256,
    expert_inter: 512,
    vision: Some((2, 256, 512, 8)),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("pi0_added_tokens")
}

#[test]
fn every_older_pi0_deployment_is_served_by_its_size_s_program() {
    let entries = BTreeMap::from([("pi0-base", "pi0_base.poem"), ("pi0-mini", "pi0_mini.poem")]);
    let dir = Scratch::new("pi0");
    let gated = closure(
        "pi0",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| pi0_hf(at, if id == "pi0-mini" { &MINI } else { &BASE }),
        Some(&ids()),
        // The release stores bf16.
        |name| name.contains("-bf16-kv-"),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 6,
            targeted: 6,
            stored: 4
        }
    );
}

#[test]
fn a_pi0_camera_frame_is_stretched_to_its_tower_s_square_and_an_empty_one_refused() {
    let program = Program::open(&Source::dir(models()), "pi0_base.poem").unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let poem::star::Media::Image(image) = &media["vision"];
    assert_eq!(image.resize.frame(480, 640).unwrap(), (224, 224));
    // 16 x 16 patches, a token each.
    assert_eq!(image.tokens(480, 640).unwrap(), 256);
    // The older package framed an empty still at 224 x 224; the program
    // refuses it.
    assert!(image.resize.frame(0, 640).is_err());
}

#[test]
fn a_pi0_checkpoint_without_its_tower_serves_without_it_and_one_with_half_is_refused() {
    let program = Program::open(&Source::dir(models()), "pi0_mini.poem").unwrap();
    let dir = Scratch::new("pi0-text");
    let text = pi0_hf(
        dir.path(),
        &Pi0 {
            vision: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let dir = Scratch::new("pi0-half");
    let half = pi0_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| !name.contains("multi_modal_projector"));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_pi0_entry_a_width_off_is_caught() {
    let program = edited(
        "pi0_base.poem",
        "expert_inter = 4096",
        "expert_inter = 4352",
    )
    .unwrap();
    let why = lanes_against(&program, "pi0-base-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("4352"), "{why}");
}

#[test]
fn a_pi0_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "pi0-mini-vision-bf16-kv-bf16",
        "pi0_mini.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_bf16_pi0_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("pi0-stored");
    let src = pi0_hf(dir.path(), &BASE);
    let why = gate_as_stored(
        "pi0-base-u4g64-kv-bf16",
        "pi0_base.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
