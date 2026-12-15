//! The Florence-2 family's closure: every older deployment of the
//! `florence2` package is served by the program of its size, gated weight by
//! weight, by its one dtype as the import's target, and, where the release
//! stores it so, as stored; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::florence2::{Florence2, florence2_hf, florence2_hf_with};
use crate::equivalence::{Scratch, added_tokens, gate_as_stored, gate_with, models};

const BASE: Florence2 = Florence2 {
    vocab: 51289,
    d_model: 768,
    ffn: 3072,
    layers: 6,
    max_pos: 1024,
    vision: Some(([128, 256, 512, 1024], [1, 1, 9, 1], 50)),
};

const LARGE: Florence2 = Florence2 {
    vocab: 51289,
    d_model: 1024,
    ffn: 4096,
    layers: 12,
    max_pos: 4096,
    vision: Some(([256, 512, 1024, 2048], [1, 1, 9, 1], 50)),
};

const MINI: Florence2 = Florence2 {
    vocab: 8192,
    d_model: 256,
    ffn: 512,
    layers: 2,
    max_pos: 256,
    vision: Some(([64, 128, 128, 256], [1, 1, 1, 1], 32)),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("florence2_added_tokens")
}

#[test]
fn every_older_florence2_deployment_is_served_by_its_size_s_program() {
    let entries = BTreeMap::from([
        ("florence2-base", "florence2_base.poem"),
        ("florence2-large", "florence2_large.poem"),
        ("florence2-mini", "florence2_mini.poem"),
    ]);
    let dims = BTreeMap::from([
        ("florence2-base", BASE),
        ("florence2-large", LARGE),
        ("florence2-mini", MINI),
    ]);
    let dir = Scratch::new("florence2");
    let gated = closure(
        "florence2",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| florence2_hf(at, &dims[id]),
        Some(&ids()),
        // The releases store bf16.
        |name| name.contains("-bf16-kv-"),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 9,
            targeted: 9,
            stored: 6
        }
    );
}

#[test]
fn a_florence2_still_is_stretched_to_its_tower_s_square() {
    let program = Program::open(&Source::dir(models()), "florence2_base.poem").unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let poem::star::Media::Image(image) = &media["vision"];
    // 768 pixels a side cut into 7-pixel patches: 109 a side.
    assert_eq!(image.resize.frame(480, 640).unwrap(), (763, 763));
    assert_eq!(image.tokens(480, 640).unwrap(), 109 * 109);
    assert!(image.resize.frame(0, 640).is_err());
}

#[test]
fn a_florence2_checkpoint_without_its_tower_serves_without_it_and_one_with_half_is_refused() {
    let program = Program::open(&Source::dir(models()), "florence2_mini.poem").unwrap();
    let dir = Scratch::new("florence2-text");
    let text = florence2_hf(
        dir.path(),
        &Florence2 {
            vision: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let dir = Scratch::new("florence2-half");
    let half = florence2_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| name != "image_projection");
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_florence2_entry_a_width_off_is_caught() {
    let program = edited("florence2_base.poem", "ffn = 3072", "ffn = 3328").unwrap();
    let why = lanes_against(&program, "florence2-base-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("3328"), "{why}");
}

#[test]
fn a_florence2_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "florence2-mini-vision-bf16-kv-bf16",
        "florence2_mini.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_bf16_florence2_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("florence2-stored");
    let src = florence2_hf(dir.path(), &MINI);
    let why = gate_as_stored(
        "florence2-mini-u4g64-kv-bf16",
        "florence2_mini.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
