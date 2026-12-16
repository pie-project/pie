//! The Moondream 2 family's closure: every older deployment of the
//! `moondream2` package is served by the program of its size, gated weight
//! by weight, by its one dtype as the import's target, and, where the release
//! stores it so, as stored; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::moondream2::{Moondream2, moondream2_hf, moondream2_hf_with};
use crate::equivalence::{Scratch, added_tokens, gate_as_stored, gate_with, models};

const TWO_B: Moondream2 = Moondream2 {
    vocab: 51200,
    hidden: 2048,
    layers: 24,
    heads: 32,
    head_dim: 64,
    inter: 8192,
    vision: Some((27, 1152, 4304, 27, 8192)),
};

const MINI: Moondream2 = Moondream2 {
    vocab: 16384,
    hidden: 512,
    layers: 4,
    heads: 8,
    head_dim: 64,
    inter: 1024,
    vision: Some((2, 256, 512, 16, 512)),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("moondream2_added_tokens")
}

#[test]
fn every_older_moondream2_deployment_is_served_by_its_size_s_program() {
    let entries = BTreeMap::from([
        ("moondream2", "moondream2_2b.poem"),
        ("moondream2-mini", "moondream2_mini.poem"),
    ]);
    let dir = Scratch::new("moondream2");
    let gated = closure(
        "moondream2",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| {
            moondream2_hf(
                at,
                if id == "moondream2-mini" {
                    &MINI
                } else {
                    &TWO_B
                },
            )
        },
        Some(&ids()),
        // The release stores bf16.
        |name| name.contains("-bf16-kv-"),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 7,
            targeted: 7,
            stored: 4
        }
    );
}

#[test]
fn a_moondream2_still_is_stretched_to_its_tower_s_square() {
    let program = Program::open(&Source::dir(models()), "moondream2_2b.poem").unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let poem::star::Media::Image(image) = &media["vision"];
    assert_eq!(image.resize.frame(100, 2000).unwrap(), (378, 378));
    assert_eq!(image.tokens(100, 2000).unwrap(), 27 * 27);
}

#[test]
fn a_moondream2_checkpoint_without_its_tower_serves_without_it_and_one_with_half_is_refused() {
    let program = Program::open(&Source::dir(models()), "moondream2_mini.poem").unwrap();
    let dir = Scratch::new("moondream2-text");
    let text = moondream2_hf(
        dir.path(),
        &Moondream2 {
            vision: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let dir = Scratch::new("moondream2-half");
    let half = moondream2_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| !name.starts_with("model.vision.proj_mlp."));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_moondream2_entry_a_width_off_is_caught() {
    let program = edited("moondream2_2b.poem", "inter = 8192", "inter = 8448").unwrap();
    let why = lanes_against(&program, "moondream2-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("8448"), "{why}");
}

#[test]
fn a_moondream2_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "moondream2-mini-vision-bf16-kv-bf16",
        "moondream2_mini.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_bf16_moondream2_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("moondream2-stored");
    let src = moondream2_hf(dir.path(), &MINI);
    let why = gate_as_stored(
        "moondream2-mini-u4g64-kv-bf16",
        "moondream2_mini.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
