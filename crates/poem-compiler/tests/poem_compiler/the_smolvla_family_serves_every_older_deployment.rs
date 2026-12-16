//! The SmolVLA family's closure: every older deployment of the `smolvla`
//! package is served by the program of its size, gated weight by weight, by
//! its one dtype as the import's target, and, where the release stores it
//! so, as stored; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::smolvla::{SmolVla, smolvla_hf, smolvla_hf_with};
use crate::equivalence::{Scratch, added_tokens, gate_as_stored, gate_with, models};

const BASE: SmolVla = SmolVla {
    vocab: 49280,
    hidden: 960,
    layers: 16,
    q_heads: 15,
    kv_heads: 5,
    inter: 2560,
    expert_hidden: 720,
    expert_inter: 2048,
    vision: Some((12, 768, 3072, 32)),
};

const MINI: SmolVla = SmolVla {
    vocab: 8192,
    hidden: 256,
    layers: 2,
    q_heads: 4,
    kv_heads: 2,
    inter: 512,
    expert_hidden: 192,
    expert_inter: 384,
    vision: Some((2, 256, 512, 8)),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("smolvla_added_tokens")
}

#[test]
fn every_older_smolvla_deployment_is_served_by_its_size_s_program() {
    let entries = BTreeMap::from([
        ("smolvla-base", "smolvla_base.poem"),
        ("smolvla-mini", "smolvla_mini.poem"),
    ]);
    let dir = Scratch::new("smolvla");
    let gated = closure(
        "smolvla",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| smolvla_hf(at, if id == "smolvla-mini" { &MINI } else { &BASE }),
        Some(&ids()),
        // The release stores bf16.
        |name| name.contains("-bf16-kv-"),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 5,
            targeted: 5,
            stored: 4
        }
    );
}

#[test]
fn a_smolvla_camera_frame_is_stretched_to_its_tower_s_square_and_an_empty_one_refused() {
    let program = Program::open(&Source::dir(models()), "smolvla_base.poem").unwrap();
    let media = program.media(&poem::star::Knobs::default());
    let poem::star::Media::Image(image) = &media["vision"];
    assert_eq!(image.resize.frame(480, 640).unwrap(), (512, 512));
    // 32 x 32 patches, 4 x 4 of them a token.
    assert_eq!(image.tokens(480, 640).unwrap(), 64);
    // The older package framed an empty still at 512 x 512; the program
    // refuses it.
    assert!(image.resize.frame(0, 640).is_err());
}

#[test]
fn a_smolvla_checkpoint_without_its_tower_serves_without_it_and_one_with_half_is_refused() {
    let program = Program::open(&Source::dir(models()), "smolvla_mini.poem").unwrap();
    let dir = Scratch::new("smolvla-text");
    let text = smolvla_hf(
        dir.path(),
        &SmolVla {
            vision: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let dir = Scratch::new("smolvla-half");
    let half = smolvla_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| !name.contains("connector"));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_smolvla_entry_a_width_off_is_caught() {
    let program = edited(
        "smolvla_base.poem",
        "expert_inter = 2048",
        "expert_inter = 2304",
    )
    .unwrap();
    let why = lanes_against(&program, "smolvla-base-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("2304"), "{why}");
}

#[test]
fn a_smolvla_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "smolvla-mini-vision-bf16-kv-bf16",
        "smolvla_mini.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_bf16_smolvla_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("smolvla-stored");
    let src = smolvla_hf(dir.path(), &BASE);
    let why = gate_as_stored(
        "smolvla-base-u4g64-kv-bf16",
        "smolvla_base.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
