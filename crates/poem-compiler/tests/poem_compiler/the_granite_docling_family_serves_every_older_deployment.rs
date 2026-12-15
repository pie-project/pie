//! The Granite-Docling family's closure: every older deployment of the
//! `granite_docling` package is served by the program of its size, gated
//! weight by weight, by its one dtype as the import's target, and, where the
//! release stores it so, as stored; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::granite_docling::{
    GraniteDocling, granite_docling_hf, granite_docling_hf_with,
};
use crate::equivalence::{Scratch, added_tokens, gate_as_stored, gate_with, models};

const TWO_B: GraniteDocling = GraniteDocling {
    vocab: 133_800,
    hidden: 2048,
    layers: 24,
    q_heads: 16,
    kv_heads: 4,
    head_dim: 128,
    inter: 8192,
    vision: Some((27, 1152, 4304, 32, 3)),
    mtp: Some(3),
};

const MINI: GraniteDocling = GraniteDocling {
    vocab: 32768,
    hidden: 2048,
    layers: 4,
    q_heads: 16,
    kv_heads: 4,
    head_dim: 128,
    inter: 4096,
    vision: Some((4, 1152, 4304, 16, 3)),
    mtp: Some(1),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("granite_docling_added_tokens")
}

#[test]
fn every_older_granite_docling_deployment_is_served_by_its_size_s_program() {
    let entries = BTreeMap::from([
        ("granite-docling-v2-2b", "granite_docling_2b.poem"),
        ("granite-docling-v2-2b-mini", "granite_docling_2b_mini.poem"),
    ]);
    let dir = Scratch::new("granite-docling");
    let gated = closure(
        "granite_docling",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| granite_docling_hf(at, if id.ends_with("-mini") { &MINI } else { &TWO_B }),
        Some(&ids()),
        // The release stores bf16.
        |name| name.contains("-bf16-kv-"),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 7,
            targeted: 7,
            stored: 5
        }
    );
}

#[test]
fn a_granite_docling_checkpoint_serves_the_parts_it_holds_and_refuses_half_of_one() {
    let program = Program::open(&Source::dir(models()), "granite_docling_2b_mini.poem").unwrap();
    let dir = Scratch::new("granite-docling-parts");
    let whole = granite_docling_hf(dir.path(), &MINI);
    assert_eq!(
        program
            .live_parts(&whole)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        ["mtp", "vision"]
    );
    let dir = Scratch::new("granite-docling-text");
    let text = granite_docling_hf(
        dir.path(),
        &GraniteDocling {
            vision: None,
            mtp: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let dir = Scratch::new("granite-docling-half");
    let half = granite_docling_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| !name.starts_with("mtp.layers.0.mlp."));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("mtp"), "{why}");
}

#[test]
fn a_granite_docling_entry_a_width_off_is_caught() {
    let program = edited("granite_docling_2b.poem", "inter = 8192", "inter = 8448").unwrap();
    let why = lanes_against(&program, "granite-docling-v2-2b-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("8448"), "{why}");
}

#[test]
fn a_granite_docling_program_drafting_or_seeing_otherwise_than_its_deployment_is_caught() {
    // Drafting by MTP where the deployment does not.
    let why = gate_with(
        "granite-docling-v2-2b-vision-bf16-kv-bf16",
        "granite_docling_2b.poem",
        None,
        Some(&ids()),
        |knobs| {
            knobs
                .parts
                .get_or_insert_with(Default::default)
                .insert("mtp".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
    // Not seeing where it does.
    let why = gate_with(
        "granite-docling-v2-2b-vision-bf16-kv-bf16",
        "granite_docling_2b.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_bf16_granite_docling_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("granite-docling-stored");
    let src = granite_docling_hf(dir.path(), &MINI);
    let why = gate_as_stored(
        "granite-docling-v2-2b-mini-u4g64-kv-bf16",
        "granite_docling_2b_mini.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
