//! The PaddleOCR-VL family's closure: every older deployment of the
//! `paddleocr_vl` package is served by the program of its size, gated
//! weight by weight, by its one dtype as the import's target, and, where the
//! release stores it so, as stored; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Knobs, Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::paddleocr_vl::{PaddleOcrVl, paddleocr_vl_hf, paddleocr_vl_hf_with};
use crate::equivalence::{
    Scratch, added_tokens, gate_as_stored, gate_by_target, gate_with, models,
};

const P1P8: PaddleOcrVl = PaddleOcrVl {
    vocab: 103_424,
    hidden: 1024,
    layers: 18,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 128,
    inter: 3072,
    vision: Some((27, 1152, 4304, 27)),
};

const MINI: PaddleOcrVl = PaddleOcrVl {
    vocab: 32768,
    hidden: 512,
    layers: 4,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 128,
    inter: 1024,
    vision: Some((4, 512, 1024, 16)),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("paddleocr_vl_added_tokens")
}

#[test]
fn every_older_paddleocr_vl_deployment_is_served_by_its_size_s_program() {
    let entries = BTreeMap::from([
        ("paddleocr-vl-1.8", "paddleocr_vl_1p8.poem"),
        ("paddleocr-vl-mini", "paddleocr_vl_mini.poem"),
    ]);
    let dir = Scratch::new("paddleocr-vl");
    let gated = closure(
        "paddleocr_vl",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| {
            paddleocr_vl_hf(
                at,
                if id == "paddleocr-vl-mini" {
                    &MINI
                } else {
                    &P1P8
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
fn a_paddleocr_vl_checkpoint_without_its_tower_or_with_half_of_it_is_refused() {
    let program = Program::open(&Source::dir(models()), "paddleocr_vl_mini.poem").unwrap();
    let dir = Scratch::new("paddleocr-vl-parts");
    let whole = paddleocr_vl_hf(dir.path(), &MINI);
    assert_eq!(
        program
            .live_parts(&whole)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        ["vision"]
    );
    let dir = Scratch::new("paddleocr-vl-text");
    let text = paddleocr_vl_hf(
        dir.path(),
        &PaddleOcrVl {
            vision: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let knobs = Knobs {
        parts: Some(Default::default()),
        ..Knobs::default()
    };
    // Without the tower the names are any Llama-like decoder's.
    let refused = program.import(&text, poem::Platform::Cuda, &knobs);
    let why = format!("{:#}", refused.map(|_| ()).unwrap_err());
    assert!(why.contains("recognizes this checkpoint"), "{why}");
    let dir = Scratch::new("paddleocr-vl-half");
    let half = paddleocr_vl_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| !name.starts_with("mlp_AR."));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_paddleocr_vl_entry_a_width_off_is_caught() {
    let program = edited("paddleocr_vl_1p8.poem", "inter = 3072", "inter = 3200").unwrap();
    let why = lanes_against(&program, "paddleocr-vl-1.8-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("3200"), "{why}");
}

#[test]
fn a_paddleocr_vl_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let why = gate_with(
        "paddleocr-vl-mini-vision-bf16-kv-bf16",
        "paddleocr_vl_mini.poem",
        None,
        Some(&ids()),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_paddleocr_vl_checkpoint_a_projection_off_its_width_or_served_as_quantized_is_caught() {
    let dir = Scratch::new("paddleocr-vl-wide");
    let src = paddleocr_vl_hf_with(dir.path(), &MINI, |t| {
        for (name, shape, _) in t.iter_mut() {
            if name == "model.layers.2.mlp.up_proj.weight" {
                shape[0] += 64;
            }
        }
    });
    let why = gate_by_target(
        "paddleocr-vl-mini-u4g64-kv-bf16",
        "paddleocr_vl_mini.poem",
        Some(&src),
        Some(&ids()),
    )
    .unwrap_err();
    // Named by the weight it fills, at the extent the checkpoint holds.
    assert!(
        why.contains("'layers.2.mlp.up'") && why.contains("1088"),
        "{why}"
    );
    let dir = Scratch::new("paddleocr-vl-stored");
    let src = paddleocr_vl_hf(dir.path(), &MINI);
    let why = gate_as_stored(
        "paddleocr-vl-mini-u4g64-kv-bf16",
        "paddleocr_vl_mini.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
