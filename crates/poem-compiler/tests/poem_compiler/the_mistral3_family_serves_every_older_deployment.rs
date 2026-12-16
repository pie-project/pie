//! The Mistral 3 family's closure: every older deployment of the `mistral3`
//! package is served by the program of its size (`lib/mistral3.poem`), with
//! Pixtral's tower (the part `vision`) and without, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`) and,
//! where a release stores it so (bf16), served as stored, each over a
//! fixture checkpoint of the size's widths.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::closure::{Gated, gate_family};
use crate::equivalence::mistral3::{Mistral3, Pixtral, mistral3_checkpoint};
use crate::equivalence::{Scratch, added_tokens, gate, gate_with, models};

const SMALL_3P1: Mistral3 = Mistral3 {
    vocab: 131_072,
    hidden: 5120,
    layers: 40,
    q_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    inter: 32768,
    vision: Some(Pixtral {
        depth: 24,
        hidden: 1024,
        heads: 16,
        head_dim: 64,
        inter: 4096,
        patch: 14,
    }),
};

const MINI: Mistral3 = Mistral3 {
    vocab: 32768,
    hidden: 1024,
    layers: 4,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 128,
    inter: 4096,
    vision: Some(Pixtral {
        depth: 2,
        hidden: 512,
        heads: 8,
        head_dim: 64,
        inter: 1024,
        patch: 14,
    }),
};

/// Each moved size's model id, the entry serving it, and its dimensions.
const MOVED: [(&str, &str, Mistral3); 4] = [
    (
        "mistral-small-3.1-24b",
        "mistral_small_3p1_24b.poem",
        SMALL_3P1,
    ),
    (
        "devstral-small-24b",
        "devstral_small_24b.poem",
        Mistral3 {
            vision: None,
            ..SMALL_3P1
        },
    ),
    (
        "ministral-8b",
        "ministral_8b.poem",
        Mistral3 {
            vocab: 131_072,
            hidden: 4096,
            layers: 36,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 12288,
            vision: None,
        },
    ),
    ("mistral3-mini", "mistral3_mini.poem", MINI),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Hf;

#[test]
fn every_older_mistral_3_deployment_is_served_by_its_size_s_program() {
    let entries: BTreeMap<&str, &str> = MOVED.iter().map(|(id, e, _)| (*id, *e)).collect();
    let sizes: BTreeMap<&str, Mistral3> = MOVED.iter().map(|(id, _, c)| (*id, *c)).collect();
    let ids = added_tokens("mistral3_added_tokens");
    let gated = gate_family(
        &["mistral3"],
        &entries,
        Some(&ids),
        Hf,
        |dtype| (dtype == poem::Dtype::Bf16).then_some(Hf),
        |dir, id, Hf| mistral3_checkpoint(dir, &sizes[id], |_| {}),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 14,
            targeted: 14,
            stored: 9,
        }
    );
}

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(models()), entry).unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn the_tower_is_a_part_its_checkpoint_holds_or_not() {
    let dir = Scratch::new("mistral3-mini-parts");
    let src = mistral3_checkpoint(dir.path(), &MINI, |_| {});
    let live: Vec<String> = program("mistral3_mini.poem")
        .live_parts(&src)
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(live, ["vision"]);
    // Half a tower is refused.
    let dir = Scratch::new("mistral3-mini-half");
    let src = mistral3_checkpoint(dir.path(), &MINI, |tensors| {
        tensors.retain(|t| !t.0.starts_with("vision_tower.transformer.layers.1."));
    });
    let why = program("mistral3_mini.poem").live_parts(&src).unwrap_err();
    assert!(
        format!("{why:#}").contains("vision_tower.transformer.layers.1."),
        "{why:#}"
    );
}

#[test]
fn a_program_serving_without_the_tower_its_deployment_serves_is_caught() {
    let why = gate_with(
        "mistral3-mini-vision-bf16-kv-bf16",
        "mistral3_mini.poem",
        None,
        Some(&added_tokens("mistral3_added_tokens")),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
}

#[test]
fn a_marker_pinned_off_the_release_s_id_is_caught() {
    let mut ids = added_tokens("mistral3_added_tokens");
    ids.insert("[IMG]".to_string(), 11);
    let why = gate(
        "mistral3-mini-vision-bf16-kv-bf16",
        "mistral3_mini.poem",
        None,
        Some(&ids),
    )
    .unwrap_err();
    assert!(why.contains("\"[IMG]\" is pinned at 10"), "{why}");
}

#[test]
fn a_tower_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("mistral3-mini-extent");
    let src = mistral3_checkpoint(dir.path(), &MINI, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "multi_modal_projector.linear_1.weight" {
                t.1 = vec![1024, 1024];
            }
        }
    });
    let why = gate(
        "mistral3-mini-vision-bf16-kv-bf16",
        "mistral3_mini.poem",
        Some(&src),
        Some(&added_tokens("mistral3_added_tokens")),
    )
    .unwrap_err();
    assert!(why.contains("linear_1"), "{why}");
}

#[test]
fn a_window_the_deployment_does_not_attend_over_is_caught() {
    // Devstral attends over every row in every layer; Ministral's widths
    // differ too, but a program attending otherwise is caught.
    let why = gate(
        "devstral-small-24b-bf16-kv-bf16",
        "ministral_8b.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("ministral_8b.poem"), "{why}");
}
