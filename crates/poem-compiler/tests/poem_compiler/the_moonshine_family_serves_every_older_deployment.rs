//! The Moonshine family's closure: every older deployment of the
//! `moonshine` package is served by the program of its size, gated weight by
//! weight, imported to its one dtype and as stored, over a checkpoint of its
//! size; and a program that differs is caught.

use crate::equivalence::audio::{Fixture, edit_tensor, edited_lanes, gate_family};
use crate::equivalence::moonshine::{Moonshine, moonshine_checkpoint, moonshine_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const BASE: Moonshine = Moonshine {
    vocab: 32768,
    d_model: 416,
    ffn: 1664,
    layers: 8,
};
const TINY: Moonshine = Moonshine {
    vocab: 32768,
    d_model: 288,
    ffn: 1152,
    layers: 6,
};
const MINI: Moonshine = Moonshine {
    vocab: 4096,
    d_model: 208,
    ffn: 416,
    layers: 2,
};

const MOVED: [(&str, &str, Fixture); 3] = [
    ("moonshine-base", "moonshine_base.poem", |dir| {
        moonshine_checkpoint(dir, &BASE)
    }),
    ("moonshine-tiny", "moonshine_tiny.poem", |dir| {
        moonshine_checkpoint(dir, &TINY)
    }),
    ("moonshine-mini", "moonshine_mini.poem", |dir| {
        moonshine_checkpoint(dir, &MINI)
    }),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    // Each size at bf16 alone.
    assert_eq!(gate_family("moonshine", &MOVED), (3, 3, 3));
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    let why = edited_lanes(
        "moonshine-tiny-bf16-kv-bf16",
        "moonshine_tiny.poem",
        "ffn = 1152",
        "ffn = 1664",
    )
    .unwrap_err();
    assert!(why.contains("fc1"), "{why}");
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    let dir = Scratch::new("moonshine-wrong");
    let src = moonshine_checkpoint_with(dir.path(), &TINY, |t| {
        edit_tensor(t, "model.decoder.layers.1.mlp.fc1.weight", |t| {
            t.1 = vec![1152, 288];
        });
    });
    let why = gate(
        "moonshine-tiny-bf16-kv-bf16",
        "moonshine_tiny.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(
        why.contains("model.decoder.layers.1.mlp.fc1.weight"),
        "{why}"
    );
}

#[test]
fn a_projection_stored_at_another_dtype_is_caught_as_stored() {
    let dir = Scratch::new("moonshine-f32");
    let src = moonshine_checkpoint_with(dir.path(), &TINY, |t| {
        edit_tensor(t, "model.encoder.layers.0.self_attn.q_proj.weight", |t| {
            t.2 = "F32";
        });
    });
    let why = gate_as_stored(
        "moonshine-tiny-bf16-kv-bf16",
        "moonshine_tiny.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("moonshine_tiny.poem"), "{why}");
}

#[test]
fn a_release_s_tokenizer_is_stated_and_a_miniature_reads_none() {
    let open = |entry: &str| {
        poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            entry,
        )
        .unwrap()
    };
    let base = open("moonshine_base.poem");
    let (spec, _) = &base.tokenizers()["tokenizer"];
    assert_eq!(spec.vocab, 32768);
    assert_eq!(spec.specials["</s>"], 2);
    assert!(open("moonshine_mini.poem").tokenizers().is_empty());
}
