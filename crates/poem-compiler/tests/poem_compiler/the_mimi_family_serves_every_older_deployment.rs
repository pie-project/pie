//! The Mimi family's closure: every older deployment of the `mimi` package
//! is served by the program of its size, gated weight by weight, imported to
//! its one dtype and as stored, over a checkpoint of its size; and a program
//! that differs is caught.

use crate::equivalence::audio::{Fixture, edit_tensor, edited_lanes, gate_family};
use crate::equivalence::mimi::{Mimi, mimi_checkpoint, mimi_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MIMI: Mimi = Mimi {
    layers: 8,
    hidden: 512,
    heads: 8,
    kv_heads: 8,
    head_dim: 64,
    inter: 2048,
    num_filters: 64,
    ratios: &[8, 6, 5, 4],
    codebook_dim: 256,
    codebook_size: 2048,
    semantic_books: 1,
    acoustic_books: 31,
};
const MINI: Mimi = Mimi {
    layers: 2,
    hidden: 128,
    heads: 2,
    kv_heads: 2,
    head_dim: 64,
    inter: 256,
    num_filters: 32,
    ratios: &[4, 2],
    codebook_dim: 64,
    codebook_size: 256,
    semantic_books: 1,
    acoustic_books: 3,
};

const MOVED: [(&str, &str, Fixture); 2] = [
    ("mimi", "mimi_24khz.poem", |dir| mimi_checkpoint(dir, &MIMI)),
    ("mimi-mini", "mimi_mini.poem", |dir| {
        mimi_checkpoint(dir, &MINI)
    }),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    // The release at bf16 and u8g64, the miniature at bf16.
    assert_eq!(gate_family("mimi", &MOVED), (3, 3, 2));
}

#[test]
fn a_size_with_a_wrong_width_is_caught_naming_the_leaf() {
    let why = edited_lanes(
        "mimi-mini-bf16-kv-bf16",
        "mimi_mini.poem",
        "inter = 256",
        "inter = 512",
    )
    .unwrap_err();
    assert!(why.contains("fc1") || why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_of_another_width_is_caught_naming_the_tensor() {
    let dir = Scratch::new("mimi-wrong");
    let name = "decoder_transformer.layers.1.mlp.fc2.weight";
    let src = mimi_checkpoint_with(dir.path(), &MINI, |t| {
        edit_tensor(t, name, |t| t.1 = vec![128, 128]);
    });
    let why = gate("mimi-mini-bf16-kv-bf16", "mimi_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains(name), "{why}");
}

#[test]
fn a_checkpoint_missing_a_codebook_is_refused() {
    let dir = Scratch::new("mimi-missing");
    let src = mimi_checkpoint_with(dir.path(), &MINI, |t| {
        t.retain(|t| !t.0.contains("acoustic_residual_vector_quantizer.layers.2."));
    });
    let why = gate("mimi-mini-bf16-kv-bf16", "mimi_mini.poem", Some(&src), None).unwrap_err();
    assert!(why.contains("layers.2.codebook"), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("mimi-stored-u8");
    let src = mimi_checkpoint(dir.path(), &MIMI);
    let why = gate_as_stored("mimi-u8g64-kv-bf16", "mimi_24khz.poem", &src, None).unwrap_err();
    assert!(why.contains("mimi_24khz.poem"), "{why}");
}
