//! The Chatterbox family's closure: every older deployment of the
//! `chatterbox` package is served by the program of its size (`gate`,
//! `gate_by_target`), the release read alike, as stored where it stores
//! what is served.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::chatterbox::{
    CHATTERBOX, CHATTERBOX_MINI, chatterbox_checkpoint, chatterbox_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MOVED: [(&str, &str); 2] = [
    ("chatterbox", "chatterbox_0p5b.poem"),
    ("chatterbox-mini", "chatterbox_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("chatterbox", &MOVED), (3, 3));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("chatterbox");
    let src = chatterbox_checkpoint(dir.path(), &CHATTERBOX);
    reads_release(
        "chatterbox_0p5b.poem",
        &src,
        &["chatterbox-bf16-kv-bf16", "chatterbox-u8g64-kv-bf16"],
    );
    let dir = Scratch::new("chatterbox-mini");
    let src = chatterbox_checkpoint(dir.path(), &CHATTERBOX_MINI);
    reads_release(
        "chatterbox_mini.poem",
        &src,
        &["chatterbox-mini-bf16-kv-bf16"],
    );
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("chatterbox-u8");
    let src = chatterbox_checkpoint(dir.path(), &CHATTERBOX);
    let why = gate_as_stored(
        "chatterbox-u8g64-kv-bf16",
        "chatterbox_0p5b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("chatterbox_0p5b.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "chatterbox-mini-bf16-kv-bf16",
        "chatterbox_mini.poem",
        "    inter = 512,",
        "    inter = 640,",
    );
    assert!(why.contains("mlp"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("chatterbox-extent");
    let src = chatterbox_checkpoint_with(dir.path(), &CHATTERBOX_MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "tfmr.layers.0.self_attn.q_proj.weight")
            .unwrap();
        q.1 = vec![320, 256];
    });
    let why = gate(
        "chatterbox-mini-bf16-kv-bf16",
        "chatterbox_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("q_proj"), "{why}");
}

/// The released tokenizer, where a machine holds it (the end-to-end suite's
/// sources), reads as the program's spec states.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    crate::equivalence::audio::reads_released_tokenizer(
        "chatterbox_0p5b.poem",
        "ResembleAI--chatterbox",
        "tokenizer.json",
    );
}
