//! The Kokoro family's closure: every older deployment of the `kokoro`
//! package is served by the program of its size (`gate`, `gate_by_target`),
//! the release read alike, as stored where it stores what is served.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::kokoro::{
    KOKORO_82M, KOKORO_MINI, kokoro_checkpoint, kokoro_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MOVED: [(&str, &str); 2] = [
    ("kokoro-82m", "kokoro_82m.poem"),
    ("kokoro-mini", "kokoro_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("kokoro", &MOVED), (3, 3));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("kokoro");
    let src = kokoro_checkpoint(dir.path(), &KOKORO_82M);
    reads_release(
        "kokoro_82m.poem",
        &src,
        &["kokoro-82m-bf16-kv-bf16", "kokoro-82m-u8g64-kv-bf16"],
    );
    let dir = Scratch::new("kokoro-mini");
    let src = kokoro_checkpoint(dir.path(), &KOKORO_MINI);
    reads_release("kokoro_mini.poem", &src, &["kokoro-mini-bf16-kv-bf16"]);
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("kokoro-u8");
    let src = kokoro_checkpoint(dir.path(), &KOKORO_82M);
    let why =
        gate_as_stored("kokoro-82m-u8g64-kv-bf16", "kokoro_82m.poem", &src, None).unwrap_err();
    assert!(why.contains("kokoro_82m.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "kokoro-mini-bf16-kv-bf16",
        "kokoro_mini.poem",
        "plbert_ffn = 256,",
        "plbert_ffn = 320,",
    );
    assert!(why.contains("ff1") || why.contains("ff2"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("kokoro-extent");
    let src = kokoro_checkpoint_with(dir.path(), &KOKORO_MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0.ends_with("attention.query.weight"))
            .unwrap();
        q.1 = vec![160, 128];
    });
    let why = gate(
        "kokoro-mini-bf16-kv-bf16",
        "kokoro_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("query"), "{why}");
}

/// The released character map, where a machine holds it (the end-to-end
/// suite's sources), reads as the program's spec states: each phoneme
/// string spelled as the release's pipeline looks it up.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    crate::equivalence::audio::reads_released_tokenizer(
        "kokoro_82m.poem",
        "hexgrad--Kokoro-82M",
        "config.json#vocab",
    );
}
