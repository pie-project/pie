//! The Stable Audio family's closure: every older deployment of the
//! `stable_audio` package is served by the program of its size (`gate`,
//! `gate_by_target`), the release read alike, as stored where it stores
//! what is served.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::stable_audio::{
    MINI, OPEN_1P0, stable_audio_checkpoint, stable_audio_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MOVED: [(&str, &str); 2] = [
    ("stable-audio-open-1.0", "stable_audio_open_1p0.poem"),
    ("stable-audio-mini", "stable_audio_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("stable_audio", &MOVED), (3, 3));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("stable-audio");
    let src = stable_audio_checkpoint(dir.path(), &OPEN_1P0);
    reads_release(
        "stable_audio_open_1p0.poem",
        &src,
        &[
            "stable-audio-open-1.0-bf16-kv-bf16",
            "stable-audio-open-1.0-u8g64-kv-bf16",
        ],
    );
    let dir = Scratch::new("stable-audio-mini");
    let src = stable_audio_checkpoint(dir.path(), &MINI);
    reads_release(
        "stable_audio_mini.poem",
        &src,
        &["stable-audio-mini-bf16-kv-bf16"],
    );
}

#[test]
fn a_release_s_weight_normed_convolutions_read_alike() {
    // The original release stores each VAE convolution weight-normed
    // (`.weight_v` beside `.weight_g`); the reader takes `weight_v`.
    let dir = Scratch::new("stable-audio-wn");
    let src = stable_audio_checkpoint_with(dir.path(), &MINI, |tensors| {
        for t in tensors.iter_mut() {
            if t.0.starts_with("pretransform.") && t.0.ends_with(".weight") {
                t.0 = format!("{}_v", t.0);
            }
        }
    });
    reads_release(
        "stable_audio_mini.poem",
        &src,
        &["stable-audio-mini-bf16-kv-bf16"],
    );
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("stable-audio-u8");
    let src = stable_audio_checkpoint(dir.path(), &OPEN_1P0);
    let why = gate_as_stored(
        "stable-audio-open-1.0-u8g64-kv-bf16",
        "stable_audio_open_1p0.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("stable_audio_open_1p0.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "stable-audio-mini-bf16-kv-bf16",
        "stable_audio_mini.poem",
        "    ffn = 512,",
        "    ffn = 640,",
    );
    assert!(why.contains("ff1") || why.contains("ff2"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("stable-audio-extent");
    let src = stable_audio_checkpoint_with(dir.path(), &MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "model.model.transformer.layers.0.cross_attn.to_q.weight")
            .unwrap();
        q.1 = vec![320, 256];
    });
    let why = gate(
        "stable-audio-mini-bf16-kv-bf16",
        "stable_audio_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("to_q"), "{why}");
}
