//! The OmniVoice family's closure: every older deployment of the
//! `omnivoice` package is served by the program of its size (`gate`,
//! `gate_by_target`), the release read alike, as stored where it stores
//! what is served. Its part `audio` is two fields of the state, the audio
//! tokenizer's decoder and quantizer, served and cut together.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::omnivoice::{
    OMNIVOICE, OMNIVOICE_MINI, omnivoice_checkpoint, omnivoice_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MOVED: [(&str, &str); 2] = [
    ("omnivoice", "omnivoice_0p6b.poem"),
    ("omnivoice-mini", "omnivoice_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("omnivoice", &MOVED), (5, 5));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("omnivoice");
    let src = omnivoice_checkpoint(dir.path(), &OMNIVOICE, false);
    reads_release(
        "omnivoice_0p6b.poem",
        &src,
        &["omnivoice-bf16-kv-bf16", "omnivoice-u8g64-kv-bf16"],
    );
    let dir = Scratch::new("omnivoice-audio");
    let src = omnivoice_checkpoint(dir.path(), &OMNIVOICE, true);
    reads_release(
        "omnivoice_0p6b.poem",
        &src,
        &["omnivoice-audio-bf16-kv-bf16"],
    );
    let dir = Scratch::new("omnivoice-mini");
    let src = omnivoice_checkpoint(dir.path(), &OMNIVOICE_MINI, true);
    reads_release(
        "omnivoice_mini.poem",
        &src,
        &["omnivoice-mini-audio-bf16-kv-bf16"],
    );
    let dir = Scratch::new("omnivoice-mini-text");
    let src = omnivoice_checkpoint(dir.path(), &OMNIVOICE_MINI, false);
    reads_release(
        "omnivoice_mini.poem",
        &src,
        &["omnivoice-mini-bf16-kv-bf16"],
    );
}

#[test]
fn a_release_holding_half_the_audio_part_is_refused() {
    // The audio tokenizer's quantizer without its decoder: half the part.
    let dir = Scratch::new("omnivoice-half");
    let src = omnivoice_checkpoint_with(dir.path(), &OMNIVOICE_MINI, true, |tensors| {
        tensors.retain(|t| !t.0.starts_with("acoustic_decoder."));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "omnivoice_mini.poem",
    )
    .expect("the program opens");
    let why = format!("{}", program.live_parts(&src).unwrap_err());
    assert!(
        why.contains("some of the part `audio`'s weights") && why.contains("acoustic_decoder."),
        "{why}"
    );
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("omnivoice-u8");
    let src = omnivoice_checkpoint(dir.path(), &OMNIVOICE, false);
    let why =
        gate_as_stored("omnivoice-u8g64-kv-bf16", "omnivoice_0p6b.poem", &src, None).unwrap_err();
    assert!(why.contains("omnivoice_0p6b.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "omnivoice-mini-bf16-kv-bf16",
        "omnivoice_mini.poem",
        "    inter = 512,",
        "    inter = 640,",
    );
    assert!(why.contains("mlp"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("omnivoice-extent");
    let src = omnivoice_checkpoint_with(dir.path(), &OMNIVOICE_MINI, true, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "llm.layers.0.self_attn.q_proj.weight")
            .expect("a q projection");
        q.1 = vec![320, 256];
    });
    let why = gate(
        "omnivoice-mini-audio-bf16-kv-bf16",
        "omnivoice_mini.poem",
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
        "omnivoice_0p6b.poem",
        "k2-fsa--OmniVoice",
        "tokenizer.json",
    );
}
