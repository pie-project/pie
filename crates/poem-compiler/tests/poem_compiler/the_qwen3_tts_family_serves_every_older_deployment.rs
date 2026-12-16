//! The Qwen3-TTS family's closure: every older deployment of the
//! `qwen3_tts` package is served by the program of its size (`gate`), each
//! imported to its dtype as its target (`gate_by_target`): the talker at 8
//! bits beside a 4-bit predictor is what a u4g64 target lays out, the
//! family's only 4-bit recipe. The release read alike, as stored where it
//! stores what is served.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::qwen3_tts::{
    QWEN3_TTS_0P6B, QWEN3_TTS_1P7B_MINI, qwen3_tts_checkpoint, qwen3_tts_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_with};

const MOVED: [(&str, &str); 3] = [
    ("qwen3-tts-0.6b", "qwen3_tts_0p6b.poem"),
    ("qwen3-tts-1.7b", "qwen3_tts_1p7b.poem"),
    ("qwen3-tts-1.7b-mini", "qwen3_tts_1p7b_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("qwen3_tts", &MOVED), (7, 5));
}

#[test]
fn the_mixed_recipe_is_what_a_four_bit_target_lays_out() {
    // `[u8g64, u4g64]`: the talker at 8 bits, the predictor at 4; imported
    // to u4g64 as the target, the program lays the same out.
    for (d, entry) in [
        ("qwen3-tts-0.6b-u8g64-u4g64-kv-bf16", "qwen3_tts_0p6b.poem"),
        ("qwen3-tts-1.7b-u8g64-u4g64-kv-bf16", "qwen3_tts_1p7b.poem"),
    ] {
        gate_with(d, entry, None, None, |k| {
            k.precisions.clear();
            k.weights = Some(poem::Dtype::U4g64);
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("qwen3-tts-mini");
    let src = qwen3_tts_checkpoint(dir.path(), &QWEN3_TTS_1P7B_MINI);
    reads_release(
        "qwen3_tts_1p7b_mini.poem",
        &src,
        &["qwen3-tts-1.7b-mini-bf16-kv-bf16"],
    );
    let dir = Scratch::new("qwen3-tts-0p6b");
    let src = qwen3_tts_checkpoint(dir.path(), &QWEN3_TTS_0P6B);
    reads_release(
        "qwen3_tts_0p6b.poem",
        &src,
        &[
            "qwen3-tts-0.6b-bf16-kv-bf16",
            "qwen3-tts-0.6b-u8g64-kv-bf16",
        ],
    );
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("qwen3-tts-u8");
    let src = qwen3_tts_checkpoint(dir.path(), &QWEN3_TTS_0P6B);
    let why = gate_as_stored(
        "qwen3-tts-0.6b-u8g64-kv-bf16",
        "qwen3_tts_0p6b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen3_tts_0p6b.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "qwen3-tts-1.7b-mini-bf16-kv-bf16",
        "qwen3_tts_1p7b_mini.poem",
        "    pred_inter = 3072,",
        "    pred_inter = 2048,",
    );
    assert!(why.contains("mlp"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("qwen3-tts-extent");
    let src = qwen3_tts_checkpoint_with(dir.path(), &QWEN3_TTS_1P7B_MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "talker.model.layers.0.self_attn.q_proj.weight")
            .expect("a q projection");
        q.1 = vec![1024, 2048];
    });
    let why = gate(
        "qwen3-tts-1.7b-mini-bf16-kv-bf16",
        "qwen3_tts_1p7b_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("q_proj"), "{why}");
}

/// The released tokenizer, where a machine holds it (the end-to-end suite's
/// sources), reads as the program's spec states: its vocabulary and merges
/// pair with the added tokens its config names.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    for (entry, release) in [
        ("qwen3_tts_0p6b.poem", "Qwen--Qwen3-TTS-12Hz-0.6B-Base"),
        ("qwen3_tts_1p7b.poem", "Qwen--Qwen3-TTS-12Hz-1.7B-Base"),
    ] {
        crate::equivalence::audio::reads_released_tokenizer(
            entry,
            release,
            "vocab.json+merges.txt",
        );
    }
}
