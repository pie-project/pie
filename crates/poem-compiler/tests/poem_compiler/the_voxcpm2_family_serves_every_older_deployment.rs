//! The VoxCPM2 family's closure: every older deployment of the `voxcpm2`
//! package is served by the program of its size (`gate`, `gate_by_target`),
//! the release read alike, as stored where it stores what is served.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::voxcpm2::{
    VOXCPM2_2B, VOXCPM2_MINI, voxcpm2_checkpoint, voxcpm2_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MOVED: [(&str, &str); 2] = [
    ("voxcpm2", "voxcpm2_2b.poem"),
    ("voxcpm2-mini", "voxcpm2_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("voxcpm2", &MOVED), (3, 3));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("voxcpm2");
    let src = voxcpm2_checkpoint(dir.path(), &VOXCPM2_2B);
    reads_release(
        "voxcpm2_2b.poem",
        &src,
        &["voxcpm2-bf16-kv-bf16", "voxcpm2-u8g64-kv-bf16"],
    );
    let dir = Scratch::new("voxcpm2-mini");
    let src = voxcpm2_checkpoint(dir.path(), &VOXCPM2_MINI);
    reads_release("voxcpm2_mini.poem", &src, &["voxcpm2-mini-bf16-kv-bf16"]);
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("voxcpm2-u8");
    let src = voxcpm2_checkpoint(dir.path(), &VOXCPM2_2B);
    let why = gate_as_stored("voxcpm2-u8g64-kv-bf16", "voxcpm2_2b.poem", &src, None).unwrap_err();
    assert!(why.contains("voxcpm2_2b.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "voxcpm2-mini-bf16-kv-bf16",
        "voxcpm2_mini.poem",
        "dit_ffn = 512,",
        "dit_ffn = 640,",
    );
    assert!(why.contains("mlp"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("voxcpm2-extent");
    let src = voxcpm2_checkpoint_with(dir.path(), &VOXCPM2_MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "base_lm.layers.0.self_attn.q_proj.weight")
            .unwrap();
        q.1 = vec![640, 512];
    });
    let why = gate(
        "voxcpm2-mini-bf16-kv-bf16",
        "voxcpm2_mini.poem",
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
        "voxcpm2_2b.poem",
        "openbmb--VoxCPM2",
        "tokenizer.json",
    );
}
