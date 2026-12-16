//! The ZONOS3 family's closure: every older deployment of the `zonos3`
//! package is served by the program of its size (`gate`, `gate_by_target`),
//! the release (its GGUF's tensor names) read alike, as stored where it
//! stores what is served. Its layers' adapter is applied only where the
//! audio front end is not served, as the older package does.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::zonos3::{
    ZONOS3_MINI, ZONOS3_SIM, zonos3_checkpoint, zonos3_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const MOVED: [(&str, &str); 2] = [
    ("zonos3-mini", "zonos3_mini.poem"),
    ("zonos3-sim", "zonos3_sim.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("zonos3", &MOVED), (6, 6));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    let dir = Scratch::new("zonos3");
    let src = zonos3_checkpoint(dir.path(), &ZONOS3_MINI, false);
    reads_release(
        "zonos3_mini.poem",
        &src,
        &["zonos3-mini-bf16-kv-bf16", "zonos3-mini-u4g64-kv-bf16"],
    );
    let dir = Scratch::new("zonos3-audio");
    let src = zonos3_checkpoint(dir.path(), &ZONOS3_MINI, true);
    reads_release(
        "zonos3_mini.poem",
        &src,
        &["zonos3-mini-audio-bf16-kv-bf16"],
    );
    let dir = Scratch::new("zonos3-sim");
    let src = zonos3_checkpoint(dir.path(), &ZONOS3_SIM, true);
    reads_release("zonos3_sim.poem", &src, &["zonos3-sim-audio-bf16-kv-bf16"]);
}

#[test]
fn a_bf16_release_served_as_the_u4g64_deployment_is_caught() {
    let dir = Scratch::new("zonos3-u4");
    let src = zonos3_checkpoint(dir.path(), &ZONOS3_MINI, false);
    let why =
        gate_as_stored("zonos3-mini-u4g64-kv-bf16", "zonos3_mini.poem", &src, None).unwrap_err();
    assert!(why.contains("zonos3_mini.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "zonos3-sim-bf16-kv-bf16",
        "zonos3_sim.poem",
        "    dense_inter = 2048,",
        "    dense_inter = 2560,",
    );
    assert!(why.contains("mlp"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("zonos3-extent");
    let src = zonos3_checkpoint_with(dir.path(), &ZONOS3_SIM, true, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "blk.3.attn_q.weight")
            .expect("a q projection");
        q.1 = vec![640, 1024];
    });
    let why = gate(
        "zonos3-sim-audio-bf16-kv-bf16",
        "zonos3_sim.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("attn_q"), "{why}");
}

/// The released tokenizer, where a machine holds it (the end-to-end suite's
/// sources), reads as the program's spec states. The release's GGUF holds
/// it under a metadata key, and the file is that string: each text spelled
/// as the release's tokenizer spells it, 4 higher.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    for entry in ["zonos3_mini.poem", "zonos3_sim.poem"] {
        crate::equivalence::audio::reads_released_tokenizer(
            entry,
            "Zyphra--ZONOS3-Mini",
            "lm/zonos3_mini/tokenizer/superbpe8192.json",
        );
    }
}
