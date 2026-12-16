//! The Fish Drama-3 family's closure: every older deployment of the
//! `fish_drama3` package is served by the program of its size (`gate`), each
//! stating one dtype imported to it as its target (`gate_by_target`), the
//! release read alike, as stored where it stores what is served. The older
//! package's two-dtype recipes (bf16 beside FP8 experts) have no release
//! behind them and no one target: unservable by a target, listed.

use crate::equivalence::audio::{reads_release, served_every, traced_otherwise};
use crate::equivalence::fish_drama3::{
    FISH_DRAMA3, FISH_DRAMA3_MINI, fish_drama3_checkpoint, fish_drama3_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const MOVED: [(&str, &str); 2] = [
    ("fish-drama3", "fish_drama3_35b_a3b.poem"),
    ("fish-drama3-mini", "fish_drama3_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    assert_eq!(served_every("fish_drama3", &MOVED), (8, 6));
}

#[test]
fn the_two_dtype_recipes_are_unservable_by_a_target() {
    // `[bf16, e4m3tile128a8]`, with and without the audio decoder: no
    // release stores it, and no one target lays it out.
    let mixed: Vec<String> = poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| {
            d.package().is_some_and(|p| p.name() == "fish_drama3") && d.deploy.weights.len() == 2
        })
        .map(|d| d.name.clone())
        .collect();
    assert_eq!(mixed.len(), 2, "{mixed:?}");
    for d in &mixed {
        let why = gate_by_target(d, "fish_drama3_35b_a3b.poem", None, None).unwrap_err();
        assert!(why.contains("which no one target is"), "{why}");
    }
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    // The release holds its audio decoder, and the older package reads no
    // checkpoint without it: each deployment, text alone or not, reads it.
    let dir = Scratch::new("fish-drama3-mini-audio");
    let src = fish_drama3_checkpoint(dir.path(), &FISH_DRAMA3_MINI, true);
    reads_release(
        "fish_drama3_mini.poem",
        &src,
        &[
            "fish-drama3-mini-audio-bf16-kv-bf16",
            "fish-drama3-mini-bf16-kv-bf16",
            "fish-drama3-mini-u4g64-kv-bf16",
        ],
    );
}

#[test]
#[ignore = "the full release's fixture names some thirty thousand tensors"]
fn the_full_release_reads_as_its_older_deployments_do() {
    let dir = Scratch::new("fish-drama3");
    let src = fish_drama3_checkpoint(dir.path(), &FISH_DRAMA3, true);
    reads_release(
        "fish_drama3_35b_a3b.poem",
        &src,
        &[
            "fish-drama3-audio-bf16-kv-bf16",
            "fish-drama3-bf16-kv-bf16",
            "fish-drama3-u4g64-kv-bf16",
        ],
    );
}

#[test]
fn a_bf16_release_served_as_the_u4g64_deployment_is_caught() {
    let dir = Scratch::new("fish-drama3-u4");
    let src = fish_drama3_checkpoint(dir.path(), &FISH_DRAMA3_MINI, false);
    let why = gate_as_stored(
        "fish-drama3-mini-u4g64-kv-bf16",
        "fish_drama3_mini.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("fish_drama3_mini.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = traced_otherwise(
        "fish-drama3-mini-bf16-kv-bf16",
        "fish_drama3_mini.poem",
        "    shared_inter = 512,",
        "    shared_inter = 640,",
    );
    assert!(why.contains("shared"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("fish-drama3-extent");
    let src = fish_drama3_checkpoint_with(dir.path(), &FISH_DRAMA3_MINI, true, |tensors| {
        let o = tensors
            .iter_mut()
            .find(|t| t.0 == "model.language_model.layers.3.self_attn.o_proj.weight")
            .expect("an o projection");
        o.1 = vec![2048, 2048];
    });
    let why = gate(
        "fish-drama3-mini-audio-bf16-kv-bf16",
        "fish_drama3_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("o_proj"), "{why}");
}

/// The released tokenizer, where a machine holds it (the end-to-end suite's
/// sources), reads as the program's spec states.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    crate::equivalence::audio::reads_released_tokenizer(
        "fish_drama3_35b_a3b.poem",
        "fishaudio--drama-3",
        "tokenizer.json",
    );
}
