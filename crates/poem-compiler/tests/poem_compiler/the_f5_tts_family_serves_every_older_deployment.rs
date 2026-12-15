//! The F5-TTS family's closure: every older deployment of the `f5_tts`
//! package is served by the program of its size, gated weight by weight
//! (`gate`), imported to its one dtype as a target (`gate_by_target`), and,
//! where the release stores what it serves, as stored (`gate_as_stored`).

use std::collections::BTreeMap;

use crate::equivalence::f5_tts::{BASE, MINI, f5_tts_checkpoint, f5_tts_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 2] = [
    ("f5-tts", "f5_tts_base.poem"),
    ("f5-tts-mini", "f5_tts_mini.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let moved: BTreeMap<&str, &str> = MOVED.into_iter().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "f5_tts"))
    {
        let id = d.model.id.as_str();
        let entry = moved
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        gate(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
    }
    assert_eq!((weighed, targeted), (3, 3));
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does() {
    for (c, entry, deployments) in [
        (
            &BASE,
            "f5_tts_base.poem",
            &["f5-tts-bf16-kv-bf16", "f5-tts-u8g64-kv-bf16"][..],
        ),
        (&MINI, "f5_tts_mini.poem", &["f5-tts-mini-bf16-kv-bf16"][..]),
    ] {
        let dir = Scratch::new("f5-tts");
        let src = f5_tts_checkpoint(dir.path(), c);
        for d in deployments {
            let alike = gate(d, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract && alike.lanes >= 3, "{d}: {alike:?}");
            let alike =
                gate_by_target(d, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{d}: {alike:?}");
        }
        // The release stores bf16: its bf16 deployment serves it as stored.
        let d = deployments[0];
        let alike = gate_as_stored(d, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{d}: {alike:?}");
    }
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let dir = Scratch::new("f5-tts-u8");
    let src = f5_tts_checkpoint(dir.path(), &BASE);
    let why = gate_as_stored("f5-tts-u8g64-kv-bf16", "f5_tts_base.poem", &src, None).unwrap_err();
    assert!(why.contains("f5_tts_base.poem"), "{why}");
}

#[test]
fn a_size_s_program_against_another_size_is_caught() {
    let why = gate("f5-tts-bf16-kv-bf16", "f5_tts_mini.poem", None, None).unwrap_err();
    assert!(why.contains("f5_tts_mini.poem"), "{why}");
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let why = crate::equivalence::audio::traced_otherwise(
        "f5-tts-mini-bf16-kv-bf16",
        "f5_tts_mini.poem",
        "ffn = 512,",
        "ffn = 640,",
    );
    assert!(why.contains("ff1") || why.contains("ff2"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("f5-tts-extent");
    let src = f5_tts_checkpoint_with(dir.path(), &MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0.ends_with("transformer_blocks.0.attn.to_q.weight"))
            .unwrap();
        q.1 = vec![320, 256];
    });
    let why = gate(
        "f5-tts-mini-bf16-kv-bf16",
        "f5_tts_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("to_q"), "{why}");
}

#[test]
fn a_deployment_s_weights_at_another_precision_are_caught() {
    // The DiT's projections u8g64 where the deployment serves bf16.
    let why = gate_with("f5-tts-bf16-kv-bf16", "f5_tts_base.poem", None, None, |k| {
        k.precisions.clear();
        k.weights = Some(poem::Dtype::U8g64);
    })
    .unwrap_err();
    assert!(why.contains("f5_tts_base.poem"), "{why}");
}

/// The released vocabulary list, where a machine holds it (the end-to-end
/// suite's sources), reads as the program's spec states: each text spelled
/// as the release's own `list_str_to_idx` spells it, one higher.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    for entry in ["f5_tts_base.poem", "f5_tts_mini.poem"] {
        crate::equivalence::audio::reads_released_tokenizer(
            entry,
            "SWivid--F5-TTS",
            "F5TTS_v1_Base/vocab.txt",
        );
    }
}
