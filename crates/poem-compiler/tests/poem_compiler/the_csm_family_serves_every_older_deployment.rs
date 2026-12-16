//! The CSM family's closure: every older deployment of the `csm` package is
//! served by the program of its size (`gate`, `gate_by_target`), the
//! release read alike, as stored where it stores what is served.
//!
//! The release embeds a frame's row from its codes alone, where the older
//! package adds a text token's row to every one. The program's text table
//! ends in a row of zeros for a frame's token: an intended divergence. Each
//! older deployment is gated to differ, and to be alike without that row.

use crate::equivalence::altered::altered_models;
use crate::equivalence::audio::{reads_release, served_every};
use crate::equivalence::csm::{CSM_1B, CSM_MINI, csm_checkpoint, csm_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, within};

const MOVED: [(&str, &str); 2] = [("csm-1b", "csm_1b.poem"), ("csm-mini", "csm_mini.poem")];

/// The entries without the text table's zero row.
fn without_the_zero_row() -> Scratch {
    let row = ("    text_zeros = 1,\n", "    text_zeros = 0,\n");
    altered_models(
        &["csm_1b.poem", "csm_mini.poem"],
        &[
            ("csm_1b.poem", row.0, row.1),
            ("csm_mini.poem", row.0, row.1),
        ],
    )
}

#[test]
fn the_zero_row_sets_each_size_s_program_apart() {
    for (deployment, entry) in [
        ("csm-1b-bf16-kv-bf16", "csm_1b.poem"),
        ("csm-1b-u8g64-kv-bf16", "csm_1b.poem"),
        ("csm-mini-bf16-kv-bf16", "csm_mini.poem"),
    ] {
        let why = gate(deployment, entry, None, None).expect_err(deployment);
        assert!(why.contains("text_embed"), "{why}");
    }
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program_without_the_row() {
    let older = without_the_zero_row();
    within(older.path(), || {
        assert_eq!(served_every("csm", &MOVED), (3, 3));
    });
}

#[test]
fn each_deployment_reads_the_release_as_its_older_one_does_without_the_row() {
    let older = without_the_zero_row();
    within(older.path(), || {
        let dir = Scratch::new("csm");
        let src = csm_checkpoint(dir.path(), &CSM_1B);
        reads_release(
            "csm_1b.poem",
            &src,
            &["csm-1b-bf16-kv-bf16", "csm-1b-u8g64-kv-bf16"],
        );
        let dir = Scratch::new("csm-mini");
        let src = csm_checkpoint(dir.path(), &CSM_MINI);
        reads_release("csm_mini.poem", &src, &["csm-mini-bf16-kv-bf16"]);
    });
}

#[test]
fn a_bf16_release_served_as_the_u8g64_deployment_is_caught() {
    let older = without_the_zero_row();
    within(older.path(), || {
        let dir = Scratch::new("csm-u8");
        let src = csm_checkpoint(dir.path(), &CSM_1B);
        let why = gate_as_stored("csm-1b-u8g64-kv-bf16", "csm_1b.poem", &src, None).unwrap_err();
        assert!(why.contains("csm_1b.poem"), "{why}");
        assert!(!why.contains("text_embed"), "{why}");
    });
}

#[test]
fn an_entry_one_width_off_is_caught_naming_the_weight() {
    let off = altered_models(
        &["csm_mini.poem"],
        &[
            (
                "csm_mini.poem",
                "    text_zeros = 1,\n",
                "    text_zeros = 0,\n",
            ),
            ("csm_mini.poem", "    inter = 512,", "    inter = 640,"),
        ],
    );
    within(off.path(), || {
        let why = gate("csm-mini-bf16-kv-bf16", "csm_mini.poem", None, None).unwrap_err();
        assert!(why.contains("mlp"), "{why}");
    });
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("csm-extent");
    let src = csm_checkpoint_with(dir.path(), &CSM_MINI, |tensors| {
        let q = tensors
            .iter_mut()
            .find(|t| t.0 == "backbone_model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        q.1 = vec![320, 256];
    });
    let older = without_the_zero_row();
    within(older.path(), || {
        let why = gate("csm-mini-bf16-kv-bf16", "csm_mini.poem", Some(&src), None).unwrap_err();
        assert!(why.contains("q_proj"), "{why}");
    });
}

/// The released tokenizer, where a machine holds it (the end-to-end suite's
/// sources), reads as the program's spec states.
#[test]
#[ignore = "reads the released tokenizer from the end-to-end suite's sources"]
fn the_released_tokenizer_reads_as_the_spec_states() {
    crate::equivalence::audio::reads_released_tokenizer(
        "csm_1b.poem",
        "unsloth--csm-1b",
        "tokenizer.json",
    );
}
