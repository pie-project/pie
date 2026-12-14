//! A program importing to its deployment's one dtype (`Knobs::weights`),
//! each group laid out as its `precisions(target)` states, serves what the
//! older deployment, stating each weight's precision, does, a release
//! imported to it reading into its contract. Every older deployment is gated
//! so in `the_qwen35_family_serves_every_older_deployment`.

use crate::a_program_drafts_a_block_as_its_older_deployments_do::D9B;
use crate::a_program_serves_what_its_older_deployment_does::{QWEN35_D0P8B, QWEN35_TINY};
use crate::a_routed_program_quantizes_as_its_older_deployments_do::A3B_MINI;
use crate::equivalence::{
    Layout, Qwen35, Scratch, added_tokens, gate_by_target, qwen35_checkpoint,
};

#[test]
fn a_release_is_imported_to_its_deployment_s_target_as_the_older_reads_it() {
    let ids = added_tokens("qwen35_added_tokens");
    let text = Qwen35 {
        mtp: false,
        ..QWEN35_D0P8B
    };
    let merged = Qwen35 { mtp: false, ..D9B };
    let cases: [(&str, &Qwen35, &[&str]); 4] = [
        (
            "qwen35_tiny.poem",
            &QWEN35_TINY,
            &["qwen35-tiny-u4g64-kv-bf16"],
        ),
        (
            "qwen35_d0p8b.poem",
            &text,
            &[
                "qwen35-d0.8b-u4g64-kv-bf16",
                "qwen35-d0.8b-vision-u4g64-kv-bf16",
                "qwen35-d0.8b-vision-u8g64-kv-bf16",
                "qwen35-d0.8b-bf16-kv-e4m3",
            ],
        ),
        (
            "qwen36_35b_a3b_mini.poem",
            &A3B_MINI,
            &["qwen36-35b-a3b-mini-u4g64-kv-bf16"],
        ),
        (
            "qwen35_d9b.poem",
            &merged,
            &["qwen35-d9b-dflash-u4g64-kv-bf16"],
        ),
    ];
    for (entry, c, deployments) in cases {
        let dir = Scratch::new("target");
        let src = qwen35_checkpoint(dir.path(), c, Layout::Hf);
        for deployment in deployments {
            let alike = gate_by_target(deployment, entry, Some(&src), Some(&ids))
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
}
