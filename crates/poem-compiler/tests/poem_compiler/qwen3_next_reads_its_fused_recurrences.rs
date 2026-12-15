//! Qwen3-Next's release, read by the Qwen 3.5 family's program: each GDN's
//! q, k, v and z fused head by head and its beta and alpha, gathered apart
//! into the scan's order; its experts expert by expert. Each older
//! deployment of its miniature, bf16 or FP8, reads its release alike.

use crate::equivalence::{Layout, Qwen35, Scratch, gate, qwen35_checkpoint};

/// Qwen3-Next 80B-A3B's miniature.
const NEXT_MINI: Qwen35 = Qwen35 {
    vocab: 151_936,
    hidden: 2048,
    layers: 8,
    attn_every: 4,
    q_heads: 16,
    kv_heads: 2,
    head_dim: 256,
    k_heads: 16,
    v_heads: 32,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 512,
    tied: false,
    vision: None,
    mtp: false,
    eagle: false,
    routed: Some((16, 512)),
    dflash: None,
};

const ENTRY: &str = "qwen3_next_80b_a3b_mini.poem";

#[test]
fn qwen3_next_s_miniature_reads_its_release_as_its_older_deployments_do() {
    for (layout, deployment) in [
        (Layout::Next, "qwen3-next-80b-a3b-mini-bf16-kv-bf16"),
        (
            Layout::NextFp8,
            "qwen3-next-80b-a3b-mini-e4m3tile128a8-kv-e4m3",
        ),
    ] {
        let dir = Scratch::new(deployment);
        let src = qwen35_checkpoint(dir.path(), &NEXT_MINI, layout);
        let alike = gate(deployment, ENTRY, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn a_qwen3_next_gdn_is_gathered_head_by_head() {
    let dir = Scratch::new("next-gather");
    let src = qwen35_checkpoint(dir.path(), &NEXT_MINI, Layout::Next);
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY,
    )
    .unwrap();
    let knobs = poem::star::Knobs {
        compute: Some(poem::Dtype::Bf16),
        ..poem::star::Knobs::default()
    };
    let contract = program
        .import(&src, poem::Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e}"));
    let read = |name: &str| {
        let t = contract
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("no `{name}`"));
        format!("{:?}", t.expr)
    };
    // beta: each k-head's first two rows of `in_proj_ba` (two v-heads a
    // k-head), alpha the next two.
    assert!(
        read("layers.0.gdn.in_b").contains("[0, 1, 4, 5, 8, 9"),
        "{}",
        read("layers.0.gdn.in_b")
    );
    assert!(
        read("layers.0.gdn.in_a").contains("[2, 3, 6, 7, 10, 11"),
        "{}",
        read("layers.0.gdn.in_a")
    );
    assert!(
        read("layers.0.gdn.in_z").contains("in_proj_qkvz"),
        "{}",
        read("layers.0.gdn.in_z")
    );
}
