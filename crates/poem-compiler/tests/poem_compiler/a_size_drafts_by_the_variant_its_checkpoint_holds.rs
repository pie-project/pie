//! A size with two block drafters, variants of one (`by_part`): a
//! checkpoint holds one, which the reads tell by what its head stores (a
//! convolution and candidate selector, a Markov head, neither), and each
//! older deployment drafting by one serves alike over a checkpoint holding
//! it; over one holding the other, it is caught.

use crate::equivalence::{
    Dflash, Layout, Qwen35, Readout, Scratch, added_tokens, gate, qwen35_checkpoint,
};

const D27B_38: Qwen35 = Qwen35 {
    vocab: 248_320,
    hidden: 5120,
    layers: 64,
    attn_every: 4,
    q_heads: 24,
    kv_heads: 4,
    head_dim: 256,
    k_heads: 16,
    v_heads: 48,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 17408,
    tied: false,
    vision: None,
    mtp: false,
    eagle: false,
    routed: None,
    dflash: None,
};

/// Qwen 3.8 27B's DFlash2 head: five taps, blocks under a convolution, a
/// candidate selector.
const DFLASH2_38: Dflash = Dflash {
    taps: 5,
    blocks: 5,
    q_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    inter: 17408,
    conv: Some((2, 16)),
    readout: Some((Readout::Selector, 256)),
};

/// Its DSpark head: five taps, plain blocks, a Markov head.
const DSPARK_38: Dflash = Dflash {
    conv: None,
    readout: Some((Readout::Markov, 256)),
    ..DFLASH2_38
};

const A3B_36: Qwen35 = Qwen35 {
    vocab: 248_320,
    hidden: 2048,
    layers: 40,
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
    routed: Some((256, 512)),
    dflash: None,
};

/// Qwen 3.6 35B-A3B's DFlash head: eight taps, six plain blocks.
const DFLASH_36: Dflash = Dflash {
    taps: 8,
    blocks: 6,
    q_heads: 32,
    kv_heads: 8,
    head_dim: 128,
    inter: 6144,
    conv: None,
    readout: None,
};

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap()
}

fn holding(c: &Qwen35, head: Dflash, name: &str) -> (Scratch, ztensor::Source) {
    let dir = Scratch::new(name);
    let c = Qwen35 {
        dflash: Some(head),
        ..*c
    };
    let src = qwen35_checkpoint(dir.path(), &c, Layout::Hf);
    (dir, src)
}

fn live(entry: &str, src: &ztensor::Source) -> Vec<String> {
    program(entry)
        .live_parts(src)
        .unwrap()
        .into_iter()
        .collect()
}

#[test]
fn qwen_3_8_27b_drafts_by_dflash2_or_dspark_as_its_checkpoint_holds() {
    let ids = added_tokens("qwen35_added_tokens");
    let entry = "qwen38_27b.poem";
    let (_a, dflash2) = holding(&D27B_38, DFLASH2_38, "q38-dflash2");
    let (_b, dspark) = holding(&D27B_38, DSPARK_38, "q38-dspark");
    assert_eq!(live(entry, &dflash2), ["dflash2", "self"]);
    assert_eq!(live(entry, &dspark), ["dspark", "self"]);
    for (deployment, src) in [
        ("qwen38-27b-dflash2-u4g64-kv-bf16", &dflash2),
        ("qwen38-27b-dspark-u4g64-kv-bf16", &dspark),
    ] {
        let alike =
            gate(deployment, entry, Some(src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
    // Drafting by DSpark over a checkpoint holding DFlash2's head.
    assert!(
        gate(
            "qwen38-27b-dspark-u4g64-kv-bf16",
            entry,
            Some(&dflash2),
            Some(&ids)
        )
        .is_err()
    );
}

#[test]
fn qwen_3_6_35b_a3b_drafts_by_dflash_or_dflash2_as_its_checkpoint_holds() {
    let ids = added_tokens("qwen35_added_tokens");
    let entry = "qwen36_35b_a3b.poem";
    // DFlash2's head: DFlash's widths, its blocks under a convolution, a
    // candidate selector.
    let dflash2 = Dflash {
        conv: Some((2, 16)),
        readout: Some((Readout::Selector, 256)),
        ..DFLASH_36
    };
    let (_a, one) = holding(&A3B_36, DFLASH_36, "q36-dflash");
    let (_b, two) = holding(&A3B_36, dflash2, "q36-dflash2");
    assert_eq!(live(entry, &one), ["dflash"]);
    assert_eq!(live(entry, &two), ["dflash2"]);
    let alike = gate(
        "qwen36-35b-a3b-dflash-u4g64-kv-bf16",
        entry,
        Some(&one),
        Some(&ids),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{alike:?}");
    // DFlash's deployment over DFlash2's head is caught.
    assert!(
        gate(
            "qwen36-35b-a3b-dflash-u4g64-kv-bf16",
            entry,
            Some(&two),
            Some(&ids)
        )
        .is_err()
    );
}
