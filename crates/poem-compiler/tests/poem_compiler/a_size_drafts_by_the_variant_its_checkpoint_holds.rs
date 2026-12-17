//! A size with two block drafters, variants of one: a checkpoint holds one,
//! which the reads tell by what its head stores (a convolution and candidate
//! selector, a Markov head, neither). The size opened for that one drafts by
//! it; opened for the other, it reads no head the checkpoint holds. Each
//! publishes its own block's shape.

use crate::equivalence::{
    Dflash, Layout, Qwen35, Readout, Scratch, imported, loads, program, qwen35_checkpoint,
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

fn holding(c: &Qwen35, head: Dflash, name: &str) -> (Scratch, ztensor::Source) {
    let dir = Scratch::new(name);
    let c = Qwen35 {
        dflash: Some(head),
        ..*c
    };
    let src = qwen35_checkpoint(dir.path(), &c, Layout::Hf);
    (dir, src)
}

/// `stem` opened to draft by `drafter`.
fn entry(stem: &str, drafter: &str) -> String {
    format!("{stem}(drafter={drafter})")
}

fn live(entry: &str, src: &ztensor::Source) -> Vec<String> {
    program(entry)
        .live_parts(src)
        .unwrap()
        .into_iter()
        .collect()
}

/// `stem` opened for `held` drafts by it over `src`; opened for `other`,
/// whose head `src` does not hold, it is refused.
fn drafts(stem: &str, src: &ztensor::Source, held: &str, other: &str) {
    let d = imported(
        &entry(stem, held),
        poem::Dtype::U4g64.into(),
        &[],
        Some(held),
    )
    .unwrap_or_else(|e| panic!("{held}: {e}"));
    loads(&d, src).unwrap_or_else(|e| panic!("{held}: {e}"));
    assert!(
        program(&entry(stem, other))
            .serving_parts(src, None, Some(other))
            .is_err(),
        "{other} over {held}'s head"
    );
    let wrong = imported(
        &entry(stem, other),
        poem::Dtype::U4g64.into(),
        &[],
        Some(other),
    )
    .unwrap_or_else(|e| panic!("{other}: {e}"));
    assert!(loads(&wrong, src).is_err(), "{other} over {held}'s head");
}

/// The block shape `stem` opened for `drafter` publishes: its rows, mask
/// token and the row its proposals are read from.
fn block(stem: &str, drafter: &str) -> (u64, u64, u64) {
    let meta: serde_json::Value =
        serde_json::from_str(&program(&entry(stem, drafter)).meta()).unwrap();
    let at = |key: &str| {
        meta["draft"]["block"][key]
            .as_u64()
            .unwrap_or_else(|| panic!("{stem} {drafter}: {meta}"))
    };
    assert!(meta["draft"].get("blocks").is_none(), "{meta}");
    (at("rows"), at("mask_token"), at("proposals_from"))
}

#[test]
fn a_size_opened_for_a_block_drafter_publishes_that_one_s_block() {
    assert_eq!(block("qwen36_35b_a3b", "dflash"), (16, 248_077, 1));
    assert_eq!(block("qwen36_35b_a3b", "dflash2"), (8, 248_077, 1));
    assert_eq!(block("qwen38_27b", "dflash2").0, 8);
    assert_eq!(block("qwen38_27b", "dspark").0, 15);
}

#[test]
fn qwen_3_8_27b_drafts_by_dflash2_or_dspark_as_its_checkpoint_holds() {
    let stem = "qwen38_27b";
    let (_a, dflash2) = holding(&D27B_38, DFLASH2_38, "q38-dflash2");
    let (_b, dspark) = holding(&D27B_38, DSPARK_38, "q38-dspark");
    assert_eq!(live(&entry(stem, "dflash2"), &dflash2), ["dflash2"]);
    assert_eq!(live(&entry(stem, "dspark"), &dspark), ["dspark"]);
    drafts(stem, &dflash2, "dflash2", "dspark");
    drafts(stem, &dspark, "dspark", "dflash2");
}

#[test]
fn qwen_3_6_35b_a3b_drafts_by_dflash_or_dflash2_as_its_checkpoint_holds() {
    let stem = "qwen36_35b_a3b";
    // DFlash2's head: DFlash's widths, its blocks under a convolution, a
    // candidate selector.
    let dflash2 = Dflash {
        conv: Some((2, 16)),
        readout: Some((Readout::Selector, 256)),
        ..DFLASH_36
    };
    let (_a, one) = holding(&A3B_36, DFLASH_36, "q36-dflash");
    let (_b, two) = holding(&A3B_36, dflash2, "q36-dflash2");
    assert_eq!(live(&entry(stem, "dflash"), &one), ["dflash"]);
    assert_eq!(live(&entry(stem, "dflash2"), &two), ["dflash2"]);
    drafts(stem, &one, "dflash", "dflash2");
    drafts(stem, &two, "dflash2", "dflash");
}
