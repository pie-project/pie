//! Qwen 3.5 9B as a program: drafting by itself, by its MTP head, or by
//! z-lab's DFlash block drafter merged in under `aux.`, one at most.

use poem::Dtype;

use crate::equivalence::{
    Dflash, Layout, Qwen35, Scratch, imported, loads, program, qwen35_checkpoint,
};

const ENTRY: &str = "qwen35_d9b.poem";

pub(crate) const D9B: Qwen35 = Qwen35 {
    vocab: 248320,
    hidden: 4096,
    layers: 32,
    attn_every: 4,
    q_heads: 16,
    kv_heads: 4,
    head_dim: 256,
    k_heads: 16,
    v_heads: 32,
    k_dim: 128,
    v_dim: 128,
    conv_kernel: 4,
    inter: 12288,
    tied: false,
    vision: Some((27, 1152, 4304)),
    mtp: true,
    eagle: false,
    routed: None,
    dflash: Some(Dflash {
        taps: 8,
        blocks: 6,
        q_heads: 32,
        kv_heads: 8,
        head_dim: 128,
        inter: 12288,
        conv: None,
        readout: None,
    }),
};

#[test]
fn qwen35_9b_reads_the_one_drafter_it_serves() {
    // The release, its MTP head under `mtp.`.
    let dir = Scratch::new("qwen35-d9b-mtp");
    let released = Qwen35 {
        dflash: None,
        ..D9B
    };
    let src = qwen35_checkpoint(dir.path(), &released, Layout::Hf);
    for (weights, parts, drafter) in [
        (Dtype::U4g64, &[][..], None),
        (Dtype::U4g64, &["vision"], None),
        (Dtype::Bf16, &["vision"], None),
        (Dtype::Bf16, &[], Some("mtp")),
        (Dtype::Bf16, &["vision"], Some("mtp")),
        (Dtype::Bf16, &[], None),
    ] {
        reads(&src, weights, parts, drafter);
    }
    // A target with the DFlash head merged in under `aux.`.
    let dir = Scratch::new("qwen35-d9b-dflash");
    let merged = Qwen35 { mtp: false, ..D9B };
    let src = qwen35_checkpoint(dir.path(), &merged, Layout::Hf);
    reads(&src, Dtype::U4g64, &[], Some("dflash"));
    reads(&src, Dtype::U4g64, &[], None);
}

/// The 9B at `weights` with `parts`, drafting by `drafter`, reads `src` and
/// of the heads, that one's planes alone.
fn reads(src: &ztensor::Source, weights: Dtype, parts: &[&str], drafter: Option<&str>) {
    let asked = format!("{weights:?} {parts:?} {drafter:?}");
    let d =
        imported(ENTRY, weights.into(), parts, drafter).unwrap_or_else(|e| panic!("{asked}: {e}"));
    let contract = loads(&d, src).unwrap_or_else(|e| panic!("{asked}: {e}"));
    for head in ["mtp", "dflash"] {
        assert_eq!(
            (contract.tensors.iter()).any(|t| t.name.starts_with(&format!("{head}."))),
            drafter == Some(head),
            "{asked}: `{head}`"
        );
    }
}

#[test]
fn a_block_drafter_joins_the_drafters_one_of_which_is_served() {
    let program = program(ENTRY);
    assert_eq!(program.exclusive(), [vec!["mtp", "dflash", "self"]]);
    let dir = Scratch::new("qwen35-d9b-parts");
    let src = qwen35_checkpoint(dir.path(), &D9B, Layout::Hf);
    // The DFlash head under `aux.` is no EAGLE head, though it holds the
    // names one does.
    let held = program.live_parts(&src).unwrap();
    assert_eq!(
        held.into_iter().collect::<Vec<_>>(),
        ["dflash", "mtp", "self", "vision"]
    );
    let served = program
        .serving_parts(&src, Some(&["dflash".to_string()][..]), Some("dflash"))
        .unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["dflash"]);
    // A checkpoint without the head holds no `dflash`.
    let dir = Scratch::new("qwen35-d9b-no-head");
    let bare = qwen35_checkpoint(
        dir.path(),
        &Qwen35 {
            dflash: None,
            ..D9B
        },
        Layout::Hf,
    );
    assert!(program.serving_parts(&bare, None, Some("dflash")).is_err());
}

#[test]
fn a_block_drafter_served_beside_the_tower_is_refused() {
    let knobs = poem::star::Knobs {
        parts: Some(["dflash".to_string(), "vision".to_string()].into()),
        ..poem::star::Knobs::default()
    };
    let why = program(ENTRY)
        .trace("qwen35_d9b", poem::Platform::Cuda, &knobs)
        .unwrap_err();
    assert!(
        format!("{why:#}").contains("drafts over text alone"),
        "{why:#}"
    );
}

#[test]
fn a_size_whose_mtp_head_drafts_over_text_alone_refuses_vision_beside_it() {
    let knobs = poem::star::Knobs {
        parts: Some(["vision", "mtp"].map(str::to_string).into_iter().collect()),
        ..poem::star::Knobs::default()
    };
    let why = program("qwen36_35b_a3b.poem")
        .trace("m", poem::Platform::Cuda, &knobs)
        .expect_err("vision beside MTP is refused");
    assert!(
        format!("{why:#}").contains("drafts over text alone"),
        "{why:#}"
    );
}
