//! Qwen 3.5 9B as a program: drafting by itself, by its MTP head, or by
//! z-lab's DFlash block drafter merged in under `aux.`, the one its
//! `drafter` argument names, or by none.

use poem::Dtype;

use crate::equivalence::{
    Dflash, Layout, Qwen35, Scratch, imported, loads, program, qwen35_checkpoint,
};

/// The 9B drafting by `drafter`, or by none.
fn entry(drafter: Option<&str>) -> String {
    match drafter {
        Some(d) => format!("qwen35(drafter={d},size=d9b)"),
        None => "qwen35(size=d9b)".to_string(),
    }
}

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
    let d = imported(&entry(drafter), weights.into(), parts, drafter)
        .unwrap_or_else(|e| panic!("{asked}: {e}"));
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
fn a_program_declares_the_one_drafter_its_argument_names() {
    let dir = Scratch::new("qwen35-d9b-parts");
    let src = qwen35_checkpoint(dir.path(), &D9B, Layout::Hf);
    // None named, none declared: the heads its checkpoint holds go unread.
    let plain = program(&entry(None));
    assert!(plain.exclusive().is_empty());
    let held = plain.live_parts(&src).unwrap();
    assert_eq!(held.into_iter().collect::<Vec<_>>(), ["vision"]);
    // The DFlash head under `aux.` is no EAGLE head, though it holds the
    // names one does.
    let program = program(&entry(Some("dflash")));
    assert_eq!(program.exclusive(), [vec!["dflash"]]);
    let held = program.live_parts(&src).unwrap();
    assert_eq!(held.into_iter().collect::<Vec<_>>(), ["dflash", "vision"]);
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
    // A drafter the size has not is refused, naming those it has.
    let why = poem_compiler::catalog::open_spelled(
        &poem::star::Source::dir(crate::equivalence::models()),
        &entry(Some("eagle")),
    )
    .map(|_| ())
    .unwrap_err();
    assert!(
        why.0.contains(r#"["mtp", "dflash", "self"], not `eagle`"#),
        "{why}"
    );
}

#[test]
fn a_block_drafter_served_beside_the_tower_is_refused() {
    let knobs = poem::star::Knobs {
        parts: Some(["dflash".to_string(), "vision".to_string()].into()),
        ..poem::star::Knobs::default()
    };
    let why = program(&entry(Some("dflash")))
        .trace("qwen35(size=d9b)", poem::Platform::Cuda, &knobs)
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
    let why = program("qwen36_35b_a3b(drafter=mtp).poem")
        .trace("m", poem::Platform::Cuda, &knobs)
        .expect_err("vision beside MTP is refused");
    assert!(
        format!("{why:#}").contains("drafts over text alone"),
        "{why:#}"
    );
}
