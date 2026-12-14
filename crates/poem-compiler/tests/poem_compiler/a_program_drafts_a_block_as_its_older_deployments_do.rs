//! Qwen 3.5 9B as a program: drafting by itself, by its MTP head, or by
//! z-lab's DFlash block drafter merged in under `aux.`, one at most, as its
//! older deployments draft.

use crate::equivalence::{
    Dflash, Layout, Qwen35, Scratch, added_tokens, gate, gate_with, qwen35_checkpoint,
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

fn program() -> poem::star::Program {
    poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY,
    )
    .unwrap()
}

#[test]
fn qwen35_9b_drafts_as_its_older_deployments_do() {
    let ids = added_tokens("qwen35_added_tokens");
    // The release, its MTP head under `mtp.`.
    let dir = Scratch::new("qwen35-d9b-mtp");
    let released = Qwen35 {
        dflash: None,
        ..D9B
    };
    let src = qwen35_checkpoint(dir.path(), &released, Layout::Hf);
    for deployment in [
        "qwen35-d9b-u4g64-kv-bf16",
        "qwen35-d9b-vision-u4g64-kv-bf16",
        "qwen35-d9b-vision-bf16-kv-bf16",
        "qwen35-d9b-mtp-bf16-kv-bf16",
        "qwen35-d9b-vision-mtp-bf16-kv-bf16",
        "qwen35-d9b-bf16-kv-bf16",
    ] {
        let alike =
            gate(deployment, ENTRY, Some(&src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
    // A target with the DFlash head merged in under `aux.`, as the older
    // package reads one: holding no MTP head beside it, which it would read
    // from `aux.` too.
    let dir = Scratch::new("qwen35-d9b-dflash");
    let merged = Qwen35 { mtp: false, ..D9B };
    let src = qwen35_checkpoint(dir.path(), &merged, Layout::Hf);
    for deployment in [
        "qwen35-d9b-dflash-u4g64-kv-bf16",
        "qwen35-d9b-u4g64-kv-bf16",
    ] {
        let alike =
            gate(deployment, ENTRY, Some(&src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn a_block_drafter_joins_the_drafters_one_of_which_is_served() {
    let program = program();
    assert_eq!(program.exclusive(), [vec!["self", "mtp", "dflash"]]);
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
    let why = program()
        .trace("qwen35-d9b", poem::Platform::Cuda, &knobs)
        .unwrap_err();
    assert!(
        format!("{why:#}").contains("drafts over text alone"),
        "{why:#}"
    );
}

#[test]
fn a_program_drafting_by_mtp_where_its_deployment_drafts_a_block_is_caught() {
    let why = gate_with(
        "qwen35-d9b-dflash-u4g64-kv-bf16",
        ENTRY,
        None,
        None,
        |knobs| {
            let parts = knobs.parts.get_or_insert_with(Default::default);
            parts.remove("dflash");
            parts.insert("mtp".to_string());
        },
    )
    .unwrap_err();
    assert!(why.contains(ENTRY), "{why}");
}
