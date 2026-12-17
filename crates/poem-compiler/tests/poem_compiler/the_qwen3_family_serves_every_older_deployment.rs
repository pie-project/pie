//! The Qwen 3 dense family as programs (`models/lib/qwen3.poem`, an entry a
//! size): every older deployment of the `qwen3` package served by its
//! size's program, gated weight by weight and imported to its one dtype; a
//! release's layouts (bf16, Qwen's block FP8, compressed-tensors' per-channel
//! FP8, ModelOpt's NVFP4) read into the older contracts and served as
//! stored; drafting by itself or by the MTP head; and a program that
//! computes, reads, drafts or stores otherwise caught.

use crate::equivalence::qwen::{Qwen, QwenLayout, closure, qwen_checkpoint, qwen_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 9] = [
    ("qwen3-0.6b", "qwen3_0p6b.poem"),
    ("qwen3-1.7b", "qwen3_1p7b.poem"),
    ("qwen3-4b", "qwen3_4b.poem"),
    ("qwen3-4b-2507", "qwen3_4b_2507.poem"),
    ("qwen3-8b", "qwen3_8b.poem"),
    ("qwen3-14b", "qwen3_14b.poem"),
    ("qwen3-32b", "qwen3_32b.poem"),
    ("qwen3-sim", "qwen3_sim.poem"),
    ("qwen3-sim4", "qwen3_sim4.poem"),
];

const D0P6B: Qwen = Qwen {
    vocab: 151_936,
    hidden: 1024,
    layers: 28,
    q_heads: 16,
    kv_heads: 8,
    head_dim: 128,
    inter: 3072,
    tied: true,
    biased: false,
    qk_norm: true,
    experts: None,
    mtp: false,
    prefix: "model.",
};

const D8B: Qwen = Qwen {
    hidden: 4096,
    layers: 36,
    q_heads: 32,
    inter: 12288,
    tied: false,
    ..D0P6B
};

const ENTRY_8B: &str = "qwen3_8b.poem";

#[test]
fn every_older_qwen3_deployment_is_served_by_its_size_s_program() {
    assert_eq!(closure("qwen3", &MOVED), (38, 38));
}

#[test]
fn a_release_reads_into_the_older_contracts() {
    let cases: [(&str, &Qwen, QwenLayout, &[&str]); 5] = [
        (
            "qwen3_0p6b.poem",
            &D0P6B,
            QwenLayout::Hf,
            &["qwen3-0.6b-bf16-kv-bf16", "qwen3-0.6b-bf16-kv-e4m3"],
        ),
        (
            "qwen3_0p6b.poem",
            &D0P6B,
            QwenLayout::ChannelFp8,
            &[
                "qwen3-0.6b-e4m3g128a8-kv-e4m3",
                "qwen3-0.6b-e4m3g128a8-kv-bf16",
            ],
        ),
        (ENTRY_8B, &D8B, QwenLayout::Hf, &["qwen3-8b-bf16-kv-bf16"]),
        (
            ENTRY_8B,
            &D8B,
            QwenLayout::BlockFp8,
            &[
                "qwen3-8b-e4m3tile128a8-kv-bf16",
                "qwen3-8b-e4m3tile128a8-kv-e4m3",
            ],
        ),
        (
            ENTRY_8B,
            &D8B,
            QwenLayout::Nvfp4,
            &["qwen3-8b-nvfp4-kv-e4m3"],
        ),
    ];
    for (entry, c, layout, deployments) in cases {
        let dir = Scratch::new("qwen3");
        let src = qwen_checkpoint(dir.path(), c, layout);
        for deployment in deployments {
            for alike in [
                gate(deployment, entry, Some(&src), None),
                gate_by_target(deployment, entry, Some(&src), None),
                gate_as_stored(deployment, entry, &src, None),
            ] {
                let alike = alike.unwrap_or_else(|e| panic!("{layout:?}: {e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
    // A bf16 release imported to 4-bit codes.
    let dir = Scratch::new("qwen3-u4");
    let src = qwen_checkpoint(dir.path(), &D8B, QwenLayout::Hf);
    for alike in [
        gate("qwen3-8b-u4g64-kv-bf16", ENTRY_8B, Some(&src), None),
        gate_by_target("qwen3-8b-u4g64-kv-bf16", ENTRY_8B, Some(&src), None),
    ] {
        assert!(alike.unwrap_or_else(|e| panic!("{e}")).contract);
    }
}

#[test]
fn qwen3_8b_drafts_by_itself_and_by_its_mtp_head_as_its_older_deployments_do() {
    let dir = Scratch::new("qwen3-mtp");
    let mtp = Qwen { mtp: true, ..D8B };
    let src = qwen_checkpoint(dir.path(), &mtp, QwenLayout::Hf);
    for deployment in ["qwen3-8b-bf16-kv-bf16", "qwen3-8b-mtp-bf16-kv-bf16"] {
        for alike in [
            gate(deployment, ENTRY_8B, Some(&src), None),
            gate_by_target(deployment, ENTRY_8B, Some(&src), None),
            gate_as_stored(deployment, ENTRY_8B, &src, None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
        }
    }
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY_8B,
    )
    .unwrap();
    // The weighted head first, drafting by itself last: a checkpoint that
    // ships the head serves it unless a deployment asks otherwise.
    assert_eq!(program.exclusive(), [vec!["mtp", "self"]]);
    let live = program.live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["mtp", "self"]);
    let served = program.serving_parts(&src, None, None).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["mtp"]);
    let served = program.serving_parts(&src, None, Some("self")).unwrap();
    assert_eq!(served.into_iter().collect::<Vec<_>>(), ["self"]);
}

#[test]
fn a_checkpoint_without_the_mtp_head_cuts_it_and_one_with_half_of_it_errors() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        ENTRY_8B,
    )
    .unwrap();
    let dir = Scratch::new("qwen3-no-mtp");
    let src = qwen_checkpoint(dir.path(), &D8B, QwenLayout::Hf);
    let live = program.live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["self"]);
    let dir = Scratch::new("qwen3-half-mtp");
    let half = Qwen { mtp: true, ..D8B };
    let src = qwen_checkpoint_with(dir.path(), &half, QwenLayout::Hf, |tensors| {
        tensors.retain(|t| !t.0.starts_with("mtp.fc."));
    });
    assert!(program.live_parts(&src).is_err());
}

#[test]
fn a_program_drafting_otherwise_than_its_deployment_is_caught() {
    // By itself where the deployment drafts by MTP.
    let why = gate_with("qwen3-8b-mtp-bf16-kv-bf16", ENTRY_8B, None, None, |knobs| {
        let parts = knobs.parts.get_or_insert_with(Default::default);
        parts.remove("mtp");
        parts.insert("self".to_string());
    })
    .unwrap_err();
    assert!(why.contains(ENTRY_8B), "{why}");
    // And by MTP where it drafts by itself.
    let why = gate_with("qwen3-8b-bf16-kv-bf16", ENTRY_8B, None, None, |knobs| {
        let parts = knobs.parts.get_or_insert_with(Default::default);
        parts.remove("self");
        parts.insert("mtp".to_string());
    })
    .unwrap_err();
    assert!(why.contains(ENTRY_8B), "{why}");
}

#[test]
fn a_wrong_width_in_the_entry_is_caught() {
    let why = gate("qwen3-4b-bf16-kv-bf16", "qwen3_4b_2507.poem", None, None).unwrap_err();
    assert!(why.contains("qwen3_4b_2507.poem"), "{why}");
    let dir = Scratch::new("qwen3-misshapen");
    let src = qwen_checkpoint_with(dir.path(), &D0P6B, QwenLayout::Hf, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == "model.layers.3.self_attn.k_proj.weight")
            .unwrap();
        held.1 = vec![512, 1024];
    });
    let why = gate(
        "qwen3-0.6b-bf16-kv-bf16",
        "qwen3_0p6b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("k_proj"), "{why}");
}

#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let why = gate_with(
        "qwen3-8b-e4m3tile128a8-kv-e4m3",
        ENTRY_8B,
        None,
        None,
        |knobs| {
            knobs.act.get_or_insert_default().remove("proj");
        },
    )
    .unwrap_err();
    assert!(why.contains(ENTRY_8B), "{why}");
    let why = gate_with("qwen3-8b-nvfp4-kv-e4m3", ENTRY_8B, None, None, |knobs| {
        knobs
            .act
            .get_or_insert_default()
            .insert("proj".to_string(), poem_ir::ActQuant::Nvfp4);
    })
    .unwrap_err();
    assert!(why.contains(ENTRY_8B), "{why}");
}

#[test]
fn a_quantized_plane_stored_at_other_extents_is_caught() {
    let p = "model.layers.2.mlp.down_proj";
    for (name, shape, layout, deployment) in [
        (
            format!("{p}.weight_scale_inv"),
            vec![16, 48],
            QwenLayout::BlockFp8,
            "qwen3-8b-e4m3tile128a8-kv-e4m3",
        ),
        (
            format!("{p}.weight_scale"),
            vec![4096, 384],
            QwenLayout::Nvfp4,
            "qwen3-8b-nvfp4-kv-e4m3",
        ),
        (
            format!("{p}.weight"),
            vec![4096, 3072],
            QwenLayout::Nvfp4,
            "qwen3-8b-nvfp4-kv-e4m3",
        ),
    ] {
        let dir = Scratch::new("qwen3-plane");
        let src = qwen_checkpoint_with(dir.path(), &D8B, layout, |tensors| {
            let held = tensors.iter_mut().find(|t| t.0 == name).unwrap();
            held.1 = shape.clone();
        });
        let why = gate(deployment, ENTRY_8B, Some(&src), None).expect_err(&name);
        assert!(
            why.contains("does not import") || why.contains("does not plan"),
            "{name}: {why}"
        );
    }
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("qwen3-otherwise");
    let src = qwen_checkpoint(dir.path(), &D8B, QwenLayout::Hf);
    for deployment in [
        "qwen3-8b-u4g64-kv-bf16",
        "qwen3-8b-e4m3tile128a8-kv-e4m3",
        "qwen3-8b-nvfp4-kv-e4m3",
    ] {
        let why = gate_as_stored(deployment, ENTRY_8B, &src, None).unwrap_err();
        assert!(why.contains(ENTRY_8B), "{deployment}: {why}");
    }
}
