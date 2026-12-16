//! The Qwen3-VL family's closure: every older deployment of the `qwen3_vl`
//! package is served by the program of its size, gated weight by weight, by
//! its one dtype as the import's target, and, where a release stores it so
//! (bf16, or Qwen's FP8 for the FP8 deployments), as stored; read from
//! mlx_vlm's layout too; and a program that differs is caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::qwen3_vl::{
    Layout, Qwen3Vl, qwen3_vl_checkpoint, qwen3_vl_checkpoint_with,
};
use crate::equivalence::{
    Scratch, added_tokens, gate, gate_as_stored, gate_by_target, gate_with, models,
};

const V24: Option<(u64, u64, u64, u64, u64)> = Some((24, 1024, 4096, 48, 3));
const V27: Option<(u64, u64, u64, u64, u64)> = Some((27, 1152, 4304, 48, 3));

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, Qwen3Vl); 5] = [
    (
        "qwen3-vl-2b",
        "qwen3_vl_2b.poem",
        Qwen3Vl {
            vocab: 151_936,
            hidden: 2048,
            layers: 28,
            q_heads: 16,
            kv_heads: 8,
            head_dim: 128,
            inter: 6144,
            tied: true,
            experts: None,
            vision: V24,
        },
    ),
    (
        "qwen3-vl-4b",
        "qwen3_vl_4b.poem",
        Qwen3Vl {
            vocab: 151_936,
            hidden: 2560,
            layers: 36,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 9728,
            tied: true,
            experts: None,
            vision: V24,
        },
    ),
    (
        "qwen3-vl-8b",
        "qwen3_vl_8b.poem",
        Qwen3Vl {
            vocab: 151_936,
            hidden: 4096,
            layers: 36,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            inter: 12288,
            tied: false,
            experts: None,
            vision: V27,
        },
    ),
    ("qwen3-vl-30b-a3b", "qwen3_vl_30b_a3b.poem", A3B),
    ("qwen3-vl-mini", "qwen3_vl_mini.poem", MINI),
];

const A3B: Qwen3Vl = Qwen3Vl {
    vocab: 151_936,
    hidden: 2048,
    layers: 48,
    q_heads: 32,
    kv_heads: 4,
    head_dim: 128,
    inter: 768,
    tied: false,
    experts: Some(128),
    vision: V27,
};

const MINI: Qwen3Vl = Qwen3Vl {
    vocab: 32768,
    hidden: 1024,
    layers: 4,
    q_heads: 8,
    kv_heads: 4,
    head_dim: 128,
    inter: 2048,
    tied: true,
    experts: None,
    vision: Some((4, 512, 1024, 16, 3)),
};

fn ids() -> crate::equivalence::Ids {
    added_tokens("qwen3_vl_added_tokens")
}

fn fp8(name: &str) -> bool {
    name.contains("-e4m3tile128a8-")
}

#[test]
fn every_older_qwen3_vl_deployment_is_served_by_its_size_s_program() {
    let entries: BTreeMap<&str, &str> = SIZES.iter().map(|(id, e, _)| (*id, *e)).collect();
    let dims: BTreeMap<&str, Qwen3Vl> = SIZES.iter().map(|(id, _, c)| (*id, *c)).collect();
    let dir = Scratch::new("qwen3-vl");
    let gated = closure(
        "qwen3_vl",
        &entries,
        dir.path(),
        // The FP8 deployments read Qwen's FP8 releases; the rest bf16 ones.
        |name| if fp8(name) { "fp8" } else { "hf" },
        |id, layout, at| {
            let layout = if layout == "fp8" {
                Layout::Fp8
            } else {
                Layout::Hf
            };
            qwen3_vl_checkpoint(at, &dims[id], layout)
        },
        Some(&ids()),
        |name| name.contains("-bf16-kv-") || fp8(name),
    );
    // The older package's 21 deployments, each one dtype; the bf16 and FP8
    // ones what a release stores.
    assert_eq!(
        gated,
        Gated {
            weighed: 21,
            targeted: 21,
            stored: 12
        }
    );
}

#[test]
fn qwen3_vl_reads_an_mlx_checkpoint_as_its_older_deployments_do() {
    let ids = ids();
    for (entry, c, deployments) in [
        (
            "qwen3_vl_mini.poem",
            MINI,
            &[
                "qwen3-vl-mini-bf16-kv-bf16",
                "qwen3-vl-mini-vision-bf16-kv-bf16",
            ][..],
        ),
        (
            "qwen3_vl_30b_a3b.poem",
            A3B,
            &[
                "qwen3-vl-30b-a3b-bf16-kv-bf16",
                "qwen3-vl-30b-a3b-vision-bf16-kv-bf16",
            ][..],
        ),
    ] {
        let dir = Scratch::new("qwen3-vl-mlx");
        let src = qwen3_vl_checkpoint(dir.path(), &c, Layout::Mlx);
        for deployment in deployments {
            let alike =
                gate(deployment, entry, Some(&src), Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            gate_as_stored(deployment, entry, &src, Some(&ids)).unwrap_or_else(|e| panic!("{e}"));
        }
    }
}

#[test]
fn a_qwen3_vl_checkpoint_without_its_tower_serves_without_it_and_one_with_half_is_refused() {
    let program = Program::open(&Source::dir(models()), "qwen3_vl_mini.poem").unwrap();
    let dir = Scratch::new("qwen3-vl-text");
    let text = qwen3_vl_checkpoint(
        dir.path(),
        &Qwen3Vl {
            vision: None,
            ..MINI
        },
        Layout::Hf,
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    let dir = Scratch::new("qwen3-vl-half");
    let half = qwen3_vl_checkpoint_with(dir.path(), &MINI, Layout::Hf, |t| {
        t.retain(|(name, _, _)| !name.contains("deepstack_merger_list"));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_qwen3_vl_entry_a_width_off_is_caught() {
    let program = edited("qwen3_vl_8b.poem", "inter = 12288", "inter = 12544").unwrap();
    let why = lanes_against(&program, "qwen3-vl-8b-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("12544"), "{why}");
}

#[test]
fn a_qwen3_vl_program_quantizing_otherwise_than_its_deployment_is_caught() {
    // The FP8 deployment quantizes its projections' activations; a program
    // that does not is caught.
    let why = gate_with(
        "qwen3-vl-30b-a3b-vision-e4m3tile128a8-kv-bf16",
        "qwen3_vl_30b_a3b.poem",
        None,
        Some(&ids()),
        |knobs| {
            knobs.act.get_or_insert_default().clear();
        },
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_qwen3_vl_release_stored_otherwise_than_its_deployment_is_caught() {
    let ids = ids();
    // A bf16 release served as stored is no FP8 deployment.
    let dir = Scratch::new("qwen3-vl-bf16");
    let src = qwen3_vl_checkpoint(dir.path(), &A3B, Layout::Hf);
    let why = gate_as_stored(
        "qwen3-vl-30b-a3b-vision-e4m3tile128a8-kv-bf16",
        "qwen3_vl_30b_a3b.poem",
        &src,
        Some(&ids),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
    // An FP8 projection's codes at another extent than the projection's.
    let dir = Scratch::new("qwen3-vl-fp8-wide");
    let src = qwen3_vl_checkpoint_with(dir.path(), &A3B, Layout::Fp8, |t| {
        for (name, shape, _) in t.iter_mut() {
            if name == "model.language_model.layers.3.self_attn.k_proj.weight" {
                shape[0] += 128;
            }
        }
    });
    let why = gate_by_target(
        "qwen3-vl-30b-a3b-vision-e4m3tile128a8-kv-bf16",
        "qwen3_vl_30b_a3b.poem",
        Some(&src),
        Some(&ids),
    )
    .unwrap_err();
    assert!(
        why.contains("model.language_model.layers.3.self_attn.k_proj.weight"),
        "{why}"
    );
    // One expert's legs at two dtypes: its up leg bf16 beside FP8 gates.
    let dir = Scratch::new("qwen3-vl-fp8-legs");
    let src = qwen3_vl_checkpoint_with(dir.path(), &A3B, Layout::Fp8, |t| {
        let leg = "model.language_model.layers.0.mlp.experts.5.up_proj.weight";
        t.retain(|(name, _, _)| name != &format!("{leg}_scale_inv"));
        for (name, _, dtype) in t.iter_mut() {
            if name == leg {
                *dtype = "BF16";
            }
        }
    });
    let why = gate_as_stored(
        "qwen3-vl-30b-a3b-vision-e4m3tile128a8-kv-bf16",
        "qwen3_vl_30b_a3b.poem",
        &src,
        Some(&ids),
    )
    .unwrap_err();
    assert!(why.contains("experts"), "{why}");
}
