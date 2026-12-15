//! The Qwen2.5-VL family's closure: every older deployment of the
//! `qwen25_vl` package is served by the program of its size, gated weight by
//! weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`), and, where the release stores it so, served as its
//! checkpoint stores it (`gate_as_stored`); and a program that differs is
//! caught.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::family::{Gated, closure, edited, lanes_against};
use crate::equivalence::qwen25_vl::{Qwen25Vl, qwen25_vl_hf, qwen25_vl_hf_with};
use crate::equivalence::{
    Scratch, added_tokens, gate_as_stored, gate_by_target, gate_with, models,
};

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, Qwen25Vl); 5] = [
    (
        "qwen25-vl-3b",
        "qwen25_vl_3b.poem",
        Qwen25Vl {
            vocab: 151_936,
            hidden: 2048,
            layers: 36,
            q_heads: 16,
            kv_heads: 2,
            head_dim: 128,
            inter: 11008,
            tied: true,
            vision: Some((32, 1280, 3420)),
        },
    ),
    (
        "qwen25-vl-7b",
        "qwen25_vl_7b.poem",
        Qwen25Vl {
            vocab: 152_064,
            hidden: 3584,
            layers: 28,
            q_heads: 28,
            kv_heads: 4,
            head_dim: 128,
            inter: 18944,
            tied: false,
            vision: Some((32, 1280, 3420)),
        },
    ),
    (
        "qwen25-vl-32b",
        "qwen25_vl_32b.poem",
        Qwen25Vl {
            vocab: 152_064,
            hidden: 5120,
            layers: 64,
            q_heads: 40,
            kv_heads: 8,
            head_dim: 128,
            inter: 27648,
            tied: false,
            vision: Some((32, 1280, 3456)),
        },
    ),
    (
        "qwen25-vl-72b",
        "qwen25_vl_72b.poem",
        Qwen25Vl {
            vocab: 152_064,
            hidden: 8192,
            layers: 80,
            q_heads: 64,
            kv_heads: 8,
            head_dim: 128,
            inter: 29568,
            tied: false,
            vision: Some((32, 1280, 3456)),
        },
    ),
    ("qwen25-vl-mini", "qwen25_vl_mini.poem", MINI),
];

const MINI: Qwen25Vl = Qwen25Vl {
    vocab: 32768,
    hidden: 1024,
    layers: 4,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 128,
    inter: 2048,
    tied: true,
    vision: Some((4, 512, 1024)),
};

const THREE_B: Qwen25Vl = SIZES[0].2;

fn ids() -> crate::equivalence::Ids {
    added_tokens("qwen25_vl_added_tokens")
}

#[test]
fn every_older_qwen25_vl_deployment_is_served_by_its_size_s_program() {
    let entries: BTreeMap<&str, &str> = SIZES.iter().map(|(id, e, _)| (*id, *e)).collect();
    let dims: BTreeMap<&str, Qwen25Vl> = SIZES.iter().map(|(id, _, c)| (*id, *c)).collect();
    let dir = Scratch::new("qwen25-vl");
    let gated = closure(
        "qwen25_vl",
        &entries,
        dir.path(),
        |_| "hf",
        |id, _, at| qwen25_vl_hf(at, &dims[id]),
        Some(&ids()),
        // The releases store bf16.
        |name| name.contains("-bf16-kv-"),
    );
    // The older package's 19 deployments, each one dtype; the bf16 ones
    // what the releases store.
    assert_eq!(
        gated,
        Gated {
            weighed: 19,
            targeted: 19,
            stored: 10
        }
    );
}

#[test]
fn a_qwen25_vl_checkpoint_without_its_tower_serves_without_it_and_one_with_half_is_refused() {
    let program = Program::open(&Source::dir(models()), "qwen25_vl_mini.poem").unwrap();
    let dir = Scratch::new("qwen25-vl-parts");
    let whole = qwen25_vl_hf(dir.path(), &MINI);
    let live = program.live_parts(&whole).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["vision"]);

    let dir = Scratch::new("qwen25-vl-text");
    let text = qwen25_vl_hf(
        dir.path(),
        &Qwen25Vl {
            vision: None,
            ..MINI
        },
    );
    assert!(program.live_parts(&text).unwrap().is_empty());
    // The text deployment reads it as the older one would its tower-less
    // reads: the older package recognizes no checkpoint without the tower,
    // so only the program is asked.
    let knobs = poem::star::Knobs {
        parts: Some(Default::default()),
        ..poem::star::Knobs::default()
    };
    program
        .import(&text, poem::Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));

    let dir = Scratch::new("qwen25-vl-half");
    let half = qwen25_vl_hf_with(dir.path(), &MINI, |t| {
        t.retain(|(name, _, _)| !name.starts_with("visual.merger."));
    });
    let why = format!("{:#}", program.live_parts(&half).unwrap_err());
    assert!(why.contains("vision"), "{why}");
}

#[test]
fn a_qwen25_vl_entry_a_width_off_is_caught() {
    let program = edited("qwen25_vl_3b.poem", "inter = 11008", "inter = 11264").unwrap();
    let why = lanes_against(&program, "qwen25-vl-3b-bf16-kv-bf16").unwrap_err();
    assert!(why.contains("differs") && why.contains("11264"), "{why}");
    // Unedited, it is alike.
    let program = edited("qwen25_vl_3b.poem", "inter = 11008", "inter = 11008").unwrap();
    lanes_against(&program, "qwen25-vl-3b-bf16-kv-bf16").unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn a_qwen25_vl_program_serving_its_tower_otherwise_than_its_deployment_is_caught() {
    let ids = ids();
    let why = gate_with(
        "qwen25-vl-mini-vision-bf16-kv-bf16",
        "qwen25_vl_mini.poem",
        None,
        Some(&ids),
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("reads stills and the program none"), "{why}");
    let why = gate_with(
        "qwen25-vl-mini-bf16-kv-bf16",
        "qwen25_vl_mini.poem",
        None,
        Some(&ids),
        |knobs| knobs.parts = Some(["vision".to_string()].into()),
    )
    .unwrap_err();
    assert!(
        why.contains("reads stills and the deployment none"),
        "{why}"
    );
}

#[test]
fn a_qwen25_vl_checkpoint_a_projection_off_its_width_is_caught() {
    let dir = Scratch::new("qwen25-vl-wide");
    let src = qwen25_vl_hf_with(dir.path(), &MINI, |t| {
        for (name, shape, _) in t.iter_mut() {
            if name == "model.layers.1.self_attn.k_proj.weight" {
                shape[0] += 128;
            }
        }
    });
    for deployment in [
        "qwen25-vl-mini-bf16-kv-bf16",
        "qwen25-vl-mini-u4g64-kv-bf16",
    ] {
        let why = gate_by_target(deployment, "qwen25_vl_mini.poem", Some(&src), Some(&ids()))
            .unwrap_err();
        // Named by the tensor where it is read as stored, by the weight it
        // fills where it is quantized: either way at the extent it holds.
        let named = why.contains("model.layers.1.self_attn.k_proj.weight")
            || why.contains("'layers.1.attn.k_proj.w'");
        assert!(named && why.contains("384"), "{deployment}: {why}");
    }
}

#[test]
fn a_bf16_qwen25_vl_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("qwen25-vl-as-stored");
    let src = qwen25_vl_hf(dir.path(), &THREE_B);
    let why = gate_as_stored(
        "qwen25-vl-3b-u4g64-kv-bf16",
        "qwen25_vl_3b.poem",
        &src,
        Some(&ids()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}
