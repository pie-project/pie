//! The Llama 4 family's closure: every older deployment of the `llama4`
//! package is served by the program of its size (`lib/llama4.poem`), with
//! its ViT (the part `vision`) and without, gated weight by weight (`gate`),
//! imported to its one dtype as its target (`gate_by_target`) and, where a
//! release stores it so (bf16), served as stored, each over a fixture
//! checkpoint of the size's widths: Scout's and Maverick's experts stacked
//! as released, the miniature's stacked upright (its experts' transposes,
//! 1024 x 1024, are read element by element, which no load plans).

use std::collections::BTreeMap;

use poem::Platform;
use poem::star::{Program, Source};

use crate::equivalence::closure::{Gated, acts_reach, gate_family};
use crate::equivalence::llama4::{Experts, Llama4, llama4_checkpoint};
use crate::equivalence::{Scratch, added_tokens, gate, gate_with, knobs, models};

const SCOUT: Llama4 = Llama4 {
    vocab: 202_048,
    hidden: 5120,
    layers: 48,
    q_heads: 40,
    kv_heads: 8,
    head_dim: 128,
    inter: 16384,
    moe_inter: 8192,
    shared_inter: 8192,
    experts: 16,
    moe_step: 1,
    vision: Some((34, 1408, 5632, 336, 4096)),
};

const MINI: Llama4 = Llama4 {
    vocab: 32768,
    hidden: 1024,
    layers: 4,
    q_heads: 8,
    kv_heads: 2,
    head_dim: 128,
    inter: 2048,
    moe_inter: 1024,
    shared_inter: 1024,
    experts: 8,
    moe_step: 2,
    vision: Some((2, 512, 1024, 224, 512)),
};

/// Each moved size's model id, the entry serving it, and its dimensions.
const MOVED: [(&str, &str, Llama4); 3] = [
    ("llama4-scout-17b-16e", "llama4_scout_17b_16e.poem", SCOUT),
    (
        "llama4-maverick-17b-128e",
        "llama4_maverick_17b_128e.poem",
        Llama4 {
            experts: 128,
            moe_step: 2,
            ..SCOUT
        },
    ),
    ("llama4-mini", "llama4_mini.poem", MINI),
];

#[test]
fn every_older_llama_4_deployment_is_served_by_its_size_s_program() {
    let entries: BTreeMap<&str, &str> = MOVED.iter().map(|(id, e, _)| (*id, *e)).collect();
    let sizes: BTreeMap<&str, Llama4> = MOVED.iter().map(|(id, _, c)| (*id, *c)).collect();
    let ids = added_tokens("llama4_added_tokens");
    let gated = gate_family(
        &["llama4"],
        &entries,
        Some(&ids),
        Experts::Stacked,
        |dtype| (dtype == poem::Dtype::Bf16).then_some(Experts::Stacked),
        |dir, id, experts| {
            let experts = if id == "llama4-mini" {
                Experts::Upright
            } else {
                experts
            };
            llama4_checkpoint(dir, &sizes[id], experts, |_| {})
        },
    );
    // The bf16-and-u4g64 mixes (bf16 projections, u4g64 experts) state two
    // dtypes: no one target imports them, and no release stores them.
    assert_eq!(
        gated,
        Gated {
            weighed: 16,
            targeted: 11,
            stored: 8,
        }
    );
}

#[test]
fn experts_stored_one_by_one_are_read_where_the_older_package_read_none() {
    // The older package read experts stored one by one through
    // `reads.read_stack`, which stacks only MLX affine rows: it imports no
    // bf16 bank so stored. The program reads them by `read_bank`, at each
    // dtype a deployment imports them to.
    let dir = Scratch::new("llama4-mini-split");
    let src = llama4_checkpoint(dir.path(), &MINI, Experts::Split, |_| {});
    let why = gate(
        "llama4-mini-bf16-kv-bf16",
        "llama4_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(
        why.contains("`llama4-mini-bf16-kv-bf16` does not import the checkpoint")
            && why.contains("only an MLX affine bank stacks"),
        "{why}"
    );
    let held = checkpoint::file::zt::describe(&src).unwrap();
    for deployment in [
        "llama4-mini-bf16-kv-bf16",
        "llama4-mini-u4g64-kv-bf16",
        "llama4-mini-bf16-u4g64-kv-bf16",
    ] {
        let d = poem_compiler::catalog::deployment(deployment).unwrap();
        let knobs = knobs(d).unwrap();
        let is = program("llama4_mini.poem")
            .import(&src, Platform::Cuda, &knobs)
            .unwrap_or_else(|e| panic!("{deployment}: {e}"));
        checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default())
            .unwrap_or_else(|e| panic!("{deployment}: {e:#}"));
    }
}

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(models()), entry).unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn half_a_tower_is_refused() {
    let dir = Scratch::new("llama4-mini-half");
    let src = llama4_checkpoint(dir.path(), &MINI, Experts::Upright, |tensors| {
        tensors.retain(|t| !t.0.starts_with("vision_model.vision_adapter."));
    });
    let why = program("llama4_mini.poem").live_parts(&src).unwrap_err();
    assert!(format!("{why:#}").contains("vision_adapter"), "{why:#}");
}

#[test]
fn a_program_serving_the_tower_its_deployment_does_not_is_caught() {
    let why = gate_with(
        "llama4-mini-bf16-kv-bf16",
        "llama4_mini.poem",
        None,
        Some(&added_tokens("llama4_added_tokens")),
        |knobs| knobs.parts = Some(["vision".to_string()].into_iter().collect()),
    )
    .unwrap_err();
    assert!(
        why.contains("reads stills and the deployment none"),
        "{why}"
    );
}

#[test]
fn a_quantization_stated_for_the_experts_reaches_their_banks() {
    acts_reach(
        "llama4-mini-bf16-u4g64-kv-bf16",
        "llama4_mini.poem",
        "experts",
    )
    .unwrap();
    // A group the model does not declare is refused by name.
    let why = acts_reach("llama4-mini-bf16-u4g64-kv-bf16", "llama4_mini.poem", "none").unwrap_err();
    assert!(why.contains("the group `none`"), "{why}");
}

#[test]
fn a_stacked_bank_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("llama4-mini-extent");
    let src = llama4_checkpoint(dir.path(), &MINI, Experts::Upright, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "language_model.model.layers.1.feed_forward.experts.down_proj" {
                t.1 = vec![8, 1024, 512];
            }
        }
    });
    let why = gate(
        "llama4-mini-bf16-kv-bf16",
        "llama4_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("layers.1.mlp.down"), "{why}");
}
