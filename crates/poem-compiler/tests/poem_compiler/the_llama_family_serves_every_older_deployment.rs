//! The Llama family's closure: every older deployment of the `llama`,
//! `llama2`, `mistral` and `mixtral` packages is served by the program of
//! its size (`lib/llama.poem`), gated weight by weight (`gate`), imported to
//! its one dtype as its target (`gate_by_target`) and, where a release
//! stores it so, served as stored (`gate_as_stored`), each over a fixture
//! checkpoint of the size's widths.

use std::collections::BTreeMap;

use crate::equivalence::closure::{Gated, acts_reach, gate_family};
use crate::equivalence::llama::{Llama, LlamaLayout, llama_checkpoint, llama_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored};

const fn dims(
    layers: u64,
    vocab: u64,
    hidden: u64,
    q_heads: u64,
    kv_heads: u64,
    head_dim: u64,
    inter: u64,
) -> Llama {
    Llama {
        vocab,
        hidden,
        layers,
        q_heads,
        kv_heads,
        head_dim,
        inter,
        tied: false,
        mtp: false,
        experts: None,
    }
}

const fn routed(c: Llama, experts: u64) -> Llama {
    Llama {
        experts: Some(experts),
        ..c
    }
}

pub(crate) const LLAMA2_7B: Llama = dims(32, 32000, 4096, 32, 32, 128, 11008);
const MIXTRAL_MINI: Llama = routed(dims(2, 4096, 256, 4, 2, 64, 512), 4);

/// Each moved size's model id, the entry serving it, and its dimensions.
const MOVED: [(&str, &str, Llama); 15] = [
    (
        "llama1-7b",
        "llama1_7b.poem",
        dims(32, 32000, 4096, 32, 32, 128, 11008),
    ),
    (
        "llama1-13b",
        "llama1_13b.poem",
        dims(40, 32000, 5120, 40, 40, 128, 13824),
    ),
    (
        "llama1-30b",
        "llama1_30b.poem",
        dims(60, 32000, 6656, 52, 52, 128, 17920),
    ),
    (
        "llama1-65b",
        "llama1_65b.poem",
        dims(80, 32000, 8192, 64, 64, 128, 22016),
    ),
    (
        "llama1-mini",
        "llama1_mini.poem",
        dims(2, 4096, 256, 4, 4, 64, 512),
    ),
    ("llama2-7b", "llama2_7b.poem", LLAMA2_7B),
    (
        "llama2-13b",
        "llama2_13b.poem",
        dims(40, 32000, 5120, 40, 40, 128, 13824),
    ),
    (
        "llama2-70b",
        "llama2_70b.poem",
        dims(80, 32000, 8192, 64, 8, 128, 28672),
    ),
    (
        "llama2-mini",
        "llama2_mini.poem",
        dims(2, 4096, 256, 4, 2, 64, 512),
    ),
    (
        "mistral-7b-v0.1",
        "mistral_7b_v0p1.poem",
        dims(32, 32000, 4096, 32, 8, 128, 14336),
    ),
    (
        "mistral-7b-v0.3",
        "mistral_7b_v0p3.poem",
        dims(32, 32768, 4096, 32, 8, 128, 14336),
    ),
    (
        "mistral1-mini",
        "mistral1_mini.poem",
        dims(2, 4096, 256, 4, 2, 64, 512),
    ),
    (
        "mixtral-8x7b",
        "mixtral_8x7b.poem",
        routed(dims(32, 32000, 4096, 32, 8, 128, 14336), 8),
    ),
    (
        "mixtral-8x22b",
        "mixtral_8x22b.poem",
        routed(dims(56, 32768, 6144, 48, 8, 128, 16384), 8),
    ),
    ("mixtral-mini", "mixtral_mini.poem", MIXTRAL_MINI),
];

/// A release stores bf16 alone: no layout these packages read stores 4-bit
/// codes, which an import makes.
fn released(dtype: poem::Dtype) -> Option<LlamaLayout> {
    (dtype == poem::Dtype::Bf16).then_some(LlamaLayout::Hf)
}

fn closure(packages: &[&str]) -> Gated {
    let entries: BTreeMap<&str, &str> = MOVED.iter().map(|(id, e, _)| (*id, *e)).collect();
    let sizes: BTreeMap<&str, Llama> = MOVED.iter().map(|(id, _, c)| (*id, *c)).collect();
    gate_family(
        packages,
        &entries,
        None,
        LlamaLayout::Hf,
        released,
        |dir, id, layout| llama_checkpoint(dir, &sizes[id], layout),
    )
}

#[test]
fn every_older_llama_1_and_2_deployment_is_served_by_its_size_s_program() {
    let gated = closure(&["llama", "llama2"]);
    assert_eq!(
        gated,
        Gated {
            weighed: 23,
            targeted: 23,
            stored: 16,
        }
    );
}

#[test]
fn every_older_mistral_deployment_is_served_by_its_size_s_program() {
    let gated = closure(&["mistral"]);
    assert_eq!(
        gated,
        Gated {
            weighed: 7,
            targeted: 7,
            stored: 5,
        }
    );
}

#[test]
fn every_older_mixtral_deployment_is_served_by_its_size_s_program() {
    // Its bf16-and-u4g64 mixes (bf16 projections, u4g64 experts) state two
    // dtypes: no one target imports them, and no release stores them.
    let gated = closure(&["mixtral"]);
    assert_eq!(
        gated,
        Gated {
            weighed: 9,
            targeted: 7,
            stored: 5,
        }
    );
}

#[test]
fn a_wrong_width_in_an_entry_is_caught() {
    // The 7B program against the 13B's deployment.
    let why = gate("llama2-13b-bf16-kv-bf16", "llama2_7b.poem", None, None).unwrap_err();
    assert!(
        why.contains("llama2_7b.poem") && why.contains("differs"),
        "{why}"
    );
}

#[test]
fn a_window_the_deployment_does_not_attend_over_is_caught() {
    // v0.1 attends over a sliding window, v0.3 over every row.
    let why = gate(
        "mistral-7b-v0.1-bf16-kv-bf16",
        "mistral_7b_v0p3.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("mistral_7b_v0p3.poem"), "{why}");
}

#[test]
fn a_checkpoint_missing_a_trunk_weight_is_refused() {
    let dir = Scratch::new("llama2-7b-missing");
    let src = llama_checkpoint_with(dir.path(), &LLAMA2_7B, LlamaLayout::Hf, |tensors| {
        tensors.retain(|t| t.0 != "model.layers.3.mlp.up_proj.weight");
    });
    let why = gate("llama2-7b-bf16-kv-bf16", "llama2_7b.poem", Some(&src), None).unwrap_err();
    assert!(why.contains("model.layers.3.mlp.up_proj.weight"), "{why}");
}

#[test]
fn a_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("llama2-7b-extent");
    let src = llama_checkpoint_with(dir.path(), &LLAMA2_7B, LlamaLayout::Hf, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "model.layers.0.self_attn.k_proj.weight" {
                t.1 = vec![2048, 4096];
            }
        }
    });
    let why = gate(
        "llama2-7b-u4g64-kv-bf16",
        "llama2_7b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("layers.0.attn.k"), "{why}");
}

#[test]
fn a_bf16_checkpoint_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("llama2-7b-stored");
    let src = llama_checkpoint(dir.path(), &LLAMA2_7B, LlamaLayout::Hf);
    let why = gate_as_stored("llama2-7b-u4g64-kv-bf16", "llama2_7b.poem", &src, None).unwrap_err();
    assert!(why.contains("llama2_7b.poem"), "{why}");
}

#[test]
fn an_expert_bank_missing_an_expert_is_refused() {
    let dir = Scratch::new("mixtral-mini-missing");
    let src = llama_checkpoint_with(dir.path(), &MIXTRAL_MINI, LlamaLayout::Hf, |tensors| {
        tensors.retain(|t| t.0 != "model.layers.1.block_sparse_moe.experts.2.w3.weight");
    });
    let why = gate(
        "mixtral-mini-bf16-kv-bf16",
        "mixtral_mini.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("experts.2.w3"), "{why}");
}

#[test]
fn a_quantization_stated_for_the_experts_reaches_their_banks() {
    acts_reach("mixtral-mini-bf16-kv-bf16", "mixtral_mini.poem", "experts").unwrap();
    // A group the model does not declare is refused by name.
    let why = acts_reach("mixtral-mini-bf16-kv-bf16", "mixtral_mini.poem", "none").unwrap_err();
    assert!(why.contains("the group `none`"), "{why}");
}

#[test]
fn an_expert_bank_whose_legs_are_stored_at_two_dtypes_is_refused() {
    // One expert's gate NVFP4 among bf16 ones.
    let dir = Scratch::new("mixtral-mini-two");
    let src = llama_checkpoint_with(dir.path(), &MIXTRAL_MINI, LlamaLayout::Hf, |tensors| {
        let leg = "model.layers.0.block_sparse_moe.experts.1.w1";
        tensors.retain(|t| !t.0.starts_with(&format!("{leg}.")));
        tensors.push((format!("{leg}.weight"), vec![512, 128], "U8"));
        tensors.push((format!("{leg}.weight_scale"), vec![512, 16], "F8_E4M3"));
        tensors.push((format!("{leg}.weight_scale_2"), vec![], "F32"));
    });
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "mixtral_mini.poem",
    )
    .unwrap();
    let why = program.stored_precisions(&src).unwrap_err();
    assert!(format!("{why:#}").contains("holds one dtype"), "{why:#}");
}
