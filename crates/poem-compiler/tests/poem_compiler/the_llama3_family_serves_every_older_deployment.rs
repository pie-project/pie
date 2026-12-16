//! The Llama 3 family's closure: every older deployment of the `llama3`
//! package is served by the program of its size (`lib/llama3.poem`): gated
//! weight by weight (`gate`), imported to its one dtype as its target
//! (`gate_by_target`), and served as stored where a release stores it (bf16
//! as released, ModelOpt's FP8 and NVFP4), each over a fixture checkpoint
//! of the size's widths.

use std::collections::BTreeMap;

use poem::star::{Program, Source};

use crate::equivalence::closure::{Gated, gate_family};
use crate::equivalence::llama::{Llama, LlamaLayout, llama_checkpoint, llama_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_with, models, serves_release};

const fn dims(
    layers: u64,
    hidden: u64,
    q_heads: u64,
    head_dim: u64,
    inter: u64,
    tied: bool,
) -> Llama {
    Llama {
        vocab: 128_256,
        hidden,
        layers,
        q_heads,
        kv_heads: 8,
        head_dim,
        inter,
        tied,
        mtp: false,
        experts: None,
    }
}

const D1B: Llama = dims(16, 2048, 32, 64, 8192, true);
const D8B: Llama = dims(32, 4096, 32, 128, 14336, false);

/// Each moved size's model id, the entry serving it, and its dimensions;
/// the 8B's release holds its MTP head.
const MOVED: [(&str, &str, Llama); 5] = [
    ("llama32-1b", "llama32_1b.poem", D1B),
    (
        "llama32-3b",
        "llama32_3b.poem",
        dims(28, 3072, 24, 128, 8192, true),
    ),
    ("llama31-8b", "llama31_8b.poem", Llama { mtp: true, ..D8B }),
    (
        "llama33-70b",
        "llama33_70b.poem",
        dims(80, 8192, 64, 128, 28672, false),
    ),
    (
        "llama33-70b-mini-l4",
        "llama33_70b_mini_l4.poem",
        dims(4, 8192, 64, 128, 28672, false),
    ),
];

/// The release that stores each dtype a deployment serves: bf16 as released,
/// ModelOpt's FP8 (run as 128-square blocks) and NVFP4; 4-bit codes are an
/// import's.
fn released(dtype: poem::Dtype) -> Option<LlamaLayout> {
    match dtype {
        poem::Dtype::Bf16 => Some(LlamaLayout::Hf),
        poem::Dtype::E4m3tile128 => Some(LlamaLayout::ModelOptFp8),
        poem::Dtype::Nvfp4 => Some(LlamaLayout::ModelOptNvfp4),
        _ => None,
    }
}

#[test]
fn every_older_llama_3_deployment_is_served_by_its_size_s_program() {
    let entries: BTreeMap<&str, &str> = MOVED.iter().map(|(id, e, _)| (*id, *e)).collect();
    let sizes: BTreeMap<&str, Llama> = MOVED.iter().map(|(id, _, c)| (*id, *c)).collect();
    let gated = gate_family(
        &["llama3"],
        &entries,
        None,
        LlamaLayout::Hf,
        released,
        |dir, id, layout| llama_checkpoint(dir, &sizes[id], layout),
    );
    assert_eq!(
        gated,
        Gated {
            weighed: 25,
            targeted: 25,
            stored: 21,
        }
    );
}

fn program(entry: &str) -> Program {
    Program::open(&Source::dir(models()), entry).unwrap_or_else(|e| panic!("{e:#}"))
}

#[test]
fn the_8b_drafts_by_itself_unless_its_mtp_head_is_served() {
    let dir = Scratch::new("llama31-8b-parts");
    let with = llama_checkpoint(dir.path(), &Llama { mtp: true, ..D8B }, LlamaLayout::Hf);
    let p = program("llama31_8b.poem");
    let live: Vec<String> = p.live_parts(&with).unwrap().into_iter().collect();
    assert_eq!(live, ["mtp", "self"]);
    // A release without the head: the part is cut, drafting by itself stays.
    let dir = Scratch::new("llama31-8b-bare");
    let bare = llama_checkpoint(dir.path(), &D8B, LlamaLayout::Hf);
    let live: Vec<String> = p.live_parts(&bare).unwrap().into_iter().collect();
    assert_eq!(live, ["self"]);
    // The MTP deployment over a checkpoint without the head reads otherwise.
    assert!(
        gate(
            "llama31-8b-mtp-bf16-kv-bf16",
            "llama31_8b.poem",
            Some(&bare),
            None
        )
        .is_err()
    );
}

#[test]
fn a_checkpoint_holding_half_the_mtp_head_is_refused() {
    let dir = Scratch::new("llama31-8b-half");
    let src = llama_checkpoint_with(
        dir.path(),
        &Llama { mtp: true, ..D8B },
        LlamaLayout::Hf,
        |tensors| tensors.retain(|t| !t.0.starts_with("mtp.fc.")),
    );
    let why = program("llama31_8b.poem").live_parts(&src).unwrap_err();
    assert!(format!("{why:#}").contains("mtp.fc"), "{why:#}");
}

#[test]
fn serving_the_mtp_head_where_the_deployment_drafts_by_itself_is_caught() {
    let why = gate_with(
        "llama31-8b-bf16-kv-bf16",
        "llama31_8b.poem",
        None,
        None,
        |knobs| {
            knobs.parts = Some(["mtp".to_string()].into_iter().collect());
        },
    )
    .unwrap_err();
    assert!(why.contains("llama31_8b.poem"), "{why}");
}

#[test]
fn projections_quantizing_no_activations_where_the_deployment_does_are_caught() {
    let dir = Scratch::new("llama32-1b-fp8-act");
    let src = llama_checkpoint(dir.path(), &D1B, LlamaLayout::ModelOptFp8);
    let why = gate_with(
        "llama32-1b-e4m3tile128a8-kv-bf16",
        "llama32_1b.poem",
        Some(&src),
        None,
        |knobs| knobs.act.get_or_insert_default().clear(),
    )
    .unwrap_err();
    assert!(why.contains("llama32_1b.poem"), "{why}");
}

#[test]
fn an_fp8_projection_stored_at_the_wrong_extent_is_caught() {
    let dir = Scratch::new("llama32-1b-fp8-extent");
    let src = llama_checkpoint_with(dir.path(), &D1B, LlamaLayout::ModelOptFp8, |tensors| {
        for t in tensors.iter_mut() {
            if t.0 == "model.layers.2.mlp.up_proj.weight" {
                t.1 = vec![4096, 2048];
            }
        }
    });
    let why = gate(
        "llama32-1b-e4m3tile128a8-kv-bf16",
        "llama32_1b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("layers.2.mlp.up"), "{why}");
}

#[test]
fn a_bf16_checkpoint_served_as_an_fp8_deployment_is_caught() {
    let dir = Scratch::new("llama32-1b-stored");
    let src = llama_checkpoint(dir.path(), &D1B, LlamaLayout::Hf);
    let why = gate_as_stored(
        "llama32-1b-e4m3tile128a8-kv-bf16",
        "llama32_1b.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("llama32_1b.poem"), "{why}");
}

#[test]
fn the_released_tokenizer_s_markers_are_pinned() {
    let p = program("llama32_1b.poem");
    let (spec, _) = &p.tokenizers()["tokenizer"];
    assert_eq!(spec.vocab, 128_256);
    assert_eq!(spec.specials["<|eot_id|>"], 128_009);
    assert_eq!(spec.specials["<|begin_of_text|>"], 128_000);
}

/// compressed-tensors' block FP8 (one bf16 factor a 128x128 block, under the
/// name its per-channel FP8 gives a factor a row) is served as stored by the
/// deployments keeping 128-square tiles, and never as MXFP8.
#[test]
fn the_block_fp8_release_is_served_as_stored() {
    let deployments = [
        "llama31-8b-e4m3tile128a8-kv-bf16",
        "llama31-8b-e4m3tile128a8-kv-e4m3",
    ];
    serves_release(
        "llama31-8b-fp8-block",
        "llama31_8b.poem",
        &deployments,
        None,
    );
}
