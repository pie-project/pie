//! The GPT-NeoX family's closure: every older deployment of the `gpt_neox`
//! package is served by the program of its size, read from a Hugging Face
//! checkpoint of the size's widths and depth, gated weight by weight
//! (`gate`), imported to its one dtype as its target (`gate_by_target`),
//! and, where its release stores that dtype (bf16), served as stored
//! (`gate_as_stored`).

use crate::equivalence::gpt_neox::{GptNeox, gpt_neox_checkpoint, gpt_neox_checkpoint_with};
use crate::equivalence::gpt2::{program_edited, traced_difference};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, GptNeox); 8] = [
    (
        "pythia-70m",
        "gpt_neox_pythia_70m.poem",
        size(6, 50304, 512, 2048),
    ),
    (
        "pythia-410m",
        "gpt_neox_pythia_410m.poem",
        size(24, 50304, 1024, 4096),
    ),
    (
        "pythia-1b",
        "gpt_neox_pythia_1b.poem",
        size(16, 50304, 2048, 8192),
    ),
    (
        "pythia-2.8b",
        "gpt_neox_pythia_2p8b.poem",
        size(32, 50304, 2560, 10240),
    ),
    (
        "pythia-6.9b",
        "gpt_neox_pythia_6p9b.poem",
        size(32, 50304, 4096, 16384),
    ),
    (
        "pythia-12b",
        "gpt_neox_pythia_12b.poem",
        size(36, 50304, 5120, 20480),
    ),
    (
        "gpt-neox-20b",
        "gpt_neox_20b.poem",
        size(44, 50432, 6144, 24576),
    ),
    (
        "gpt-neox-mini",
        "gpt_neox_mini.poem",
        size(2, 4096, 256, 1024),
    ),
];

const fn size(layers: u64, vocab: u64, hidden: u64, inter: u64) -> GptNeox {
    GptNeox {
        layers,
        vocab,
        hidden,
        inter,
    }
}

#[test]
fn every_older_gpt_neox_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gpt_neox"))
    {
        let id = d.model.id.as_str();
        let (_, entry, dims) = SIZES
            .iter()
            .find(|(i, _, _)| *i == id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = Scratch::new("gpt-neox");
        let src = gpt_neox_checkpoint(dir.path(), dims);
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract && alike.lanes >= 1, "{}: {alike:?}", d.name);
        weighed += 1;
        let alike =
            gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        targeted += 1;
        // A release stores bf16; a 4-bit deployment is an import's to make.
        if d.deploy.weights == [poem::Precision::of(poem::Dtype::Bf16)] {
            let alike =
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{}: {alike:?}", d.name);
            stored += 1;
        }
    }
    // The older package's 15 deployments: each size bf16 and u4g64, the
    // miniature bf16 alone.
    assert_eq!((weighed, targeted, stored), (15, 15, 8));
}

#[test]
fn gpt_neox_declares_its_projections_table_and_head_groups() {
    let program = poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        "gpt_neox_pythia_70m.poem",
    )
    .unwrap();
    let groups = program.groups();
    assert_eq!(groups["embed"], "table");
    assert_eq!(groups["head"], "head");
    // Each a biased projection, its weight `.w`.
    for proj in [
        "layers.0.attn.qkv.w",
        "layers.0.attn.dense.w",
        "layers.0.mlp.dense_h_to_4h.w",
        "layers.0.mlp.dense_4h_to_h.w",
    ] {
        assert_eq!(groups[proj], "proj", "{proj}");
    }
    for ungrouped in ["final_layer_norm.w", "layers.0.input_layernorm.w"] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
    assert!(program.parts().next().is_none());
}

#[test]
fn a_gpt_neox_entry_stating_a_wrong_width_is_caught() {
    // Its rotation over 32 of each head's 64 widths, not 16.
    let program = program_edited(
        "gpt_neox_pythia_70m.poem",
        "rotary_dim = 16",
        "rotary_dim = 32",
    );
    assert!(traced_difference("pythia-70m-bf16-kv-bf16", &program).is_some());
    // Its MLP one row short.
    let program = program_edited("gpt_neox_pythia_70m.poem", "inter = 2048", "inter = 2047");
    let how = traced_difference("pythia-70m-bf16-kv-bf16", &program).expect("the graphs part");
    assert!(
        how.contains("dense_h_to_4h") || how.contains("2047"),
        "{how}"
    );
}

#[test]
fn a_gpt_neox_deployment_served_another_size_s_program_is_caught() {
    let why = gate(
        "pythia-410m-bf16-kv-bf16",
        "gpt_neox_pythia_70m.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("gpt_neox_pythia_70m.poem"), "{why}");
}

#[test]
fn a_gpt_neox_program_holding_its_head_otherwise_is_caught() {
    // The head 4-bit where the deployment holds it bf16.
    let why = gate_with(
        "pythia-70m-bf16-kv-bf16",
        "gpt_neox_pythia_70m.poem",
        None,
        None,
        |knobs| {
            knobs
                .precisions
                .insert("head".to_string(), poem::Precision::of(poem::Dtype::U4g64));
        },
    )
    .unwrap_err();
    assert!(why.contains("gpt_neox_pythia_70m.poem"), "{why}");
}

#[test]
fn a_gpt_neox_checkpoint_missing_a_layer_s_weight_is_refused() {
    let (_, entry, dims) = &SIZES[7];
    let dir = Scratch::new("gpt-neox-missing");
    let src = gpt_neox_checkpoint_with(dir.path(), dims, |tensors| {
        tensors.retain(|t| t.0 != "gpt_neox.layers.1.attention.query_key_value.bias");
    });
    let why = gate("gpt-neox-mini-bf16-kv-bf16", entry, Some(&src), None).unwrap_err();
    assert!(why.contains("query_key_value.bias"), "{why}");
}

#[test]
fn a_bf16_gpt_neox_checkpoint_served_as_its_4_bit_deployment_is_caught() {
    let (_, entry, dims) = &SIZES[0];
    let dir = Scratch::new("gpt-neox-stored-otherwise");
    let src = gpt_neox_checkpoint(dir.path(), dims);
    let why = gate_as_stored("pythia-70m-u4g64-kv-bf16", entry, &src, None).unwrap_err();
    assert!(why.contains(entry), "{why}");
}

#[test]
fn a_gpt_neox_projection_stored_at_other_extents_is_caught() {
    // Its fused QKV stored a head short.
    let (_, entry, dims) = &SIZES[7];
    let dir = Scratch::new("gpt-neox-misshapen");
    let src = gpt_neox_checkpoint_with(dir.path(), dims, |tensors| {
        let t = tensors
            .iter_mut()
            .find(|t| t.0 == "gpt_neox.layers.0.attention.query_key_value.weight")
            .unwrap();
        t.1 = vec![3 * 256 - 64, 256];
    });
    let why = gate("gpt-neox-mini-bf16-kv-bf16", entry, Some(&src), None).unwrap_err();
    assert!(
        why.contains("does not import") || why.contains("does not plan"),
        "{why}"
    );
}
