//! The GPT-2 family's closure: every older deployment of the `gpt2` package
//! is served by the program of its size, read from a Hugging Face checkpoint
//! of the size's widths and depth, gated weight by weight (`gate`), imported
//! to its one dtype as its target (`gate_by_target`), and, where its release
//! stores that dtype (bf16), served as stored (`gate_as_stored`).

use crate::equivalence::gpt2::{
    Gpt2, Gpt2Layout, gpt2_checkpoint, gpt2_checkpoint_with, program_edited, traced_difference,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with};

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, Gpt2); 5] = [
    ("gpt2", "gpt2_small.poem", size(12, 50257, 768, 3072)),
    (
        "gpt2-medium",
        "gpt2_medium.poem",
        size(24, 50257, 1024, 4096),
    ),
    ("gpt2-large", "gpt2_large.poem", size(36, 50257, 1280, 5120)),
    ("gpt2-xl", "gpt2_xl.poem", size(48, 50257, 1600, 6400)),
    ("gpt2-mini", "gpt2_mini.poem", size(2, 4096, 256, 1024)),
];

const fn size(layers: u64, vocab: u64, hidden: u64, inter: u64) -> Gpt2 {
    Gpt2 {
        layers,
        vocab,
        hidden,
        inter,
        max_position: 1024,
    }
}

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(
        &poem::star::Source::dir(crate::equivalence::models()),
        entry,
    )
    .unwrap()
}

#[test]
fn every_older_gpt2_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == "gpt2"))
    {
        let id = d.model.id.as_str();
        let (_, entry, dims) = SIZES
            .iter()
            .find(|(i, _, _)| *i == id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = Scratch::new("gpt2");
        let src = gpt2_checkpoint(dir.path(), dims, Gpt2Layout::Bare);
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
    // The older package's 9 deployments: each size bf16 and u4g64, the
    // miniature bf16 alone.
    assert_eq!((weighed, targeted, stored), (9, 9, 5));
}

#[test]
fn gpt2_reads_its_checkpoint_under_transformer_as_the_older_does() {
    let (_, entry, dims) = &SIZES[0];
    let dir = Scratch::new("gpt2-transformer");
    let src = gpt2_checkpoint(dir.path(), dims, Gpt2Layout::Transformer);
    for deployment in ["gpt2-bf16-kv-bf16", "gpt2-u4g64-kv-bf16"] {
        let alike = gate(deployment, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn gpt2_declares_its_projections_and_table_groups() {
    let program = program("gpt2_small.poem");
    let groups = program.groups();
    assert_eq!(groups["wte"], "table");
    // Each a biased projection, its weight `.w`.
    for proj in [
        "layers.0.attn.c_attn.w",
        "layers.0.attn.c_proj.w",
        "layers.0.mlp.c_fc.w",
        "layers.0.mlp.c_proj.w",
    ] {
        assert_eq!(groups[proj], "proj", "{proj}");
    }
    for ungrouped in ["wpe", "ln_f.w", "layers.0.ln_1.w"] {
        assert!(!groups.contains_key(ungrouped), "{ungrouped}: {groups:?}");
    }
    assert!(program.parts().next().is_none());
}

#[test]
fn a_gpt2_entry_stating_a_wrong_width_is_caught() {
    // Its MLP one row short of the release's.
    let program = program_edited("gpt2_small.poem", "inter = 3072", "inter = 3071");
    let how = traced_difference("gpt2-bf16-kv-bf16", &program).expect("the graphs part");
    assert!(how.contains("c_fc") || how.contains("3071"), "{how}");
}

#[test]
fn a_gpt2_deployment_served_another_size_s_program_is_caught() {
    let why = gate("gpt2-medium-bf16-kv-bf16", "gpt2_small.poem", None, None).unwrap_err();
    assert!(why.contains("gpt2_small.poem"), "{why}");
}

#[test]
fn a_gpt2_program_holding_its_table_otherwise_is_caught() {
    // The table 4-bit where the deployment holds it bf16.
    let why = gate_with(
        "gpt2-bf16-kv-bf16",
        "gpt2_small.poem",
        None,
        None,
        |knobs| {
            knobs
                .precisions
                .insert("wte".to_string(), poem::Precision::of(poem::Dtype::U4g64));
        },
    )
    .unwrap_err();
    assert!(why.contains("gpt2_small.poem"), "{why}");
}

#[test]
fn a_gpt2_checkpoint_missing_a_layer_s_weight_is_refused() {
    let (_, entry, dims) = &SIZES[4];
    let dir = Scratch::new("gpt2-missing");
    let src = gpt2_checkpoint_with(dir.path(), dims, Gpt2Layout::Bare, |tensors| {
        tensors.retain(|t| t.0 != "h.1.mlp.c_fc.bias");
    });
    let why = gate("gpt2-mini-bf16-kv-bf16", entry, Some(&src), None).unwrap_err();
    assert!(why.contains("h.1.mlp.c_fc.bias"), "{why}");
}

#[test]
fn a_bf16_gpt2_checkpoint_served_as_its_4_bit_deployment_is_caught() {
    let (_, entry, dims) = &SIZES[0];
    let dir = Scratch::new("gpt2-stored-otherwise");
    let src = gpt2_checkpoint(dir.path(), dims, Gpt2Layout::Bare);
    let why = gate_as_stored("gpt2-u4g64-kv-bf16", entry, &src, None).unwrap_err();
    assert!(why.contains(entry), "{why}");
}

#[test]
fn a_gpt2_projection_stored_at_other_extents_is_caught() {
    // Its fused QKV stored as wide as its output projection.
    let (_, entry, dims) = &SIZES[4];
    let dir = Scratch::new("gpt2-misshapen");
    let src = gpt2_checkpoint_with(dir.path(), dims, Gpt2Layout::Bare, |tensors| {
        let t = tensors
            .iter_mut()
            .find(|t| t.0 == "h.0.attn.c_attn.weight")
            .unwrap();
        t.1 = vec![256, 256];
    });
    let why = gate("gpt2-mini-bf16-kv-bf16", entry, Some(&src), None).unwrap_err();
    assert!(
        why.contains("does not import") || why.contains("does not plan"),
        "{why}"
    );
}
