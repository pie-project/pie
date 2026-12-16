//! What an encoder's or encoder-decoder's entry reads of its releases'
//! checkpoints past the one layout `every_encoder_entry_is_served_as_pinned`
//! pins: the same tensors under a model's prefix, a head tied to its table,
//! the heads a checkpoint holds or not, and the refusal, by its leaf, of a
//! tensor one width off.

use crate::equivalence::encoders::{
    T5, XlmRoberta, bart_checkpoint, bart_checkpoint_with, bert_checkpoint, bert_checkpoint_with,
    esm_c_checkpoint_with, modern_embedder_checkpoint_with, modernbert_checkpoint,
    modernbert_checkpoint_with, t5_checkpoint, t5_checkpoint_with, xlm_roberta_checkpoint,
    xlm_roberta_checkpoint_with,
};
use crate::equivalence::{Held, Scratch, loads, program, read_of, served};
use crate::every_encoder_entry_is_served_as_pinned::{
    BART_BASE, BART_LARGE, BGE_M3, BGE_SMALL, ESMC_300M, FLAN_BASE, GTE, MODERN_BASE, MPNET_BASE,
    RERANKER,
};

/// The weights `entry` loads of `src`, by name, and how many.
fn weights(entry: &str, src: &ztensor::Source) -> Vec<String> {
    let d = served(entry, src).unwrap_or_else(|e| panic!("`{entry}`: {}", e.0));
    let contract = loads(&d, src).unwrap_or_else(|e| panic!("`{entry}`: {e}"));
    contract.tensors.iter().map(|t| t.name.clone()).collect()
}

#[test]
fn a_checkpoint_under_its_model_s_prefix_reads_alike() {
    for (entry, c) in [
        ("bge_small_en_v1p5.poem", BGE_SMALL),
        ("all_mpnet_base_v2.poem", MPNET_BASE),
    ] {
        let (bare, prefixed) = (Scratch::new("bert-bare"), Scratch::new("bert-prefixed"));
        assert_eq!(
            weights(entry, &bert_checkpoint(prefixed.path(), &c, "F32", true)),
            weights(entry, &bert_checkpoint(bare.path(), &c, "F32", false)),
            "{entry}"
        );
    }
    let (bare, prefixed) = (Scratch::new("bart-bare"), Scratch::new("bart-prefixed"));
    let entry = "bart_large.poem";
    assert_eq!(
        weights(
            entry,
            &bart_checkpoint(prefixed.path(), &BART_LARGE, "F32", true)
        ),
        weights(
            entry,
            &bart_checkpoint(bare.path(), &BART_LARGE, "F32", false)
        ),
    );
}

#[test]
fn a_tied_checkpoint_reads_its_head_from_the_shared_table() {
    let dir = Scratch::new("t5-tied");
    let tied = T5 {
        untied: false,
        ..FLAN_BASE
    };
    let src = t5_checkpoint(dir.path(), &tied, "F32");
    let d = served("flan_t5_base.poem", &src).unwrap_or_else(|e| panic!("{}", e.0));
    let contract = loads(&d, &src).unwrap_or_else(|e| panic!("{e}"));
    let head = read_of(&contract, "decoder.lm_head");
    assert!(head.contains("shared.weight"), "{head}");
}

#[test]
fn a_head_is_a_part_its_checkpoint_holds_or_not() {
    let live = |entry: &str, src: &ztensor::Source| -> Vec<String> {
        let live = program(entry).live_parts(src).unwrap();
        let d = served(entry, src).unwrap_or_else(|e| panic!("`{entry}`: {}", e.0));
        loads(&d, src).unwrap_or_else(|e| panic!("`{entry}`: {e}"));
        live.into_iter().collect()
    };
    for (head, parts) in [(false, &[][..]), (true, &["mlm"][..])] {
        let dir = Scratch::new("modernbert-head");
        let src = modernbert_checkpoint(dir.path(), &MODERN_BASE, "F32", head);
        assert_eq!(live("modernbert_base.poem", &src), parts);
    }
    for (heads, parts) in [(false, &[][..]), (true, &["colbert", "sparse"][..])] {
        let dir = Scratch::new("xlm-roberta-heads");
        let c = XlmRoberta {
            colbert: heads,
            sparse: heads,
            ..BGE_M3
        };
        let src = xlm_roberta_checkpoint(dir.path(), &c, "F32");
        assert_eq!(live("bge_m3.poem", &src), parts);
    }
}

#[test]
fn a_checkpoint_holding_half_a_head_is_refused() {
    let dir = Scratch::new("modernbert-half");
    let src = modernbert_checkpoint_with(dir.path(), &MODERN_BASE, "F32", true, |tensors| {
        tensors.retain(|t| t.0 != "decoder.bias");
    });
    let why = program("modernbert_base.poem")
        .live_parts(&src)
        .unwrap_err();
    assert!(format!("{why:#}").contains("decoder.bias"), "{why:#}");

    let dir = Scratch::new("xlm-roberta-half");
    let src = xlm_roberta_checkpoint_with(dir.path(), &BGE_M3, "F32", |tensors| {
        tensors.retain(|t| t.0 != "colbert_linear.bias");
    });
    let why = program("bge_m3.poem").live_parts(&src).unwrap_err();
    assert!(
        format!("{why:#}").contains("colbert_linear.bias"),
        "{why:#}"
    );
}

/// A checkpoint's edit: its tensor `name` stored at `shape`.
fn reshaped(name: &'static str, shape: [u64; 2]) -> impl FnOnce(&mut Vec<Held>) {
    move |tensors| {
        let held = tensors.iter_mut().find(|t| t.0 == name);
        held.unwrap_or_else(|| panic!("the fixture holds no `{name}`"))
            .1 = shape.to_vec();
    }
}

#[test]
fn a_checkpoint_one_width_off_is_refused_by_the_leaf_it_feeds() {
    let why = |entry: &str, src: &ztensor::Source| match served(entry, src) {
        Err(e) => e.0,
        Ok(d) => loads(&d, src).expect_err(entry),
    };
    let refused = |entry: &str, leaf: &str, src: &ztensor::Source| {
        let why = why(entry, src);
        assert!(
            why.contains(&format!("'{leaf}'")) && why.contains("declares shape"),
            "{entry}: {why}"
        );
    };
    let dir = Scratch::new("bert-wide");
    let edit = reshaped("encoder.layer.1.intermediate.dense.weight", [1537, 384]);
    let src = bert_checkpoint_with(dir.path(), &BGE_SMALL, "F32", false, edit);
    refused("bge_small_en_v1p5.poem", "layers.1.fc1.w", &src);

    let dir = Scratch::new("bart-wide");
    let edit = reshaped("decoder.layers.2.encoder_attn.k_proj.weight", [768, 769]);
    let src = bart_checkpoint_with(dir.path(), &BART_BASE, "F32", false, edit);
    // Every layer's cross keys and values are one fused leaf: the refusal
    // gives the leaf and the part's own shape.
    let why = why("bart_base.poem", &src);
    assert!(
        why.contains("cross_k_2_cross_v") && why.contains("[768, 769]"),
        "{why}"
    );

    let dir = Scratch::new("esm-c-wide");
    let edit = reshaped("transformer.blocks.7.ffn.1.weight", [5122, 960]);
    let src = esm_c_checkpoint_with(dir.path(), &ESMC_300M, "F32", edit);
    refused("esmc_300m.poem", "layers.7.ffn.gate_up", &src);

    let dir = Scratch::new("t5-wide");
    let edit = reshaped(
        "decoder.block.3.layer.2.DenseReluDense.wi_1.weight",
        [2049, 768],
    );
    let src = t5_checkpoint_with(dir.path(), &FLAN_BASE, "F32", edit);
    refused("flan_t5_base.poem", "decoder.layers.3.wi_01", &src);

    let dir = Scratch::new("nomic-embed-wide");
    let edit = reshaped("new.encoder.layer.5.mlp.up_gate_proj.weight", [6145, 768]);
    let src = modern_embedder_checkpoint_with(dir.path(), &GTE, "F16", edit);
    refused("gte_multilingual_base.poem", "layers.5.mlp.up_gate", &src);

    let dir = Scratch::new("modernbert-wide");
    let edit = reshaped("model.layers.2.mlp.Wo.weight", [768, 1153]);
    let src = modernbert_checkpoint_with(dir.path(), &MODERN_BASE, "F32", true, edit);
    refused("modernbert_base.poem", "layers.2.mlp.wo", &src);

    let dir = Scratch::new("xlm-roberta-wide");
    let edit = reshaped("roberta.encoder.layer.3.output.dense.weight", [1024, 4097]);
    let src = xlm_roberta_checkpoint_with(dir.path(), &RERANKER, "F32", edit);
    refused("bge_reranker_v2_m3.poem", "layers.3.fc2.w", &src);
}
