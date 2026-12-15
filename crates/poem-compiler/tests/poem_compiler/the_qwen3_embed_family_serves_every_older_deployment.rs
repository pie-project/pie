//! Qwen 3 Embedding & Reranker as programs (`models/lib/qwen3_embed.poem`,
//! an entry a size): every older deployment of the `qwen3_embed` package
//! served by its size's program, its pooling in the graph, gated weight by
//! weight and imported to its one dtype; the embedders' unprefixed and the
//! rerankers' `model.` layouts read into the older contracts and served as
//! stored; and a program that pools, reads or stores otherwise caught.

use crate::equivalence::qwen::{Qwen, QwenLayout, closure, qwen_checkpoint, qwen_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

/// Each size's model id and the entry serving it.
const MOVED: [(&str, &str); 7] = [
    ("qwen3-embedding-0.6b", "qwen3_embedding_0p6b.poem"),
    ("qwen3-embedding-4b", "qwen3_embedding_4b.poem"),
    ("qwen3-embedding-8b", "qwen3_embedding_8b.poem"),
    ("qwen3-reranker-0.6b", "qwen3_reranker_0p6b.poem"),
    ("qwen3-reranker-4b", "qwen3_reranker_4b.poem"),
    ("qwen3-reranker-8b", "qwen3_reranker_8b.poem"),
    ("qwen3-embed-mini", "qwen3_embed_mini.poem"),
];

/// Qwen3-Embedding-0.6B as released: no `model.` prefix.
const EMBEDDING_0P6B: Qwen = Qwen {
    vocab: 151_669,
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
    prefix: "",
};

/// Qwen3-Reranker-8B as released: `model.`, its head its own.
const RERANKER_8B: Qwen = Qwen {
    hidden: 4096,
    layers: 36,
    q_heads: 32,
    inter: 12288,
    tied: false,
    prefix: "model.",
    ..EMBEDDING_0P6B
};

#[test]
fn every_older_qwen3_embed_deployment_is_served_by_its_size_s_program() {
    assert_eq!(closure("qwen3_embed", &MOVED), (26, 26));
}

/// An embedder states `<|endoftext|>` as its end of text, the token its
/// release's post-processor appends for last-token pooling; a reranker's
/// release appends none, and its program states no role.
#[test]
fn an_embedder_states_the_end_of_text_its_release_appends() {
    for (id, entry) in MOVED {
        let program = poem::star::Program::open(
            &poem::star::Source::dir(crate::equivalence::models()),
            entry,
        )
        .unwrap_or_else(|e| panic!("{entry}: {e:#}"));
        let (spec, _) = &program.tokenizers()["tokenizer"];
        let eos = spec.roles.get("eos").map(String::as_str);
        let want = (!id.contains("reranker")).then_some("<|endoftext|>");
        assert_eq!(eos, want, "{id}");
        assert_eq!(spec.specials.get("<|endoftext|>"), Some(&151_643), "{id}");
    }
}

#[test]
fn each_layout_reads_into_the_older_contracts() {
    let cases: [(&str, &Qwen, QwenLayout, &[&str]); 3] = [
        (
            "qwen3_embedding_0p6b.poem",
            &EMBEDDING_0P6B,
            QwenLayout::Hf,
            &[
                "qwen3-embedding-0.6b-bf16-kv-bf16",
                "qwen3-embedding-0.6b-bf16-kv-e4m3",
                "qwen3-embedding-0.6b-u4g64-kv-bf16",
            ],
        ),
        (
            "qwen3_embedding_0p6b.poem",
            &EMBEDDING_0P6B,
            QwenLayout::ChannelFp8,
            &["qwen3-embedding-0.6b-e4m3g128a8-kv-e4m3"],
        ),
        (
            "qwen3_reranker_8b.poem",
            &RERANKER_8B,
            QwenLayout::Hf,
            &[
                "qwen3-reranker-8b-bf16-kv-bf16",
                "qwen3-reranker-8b-u4g64-kv-bf16",
            ],
        ),
    ];
    for (entry, c, layout, deployments) in cases {
        let dir = Scratch::new("qwen3-embed");
        let src = qwen_checkpoint(dir.path(), c, layout);
        for deployment in deployments {
            let alike = gate(deployment, entry, Some(&src), None)
                .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            let alike = gate_by_target(deployment, entry, Some(&src), None)
                .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
            assert!(alike.contract, "{deployment}: {alike:?}");
            if !deployment.contains("u4g64") {
                let alike = gate_as_stored(deployment, entry, &src, None)
                    .unwrap_or_else(|e| panic!("{layout:?}: {e}"));
                assert!(alike.contract, "{deployment}: {alike:?}");
            }
        }
    }
}

#[test]
fn an_embedder_against_a_reranker_is_caught() {
    // Same trunk, other readout: pooled embeddings, not the head's logits.
    let why = gate(
        "qwen3-reranker-0.6b-bf16-kv-bf16",
        "qwen3_embedding_0p6b.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("qwen3_embedding_0p6b.poem"), "{why}");
}

#[test]
fn a_wrong_width_in_the_checkpoint_is_caught() {
    let dir = Scratch::new("qwen3-embed-misshapen");
    let src = qwen_checkpoint_with(dir.path(), &EMBEDDING_0P6B, QwenLayout::Hf, |tensors| {
        let held = tensors
            .iter_mut()
            .find(|t| t.0 == "layers.4.mlp.gate_proj.weight")
            .unwrap();
        held.1 = vec![3000, 1024];
    });
    let why = gate(
        "qwen3-embedding-0.6b-bf16-kv-bf16",
        "qwen3_embedding_0p6b.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    assert!(why.contains("gate_proj"), "{why}");
}

#[test]
fn a_bf16_release_served_as_a_quantized_deployment_is_caught() {
    let dir = Scratch::new("qwen3-embed-otherwise");
    let src = qwen_checkpoint(dir.path(), &EMBEDDING_0P6B, QwenLayout::Hf);
    for deployment in [
        "qwen3-embedding-0.6b-u4g64-kv-bf16",
        "qwen3-embedding-0.6b-e4m3g128a8-kv-e4m3",
    ] {
        let why = gate_as_stored(deployment, "qwen3_embedding_0p6b.poem", &src, None).unwrap_err();
        assert!(
            why.contains("qwen3_embedding_0p6b.poem"),
            "{deployment}: {why}"
        );
    }
}
