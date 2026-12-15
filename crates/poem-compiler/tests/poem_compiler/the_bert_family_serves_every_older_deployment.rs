//! The BERT family's closure: every older deployment of the `bert` package
//! is served by the program of its size, gated weight by weight (`gate`) and
//! imported to its one dtype (`gate_by_target`) over a fixture of its
//! release (f32, as each ships), and served as stored (`gate_as_stored`, its
//! bf16 deployments) over the release re-saved at bf16 and over the
//! release's own f32, whose wide tensors a load reads over.

use crate::equivalence::encoders::{Bert, bert_checkpoint, bert_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const MINILM_L6: Bert = Bert {
    vocab: 30522,
    hidden: 384,
    layers: 6,
    heads: 12,
    inter: 1536,
    max_pos: 512,
    rel_buckets: None,
};

const BGE_SMALL: Bert = Bert {
    layers: 12,
    ..MINILM_L6
};

const BGE_BASE: Bert = Bert {
    hidden: 768,
    inter: 3072,
    ..BGE_SMALL
};

const BGE_LARGE: Bert = Bert {
    hidden: 1024,
    layers: 24,
    heads: 16,
    inter: 4096,
    ..BGE_BASE
};

const MPNET_BASE: Bert = Bert {
    vocab: 30527,
    max_pos: 514,
    rel_buckets: Some(32),
    ..BGE_BASE
};

const MINI: Bert = Bert {
    vocab: 4096,
    hidden: 256,
    layers: 2,
    heads: 4,
    inter: 512,
    max_pos: 512,
    rel_buckets: None,
};

/// Each size's model id, the entry serving it, and its dimensions.
const SIZES: [(&str, &str, Bert); 6] = [
    ("all-minilm-l6-v2", "all_minilm_l6_v2.poem", MINILM_L6),
    ("bge-small-en-v1.5", "bge_small_en_v1p5.poem", BGE_SMALL),
    ("bge-base-en-v1.5", "bge_base_en_v1p5.poem", BGE_BASE),
    ("bge-large-en-v1.5", "bge_large_en_v1p5.poem", BGE_LARGE),
    ("all-mpnet-base-v2", "all_mpnet_base_v2.poem", MPNET_BASE),
    ("bert-embed-mini", "bert_embed_mini.poem", MINI),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c) in SIZES {
        let dir = Scratch::new("bert");
        let src = bert_checkpoint(dir.path(), &c, "F32", false);
        let bf16_dir = Scratch::new("bert-bf16");
        let bf16 = bert_checkpoint(bf16_dir.path(), &c, "BF16", false);
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "bert" && d.model.id == id)
        {
            let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract && alike.media.is_empty(), "{alike:?}");
            weighed += 1;
            if d.deploy.weights.len() == 1 {
                gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
                targeted += 1;
            }
            if d.deploy
                .weights
                .iter()
                .all(|w| w.dtype == poem::Dtype::Bf16)
            {
                gate_as_stored(&d.name, entry, &bf16, None).unwrap_or_else(|e| panic!("{e}"));
                // The release's own f32, served as stored, is this bf16
                // deployment too: a weight stored wider than the deployment
                // computes is read over to it at load, as a weight stating
                // its own dtype is.
                gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
                stored += 1;
            }
            served += 1;
        }
        assert!(served > 0, "`{id}`: the catalog serves no deployment of it");
    }
    // Every deployment of the package is one of the sizes above.
    let all = poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.origin_name() == "bert")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (12, 12, 6));
}

#[test]
fn a_checkpoint_under_its_model_s_prefix_reads_alike() {
    for (deployment, entry, c) in [
        (
            "bge-small-en-v1.5-bf16-kv-bf16",
            "bge_small_en_v1p5.poem",
            BGE_SMALL,
        ),
        (
            "all-mpnet-base-v2-bf16-kv-bf16",
            "all_mpnet_base_v2.poem",
            MPNET_BASE,
        ),
    ] {
        let dir = Scratch::new("bert-prefixed");
        let src = bert_checkpoint(dir.path(), &c, "F32", true);
        let alike = gate(deployment, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{deployment}: {alike:?}");
    }
}

#[test]
fn a_program_of_another_width_is_caught() {
    // BGE base's program is no BGE small: their graphs part at once.
    let why = gate(
        "bge-small-en-v1.5-bf16-kv-bf16",
        "bge_base_en_v1p5.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(
        why.contains("bge_base_en_v1p5.poem") && why.contains("differs"),
        "{why}"
    );
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let dir = Scratch::new("bert-wide");
    let name = "encoder.layer.1.intermediate.dense.weight";
    let src = bert_checkpoint_with(dir.path(), &BGE_SMALL, "F32", false, |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![1537, 384];
    });
    let why = gate(
        "bge-small-en-v1.5-bf16-kv-bf16",
        "bge_small_en_v1p5.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'layers.1.fc1.w'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_an_8_bit_deployment_is_caught() {
    let dir = Scratch::new("bert-stored-otherwise");
    let src = bert_checkpoint(dir.path(), &BGE_SMALL, "BF16", false);
    let why = gate_as_stored(
        "bge-small-en-v1.5-u8g64-kv-bf16",
        "bge_small_en_v1p5.poem",
        &src,
        None,
    )
    .unwrap_err();
    assert!(why.contains("bge_small_en_v1p5.poem"), "{why}");
}
