//! The modern embedders' closure: every older deployment of the
//! `nomic_embed` package (Nomic Embed, Arctic-Embed L v2.0, GTE
//! multilingual) is served by the program of its size, gated weight by weight
//! (`gate`) and imported to its one dtype (`gate_by_target`) over a fixture
//! of its release (f32, GTE's f16, as each ships), and served as stored
//! (`gate_as_stored`, its bf16 deployments) over the release re-saved at
//! bf16.

use crate::equivalence::encoders::{
    Embedder, ModernEmbedder, modern_embedder_checkpoint, modern_embedder_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const NOMIC: ModernEmbedder = ModernEmbedder {
    kind: Embedder::Nomic,
    vocab: 30528,
    hidden: 768,
    layers: 12,
    inter: 3072,
    max_pos: 2048,
};

const ARCTIC: ModernEmbedder = ModernEmbedder {
    kind: Embedder::XlmRoberta,
    vocab: 250_002,
    hidden: 1024,
    layers: 24,
    inter: 4096,
    max_pos: 8194,
};

const GTE: ModernEmbedder = ModernEmbedder {
    kind: Embedder::Gte,
    vocab: 250_048,
    hidden: 768,
    layers: 12,
    inter: 3072,
    max_pos: 8192,
};

const MINI: ModernEmbedder = ModernEmbedder {
    kind: Embedder::Nomic,
    vocab: 4096,
    hidden: 256,
    layers: 2,
    inter: 512,
    max_pos: 2048,
};

/// Each size's model id, its entry, its dimensions and the dtype its
/// release stores.
const SIZES: [(&str, &str, ModernEmbedder, &str); 4] = [
    (
        "nomic-embed-text-v1.5",
        "nomic_embed_text_v1p5.poem",
        NOMIC,
        "F32",
    ),
    (
        "snowflake-arctic-embed-l-v2.0",
        "snowflake_arctic_embed_l_v2p0.poem",
        ARCTIC,
        "F32",
    ),
    (
        "gte-multilingual-base",
        "gte_multilingual_base.poem",
        GTE,
        "F16",
    ),
    ("nomic-embed-mini", "nomic_embed_mini.poem", MINI, "F32"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c, release) in SIZES {
        let dir = Scratch::new("nomic-embed");
        let src = modern_embedder_checkpoint(dir.path(), &c, release);
        let bf16_dir = Scratch::new("nomic-embed-bf16");
        let bf16 = modern_embedder_checkpoint(bf16_dir.path(), &c, "BF16");
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "nomic_embed" && d.model.id == id)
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
    let all = poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.origin_name() == "nomic_embed")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (8, 8, 4));
}

#[test]
fn a_program_of_another_release_is_caught() {
    let why = gate(
        "nomic-embed-text-v1.5-bf16-kv-bf16",
        "gte_multilingual_base.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let dir = Scratch::new("nomic-embed-wide");
    let name = "new.encoder.layer.5.mlp.up_gate_proj.weight";
    let src = modern_embedder_checkpoint_with(dir.path(), &GTE, "F16", |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![6145, 768];
    });
    let why = gate(
        "gte-multilingual-base-bf16-kv-bf16",
        "gte_multilingual_base.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'layers.5.mlp.up_gate'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_an_8_bit_deployment_is_caught() {
    let dir = Scratch::new("nomic-embed-stored-otherwise");
    let src = modern_embedder_checkpoint(dir.path(), &NOMIC, "BF16");
    gate_as_stored(
        "nomic-embed-text-v1.5-u8g64-kv-bf16",
        "nomic_embed_text_v1p5.poem",
        &src,
        None,
    )
    .unwrap_err();
}
