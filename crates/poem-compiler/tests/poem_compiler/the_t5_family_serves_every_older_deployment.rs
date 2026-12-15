//! The T5 family's closure: every older deployment of the `t5` package
//! (Flan-T5, UMT5) is served by the program of its size, gated weight by
//! weight (`gate`) and imported to its one dtype (`gate_by_target`) over a
//! fixture of its release (f32, as each ships), and served as stored
//! (`gate_as_stored`, its bf16 deployments) over the release re-saved at
//! bf16.

use crate::equivalence::encoders::{T5, t5_checkpoint, t5_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const FLAN_BASE: T5 = T5 {
    vocab: 32128,
    d_model: 768,
    heads: 12,
    d_ff: 2048,
    layers: 12,
    per_layer_bias: false,
    untied: true,
};

const FLAN_LARGE: T5 = T5 {
    d_model: 1024,
    heads: 16,
    d_ff: 2816,
    layers: 24,
    ..FLAN_BASE
};

const FLAN_XL: T5 = T5 {
    d_model: 2048,
    heads: 32,
    d_ff: 5120,
    ..FLAN_LARGE
};

const FLAN_XXL: T5 = T5 {
    d_model: 4096,
    heads: 64,
    d_ff: 10240,
    ..FLAN_LARGE
};

const UMT5_XXL: T5 = T5 {
    vocab: 256_384,
    per_layer_bias: true,
    ..FLAN_XXL
};

const MINI: T5 = T5 {
    vocab: 4096,
    d_model: 256,
    heads: 4,
    d_ff: 512,
    layers: 2,
    per_layer_bias: false,
    untied: true,
};

const SIZES: [(&str, &str, T5); 6] = [
    ("flan-t5-base", "flan_t5_base.poem", FLAN_BASE),
    ("flan-t5-large", "flan_t5_large.poem", FLAN_LARGE),
    ("flan-t5-xl", "flan_t5_xl.poem", FLAN_XL),
    ("flan-t5-xxl", "flan_t5_xxl.poem", FLAN_XXL),
    ("umt5-xxl", "umt5_xxl.poem", UMT5_XXL),
    ("t5-mini", "t5_mini.poem", MINI),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c) in SIZES {
        let dir = Scratch::new("t5");
        let src = t5_checkpoint(dir.path(), &c, "F32");
        let bf16_dir = Scratch::new("t5-bf16");
        let bf16 = t5_checkpoint(bf16_dir.path(), &c, "BF16");
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "t5" && d.model.id == id)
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
        .filter(|d| d.origin_name() == "t5")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (16, 16, 6));
}

#[test]
fn a_tied_checkpoint_reads_its_head_from_the_shared_table() {
    let dir = Scratch::new("t5-tied");
    let tied = T5 {
        untied: false,
        ..FLAN_BASE
    };
    let src = t5_checkpoint(dir.path(), &tied, "F32");
    let alike = gate(
        "flan-t5-base-bf16-kv-bf16",
        "flan_t5_base.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_program_with_another_bias_layout_is_caught() {
    // UMT5's per-layer relative bias is no Flan-T5 XXL's shared one.
    let why = gate("flan-t5-xxl-bf16-kv-bf16", "umt5_xxl.poem", None, None).unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let dir = Scratch::new("t5-wide");
    let name = "decoder.block.3.layer.2.DenseReluDense.wi_1.weight";
    let src = t5_checkpoint_with(dir.path(), &FLAN_BASE, "F32", |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![2049, 768];
    });
    let why = gate(
        "flan-t5-base-bf16-kv-bf16",
        "flan_t5_base.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'decoder.layers.3.wi_1'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_a_4_bit_deployment_is_caught() {
    let dir = Scratch::new("t5-stored-otherwise");
    let src = t5_checkpoint(dir.path(), &FLAN_BASE, "BF16");
    gate_as_stored(
        "flan-t5-base-u4g64-kv-bf16",
        "flan_t5_base.poem",
        &src,
        None,
    )
    .unwrap_err();
}
