//! The BART family's closure: every older deployment of the `bart` package
//! is served by the program of its size, gated weight by weight (`gate`) and
//! imported to its one dtype (`gate_by_target`) over a fixture of its
//! release (f32, as each ships), and served as stored (`gate_as_stored`, its
//! bf16 deployments) over the release re-saved at bf16 and over the
//! release's own f32, whose wide tensors a load reads over.

use crate::equivalence::encoders::{Bart, bart_checkpoint, bart_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target};

const BASE: Bart = Bart {
    vocab: 50265,
    d_model: 768,
    ffn: 3072,
    layers: 6,
    max_pos: 1024,
};

const LARGE: Bart = Bart {
    d_model: 1024,
    ffn: 4096,
    layers: 12,
    ..BASE
};

const MINI: Bart = Bart {
    vocab: 4096,
    d_model: 256,
    ffn: 512,
    layers: 2,
    max_pos: 128,
};

const SIZES: [(&str, &str, Bart); 3] = [
    ("bart-base", "bart_base.poem", BASE),
    ("bart-large", "bart_large.poem", LARGE),
    ("bart-mini", "bart_mini.poem", MINI),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c) in SIZES {
        let dir = Scratch::new("bart");
        let src = bart_checkpoint(dir.path(), &c, "F32", false);
        let bf16_dir = Scratch::new("bart-bf16");
        let bf16 = bart_checkpoint(bf16_dir.path(), &c, "BF16", false);
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "bart" && d.model.id == id)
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
        .filter(|d| d.origin_name() == "bart")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (5, 5, 3));
}

#[test]
fn a_conditional_generation_checkpoint_under_model_reads_alike() {
    let dir = Scratch::new("bart-prefixed");
    let src = bart_checkpoint(dir.path(), &LARGE, "F32", true);
    let alike = gate(
        "bart-large-bf16-kv-bf16",
        "bart_large.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_program_of_another_width_is_caught() {
    let why = gate("bart-base-bf16-kv-bf16", "bart_large.poem", None, None).unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let dir = Scratch::new("bart-wide");
    let name = "decoder.layers.2.encoder_attn.k_proj.weight";
    let src = bart_checkpoint_with(dir.path(), &BASE, "F32", false, |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![768, 769];
    });
    let why = gate("bart-base-bf16-kv-bf16", "bart_base.poem", Some(&src), None).unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'decoder.layers.2.cross_k.w'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_an_8_bit_deployment_is_caught() {
    let dir = Scratch::new("bart-stored-otherwise");
    let src = bart_checkpoint(dir.path(), &BASE, "BF16", false);
    gate_as_stored("bart-base-u8g64-kv-bf16", "bart_base.poem", &src, None).unwrap_err();
}
