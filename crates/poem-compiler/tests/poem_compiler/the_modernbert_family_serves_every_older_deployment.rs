//! The ModernBERT family's closure: every older deployment of the
//! `modernbert` package is served by the program of its size, with its
//! masked-LM head (the part `mlm`) or without, gated weight by weight
//! (`gate`) and imported to its one dtype (`gate_by_target`) over a fixture
//! of its release (f32, as it ships), and served as stored
//! (`gate_as_stored`, its bf16 deployments) over the release re-saved at
//! bf16.

use crate::equivalence::encoders::{ModernBert, modernbert_checkpoint, modernbert_checkpoint_with};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with, models};

const BASE: ModernBert = ModernBert {
    vocab: 50368,
    hidden: 768,
    layers: 22,
    inter: 1152,
};

const LARGE: ModernBert = ModernBert {
    vocab: 50368,
    hidden: 1024,
    layers: 28,
    inter: 2624,
};

const MINI: ModernBert = ModernBert {
    vocab: 4096,
    hidden: 256,
    layers: 4,
    inter: 512,
};

const SIZES: [(&str, &str, ModernBert); 3] = [
    ("modernbert-base", "modernbert_base.poem", BASE),
    ("modernbert-large", "modernbert_large.poem", LARGE),
    ("modernbert-mini", "modernbert_mini.poem", MINI),
];

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), entry).unwrap()
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c) in SIZES {
        let dir = Scratch::new("modernbert");
        let src = modernbert_checkpoint(dir.path(), &c, "F32", true);
        let bf16_dir = Scratch::new("modernbert-bf16");
        let bf16 = modernbert_checkpoint(bf16_dir.path(), &c, "BF16", true);
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "modernbert" && d.model.id == id)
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
        .filter(|d| d.origin_name() == "modernbert")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (8, 8, 6));
}

#[test]
fn a_bare_encoder_s_checkpoint_serves_without_its_head() {
    let dir = Scratch::new("modernbert-bare");
    let src = modernbert_checkpoint(dir.path(), &BASE, "F32", false);
    let alike = gate(
        "modernbert-base-bf16-kv-bf16",
        "modernbert_base.poem",
        Some(&src),
        None,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
    assert!(
        program("modernbert_base.poem")
            .live_parts(&src)
            .unwrap()
            .is_empty()
    );
    let dir = Scratch::new("modernbert-mlm");
    let src = modernbert_checkpoint(dir.path(), &BASE, "F32", true);
    let live = program("modernbert_base.poem").live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["mlm"]);
}

#[test]
fn a_head_served_where_the_deployment_serves_none_is_caught() {
    let why = gate_with(
        "modernbert-base-bf16-kv-bf16",
        "modernbert_base.poem",
        None,
        None,
        |knobs| knobs.parts = Some(["mlm".to_string()].into()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
    let why = gate_with(
        "modernbert-base-mlm-bf16-kv-bf16",
        "modernbert_base.poem",
        None,
        None,
        |knobs| knobs.parts = Some(Default::default()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_holding_half_its_head_is_refused() {
    let dir = Scratch::new("modernbert-half");
    let src = modernbert_checkpoint_with(dir.path(), &BASE, "F32", true, |tensors| {
        tensors.retain(|t| t.0 != "decoder.bias");
    });
    let why = program("modernbert_base.poem")
        .live_parts(&src)
        .unwrap_err();
    assert!(format!("{why:#}").contains("decoder.bias"), "{why:#}");
}

#[test]
fn a_program_of_another_width_is_caught() {
    let why = gate(
        "modernbert-base-bf16-kv-bf16",
        "modernbert_large.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let dir = Scratch::new("modernbert-wide");
    let name = "model.layers.2.mlp.Wo.weight";
    let src = modernbert_checkpoint_with(dir.path(), &BASE, "F32", true, |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![768, 1153];
    });
    let why = gate(
        "modernbert-base-bf16-kv-bf16",
        "modernbert_base.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'layers.2.mlp.wo'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_an_8_bit_deployment_is_caught() {
    let dir = Scratch::new("modernbert-stored-otherwise");
    let src = modernbert_checkpoint(dir.path(), &BASE, "BF16", true);
    gate_as_stored(
        "modernbert-base-u8g64-kv-bf16",
        "modernbert_base.poem",
        &src,
        None,
    )
    .unwrap_err();
}
