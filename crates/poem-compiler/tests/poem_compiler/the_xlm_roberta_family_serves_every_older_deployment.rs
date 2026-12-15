//! The XLM-RoBERTa family's closure: every older deployment of the
//! `xlm_roberta` package (BGE-M3 with its ColBERT and sparse parts or
//! without, E5, the reranker) is served by the program of its size, gated
//! weight by weight (`gate`) and imported to its one dtype
//! (`gate_by_target`) over a fixture of its release (f32, as each ships),
//! and served as stored (`gate_as_stored`, its bf16 deployments) over the
//! release re-saved at bf16 and over the release's own f32, whose wide
//! tensors a load reads over.

use crate::equivalence::encoders::{
    XlmRoberta, xlm_roberta_checkpoint, xlm_roberta_checkpoint_with,
};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_by_target, gate_with, models};

const BGE_M3: XlmRoberta = XlmRoberta {
    vocab: 250_002,
    hidden: 1024,
    layers: 24,
    inter: 4096,
    max_pos: 8194,
    labels: None,
    colbert: true,
    sparse: true,
};

const E5_LARGE: XlmRoberta = XlmRoberta {
    max_pos: 514,
    colbert: false,
    sparse: false,
    ..BGE_M3
};

const RERANKER: XlmRoberta = XlmRoberta {
    labels: Some(1),
    colbert: false,
    sparse: false,
    ..BGE_M3
};

const MINI: XlmRoberta = XlmRoberta {
    vocab: 4096,
    hidden: 256,
    layers: 2,
    inter: 512,
    max_pos: 514,
    labels: None,
    colbert: false,
    sparse: false,
};

const SIZES: [(&str, &str, XlmRoberta); 4] = [
    ("bge-m3", "bge_m3.poem", BGE_M3),
    (
        "multilingual-e5-large",
        "multilingual_e5_large.poem",
        E5_LARGE,
    ),
    ("bge-reranker-v2-m3", "bge_reranker_v2_m3.poem", RERANKER),
    (
        "xlm-roberta-embed-mini",
        "xlm_roberta_embed_mini.poem",
        MINI,
    ),
];

fn program(entry: &str) -> poem::star::Program {
    poem::star::Program::open(&poem::star::Source::dir(models()), entry).unwrap()
}

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for (id, entry, c) in SIZES {
        let dir = Scratch::new("xlm-roberta");
        let src = xlm_roberta_checkpoint(dir.path(), &c, "F32");
        let bf16_dir = Scratch::new("xlm-roberta-bf16");
        let bf16 = xlm_roberta_checkpoint(bf16_dir.path(), &c, "BF16");
        let mut served = 0;
        for d in poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.origin_name() == "xlm_roberta" && d.model.id == id)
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
        .filter(|d| d.origin_name() == "xlm_roberta")
        .count();
    assert_eq!(weighed, all);
    assert_eq!((weighed, targeted, stored), (9, 9, 5));
}

#[test]
fn bge_m3_s_heads_are_parts_its_checkpoint_holds_or_not() {
    let dir = Scratch::new("xlm-roberta-heads");
    let src = xlm_roberta_checkpoint(dir.path(), &BGE_M3, "F32");
    let live = program("bge_m3.poem").live_parts(&src).unwrap();
    assert_eq!(live.into_iter().collect::<Vec<_>>(), ["colbert", "sparse"]);
    // Its encoder alone, as the release's `model.safetensors` holds it: both cut.
    let dir = Scratch::new("xlm-roberta-bare");
    let bare = XlmRoberta {
        colbert: false,
        sparse: false,
        ..BGE_M3
    };
    let src = xlm_roberta_checkpoint(dir.path(), &bare, "F32");
    assert!(program("bge_m3.poem").live_parts(&src).unwrap().is_empty());
    let alike = gate("bge-m3-bf16-kv-bf16", "bge_m3.poem", Some(&src), None)
        .unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract);
}

#[test]
fn a_part_served_otherwise_than_the_deployment_is_caught() {
    let why = gate_with("bge-m3-bf16-kv-bf16", "bge_m3.poem", None, None, |knobs| {
        knobs.parts = Some(["colbert".to_string()].into())
    })
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
    let why = gate_with(
        "bge-m3-colbert-sparse-bf16-kv-bf16",
        "bge_m3.poem",
        None,
        None,
        |knobs| knobs.parts = Some(["sparse".to_string()].into()),
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_holding_half_a_part_is_refused() {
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

#[test]
fn a_program_of_another_size_is_caught() {
    // E5's 512 positions are no BGE-M3's 8192.
    let why = gate(
        "bge-m3-bf16-kv-bf16",
        "multilingual_e5_large.poem",
        None,
        None,
    )
    .unwrap_err();
    assert!(why.contains("differs"), "{why}");
}

#[test]
fn a_checkpoint_one_width_off_is_caught_by_its_tensor() {
    let dir = Scratch::new("xlm-roberta-wide");
    let name = "roberta.encoder.layer.3.output.dense.weight";
    let src = xlm_roberta_checkpoint_with(dir.path(), &RERANKER, "F32", |tensors| {
        let t = tensors.iter_mut().find(|t| t.0 == name).unwrap();
        t.1 = vec![1024, 4097];
    });
    let why = gate(
        "bge-reranker-v2-m3-bf16-kv-bf16",
        "bge_reranker_v2_m3.poem",
        Some(&src),
        None,
    )
    .unwrap_err();
    // The contract catches it at the leaf the tensor feeds.
    assert!(
        why.contains("'layers.3.fc2.w'") && why.contains("declares shape"),
        "{why}"
    );
}

#[test]
fn a_bf16_checkpoint_served_as_stored_by_an_8_bit_deployment_is_caught() {
    let dir = Scratch::new("xlm-roberta-stored-otherwise");
    let src = xlm_roberta_checkpoint(dir.path(), &E5_LARGE, "BF16");
    gate_as_stored(
        "multilingual-e5-large-u8g64-kv-bf16",
        "multilingual_e5_large.poem",
        &src,
        None,
    )
    .unwrap_err();
}
