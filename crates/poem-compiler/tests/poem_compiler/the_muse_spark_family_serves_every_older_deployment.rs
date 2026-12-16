//! The Muse Spark family's closure: every older deployment of the `muse_spark`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`). An all-bf16 deployment is gated over a fixture
//! of its release (a transformers checkpoint), which it also serves as
//! stored (`gate_as_stored`). A quantized one reads its experts only from a
//! release that stores them quantized (NVFP4 codes stacked under
//! `gate_up_proj`, Quark's MXFP4 planes, MLX's 4-bit legs), never a bf16
//! one, in the older package as in the program: no fixture here spells
//! those, so it is gated over its trace alone.

use crate::equivalence::diffusion::{
    Faults, each_fault_is_caught, muse_spark_release, serve_every,
};
use crate::equivalence::{gate_with, serves_release};

/// Each size's model id and the entry serving it.
const MOVED: &[(&str, &str)] = &[
    ("muse-spark-open", "muse_spark_open.poem"),
    ("muse-spark-open-mini-l8", "muse_spark_open_mini_l8.poem"),
    ("muse-spark-open-mini-l4", "muse_spark_open_mini_l4.poem"),
];

#[test]
fn every_older_deployment_is_served_by_its_size_s_program() {
    let served = serve_every("muse_spark", MOVED, |d, dir| {
        let bf16 = (d.deploy.weights.iter()).all(|w| w.dtype == poem::Dtype::Bf16);
        bf16.then(|| muse_spark_release(&d.name).write(dir))
    });
    assert_eq!(served, (11, 3, 2));
}

#[test]
fn each_minimum_fault_is_caught() {
    each_fault_is_caught(&Faults {
        bf16: (
            "muse-spark-open-mini-l4-bf16-kv-bf16",
            "muse_spark_open_mini_l4.poem",
        ),
        other_size: "muse-spark-open-bf16-kv-bf16",
        u4: Some((
            "muse-spark-open-mini-l4-u4g64-kv-bf16",
            "muse_spark_open_mini_l4.poem",
            "muse-spark-open-mini-l4-bf16-kv-bf16",
        )),
        release: muse_spark_release,
        weight: "model.language_model.layers.0.self_attn.k_proj.weight",
    });
}

/// The experts' activations quantized where the deployment reads them as
/// they are, and read as they are where it quantizes them.
#[test]
fn activations_quantized_otherwise_than_the_deployment_are_caught() {
    let entry = "muse_spark_open.poem";
    let act = poem_ir::ActQuant::Nvfp4;
    let why = gate_with(
        "muse-spark-open-bf16-nvfp4a4-kv-bf16",
        entry,
        None,
        None,
        |k| assert_eq!(k.act.remove("experts"), Some(act)),
    )
    .unwrap_err();
    assert!(why.contains(entry), "{why}");
    let why = gate_with(
        "muse-spark-open-bf16-nvfp4-kv-bf16",
        entry,
        None,
        None,
        |k| assert_eq!(k.act.insert("experts".into(), act), None),
    )
    .unwrap_err();
    assert!(why.contains(entry), "{why}");
}

/// The quantized releases as they are published: unsloth's NVFP4 (experts
/// stacked a bank at a time) and Quark's MXFP4 (a plane an expert).
#[test]
fn the_quantized_releases_are_served_as_stored() {
    const ENTRY: &str = "muse_spark_open.poem";
    let nvfp4 = [
        "muse-spark-open-bf16-nvfp4-kv-bf16",
        "muse-spark-open-bf16-nvfp4a4-kv-bf16",
        "muse-spark-open-bf16-nvfp4a4-kv-e4m3",
    ];
    serves_release("muse-spark-open-nvfp4", ENTRY, &nvfp4, None);
    let mxfp4 = ["muse-spark-open-bf16-mxfp4-kv-bf16"];
    serves_release("muse-spark-open-quark-mxfp4", ENTRY, &mxfp4, None);
}
