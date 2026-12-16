//! The Muse Spark family's closure: every older deployment of the `muse_spark`
//! package is served by the program of its size, gated weight by weight
//! (`gate`) and, for a single-dtype one, imported to its one dtype as its
//! target (`gate_by_target`). An all-bf16 deployment is gated over a fixture
//! of its release (a transformers checkpoint), which it also serves as
//! stored (`gate_as_stored`). A quantized one reads its experts only from a
//! release that stores them quantized (NVFP4 codes stacked under
//! `gate_up_proj`, Quark's MXFP4 planes, MLX's 4-bit legs), never a bf16
//! one, in the older package as in the program: it is gated over its trace, and
//! the NVFP4 miniature over a release spelled as the published one is. The
//! published releases themselves are read whole by the ignored test.

use crate::equivalence::diffusion::{
    Faults, Tensors, each_fault_is_caught, muse_spark_release, serve_every,
};
use crate::equivalence::quant::{spelled_as, stacked_nvfp4};
use crate::equivalence::{Scratch, gate, gate_as_stored, gate_with, retired, serves_release};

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
        |k| assert_eq!(k.act.get_or_insert_default().remove("experts"), Some(act)),
    )
    .unwrap_err();
    assert!(why.contains(entry), "{why}");
    let why = gate_with(
        "muse-spark-open-bf16-nvfp4-kv-bf16",
        entry,
        None,
        None,
        |k| {
            assert_eq!(
                k.act.get_or_insert_default().insert("experts".into(), act),
                None
            )
        },
    )
    .unwrap_err();
    assert!(why.contains(entry), "{why}");
}

/// The miniature keeping its experts NVFP4, over its release spelled as
/// unsloth's: each layer's bank stacked, the layers the deployment keeps
/// bf16 stored so.
#[test]
fn a_release_s_nvfp4_experts_are_served_as_stored() {
    const ENTRY: &str = "muse_spark_open_mini_l8.poem";
    for name in [
        "muse-spark-open-mini-l8-bf16-nvfp4-kv-bf16",
        "muse-spark-open-mini-l8-bf16-nvfp4a4-kv-bf16",
        "muse-spark-open-mini-l8-bf16-nvfp4a4-kv-e4m3",
    ] {
        let older = retired::older(name).unwrap_or_else(|e| panic!("{e}"));
        let held = older.knobs().unwrap_or_else(|e| panic!("{e}")).precisions;
        let quantized = |layer: &str| {
            held.get(&format!("layers.{layer}.mlp.down"))
                .is_some_and(|p| p.dtype == poem::Dtype::Nvfp4)
        };
        let mut tensors = stacked_nvfp4(muse_spark_release(name).0, |tensor| {
            let rest = tensor.strip_prefix("model.language_model.layers.")?;
            let (layer, leaf) = rest.split_once('.')?;
            let legs = match leaf {
                "mlp.experts.gate_up_proj" => 2,
                "mlp.experts.down_proj" => 1,
                _ => return None,
            };
            quantized(layer).then_some(legs)
        });
        assert!(tensors.iter().any(|t| t.2 == "U8"), "{name}");
        spelled_as(&mut tensors, "muse-spark-open-nvfp4");
        let dir = Scratch::new(name);
        let src = Tensors(tensors).write(dir.path());
        for alike in [
            gate(name, ENTRY, Some(&src), None),
            gate_as_stored(name, ENTRY, &src, None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{e}"));
            assert!(alike.contract, "{name}: {alike:?}");
        }
    }
}

/// The quantized releases as they are published: unsloth's NVFP4 (experts
/// stacked a bank at a time) and Quark's MXFP4 (a plane an expert).
#[test]
#[ignore = "reads release-size checkpoints, minutes and gigabytes each: run with --ignored"]
fn the_published_releases_are_served_as_stored() {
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
