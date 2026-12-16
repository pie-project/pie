//! Muse-Spark-Open-NVFP4 (unsloth's) stacks each layer's routed experts a
//! bank at a time, gate's rows then up's under `experts.gate_up_proj`.
//! Imported as it is stored (`ztensor import` naming no precision), each
//! entry reading it keeps the experts NVFP4 whether or not the compiler joins
//! gate and up: unjoined, each leg is its rows of the stack, its codes, its
//! scales a 16 and its tensor scale. Checked for each entry: the release,
//! and its miniatures cut to eight and to four layers.

use crate::equivalence::Scratch;
use crate::equivalence::diffusion::{Tensors, muse_spark_release};
use crate::equivalence::quant::{spelled_as, stacked_nvfp4};
use crate::release_values::{contract_as_stored, planned_as_stored};

/// Each entry, the deployment whose release fixture it reads, its depth, and
/// whether a layer's experts are stored quantized (all but those the
/// release keeps bf16).
const ENTRIES: [(&str, &str, u32); 3] = [
    (
        "muse_spark_open.poem",
        "muse-spark-open-bf16-nvfp4-kv-bf16",
        62,
    ),
    (
        "muse_spark_open_mini_l8.poem",
        "muse-spark-open-mini-l8-bf16-nvfp4-kv-bf16",
        8,
    ),
    (
        "muse_spark_open_mini_l4.poem",
        "muse-spark-open-mini-l4-bf16-kv-bf16",
        4,
    ),
];

#[test]
fn each_entry_imports_the_nvfp4_release_as_stored() {
    for (entry, deployment, layers) in ENTRIES {
        let mut tensors = stacked_nvfp4(muse_spark_release(deployment).0, |tensor| {
            let rest = tensor.strip_prefix("model.language_model.layers.")?;
            match rest.split_once('.')?.1 {
                "mlp.experts.gate_up_proj" => Some(2),
                "mlp.experts.down_proj" => Some(1),
                _ => None,
            }
        });
        spelled_as(&mut tensors, "muse-spark-open-nvfp4");
        let dir = Scratch::new(&format!("muse-nvfp4-{layers}"));
        Tensors(tensors).write(dir.path());
        // each entry reads its release whole
        let cut = None::<u32>;
        let contract = contract_as_stored(entry, cut, dir.path())
            .unwrap_or_else(|why| panic!("`{entry}` refuses the NVFP4 release: {why}"));
        let nvfp4 = |name: &str| {
            contract
                .tensors
                .iter()
                .find(|t| t.name == name)
                .map(|t| format!("{:?}", t.encoding))
        };
        for l in 0..layers {
            let joined = nvfp4(&format!("layers.{l}.mlp.gate_up"));
            let legs = [
                nvfp4(&format!("layers.{l}.mlp.gate")),
                nvfp4(&format!("layers.{l}.mlp.up")),
            ];
            let held = joined.into_iter().chain(legs.into_iter().flatten());
            let held: Vec<String> = held.collect();
            assert!(
                !held.is_empty() && held.iter().all(|e| e.contains("Nvfp4")),
                "`{entry}`: layer {l}'s gate and up are held {held:?}"
            );
        }
        planned_as_stored(entry, cut, dir.path())
            .unwrap_or_else(|why| panic!("`{entry}`'s import of the NVFP4 release plans: {why}"));
    }
}
