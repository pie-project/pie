#![cfg(target_vendor = "apple")]

use crate::a_scattered_pool_serves_the_same_logits::{Load, fixture_from};
use poem::{Dtype, Platform};

/// A load of a benchmark catalog model on a device whose committed profile
/// states its `kernel.dense` curves (Apple M5 Max) reads them under their
/// keys and times no curve: no user file (`profiles: None`) and measuring
/// on, its dense ladder is the committed curves' alone, the same each load.
/// Nor does it serve a `[rates]` key by a figure stored under a stale key
/// (a kernel's code changed since it was measured), which this engine
/// keeps until the next export: every committed rate is under the current
/// kernels' code.
/// Qwen3.5-0.8B and -4B, Gemma 3 1B and Qwen3-1.7B at four layers, packed
/// as an import lays a served artifact: every matrix shape of the served
/// model.
#[test]
fn a_catalog_load_times_no_dense_curve() {
    let _device = crate::device_alone();
    let Ok(device) = backend_metal::device::Context::bind() else {
        return;
    };
    if device.name() != "Apple M5 Max" {
        eprintln!("skipping: the committed curves are Apple M5 Max's");
        return;
    }
    drop(device);
    for model in [
        "qwen35(layers=4,size=d0p8b)",
        "qwen35(layers=4,size=d4b)",
        "gemma3(layers=4,size=1b)",
        "qwen3(layers=4,size=1p7b)",
    ] {
        let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
        let trace = poem_compiler::catalog::traced(model, &deploy, model, Platform::Metal)
            .unwrap_or_else(|why| panic!("`{model}` traces: {}", why.0));
        let shape = poem_compiler::pack::shape(&trace);
        let fixture = fixture_from(poem_compiler::pack::pack_as(trace, &shape), model);
        let shell = Load::default()
            .boot(&fixture)
            .unwrap_or_else(|why| panic!("`{model}` loads: {why}"));
        let tuned = shell.tuning().profile().tuned();
        assert!(
            !tuned.timed.iter().any(|t| t.starts_with("dense curves")),
            "`{model}`: the load timed {:?}",
            tuned.timed
        );
        let stale = tuned.rates.stale.as_deref();
        assert!(
            stale.is_none(),
            "`{model}`: the load serves by figures stored under a stale key: launch_ns {:?}, \
             few_row_tflops {:?}, workgroups_per_core {:?}",
            stale.and_then(|s| s.launch_ns),
            stale.and_then(|s| s.few_row_tflops),
            stale.and_then(|s| s.workgroups_per_core),
        );
    }
}
