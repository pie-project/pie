use std::collections::BTreeMap;

use poem_ir::{Fault, Platform};

use crate::common::catalog_sample_tests;

const PLATFORMS: [Platform; 2] = [Platform::Cuda, Platform::Metal];

catalog_sample_tests! {
    check_traces, &PLATFORMS;
    catalog_sample_cuda_fused_order_0 => (Platform::Cuda, 0, 2),
    catalog_sample_cuda_fused_order_1 => (Platform::Cuda, 1, 2),
    catalog_sample_metal_fused_order_0 => (Platform::Metal, 0, 2),
    catalog_sample_metal_fused_order_1 => (Platform::Metal, 1, 2),
}

/// Full sweep over every row and split the catalog builds.
#[test]
#[ignore = "every row: the nightly sweep"]
fn every_fused_trace_keeps_its_order_every_row() {
    check_traces(poem_compiler::catalog::every(), &PLATFORMS);
}

/// Built-in patterns preserve value definition order and laminar covers.
fn check_traces(
    rows: impl Iterator<Item = &'static poem_compiler::catalog::Deployment>,
    platforms: &[Platform],
) {
    let catalog = poem_compiler::kernels::all_catalog();
    let rows: Vec<_> = rows.collect();
    let mut broken = Vec::new();
    for &platform in platforms {
        broken.extend(
            crate::common::sweep_each(&rows, platform, |deployment, trace| {
                let mut broken = Vec::new();
                let fused =
                    poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
                if let Err(e) = poem_ir::cover::verify_laminar(&fused.covers, fused.nodes.len()) {
                    broken.push(format!("{} on {platform:?}: laminar {e}", deployment.name));
                }
                if let Err(faults) = poem_ir::check(&fused) {
                    broken.extend(
                        faults
                            .into_iter()
                            .filter(|fault| {
                                matches!(
                                    fault,
                                    Fault::UseBeforeDef { .. }
                                        | Fault::PhantomDef { .. }
                                        | Fault::DoubleOutput { .. }
                                        | Fault::ForeignOutput { .. }
                                        | Fault::DefNodeOutOfRange { .. }
                                        | Fault::OutOfRange { .. }
                                )
                            })
                            .map(|fault| format!("{} on {platform:?}: {fault}", deployment.name)),
                    );
                }
                broken
            })
            .into_iter()
            .flatten(),
        );
    }
    assert!(broken.is_empty(), "{}", broken.join("\n"));
}

/// A catalog model's pattern forms a cover on every layer it appears in,
/// keeping all primitive ops intact.
#[test]
fn catalog_models_fold_their_patterns_on_every_layer() {
    let count = |t: &poem_ir::Trace, op: &str| {
        if op == "elemwise.res_blend" {
            let mut n = 0;
            let mut i = 0;
            while i < t.nodes.len() {
                if let Some((len, _)) = poem_ir::decode_res_blend_prefix(&t.nodes[i..]) {
                    n += 1;
                    i += len;
                } else {
                    i += 1;
                }
            }
            return n;
        }
        if op == "gather.split_qkv" {
            return t
                .nodes
                .iter()
                .filter(|node| {
                    matches!(
                        &node.op,
                        poem_ir::Operation::Gather(poem_ir::Gather::SplitCols { outs, .. })
                            if outs.len() == 3
                    )
                })
                .count();
        }
        t.nodes
            .iter()
            .filter(|node| poem_ir::Operands::name(&node.op) == op)
            .count()
    };
    for (deployment, unfused, kernels, landed) in [
        (
            "gemma4-31b-bf16-kv-bf16",
            "gather.split_qkv",
            &["fused.qkv_fused_qknorm_rope_vnorm_write"][..],
            "fused.qkv_fused_qknorm_rope_vnorm_write",
        ),
        (
            "kimik3-l4-bf16-mxfp4a8-kv-bf16",
            "attn.mla_paged",
            &["fused.mla_prefill_expanded"][..],
            "fused.mla_prefill_expanded",
        ),
        (
            "kimik3-l4-bf16-mxfp4a8-kv-bf16",
            "elemwise.res_blend",
            &["fused.res_blend_rmsnorm"][..],
            "fused.res_blend_rmsnorm",
        ),
    ] {
        let trace = poem_compiler::catalog::deployment(deployment)
            .unwrap_or_else(|| panic!("the catalog states {deployment}"))
            .trace(Platform::Cuda);
        let layers = count(&trace, unfused);
        let catalog = poem_compiler::kernels::catalog_for_symbols(kernels);
        let fused = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
        assert!(layers > 0, "{deployment}: {unfused}");
        let covered = fused
            .covers
            .iter()
            .filter(|c| {
                c.candidates
                    .iter()
                    .any(|cand| cand.call.as_ref().is_some_and(|b| b.symbol == landed))
            })
            .count();
        assert_eq!(
            (count(&fused, unfused), covered),
            (layers, layers),
            "{deployment}: {landed} (primitives kept, covers formed)"
        );
    }
}
