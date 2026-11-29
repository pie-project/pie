use poem_ir::{Binding, Fault, Platform};

/// Every rule run over every catalog trace leaves a trace whose values are
/// each written by the op that claims them, read only after it, and whose
/// laminar cover tree verifies cleanly.
#[test]
fn every_fused_trace_keeps_its_order() {
    let rules = poem_compiler::fuse::rules::all();
    let cuda_pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter());
    let metal_pack = poem_compiler::fuse::cover::compile_pack("metal", rules.iter());
    let mut broken = Vec::new();
    for deployment in poem_compiler::catalog::deployments().chain(poem_compiler::catalog::splits())
    {
        for (platform, pack) in [(Platform::Cuda, &cuda_pack), (Platform::Metal, &metal_pack)] {
            let fused = poem_compiler::fuse::cover::annotate_rules(
                deployment.trace(platform),
                rules.iter(),
                pack,
            );
            if let Err(e) = poem_ir::cover::verify_laminar(&fused.covers, fused.nodes.len()) {
                broken.push(format!("{} on {platform:?}: laminar {e}", deployment.name));
            }
            let Err(faults) = poem_ir::check(&fused) else {
                continue;
            };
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
            "attn.mla_prefill",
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
        let rules = poem_compiler::fuse::rules::forming(kernels);
        let pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter());
        let sym_id = pack.by_symbol(landed).map(|b| b.id);
        let fused = poem_compiler::fuse::cover::annotate_rules(trace, rules.iter(), &pack);
        assert!(layers > 0, "{deployment}: {unfused}");
        let covered = fused
            .covers
            .iter()
            .filter(|c| {
                c.candidates
                    .iter()
                    .any(|cand| sym_id.is_some_and(|id| cand.binding == Binding::Pack(id)))
            })
            .count();
        assert_eq!(
            (count(&fused, unfused), covered),
            (layers, layers),
            "{deployment}: {landed} (primitives kept, covers formed)"
        );
    }
}
