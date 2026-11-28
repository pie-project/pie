use poem_ir::{Binding, Linear, Operation, Piepack, Platform};

/// How a mega-MoE folds its routes: the weights first (the GLU takes them,
/// the shared row added) or the weighted sum.
#[derive(Debug, PartialEq)]
enum Fold {
    First { shared: bool },
    Weighted,
}

fn folds(trace: &poem_ir::Trace, pack: &Piepack) -> Vec<Fold> {
    let mega_id = pack.by_symbol("fused.moe_mega").map(|b| b.id);
    trace
        .covers
        .iter()
        .filter(|c| {
            c.candidates
                .iter()
                .any(|cand| mega_id.is_some_and(|id| cand.binding == Binding::Pack(id)))
        })
        .map(|c| {
            let slice = &trace.nodes[c.span.start as usize..c.span.end as usize];
            let (glu_len, glu) = poem_ir::decode_glu_prefix(&slice[1..], &trace.values)
                .unwrap_or_else(|| panic!("a mega-MoE has no GLU: {slice:?}"));
            match (glu.weights, &slice[1 + glu_len + 1].op) {
                (
                    Some(_),
                    Operation::Linear(Linear::MoeCombine {
                        weights: None,
                        shared,
                        ..
                    }),
                ) => Fold::First {
                    shared: shared.is_some(),
                },
                (
                    None,
                    Operation::Linear(Linear::MoeCombine {
                        weights: Some(_),
                        shared: None,
                        ..
                    }),
                ) => Fold::Weighted,
                other => panic!("a mega-MoE folds as no kernel does: {other:?}"),
            }
        })
        .collect()
}

/// Every routed MLP of a row whose banks the mega-MoE takes lands as one cover,
/// ahead of the grouped experts that would take it otherwise; and the trace checks.
#[test]
fn a_routed_mlp_lands_as_one_mega_moe() {
    let rules = poem_compiler::fuse::rules::forming(&[
        "fused.moe_mega",
        "fused.moe_experts",
        "fused.moe_select_glu",
    ]);
    let pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter());
    for (deployment, fold) in [
        (
            "dsv4-flash-fp8b128a8-mxfp4a8-kv-bf16",
            Fold::First { shared: true },
        ),
        (
            "dsv4-flash-mini-fp8b128a8-mxfp4a8-kv-e4m3",
            Fold::First { shared: true },
        ),
        ("dsv4-flash-bf16-kv-bf16", Fold::Weighted),
        ("glm47-bf16-kv-bf16", Fold::Weighted),
    ] {
        let row = poem_compiler::catalog::deployment(deployment)
            .unwrap_or_else(|| panic!("the catalog states {deployment}"));
        let trace = row.trace(Platform::Cuda);
        let layers = trace
            .nodes
            .iter()
            .filter(|node| matches!(node.op, Operation::Linear(Linear::MoeCombine { .. })))
            .count();
        let fused = poem_compiler::fuse::cover::annotate_rules(trace, rules.iter(), &pack);
        assert!(layers > 0, "{deployment}: a routed MLP");
        let landed = folds(&fused, &pack);
        assert_eq!(landed.len(), layers, "{deployment}: every routed MLP");
        assert!(
            landed.iter().all(|f| *f == fold),
            "{deployment}: {landed:?}"
        );
        if let Err(faults) = poem_ir::check(&fused) {
            panic!("{deployment}: {faults:?}");
        }
    }
}

/// A bank the mega-MoE does not take (DeepSeek-V4's MXFP4 experts against
/// bf16 rows, GLM's NVFP4 against NVFP4) is left to the grouped experts.
#[test]
fn a_bank_the_mega_moe_does_not_take_stays_with_the_grouped_experts() {
    let rules = poem_compiler::fuse::rules::forming(&["fused.moe_mega", "fused.moe_experts"]);
    let pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter());
    let experts_id = pack.by_symbol("fused.moe_experts").map(|b| b.id);
    for deployment in [
        "dsv4-flash-bf16-mxfp4-kv-bf16",
        "glm47-bf16-nvfp4a4-nvfp4-kv-bf16",
    ] {
        let row = poem_compiler::catalog::deployment(deployment)
            .unwrap_or_else(|| panic!("the catalog states {deployment}"));
        let fused = poem_compiler::fuse::cover::annotate_rules(
            row.trace(Platform::Cuda),
            rules.iter(),
            &pack,
        );
        assert!(folds(&fused, &pack).is_empty(), "{deployment}");
        assert!(
            fused.covers.iter().any(|c| c
                .candidates
                .iter()
                .any(|cand| experts_id.is_some_and(|id| cand.binding == Binding::Pack(id)))),
            "{deployment}"
        );
    }
}
