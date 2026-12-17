use std::collections::BTreeMap;

use poem::{Dtype, Precision};
use poem_ir::{ActQuant, Linear, Operation, Platform};

/// How a mega-MoE folds its routes: the weights first (the GLU takes them,
/// the shared row added) or the weighted sum.
#[derive(Debug, PartialEq)]
enum Fold {
    First { shared: bool },
    Weighted,
}

fn has_sym(cover: &poem_ir::Cover, sym: &str) -> bool {
    cover
        .candidates
        .iter()
        .any(|cand| cand.call.as_ref().is_some_and(|c| c.symbol == sym))
}

fn folds(trace: &poem_ir::Trace) -> Vec<Fold> {
    trace
        .covers
        .iter()
        .filter(|c| has_sym(c, "fused.moe_mega"))
        .map(|c| {
            let slice = &trace.nodes[c.span.start as usize..c.span.end as usize];
            let (glu_len, glu) = poem_ir::decode_glu_prefix(&slice[1..], &trace.values)
                .unwrap_or_else(|| panic!("a mega-MoE has no GLU: {slice:?}"));
            match (glu.weights, &slice[1 + glu_len + 1].op) {
                (
                    Some(_),
                    Operation::Linear(Linear::WeightedSum {
                        weights: None,
                        shared,
                        ..
                    }),
                ) => Fold::First {
                    shared: shared.is_some(),
                },
                (
                    None,
                    Operation::Linear(Linear::WeightedSum {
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
    let catalog = poem_compiler::kernels::catalog_for_symbols(&[
        "fused.moe_mega",
        "fused.moe_experts",
        "fused.moe_select_glu",
    ]);
    for (deployment, fold) in [
        (
            "deepseek4(size=v4_flash)-fp8b128a8-mxfp4a8-kv-bf16@proj=fp8b128a8,experts=mxfp4a8",
            Fold::First { shared: true },
        ),
        (
            "deepseek4(size=v4_flash_mini)-fp8b128a8-mxfp4a8-kv-e4m3@proj=fp8b128a8,experts=mxfp4a8",
            Fold::First { shared: true },
        ),
        ("deepseek4(size=v4_flash)-bf16-kv-bf16", Fold::Weighted),
        ("glm4(size=v47)-bf16-kv-bf16", Fold::Weighted),
    ] {
        let trace = poem_compiler::testing::deployment(deployment).trace(Platform::Cuda);
        let layers = trace
            .nodes
            .iter()
            .filter(|node| matches!(node.op, Operation::Linear(Linear::WeightedSum { .. })))
            .count();
        let fused = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
        assert!(layers > 0, "{deployment}: a routed MLP");
        let landed = folds(&fused);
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
    let catalog =
        poem_compiler::kernels::catalog_for_symbols(&["fused.moe_mega", "fused.moe_experts"]);
    for (stem, deployment, experts, act) in [
        (
            "deepseek4(size=v4_flash)",
            "deepseek4(size=v4_flash)-bf16-mxfp4-kv-bf16@experts=mxfp4",
            Dtype::Mxfp4,
            None,
        ),
        (
            "glm4(size=v47)",
            "glm4(size=v47)-bf16-nvfp4a4-kv-bf16",
            Dtype::Nvfp4,
            Some(ActQuant::Nvfp4),
        ),
    ] {
        // The program's own bf16 target, its routed experts held at
        // `experts` against `act`: a mix no one target spells.
        let deploy = poem_compiler::catalog::spelled_deploy(stem, "bf16-kv-bf16")
            .unwrap_or_else(|| panic!("`{stem}` spells bf16"));
        let target = poem_compiler::catalog::target(stem, deploy.clone())
            .unwrap_or_else(|why| panic!("{stem}: {}", why.0));
        let served = target.program().expect("a target is its program's");
        let mut knobs = served.knobs.clone();
        for (name, group) in served.program.groups() {
            if group == "experts" {
                knobs
                    .precisions
                    .insert(name.clone(), Precision::of(experts));
            }
        }
        // Exactly the mix's activations, not the model's statement.
        knobs.act = Some(
            act.map(|act| ("experts".to_string(), act))
                .into_iter()
                .collect(),
        );
        let trace = served
            .program
            .trace(deployment, Platform::Cuda, &knobs)
            .unwrap_or_else(|why| panic!("{deployment}: {why:#}"));
        let trace = poem_compiler::catalog::lowered(trace, &deploy)
            .unwrap_or_else(|why| panic!("{deployment}: {why}"));
        let fused = poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
        assert!(folds(&fused).is_empty(), "{deployment}");
        assert!(
            fused.covers.iter().any(|c| has_sym(c, "fused.moe_experts")),
            "{deployment}"
        );
    }
}
