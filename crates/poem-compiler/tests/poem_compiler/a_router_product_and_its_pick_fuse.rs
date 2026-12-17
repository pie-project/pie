use std::collections::BTreeMap;

use poem_ir::{Linear, Operation, Platform, RouteScore, Trace};

fn has_route_cover(c: &poem_ir::Cover) -> bool {
    c.candidates.iter().any(|cand| {
        cand.call
            .as_ref()
            .is_some_and(|b| b.symbol == "fused.matmul_moe_route")
    })
}

/// The routes a trace picks off its logits by score (uncovered), its hashed
/// ones, and its covered router products.
fn routes(trace: &Trace) -> (usize, usize, usize) {
    let mut covered_nodes = vec![false; trace.nodes.len()];
    let mut fused = 0usize;
    for c in &trace.covers {
        if has_route_cover(c) {
            fused += 1;
            for i in c.span.start..c.span.end {
                covered_nodes[i as usize] = true;
            }
        }
    }
    let (mut scored, mut hashed) = (0, 0);
    for (i, node) in trace.nodes.iter().enumerate() {
        if covered_nodes[i] {
            continue;
        }
        match &node.op {
            Operation::Linear(Linear::MoeRoute {
                score: RouteScore::Hash { .. },
                ..
            }) => hashed += 1,
            Operation::Linear(Linear::MoeRoute {
                score:
                    RouteScore::Softmax | RouteScore::Sigmoid { .. } | RouteScore::SqrtSoftplus { .. },
                ..
            }) => scored += 1,
            _ => {}
        }
    }
    (scored, hashed, fused)
}

#[test]
fn a_router_product_and_its_pick_fuse() {
    let catalog = poem_compiler::kernels::catalog_for_symbols(&["fused.matmul_moe_route"]);
    let mut hashed_kept = 0;
    let mut widest = 0;
    let v4 = [
        "deepseek_v4_flash-bf16-mxfp4-kv-bf16@experts=mxfp4",
        "deepseek_v4_pro-bf16-mxfp4-kv-bf16@experts=mxfp4",
        "deepseek_v41_flash-u4g64-mxfp4-kv-bf16@proj=u4g64,dense=u4g64,experts=mxfp4,table=mxfp8",
    ]
    .map(poem_compiler::testing::deployment);
    let of = |package: &str| {
        poem_compiler::catalog::deployments()
            .filter(move |d| d.origin_name() == package)
            .cloned()
            .collect::<Vec<_>>()
    };
    for (package, deployments) in [
        ("DeepSeek-V4", v4.to_vec()),
        ("qwen3_moe", of("qwen3_moe")),
        ("kimi_k3", of("kimi_k3")),
    ] {
        let mut rows = 0;
        for d in deployments {
            let Ok(trace) = d.try_trace(Platform::Cuda) else {
                continue;
            };
            let (scored, hashed, _) = routes(&trace);
            let fused =
                poem_compiler::fuse::select::annotate_specs(trace, &catalog, &BTreeMap::new());
            assert_eq!(
                routes(&fused),
                (0, hashed, scored),
                "{}: every scored route forms a cover, no hashed one",
                d.name
            );
            if let Err(faults) = poem_ir::check(&fused) {
                panic!("{}: {faults:?}", d.name);
            }
            hashed_kept += hashed;
            widest = fused
                .covers
                .iter()
                .filter(|c| has_route_cover(c))
                .filter_map(|c| {
                    fused.nodes[c.span.start as usize..c.span.end as usize]
                        .iter()
                        .find_map(|n| match &n.op {
                            Operation::Linear(Linear::MoeRoute { experts, .. }) => Some(*experts),
                            _ => None,
                        })
                })
                .fold(widest, u32::max);
            rows += usize::from(scored > 0);
        }
        assert!(rows > 0, "{package} states a routed row");
    }
    assert!(hashed_kept > 0, "DeepSeek-V4's hashed layers stay apart");
    assert_eq!(
        widest, 896,
        "Kimi-K3's router is formed past the kernel's 512"
    );
}
