use poem_ir::{Binding, Linear, Operation, Piepack, Platform, RouteScore, Trace};

/// The routes a trace picks off its logits by score (uncovered), its hashed
/// ones, and its covered router products.
fn routes(trace: &Trace, pack: &Piepack) -> (usize, usize, usize) {
    let route_id = pack.by_symbol("fused.matmul_moe_route").map(|b| b.id);
    let mut covered_nodes = vec![false; trace.nodes.len()];
    let mut fused = 0usize;
    for c in &trace.covers {
        if c.candidates
            .iter()
            .any(|cand| route_id.is_some_and(|id| cand.binding == Binding::Pack(id)))
        {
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
    let rules = poem_compiler::fuse::rules::forming(&["fused.matmul_moe_route"]);
    let pack = poem_compiler::fuse::cover::compile_pack("cuda", rules.iter());
    let route_id = pack.by_symbol("fused.matmul_moe_route").map(|b| b.id);
    let mut hashed_kept = 0;
    let mut widest = 0;
    for package in ["deepseek_v4", "qwen3_moe", "kimi_k3"] {
        let mut rows = 0;
        for d in poem_compiler::catalog::deployments().filter(|d| d.package.name() == package) {
            let Ok(trace) = d.try_trace(Platform::Cuda) else {
                continue;
            };
            let (scored, hashed, _) = routes(&trace, &pack);
            let fused = poem_compiler::fuse::cover::annotate_rules(trace, rules.iter(), &pack);
            assert_eq!(
                routes(&fused, &pack),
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
                .filter(|c| {
                    c.candidates
                        .iter()
                        .any(|cand| route_id.is_some_and(|id| cand.binding == Binding::Pack(id)))
                })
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
