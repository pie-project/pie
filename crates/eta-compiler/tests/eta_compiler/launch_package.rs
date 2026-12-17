use crate::msl_corpus::{
    GOLDEN_NAMES, extended_traces, golden_container, golden_served, synthetic_traces,
};
use eta_compiler::codegen::launch::LaunchStagePlan;
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;

fn bound_and_refused() -> (Vec<(String, Vec<LaunchStagePlan>)>, Vec<String>) {
    let mut out = Vec::new();
    let mut refused = Vec::new();
    let mut push = |name: &str, container, served: crate::msl_corpus::Served| {
        let Ok(bound) = served.bind(container) else {
            refused.push(name.to_string());
            return;
        };
        let stages = compile_bound(&bound);
        let package = eta_compiler::codegen::launch::build(&bound, &stages);
        out.push((name.to_string(), package.plans));
    };
    for name in GOLDEN_NAMES {
        push(name, golden_container(name), golden_served(name));
    }
    for (name, container, served) in synthetic_traces() {
        push(name, container, served);
    }
    (out, refused)
}

#[test]
fn every_plan_the_engine_receives_is_well_formed() {
    let (packages, refused) = bound_and_refused();
    let unexpected: Vec<&String> = refused.iter().filter(|n| !n.starts_with("neg_")).collect();
    assert!(
        unexpected.is_empty(),
        "these traces failed to bind and were skipped in silence: {unexpected:?}"
    );
    let negatives = GOLDEN_NAMES
        .iter()
        .filter(|n| n.starts_with("neg_"))
        .count()
        + synthetic_traces()
            .iter()
            .filter(|(n, _, _)| n.starts_with("neg_"))
            .count();
    assert_eq!(
        refused.len(),
        negatives,
        "{negatives} traces are written to be refused and {} were; a `neg_` \
         that binds is a refusal that stopped happening",
        refused.len()
    );
    let mut plans = 0usize;
    for (name, stage_plans) in &packages {
        for (index, plan) in stage_plans.iter().enumerate() {
            plans += 1;
            let id = format!("{name}#{index}");

            assert_eq!(
                plan.needs.grouped_valid,
                plan.error.is_empty(),
                "{id}: grouped-valid = {}, error = {:?}",
                plan.needs.grouped_valid,
                plan.error
            );

            for op in &plan.ops {
                assert!(
                    eta_ir::op::spec(op.tag).is_some(),
                    "{id}: lowered op tag {:#04x} is not in OP_TABLE",
                    op.tag
                );
            }
            assert_eq!(
                plan.ops.len(),
                plan.source_ops.len(),
                "{id}: {} ops but {} source-op lists",
                plan.ops.len(),
                plan.source_ops.len()
            );
            for region in plan.singleton.iter().chain(&plan.fused) {
                for node in &region.nodes {
                    assert!(
                        (*node as usize) < plan.ops.len(),
                        "{id}: region names node {node} of {} ops",
                        plan.ops.len()
                    );
                }
            }
            assert!(
                plan.singleton.iter().all(|region| region.order.is_empty()
                    && region.spent.is_empty()
                    && !region.splits_rows),
                "{id}: a singleton region carries answers no backend reads"
            );
            for binding in &plan.channel_bindings {
                assert!(
                    *binding != u32::MAX,
                    "{id}: an unbound channel slot reached the engine"
                );
            }
        }
    }
    assert!(
        plans >= 15,
        "only {plans} stage plans; the sweep is too thin to mean anything"
    );
}

/// Pins the emitted code and the parts of each launch package a backend reads
/// (only the number of singleton regions). A change meant to alter either
/// must update these digests.
#[test]
fn the_corpus_launches_and_emits_the_pinned_bytes() {
    let mut texts = [const { String::new() }; 4];
    let golden = GOLDEN_NAMES
        .iter()
        .map(|&name| (name, golden_container(name), golden_served(name)));
    for (_, container, served) in golden.chain(synthetic_traces()).chain(extended_traces()) {
        let Ok(bound) = served.bind(container) else {
            continue;
        };
        let stages = compile_bound(&bound);
        let mut launch = eta_compiler::codegen::launch::build(&bound, &stages);
        for plan in &mut launch.plans {
            texts[0] += &format!("{} singletons ", std::mem::take(&mut plan.singleton).len());
        }
        texts[0] += &format!("{launch:?}");
        for (text, &backend) in texts[1..].iter_mut().zip(Backend::ALL) {
            *text += &format!("{:?}", emit_program(backend, &stages, &bound));
        }
    }
    // The launch packages, then the CUDA, HIP and Metal code.
    let pinned = "2f68792c9d76854b b373057b1ed4735f 1ccbceaf7b82c6fb b2d3105a92d5b4cd";
    let digests = texts.map(|text| format!("{:016x}", eta_ir::fnv1a64(text.as_bytes())));
    assert_eq!(digests.join(" "), pinned);
}
