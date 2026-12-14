//! A pipeline stage reads only planes its whole model's import stores: the
//! stages are projected from the unlowered trace, so their legs join once,
//! as the import's did. Inkling-Small's attention joins `q`, `k` and `v`
//! and leaves `r_proj` apart; lowered twice, the joined `qkv` and `r_proj`
//! would join again into a plane no artifact holds.

use std::collections::BTreeSet;

use poem_compiler::project::{MeshPlan, project_all_stages};
use poem_ir::Platform;

#[test]
fn a_pipeline_stage_reads_only_planes_the_whole_model_stores() {
    let catalog = poem_compiler::catalog::repository();
    let dep = catalog
        .deployment("inkling-small-mini-l7-e8-bf16-u4g64-kv-bf16")
        .expect("the Inkling-Small miniature in the catalog");
    let whole = dep
        .package()
        .unwrap()
        .trace(&dep.model.id, &dep.deploy, &dep.name, Platform::Metal)
        .expect("trace the miniature");
    let lowered = poem_compiler::catalog::lowered(whole.clone(), &dep.deploy).expect("lower");
    let stored: BTreeSet<&str> = lowered.params.iter().map(|p| p.name.as_str()).collect();
    assert!(stored.contains("layers.0.q_proj_k_proj_v_proj"));
    assert!(stored.contains("layers.0.r_proj"));

    let stages = project_all_stages(&whole, &MeshPlan::new(2, 1, 1)).expect("pp=2 projects");
    assert_eq!(stages.len(), 2);
    for stage in &stages {
        let strays: Vec<&str> = (stage.trace.params.iter())
            .map(|p| p.name.as_str())
            .filter(|n| !stored.contains(n))
            .collect();
        assert!(
            strays.is_empty(),
            "stage {} reads planes the import never stores: {strays:?}",
            stage.stage.pp_stage
        );
    }

    // Lowered first, the stages join `qkv` with `r_proj` again.
    let twice = project_all_stages(&lowered, &MeshPlan::new(2, 1, 1)).expect("pp=2 projects");
    assert!(
        (twice.iter().flat_map(|s| &s.trace.params))
            .any(|p| p.name == "layers.0.q_proj_k_proj_v_proj_r_proj"),
        "a lowered trace lowered again joins its legs again"
    );
}

/// A stage holding an affine (u4g64) weight holds the planes stored beside
/// it (`.scales`, `.biases`) that no node reads on its own and a loader
/// pairs with the weight by name: DeepSeek-V4.1-Flash's miniature cut at a
/// layer boundary, each stage's weights with every plane the whole model's
/// lowering stores of them.
#[test]
fn a_pipeline_stage_holds_its_affine_weights_planes() {
    use poem_compiler::project::StageCut;

    let catalog = poem_compiler::catalog::repository();
    let dep = catalog
        .deployment("dsv41-flash-mini-u4g64-mxfp4-kv-bf16")
        .expect("the DeepSeek-V4.1-Flash miniature in the catalog");
    let whole = dep
        .package()
        .unwrap()
        .trace(&dep.model.id, &dep.deploy, &dep.name, Platform::Metal)
        .expect("trace the miniature");
    let lowered = poem_compiler::catalog::lowered(whole.clone(), &dep.deploy).expect("lower");
    let mesh = MeshPlan::new(2, 1, 1).with_stage_cuts(StageCut::Explicit(vec![(0, 4), (4, 8)]));
    let stages = project_all_stages(&whole, &mesh).expect("pp=2 projects");
    for stage in &stages {
        let held: BTreeSet<&str> = stage.trace.params.iter().map(|p| p.name.as_str()).collect();
        let missing: Vec<&str> = (stage.trace.params.iter())
            .flat_map(|p| {
                let stem = format!("{}.", p.name);
                (lowered.params.iter())
                    .map(|q| q.name.as_str())
                    .filter(move |q| q.starts_with(&stem))
            })
            .filter(|q| !held.contains(q))
            .collect();
        assert!(
            missing.is_empty(),
            "stage {} holds weights without their planes: {missing:?}",
            stage.stage.pp_stage
        );
        // Each plane lies right behind its weight, where a loader pairs it.
        let lead = poem_ir::residency::leads(&stage.trace);
        let strays: Vec<&str> = (stage.trace.params.iter().enumerate())
            .filter(|(at, p)| {
                [poem_ir::SCALES, poem_ir::BIASES]
                    .iter()
                    .any(|s| p.name.ends_with(s))
                    && lead[*at] == *at
            })
            .map(|(_, p)| p.name.as_str())
            .collect();
        assert!(
            strays.is_empty(),
            "stage {} holds planes apart from their weights: {strays:?}",
            stage.stage.pp_stage
        );
    }
    let boundary = &stages[1].trace.params;
    for plane in ["layers.4.attn.q_down.scales", "layers.4.attn.q_down.biases"] {
        assert!(
            boundary.iter().any(|p| p.name == plane),
            "stage 1 lacks {plane}"
        );
    }
}
