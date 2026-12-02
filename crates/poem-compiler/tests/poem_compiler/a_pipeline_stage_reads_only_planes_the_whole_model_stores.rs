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
        .package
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
