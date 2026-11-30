#![cfg(target_vendor = "apple")]

//! A pipeline stage ahead of the last (`pie serve --pp-shards` stage 0 on a
//! Mac) loads and walks: its projected trace hands its hidden state on
//! through `Collective::Send` and names no output, so the load binds no
//! readout seat and no score-capture seat. It was refused twice: at load
//! ("the plan names no output"), and in the load's walk, which fired the
//! plan's scored forms at a stage holding score ops of its layers but no
//! capture seat ("`attn.score_capture` ... none of its lanes captures").

use poem_compiler::project::{MeshPlan, project_all_stages};

use super::a_scattered_pool_serves_the_same_logits::{fixture_from, fixture_of, load_with};

#[test]
fn a_pipeline_stage_ahead_of_the_last_loads_and_walks() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let whole = fixture_of("qwen3-micro-text", None);
    let stages = project_all_stages(&whole.trace, &MeshPlan::new(2, 1, 1)).expect("pp=2 projects");
    let first = stages
        .into_iter()
        .find(|stage| stage.stage.pp_stage == 0)
        .expect("a stage 0");
    assert!(first.trace.outputs.is_empty(), "stage 0 names no output");
    assert!(
        first.trace.nodes.iter().any(|node| matches!(
            node.op,
            poem_ir::Operation::Collective(poem_ir::Collective::Send { .. })
        )),
        "stage 0 hands its hidden state on"
    );
    let scored = first.trace.facts.requests().iter().any(|request| request.captures_scores());
    let fixture = fixture_from(first.trace, "qwen3-micro-text-pp0of2");
    let mut shell = load_with(&fixture, 256);
    let steps = shell.step_shapes();
    shell
        .warm_pipelines_over(&steps)
        .unwrap_or_else(|why| panic!("stage 0's walk runs (scored forms stated: {scored}): {why}"));
    shell.seal_pipelines().expect("the pipelines seal");
}

