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
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let whole = fixture_of("qwen3(layers=2,size=0p6b)", None);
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
    let scored = first
        .trace
        .facts
        .requests()
        .iter()
        .any(|request| request.captures_scores());
    let fixture = fixture_from(first.trace, "qwen3-micro-text-pp0of2");
    let mut shell = load_with(&fixture, 256);
    let steps = shell.step_shapes();
    shell
        .warm_pipelines_over(&steps)
        .unwrap_or_else(|why| panic!("stage 0's walk runs (scored forms stated: {scored}): {why}"));
    shell.seal_pipelines().expect("the pipelines seal");
}

/// A stage ahead of the last takes the lanes' readout rows as the step
/// names them but reads nothing out, and no guest attaches there (guests
/// attach on the last stage): a lane listing its rows is no refusal. It was
/// refused as "the metal engine does not serve `row-selected readout`", so
/// every request through `--pp-shards` with a Mac stage 0 failed.
#[test]
fn a_stage_ahead_of_the_last_takes_a_row_selected_readout_unattached() {
    takes_a_row_selected_readout_unattached(engine::wire::ShardCoord {
        pp_stage: 0,
        pp_size: 2,
        ..engine::wire::ShardCoord::default()
    });
}

/// The same of a tensor-parallel rank past the first: it computes its share
/// of the last stage, and the guests attach on rank 0, which reads out. It
/// was refused the same way, so every request to a Metal TP=2 group failed
/// (and the refusal aborted the group).
#[test]
fn a_tensor_parallel_rank_past_the_first_takes_a_row_selected_readout_unattached() {
    takes_a_row_selected_readout_unattached(engine::wire::ShardCoord {
        tp_rank: 1,
        tp_size: 2,
        ..engine::wire::ShardCoord::default()
    });
}

fn takes_a_row_selected_readout_unattached(coord: engine::wire::ShardCoord) {
    use super::a_refused_lane_is_refused_alone::{NAME, Rows, contract_for, table, write};
    use engine::Engine;
    use engine::fire::{FrameSubmission, Lane, Readout, Step};
    use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
    use poem::{Platform, Request};

    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let dir = std::env::temp_dir().join(format!("pie-metal-{NAME}-pp0-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let path = dir.join(format!("metal-{NAME}.zt"));
    write(&path, &table());
    let trace = poem::trace_hybrid(NAME, &Rows, Platform::Metal);

    let boot = backend_metal::DeviceBoot {
        top: Some(backend_metal::Top::EveryRung),
        ..backend_metal::DeviceBoot::default()
    };
    let mut engine = backend_metal::Metal::new(boot, contract_for);
    engine
        .configure_shard(coord, &comm::CommConfig::default(), None)
        .expect("the shard configures");
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path),
            budgets: Budgets {
                max_lanes: 1,
                max_tokens: 16,
                buckets: vec![16],
                max_adapters: 0,
                page_size: 16,
                max_context: 64,
                context_from: Default::default(),
                slots: 1,
                max_patches: None,
                max_images: None,
                max_voxels: None,
                max_clips: None,
            },
            residency: Residency {
                device: engine::Allowance::WHOLE,
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: None,
        })
        .expect("the miniature loads");
    engine
        .shell_mut()
        .expect("loaded")
        .raise_whole()
        .expect("the widest rung");
    let step = Step {
        lanes: vec![Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(1, false)),
            tokens: vec![3],
            readout: Readout::Rows(vec![0]),
            kv_less: true,
            ..Lane::default()
        }],
        attachments: Vec::new(),
        media: Vec::new(),
        voxels: Vec::new(),
        shape: None,
    };
    engine
        .submit(&FrameSubmission::of(step))
        .unwrap_or_else(|why| panic!("{coord:?} takes a lane listing its readout rows: {why}"));
    let _ = std::fs::remove_dir_all(&dir);
}
