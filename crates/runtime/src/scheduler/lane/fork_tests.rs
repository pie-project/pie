use super::*;
use ::engine::fire::{FrameSubmission, KvDelta, Lane as FireLane, Readout, Step};
use ::engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use ::engine::wire::PageKind;
use poem_ir::{Dtype, Platform};

const PAGE: u32 = 16;

/// `tokens` in `slot`, over `pages`, past the `held` rows they hold, once
/// `copies` of pages are made; what the last one reads out.
fn step(slot: u32, tokens: &[u32], held: u32, pages: [u32; 2], copies: &[[u32; 2]]) -> Step {
    let list = ::engine::ShapeId(0);
    let lane = FireLane {
        slot,
        tokens: tokens.to_vec(),
        positions: (held..held + tokens.len() as u32).collect(),
        kv: KvDelta {
            held,
            ..KvDelta::default()
        },
        tables: vec![(list, pages.to_vec())],
        slot_copies: vec![(list, copies.to_vec())],
        readout: Readout::Last,
        ..FireLane::default()
    };
    Step {
        lanes: vec![lane],
        ..Step::default()
    }
}

/// What each of `steps`, a frame, reads out.
fn run(engine: &mut EngineBox, steps: Vec<Step>) -> Vec<Vec<f32>> {
    let ticket = engine
        .submit(&FrameSubmission {
            steps,
            cleared: ::engine::fire::TOP_RUNG,
        })
        .expect("the frame runs");
    let read = |step: &::engine::FireTicket| step.readouts[0].values.to_vec();
    ticket.steps.iter().map(read).collect()
}

/// A fork inside a page goes on from the rows the page holds once every fire
/// before its own has run, though a step of its frame writes them: its fire
/// makes the copy. One made ahead of the frame would hold none of them.
#[test]
fn a_fork_inside_a_page_goes_on_on_the_cpu_engine() {
    let trace = poem_compiler::catalog::trace_of(
        "gpt2(size=small, layers=1, vocab=32, hidden=32, heads=2, head_dim=16, inter=32)",
        Dtype::F32,
        Dtype::F32,
        Platform::Cuda,
    );
    let cpu = backend_cpu::CpuBackend::deterministic(7);
    let mut engine: EngineBox = Box::new(shard::group::ShardGroup::solo(shard::Shard::local(
        Box::new(cpu),
    )));
    (engine.load(LoadRequest {
        trace,
        checkpoint: Checkpoint::None,
        budgets: Budgets {
            max_lanes: 4,
            max_tokens: 64,
            page_size: PAGE,
            max_context: 64,
            slots: 4,
            ..Budgets::default()
        },
        residency: Residency::default(),
        ordinal: 0,
        frames_in_flight: 1,
        steps: Default::default(),
        contract: None,
    }))
    .expect("the engine loads");
    (engine.alloc_pages(PageKind::Kv, &[1, 2, 3, 4])).expect("pages");

    let prompt: Vec<u32> = (0..PAGE + 3).map(|t| t * 7 % 32).collect();
    let (first, rest) = prompt.split_at(PAGE as usize);
    let held = PAGE + 3;
    run(&mut engine, vec![step(0, first, 0, [1, 2], &[])]);
    let forked = run(
        &mut engine,
        vec![
            step(0, rest, PAGE, [1, 2], &[]),
            step(1, &[11], held, [1, 3], &[[2, 3]]),
        ],
    );
    let whole = [&prompt[..], &[11]].concat();
    let whole = run(&mut engine, vec![step(2, &whole, 0, [1, 4], &[])]);
    assert_eq!(forked[1], whole[0]);
}
