#![cfg(target_vendor = "apple")]

//! The load's walk takes the step set (CONTRACT-BC 24) shape by shape,
//! smallest first, and fires each at the rows and readout tiers its spans
//! hold: a step of any row count its set states, reading out any count of
//! its rows, meets only pipelines built before ready (the few-rows gemvs,
//! `dense_gemv_t_rows2/4/8`, included).

use engine::fire::{FoldLen, Lineage, RsVerb};
use engine::frame::Shell as FrameShell;
use engine::{StepShapes, Treatment};
use engine_metal::serve::{Seated, StepView};
use engine_metal::{Lane, Shell};
use poem::{
    BlockDrafter, Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Value, Weight, ops,
};

use super::a_scattered_pool_serves_the_same_logits::{
    Fixture, Load, fixture_from, fixture_of, load_with, word,
};

#[test]
fn a_load_walks_every_readout_tier_its_set_states() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen3-micro-text", None);
    let mut shell: Shell = load_with(&fixture, 256);
    let steps = shell.step_shapes();
    assert!(!steps.is_empty(), "the load states a step set");
    let most = steps
        .shapes
        .iter()
        .map(|shape| shape.readout_rows.hi)
        .max()
        .expect("a shape");
    shell.warm_pipelines_over(&steps).expect("the walk runs");
    shell.seal_pipelines().expect("the pipelines seal");
    shell.open(0).expect("a slot opens");
    // Every row count to 16 (each few-rows matmul and the bands past it),
    // every row read out.
    let top = most.min(16);
    for rows in 1..=top {
        let tokens: Vec<u32> = (0..rows).map(|at| (11 + at * 37) % 256).collect();
        let every: Vec<u32> = (0..rows).collect();
        shell
            .fire_seated(&[Seated {
                held: Some(0),
                readout: Some(&every),
                ..Seated::of(Lane {
                    slot: 0,
                    word: word(&fixture.trace, rows),
                    tokens: &tokens,
                })
            }])
            .unwrap_or_else(|why| {
                panic!("a prompt of {rows} rows reading out each is served: {why}")
            });
        assert_eq!(
            shell.take_unbuilt_pipelines(),
            0,
            "a prompt of {rows} rows reading out each met a pipeline the walk did not build"
        );
    }
}

/// A block drafter's guarded convolution beside a trunk with a recurrent record.
struct BlockConv;

impl ForwardHybrid for BlockConv {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        states.state("trunk", [2, 64], Dtype::Bf16);
        states
    }

    fn forward(&self, inputs: Input) {
        let embed = Weight::sym("embed", [64, 64], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &embed, 64);
        x.rec().declare_switch("block_draft", &["off", "on"]);
        x.rec().block_drafter(BlockDrafter {
            rows: 8,
            mask_token: 63,
            proposals_from: 1,
        });
        let on = poem::fact::switch_is("block_draft", "on");
        let trunk = Weight::sym("trunk.weight", [2, 64], Dtype::Bf16);
        let plain = ops::ssm::causal_conv1d_chunked(
            &x.on(!on.clone()),
            &trunk,
            None,
            inputs.state("trunk"),
            2,
        );
        let coeff = Weight::sym("coeff", [64, 16], Dtype::Bf16);
        let coeff = ops::gather::embed(&inputs.on(on.clone()).tokens(), &coeff, 64);
        let block = x.on(on);
        let base = Weight::sym("base", [4, 64], Dtype::Bf16);
        let draft = ops::ssm::dyn_conv(&block, &coeff, &base, 0, 2, 16);
        let logits =
            ops::gather::gather_rows(&Value::merge(vec![plain, draft]), &inputs.readout_rows());
        poem::output("logits", &logits, None);
    }
}

fn block_conv_load() -> (Fixture, Shell) {
    let trace = poem::trace_hybrid("block-conv", &BlockConv, Platform::Metal);
    let fixture = fixture_from(trace, "block-conv");
    let mut shell = Load {
        budget: poem_compiler::Budget::new(1, 16),
        context: 64,
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .expect("the miniature loads");
    shell.raise_whole().expect("the widest rung");
    (fixture, shell)
}

#[test]
fn adjacent_held_buffer_forms_leave_no_live_recurrent_cursor() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let (fixture, mut shell) = block_conv_load();
    let mut shape = shell
        .step_shapes()
        .shapes
        .into_iter()
        .find(|shape| shape.treatment == Treatment::Buffers && shape.rung >= 2)
        .expect("a buffered rung can replay a row");
    shape.rows = engine::shapes::Span { lo: 1, hi: 1 };
    shape.readout_rows = shape.rows;
    let steps = StepShapes {
        shapes: vec![shape],
    };
    let (fires, _) = shell
        .warm_pipelines_over(&steps)
        .expect("both buffered forms warm");
    assert_eq!(
        fires, 4,
        "two forms at each buffered verb, including consecutive Host(1) fires"
    );

    // Prepare a live replay against the record used by the dry walk. Its
    // first row is at 1 and it declares folded=0. A cursor inherited from
    // the two dry folds would say folded=2 and refuse this seat.
    let layout = shell.pool_layout();
    let chunk = 1 + layout.tables;
    let record = vec![layout.fixed.expect("a record").per_chunk * chunk; layout.pieces as usize];
    let rs = RsVerb::Buffer {
        pages: vec![layout.rs.expect("a recurrent buffer").per_chunk * (chunk + 1)],
        base: 0,
        folded: 0,
        fold: FoldLen::Host(1),
        lineage: Lineage::Set,
    };
    shell
        .commit_segments((chunk + 2).div_ceil(layout.segment_chunks))
        .expect("the test's refs are resident");
    let lane = [Seated {
        held: Some(1),
        refs: true,
        record: Some(&record),
        rs: &rs,
        ..Seated::of(Lane {
            slot: 0,
            word: word(&fixture.trace, 1),
            tokens: &[17],
        })
    }];
    let step = StepView {
        lanes: &lane,
        attachments: &[],
        media: &[],
        clips: &[],
        done: None,
    };
    FrameShell::prepare(&mut shell, step, None)
        .unwrap_or_else(|why| panic!("a live prepare can replay slot 0: {why}"));
}

#[test]
fn a_load_walks_the_guest_block_draft() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let (fixture, mut shell) = block_conv_load();
    let steps = shell.step_shapes();
    shell.warm_pipelines_over(&steps).expect("the walk runs");
    shell.seal_pipelines().expect("the pipelines seal");
    shell.open(0).expect("a slot opens");
    shell
        .fire(&[Lane {
            slot: 0,
            word: word(&fixture.trace, 1),
            tokens: &[17],
        }])
        .expect("the plain prefix lands");

    let rs = RsVerb::Buffer {
        pages: vec![0],
        base: 1,
        folded: 1,
        fold: FoldLen::Host(0),
        lineage: Lineage::Set,
    };
    let rows = shell
        .fire_seated(&[Seated {
            held: Some(1),
            rs: &rs,
            readout: Some(&[0, 1, 2, 3, 4, 5, 6, 7]),
            ..Seated::of(Lane {
                slot: 0,
                word: fixture
                    .trace
                    .facts
                    .word(&Request::new(8, false).switched("block_draft", "on")),
                tokens: &[11, 63, 63, 63, 63, 63, 63, 63],
            })
        }])
        .expect("the guarded buffered block is served with sealed pipelines");
    let [logits] = rows.as_slice() else {
        panic!("the host reads the lane's last logits row");
    };
    assert_eq!(logits.len(), 64);
    assert_eq!(shell.take_unbuilt_pipelines(), 0);
}

struct GridOnlySwitch;

impl ForwardHybrid for GridOnlySwitch {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let embed = Weight::sym("embed", [64, 64], Dtype::Bf16);
        let x = ops::gather::embed(&inputs.tokens(), &embed, 64);
        x.rec().declare_switch("geometry", &["off", "on"]);
        let logits = ops::gather::gather_rows(&x, &inputs.readout_rows());
        poem::output("logits", &logits, None);
        let grid = inputs.on(poem::fact::switch_is("geometry", "on"));
        let cells = ops::conv::cells(&grid.token_grid([1, 1, 1]), &grid.positions(), 0);
        poem::output("cells", &cells, None);
    }
}

#[test]
fn a_load_skips_grid_only_switches_during_warmup() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let trace = poem::trace_hybrid("grid-only-switch", &GridOnlySwitch, Platform::Metal);
    let fixture = fixture_from(trace, "grid-only-switch");
    let mut shell = Shell::load(engine_metal::Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: poem_compiler::Budget::new(1, 16),
        patches: None,
        voxels: Some(poem_compiler::VoxelLadder::new(16, 1)),
        profile: None,
        page_size: 16,
        context: 64,
        slots: 1,
        kv_budget: None,
        allowance: engine::Allowance::WHOLE,
        runahead: engine::runahead::Runahead::F1,
        residency: engine_metal::ResidencyPlan::default(),
        profiles: None,
        top: engine_metal::Top::EveryRung,
        measure: engine::rates::Measuring::Skip,
    })
    .expect("the grid-only fixture loads");
    shell.warm_pipelines_over(&shell.step_shapes()).unwrap();
    shell.seal_pipelines().expect("the pipelines seal");
}
