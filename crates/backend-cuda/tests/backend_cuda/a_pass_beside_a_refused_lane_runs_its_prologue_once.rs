#![cfg(feature = "device")]
//! A step refused some of its lanes is submitted again without them, and
//! the passes beside them run their prologues once over both submissions:
//! a prologue taking a host-written cell takes one. A step whose only lane
//! is refused holds no prologue back, and the next instance's step runs
//! its own. A pass whose retry the runtime drops holds back no later pass
//! of its instance, nor does a step refused before it took the prologues
//! run ahead for it. A lane the engine refuses before the shell is asked
//! of it holds the passes beside it all the same.

use std::path::Path;
use std::sync::Arc;

use backend_cuda::program::Endpoint;
use backend_cuda::serve::{Attached, StepView};
use backend_cuda::{Boot, Fault, Lane, Seated, Shell};
use engine::ProgramRegistration;
use engine::frame::Shell as FrameShell;
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, PortMask, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops};
use poem_compiler::Budget;

use crate::common_encoder::{Weights, contract_for};

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
const PAGE: u32 = 16;
const SLOTS: u32 = 2;
/// The host-written channel each prologue takes a cell of.
const TAKEN: u32 = 0;
/// Cells published on it ahead of the steps.
const CELLS: u32 = 8;

/// One attention layer over the embeddings.
struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, 0.125, None, None, None, false, None,
            None, false, false,
        );
        let h = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let logits = ops::linear::lm_head(&h, &table);
        poem::output("logits", &logits, None);
    }
}

fn shell(trace: poem::Trace, path: &Path) -> Shell {
    let contract = contract_for(&trace, path).expect("the random planes fit the trace");
    let mut shell = Shell::load(Boot {
        ..crate::common::boot(trace, &contract, path, Budget::new(2, 64), 256, SLOTS)
    })
    .expect("the shell loads");
    for slot in 0..SLOTS {
        shell.open(slot).expect("a slot opens");
    }
    shell
}

/// A prologue taking a cell of a host-written channel and putting one on
/// a host-read one: each run moves the written channel's head by one.
fn taking_prologue() -> TraceContainer {
    let decl = |host_role| ChannelDecl {
        shape: Shape::vector(1),
        dtype: ChanDType::Concrete(EtaDtype::I32),
        capacity: CELLS,
        host_role,
        seeded: false,
    };
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::Writer), decl(HostRole::Reader)],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Prologue,
            ops: vec![Op::ChanTake(TAKEN), Op::ChanPut { chan: 1, value: 0 }],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// An instance of the taking prologue, `CELLS` cells published to it.
fn bind(shell: &mut Shell, guest: &mut crate::guest::Guest, hash: u64) -> engine::InstanceId {
    let bound = crate::bound::logits(taking_prologue(), VOCAB).expect("the prologue binds");
    let stages = compile_bound(&bound);
    let launch = eta_compiler::codegen::launch::build(&bound, &stages);
    let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
    let program = shell
        .register_program(&ProgramRegistration {
            program_hash: hash,
            emitted_kernels: emit_program(backend, &stages, &bound),
            emitter_version: backend.emitter_version(),
            region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
            launch,
            ..Default::default()
        })
        .expect("the program registers");
    let slots = guest.slots(
        &shell.program_facts(program).expect("the program's facts"),
        |_| false,
    );
    let extents = Extents {
        row_count: 1,
        sampled_rows: 1,
        query_len: 1,
        ..Extents::default()
    };
    let (scratch, pair) = guest.places(
        (program, extents),
        &shell
            .guest_state(program, extents)
            .expect("the program's guest state"),
    );
    let stream = shell.stream();
    let endpoint = |role| {
        Some(Arc::new(
            Endpoint::open(role, 4, CELLS, None, stream, false).expect("the endpoint opens"),
        ))
    };
    let first = 1 + 2 * hash;
    let instance = shell
        .bind_program(
            program,
            &[],
            extents,
            GeometryClass::Host,
            PortMask::NONE,
            &[endpoint(HostRole::Writer), endpoint(HostRole::Reader)],
            &[engine::ChannelId(first), engine::ChannelId(first + 1)],
            backend_cuda::program::Slots {
                instance_chunks: None,
                instance: slots.0,
                rings: slots.1,
                scratch,
                pair,
                pair_generation: 0,
            },
        )
        .expect("the instance binds");
    let session = shell
        .program_instance(instance)
        .expect("the instance reads")
        .expect("the instance");
    for cell in 0..CELLS as i32 {
        assert!(
            session
                .publish(TAKEN, &cell.to_le_bytes(), stream)
                .expect("publishes"),
            "cell {cell} has room"
        );
    }
    instance
}

/// How many cells `instance`'s prologues have taken.
fn taken(shell: &mut Shell, instance: engine::InstanceId) -> u64 {
    let session = shell
        .program_instance(instance)
        .expect("the instance reads")
        .expect("the instance");
    session.cursor(TAKEN).expect("the channel").head
}

/// The cells `instance`'s prologues put on its host-read channel, in order.
fn put(shell: &mut Shell, instance: engine::InstanceId) -> Vec<i32> {
    let session = shell
        .program_instance(instance)
        .expect("the instance reads")
        .expect("the instance");
    std::iter::from_fn(|| session.take(1).expect("reads"))
        .map(|cell| i32::from_le_bytes(cell[..4].try_into().expect("a cell of 4 bytes")))
        .collect()
}

/// A decode step of one token a lane, `token`, each `(slot, attached,
/// adapted)`: an adapted lane on this load, which corrects nothing, is
/// refused alone.
fn step(
    shell: &mut Shell,
    trace: &poem::Trace,
    token: u32,
    lanes: &[(u32, engine::InstanceId, bool)],
) -> Result<(), Fault> {
    let per = 256 / PAGE;
    let pages: Vec<Vec<u32>> = (lanes.iter())
        .map(|&(slot, ..)| (slot * per..(slot + 1) * per).collect())
        .collect();
    let token = [token];
    let word = trace.facts.word(&Request::new(1, false));
    let seated: Vec<Seated<'_>> = (lanes.iter().zip(&pages))
        .map(|(&(slot, _, adapted), pages)| Seated {
            pages,
            held: Some(0),
            adapter: adapted.then_some(0),
            ..Seated::of(Lane {
                slot,
                word,
                tokens: &token,
            })
        })
        .collect();
    let attached: Vec<Attached> = (lanes.iter().enumerate())
        .map(|(lane, &(_, instance, _))| Attached {
            lane: lane as u32,
            lanes: 1,
            instance,
            adapter_only: false,
        })
        .collect();
    let prepared = FrameShell::prepare(
        shell,
        StepView {
            lanes: &seated,
            cleared: engine::fire::TOP_RUNG,
            attachments: &attached,
            media: &[],
            voxels: &[],
            shape: None,
        },
        None,
    )?;
    let enqueued = FrameShell::enqueue(shell, prepared)?;
    shell.settle_step(enqueued, None)?;
    Ok(())
}

#[test]
fn a_pass_beside_a_refused_lane_runs_its_prologue_once() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("held-prologue-micro", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4409).write(dir.path());
    let mut shell = shell(trace.clone(), &path);
    let facts = shell.chunk_facts().expect("the chunk facts");
    let segments = facts.segments.committed.max(1);
    shell
        .commit_segments(segments)
        .expect("the first segment commits");
    let mut guest = crate::guest::Guest::of(&facts, segments * facts.segment_chunks);
    let (beside, refused) = (
        bind(&mut shell, &mut guest, 0x51),
        bind(&mut shell, &mut guest, 0x52),
    );

    // Lane 1 is refused; lane 0 goes to the engine again alone.
    let fault = step(
        &mut shell,
        &trace,
        5,
        &[(0, beside, false), (1, refused, true)],
    )
    .expect_err("an adapted lane on a load that corrects nothing");
    assert!(
        matches!(fault, Fault::Adapterless { lane: 1 }),
        "lane 1 alone is refused: {fault}"
    );
    step(&mut shell, &trace, 5, &[(0, beside, false)]).expect("the lane beside fires alone");
    assert_eq!(
        taken(&mut shell, beside),
        1,
        "the pass beside the refused lane runs its prologue once over both submissions"
    );
    assert_eq!(
        put(&mut shell, beside),
        vec![0],
        "the retry's pass holds the cell its one prologue took"
    );

    // A step whose only lane is refused holds nothing back: the next
    // instance's step runs its own prologue.
    let before = taken(&mut shell, beside);
    let fault = step(&mut shell, &trace, 5, &[(1, refused, true)])
        .expect_err("an adapted lane on a load that corrects nothing");
    assert!(matches!(fault, Fault::Adapterless { lane: 0 }), "{fault}");
    step(&mut shell, &trace, 5, &[(0, beside, false)]).expect("the next step fires");
    assert_eq!(
        taken(&mut shell, beside),
        before + 1,
        "the next step's prologue runs"
    );

    // The retry dropped (its frame failed before it reached the engine
    // again): the instance's next pass runs its prologue.
    let before = taken(&mut shell, beside);
    step(
        &mut shell,
        &trace,
        5,
        &[(0, beside, false), (1, refused, true)],
    )
    .expect_err("an adapted lane on a load that corrects nothing");
    step(&mut shell, &trace, 6, &[(0, beside, false)]).expect("the next pass fires");
    assert_eq!(
        taken(&mut shell, beside),
        before + 2,
        "the refused step's prologue and the next pass's both run"
    );

    // Prologues run ahead (`resolve_step_control`) for a step refused
    // before it took them go with it: the next step runs its own.
    let before = taken(&mut shell, beside);
    let ahead = engine::fire::Lane {
        tokens: vec![7],
        ..engine::fire::Lane::default()
    };
    let attached = Attached {
        lane: 0,
        lanes: 1,
        instance: beside,
        adapter_only: false,
    };
    (shell.resolve_step_control(&[ahead], &[attached], Default::default()))
        .expect("the prologue runs ahead");
    let past = Attached {
        lane: 3,
        ..attached
    };
    let view = StepView {
        lanes: &[],
        cleared: engine::fire::TOP_RUNG,
        attachments: &[past],
        media: &[],
        voxels: &[],
        shape: None,
    };
    assert!(
        FrameShell::prepare(&mut shell, view, None).is_err(),
        "lane 3 of none"
    );
    step(&mut shell, &trace, 8, &[(0, beside, false)]).expect("the next step fires");
    assert_eq!(
        taken(&mut shell, beside),
        before + 2,
        "the prologue run ahead and the next step's both run"
    );
}

/// A decode lane of the engine's own frames: one token at `slot`'s pages,
/// slot refs from chunk 1 on (chunk 0 is no slot ref's).
fn engine_lane(
    trace: &poem::Trace,
    kv: &engine::chunk::SlotShape,
    slot: u32,
    token: u32,
) -> engine::fire::Lane {
    let per = 256 / PAGE;
    engine::fire::Lane {
        slot,
        word: trace.facts.word(&Request::new(1, false)),
        tokens: vec![token],
        kv: engine::fire::KvDelta {
            held: 0,
            folded: 0,
            write_end: 1,
            readable: 0,
            set: 0,
        },
        readout: engine::fire::Readout::Last,
        tables: vec![(
            kv.id,
            (0..per)
                .map(|page| (slot + 1) * kv.slots_per_chunk + page)
                .collect(),
        )],
        ..engine::fire::Lane::default()
    }
}

/// A step whose prologues ran ahead (`resolve_step_control`, as a group's
/// program shard runs them) and whose lane past the vocabulary the engine
/// refuses by name before the shell is asked of it: the rest, resolved and
/// submitted again, runs the pass beside it once.
#[test]
fn a_pass_beside_a_lane_the_engine_refuses_runs_its_prologue_once() {
    use engine::Engine;
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("held-prologue-micro", &Micro, Platform::Cuda);
    let weights = Weights::random(&trace, 4409);
    let mut rig = crate::common_encoder::Rig::load_trace(
        trace.clone(),
        &weights,
        64,
        vec![],
        backend_cuda::Graphs::Off,
    );
    let kv = (rig.loaded.caps.chunks.shapes.iter())
        .find(|s| {
            s.role == engine::chunk::SlotRole::State
                && matches!(s.kind, engine::chunk::SlotKind::List { window: None, .. })
        })
        .expect("the kv shape")
        .clone();
    let mut guest = crate::guest::Guest::on(&mut rig.engine, &rig.loaded.caps.chunks);
    let shell = rig.engine.shell_mut().expect("the shell");
    let beside = bind(shell, &mut guest, 0x61);
    let attached = engine::fire::Attachment {
        lane: 0,
        lanes: 1,
        instance: beside,
        adapter_only: false,
        scratch: engine::ScratchPlace::None,
    };
    let before = taken(rig.engine.shell_mut().expect("the shell"), beside);
    let step = |lanes: Vec<engine::fire::Lane>| engine::fire::Step {
        lanes,
        attachments: vec![attached.clone()],
        ..engine::fire::Step::default()
    };
    let refused = step(vec![
        engine_lane(&trace, &kv, 0, 5),
        engine_lane(&trace, &kv, 1, VOCAB),
    ]);
    (rig.engine
        .resolve_step_control(&refused, Default::default()))
    .expect("the prologue runs ahead");
    let fault = rig.engine.submit(&engine::fire::FrameSubmission::of(
        engine::fire::TOP_RUNG,
        refused,
    ));
    assert!(
        matches!(&fault, Err(engine::Error::Lanes(lanes)) if lanes.iter().all(|l| l.lane == 1)),
        "the lane past the vocabulary alone is refused: {:?}",
        fault.map(|_| ())
    );
    let rest = step(vec![engine_lane(&trace, &kv, 0, 5)]);
    (rig.engine.resolve_step_control(&rest, Default::default())).expect("the rest resolves");
    let mut ticket = rig
        .engine
        .submit(&engine::fire::FrameSubmission::of(
            engine::fire::TOP_RUNG,
            rest,
        ))
        .expect("the rest fires");
    rig.engine
        .settle_frame(&mut ticket)
        .expect("the rest settles");
    assert_eq!(
        taken(rig.engine.shell_mut().expect("the shell"), beside),
        before + 1,
        "the pass beside the lane the engine refused runs its prologue once"
    );
}
