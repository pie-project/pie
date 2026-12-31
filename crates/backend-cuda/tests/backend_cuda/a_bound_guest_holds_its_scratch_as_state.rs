#![cfg(feature = "device")]
//! A guest program's state lies in `Instance` slots: it changes owner clean,
//! and an evacuation moves it whole or not at all.

use crate::common::Weights;
use crate::common::micro::{self, VOCAB};
use backend_cuda::serve::{Attached, StepView};
use backend_cuda::{Graphs, Lane, Seated, Shell};
use engine::frame::Shell as FrameShell;
use eta_exec::Extents;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, PortMask, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::Request;

/// A decode row a lane: 64 lanes are a fire of 64 rows.
const ROWS: u32 = 1;
const LANES: u32 = 64;

/// An epilogue putting the lane's argmax.
fn epilogue() -> TraceContainer {
    TraceContainer {
        names: vec!["logits".to_string()],
        channels: vec![ChannelDecl {
            shape: Shape::vector(1),
            dtype: ChanDType::Concrete(EtaDtype::I32),
            capacity: 2,
            host_role: HostRole::Reader,
            seeded: false,
        }],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                Op::Output {
                    index: 0,
                    lane: 0,
                    shape: Shape::matrix(1, VOCAB),
                    dtype: EtaDtype::F32,
                },
                Op::ReduceArgmax(0),
                Op::ChanPut { chan: 0, value: 1 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

fn register(shell: &mut Shell) -> engine::ProgramId {
    let bound = crate::bound::logits(epilogue(), VOCAB).expect("the epilogue binds");
    shell
        .register_program(&crate::guest::registration(&bound, 0x9e57))
        .expect("the program registers")
}

fn fire(
    shell: &mut Shell,
    word: u64,
    tokens: &[Vec<u32>],
    attachments: &[Attached],
) -> Vec<Vec<f32>> {
    let seated: Vec<Seated<'_>> = tokens
        .iter()
        .enumerate()
        .map(|(lane, tokens)| Seated {
            reports: 10 + lane as u64,
            ..Seated::of(Lane {
                slot: lane as u32,
                word,
                tokens,
            })
        })
        .collect();
    let prepared = FrameShell::prepare(
        shell,
        StepView {
            lanes: &seated,
            cleared: engine::fire::TOP_RUNG,
            attachments,
            media: &[],
            voxels: &[],
            shape: None,
        },
        None,
    )
    .expect("the step prepares");
    let enqueued = FrameShell::enqueue(shell, prepared).expect("the step enqueues");
    let mut settled = shell.settle_step(enqueued, None).expect("the step settles");
    shell.read_out(&mut settled).expect("the step reads out");
    std::mem::take(&mut settled.logits)
}

/// A guest's state changes owner clean: instance A runs over its scratch,
/// which holds A's bytes as it closes; its scratch is handed on to instance
/// B, and B's scratch reads zero, never A's bytes. The pair's slots given
/// back, written by another owner and taken again read zero at the new
/// taking.
#[test]
fn a_guests_state_reads_zero_when_its_slots_change_owner() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("guest-state-owner");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4251).write(dir.path());
    let word = trace.facts.word(&Request::new(ROWS, false));
    let tokens: Vec<Vec<u32>> = vec![vec![7]];

    let mut shell = micro::load(
        &trace,
        &path,
        (LANES, LANES * ROWS),
        64,
        LANES,
        micro::pinned(Graphs::Off),
    );
    let mut guest = crate::guest::Guest::in_shell(&mut shell);
    let program = register(&mut shell);
    let extents = Extents {
        row_count: 1,
        sampled_rows: 1,
        query_len: 1,
        ..Extents::default()
    };
    let state = shell
        .guest_state(program, extents)
        .expect("the program's guest state");
    let span_of = |shell: &Shell, place: &engine::ScratchPlace, bytes: u64| {
        let engine::ScratchPlace::Run { first, slots } = place else {
            panic!("a small guest's state lies in a run of Instance slots: {place:?}");
        };
        let refs: Vec<u32> = (*first..first + slots).collect();
        shell
            .guest_span(engine::chunk::SlotRole::Instance, &refs, bytes)
            .expect("a guest item's span")
    };
    let foreign = |shell: &Shell, place: &engine::ScratchPlace, bytes: u64| {
        let bytes = vec![0xA5u8; usize::try_from(bytes).expect("bytes")];
        backend_cuda::device::alloc::stage_raw(
            shell.stream(),
            span_of(shell, place, bytes.len() as u64),
            &bytes,
        )
        .expect("another owner writes the slots");
    };
    let zero = |shell: &mut Shell, place: &engine::ScratchPlace, bytes: u64| {
        shell.drain().expect("the device drains");
        let mut out = vec![0x5Au8; usize::try_from(bytes).expect("bytes")];
        backend_cuda::device::alloc::copy_d2h(span_of(shell, place, bytes), &mut out)
            .expect("the room reads");
        out.iter().all(|&byte| byte == 0)
    };
    let bind = |shell: &mut Shell,
                guest: &mut crate::guest::Guest,
                scratch: &engine::ScratchPlace,
                pair: &engine::ScratchPlace,
                generation: u64| {
        let slots = guest.slots(
            &shell.program_facts(program).expect("the program's facts"),
            |_| false,
        );
        shell
            .bind_program(
                program,
                &[],
                extents,
                GeometryClass::Host,
                PortMask::NONE,
                &[None],
                &[engine::ChannelId(1)],
                backend_cuda::program::Slots {
                    instance_chunks: None,
                    instance: slots.0,
                    rings: slots.1,
                    scratch: scratch.clone(),
                    pair: pair.clone(),
                    pair_generation: generation,
                },
            )
            .expect("the instance binds")
    };
    let attach = |instance| {
        [Attached {
            lane: 0,
            lanes: 1,
            instance,
            adapter_only: false,
        }]
    };

    let (scratch, pair) = guest.places((program, extents), &state);
    let a = bind(&mut shell, &mut guest, &scratch, &pair, 1);
    fire(&mut shell, word, &tokens, &attach(a));
    shell.drain().expect("the device drains");
    // Whatever A's launches left, A's bytes are in its scratch as it closes.
    foreign(&shell, &scratch, state.instance_bytes());
    shell.close_program_instance(a).expect("A closes");
    // The pair's slots went back with A's close and another owner wrote them.
    foreign(&shell, &pair, state.per_pair);

    let b = bind(&mut shell, &mut guest, &scratch, &pair, 2);
    assert!(
        zero(&mut shell, &scratch, state.instance_bytes()),
        "B's scratch holds none of A's bytes"
    );
    assert!(
        zero(&mut shell, &pair, state.per_pair),
        "the pair's new taking holds none of the other owner's bytes"
    );
    fire(&mut shell, word, &tokens, &attach(b));
    shell.drain().expect("the device drains");

    shell.close_program_instance(b).expect("B closes");
}

/// An evacuation is all or nothing (`Pool::evacuate`): one whose last
/// check fails moves nothing. Instance A's state chunk is evacuated, and
/// the evacuation also names a channel whose slots cannot be spanned. It is refused,
/// and A's state lies where it lay, its bytes as they were; the same moves
/// with no such channel then go through, the bytes with them, and A fires
/// where they went.
#[test]
fn an_evacuation_refused_late_moves_nothing() {
    if !crate::common::require_device() {
        return;
    }
    let trace = micro::trace("guest-evacuation-atomic");
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4257).write(dir.path());
    let word = trace.facts.word(&Request::new(ROWS, false));
    let tokens: Vec<Vec<u32>> = vec![vec![7]];

    let mut shell = micro::load(
        &trace,
        &path,
        (LANES, LANES * ROWS),
        64,
        LANES,
        micro::pinned(Graphs::Off),
    );
    let facts = shell.chunk_facts().expect("the chunk facts");
    let segments = facts.segments.committed.max(1);
    shell
        .commit_segments(segments)
        .expect("the first segment commits");
    let committed = (segments * facts.segment_chunks).min(facts.state_chunks() + 1);
    let mut guest = crate::guest::Guest::of(&facts, segments * facts.segment_chunks);
    let program = register(&mut shell);
    let extents = Extents {
        row_count: 1,
        sampled_rows: 1,
        query_len: 1,
        ..Extents::default()
    };
    let state = shell
        .guest_state(program, extents)
        .expect("the program's guest state");
    let (scratch, pair) = guest.places((program, extents), &state);
    let engine::ScratchPlace::Run { first, slots } = scratch else {
        panic!("a small guest's state lies in a run of Instance slots: {scratch:?}");
    };
    let refs: Vec<u32> = (first..first + slots).collect();
    let bytes = state.instance_bytes();
    let span = |shell: &Shell| {
        shell
            .guest_span(engine::chunk::SlotRole::Instance, &refs, bytes)
            .expect("A's scratch spans")
    };
    let read = |shell: &mut Shell| {
        shell.drain().expect("the device drains");
        let mut out = vec![0u8; usize::try_from(bytes).expect("bytes")];
        backend_cuda::device::alloc::copy_d2h(span(shell), &mut out).expect("the scratch reads");
        out
    };

    let (instance, rings) = guest.slots(
        &shell.program_facts(program).expect("the program's facts"),
        |_| false,
    );
    let a = shell
        .bind_program(
            program,
            &[],
            extents,
            GeometryClass::Host,
            PortMask::NONE,
            &[None],
            &[engine::ChannelId(1)],
            backend_cuda::program::Slots {
                instance_chunks: None,
                instance,
                rings,
                scratch: scratch.clone(),
                pair,
                pair_generation: 1,
            },
        )
        .expect("A binds");
    let attach = [Attached {
        lane: 0,
        lanes: 1,
        instance: a,
        adapter_only: false,
    }];
    fire(&mut shell, word, &tokens, &attach);
    shell.drain().expect("the device drains");
    // A's state, marked: what an evacuation copies, or leaves.
    let marked: Vec<u8> = (0..bytes).map(|at| (at % 251) as u8 ^ 0x3C).collect();
    backend_cuda::device::alloc::stage_raw(shell.stream(), span(&shell), &marked)
        .expect("A's state is marked");

    let per_chunk = facts
        .shapes
        .iter()
        .find(|shape| shape.role == engine::chunk::SlotRole::Instance)
        .expect("an Instance shape")
        .slots_per_chunk;
    let held = first / per_chunk;
    let free = committed - 1;
    assert_ne!(held, free, "A's chunk and the free one differ");
    let evacuation = engine::chunk::Evacuation {
        moves: vec![(held, free)],
    };
    let before = span(&shell);
    let refused = shell.evacuate_with(&evacuation, &[(vec![u32::MAX - 1], 64)]);
    assert!(
        refused.is_err(),
        "a channel with no span refuses the evacuation"
    );
    assert_eq!(
        span(&shell),
        before,
        "the refused evacuation left the table"
    );
    assert_eq!(read(&mut shell), marked, "and A's bytes where they lay");

    shell
        .evacuate_with(&evacuation, &[])
        .expect("the same moves go through alone");
    assert_ne!(span(&shell), before, "A's state chunk moved");
    assert_eq!(read(&mut shell), marked, "its bytes with it");
    fire(&mut shell, word, &tokens, &attach);
    shell.drain().expect("A fires where its state went");
    shell.close_program_instance(a).expect("A closes");
}
