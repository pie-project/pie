#![cfg(feature = "device")]
//! A guest program's state lies in `Instance` slots: it changes owner clean,
//! and parks, unparks and evacuations move it whole or not at all.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::serve::{Attached, StepView};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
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

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const KV_ROW: &str = "kv";
/// A decode row a lane: 64 lanes are a fire of 64 rows.
const ROWS: u32 = 1;
const LANES: u32 = 64;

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
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::Off, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(
            trace,
            &contract,
            path,
            Budget::new(LANES, LANES * ROWS),
            64,
            LANES,
        )
    })
    .expect("the shell loads");
    for slot in 0..LANES {
        shell.open(slot).expect("the slot opens");
    }
    shell
}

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
    let stages = compile_bound(&bound);
    let launch = eta_compiler::codegen::launch::build(&bound, &stages);
    let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
    shell
        .register_program(&ProgramRegistration {
            program_hash: 0x9e57,
            emitted_kernels: emit_program(backend, &stages, &bound),
            emitter_version: backend.emitter_version(),
            region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
            launch,
            ..Default::default()
        })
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
/// taking; an unpark's fresh room reads zero though garbage lay there.
#[test]
fn a_guests_state_reads_zero_when_its_slots_change_owner() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("guest-state-owner", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4251).write(dir.path());
    let word = trace.facts.word(&Request::new(ROWS, false));
    let tokens: Vec<Vec<u32>> = vec![vec![7]];

    let mut shell = shell(trace, &path);
    let facts = shell.chunk_facts().expect("the chunk facts");
    let segments = facts.segments.committed.max(1);
    shell
        .commit_segments(segments)
        .expect("the first segment commits");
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
        let id = shell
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
                    instance: slots.0.clone(),
                    rings: slots.1.clone(),
                    scratch: scratch.clone(),
                    pair: pair.clone(),
                    pair_generation: generation,
                },
            )
            .expect("the instance binds");
        (id, slots)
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
    let (a, _) = bind(&mut shell, &mut guest, &scratch, &pair, 1);
    fire(&mut shell, word, &tokens, &attach(a));
    shell.drain().expect("the device drains");
    // Whatever A's launches left, A's bytes are in its scratch as it closes.
    foreign(&shell, &scratch, state.instance_bytes());
    shell.close_program_instance(a).expect("A closes");
    // The pair's slots went back with A's close and another owner wrote them.
    foreign(&shell, &pair, state.per_pair);

    let (b, b_slots) = bind(&mut shell, &mut guest, &scratch, &pair, 2);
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

    // An unpark: fresh room holding garbage reads zero once B is there.
    let (fresh, fresh_pair) = guest.places((program, "unparked"), &state);
    foreign(&shell, &fresh, state.instance_bytes());
    foreign(&shell, &fresh_pair, state.per_pair);
    // Its items stay where they lie; its state moves.
    shell
        .rebind_program(
            b,
            backend_cuda::program::Slots {
                instance_chunks: None,
                instance: b_slots.0,
                rings: b_slots.1,
                scratch: fresh.clone(),
                pair: fresh_pair.clone(),
                pair_generation: 3,
            },
        )
        .expect("the unpark rebinds");
    assert!(
        zero(&mut shell, &fresh, state.instance_bytes()),
        "the unparked scratch holds none of the room's last bytes"
    );
    assert!(
        zero(&mut shell, &fresh_pair, state.per_pair),
        "the unparked pair holds none of the room's last bytes"
    );
    fire(&mut shell, word, &tokens, &attach(b));
    shell.drain().expect("the device drains");
    shell.close_program_instance(b).expect("B closes");
}

/// An evacuation under a kept park (`engine::Rebind::Parked { kept }`):
/// instance A parks with its tables kept in place, and the chunk holding
/// them moves. A's claim moves with them: an instance bound at A's own refs
/// (now the new bytes) is refused by name, and one bound in the chunk now
/// lying on A's old bytes binds. A's unpark rebinds it at the same refs and
/// it answers as before the move. Unmoved, A's claim would stand on the old
/// bytes: the first bind would pass over A's tables and the second be
/// refused on a stale claim.
#[test]
fn an_evacuation_moves_a_kept_park_s_claim_and_tables() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("guest-kept-evac", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4261).write(dir.path());
    let word = trace.facts.word(&Request::new(ROWS, false));
    let tokens: Vec<Vec<u32>> = vec![vec![11]];

    let mut shell = shell(trace, &path);
    let facts = shell.chunk_facts().expect("the chunk facts");
    let segments = facts.segments.committed.max(1);
    shell
        .commit_segments(segments)
        .expect("the first segment commits");
    let committed = segments * facts.segment_chunks;
    let mut guest = crate::guest::Guest::of(&facts, committed);
    let per_chunk = facts
        .shapes
        .iter()
        .find(|shape| shape.role == engine::chunk::SlotRole::Instance)
        .expect("the load states the Instance shape")
        .slots_per_chunk;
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
    let bind = |shell: &mut Shell,
                instance: Vec<u32>,
                rings: Vec<engine::program::RingSlots>,
                scratch: &engine::ScratchPlace,
                pair: &engine::ScratchPlace,
                generation: u64| {
        shell.bind_program(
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
                pair: pair.clone(),
                pair_generation: generation,
            },
        )
    };
    let attach = |instance| {
        [Attached {
            lane: 0,
            lanes: 1,
            instance,
            adapter_only: false,
        }]
    };
    let argmax = |shell: &mut Shell, instance| {
        let cell = shell
            .program_instance(instance)
            .expect("the instance settles")
            .expect("the instance")
            .take(0)
            .expect("its channel reads")
            .expect("its epilogue put a cell");
        i32::from_le_bytes(cell[..4].try_into().expect("an i32 cell"))
    };

    let (scratch, pair) = guest.places((program, extents), &state);
    let a_slots = guest.slots(
        &shell.program_facts(program).expect("the program's facts"),
        |_| false,
    );
    let a = bind(
        &mut shell,
        a_slots.0.clone(),
        a_slots.1.clone(),
        &scratch,
        &pair,
        1,
    )
    .expect("A binds");
    let before = fire(&mut shell, word, &tokens, &attach(a));
    shell.drain().expect("the device drains");
    let put = argmax(&mut shell, a);

    shell
        .park_program(a, true)
        .expect("A parks, its tables kept in place");
    // A's tables' chunk onto the last chunk backed: the chunk that lay
    // there takes the bytes A's tables left.
    let tables = a_slots.0[0] / per_chunk;
    // The last chunk of state backed (chunk 0 is the null chunk).
    let onto = committed.min(facts.state_chunks() + 1) - 1;
    assert_ne!(tables, onto);
    shell
        .evacuate(&engine::chunk::Evacuation {
            moves: vec![(tables, onto)],
        })
        .expect("the chunk moves under the kept park");

    // At A's own refs, the new bytes: A's.
    let (c_scratch, c_pair) = guest.places((program, "c"), &state);
    let c_rings = guest.slots(
        &shell.program_facts(program).expect("the program's facts"),
        |_| false,
    );
    let refused = bind(
        &mut shell,
        a_slots.0.clone(),
        c_rings.1.clone(),
        &c_scratch,
        &c_pair,
        4,
    );
    let why =
        refused.expect_err("an instance at A's refs overlaps A's kept tables where they moved");
    assert!(
        why.to_string().contains(&format!("instance {}", a.0)),
        "refused naming A: {why}"
    );
    // In the chunk now lying on A's old bytes: free of A.
    let displaced: Vec<u32> = a_slots
        .0
        .iter()
        .map(|&r| onto * per_chunk + r % per_chunk)
        .collect();
    let (b_scratch, b_pair) = guest.places((program, "b"), &state);
    let b = bind(&mut shell, displaced, c_rings.1, &b_scratch, &b_pair, 5)
        .expect("B binds on the bytes A's tables left, no stale claim");

    let (fresh, fresh_pair) = guest.places((program, "unparked"), &state);
    shell
        .rebind_program(
            a,
            backend_cuda::program::Slots {
                instance_chunks: None,
                instance: a_slots.0,
                rings: a_slots.1,
                scratch: fresh,
                pair: fresh_pair,
                pair_generation: 3,
            },
        )
        .expect("A's unpark claims its moved tables");
    let after = fire(&mut shell, word, &tokens, &attach(a));
    shell.drain().expect("the device drains");
    assert_eq!(after, before, "A answers as before the move");
    assert_eq!(argmax(&mut shell, a), put, "A's epilogue puts what it put");
    for instance in [a, b] {
        shell
            .close_program_instance(instance)
            .expect("the instance closes");
    }
}

/// An evacuation is all or nothing (`Pool::evacuate`): one whose last
/// check fails moves nothing. Instance A's state chunk is evacuated, and
/// the evacuation also names a channel whose slots cannot be spanned, the
/// check that once ran after the copy and the table change. It is refused,
/// and A's state lies where it lay, its bytes as they were; the same moves
/// with no such channel then go through, the bytes with them, and A fires
/// where they went.
#[test]
fn an_evacuation_refused_late_moves_nothing() {
    if !crate::common::require_device() {
        return;
    }
    let trace = poem::trace_hybrid("guest-evacuation-atomic", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4257).write(dir.path());
    let word = trace.facts.word(&Request::new(ROWS, false));
    let tokens: Vec<Vec<u32>> = vec![vec![7]];

    let mut shell = shell(trace, &path);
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
