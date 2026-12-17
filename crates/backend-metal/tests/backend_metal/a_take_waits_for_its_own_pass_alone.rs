#![cfg(target_vendor = "apple")]

//! A host take waits for the pass that put the cell it takes, and for no
//! other. Instance X (a prompt pass: it does not run ahead) shares its token
//! ring with instance Y (the decode behind it), as served instances do;
//! X's reader ring is its own. Frame 1 fires X and lands; frame 2 fires Y
//! and is held on the device (`device::hold_next_frame`). X's take answers
//! the cell frame 1 put while frame 2 is still to run: Y's pass touches no
//! cell of X's reader ring. Waiting it out told a prompt's first token a
//! decode step late.
//!
//! And under two passes in flight an instance's reader ring is reused as
//! the host takes from it: a decode envelope with a reader ring of two
//! cells, each pass staged while the one before it flies, hands the host
//! the cells a pass at a time does.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_ir::container::{
    ChanDType, ChannelDecl, HostRole, PortBinding, PortSource, StageProgram, TraceContainer,
};
use eta_ir::op::Op;
use eta_ir::registry::{Axis, EngineCaps, GeometryClass, OutputDecl, Port, PortMask, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};

use backend_metal::serve::{Attached, Seated, StepView};
use backend_metal::{Done, Lane, Shell};
use engine::frame::Shell as FrameShell;
use engine::program::ProgramRegistration;

use super::a_scattered_pool_serves_the_same_logits::{Fixture, fixture_of, load_ahead, word};

const ROWS: u32 = 1;

const FIRST_TOKEN: i32 = 42;

/// The token ring X and Y share.
const SHARED_TOKEN: engine::ChannelId = engine::ChannelId(91);

/// A decode envelope's least form, its reader ring `reader_cells` deep:
/// its token rides channel 1 (`tok`, seeded), which `embed_tokens` reads;
/// the epilogue puts the logits' argmax on channel 0 for the host and as
/// the next token on `tok`.
fn program(vocab: u32, reader_cells: u32) -> ProgramRegistration {
    let logits = OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: vocab,
        dtype: eta_ir::Dtype::F32,
        layers: 0,
        readout: true,
    };
    let container = TraceContainer {
        names: vec!["logits".to_string()],
        channels: vec![
            ChannelDecl {
                shape: Shape::vector(1),
                dtype: ChanDType::Concrete(EtaDtype::I32),
                capacity: reader_cells,
                host_role: HostRole::Reader,
                seeded: false,
            },
            ChannelDecl {
                shape: Shape::vector(1),
                dtype: ChanDType::Concrete(EtaDtype::I32),
                capacity: 2,
                host_role: HostRole::None,
                seeded: true,
            },
        ],
        ports: vec![PortBinding {
            port: Port::EmbedTokens,
            source: PortSource::Channel(1),
        }],
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                Op::Output {
                    index: 0,
                    lane: 0,
                    shape: Shape::matrix(1, vocab),
                    dtype: EtaDtype::F32,
                },
                Op::ReduceArgmax(0),
                Op::ChanPut { chan: 0, value: 1 },
                Op::ChanTake(1),
                Op::ChanPut { chan: 1, value: 1 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    };
    let bound = eta_ir::validate::bind(
        container,
        vec![vec![logits]],
        EngineCaps {
            lora: true,
            attn_page_mask: true,
        },
    )
    .expect("the program binds");
    let stages = compile_bound(&bound);
    let backend = Backend::parse("metal").expect("the metal codegen backend");
    ProgramRegistration {
        program_hash: bound.hash,
        emitted_kernels: emit_program(backend, &stages, &bound),
        emitter_version: backend.emitter_version(),
        launch: eta_compiler::codegen::launch::build(&bound, &stages),
        ..Default::default()
    }
}

/// Binds an instance of `program` at `slot`'s places as `geometry`, its
/// channels `channels` (one registered shared is shared, any other its
/// own), `tok` seeded with [`FIRST_TOKEN`].
fn bind(
    shell: &mut Shell,
    program: engine::ProgramId,
    slot: u32,
    geometry: GeometryClass,
    channels: &[engine::ChannelId],
) -> engine::InstanceId {
    let facts = shell.program_facts(program).expect("the program's facts");
    let layout = shell.pool_layout();
    let instance = layout.instance.expect("an instance shape");
    let channel = layout.channel.expect("a channel shape");
    let free = layout.free_chunk();
    let base = (free + slot) * instance.per_chunk;
    let slots: Vec<u32> = (base..base + facts.instance.slots).collect();
    let mut next = (free + 2 + slot) * channel.per_chunk;
    let rings: Vec<engine::RingSlots> = facts
        .rings
        .iter()
        .map(|ring| {
            let slots = (next..next + ring.footprint.slots).collect();
            next += ring.footprint.slots;
            engine::RingSlots {
                chunks: None,
                channel: ring.channel,
                slots,
            }
        })
        .collect();
    let extents = eta_exec::Extents {
        row_count: ROWS,
        token_count: ROWS,
        sampled_rows: 1,
        query_len: ROWS,
        ..eta_exec::Extents::default()
    };
    let (scratch, pair) = crate::guest_places(shell, program, &extents, slot);
    shell
        .bind_program(
            program,
            &[(1, FIRST_TOKEN.to_le_bytes().to_vec())],
            extents,
            geometry,
            PortMask::DECODE_ENVELOPE,
            channels,
            &slots,
            &rings,
            &scratch,
            &pair,
            0,
        )
        .expect("the instance binds")
}

type Heard = (engine::StepDone, engine::StepOutcome);

/// Submits step `frame`: instance `id`'s lane at `slot`, harvesting
/// nothing.
fn submit(
    shell: &mut Shell,
    fixture: &Fixture,
    id: engine::InstanceId,
    slot: u32,
    frame: u64,
    tx: &mpsc::Sender<Heard>,
) {
    let tx = std::sync::Mutex::new(tx.clone());
    let sink: engine::CompletionSink = std::sync::Arc::new(move |at, outcome| {
        let _ = tx.lock().unwrap().send((at, outcome));
    });
    let tokens = [7u32];
    let lanes = [Seated {
        held: Some(0),
        ..Seated::of(Lane {
            slot,
            word: word(&fixture.trace, 1),
            tokens: &tokens,
        })
    }];
    let attached = [Attached {
        lane: 0,
        lanes: 1,
        instance: id,
        adapter_only: false,
    }];
    let at = engine::StepDone {
        frame: engine::FrameId(frame),
        step: 0,
    };
    let prepared = FrameShell::prepare(
        shell,
        StepView {
            lanes: &lanes,
            attachments: &attached,
            media: &[],
            clips: &[],
            done: Some(Done { at, sink }),
        },
        None,
    )
    .unwrap_or_else(|why| panic!("step {frame} prepares: {why}"));
    let enqueued = FrameShell::enqueue(shell, prepared).expect("the fire enqueues");
    FrameShell::settle(shell, enqueued).expect("the fire settles");
}

fn heard(rx: &mpsc::Receiver<Heard>, frame: u64) {
    let (at, outcome) = rx
        .recv_timeout(Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("step {frame} is told"));
    assert_eq!(at.frame, engine::FrameId(frame), "told in order");
    assert!(
        outcome.faulted.is_empty(),
        "step {frame} commits: {outcome:?}"
    );
}

/// The next cell of instance `id`'s reader ring, if one is committed.
fn take(shell: &mut Shell, id: engine::InstanceId) -> Option<Vec<u8>> {
    shell
        .program_instance_taking(id, 0)
        .expect("the reader channel reads")
        .expect("the instance is bound")
        .take(0)
        .expect("a take")
}

/// A shell and its vocabulary: a plain fire's logits' width.
fn shell_of(fixture: &Fixture) -> (Shell, u32) {
    let mut shell = load_ahead(fixture, 1024, None, engine::runahead::Runahead::of(2));
    shell.open(3).expect("a probe slot opens");
    let probe = [99u32];
    let logits = shell
        .fire_seated(&[Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 3,
                word: word(&fixture.trace, 1),
                tokens: &probe,
            })
        }])
        .expect("a plain fire lands");
    (shell, logits[0].len() as u32)
}

/// X's take, frame 2 (Y, X's ring sharer) held on the device where
/// `held`: the cell, and how long the take took.
fn prompt_take(fixture: &Fixture, held: bool) -> (Vec<u8>, Duration) {
    let (mut shell, vocab) = shell_of(fixture);
    let shape = backend_metal::program::ChannelShape {
        capacity: 2,
        numel: 1,
        dtype: eta_ir::Dtype::I32,
    };
    let footprint = shell
        .ring_facts(shape)
        .expect("a ring shape")
        .footprint
        .slots;
    let layout = shell.pool_layout();
    let per_chunk = layout.channel.expect("a channel shape").per_chunk;
    let first = (layout.free_chunk() + 6) * per_chunk;
    let run: Vec<u32> = (first..first + footprint).collect();
    shell
        .register_shared_channel(SHARED_TOKEN, shape, &run)
        .expect("the shared token ring registers");
    let program = shell
        .register_program(&program(vocab, 4))
        .expect("the program registers");
    // X a prompt pass (host geometry: it does not run ahead), Y a decode
    // envelope; each reader ring its own, the token ring shared.
    let x = bind(
        &mut shell,
        program,
        0,
        GeometryClass::Host,
        &[engine::ChannelId(80), SHARED_TOKEN],
    );
    let y = bind(
        &mut shell,
        program,
        1,
        GeometryClass::DecodeEnvelope,
        &[engine::ChannelId(81), SHARED_TOKEN],
    );
    assert!(
        !shell.programs_runs_ahead(x),
        "a host-geometry instance does not run ahead"
    );
    shell.open(0).expect("X's slot opens");
    shell.open(1).expect("Y's slot opens");
    let (tx, rx) = mpsc::channel();
    submit(&mut shell, fixture, x, 0, 1, &tx);
    heard(&rx, 1);
    if held {
        backend_metal::device::hold_next_frame();
    }
    submit(&mut shell, fixture, y, 1, 2, &tx);
    // Let go from a thread of its own, so a take that waits on frame 2
    // ends, late, rather than hangs.
    let release =
        held.then(|| backend_metal::device::release_held_frame_after(Duration::from_secs(3)));
    if !held {
        heard(&rx, 2);
    }
    let started = Instant::now();
    let cell = take(&mut shell, x).expect("frame 1 put X's argmax");
    let took = started.elapsed();
    if held {
        assert_eq!(
            shell.frames_carrying(y),
            1,
            "frame 2 is still in flight once X's take answered"
        );
    }
    if let Some(release) = release {
        release.join().expect("the release thread ends");
        heard(&rx, 2);
    }
    shell.reap().expect("the landed steps publish");
    assert!(take(&mut shell, y).is_some(), "frame 2 put Y's argmax");
    shell.close_program_instance(x).expect("X closes");
    shell.close_program_instance(y).expect("Y closes");
    (cell, took)
}

#[test]
fn a_take_answers_its_pass_while_a_sharers_frame_flies() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen3(layers=2,size=0p6b)", None);
    let (serial, _) = prompt_take(&fixture, false);
    let (held, took) = prompt_take(&fixture, true);
    assert_eq!(held, serial, "the take answers the cell frame 1 put");
    assert!(
        took < Duration::from_secs(1),
        "X's take waited {took:?}: it waited out frame 2, Y's, which touches no cell of \
         X's reader ring"
    );
}

/// The cells of `passes` passes of one decode envelope whose reader ring
/// holds two, taken a pass at a time: with `airborne`, each pass is staged
/// while the one before it flies, held on the device until the host took
/// the cell the one before it put.
fn reader_cells(fixture: &Fixture, passes: u64, airborne: bool) -> Vec<Vec<u8>> {
    let (mut shell, vocab) = shell_of(fixture);
    let program = shell
        .register_program(&program(vocab, 2))
        .expect("the program registers");
    let id = bind(
        &mut shell,
        program,
        0,
        GeometryClass::DecodeEnvelope,
        &[engine::ChannelId(80), engine::ChannelId(81)],
    );
    assert!(
        shell.programs_runs_ahead(id),
        "a decode envelope runs ahead"
    );
    shell.open(0).expect("the envelope's slot opens");
    let (tx, rx) = mpsc::channel();
    let mut cells = Vec::new();
    for frame in 1..=passes {
        if airborne && frame > 1 {
            backend_metal::device::hold_next_frame();
        }
        submit(&mut shell, fixture, id, 0, frame, &tx);
        if airborne && frame > 1 {
            assert_eq!(
                shell.frames_carrying(id),
                2,
                "pass {frame} is staged while pass {} flies",
                frame - 1
            );
            heard(&rx, frame - 1);
            cells.push(take(&mut shell, id).expect("the pass before put its cell"));
            assert_eq!(
                shell.frames_carrying(id),
                1,
                "pass {frame} still flies once the take answered"
            );
            backend_metal::device::release_held_frame();
        } else if !airborne {
            heard(&rx, frame);
            cells.push(take(&mut shell, id).expect("the pass put its cell"));
        }
    }
    if airborne {
        heard(&rx, passes);
        cells.push(take(&mut shell, id).expect("the last pass put its cell"));
    }
    assert!(take(&mut shell, id).is_none(), "each cell is taken once");
    shell
        .close_program_instance(id)
        .expect("the instance closes");
    cells
}

#[test]
fn a_reader_ring_is_reused_as_the_host_takes_under_two_passes_in_flight() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen3(layers=2,size=0p6b)", None);
    let serial = reader_cells(&fixture, 6, false);
    let airborne = reader_cells(&fixture, 6, true);
    assert_eq!(serial.len(), 6, "a cell a pass");
    assert_eq!(
        airborne, serial,
        "a pass staged while the one before it flies puts its cell where the host takes it, \
         over a ring of two reused three times"
    );
}
