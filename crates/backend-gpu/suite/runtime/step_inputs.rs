//! A forward reads its guest input from the cell the pass of the frame
//! before put, each frame submitted behind the one before: a sampler's
//! first step, a program of two stages, then its later steps, another of
//! one, each feeding the next forward's input and stepping it.

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use engine::Engine;
use engine::channel::ChannelSeed;
use engine::fire::{Attachment, FrameSubmission, InputFeed, Lane, Readout, Step};
use engine::program::{InstanceBinding, InstanceId, ProgramId};
use engine::{ChannelId, ScratchPlace};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::Request;

use super::outputs::{
    EXTENTS, LAYERS, Outputs, T, WIDTH, channel, loaded_flight, output_decls, registration_of,
};
use super::slots::Slots;

const THETA: f32 = 10_000.0;

/// The frames after the first.
const LATER: u32 = 3;

/// The forward's input `t` (channel 0, one value, seeded where `seeded`)
/// and where the host reads each forward's `stack` (channel 1).
fn channels(seeded: bool) -> Vec<ChannelDecl> {
    vec![
        ChannelDecl {
            shape: Shape::matrix(1, 1),
            dtype: ChanDType::Concrete(EtaDtype::F32),
            capacity: 1,
            host_role: HostRole::None,
            seeded,
        },
        ChannelDecl {
            shape: Shape::matrix(LAYERS, WIDTH),
            dtype: ChanDType::Concrete(EtaDtype::F32),
            capacity: LATER + 1,
            host_role: HostRole::Reader,
            seeded: false,
        },
    ]
}

/// Puts the forward's `stack` out for the host, and doubles `t` for the
/// next forward.
fn stepping() -> Vec<Op> {
    vec![
        Op::Output {
            index: 0,
            lane: 0,
            shape: Shape::matrix(LAYERS, WIDTH),
            dtype: EtaDtype::F32,
        },
        Op::ChanPut { chan: 1, value: 0 },
        Op::ChanTake(0),
        Op::Add(1, 1),
        Op::ChanPut { chan: 0, value: 2 },
    ]
}

/// A sampler's first step: a prologue reading `t`, and the epilogue.
fn first_step() -> TraceContainer {
    TraceContainer {
        names: vec!["stack".to_string()],
        channels: channels(true),
        ports: Vec::new(),
        stages: vec![
            StageProgram {
                stage: Stage::Prologue,
                ops: vec![Op::ChanRead(0), Op::Neg(0)],
            },
            StageProgram {
                stage: Stage::Epilogue,
                ops: stepping(),
            },
        ],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// A sampler's later steps: the epilogue alone.
fn next_step() -> TraceContainer {
    TraceContainer {
        names: vec!["stack".to_string()],
        channels: channels(false),
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: stepping(),
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// The miniature's `stack` at input `t`: each layer's sinusoid of `t` at
/// the layer's scale.
fn stack(t: f32) -> Vec<f32> {
    let half = (WIDTH / 2) as usize;
    (0..LAYERS as usize)
        .flat_map(|layer| {
            let at = t * (layer + 1) as f32;
            (0..WIDTH as usize).map(move |c| {
                let angle = at * (-THETA.ln() * (c % half) as f32 / half as f32).exp();
                if c < half { angle.cos() } else { angle.sin() }
            })
        })
        .collect()
}

/// Each frame's forward reads the `t` the pass of the frame before put:
/// `T` seeded, then doubled by each pass, the first program's and the
/// later one's, every frame submitted behind the one before with a
/// completion sink, as the runtime posts them.
#[test]
fn a_forward_reads_the_input_the_pass_of_the_frame_before_put() {
    let Some(mut loaded) = loaded_flight(
        "step-inputs",
        &Outputs,
        4,
        None,
        crate::gpu::device_boot(),
        2,
    ) else {
        return;
    };
    let decls = output_decls(&loaded.caps);
    let mut register = |program: TraceContainer, hash: u64| -> ProgramId {
        engine::Programs::register(&mut loaded.engine, &registration_of(&decls, program, hash))
            .expect("the program registers")
    };
    let (first, next) = (register(first_step(), 0x5e1), register(next_step(), 0x5e2));
    let chunks = &loaded.caps.caps.chunks;
    let mut slots = Slots::of(chunks, chunks.segment_chunks - 1, chunks.segment_chunks - 2);
    let t_input = loaded
        .trace
        .inputs
        .iter()
        .position(|input| input.name == "t")
        .expect("the miniature reads `t`") as u32;
    let word = loaded
        .trace
        .facts
        .word(&Request::new(EXTENTS.token_count, false));
    let ids = [
        ChannelId(1 << 25),
        ChannelId((1 << 25) + 1),
        ChannelId((1 << 25) + 2),
    ];
    for (id, decl) in ids.iter().zip([
        &first_step().channels[0],
        &first_step().channels[1],
        &next_step().channels[1],
    ]) {
        let dims = decl.shape.dims().to_vec();
        let mut opened = channel(*id, dims, EtaDtype::F32, decl.host_role, decl.capacity);
        opened.seeded = decl.seeded;
        slots.register(&mut loaded.engine, opened);
    }
    let mut bind = |program: ProgramId, channels: [ChannelId; 2], seed: bool| -> InstanceId {
        let binding = InstanceBinding {
            program,
            channels: channels.to_vec(),
            seeds: if seed {
                vec![ChannelSeed {
                    channel: 0,
                    bytes: T.to_le_bytes().to_vec(),
                }]
            } else {
                Vec::new()
            },
            geometry: GeometryClass::Host,
            extents: EXTENTS,
            ..InstanceBinding::default()
        };
        let binding = slots.binding(&loaded.engine, binding, &channels);
        engine::Programs::bind(&mut loaded.engine, &binding)
            .expect("the instance binds")
            .id
    };
    let first = bind(first, [ids[0], ids[1]], true);
    let next = bind(next, [ids[0], ids[2]], false);
    let (tell, told) = mpsc::channel();
    let tell = Mutex::new(tell);
    engine::Completion::on_complete(
        &mut loaded.engine,
        Arc::new(move |at, _| {
            let _ = tell.lock().expect("the sink's sender").send(at);
        }),
    );
    let step = |instance: InstanceId| Step {
        lanes: vec![Lane {
            slot: 0,
            word,
            tokens: vec![3, 11, 7],
            readout: Readout::Last,
            kv_less: true,
            inputs: vec![InputFeed {
                id: t_input,
                channel: ids[0],
            }],
            ..Lane::default()
        }],
        attachments: vec![Attachment {
            lane: 0,
            lanes: 1,
            instance,
            adapter_only: false,
            scratch: ScratchPlace::None,
        }],
        media: Vec::new(),
        voxels: Vec::new(),
        shape: None,
    };
    let mut last = None;
    for (k, instance) in std::iter::once(first)
        .chain(std::iter::repeat_n(next, LATER as usize))
        .enumerate()
    {
        last = Some(
            (loaded.engine)
                .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step(instance)))
                .unwrap_or_else(|why| panic!("frame {k} fires: {why}")),
        );
    }
    let mut ticket = last.expect("a frame was submitted");
    (loaded.engine)
        .settle_frame(&mut ticket)
        .expect("the last frame settles");
    if engine::Completion::asynchronous(&loaded.engine) {
        for k in 0..=LATER {
            told.recv_timeout(Duration::from_secs(60))
                .unwrap_or_else(|_| panic!("frame {k} is told"));
        }
    }
    let mut read = |instance: InstanceId| -> Vec<f32> {
        let cell = engine::Channels::take(&mut loaded.engine, instance, 1)
            .expect("the channel reads")
            .expect("the forward's stack was put");
        cell.as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let got: Vec<Vec<f32>> = std::iter::once(read(first))
        .chain((0..LATER).map(|_| read(next)))
        .collect();
    for (k, got) in got.iter().enumerate() {
        let t = T * (1u32 << k) as f32;
        let want = stack(t);
        assert_eq!(got.len(), want.len(), "frame {k}: a whole stack");
        for (c, (have, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                (have - want).abs() <= 2e-2 * want.abs().max(1.0),
                "frame {k} column {c}: the forward read t = {t} as the pass before put it, \
                 and answered {have} against {want}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&loaded.dir);
}
