//! A read of a cell the device keeps sees the newest put in queue order:
//! a prologue reading what the epilogue put the step before, an epilogue
//! reading what the prologue put in the same step, and a second program
//! reading what the first one put, each with the value of its own
//! turn, whether the put it reads is a step ahead's or has landed. A cell
//! a pass keeps on the device is never put in the host ring, so a read of
//! the ring would see the seed, or nothing.

use engine::Engine;
use engine::channel::ChannelSeed;
use engine::fire::{Attachment, FrameSubmission, Lane, Readout, Step};
use engine::program::{BindExtents, InstanceBinding, InstanceId, ProgramId};
use engine::{ChannelId, ScratchPlace};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::Request;

use super::outputs::{Loaded, Rows, channel, loaded_flight, registration_of};
use super::slots::Slots;

/// The kept cell's width: past the bytes a pass keeps on the device
/// (`backend_gpu::guest::defer::KEEP_BYTES`).
const WIDE: u32 = 16 << 10;

const STEPS: u32 = 8;

/// A cell under the bytes a pass keeps on the device: its puts land on the
/// host, and the next take reads the ring.
const NARROW: u32 = 1;

fn decl(host_role: HostRole, seeded: bool) -> ChannelDecl {
    decl_of(WIDE, host_role, seeded)
}

fn decl_of(width: u32, host_role: HostRole, seeded: bool) -> ChannelDecl {
    ChannelDecl {
        shape: Shape::matrix(1, width),
        dtype: ChanDType::Concrete(EtaDtype::F32),
        capacity: 1,
        host_role,
        seeded,
    }
}

/// A prologue reading the kept cell (channel 0) and putting it where the
/// host reads it (channel 1), and an epilogue taking the cell and putting
/// its negation back: the prologue of step `k` reads `(-1)^k`.
fn read_by_prologue() -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::None, true), {
            let mut read = decl(HostRole::Reader, false);
            read.capacity = 2;
            read
        }],
        ports: Vec::new(),
        stages: vec![
            StageProgram {
                stage: Stage::Prologue,
                ops: vec![Op::ChanRead(0), Op::ChanPut { chan: 1, value: 0 }],
            },
            StageProgram {
                stage: Stage::Epilogue,
                ops: vec![
                    Op::ChanTake(0),
                    Op::Neg(0),
                    Op::ChanPut { chan: 0, value: 1 },
                ],
            },
        ],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// A prologue taking the kept cell (channel 0) and putting its negation
/// back, and an epilogue reading the cell and putting it where the host
/// reads it (channel 1): the epilogue of step `k` reads the prologue's put
/// of the same step, `(-1)^(k+1)`.
fn read_by_epilogue() -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::None, true), {
            let mut read = decl(HostRole::Reader, false);
            read.capacity = 2;
            read
        }],
        ports: Vec::new(),
        stages: vec![
            StageProgram {
                stage: Stage::Prologue,
                ops: vec![
                    Op::ChanTake(0),
                    Op::Neg(0),
                    Op::ChanPut { chan: 0, value: 1 },
                ],
            },
            StageProgram {
                stage: Stage::Epilogue,
                ops: vec![Op::ChanRead(0), Op::ChanPut { chan: 1, value: 0 }],
            },
        ],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// An epilogue taking the kept cell and putting its negation back.
fn keeper() -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::None, true)],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![
                Op::ChanTake(0),
                Op::Neg(0),
                Op::ChanPut { chan: 0, value: 1 },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// An epilogue reading the other program's kept cell and putting it where
/// the host reads it.
fn reader() -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::None, false), {
            let mut read = decl(HostRole::Reader, false);
            read.capacity = 2;
            read
        }],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![Op::ChanRead(0), Op::ChanPut { chan: 1, value: 0 }],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// A narrow cell (channel 0) and where the host reads it (channel 1).
fn narrow_channels(seeded: bool) -> Vec<ChannelDecl> {
    let mut read = decl_of(NARROW, HostRole::Reader, false);
    read.capacity = STEPS;
    vec![decl_of(NARROW, HostRole::None, seeded), read]
}

/// A sampler's first step, two stages: a prologue reading the narrow cell
/// out for the host, and an epilogue doubling it and putting it out too.
fn first_step() -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels: narrow_channels(true),
        ports: Vec::new(),
        stages: vec![
            StageProgram {
                stage: Stage::Prologue,
                ops: vec![Op::ChanRead(0), Op::ChanPut { chan: 1, value: 0 }],
            },
            StageProgram {
                stage: Stage::Epilogue,
                ops: doubling(),
            },
        ],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// A sampler's later steps, one stage: an epilogue doubling the narrow cell
/// the first step's program put and putting it out for the host.
fn next_step() -> TraceContainer {
    TraceContainer {
        names: Vec::new(),
        channels: narrow_channels(false),
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: doubling(),
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

/// Takes the narrow cell, doubles it, puts it back and out for the host.
fn doubling() -> Vec<Op> {
    vec![
        Op::ChanTake(0),
        Op::Add(0, 0),
        Op::ChanPut { chan: 0, value: 1 },
        Op::ChanPut { chan: 1, value: 1 },
    ]
}

struct Rig {
    loaded: Loaded,
    slots: Slots,
    word: u64,
}

impl Rig {
    /// Two frames in flight.
    fn new(tag: &str) -> Option<Rig> {
        let loaded = loaded_flight(tag, &Rows, 4, None, crate::gpu::device_boot(), 2)?;
        let chunks = &loaded.caps.caps.chunks;
        let slots = Slots::of(chunks, chunks.segment_chunks - 1, chunks.segment_chunks - 2);
        let word = loaded.trace.facts.word(&Request::new(3, false));
        Some(Rig {
            loaded,
            slots,
            word,
        })
    }

    fn register(&mut self, program: TraceContainer, hash: u64) -> ProgramId {
        engine::Programs::register(
            &mut self.loaded.engine,
            &registration_of(&[], program, hash),
        )
        .expect("the program registers")
    }

    /// Registers `id` as `decl` states it, where it is not yet registered.
    fn open(&mut self, id: ChannelId, decl: &ChannelDecl) {
        let mut opened = channel(
            id,
            decl.shape.dims().to_vec(),
            EtaDtype::F32,
            decl.host_role,
            decl.capacity,
        );
        opened.seeded = decl.seeded;
        self.slots.register(&mut self.loaded.engine, opened);
    }

    /// An instance of `program` over `channels`, the kept one seeded with
    /// ones where `seed`.
    fn bind(&mut self, program: ProgramId, channels: &[ChannelId], seed: bool) -> InstanceId {
        let seeded: &[(u32, u32)] = if seed { &[(0, WIDE)] } else { &[] };
        self.bind_seeded(program, channels, seeded)
    }

    /// An instance of `program` over `channels`, each listed channel seeded
    /// with as many ones as its width.
    fn bind_seeded(
        &mut self,
        program: ProgramId,
        channels: &[ChannelId],
        seeded: &[(u32, u32)],
    ) -> InstanceId {
        let seeds = (seeded.iter())
            .map(|&(channel, width)| ChannelSeed {
                channel,
                bytes: (0..width).flat_map(|_| 1f32.to_le_bytes()).collect(),
            })
            .collect();
        let binding = InstanceBinding {
            program,
            channels: channels.to_vec(),
            seeds,
            geometry: GeometryClass::Host,
            extents: BindExtents {
                row_count: 1,
                token_count: 3,
                sampled_rows: 1,
                query_len: 3,
                key_len: 1,
            },
            ..InstanceBinding::default()
        };
        let engine = &mut self.loaded.engine;
        let binding = self.slots.binding(engine, binding, channels);
        engine::Programs::bind(engine, &binding)
            .expect("the instance binds")
            .id
    }

    /// A step of one lane a listed instance, each attached to its own.
    fn step(&self, instances: &[InstanceId]) -> Step {
        Step {
            lanes: (0..instances.len() as u32)
                .map(|slot| Lane {
                    slot,
                    word: self.word,
                    tokens: vec![3, 11, 7],
                    readout: Readout::Last,
                    kv_less: true,
                    ..Lane::default()
                })
                .collect(),
            attachments: (0..)
                .zip(instances)
                .map(|(lane, &instance)| Attachment {
                    lane,
                    lanes: 1,
                    instance,
                    adapter_only: false,
                    scratch: ScratchPlace::None,
                })
                .collect(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        }
    }

    /// The first value of the cell `instance` put on its channel `at`.
    fn read(&mut self, instance: InstanceId, at: u32) -> f32 {
        self.read_of(instance, at, WIDE)
    }

    /// The first value of the `width`-wide cell `instance` put on its
    /// channel `at`.
    fn read_of(&mut self, instance: InstanceId, at: u32, width: u32) -> f32 {
        let cell = engine::Channels::take(&mut self.loaded.engine, instance, at)
            .expect("the channel reads")
            .expect("the read was put");
        assert_eq!(cell.len(), (width * 4) as usize, "a whole cell");
        f32::from_le_bytes(cell[..4].try_into().expect("a value"))
    }
}

/// A program's step takes the narrow cell another program's step put the
/// frame before, submitted before that frame settles: the first step's two
/// stages read the seed's 1 and put 2, and each later step doubles what the
/// step before put, `4, 8, 16`. A sampler's first step, whose program holds
/// its prologue, and its later ones, whose program does not, count their
/// steps so.
#[test]
fn a_step_takes_the_narrow_cell_the_program_of_the_step_before_put() {
    let Some(mut rig) = Rig::new("kept-reads-narrow") else {
        return;
    };
    let first = rig.register(first_step(), 0x4e5);
    let next = rig.register(next_step(), 0x4e6);
    let (cell, first_read, next_read) = (
        ChannelId(1 << 23),
        ChannelId((1 << 23) + 1),
        ChannelId((1 << 23) + 2),
    );
    rig.open(cell, &first_step().channels[0]);
    rig.open(first_read, &first_step().channels[1]);
    rig.open(next_read, &next_step().channels[1]);
    let first = rig.bind_seeded(first, &[cell, first_read], &[(0, NARROW)]);
    let next = rig.bind_seeded(next, &[cell, next_read], &[]);
    let later = 3;
    // A sink, as the runtime's: an engine that settles off the submit runs
    // a step's passes behind its forward and tells each step here.
    let (tell, told) = std::sync::mpsc::channel();
    let tell = std::sync::Mutex::new(tell);
    engine::Completion::on_complete(
        &mut rig.loaded.engine,
        std::sync::Arc::new(move |at, _| {
            let _ = tell.lock().expect("the sink's sender").send(at);
        }),
    );
    // Each frame submitted behind the one before, unsettled, as the
    // runtime posts them; the last settled.
    let mut last = None;
    for (k, instance) in std::iter::once(first)
        .chain(std::iter::repeat_n(next, later))
        .enumerate()
    {
        last = Some(
            (rig.loaded.engine)
                .submit(&FrameSubmission::of(
                    engine::fire::TOP_RUNG,
                    rig.step(&[instance]),
                ))
                .unwrap_or_else(|why| panic!("step {k} fires: {why}")),
        );
    }
    let mut ticket = last.expect("a step was submitted");
    (rig.loaded.engine)
        .settle_frame(&mut ticket)
        .expect("the last step settles");
    if engine::Completion::asynchronous(&rig.loaded.engine) {
        for k in 0..=later {
            told.recv_timeout(std::time::Duration::from_secs(60))
                .unwrap_or_else(|_| panic!("step {k} is told"));
        }
    }
    let firsts: Vec<f32> = (0..2).map(|_| rig.read_of(first, 1, NARROW)).collect();
    let nexts: Vec<f32> = (0..later).map(|_| rig.read_of(next, 1, NARROW)).collect();
    assert_eq!(
        (firsts, nexts),
        (vec![1.0, 2.0], vec![4.0, 8.0, 16.0]),
        "the first step's (prologue, epilogue) cells, then each later step's"
    );
    let _ = std::fs::remove_dir_all(&rig.loaded.dir);
}

/// The prologue of step `k` reads the cell the epilogue of step `k - 1` put
/// on the device: `(-1)^k`, the seed's 1 at the first.
#[test]
fn a_prologue_reads_the_cell_its_epilogue_kept_on_the_device() {
    let Some(mut rig) = Rig::new("kept-reads-prologue") else {
        return;
    };
    let program = rig.register(read_by_prologue(), 0x4e1);
    let container = read_by_prologue();
    let channels = [ChannelId(1 << 20), ChannelId((1 << 20) + 1)];
    for (id, decl) in channels.iter().zip(&container.channels) {
        rig.open(*id, decl);
    }
    let instance = rig.bind(program, &channels, true);
    for k in 0..STEPS {
        let mut ticket = (rig.loaded.engine)
            .submit(&FrameSubmission::of(
                engine::fire::TOP_RUNG,
                rig.step(&[instance]),
            ))
            .unwrap_or_else(|why| panic!("step {k} fires: {why}"));
        (rig.loaded.engine)
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("step {k} settles: {why}"));
        let want = if k % 2 == 0 { 1.0 } else { -1.0 };
        assert_eq!(rig.read(instance, 1), want, "step {k}: the prologue's read");
    }
    let _ = std::fs::remove_dir_all(&rig.loaded.dir);
}

/// The epilogue of step `k` reads the cell the prologue of the same step
/// put on the device: `(-1)^(k+1)`.
#[test]
fn an_epilogue_reads_the_cell_its_prologue_kept_in_the_same_step() {
    let Some(mut rig) = Rig::new("kept-reads-epilogue") else {
        return;
    };
    let program = rig.register(read_by_epilogue(), 0x4e4);
    let container = read_by_epilogue();
    let channels = [ChannelId(1 << 22), ChannelId((1 << 22) + 1)];
    for (id, decl) in channels.iter().zip(&container.channels) {
        rig.open(*id, decl);
    }
    let instance = rig.bind(program, &channels, true);
    for k in 0..STEPS {
        let mut ticket = (rig.loaded.engine)
            .submit(&FrameSubmission::of(
                engine::fire::TOP_RUNG,
                rig.step(&[instance]),
            ))
            .unwrap_or_else(|why| panic!("step {k} fires: {why}"));
        (rig.loaded.engine)
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("step {k} settles: {why}"));
        let want = if k % 2 == 0 { -1.0 } else { 1.0 };
        assert_eq!(rig.read(instance, 1), want, "step {k}: the epilogue's read");
    }
    let _ = std::fs::remove_dir_all(&rig.loaded.dir);
}

/// A second program reads the first one's kept cell, in the step after the
/// first one's put in one frame, before that put lands: the reader of step
/// `k` reads `(-1)^(k+1)`, the put of its own turn.
#[test]
fn a_second_program_reads_the_cell_the_first_kept_on_the_device() {
    let Some(mut rig) = Rig::new("kept-reads-second") else {
        return;
    };
    let keeps = rig.register(keeper(), 0x4e2);
    let reads = rig.register(reader(), 0x4e3);
    let (kept, read) = (ChannelId(1 << 21), ChannelId((1 << 21) + 1));
    rig.open(kept, &keeper().channels[0]);
    rig.open(read, &reader().channels[1]);
    let keeper = rig.bind(keeps, &[kept], true);
    let reader = rig.bind(reads, &[kept, read], false);
    for k in 0..STEPS {
        // The keeper's step and the reader's in one frame: the reader's
        // pass is staged before the keeper's put lands.
        let frame = FrameSubmission {
            steps: vec![rig.step(&[keeper]), rig.step(&[reader])],
            cleared: engine::fire::TOP_RUNG,
        };
        let mut ticket = (rig.loaded.engine)
            .submit(&frame)
            .unwrap_or_else(|why| panic!("step {k} fires: {why}"));
        (rig.loaded.engine)
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("step {k} settles: {why}"));
        let want = if k % 2 == 0 { -1.0 } else { 1.0 };
        assert_eq!(
            rig.read(reader, 1),
            want,
            "step {k}: the second program's read"
        );
    }
    let _ = std::fs::remove_dir_all(&rig.loaded.dir);
}
