//! A program of two stages, each with a value of its own the host reads:
//! a prologue moving a host-written cell to a host-read channel, and an
//! epilogue putting its lane's output row on another. The output root lies
//! in the second stage, and the fire reads it there: a latent sampler's
//! shape (a prologue and an epilogue), which every diffusion request takes.

use engine::Engine;
use engine::fire::{Attachment, FrameSubmission, Lane, Readout, Step};
use engine::program::{BindExtents, InstanceBinding};
use engine::{ChannelId, ScratchPlace};
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::Request;

use super::outputs::{Loaded, Rows, WIDTH, channel, loaded, output_decls, registration_of};
use super::slots::Slots;

/// The host-written channel the prologue takes a cell of.
const TAKEN: u32 = 0;
/// The host-read channel the prologue puts that cell on.
const MOVED: u32 = 1;
/// The host-read channel the epilogue puts its lane's row on.
const ROW: u32 = 2;

const ROWS: u32 = 3;

fn staged() -> TraceContainer {
    let decl = |shape: Shape, dtype: EtaDtype, host_role| ChannelDecl {
        shape,
        dtype: ChanDType::Concrete(dtype),
        capacity: 2,
        host_role,
        seeded: false,
    };
    TraceContainer {
        names: vec!["logits".to_string()],
        channels: vec![
            decl(Shape::vector(1), EtaDtype::I32, HostRole::Writer),
            decl(Shape::vector(1), EtaDtype::I32, HostRole::Reader),
            decl(Shape::matrix(1, WIDTH), EtaDtype::F32, HostRole::Reader),
        ],
        ports: Vec::new(),
        stages: vec![
            StageProgram {
                stage: Stage::Prologue,
                ops: vec![
                    Op::ChanTake(TAKEN),
                    Op::ChanPut {
                        chan: MOVED,
                        value: 0,
                    },
                ],
            },
            StageProgram {
                stage: Stage::Epilogue,
                ops: vec![
                    Op::Output {
                        index: 0,
                        lane: 0,
                        shape: Shape::matrix(1, WIDTH),
                        dtype: EtaDtype::F32,
                    },
                    Op::ChanPut {
                        chan: ROW,
                        value: 0,
                    },
                ],
            },
        ],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

#[test]
fn a_program_reads_its_output_root_in_its_second_stage() {
    let Some(Loaded {
        mut engine,
        caps,
        trace,
        planes,
        dir,
    }) = loaded("staged-roots", &Rows)
    else {
        return;
    };
    let table = planes["embed"].1.clone();
    let program = engine::Programs::register(
        &mut engine,
        &registration_of(&output_decls(&caps), staged(), 0x57a6),
    )
    .expect("the program of two stages registers");
    let chunks = &caps.caps.chunks;
    let mut slots = Slots::of(chunks, chunks.segment_chunks - 1, chunks.segment_chunks - 2);
    let channels: Vec<ChannelId> = [
        (vec![1], EtaDtype::I32, HostRole::Writer),
        (vec![1], EtaDtype::I32, HostRole::Reader),
        (vec![1, WIDTH], EtaDtype::F32, HostRole::Reader),
    ]
    .into_iter()
    .enumerate()
    .map(|(at, (shape, dtype, host_role))| {
        let id = ChannelId(1 + at as u64);
        slots.register(&mut engine, channel(id, shape, dtype, host_role, 2));
        id
    })
    .collect();
    let binding = slots.binding(
        &engine,
        InstanceBinding {
            program,
            channels: channels.clone(),
            geometry: GeometryClass::Host,
            extents: BindExtents {
                row_count: 1,
                token_count: ROWS,
                sampled_rows: 1,
                query_len: ROWS,
                key_len: 1,
            },
            ..InstanceBinding::default()
        },
        &channels,
    );
    let instance = engine::Programs::bind(&mut engine, &binding)
        .expect("the program binds")
        .id;
    let word = trace.facts.word(&Request::new(ROWS, false));
    for (pass, token) in [(0i32, 7u32), (1, 2)] {
        assert!(
            engine::Channels::publish(&mut engine, instance, TAKEN, &(40 + pass).to_le_bytes())
                .expect("publishes"),
            "the written ring has room"
        );
        let step = Step {
            lanes: vec![Lane {
                slot: 0,
                word,
                tokens: vec![3, 11, token],
                readout: Readout::Last,
                kv_less: true,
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
        let mut ticket = engine
            .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
            .unwrap_or_else(|why| panic!("pass {pass}: the frame fires: {why}"));
        engine
            .settle_frame(&mut ticket)
            .unwrap_or_else(|why| panic!("pass {pass}: the frame settles: {why}"));
        let mut take = |chan: u32| {
            engine::Channels::take(&mut engine, instance, chan)
                .expect("the channel reads")
                .unwrap_or_else(|| panic!("pass {pass}: channel {chan} holds a cell"))
        };
        let moved = i32::from_le_bytes(take(MOVED).try_into().expect("one i32"));
        assert_eq!(moved, 40 + pass, "pass {pass}: the prologue's own value");
        let row: Vec<u32> = take(ROW)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c).to_bits())
            .collect();
        let want: Vec<u32> = table[(token * WIDTH) as usize..][..WIDTH as usize]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(
            row, want,
            "pass {pass}: the epilogue's output root, read in its own stage"
        );
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
