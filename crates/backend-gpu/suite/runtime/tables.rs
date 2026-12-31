//! The contract's table cases (`eta_compiler::contract::table_stage`)
//! through the fire: the rows of a table a channel holds, or a vector's view
//! is, are the interpreter's byte for byte; and so are the integer unaries at
//! their edges, and each step that picks what it reads, in every dtype.

use std::collections::BTreeMap;

use engine::Engine;
use engine::channel::{ChannelId, ChannelSeed};
use engine::fire::{Attachment, FrameSubmission, Lane, Readout, Step};
use engine::program::{BindExtents, InstanceBinding, ProgramRegistration};
use eta_compiler::contract::{
    Case, TABLE_READ, gathers, integer_unaries, selects_and_scatters, table_stage,
};
use eta_ir::registry::GeometryClass;
use eta_ir::types::Dtype as EtaDtype;
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight, ops};

use super::outputs::{Loaded, VOCAB, channel, loaded_over};
use super::slots::Slots;

/// A table of rows as wide as the cases' output, each token's row read out.
struct Table;

impl ForwardHybrid for Table {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let table = Weight::sym(
            "embed",
            [u64::from(VOCAB), u64::from(TABLE_READ)],
            Dtype::Bf16,
        );
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        poem::output(
            "logits",
            &ops::gather::gather_rows(&x, &inputs.readout_rows()),
            None,
        );
    }
}

fn fired(loaded: &mut Loaded, slots: &mut Slots, at: u64, case: &mut Case) -> Vec<Vec<u8>> {
    let tokens: Vec<u32> = (0..case.rows).map(|row| (row * 7 + 3) % VOCAB).collect();
    let width = case.vocab as usize;
    case.logits = (tokens.iter())
        .flat_map(|&t| loaded.planes["embed"].1[t as usize * width..][..width].to_vec())
        .collect();
    let engine = &mut loaded.engine;
    let stages = eta_compiler::plan::compile_bound(&case.bound);
    let program = engine::Programs::register(
        engine,
        &ProgramRegistration {
            program_hash: 0x7ab1e0 + at,
            launch: eta_compiler::codegen::launch::build(&case.bound, &stages),
            ..Default::default()
        },
    )
    .expect("the case registers");
    let decls = &case.bound.container.channels;
    let channels: Vec<ChannelId> = (decls.iter().enumerate())
        .map(|(index, decl)| {
            let id = ChannelId(1 + at * 16 + index as u64);
            let mut opened = channel(
                id,
                decl.shape.dims().to_vec(),
                EtaDtype::F32,
                decl.host_role,
                decl.capacity,
            );
            opened.seeded = decl.seeded;
            slots.register(engine, opened);
            id
        })
        .collect();
    let binding = InstanceBinding {
        program,
        channels: channels.clone(),
        seeds: (case.wire_seeds().into_iter())
            .map(|(channel, bytes)| ChannelSeed { channel, bytes })
            .collect(),
        geometry: GeometryClass::Host,
        extents: BindExtents {
            row_count: case.rows,
            token_count: case.rows,
            sampled_rows: case.rows,
            query_len: case.rows,
            key_len: 1,
        },
        ..InstanceBinding::default()
    };
    let binding = slots.binding(engine, binding, &channels);
    let instance = engine::Programs::bind(engine, &binding)
        .expect("the case binds")
        .id;
    let lane = Lane {
        word: loaded.trace.facts.word(&Request::new(case.rows, false)),
        tokens,
        readout: Readout::Rows((0..case.rows).collect()),
        kv_less: true,
        ..Lane::default()
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(
            engine::fire::TOP_RUNG,
            Step {
                lanes: vec![lane],
                attachments: vec![Attachment {
                    lane: 0,
                    lanes: 1,
                    instance,
                    adapter_only: false,
                    scratch: engine::ScratchPlace::None,
                }],
                media: Vec::new(),
                voxels: Vec::new(),
                shape: None,
            },
        ))
        .expect("the frame fires");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    (case.readers.iter())
        .map(|&reader| {
            engine::Channels::take(engine, instance, reader)
                .expect("the channel reads")
                .expect("the channel holds a cell")
        })
        .collect()
}

#[test]
fn a_tables_rows_answer_what_the_interpreter_answers() {
    let values = (0..VOCAB * TABLE_READ)
        .map(|at| (at % 251) as f32 - 125.0)
        .collect();
    let planes = BTreeMap::from([(
        "embed".to_string(),
        (vec![u64::from(VOCAB), u64::from(TABLE_READ)], values),
    )]);
    let boot = crate::gpu::device_boot();
    let Some(mut loaded) = loaded_over("tables", &Table, planes, 32, None, boot, 1) else {
        return;
    };
    let chunks = &loaded.caps.caps.chunks;
    // Chunks above each for the cases' instances and rings to grow into.
    let top = chunks.segment_chunks;
    let mut slots = Slots::of(chunks, top - 4, top - 16);
    let mut wrong = Vec::new();
    let mut cases = table_stage();
    cases.push(integer_unaries());
    cases.extend(selects_and_scatters());
    cases.extend(gathers());
    for (at, mut case) in (0..).zip(cases) {
        let got = fired(&mut loaded, &mut slots, at, &mut case);
        for ((channel, got), want) in case.readers.iter().zip(&got).zip(&case.expected()) {
            if got != want {
                wrong.push(format!("{}: channel {channel}", case.name));
            }
        }
    }
    let Loaded { engine, dir, .. } = loaded;
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{wrong:#?}");
}
