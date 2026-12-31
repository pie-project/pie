//! Tables gathered by token ids side by side in one atom, one of them of rows
//! of an odd count of bf16 values, which moves the next one's rows off their
//! words too: the first, an odd and the last row answer what the host holds,
//! staged for their fire and lying in their slots.

use std::collections::BTreeMap;

use engine::WeightCache;
use engine::chunk::{ResidentWeight, WeightAtom, WeightResidency};
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::ops::{elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Value, Weight};

use super::outputs::{Loaded, loaded_over};

const VOCAB: u32 = 5000;
const WIDTHS: [u32; 3] = [6, 33, 10];

struct Tables;

impl ForwardHybrid for Tables {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let rows: Vec<Value> = (WIDTHS.iter().enumerate())
            .map(|(at, &width)| {
                let shape = [u64::from(VOCAB), u64::from(width)];
                let table = Weight::sym(format!("table.{at}"), shape, Dtype::Bf16);
                let rows = gather::embed(&inputs.tokens(), &table, VOCAB);
                elemwise::cast(&rows, Dtype::F32)
            })
            .collect();
        let rows = gather::concat_cols(&rows.iter().collect::<Vec<_>>());
        let read = gather::gather_rows(&rows, &inputs.readout_rows());
        poem::output("logits", &read, None);
    }
}

/// A value bf16 holds, its own for its table, row and column.
fn value(table: usize, row: u32, column: u32) -> f32 {
    let at = row * 7 + column * 31 + table as u32 * 13;
    (at % 127 + 1) as f32 * [1.0, -4.0, 0.125][(row / 127 % 3) as usize]
}

#[test]
fn rows_of_an_odd_width_are_streamed() {
    let planes: BTreeMap<_, _> = (WIDTHS.iter().enumerate())
        .map(|(table, &width)| {
            let values = (0..VOCAB)
                .flat_map(|row| (0..width).map(move |column| value(table, row, column)))
                .collect();
            let shape = vec![u64::from(VOCAB), u64::from(width)];
            (format!("table.{table}"), (shape, values))
        })
        .collect();
    let boot = crate::backend::DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::bare_boot()
    };
    let Some(Loaded {
        mut engine,
        caps,
        trace,
        dir,
        ..
    }) = loaded_over("odd-rows", &Tables, planes, 2, None, boot, 1)
    else {
        return;
    };
    let chunks = &caps.caps.chunks;
    let shape = match chunks.weights.as_slice() {
        [shape] => shape.clone(),
        shapes => panic!("the tables lie in one shape: {shapes:?}"),
    };
    assert!(shape.count > 1, "the last row lies in another block");
    // The blocks lie in the first segment's last chunk, which nothing else takes.
    assert!(shape.count <= shape.slots_per_chunk, "one chunk holds them");
    let slots = (chunks.segment_chunks - 1) * shape.slots_per_chunk;
    (engine::Pool::commit(&mut engine, 1)).expect("a segment is backed");
    // The second lane's rows start mid-word.
    let lanes = [vec![0, 1, VOCAB - 1], vec![2047, VOCAB - 2, 0, 333]];
    for held in [0, 1, shape.count] {
        let resident = (0..held)
            .map(|atom| ResidentWeight {
                atom: WeightAtom {
                    shape: shape.id,
                    atom,
                },
                slot: slots + atom,
            })
            .collect();
        (engine.set_residency(&WeightResidency {
            resident,
            ..WeightResidency::default()
        }))
        .expect("the slots fill");
        let step = Step {
            lanes: (0u32..)
                .zip(&lanes)
                .map(|(slot, tokens)| Lane {
                    slot,
                    word: (trace.facts).word(&Request::new(tokens.len() as u32, false)),
                    readout: Readout::Rows((0..tokens.len() as u32).collect()),
                    tokens: tokens.clone(),
                    kv_less: true,
                    ..Lane::default()
                })
                .collect(),
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = engine::Engine::submit(
            &mut engine,
            &FrameSubmission::of(engine::fire::TOP_RUNG, step),
        )
        .expect("the fire runs");
        engine::Engine::settle_frame(&mut engine, &mut ticket).expect("the frame settles");
        for (tokens, read) in lanes.iter().zip(&ticket.steps[0].readouts) {
            let want: Vec<f32> = (tokens.iter())
                .flat_map(|&row| {
                    (WIDTHS.iter().enumerate()).flat_map(move |(table, &width)| {
                        (0..width).map(move |column| value(table, row, column))
                    })
                })
                .collect();
            assert_eq!(read.values, want, "{held} blocks held, rows {tokens:?}");
        }
    }
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
