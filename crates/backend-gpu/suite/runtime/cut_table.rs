//! A dense output head larger than one binding, and a token table tied to it,
//! are cut by their rows: the load gathers and projects a run of rows at a
//! time and answers the bits the whole planes answer, tied and untied, at an
//! even and an odd vocabulary.

use std::collections::BTreeMap;

use backend_gpu::kernels_slang::linear::gemm::{Kernel, Tactic, tile_for};
use backend_gpu::kernels_slang::{Target, Tier};
use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use poem::ops::{elemwise, gather, linear};
use poem::{Dtype, ForwardHybrid, Input, Request, StateRows, Weight};

use super::outputs::{Loaded, ROWS, loaded_over};
use crate::backend;

const WIDTH: u32 = 5120;
/// Under half of what the table takes, so it is cut into three pieces.
const BINDING: u64 = 32 << 20;
/// The lanes loaded for, and the longer lane's tokens: rows past the few the
/// vector kernels take, so the tiled ones answer too.
const LANES: u32 = 32;
const FED: usize = 90;

struct Table {
    vocab: u32,
    tied: bool,
}

impl ForwardHybrid for Table {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let shape = [u64::from(self.vocab), u64::from(WIDTH)];
        let table = Weight::sym("embed", shape, Dtype::Bf16);
        let x = gather::embed(&inputs.tokens(), &table, self.vocab);
        let logits = match self.tied {
            true => linear::lm_head(&x, &table),
            false => linear::lm_head(&x, &Weight::sym("head", shape, Dtype::Bf16)),
        };
        poem::output(
            "logits",
            &gather::gather_rows(&elemwise::cast(&logits, Dtype::F32), &inputs.readout_rows()),
            None,
        );
    }
}

/// The kernels the head's rows take, at the fire's rows and at its rung's, and
/// whether the device multiplies matrices of bf16.
#[derive(Debug)]
struct Tile {
    taken: [Tactic; 2],
    bf16: bool,
}

/// Two lanes' logits over the program's planes, whether the load cuts its
/// table's gather and its head, and the kernels a cut head takes.
fn answered(model: &Table, binding: Option<u64>) -> Option<(Vec<Vec<f32>>, [bool; 2], Tile)> {
    let rows = u64::from(model.vocab) * u64::from(WIDTH);
    // (steps of 1/64: a row's products sum exactly in any order, so the
    // kernels a piece takes answer the bits the whole one's do)
    let plane = |step: u64| -> (Vec<u64>, Vec<f32>) {
        let values = (0..rows)
            .map(|i| ((i * step + i / u64::from(WIDTH) * 7) % 61) as f32 / 64.0 - 0.5)
            .collect();
        (vec![u64::from(model.vocab), u64::from(WIDTH)], values)
    };
    let mut planes = BTreeMap::from([("embed".to_string(), plane(37))]);
    if !model.tied {
        planes.insert("head".to_string(), plane(53));
    }
    // (no rates read and none timed: the rows' kernel is the profile's, never
    // what a clock said of the vector ones)
    let boot = backend::DeviceBoot {
        max_buffer: binding,
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::bare_boot()
    };
    let tag = format!(
        "cut-table-{}-{}-{}",
        model.vocab,
        model.tied,
        binding.is_some()
    );
    let Loaded {
        mut engine,
        trace,
        dir,
        ..
    } = loaded_over(&tag, model, planes, LANES, None, boot, 1)?;
    // (each piece's first and last rows, and an id past the table)
    let last = model.vocab - 1;
    let mut lanes = [
        vec![0, 1, 4095, 2815, 2816],
        vec![last, last - 1, 5631, 5632, 3000, 1 << 20, 255],
    ];
    lanes[1].extend((lanes[1].len()..FED).map(|at| at as u32 * 83));
    let lanes_rows = lanes.iter().map(|lane| lane.len() as u32).sum();
    let lanes = (0u32..)
        .zip(lanes)
        .map(|(slot, tokens)| Lane {
            slot,
            word: (trace.facts).word(&Request::new(tokens.len() as u32, false)),
            readout: Readout::Rows((0..tokens.len() as u32).collect()),
            tokens,
            kv_less: true,
            ..Lane::default()
        })
        .collect();
    let step = Step {
        lanes,
        attachments: Vec::new(),
        media: Vec::new(),
        voxels: Vec::new(),
        shape: None,
    };
    let mut ticket = engine
        .submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step))
        .expect("the fire runs");
    engine.settle_frame(&mut ticket).expect("the frame settles");
    let read = &ticket.steps[0].readouts;
    let values = read.iter().map(|r| r.values.clone()).collect();
    let shell = engine.shell_mut().expect("loaded");
    // The kernel a cut head's rows take, of the load's own table of them (the
    // list of a step's picks holds none of a whole head, nor of a step that
    // replays a recording).
    let rows = [lanes_rows, (LANES * ROWS).next_power_of_two()];
    let taken = rows.map(|rows| shell.dense_picks().at(rows, model.vocab, WIDTH));
    let tile = Tile {
        taken,
        bf16: backend::coopmat_bf16(shell.device()),
    };
    let asked = shell.asked_kernels();
    let cut = ["gather_embed_rows_", "gather_rows_place_"]
        .map(|name| asked.iter().any(|kernel| kernel.starts_with(name)));
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
    Some((values, cut, tile))
}

#[test]
fn a_dense_table_past_one_binding_answers_as_whole() {
    for (vocab, tied) in [(8192, true), (8192, false), (8193, true), (8193, false)] {
        let model = Table { vocab, tied };
        let Some((whole, uncut, _)) = answered(&model, None) else {
            return;
        };
        let (pieces, cut, tile) = answered(&model, Some(BINDING)).expect("the device opened once");
        assert_eq!(uncut, [false; 2], "the device binds both whole");
        // (a table its gather alone reads streams by its rows)
        assert_eq!(cut, [tied, true], "vocab {vocab}, tied {tied}");
        assert_eq!(whole.len(), 2, "a readout a lane");
        assert_eq!(whole[1].len(), FED * vocab as usize, "every row's logits");
        assert!(whole[1].iter().any(|&v| v != 0.0));
        assert!(
            whole == pieces,
            "vocab {vocab}, tied {tied}: the cut table's bits are the whole one's"
        );
        // (past the few rows the vector kernels take, so a tile answered)
        // (WGSL runs an odd vocabulary by one kernel, whatever was picked)
        let target = if backend::SPIRV {
            Target::Spirv
        } else {
            Target::Wgsl
        };
        for taken in tile.taken {
            let kernel = tile_for(target, taken, vocab, WIDTH);
            assert!(
                !matches!(
                    kernel,
                    Kernel::Gemv | Kernel::GemvV { .. } | Kernel::PairsGemv { .. }
                ),
                "a tile takes the rows: {kernel:?} of {tile:?}"
            );
            assert!(
                !(tile.bf16 && taken.tier == Tier::Coopmat),
                "matrices are of bf16 where the device multiplies them: {tile:?}"
            );
        }
    }
}
