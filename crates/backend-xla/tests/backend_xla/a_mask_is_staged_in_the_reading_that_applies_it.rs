//! A model whose default reading applies no mask, but whose decoder or
//! canvas does, loads, and a lane stating one fires within what the load
//! sized. Over a dry device: every fire is staged and lowered, none is run.

use std::path::Path;

use backend_xla::dit::InputCell;
use backend_xla::{Boot, DeviceBoot, Fault, Lane, Seated, Shell};
use engine::fire::{Mask, Masking};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;

use crate::common_llm::{Refs, Seq};

const PAGE: u32 = 16;
const CONTEXT: u32 = 512;
const SLOTS: u32 = 4;

fn shell(name: &str) -> Shell {
    let trace = poem_compiler::catalog::trace_of(name, Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let paging =
        backend_xla::store::kv::Paging::of(PAGE, CONTEXT, SLOTS, u64::from(SLOTS * CONTEXT / PAGE))
            .expect("the paging lays out");
    let kv_budget = backend_xla::store::pool_demand(&trace, paging).expect("the pools size");
    let voxels = poem_compiler::VoxelLadder::of(&trace, Some(4096), None, 8);
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: Budget::new(8, 256),
            patches: None,
            page_size: PAGE,
            context: CONTEXT,
            slots: SLOTS,
            kv_budget: Some(kv_budget),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        voxels,
        false,
    )
    .unwrap_or_else(|why| panic!("{name} loads: {why}"))
}

/// Fires `lanes` masked lanes of `reading`, of `rows` rows each, at the last
/// page of a set the lane fills, and its mask over every key of it; beside
/// each the `memory` rows it reads, where the reading takes a memory.
fn fire(shell: &mut Shell, reading: &str, lanes: u32, rows: u32, memory: u32) -> Result<(), Fault> {
    let facts = shell.trace().facts.clone();
    let decls = shell.input_decls();
    let mut refs = Refs::of_facts(shell.chunk_facts());
    let tokens = vec![0; rows.max(memory) as usize];
    let asked = Request::new(rows, true).switched("reading", reading);
    let word = facts.word(&asked);
    let beside = facts.word(
        &Request::new(memory, false)
            .switched("reading", reading)
            .switched("stream", "memory"),
    );
    let fed = |word: u64, rows: u32| -> Vec<(u32, Vec<u8>)> {
        let mut cells = Vec::new();
        for (id, input) in shell.trace().inputs.iter().enumerate() {
            let Some(decl) = decls
                .iter()
                .find(|decl| decl.name == input.name && decl.read_by(word))
            else {
                continue;
            };
            if decl.axis == poem_ir::InputAxis::Voxel {
                continue;
            }
            let count = if decl.axis == poem_ir::InputAxis::Lane {
                1
            } else {
                rows
            };
            let bytes = decl.width * count * if decl.dtype == Dtype::Bf16 { 2 } else { 4 };
            cells.push((id as u32, vec![0; bytes as usize]));
        }
        cells
    };
    let mask = Masking::Extent(Mask::new(vec![1, CONTEXT - 1], u64::from(CONTEXT)));
    let (mine, theirs) = (fed(word, rows), fed(beside, memory));
    let mine: Vec<InputCell<'_>> = mine
        .iter()
        .map(|(id, bytes)| InputCell { id: *id, bytes })
        .collect();
    let theirs: Vec<InputCell<'_>> = theirs
        .iter()
        .map(|(id, bytes)| InputCell { id: *id, bytes })
        .collect();
    let tables: Vec<engine::fire::Lane> = (0..lanes)
        .map(|slot| Seq::new(slot).lane_of(CONTEXT, word, &mut refs, vec![0; CONTEXT as usize]))
        .collect();
    let mut seated = Vec::new();
    for (at, table) in (0..lanes).zip(&tables) {
        shell.open(at)?;
        seated.push(Seated {
            pages: table.tables.first().map_or(&[][..], |(_, pages)| pages),
            fixed: table.record.pieces(),
            held: Some(CONTEXT - rows),
            mask: Some(&mask),
            inputs: &mine,
            group: Some(at),
            ..Seated::of(Lane {
                slot: at,
                word,
                tokens: &tokens[..rows as usize],
            })
        });
        if memory > 0 {
            seated.push(Seated {
                kv_less: true,
                inputs: &theirs,
                group: Some(at),
                ..Seated::of(Lane {
                    slot: at,
                    word: beside,
                    tokens: &tokens[..memory as usize],
                })
            });
        }
    }
    let traced = shell.device().dry_texts().len();
    shell.fire_full(&seated)?;
    assert!(
        shell.device().dry_texts().len() > traced,
        "the fire ran a program laid before it"
    );
    Ok(())
}

/// Every fire fills the load's top rung, which sizes its slab: one lane, then
/// every slot, of one row beside its memory and of half its share (its
/// context at most).
fn fires_masked(name: &str, reading: &str, memory: bool) {
    let mut shell = shell(name);
    let top = shell.staging_facts().rungs.last().expect("a rung").0;
    for lanes in [1, SLOTS] {
        let share = top / lanes;
        for rows in if memory {
            vec![1, (share / 2).min(CONTEXT)]
        } else {
            vec![share]
        } {
            fire(&mut shell, reading, lanes, rows, share - rows)
                .unwrap_or_else(|why| panic!("{name}: {lanes} masked lanes of {rows}: {why}"));
        }
    }
    // The refusal stands for a lane stating a mask where none is applied.
    let word = shell.trace().facts.word(&Request::new(2, true));
    let mask = Masking::Extent(Mask::new(vec![0, 2], 2));
    let refused = shell.fire_seated(&[Seated {
        mask: Some(&mask),
        ..Seated::of(Lane {
            slot: 0,
            word,
            tokens: &[0, 0],
        })
    }]);
    assert!(
        matches!(refused, Err(Fault::MaskUnread { .. })),
        "{name}: a mask its default reading does not apply was taken"
    );
}

#[test]
fn bart_s_decoder() {
    fires_masked("bart(layers=1)", "decode", true);
}

#[test]
fn florence2_s_decoder() {
    fires_masked("florence2(layers=1)", "decode", true);
}

#[test]
fn whisper_s_decoder() {
    fires_masked("whisper(enc_layers=1,dec_layers=1)", "decode", true);
}

#[test]
fn hunyuan3_image_s_canvas() {
    fires_masked("hunyuan3_image(layers=1)", "denoise", false);
}

/// A lane keeping no cache lies beside the masked prompts of a load whose
/// others buffer rows for a recurrent state: it buffers none.
#[test]
fn a_recurrent_model_with_readings_of_no_cache_loads() {
    shell("ace_music");
}
