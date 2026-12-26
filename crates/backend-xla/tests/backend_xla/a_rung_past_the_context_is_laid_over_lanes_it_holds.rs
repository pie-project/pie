//! The rows a server's fire takes are the engine's ceiling, whatever context
//! its operator states: a load whose rungs pass its context lays them over
//! lanes the context holds, and every fire those rungs serve runs a program
//! the load laid. Over a dry device: fires are staged and lowered, none is run.

use std::path::Path;

use backend_xla::{Boot, DeviceBoot, Lane, Seated, Shell, Xla};
use engine::Engine;
use engine::fire::{Mask, Masking};
use poem::{Dtype, Platform, Request};

use crate::common_llm::{Refs, Seq};

/// A load of `name` at the budgets a server over this engine asks for where
/// its operator states `context`.
fn served(name: &str, context: u32) -> (Shell, engine::Budgets) {
    let engine = Xla::new(DeviceBoot::default(), |_, _| {
        Err("a dry load reads no contract".into())
    });
    let ceiling = engine.fire_ceiling().expect("the engine states a ceiling");
    let asked = engine::Budgets::of_ceiling(ceiling, Some(context), None);
    let trace = poem_compiler::catalog::trace_of(name, Dtype::Bf16, Dtype::Bf16, Platform::Xla);
    let slots =
        poem_compiler::state_slots(asked.slots, &trace, backend_xla::api::DEFAULT_STATE_SLOTS);
    let pages = u64::from(asked.max_lanes) * u64::from(context.div_ceil(asked.page_size));
    let paging = backend_xla::store::kv::Paging::of(asked.page_size, context, slots, pages)
        .expect("the paging lays out");
    let kv_budget = backend_xla::store::pool_demand(&trace, paging).expect("the pools size");
    let contract = checkpoint::contract::ModelContract {
        alignment: 1,
        tensors: Vec::new(),
        groups: Vec::new(),
        factors: Default::default(),
    };
    let shell = Shell::load_dry(
        Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(asked.max_lanes, asked.max_tokens),
            patches: None,
            page_size: asked.page_size,
            context: asked.max_context,
            slots,
            kv_budget: Some(kv_budget),
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&engine::StepRules::runtime()),
        },
        None,
        false,
    )
    .unwrap_or_else(|why| panic!("{name} loads at a context of {context}: {why}"));
    (shell, asked)
}

#[test]
fn every_context_loads() {
    for context in [512, 2048, 4096] {
        let _ = served("llama(layers=1)", context);
    }
}

/// Prompts that fill the widest fire, alone and beside decodes, up to every
/// lane a fire takes; a lane stating a mask over its keys, or none.
#[test]
fn every_fire_of_them_runs_a_program_the_load_laid() {
    let (mut shell, asked) = served("llama(layers=1)", 512);
    let stated = shell.stated_steps(&engine::StepRules::runtime());
    shell.set_steps(stated.shapes);
    shell.prewarm().expect("the ladder lays");
    let laid = shell.device().dry_texts().len();
    let (lanes, tokens, context) = (asked.max_lanes, asked.max_tokens, asked.max_context);
    let facts = shell.trace().facts.clone();
    for prompts in [1, 2, 3, lanes / 2, lanes - 1, lanes] {
        for decodes in [0, 1, lanes / 4, lanes - prompts] {
            if prompts + decodes > lanes {
                continue;
            }
            let rows = (tokens - decodes).min(prompts * context);
            let split = (0..prompts).map(|i| rows / prompts + u32::from(i < rows % prompts));
            let split: Vec<u32> = std::iter::repeat_n(1, decodes as usize)
                .chain(split)
                .collect();
            for masked in [false, true] {
                let held = |rows: u32| if rows == 1 { context - 1 } else { 0 };
                let mask = |rows: u32| {
                    let keys = held(rows) + rows;
                    Masking::Extent(Mask::new(vec![1, keys - 1], u64::from(keys)))
                };
                let masks: Vec<Masking> = split.iter().map(|&rows| mask(rows)).collect();
                let mut refs = Refs::of_facts(shell.chunk_facts());
                let tables: Vec<engine::fire::Lane> = split
                    .iter()
                    .zip(0..)
                    .map(|(&rows, slot)| {
                        let word = facts.word(&Request::new(rows, masked));
                        let keys = held(rows) + rows;
                        Seq::new(slot).lane_of(keys, word, &mut refs, vec![0; keys as usize])
                    })
                    .collect();
                let tokens = vec![0; context as usize];
                let mut seated = Vec::new();
                for (at, (&rows, table)) in split.iter().zip(&tables).enumerate() {
                    shell.open(at as u32).expect("the slot opens");
                    seated.push(Seated {
                        pages: table.tables.first().map_or(&[][..], |(_, pages)| pages),
                        fixed: table.record.pieces(),
                        held: Some(held(rows)),
                        mask: masked.then_some(&masks[at]),
                        ..Seated::of(Lane {
                            slot: at as u32,
                            word: facts.word(&Request::new(rows, masked)),
                            tokens: &tokens[..rows as usize],
                        })
                    });
                }
                let fire = format!(
                    "{prompts} prompts of {rows} rows beside {decodes} decodes, masked {masked}"
                );
                shell
                    .fire_full(&seated)
                    .unwrap_or_else(|why| panic!("{fire}: {why}"));
                assert_eq!(
                    shell.device().dry_texts().len(),
                    laid,
                    "{fire}: a new program"
                );
            }
        }
    }
}
