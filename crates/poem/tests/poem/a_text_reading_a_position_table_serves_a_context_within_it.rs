//! A program whose text lanes read a learned position table states a context
//! no longer than the table, or `positions` within it: a token
//! past it reads another row, a wrong answer with no error, and the config's
//! length may be missing (a load then serves its default) or count rows no
//! token reads. An encoder-decoder's context holds its memory beside its
//! tokens, and its guest keeps a text, and an answer, to the `positions` its
//! meta states.
//!
//! Two kinds hold more than one text's rows, and their guests keep each text
//! to its table: a denoiser (`latent`), whose prompt encoders each read the
//! `tokens` its meta states, and a transcriber (`transcribe`), whose context
//! holds its clip's memory.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Gather, Operands, Operation, RuntimeInput, Trace, ValueId};

/// Whether `ids` are the lanes' positions, or computed from them alone.
fn are_positions(trace: &Trace, ids: ValueId) -> bool {
    match &trace.values[ids.0 as usize].def {
        Def::Input(input) => *input == RuntimeInput::Positions,
        Def::Op(node) => {
            let mut read = Vec::new();
            trace.nodes[*node as usize].op.inputs(&mut read);
            !read.is_empty() && read.iter().all(|&v| are_positions(trace, v))
        }
        _ => false,
    }
}

/// The rows of each table `trace` reads by position in lanes that embed
/// tokens.
fn text_position_tables(trace: &Trace) -> Vec<u32> {
    let embeds = || {
        trace.nodes.iter().filter_map(|node| match &node.op {
            Operation::Gather(Gather::Embed { ids, vocab, .. }) => Some((node, *ids, *vocab)),
            _ => None,
        })
    };
    let tokens = Def::Input(RuntimeInput::Tokens);
    embeds()
        .filter(|(node, ids, _)| {
            are_positions(trace, *ids)
                && embeds().any(|(text, ids, _)| {
                    trace.values[ids.0 as usize].def == tokens && text.guard == node.guard
                })
        })
        .map(|(_, _, rows)| rows)
        .collect()
}

#[test]
fn a_text_reading_a_position_table_serves_a_context_within_it() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let source = Source::dir(models.clone());
    let mut held = Vec::new();
    let mut past = Vec::new();
    for file in std::fs::read_dir(&models).unwrap() {
        let path = file.unwrap().path();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if !text.contains("gather.embed(") {
            continue;
        }
        let entry = path.file_name().unwrap().to_str().unwrap();
        let program = Program::open(&source, entry).unwrap_or_else(|e| panic!("{e:#}"));
        let meta: serde_json::Value = serde_json::from_str(&program.meta()).unwrap_or_default();
        if meta.get("latent").is_some() || meta.get("transcribe").is_some() {
            continue;
        }
        for size in program.sizes() {
            let traced = |pairs: &[&str]| {
                let size = format!("size={size}");
                let args = poem::Args::parse(pairs.iter().copied().chain([size.as_str()]))?;
                let program = Program::open_with_args(&source, entry, &args)?;
                let trace = program.trace("m", Platform::Cuda, &Knobs::default())?;
                let meta: serde_json::Value =
                    serde_json::from_str(&program.meta()).unwrap_or_default();
                let positions = meta.get("positions").and_then(serde_json::Value::as_i64);
                anyhow::Ok((poem::meta::context(&program.meta()), positions, trace))
            };
            // One layer where the program takes a depth.
            let (context, positions, trace) = traced(&["layers=1"])
                .or_else(|_| traced(&[]))
                .unwrap_or_else(|e| panic!("`{entry}` at `{size}`: {e:#}"));
            for rows in text_position_tables(&trace) {
                held.push(entry.to_string());
                if positions.is_none_or(|positions| positions > i64::from(rows))
                    && context.is_none_or(|context| context > i64::from(rows))
                {
                    past.push(format!("`{entry}` at `{size}`: {context:?} of {rows} rows"));
                }
            }
        }
    }
    held.dedup();
    assert!(held.len() >= 8, "{held:?}");
    assert!(past.is_empty(), "{past:#?}");
}
