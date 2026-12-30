//! A learned position table holds as many rows as its release indexes, and
//! a device reads a position past its end as its first row: a wrong answer
//! with no error. What reads one states its rows, where a guest stops: a
//! transcribing decoder's `transcribe.positions`, an encoder's `context`.

use std::path::PathBuf;

use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Elemwise, Gather, Operands, Operation, RuntimeInput, ValueId};
use serde_json::Value as Json;

fn models() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The entries of `models/` whose text holds `needle`.
fn entries_holding(needle: &str) -> Vec<String> {
    let mut entries: Vec<String> = std::fs::read_dir(models())
        .unwrap()
        .filter_map(|f| {
            let path = f.unwrap().path();
            let text = std::fs::read_to_string(&path).ok()?;
            text.contains(needle)
                .then(|| path.file_name()?.to_str().map(str::to_string))?
        })
        .collect();
    entries.sort();
    entries
}

/// Each size of `entry`, opened, with its meta.
fn sized(entry: &str) -> Vec<(String, Program, Json)> {
    let source = Source::dir(models());
    let program = Program::open(&source, entry).unwrap_or_else(|e| panic!("{e:#}"));
    program
        .sizes()
        .into_iter()
        .map(|size| {
            let args = poem::Args::parse([format!("size={size}").as_str()]).unwrap();
            let program = Program::open_with_args(&source, entry, &args)
                .unwrap_or_else(|e| panic!("`{entry}` at `{size}`: {e:#}"));
            let meta = serde_json::from_str(&program.meta()).unwrap();
            (size.to_string(), program, meta)
        })
        .collect()
}

/// Whether `value` is computed from the lanes' `input` (a decoder's own count,
/// its position less the memory's rows, from their positions).
fn from(trace: &poem_ir::Trace, value: ValueId, input: &RuntimeInput) -> bool {
    match &trace.values[value.0 as usize].def {
        Def::Input(read) => read == input,
        Def::Op(node) => read_by(trace, *node as usize)
            .iter()
            .any(|&v| from(trace, v, input)),
        _ => false,
    }
}

fn read_by(trace: &poem_ir::Trace, node: usize) -> Vec<ValueId> {
    let mut read = Vec::new();
    trace.nodes[node].op.inputs(&mut read);
    read
}

/// Whether `value` is what node `at` makes, through its casts.
fn made_by(trace: &poem_ir::Trace, value: ValueId, at: usize) -> bool {
    match trace.values[value.0 as usize].def {
        Def::Op(node) if node as usize == at => true,
        Def::Op(node) => match &trace.nodes[node as usize].op {
            Operation::Elemwise(Elemwise::Cast { x, .. }) => made_by(trace, *x, at),
            _ => false,
        },
        _ => false,
    }
}

/// Whether the rows node `table` gathers are added to rows of tokens: a
/// decoder's are, an encoder's to those of a clip's frames.
fn beside_tokens(trace: &poem_ir::Trace, table: usize) -> bool {
    (0..trace.nodes.len()).any(|node| {
        let read = read_by(trace, node);
        let (rows, others): (Vec<ValueId>, Vec<ValueId>) =
            (read.into_iter()).partition(|&v| made_by(trace, v, table));
        !rows.is_empty() && (others.into_iter()).any(|v| from(trace, v, &RuntimeInput::Tokens))
    })
}

/// The rows of each table the trace reads at the lanes' positions, or of
/// those a decoder's tokens are placed by alone.
fn position_tables(program: &Program, decoder: bool) -> Vec<u32> {
    let trace = program
        .trace("m", Platform::Cuda, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut tables: Vec<u32> = (trace.nodes.iter().enumerate())
        .filter_map(|(at, node)| match &node.op {
            Operation::Gather(Gather::Embed { ids, vocab, .. })
                if from(&trace, *ids, &RuntimeInput::Positions)
                    && (!decoder || beside_tokens(&trace, at)) =>
            {
                Some(*vocab)
            }
            _ => None,
        })
        .collect();
    tables.sort_unstable();
    tables.dedup();
    tables
}

/// A transcribing decoder that places its tokens by a learned table states
/// its rows: whisper's 448, cohere_transcribe's 1024. One without (rotary)
/// states none, whatever table its encoder places a clip's frames by.
#[test]
fn a_transcribing_decoder_states_its_position_table() {
    let entries = entries_holding("\"transcribe\"");
    assert!(entries.len() >= 3, "{entries:?}");
    for entry in &entries {
        for (size, program, meta) in sized(entry) {
            let Some(transcribe) = meta.get("transcribe") else {
                continue;
            };
            let stated = transcribe.get("positions").and_then(Json::as_u64);
            let table = position_tables(&program, true)
                .first()
                .map(|&rows| u64::from(rows));
            assert_eq!(
                stated, table,
                "`{entry}` at `{size}`: `transcribe.positions` against its decoder's table"
            );
        }
    }
}

/// An encoder reading a learned position table serves a context of its
/// rows, the tokens its release reads: one whose positions start past a
/// padding offset (XLM-R's and MPNet's 2) holds fewer than its config's
/// `max_position_embeddings`, which would read as a context two tokens
/// longer (bge_m3's 8192 of 8194, multilingual_e5_large's 512 of 514).
#[test]
fn an_encoder_s_context_is_its_position_table() {
    let entries = entries_holding("pos_offset");
    assert!(entries.len() >= 3, "{entries:?}");
    for entry in &entries {
        for (size, program, meta) in sized(entry) {
            let stated = poem::meta::context(&meta.to_string());
            let table = position_tables(&program, false)
                .first()
                .map(|&rows| i64::from(rows));
            if table.is_none() {
                // (a rotary size reads no table: its config's length stands)
                continue;
            }
            assert_eq!(
                stated, table,
                "`{entry}` at `{size}`: its context against its position table"
            );
        }
    }
}
