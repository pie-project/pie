//! Gemma 4 reads a picture's rows of each layer's own embedding table at the
//! pad id, 0, as the release does (`Gemma4Model` puts the pad id where a
//! picture's tokens stand before it reads the per-layer inputs), not at the
//! token that holds a picture's place.

use std::path::PathBuf;

use poem::star::{Knobs, Program, Source};
use poem_ir::{BinaryOp, Def, Elemwise, Gather, Operands, Operation, Platform, Trace, ValueId};

fn trace(entry: &str) -> Trace {
    let models = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let program = Program::open(&models, entry).unwrap_or_else(|e| panic!("{e:#}"));
    let knobs = Knobs {
        parts: Some(["vision".to_string()].into()),
        ..Knobs::default()
    };
    program
        .trace("m", Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

fn inputs(op: &Operation) -> Vec<ValueId> {
    let mut ins = Vec::new();
    op.inputs(&mut ins);
    ins
}

fn made_by(trace: &Trace, v: ValueId) -> Option<&Operation> {
    match trace.values[v.0 as usize].def {
        Def::Op(at) => Some(&trace.nodes[at as usize].op),
        _ => None,
    }
}

/// Whether `v` is a value times 0.
fn zeros(trace: &Trace, v: ValueId) -> bool {
    let zero = |v: &ValueId| matches!(made_by(trace, *v), Some(Operation::Elemwise(Elemwise::Fill { value, .. })) if *value == 0.0);
    matches!(made_by(trace, v), Some(Operation::Elemwise(Elemwise::Binary { x, y, op: BinaryOp::Mul, .. })) if zero(x) || zero(y))
}

/// Whether `v` holds the id 0 on the rows a picture lands on: zeros scattered
/// over it by the picture's routes, through casts, gathers and merges.
fn padded(trace: &Trace, v: ValueId) -> bool {
    if let Def::Merge(arms) = &trace.values[v.0 as usize].def {
        return arms.iter().any(|(v, _)| padded(trace, *v));
    }
    match made_by(trace, v) {
        Some(Operation::Gather(Gather::ScatterLiveRows { src, .. })) => zeros(trace, *src),
        Some(Operation::Elemwise(Elemwise::Cast { x, .. })) => padded(trace, *x),
        Some(op @ Operation::Gather(_)) => inputs(op).into_iter().any(|v| padded(trace, v)),
        _ => false,
    }
}

#[test]
fn gemma_4_reads_a_picture_s_per_layer_rows_at_the_pad_id() {
    let trace = trace("gemma4.poem");
    let tables: Vec<u32> = (trace.params.iter().enumerate())
        .filter(|(_, p)| p.name.starts_with("ple.per_layer.") && p.name.ends_with(".table"))
        .map(|(at, _)| at as u32)
        .collect();
    assert!(!tables.is_empty(), "no per-layer table");
    let table = |v: &ValueId| matches!(trace.values[v.0 as usize].def, Def::Weight(at) if tables.contains(&at));
    let read: Vec<ValueId> = (trace.nodes.iter())
        .map(|node| inputs(&node.op))
        .filter(|ins| ins.iter().any(table))
        .flat_map(|ins| ins.into_iter().filter(|v| !table(v)))
        .collect();
    assert!(!read.is_empty(), "nothing reads a per-layer table");
    for ids in read {
        assert!(
            padded(&trace, ids),
            "a per-layer table reads {ids:?}, which holds no pad id"
        );
    }
}
