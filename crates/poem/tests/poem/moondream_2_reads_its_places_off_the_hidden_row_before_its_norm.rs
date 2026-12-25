//! Moondream 2's region model reads a place off the decoder's last hidden
//! row as it stands before the final norm, which only its head reads
//! (text.py:163-167; moondream.py:765 hands `_generate_points` the raw
//! hidden). Read off the normed row, the coordinates it decodes land
//! elsewhere. A deployment that cuts the part `region` traces no weight of
//! it and reads out no place.

use std::path::PathBuf;

use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Elemwise, Operands, Operation, Platform, Trace, UnaryOp, ValueId};

fn traced(parts: &[&str]) -> Trace {
    let models = Source::dir(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"));
    let program = Program::open(&models, "moondream2.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let knobs = Knobs {
        parts: Some(parts.iter().map(|p| p.to_string()).collect()),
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

/// Whether `v` is reached from a reciprocal square root through
/// elementwise ops and row gathers alone: whether it is a row so normed.
fn normed(trace: &Trace, v: ValueId) -> bool {
    let Def::Op(at) = trace.values[v.0 as usize].def else {
        return false;
    };
    match &trace.nodes[at as usize].op {
        Operation::Elemwise(Elemwise::Unary {
            op: UnaryOp::Rsqrt, ..
        }) => true,
        op @ (Operation::Elemwise(_) | Operation::Gather(_)) => {
            inputs(op).into_iter().any(|v| normed(trace, v))
        }
        _ => false,
    }
}

/// The values the weight `name` is multiplied with.
fn read_by(trace: &Trace, name: &str) -> Vec<ValueId> {
    let at = (trace.params.iter())
        .position(|p| p.name == name)
        .unwrap_or_else(|| panic!("no `{name}`"));
    let weight = |v: &ValueId| trace.values[v.0 as usize].def == Def::Weight(at as u32);
    let read: Vec<ValueId> = (trace.nodes.iter())
        .map(|node| inputs(&node.op))
        .filter(|ins| ins.iter().any(weight))
        .flat_map(|ins| ins.into_iter().filter(|v| !weight(v)))
        .collect();
    assert!(!read.is_empty(), "nothing reads `{name}`");
    read
}

#[test]
fn moondream_2_reads_its_places_off_the_hidden_row_before_its_norm() {
    let trace = traced(&["region"]);
    for row in read_by(&trace, "head.w") {
        assert!(normed(&trace, row), "the head reads {row:?} unnormed");
    }
    for name in ["region.coord_fc1.w", "region.size_fc1.w"] {
        for row in read_by(&trace, name) {
            assert!(!normed(&trace, row), "`{name}` reads {row:?} normed");
        }
    }
    let outputs: Vec<&str> = trace.outputs.iter().map(|o| o.name.as_str()).collect();
    for name in ["logits", "coord", "size"] {
        assert!(outputs.contains(&name), "no output `{name}` of {outputs:?}");
    }

    let cut = traced(&[]);
    let laid: Vec<&str> = (cut.params.iter())
        .map(|p| p.name.as_str())
        .filter(|n| n.starts_with("region."))
        .collect();
    assert!(laid.is_empty(), "the part cut lays {laid:?}");
    let outputs: Vec<&str> = cut.outputs.iter().map(|o| o.name.as_str()).collect();
    assert!(
        !outputs.contains(&"coord") && !outputs.contains(&"size"),
        "the part cut reads out {outputs:?}"
    );
}
