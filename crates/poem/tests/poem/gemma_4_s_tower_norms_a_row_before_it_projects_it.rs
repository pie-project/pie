//! Gemma 4's vision embedder norms each pooled row, with no gain, before it
//! projects the row into the trunk (`Gemma4MultimodalEmbedder`'s
//! `embedding_pre_projection_norm`). A pooled row of the E2B release is some
//! thousand times the size of a token's embedding; projected unnormed, it
//! drowns the picture, and the model answers that it sees none.

use std::path::PathBuf;

use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Elemwise, Operands, Operation, Platform, Trace, UnaryOp, ValueId};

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

/// Whether `v` is reached from a reciprocal square root through elementwise
/// ops alone: whether it is a row so normed, or made of one.
fn normed(trace: &Trace, v: ValueId) -> bool {
    let Def::Op(at) = trace.values[v.0 as usize].def else {
        return false;
    };
    match &trace.nodes[at as usize].op {
        Operation::Elemwise(Elemwise::Unary {
            op: UnaryOp::Rsqrt, ..
        }) => true,
        op @ Operation::Elemwise(_) => inputs(op).into_iter().any(|v| normed(trace, v)),
        _ => false,
    }
}

#[test]
fn gemma_4_s_tower_norms_a_row_before_it_projects_it() {
    let trace = trace("gemma4_e2b.poem");
    let projection = (trace.params.iter())
        .position(|p| p.name == "tower.projection")
        .unwrap_or_else(|| panic!("no `tower.projection`"));
    let weight = |v: &ValueId| trace.values[v.0 as usize].def == Def::Weight(projection as u32);
    let projected: Vec<ValueId> = (trace.nodes.iter())
        .map(|node| inputs(&node.op))
        .filter(|ins| ins.iter().any(weight))
        .flat_map(|ins| ins.into_iter().filter(|v| !weight(v)))
        .collect();
    assert!(!projected.is_empty(), "nothing reads the projection");
    for row in projected {
        assert!(normed(&trace, row), "the tower projects {row:?} unnormed");
    }
}
