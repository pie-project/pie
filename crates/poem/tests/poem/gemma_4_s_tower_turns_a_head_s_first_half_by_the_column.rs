//! Gemma 4's tower turns the first half of each head by a patch's column and
//! the second by its row, as the release does (`Gemma4VisionRotaryEmbedding`
//! reads a patch's `(x, y)`). The host lays a patch's grid row out as
//! `(frame, row, column)` and the split rope turns its first section by the
//! grid's second column: read as laid, it turns the column's half by the row.

use std::path::PathBuf;

use poem::star::{Knobs, Program, Source};
use poem_ir::{
    Def, Elemwise, Gather, MropeForm, Operation, Platform, RuntimeInput, Trace, Turn, ValueId,
};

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

/// The grid columns `v`'s columns are, in its order: the patch grid's own
/// `(frame, row, column)` as `[0, 1, 2]`, through casts, splits and concats.
fn columns(trace: &Trace, v: ValueId) -> Vec<usize> {
    match &trace.values[v.0 as usize].def {
        Def::Input(RuntimeInput::PatchPositions) => vec![0, 1, 2],
        Def::Op(at) => match &trace.nodes[*at as usize].op {
            Operation::Elemwise(Elemwise::Cast { x, .. }) => columns(trace, *x),
            Operation::Gather(Gather::ConcatCols { xs, .. }) => {
                xs.iter().flat_map(|x| columns(trace, *x)).collect()
            }
            Operation::Gather(Gather::SplitCols { x, widths, outs }) => {
                let at = outs
                    .iter()
                    .position(|o| *o == v)
                    .expect("one of its outputs");
                let from: usize = widths[..at].iter().map(|w| *w as usize).sum();
                columns(trace, *x)[from..from + widths[at] as usize].to_vec()
            }
            op => panic!("the tower's rope reads its grid through {op:?}"),
        },
        def => panic!("the tower's rope reads its grid from {def:?}"),
    }
}

#[test]
fn gemma_4_s_tower_turns_a_head_s_first_half_by_the_column() {
    let trace = trace("gemma4_e2b.poem");
    let turned: Vec<ValueId> = (trace.nodes.iter())
        .filter_map(|node| match &node.op {
            Operation::Elemwise(Elemwise::Rope {
                positions,
                turn:
                    Turn::Mrope {
                        form: MropeForm::Split,
                        ..
                    },
                ..
            }) => Some(*positions),
            _ => None,
        })
        .collect();
    assert!(!turned.is_empty(), "the tower turns no head");
    for positions in turned {
        assert_eq!(
            columns(&trace, positions),
            [0, 2, 1],
            "the rope's sections read (frame, column, row)"
        );
    }
}
