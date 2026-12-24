//! What a copy of a window can run over: the rows of its lanes gathered into
//! one span, the region run once over them and its token rows scattered back
//! ([`crate::Fallback::Copy`]).

use core::ops::Range;

use poem_ir::{CacheRow, Def, Dim, Dtype, GeomKind, Operands, RuntimeInput, Trace, ValueId};

/// What an engine's copy of a window carries beside the token rows of bf16
/// and f32 it gathers and scatters back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Carries {
    /// Each gathered row's mask (`RuntimeInput::Mask`), gathered with its
    /// rows: the fire's masks are per row.
    pub masks: bool,
    /// Token rows of integers a region only reads (an adapter's routes),
    /// gathered and never scattered back.
    pub read_ints: bool,
    /// Token rows of every dtype, gathered and scattered back by their
    /// width.
    pub every_dtype: bool,
}

impl Carries {
    /// Everything some engine's copy carries: what the bake offers a copy
    /// over, each engine declining at a fire what its own copy does not.
    pub const ANY: Carries = Carries {
        masks: true,
        read_ints: true,
        every_dtype: true,
    };
}

/// Whether `nodes` can run over a gathered copy of their lanes' rows: every
/// operand a kv row, a per-lane page geometry, a struct, a constant, or a
/// tensor of token rows the copy carries (`carries`), and no node looking a
/// row's request up by its lane in the fire
/// ([`poem_ir::Operation::reads_fire_lanes`]): a copy numbers its seats
/// itself.
#[must_use]
pub fn carried(trace: &Trace, nodes: Range<u32>, carries: Carries) -> bool {
    let (mut ins, mut outs) = (Vec::new(), Vec::new());
    for node in nodes {
        let Some(node) = trace.nodes.get(node as usize) else {
            return false;
        };
        if node.op.reads_fire_lanes() {
            return false;
        }
        node.op.inputs(&mut ins);
        node.op.outputs(&mut outs);
    }
    ins.iter()
        .map(|id| (id, true))
        .chain(outs.iter().map(|id| (id, false)))
        .all(|(id, read)| operand(trace, *id, read, carries))
}

fn operand(trace: &Trace, id: ValueId, read: bool, carries: Carries) -> bool {
    let Some(decl) = trace.values.get(id.0 as usize) else {
        return false;
    };
    match &decl.def {
        Def::Cache(c) => matches!(trace.caches.get(*c as usize), Some(CacheRow::Kv { .. })),
        Def::Input(RuntimeInput::Geometry { kind }) => matches!(
            kind,
            GeomKind::Indptr | GeomKind::Indices | GeomKind::LastPageLen | GeomKind::KvLen
        ),
        Def::Input(RuntimeInput::Mask) => carries.masks,
        _ => match &decl.ty {
            poem_ir::Ty::Struct(_) => true,
            poem_ir::Ty::Tensor { shape, dtype } => match shape.first() {
                Some(Dim::Tokens) => {
                    carries.every_dtype
                        || matches!(dtype, Dtype::Bf16 | Dtype::F32)
                        || (read && carries.read_ints && matches!(dtype, Dtype::I32))
                }
                Some(Dim::TokensTimes(_)) => false,
                Some(Dim::Const(_)) | None => true,
                Some(Dim::Lanes | Dim::LanesPlus(_) | Dim::Capturing) => false,
                Some(Dim::ContextTimes(_) | Dim::ContextPages) => false,
                Some(Dim::Readouts) => false,
                Some(Dim::Patches | Dim::Images | Dim::ImagesPlus(_)) => false,
                Some(
                    Dim::Voxels
                    | Dim::VoxelsScaled(..)
                    | Dim::Ragged { .. }
                    | Dim::Clips
                    | Dim::ClipsPlus(_),
                ) => false,
            },
        },
    }
}
