//! The matmuls an op is made of, for the load-time scans that size scratch,
//! repack banks and classify weights by what multiplies them. A fused op
//! hides its legs inside one node; this is where they come back out.

use poem_ir::{Linear, Operation, ValueId};

/// `(act, w, y)` for every matmul `op` performs.
pub(crate) fn matmuls(op: &Operation) -> impl Iterator<Item = (ValueId, ValueId, ValueId)> {
    match op {
        Operation::Linear(
            Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: false,
                ..
            }
            | Linear::Matmul {
                act,
                w,
                y,
                quant: None,
                logits: true,
                ..
            },
        ) => Some((*act, *w, *y)),
        _ => None,
    }
    .into_iter()
}

/// `trace` with every routed product that quantizes its activations to e4m3
/// (a `gran` a scale, as an MXFP4 release serves) running on its bf16
/// activations instead: this backend has no fp8 matrix path, so it serves
/// them W4A16, as CUDA does off its fp8 GEMMs (`select_a16`).
pub(crate) fn a16(mut trace: poem_ir::Trace) -> poem_ir::Trace {
    for node in &mut trace.nodes {
        if let Operation::Linear(Linear::IndexedMatmul {
            quant,
            input_scales: None,
            ..
        }) = &mut node.op
            && matches!(quant, Some(poem_ir::ActQuant::E4m3 { .. }))
        {
            *quant = None;
        }
    }
    trace
}
