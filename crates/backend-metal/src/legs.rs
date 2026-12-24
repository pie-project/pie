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
