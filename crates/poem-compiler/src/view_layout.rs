//! Lightweight pre-`CoverSelect` `ViewLayout` analysis pass (N6.0 Pillar A).
//!
//! Tracks row-stride contiguity for every SSA value in a [`Trace`] so
//! [`poem_ir::TensorReq::contiguous`] can reject strided views (`Gather::Slice`,
//! `Gather::Transpose`, or non-contiguous packed slices) before `CoverSelect`
//! and `ArenaPlan` unless a kernel explicitly declares `contiguous = False`.

use poem_ir::{Def, Gather, Operation, Trace, ValueId};

/// Memory contiguity classification of one SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowLayout {
    /// Unit-stride contiguous rows (`stride_0 == width`).
    Contiguous,
    /// Non-contiguous or transposed view (`stride_0 != width` or permuted axes).
    Strided,
}

/// Per-value [`RowLayout`] table computed once before `CoverSelect`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewLayout {
    layouts: Vec<RowLayout>,
}

impl ViewLayout {
    /// Analyzes `trace` in topological order and classifies every [`ValueId`].
    #[must_use]
    pub fn analyze(trace: &Trace) -> Self {
        let mut layouts = vec![RowLayout::Contiguous; trace.values.len()];
        for (idx, decl) in trace.values.iter().enumerate() {
            match &decl.def {
                Def::Input(_) | Def::Weight(_) | Def::Bank(_) | Def::Cache(_) => {
                    layouts[idx] = RowLayout::Contiguous;
                }
                Def::Merge(arms) => {
                    let all_contig = arms
                        .iter()
                        .all(|(v, _)| layouts.get(v.0 as usize) == Some(&RowLayout::Contiguous));
                    layouts[idx] = if all_contig {
                        RowLayout::Contiguous
                    } else {
                        RowLayout::Strided
                    };
                }
                Def::Op(op_idx) => {
                    let Some(node) = trace.nodes.get(*op_idx as usize) else {
                        continue;
                    };
                    layouts[idx] = match &node.op {
                        Operation::Gather(Gather::Slice { .. }) => RowLayout::Strided,
                        Operation::Gather(Gather::Transpose { perm, .. }) => {
                            let identity = perm.iter().enumerate().all(|(i, &p)| p as usize == i);
                            if identity {
                                RowLayout::Contiguous
                            } else {
                                RowLayout::Strided
                            }
                        }
                        _ => RowLayout::Contiguous,
                    };
                }
            }
        }
        Self { layouts }
    }

    /// Returns `true` if `v` is guaranteed contiguous unit-stride.
    #[must_use]
    pub fn is_contiguous(&self, v: ValueId) -> bool {
        self.layouts
            .get(v.0 as usize)
            .copied()
            .unwrap_or(RowLayout::Contiguous)
            == RowLayout::Contiguous
    }

    /// Returns the classified [`RowLayout`] of `v`.
    #[must_use]
    pub fn layout(&self, v: ValueId) -> RowLayout {
        self.layouts
            .get(v.0 as usize)
            .copied()
            .unwrap_or(RowLayout::Contiguous)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, ops, trace_hybrid};
    use poem_ir::Operands;

    struct ViewModel;

    impl ForwardHybrid for ViewModel {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            let r = ops::gather::reshape(&x, &[8, 8]);
            let t = ops::gather::transpose(&r, &[1, 0]);
            let f = ops::elemwise::cast(&t, Dtype::F32);
            poem::output("out", &f, None);
        }
    }

    #[test]
    fn transpose_marks_strided_and_materialized_cast_restores_contiguous() {
        let trace = trace_hybrid("view_layout", &ViewModel, Platform::Cuda);
        let views = ViewLayout::analyze(&trace);
        let mut outs = Vec::new();
        // node 0: transpose (strided), node 1: cast (materialized contiguous)
        trace.nodes[0].op.outputs(&mut outs);
        assert_eq!(views.layout(outs[0]), RowLayout::Strided);
        outs.clear();
        trace.nodes[1].op.outputs(&mut outs);
        assert_eq!(views.layout(outs[0]), RowLayout::Contiguous);
    }
}
