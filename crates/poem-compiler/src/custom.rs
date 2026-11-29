//! Derived `ops.custom` sharding inference (`ref_body` analysis) &
//! `WindowState.chunk` (`Ratio(1, B)`) helpers (Poem v3.5 §4.3 & §6.3).
//!
//! Instead of trusting redundant/unverified manual `shard_rule` annotations on
//! `ops.custom(symbol, inputs, *, ref_body, effects)`, the compiler analyzes
//! `ref_body`'s primitive IR directly to derive the exact sharding rule and
//! falls back cleanly to `ref_body` when unclaimed by any `.piepack` Cover.

use poem_ir::{AxisId, Dim, Operation, Trace};

/// Side-effect classification of an `ops.custom` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CustomEffects {
    /// Pure tensor computation (eligible for CSE, DCE, and safe hoisting).
    Pure,
    /// Reads/mutates a declared cache/state handle.
    MutatesState,
}

/// Automatically derived tensor-parallel sharding rule for `ops.custom`,
/// inferred strictly from analyzing `ref_body`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DerivedShardRule {
    /// Output is replicated / independent of TP cut.
    Replicated,
    /// Element-wise across columns (preserves input partition).
    Elementwise,
    /// Cuts heads across TP ranks (contains head-wise attention / batched matmul).
    Heads,
    /// Contains a cross-rank reduction (`Collective::AllReduce` or row-parallel contraction).
    RowParallelReduce,
    /// Contains a column-parallel projection (`Linear::Matmul` without reduction).
    ColumnParallel,
}

/// Analyzes `ref_body` to automatically derive the sharding rule of an
/// `ops.custom` op without redundant manual `shard_rule` annotations.
#[must_use]
pub fn derive_shard_rule(ref_body: &Trace) -> DerivedShardRule {
    let mut has_reduce = false;
    let mut has_heads = false;
    let mut has_matmul = false;
    let mut has_elemwise = false;

    for node in &ref_body.nodes {
        match &node.op {
            Operation::Collective(_) => has_reduce = true,
            Operation::Attn(_) | Operation::Linear(poem_ir::Linear::BatchedMatmul { .. }) => {
                has_heads = true;
            }
            Operation::Linear(_) => has_matmul = true,
            Operation::Elemwise(poem_ir::Elemwise::Reduce { .. }) => has_reduce = true,
            Operation::Elemwise(_) | Operation::Gather(_) => has_elemwise = true,
            _ => {}
        }
    }

    if has_reduce {
        DerivedShardRule::RowParallelReduce
    } else if has_heads {
        DerivedShardRule::Heads
    } else if has_matmul {
        DerivedShardRule::ColumnParallel
    } else if has_elemwise {
        DerivedShardRule::Elementwise
    } else {
        DerivedShardRule::Replicated
    }
}

/// Computes the chunked ragged row dimension produced by
/// `WindowState.chunk(x, width = B)`: `Dim::Ragged { axis, num: 1, den: B }`.
#[must_use]
pub fn window_chunk_dim(axis: AxisId, width: u32) -> Dim {
    assert!(width > 0, "`WindowState.chunk` width must be > 0");
    Dim::Ragged {
        axis,
        num: 1,
        den: width,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Build;
    use poem_ir::{Dim, Guard};

    #[test]
    fn custom_op_derives_shard_rule_from_ref_body_and_computes_window_chunk_dim() {
        let mut b = Build::new();
        let x = b.input(64);
        let y = b.op(x, 64, Guard::Always);
        b.out(y);
        assert_eq!(derive_shard_rule(&b.trace), DerivedShardRule::Elementwise);

        let chunked = window_chunk_dim(AxisId::TOKENS, 64);
        assert_eq!(
            chunked,
            Dim::Ragged {
                axis: AxisId::TOKENS,
                num: 1,
                den: 64,
            }
        );
    }
}
