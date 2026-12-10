//! Declarative pass-entry `RegimeSplit` types (`Guard + Def::Merge`, Poem v3.5).
//!
//! Moved out of the retired `.piepack` module (`N6.0d`): regime splits are
//! pure IR data desugared before `classes`/seriation.

use serde::{Deserialize, Serialize};

use crate::cover::BindingId;

/// Pass-entry regime predicate for a [`RegimeSplit`] arm.
///
/// Expresses strictly pass-entry query geometry (`lane.tokens`) and request
/// flags (`Builtin`). `lane.kv_len` is intentionally excluded so mixed-`kv_len`
/// decode batches never trigger `sealed_declines` CUDA Graph misses.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RegimePred {
    /// Whole-batch / unconditional regime (matches all rows).
    All,
    /// `lane.tokens == n` (e.g., `TokensEq(1)` for single-token decode).
    TokensEq(u32),
    /// `lane.tokens > n` (e.g., `TokensGt(1)` for multi-token prefill/chunked).
    TokensGt(u32),
    /// `lane.tokens <= n`.
    TokensLe(u32),
    /// Built-in pass-entry request flag (`Scores`, `Drafts`, `Fresh`, `Media`, `Adapted`, `Masked`).
    Has(crate::Builtin),
    /// Logical negation of a predicate.
    Not(Box<RegimePred>),
    /// Logical conjunction of predicates.
    And(Vec<RegimePred>),
}

impl RegimePred {
    /// Collects all `lane.tokens` scalar cutpoints referenced by this predicate.
    pub fn collect_token_cutpoints(&self, out: &mut Vec<u32>) {
        match self {
            RegimePred::TokensEq(n) => {
                if *n > 1 {
                    out.push(*n - 1);
                }
                out.push(*n);
            }
            RegimePred::TokensGt(n) | RegimePred::TokensLe(n) => out.push(*n),
            RegimePred::Not(inner) => inner.collect_token_cutpoints(out),
            RegimePred::And(terms) => {
                for t in terms {
                    t.collect_token_cutpoints(out);
                }
            }
            RegimePred::All | RegimePred::Has(_) => {}
        }
    }
}

/// Host/prepare kernel kind hoisted into `Phase::Prepare` by a [`RegimeArm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrepareKind {
    AttnPlanDecode,
    AttnPlanPrefill,
    Custom,
}

/// Declarative `Phase::Prepare` specification attached to a [`RegimeArm`],
/// hoisted and deduplicated into `ScheduleSeat`s.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrepareSpec {
    pub symbol: String,
    pub kind: PrepareKind,
}

/// One guarded specialization arm inside a [`RegimeSplit`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegimeArm {
    pub pred: RegimePred,
    pub binding: BindingId,
    pub prepare: Option<PrepareSpec>,
}

/// Declarative regime split for a canonical op (`ssm.gated_delta`,
/// `attn.paged`, etc.), desugared before `classes`/seriation into
/// `Guard + Def::Merge` arms with a mandatory whole-batch fallback.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegimeSplit {
    pub op_name: String,
    pub arms: Vec<RegimeArm>,
    /// Mandatory regime-free whole-batch realization executed if the PQ-Tree
    /// withdraws the split on a heterogeneous batch.
    pub whole_batch_fallback: BindingId,
}

/// Validates that `splits` are well-formed and require at most
/// `MAX_SCALAR_INTERVALS` `lane.tokens` intervals.
pub fn validate_regime_splits(splits: &[RegimeSplit]) -> Result<(), String> {
    let mut cutpoints = Vec::new();
    for split in splits {
        if split.op_name.is_empty() {
            return Err("regime split has empty op_name".to_string());
        }
        if split.arms.is_empty() {
            return Err(format!("regime split for `{}` has no arms", split.op_name));
        }
        for arm in &split.arms {
            arm.pred.collect_token_cutpoints(&mut cutpoints);
        }
    }
    cutpoints.sort_unstable();
    cutpoints.dedup();
    let intervals = if cutpoints.is_empty() {
        0
    } else {
        cutpoints.len() + 1
    };
    if intervals > crate::MAX_SCALAR_INTERVALS {
        return Err(format!(
            "active regime splits require {intervals} token intervals (cutpoints {cutpoints:?}), \
             exceeding MAX_SCALAR_INTERVALS = {}",
            crate::MAX_SCALAR_INTERVALS
        ));
    }
    Ok(())
}
