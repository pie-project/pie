//! Which causal convs the rs buffer covers: the one statement the chunk
//! plan's rs rows and every backend's rs layout read.
//!
//! A buffered fire (`RsVerb::Buffer`) leaves a recurrent state as it was and
//! lands the rows it would have folded in the lane's rs buffer; a later fold
//! replays them. Every state a fire advances must take part, or a partial
//! fold (a speculative verify keeping some of its drafts, a rewind) leaves it
//! advanced past rows the fold never took. Qwen4's PLE conv was left out
//! because the rule read "a conv that feeds a recurrence": it feeds a
//! residual, so its state advanced on every buffered fire.

use std::collections::{HashMap, HashSet};

use poem_ir::{Def, Operation, Ssm, Trace, ValueId};

/// The bytes a token of a gated-delta row's scalars plane takes
/// (`ChunkProfile::rs_corrected`): two f32 runs of `v_heads`, each value
/// head's log-gate `g = -exp(A_log) * softplus(a + dt_bias)`, then its key
/// norm's inverse (its key head's, repeated over the value heads that share
/// it), as the writing engine's scan norms a key: an engine reads only the
/// rows it wrote. The step that lands the row writes them
/// (it holds both); a reader of a buffered row takes them instead of
/// recomputing them from the row's `[b | a]` and keys. A backend whose
/// kernels recompute them leaves the plane unwritten and unread: a fork
/// copies it with the rest, and nothing reads what it holds.
#[must_use]
pub const fn gdn_scalars_bytes(v_heads: u32) -> u64 {
    2 * v_heads as u64 * 4
}

/// What a buffered conv's output feeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feeds {
    /// A gated-delta scan's `qkv`.
    GatedDelta,
    /// A KDA scan's `mixed`.
    Kda,
    /// A Mamba-2 scan's `xbc`.
    Mamba2,
    /// No recurrence: its own state is the only one it advances (Qwen4's
    /// PLE conv).
    Alone,
}

/// A causal conv (`Ssm::CausalConv1d` or `CausalConv1dChunked`, any
/// dilation) whose state the rs buffer defers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferedConv {
    /// Its node's index in the trace.
    pub node: usize,
    /// The conv's input: the rows the rs buffer holds and a fold replays.
    pub x: ValueId,
    /// Its state, a cache row.
    pub state: ValueId,
    /// Its output.
    pub y: ValueId,
    /// The prompt form (`CausalConv1dChunked`), whose `x` the rs rows size.
    pub chunked: bool,
    pub feeds: Feeds,
}

/// The causal convs of `trace` the rs buffer covers, in node order: every
/// one whose state is a cache row, except one that feeds a recurrence
/// committing as it runs (a gated delta rule whose gates no gate prep
/// lands), whose conv then commits with it. A short conv
/// (`ConvOut::Residual`, `ConvOut::Plain`) is covered where the trace keeps
/// an rs buffer without it, a SiLU conv's or an n-gram window's, or where its
/// load takes rows back: it drafts, or was asked to (`Facts::retracts`). Any
/// other trace of short convs alone (LFM, Inkling) keeps none, and folds as
/// it runs. A gated
/// delta rule of several updates a row (Gated DeltaProduct) buffers as one
/// of one does; an engine that replays none refuses it by name.
pub fn buffered_convs(trace: &Trace) -> impl Iterator<Item = BufferedConv> + '_ {
    let mut feeds: HashMap<u32, Option<Feeds>> = HashMap::new();
    let mut record_feed = |id: ValueId, kind: Option<Feeds>| {
        feeds.insert(id.0, kind);
        if let Some(decl) = trace.values.get(id.0 as usize)
            && let Def::Merge(arms) = &decl.def
        {
            for &(arm_v, _) in arms {
                feeds.insert(arm_v.0, kind);
            }
        }
    };
    for node in &trace.nodes {
        if let Operation::Ssm(op) = &node.op {
            match op {
                Ssm::GatedDelta {
                    qkv,
                    gates,
                    householder,
                    ..
                } => {
                    let formed = *householder > 1 || poem_ir::gdn_gates_of(trace, *gates).is_some();
                    record_feed(*qkv, formed.then_some(Feeds::GatedDelta));
                }
                Ssm::Kda { mixed, .. } => {
                    record_feed(*mixed, Some(Feeds::Kda));
                }
                Ssm::Mamba2 { xbc, .. } => {
                    record_feed(*xbc, Some(Feeds::Mamba2));
                }
                _ => {}
            }
        }
    }
    let cached = |id: ValueId| {
        matches!(
            trace.values.get(id.0 as usize).map(|value| &value.def),
            Some(Def::Cache(_))
        )
    };
    let covered = move |node: usize, n: &poem_ir::Node| {
        let (x, state, epilogue, y) = match &n.op {
            Operation::Ssm(Ssm::CausalConv1d {
                x,
                state,
                coeff: None,
                epilogue,
                y,
                ..
            }) => (*x, *state, *epilogue, *y),
            _ => return None,
        };
        let chunked = !crate::regime::is_step_arm(trace, n);
        if !cached(state) {
            return None;
        }
        let feeds = feeds.get(&y.0).copied().unwrap_or(Some(Feeds::Alone))?;
        let conv = BufferedConv {
            node,
            x,
            state,
            y,
            chunked,
            feeds,
        };
        Some((conv, epilogue != poem_ir::ConvOut::Silu))
    };
    let retracts = trace.facts.retracts || trace.drafter.is_some() || !trace.drafting.is_empty();
    let buffers = retracts
        || trace.nodes.iter().enumerate().any(|(node, n)| {
            matches!(n.op, Operation::Gather(poem_ir::Gather::NgramIds { .. }))
                || covered(node, n).is_some_and(|(_, short)| !short)
        });
    trace
        .nodes
        .iter()
        .enumerate()
        .filter_map(move |(node, n)| covered(node, n))
        .filter(move |(_, short)| buffers || !short)
        .map(|(conv, _)| conv)
}

/// The recurrences of `trace` the rs buffer replays, by their nodes: those a
/// buffered conv feeds. A fold replays the conv's input through both, so one
/// no conv feeds has no rows to replay and commits as it runs.
#[must_use]
pub fn replayed(trace: &Trace) -> HashSet<usize> {
    let landed: HashSet<ValueId> = buffered_convs(trace).map(|conv| conv.y).collect();
    let fed = |id: &ValueId| {
        landed.contains(id)
            || matches!(
                trace.values.get(id.0 as usize).map(|value| &value.def),
                Some(Def::Merge(arms)) if arms.iter().any(|(arm, _)| landed.contains(arm))
            )
    };
    let nodes = trace.nodes.iter().enumerate();
    nodes
        .filter(|(_, node)| match &node.op {
            Operation::Ssm(
                Ssm::GatedDelta { qkv: x, .. }
                | Ssm::Kda { mixed: x, .. }
                | Ssm::Mamba2 { xbc: x, .. },
            ) => fed(x),
            _ => false,
        })
        .map(|(at, _)| at)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::paired::{CASES, Laid};

    /// A recurrence is replayed where a short conv lands its rows, in both
    /// its readings, and nowhere else.
    #[test]
    fn a_recurrence_no_short_conv_feeds_commits_as_it_runs() {
        let of = |name: &str| {
            let case = CASES.iter().find(|case| case.name == name);
            let case = case.expect("a case of the paired fire");
            let (trace, _) = case.trace(poem_ir::Platform::Metal, Laid::Apart);
            let scans = trace.nodes.iter().filter(|node| {
                matches!(
                    node.op,
                    Operation::Ssm(Ssm::GatedDelta { .. } | Ssm::Kda { .. } | Ssm::Mamba2 { .. })
                )
            });
            (scans.count(), replayed(&trace).len())
        };
        for name in ["gated_delta", "kda", "mamba2"] {
            let (scans, held) = of(name);
            assert!(scans > 0 && held == scans, "{name}: {held} of {scans}");
        }
        let (scans, held) = of("gated_delta, kda, mamba2 no short conv feeds");
        assert!(scans > 0 && held == 0, "{held} of {scans}");
    }

    /// Short convs alone wait for their rows in a load that takes rows back,
    /// and in no other.
    #[test]
    fn short_convs_alone_are_buffered_only_where_rows_are_taken_back() {
        let case = (CASES.iter()).find(|case| case.name.starts_with("short convs alone"));
        let (mut trace, _) =
            (case.expect("a case of the paired fire")).trace(poem_ir::Platform::Metal, Laid::Apart);
        assert!(buffered_convs(&trace).count() > 0);
        trace.facts.retracts = false;
        assert_eq!(buffered_convs(&trace).count(), 0);
    }
}
