//! A split preserves a call's meaning. Only the scheduler decides to use one.
use super::{Call, GraphId, Invalid, Limits, Step, Update};
use spec_macros::{sketch, spec};
use std::{ops::Range, sync::Arc};

/// Each term charges a product of dimensions of one input. Empty axes count instances.
pub struct Term {
    pub port: u32,
    pub axes: Vec<usize>,
    pub scale: u64,
}

#[spec(
    "Sum all terms across the actual selected inputs, including repeated reads. Check products and sums. Evaluate each constraint independently. No constraint means no such ceiling. A ceiling of zero allows only zero."
)]
pub struct Constraint {
    pub terms: Vec<Term>,
    pub ceiling: u64,
}

impl Constraint {
    /// One entry per selected read. Validate declared ports and required presence separately.
    pub fn fits(&self, reads: &[(u32, &[u64])]) -> Result<bool, Invalid> {
        let mut total = 0_u64;
        for term in &self.terms {
            for &(port, shape) in reads {
                if port != term.port {
                    continue;
                }
                let mut amount = term.scale;
                for &axis in &term.axes {
                    let n = shape
                        .get(axis)
                        .ok_or_else(|| Invalid("missing input axis".into()))?;
                    amount = amount
                        .checked_mul(*n)
                        .ok_or_else(|| Invalid("input product overflow".into()))?;
                }
                total = total
                    .checked_add(amount)
                    .ok_or_else(|| Invalid("input sum overflow".into()))?;
            }
        }
        Ok(total <= self.ceiling)
    }
}

#[spec(
    "A rule belongs to one immutable registration. The identity alone never proves a split legal. Retain the checked relation between reads, writes and ordering."
)]
pub struct Split {
    pub graph: GraphId,
    pub rule: u32,
    pub inputs: Vec<u32>,
    pub required_state: Vec<u32>,
    pub results: Vec<u32>,
    pub relation: Arc<dyn Relation>,
}

/// The compiler supplies an immutable implementation. Treat every result as a proposal until independently checked.
/// Implemented from graph analysis. Querying a rule never compiles, allocates device storage or schedules work.
pub trait Relation: Send + Sync {
    fn partition(
        &self,
        call: &Call,
        limits: &Limits,
        resume: &[Window],
    ) -> Result<Partition, Invalid>;
}

/// Half-open intervals in the original port's axis order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Window {
    pub port: u32,
    pub axes: Vec<Range<u64>>,
}

pub struct Write {
    /// Local result region to retain after removing boundary overlap.
    pub crop: Vec<Range<u64>>,
    pub destination: Window,
}

/// A private contribution to one logical update. The grant fixes the destination version.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Fragment {
    pub update: Update,
    pub rows: Range<u64>,
}

pub struct Piece {
    pub reads: Vec<Window>,
    pub writes: Vec<Write>,
    /// Whole, indivisible updates, including every channel action.
    pub effects: Vec<Update>,
    pub fragments: Vec<Fragment>,
    pub predecessors: Vec<usize>,
}

#[spec(
    "Bind to the exact graph, rule, original call, authorized history and confirmed resume windows. Each read includes its full dependency closure, including context outside the output interval. Preserve stride phase, padding at original boundaries, whole groups, carry and numerical order.",
    "Crops map to equal extents in caller coordinates. Cover requested results exactly once together with confirmed windows. Reads may overlap. Order predecessors acyclically. Preserve logical effect order, ownership and multiplicity, including effects with no output. Assign each update either once as a whole or as disjoint private state fragments covering the exact authorized write. Never split channel actions. Require a proof for intermediate reads, actual lengths and dependencies or refuse the split.",
    "A settled prefix is the part proved invariant under allowed extensions. Resume only confirmed coordinates within that prefix, with matching dependencies. Recompute any unsettled tail. Refuse unproved or stale partitions."
)]
pub struct Partition {
    pub graph: GraphId,
    pub rule: u32,
    pub step: Step,
    pub resumed: Vec<Window>,
    pub settled: Vec<Window>,
    pub pieces: Vec<Piece>,
}

pub struct Selection {
    pub partition: Arc<Partition>,
    pub piece: usize,
}

impl Limits {
    #[spec(
        "Check joint products, per-port bounds, options, all input relationships and every earlier dependency. Distinguish legal whole, legal pieces and impossible. Current free bytes cannot change this answer."
    )]
    pub fn admits(&self, batch: &super::Batch) -> Result<(), Invalid> {
        sketch!(
            "Verify the registration and every selected piece before charging its actual reads and outputs. Preserve static bounds on shared buffers."
        )
    }
}

/// One-dimensional projection of the coverage rule. The full validator also checks coordinates on every other axis.
pub fn covers(range: Range<u64>, spans: &mut [Range<u64>]) -> bool {
    spans.sort_unstable_by_key(|s| s.start);
    let mut at = range.start;
    for span in spans {
        if span.start != at || span.is_empty() || span.end > range.end {
            return false;
        }
        at = span.end;
    }
    at == range.end
}

/// Check the confirmed ranges for one private successor after matching live attempts.
/// An empty update still requires explicit confirmation through the whole-update path.
pub fn complete_write(
    update: Update,
    next: state::Version,
    rows: Range<u64>,
    confirmed: &[(Fragment, state::Version)],
) -> bool {
    if rows.is_empty()
        || confirmed
            .iter()
            .any(|(part, version)| part.update != update || *version != next)
    {
        return false;
    }
    let mut spans: Vec<_> = confirmed
        .iter()
        .map(|(part, _)| part.rows.clone())
        .collect();
    covers(rows, &mut spans)
}
