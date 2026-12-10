//! Shared pure-CPU fire-rung selection helpers (`widest`, `narrowest`,
//! `stated`, `bounded`) reused across engine backends.

use engine::load::RungFacts;

/// Why a rung is no rung of this load: its plan does not compile at it.
pub const NO_PLAN: &str = "its plan does not compile at this budget";

/// Why a rung is no rung of this load: its span leaves no room for one
/// sequence beside it.
pub const NO_ROOM: &str = "no room is left beside it for one sequence";

/// Why a rung's plan does not compile, as a refusal names it: [`NO_PLAN`]
/// and the compile's own error. Held for the life of the process (a load's
/// handful of rungs at most).
#[must_use]
pub fn no_plan(why: &str) -> &'static str {
    Box::leak(format!("{NO_PLAN}: {why}").into_boxed_str())
}

/// The widest feasible rung of `rungs`.
#[must_use]
pub fn widest(rungs: &[RungFacts]) -> Option<u32> {
    rungs
        .iter()
        .filter(|r| r.infeasible.is_none())
        .map(|r| r.tokens)
        .max()
}

/// The narrowest feasible rung of `rungs` a decode fire of `lanes` takes
/// (a row a lane), else the widest feasible. Returns the infeasibility
/// reason of the last rung when none is feasible.
pub fn narrowest(rungs: &[RungFacts], lanes: u32) -> Result<u32, String> {
    let feasible = || rungs.iter().filter(|r| r.infeasible.is_none());
    feasible()
        .map(|r| r.tokens)
        .filter(|&tokens| tokens >= lanes)
        .min()
        .or_else(|| widest(rungs))
        .ok_or_else(|| {
            let why = rungs.last().and_then(|r| r.infeasible);
            format!(
                "no rung of this load is feasible: {}",
                why.unwrap_or("it offers none")
            )
        })
}

/// The widest feasible rung at or under `stated` (`engine.fire_rows`).
pub fn stated(rungs: &[RungFacts], stated: u32) -> Result<u32, String> {
    rungs
        .iter()
        .filter(|r| r.infeasible.is_none() && r.tokens <= stated)
        .map(|r| r.tokens)
        .max()
        .ok_or_else(|| {
            let why = rungs.last().and_then(|r| r.infeasible);
            format!(
                "no rung at or under the stated fire top of {stated} rows \
                 (`engine.fire_rows`) is feasible: {}",
                why.unwrap_or("the load offers none")
            )
        })
}

/// `budget` with fires of at most `top` tokens: its buckets below `top`,
/// then `top`, and as many lanes at most.
#[must_use]
pub fn bounded(budget: &poem_compiler::Budget, top: u32) -> poem_compiler::Budget {
    let mut buckets: Vec<u32> = budget
        .buckets
        .iter()
        .copied()
        .filter(|&b| b < top)
        .collect();
    if !budget.buckets.is_empty() {
        buckets.push(top);
    }
    poem_compiler::Budget {
        max_lanes: budget.max_lanes.min(top),
        max_tokens: top,
        buckets,
        ..budget.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rung(tokens: u32, infeasible: Option<&'static str>) -> RungFacts {
        RungFacts {
            tokens,
            lanes: tokens.min(256),
            keys: tokens,
            launches: 1,
            padded_rows: tokens,
            span_bytes: u64::from(tokens),
            infeasible,
            fire_lanes: 256,
        }
    }

    #[test]
    fn rung_selection_helpers() {
        let rungs = [rung(2048, None), rung(4096, None), rung(4871, None)];
        assert_eq!(widest(&rungs), Some(4871));
        assert_eq!(narrowest(&rungs, 256).unwrap(), 2048);
        assert_eq!(stated(&rungs, 5120).unwrap(), 4871);
        assert_eq!(stated(&rungs, 4096).unwrap(), 4096);
    }
}
