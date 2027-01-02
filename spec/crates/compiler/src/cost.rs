//! Compare summaries of legal alternatives before emitting a program.
use crate::{Constraints, Error};
use program::ResourceBounds;
use spec_macros::{sketch, spec};
use std::time::Duration;

/// Compare the same work under one objective. Scores share a unit within a search.
pub(super) struct Alternative {
    pub bounds: ResourceBounds,
    pub score: u64,
    pub uncertainty: u64,
}

#[spec(
    "Start with deterministic structural or analytical costs. Include transfers, layout conversions, launch overhead, communication and overlap. Leave unknown times unknown. Use the same scoring method for the alternatives being compared.",
    "Only use compatible observations, fits and recommendations. Compare whole-run trials with the same baseline and context. Never add those durations as individual kernel times. Ignore malformed or nonfinite fits."
)]
pub(super) fn estimate(
    candidate: &crate::registry::Candidate,
    target: &target::Target,
    tuning: Option<&profile::Profile>,
) -> Option<Duration> {
    sketch!(
        "Estimate the fragment critical path under shared resource contention. Use a structural ranking if predictions are incomplete."
    )
}

#[spec(
    "Use stable baseline order after validating eligibility. Only prune within identical external layouts, effects, numerical guarantees and relevant resource dependencies. Check peak workspace across all live branches. An empty legal set is a separate unsupported signature."
)]
pub(super) fn choose(
    alternatives: &[Alternative],
    constraints: Constraints,
) -> Result<usize, Error> {
    if alternatives.is_empty() {
        return Err(Error::Invalid(
            "cost comparison without a legal candidate".into(),
        ));
    }
    let mut fitting = alternatives
        .iter()
        .enumerate()
        .filter(|(_, a)| constraints.permits(&a.bounds));
    let first = fitting.next().ok_or(Error::WorkspaceLimit)?;
    Ok(fitting
        .fold(first, |best, next| {
            let margin = best.1.uncertainty.saturating_add(next.1.uncertainty);
            if best.1.score.saturating_sub(next.1.score) > margin {
                next
            } else {
                best
            }
        })
        .0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(score: u64, temporary_bytes: u64) -> Alternative {
        Alternative {
            bounds: ResourceBounds {
                persistent_bytes: 0,
                temporary_bytes,
            },
            score,
            uncertainty: 1,
        }
    }

    #[test]
    fn the_workspace_ceiling_precedes_ranking() {
        let alternatives = [candidate(30, 128), candidate(32, 4)];
        let pick = |workspace_bytes| choose(&alternatives, Constraints { workspace_bytes });
        assert_eq!(pick(128).ok(), Some(0));
        assert_eq!(pick(4).ok(), Some(1));
        assert!(matches!(pick(3), Err(Error::WorkspaceLimit)));
    }

    #[test]
    fn noise_preserves_the_default() {
        let c = Constraints { workspace_bytes: 0 };
        assert_eq!(
            choose(&[candidate(32, 0), candidate(30, 0)], c).ok(),
            Some(0)
        );
        assert_eq!(
            choose(&[candidate(32, 0), candidate(29, 0)], c).ok(),
            Some(1)
        );
    }
}
