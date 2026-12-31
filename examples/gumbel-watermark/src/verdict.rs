//! The self-check's decision: did the watermark register in this text?
//!
//! The detector scores each distinct context once, and under H0 (text not
//! sampled with this key) its statistic is a standard-normal z-score. The
//! watermark registered when that z reaches [`Z_THRESHOLD`] (one-sided
//! p ~ 3e-5 under H0) over at least [`MIN_CONTEXTS`] contexts. Fewer
//! contexts are too few to judge: a peaked model repeats its contexts, and
//! over a few dozen of them a real watermark's z overlaps the null's, so the
//! check neither passes nor fails such a run.

/// The z a watermarked text must reach.
pub const Z_THRESHOLD: f32 = 4.0;

/// The fewest distinct contexts the check judges over.
pub const MIN_CONTEXTS: usize = 100;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    /// The keyed z reached the threshold.
    Registered,
    /// The keyed z fell short of it over enough contexts: the context hash
    /// is not reaching the sampler.
    Missing,
    /// Too few contexts to judge.
    TooFew,
    /// The text was sampled without the watermark; nothing to check.
    Unwatermarked,
}

impl Verdict {
    #[must_use]
    pub fn of(watermark: bool, contexts: usize, z: f32) -> Verdict {
        if !watermark {
            Verdict::Unwatermarked
        } else if contexts < MIN_CONTEXTS {
            Verdict::TooFew
        } else if z >= Z_THRESHOLD {
            Verdict::Registered
        } else {
            Verdict::Missing
        }
    }

    #[must_use]
    pub fn describe(self, contexts: usize, z: f32) -> String {
        match self {
            Verdict::Registered => {
                format!("registered: z {z:.2} >= {Z_THRESHOLD} over {contexts} contexts")
            }
            Verdict::Missing => {
                format!("missing: z {z:.2} < {Z_THRESHOLD} over {contexts} contexts")
            }
            Verdict::TooFew => format!("too few contexts to judge: {contexts} < {MIN_CONTEXTS}"),
            Verdict::Unwatermarked => "not watermarked".to_string(),
        }
    }
}

/// Where a keyed stream cycled: the distinct contexts it made before it
/// stopped making new ones, and the period it repeats with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cycle {
    pub distinct: usize,
    pub period: usize,
}

/// Whether the stream of per-step contexts ends in a cycle: past its last
/// new context it settles into a loop: the shortest period `p` its suffix
/// repeats with for at least two whole periods, the loop holding every
/// step past the last new context but for an entry of fewer than `p` old
/// contexts off the loop.
/// A watermark that picks each token from its context's keyed noise does
/// exactly this on a peaked model: the same context draws the same token,
/// which makes the same next context.
#[must_use]
pub fn cycle(contexts: &[u32]) -> Option<Cycle> {
    let mut seen = std::collections::HashSet::new();
    let mut last_new = None;
    for (at, &context) in contexts.iter().enumerate() {
        if seen.insert(context) {
            last_new = Some(at);
        }
    }
    let first_old = last_new? + 1;
    let len = contexts.len();
    let tail = len.saturating_sub(first_old);
    for period in 1..=tail / 2 {
        // The loop's start: the step after the last one, scanning back from
        // the end, that differs from the step a period after it.
        let start = (first_old..len - period)
            .rev()
            .find(|&at| contexts[at] != contexts[at + period])
            .map_or(first_old, |at| at + 1);
        // The loop must hold the whole tail but for an entry shorter than
        // one period, and repeat at least twice.
        if start - first_old < period && len - start >= 2 * period {
            return Some(Cycle {
                distinct: seen.len(),
                period,
            });
        }
    }
    None
}

/// The verdict's text, and why a cycled stream is too few to judge.
#[must_use]
pub fn describe(verdict: Verdict, contexts: usize, z: f32, cycled: Option<Cycle>) -> String {
    match (verdict, cycled) {
        (Verdict::TooFew, Some(cycle)) => format!(
            "too few contexts to judge: the keyed output cycled after {} distinct contexts \
             (period {}) — deterministic Gumbel repeats on peaked models; try a different \
             prompt or secret",
            cycle.distinct, cycle.period
        ),
        _ => verdict.describe(contexts, z),
    }
}
