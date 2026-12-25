//! The prologues a step's lanes refused after they ran hold back: the
//! runtime submits the rest of the step again without the refused lanes
//! (`engine::Error::Lanes`), and a pass beside them runs its prologue once
//! over both submissions.

use std::ops::Range;

use engine::InstanceId;

/// What a pass is, read from its lanes (the slot, tokens and positions of
/// each, in order): the same pass submitted again without the lanes beside
/// it refused is the same, its lanes renumbered. Nothing the runtime hands
/// down names a fire, so a guest firing that very pass again, the same
/// tokens at the same positions, is the same pass too.
#[must_use]
pub fn pass<'l>(lanes: impl IntoIterator<Item = (u32, &'l [u32], &'l [u32])>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for lane in lanes {
        lane.hash(&mut hasher);
    }
    hasher.finish()
}

/// The pass of `step` an attachment spans ([`pass`]).
#[must_use]
pub fn attached(step: &engine::fire::Step, attachment: &engine::fire::Attachment) -> u64 {
    let span = attachment.lane..attachment.lane + attachment.lanes.max(1);
    pass(span.filter_map(|lane| {
        let lane = step.lanes.get(lane as usize)?;
        Some((lane.slot, &lane.tokens[..], &lane.positions[..]))
    }))
}

/// An engine's held prologues, step by step: [`Held::begin`] as a step
/// starts, [`Held::runs`] for each pass whose prologue it would run,
/// [`Held::faulted`] for a pass whose prologue did not commit, and
/// [`Held::refused`] where the step refuses lanes after its prologues ran.
#[derive(Debug, Default)]
pub struct Held {
    /// Held by the last step's refusal, for the step after it.
    held: Vec<(InstanceId, u64)>,
    /// What the step being fired holds: taken from `held` as it began.
    step: Vec<(InstanceId, u64)>,
    /// The passes whose prologue is done for the step being fired, each
    /// with the lanes it spans.
    done: Vec<(InstanceId, u64, Range<u32>)>,
}

impl Held {
    /// A step starts: it takes what the last step's refusal held, which
    /// holds back no later step's pass. The runtime submits the rest of a
    /// refused step again as the next step, or drops it.
    pub fn begin(&mut self) {
        self.step = std::mem::take(&mut self.held);
        self.done.clear();
    }

    /// Whether the prologue of `instance`'s pass `pass` over `lanes` runs:
    /// not where the step before ran it and was refused other lanes. Either
    /// way it is done for this step.
    pub fn runs(&mut self, instance: InstanceId, pass: u64, lanes: Range<u32>) -> bool {
        self.done.push((instance, pass, lanes));
        !self.step.contains(&(instance, pass))
    }

    /// `instance`'s prologue did not commit: its lanes fault, and the
    /// retry, if any, runs it again.
    pub fn faulted(&mut self, instance: InstanceId) {
        self.done.retain(|(done, ..)| *done != instance);
    }

    /// The step refused `lanes`: each pass done for it that holds none of
    /// them goes to the engine again, and is held; so is each it held and
    /// never asked of, refused before its prologues.
    pub fn refused(&mut self, lanes: &[u32]) {
        let done = std::mem::take(&mut self.done);
        for (instance, pass) in std::mem::take(&mut self.step) {
            if !done.iter().any(|&(at, of, _)| (at, of) == (instance, pass)) {
                self.held.push((instance, pass));
            }
        }
        for (instance, pass, span) in done {
            if !lanes.iter().any(|lane| span.contains(lane)) {
                self.held.push((instance, pass));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_beside_a_refused_lane_is_held_for_the_next_step_alone() {
        let (beside, refused) = (InstanceId(1), InstanceId(2));
        let this = pass([(0, &[5][..], &[3][..])]);
        let next = pass([(0, &[6][..], &[4][..])]);
        let mut held = Held::default();

        held.begin();
        assert!(held.runs(beside, this, 0..1));
        assert!(held.runs(refused, 7, 1..2));
        held.refused(&[1]);
        // The retry, its lane renumbered, runs none of the held pass's.
        held.begin();
        assert!(!held.runs(beside, this, 0..1), "the retry runs it once");
        // Refused once more, it is held again.
        held.refused(&[3]);
        held.begin();
        assert!(!held.runs(beside, this, 0..1), "held again");

        // A retry refused before its prologues holds what it held.
        held.refused(&[3]);
        held.begin();
        held.refused(&[1]);
        held.begin();
        assert!(
            !held.runs(beside, this, 0..1),
            "held past a refusal before it"
        );

        // The retry dropped: the instance's next pass runs its prologue,
        // and the step after it holds nothing.
        held.refused(&[9]);
        held.begin();
        assert!(
            held.runs(beside, next, 0..1),
            "a dropped retry holds no later pass"
        );
        held.begin();
        assert!(
            held.runs(beside, this, 0..1),
            "a hold is for the next step alone"
        );

        // A prologue that faulted is not held.
        held.begin();
        assert!(held.runs(beside, this, 0..1));
        held.faulted(beside);
        held.refused(&[1]);
        held.begin();
        assert!(
            held.runs(beside, this, 0..1),
            "a faulted prologue runs again"
        );
    }
}
