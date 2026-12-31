//! When a device that loses work is beyond help. One loss may be the work's
//! own doing (too much for what the device has left), so the device is asked
//! after [`ROUNDS`] rounds of losses with nothing landed between them, and
//! only one that does not answer is given up. A tab asks none. A device lost
//! says so itself and is never counted here
//! ([`engine::Completion::on_device_fault`]).

use std::collections::HashMap;

use engine::{LostBy, StepDone, StepOutcome};

/// The rounds of losses after which the device is asked.
#[cfg(not(target_arch = "wasm32"))]
const ROUNDS: u32 = 3;

/// The device's losses, by the numbers its work was given in order.
#[derive(Debug, Default)]
pub(crate) struct Losses {
    /// The number the next work takes.
    next: u64,
    /// The steps in flight, by their numbers.
    flying: HashMap<StepDone, u64>,
    /// The first number given since the last loss was learned: work before
    /// it was in flight then, and its end says nothing new.
    mark: u64,
    rounds: u32,
    /// Why the last round was lost.
    last: String,
}

impl Losses {
    /// Step `at` goes to the device.
    pub(crate) fn given(&mut self, at: StepDone) {
        self.flying.insert(at, self.next);
        self.next += 1;
    }

    /// Step `at` never went to the device.
    pub(crate) fn kept(&mut self, at: StepDone) {
        self.flying.remove(&at);
    }

    /// Step `at` ended as `outcome` says: a loss by the device is a round
    /// where it was given past the last one, and a landing ends the rounds
    /// where it was.
    pub(crate) fn settled(&mut self, at: StepDone, outcome: &StepOutcome) {
        let Some(number) = self.flying.remove(&at).filter(|&at| at >= self.mark) else {
            return;
        };
        match outcome.lost {
            None => self.rounds = 0,
            Some(LostBy::Device) => {
                self.mark = self.next;
                self.rounds += 1;
                let why = outcome.faulted.first().map(|fault| fault.reason.as_str());
                self.last = why.unwrap_or("no reason told").to_string();
                tracing::warn!(number, rounds = self.rounds, why = %self.last, "the device lost a step");
            }
            Some(LostBy::Request | LostBy::Peer) => {}
        }
    }

    /// Why the last round was lost, where the device is to be asked.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn asks(&self) -> Option<String> {
        (self.rounds >= ROUNDS).then(|| self.last.clone())
    }

    /// The device answered.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn stands(&mut self) {
        self.rounds = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::FrameId;

    fn at(frame: u64) -> StepDone {
        StepDone {
            frame: FrameId(frame),
            step: 0,
        }
    }

    fn lost(by: LostBy) -> StepOutcome {
        StepOutcome::lost(1, by, "out of memory")
    }

    /// Steps in flight together are lost by one fault, and an older one that
    /// lands after it says nothing of the device now.
    #[test]
    fn what_was_in_flight_at_a_loss_neither_counts_nor_clears() {
        let mut losses = Losses::default();
        for frame in 0..4 {
            losses.given(at(frame));
        }
        for frame in 0..3 {
            losses.settled(at(frame), &lost(LostBy::Device));
        }
        assert_eq!(losses.rounds, 1);
        losses.settled(at(3), &StepOutcome::committed());
        assert_eq!(losses.rounds, 1);
        losses.given(at(4));
        losses.settled(at(4), &StepOutcome::committed());
        assert_eq!(losses.rounds, 0);
    }

    #[test]
    fn only_the_device_s_own_losses_have_it_asked() {
        let mut losses = Losses::default();
        for (frame, by) in (0..).zip([LostBy::Request, LostBy::Peer].repeat(ROUNDS as usize)) {
            losses.given(at(frame));
            losses.settled(at(frame), &lost(by));
        }
        assert_eq!(losses.asks(), None);
        for frame in 10..10 + u64::from(ROUNDS) {
            assert_eq!(losses.asks(), None);
            losses.given(at(frame));
            losses.settled(at(frame), &lost(LostBy::Device));
        }
        assert_eq!(losses.asks().as_deref(), Some("out of memory"));
        losses.stands();
        assert_eq!(losses.asks(), None);
    }
}
