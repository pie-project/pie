//! What a turn without progress says in the log: a fire or a call at work is
//! no error, however long it takes; work that nothing is at is stuck.

use std::time::Duration;

/// A device's fire or a call of the lane's is said from here, and again each
/// time the quiet has doubled.
const AT_WORK: Duration = Duration::from_secs(60);
/// Work that neither the device nor the lane is at is stuck from here, and
/// said again a minute after each time.
const STUCK: Duration = Duration::from_secs(10);
const STUCK_AGAIN: Duration = Duration::from_secs(60);
/// A lane so long in one call may hang in it, where no engine's watch over
/// its device looks.
const HELD: Duration = Duration::from_secs(10 * 60);

/// What is at the scheduler's work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum At {
    /// The lane, in one call for so long.
    Lane(Duration),
    /// The device, on a fire the engine took.
    Device,
    /// Nothing known to it.
    Nothing,
}

/// What is to be said now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Says {
    /// It is at work, nothing landed for so long.
    Working(Duration),
    /// Nothing moved it, or its lane left its call, for so long.
    Stuck(Duration),
}

/// The turns since the last progress.
#[derive(Default)]
pub(super) struct Quiet {
    /// How long there was none when nothing was last seen to be at work.
    idle_from: Option<Duration>,
    working: u32,
    held: u32,
    stuck: u32,
}

impl Quiet {
    /// A turn `quiet` after the last progress finds `at` at work.
    pub(super) fn says(&mut self, quiet: Duration, at: At) -> Option<Says> {
        if let At::Lane(held) = at {
            if held < HELD {
                self.held = 0;
            } else if held >= HELD * 2u32.saturating_pow(self.held) {
                self.held += 1;
                return Some(Says::Stuck(held));
            }
        }
        if at == At::Nothing {
            let idle = quiet.saturating_sub(*self.idle_from.get_or_insert(quiet));
            let due = STUCK.saturating_add(STUCK_AGAIN * self.stuck);
            return (idle >= due).then(|| {
                self.stuck += 1;
                Says::Stuck(idle)
            });
        }
        (self.idle_from, self.stuck) = (None, 0);
        (quiet >= AT_WORK * 2u32.saturating_pow(self.working)).then(|| {
            self.working += 1;
            Says::Working(quiet)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a quiet of `secs` says, a turn a quarter second, `at` by its
    /// seconds: each line's kind and the second it is said at.
    fn said(secs: u64, at: impl Fn(Duration) -> At) -> Vec<(&'static str, u64)> {
        let mut quiet = Quiet::default();
        (0..=secs * 4)
            .map(|turn| Duration::from_millis(turn * 250))
            .filter_map(|now| {
                let kind = match quiet.says(now, at(now))? {
                    Says::Working(_) => "working",
                    Says::Stuck(_) => "stuck",
                };
                Some((kind, now.as_secs()))
            })
            .collect()
    }

    #[test]
    fn a_fire_or_a_call_at_work_is_no_error() {
        assert_eq!(said(59, |_| At::Device), []);
        assert_eq!(said(59, At::Lane), []);
        let working = [("working", 60), ("working", 120), ("working", 240)];
        assert_eq!(said(300, |_| At::Device), working);
        assert_eq!(said(300, At::Lane), working);
    }

    #[test]
    fn work_nothing_is_at_is_stuck() {
        let stuck = [("stuck", 10), ("stuck", 70), ("stuck", 130)];
        assert_eq!(said(150, |_| At::Nothing), stuck);
        // (from when the lane left its call, not from the last landing)
        let left = |now: Duration| match now.as_secs() {
            0..40 => At::Lane(now),
            _ => At::Nothing,
        };
        assert_eq!(said(60, left), [("stuck", 50)]);
    }

    #[test]
    fn a_lane_long_in_one_call_may_hang_in_it() {
        let said = said(1300, At::Lane);
        let stuck: Vec<_> = said.iter().filter(|(kind, _)| *kind == "stuck").collect();
        assert_eq!(stuck, [&("stuck", 600), &("stuck", 1200)]);
    }
}
