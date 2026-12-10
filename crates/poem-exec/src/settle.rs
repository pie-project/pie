//! Shared pure-CPU step settlement tracking (`Airborne` and `Arms`) reused
//! across CUDA, Metal, WebGPU, and XLA engines.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic issued / settled step counter shared between submission and
/// completion threads.
#[derive(Debug, Clone, Default)]
pub struct Airborne {
    counts: Arc<Counts>,
}

#[derive(Debug, Default)]
struct Counts {
    issued: AtomicU64,
    settled: AtomicU64,
}

impl Airborne {
    /// Sentinel sequence number considered already settled.
    pub const NEVER: u64 = u64::MAX;

    #[must_use]
    pub fn new() -> Airborne {
        Airborne::default()
    }

    /// The sequence number the next entered step will receive.
    #[must_use]
    pub fn next_seq(&self) -> u64 {
        self.counts.issued.load(Ordering::Acquire)
    }

    /// Alias of [`Self::next_seq`]: the steps entered so far.
    #[must_use]
    pub fn entered(&self) -> u64 {
        self.next_seq()
    }

    pub fn enter(&self) -> u64 {
        self.counts.issued.fetch_add(1, Ordering::AcqRel)
    }

    pub fn leave(&self) {
        self.counts.settled.fetch_add(1, Ordering::Release);
    }

    pub fn abandon(&self) {
        self.leave();
    }

    #[must_use]
    pub fn count(&self) -> u64 {
        self.counts
            .issued
            .load(Ordering::Acquire)
            .saturating_sub(self.counts.settled.load(Ordering::Acquire))
    }

    #[must_use]
    pub fn settled_past(&self, seq: u64) -> bool {
        seq == Airborne::NEVER || self.counts.settled.load(Ordering::Acquire) > seq
    }
}

/// Fixed-depth pool of in-flight execution arms.
#[derive(Debug, Clone)]
pub struct Arms {
    taken: Vec<bool>,
}

impl Arms {
    #[must_use]
    pub fn of(depth: usize) -> Arms {
        Arms {
            taken: vec![false; depth.max(1)],
        }
    }

    #[must_use]
    pub fn depth(&self) -> usize {
        self.taken.len()
    }

    #[must_use]
    pub fn free(&self) -> Option<usize> {
        self.taken.iter().position(|held| !held)
    }

    pub fn take(&mut self, at: usize) {
        if let Some(held) = self.taken.get_mut(at) {
            *held = true;
        }
    }

    pub fn give(&mut self, at: usize) {
        if let Some(held) = self.taken.get_mut(at) {
            *held = false;
        }
    }

    #[must_use]
    pub fn held(&self) -> usize {
        self.taken.iter().filter(|held| **held).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn airborne_and_arms_track_in_flight_steps() {
        let air = Airborne::new();
        assert!(air.settled_past(Airborne::NEVER));
        assert_eq!(air.count(), 0);
        let s0 = air.enter();
        assert_eq!(s0, 0);
        assert_eq!(air.next_seq(), 1);
        assert_eq!(air.count(), 1);
        assert!(!air.settled_past(s0));
        air.leave();
        assert!(air.settled_past(s0));
        assert_eq!(air.count(), 0);

        let mut arms = Arms::of(2);
        assert_eq!(arms.depth(), 2);
        assert_eq!(arms.free(), Some(0));
        arms.take(0);
        assert_eq!(arms.free(), Some(1));
        assert_eq!(arms.held(), 1);
        arms.give(0);
        assert_eq!(arms.held(), 0);
    }
}
