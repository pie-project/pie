//! A wait on a peer that ends only on news of its death.
//!
//! A mesh connect waits for a peer that is not listening or not dialing yet
//! (it is still loading, or its first fire is still cold) with no wall-clock
//! deadline: a slow peer is waited for, never turned into a failure. The wait
//! ends when this process learns the peer is gone: an explicit abort of the
//! communicator ([`PeerWait::abort`], e.g. `HostBridge::abort` after a fault),
//! or [`abort_peer_waits`], which the shard daemon calls when its coordinator
//! drops it or tells it a peer's open failed. Either way the waiting connect
//! fails with `CommError::Disconnected` naming the peer and the reason.

use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

/// How often a wait that is still open says so.
const WAIT_LOG_EVERY: Duration = Duration::from_secs(10);

/// Every live [`PeerWait`] of this process, so [`abort_peer_waits`] reaches
/// them without a handle to their communicator.
static LIVE: Mutex<Vec<Weak<PeerWait>>> = Mutex::new(Vec::new());

/// The abort a peer wait listens for; shared by everything that waits on
/// behalf of one communicator table.
#[derive(Debug, Default)]
pub struct PeerWait {
    reason: Mutex<Option<String>>,
}

impl PeerWait {
    /// A wait registered with this process, so [`abort_peer_waits`] ends it.
    #[must_use]
    pub fn new() -> Arc<Self> {
        let wait = Arc::new(Self::default());
        let mut live = LIVE.lock().unwrap();
        live.retain(|w| w.strong_count() > 0);
        live.push(Arc::downgrade(&wait));
        wait
    }

    /// A wait only [`Self::abort`] ends: not registered with the process.
    #[must_use]
    pub fn unregistered() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Ends every wait on this handle, now and later. The first reason
    /// stands. Idempotent.
    pub fn abort(&self, reason: &str) {
        self.reason
            .lock()
            .unwrap()
            .get_or_insert_with(|| reason.to_string());
    }

    /// Why the wait was ended, if it was.
    #[must_use]
    pub fn aborted(&self) -> Option<String> {
        self.reason.lock().unwrap().clone()
    }
}

/// Ends every peer wait in this process: the process learned that a peer it
/// may be waiting for is gone (its coordinator dropped it, or reported that a
/// peer's open failed).
pub fn abort_peer_waits(reason: &str) {
    let live: Vec<Arc<PeerWait>> = {
        let mut live = LIVE.lock().unwrap();
        live.retain(|w| w.strong_count() > 0);
        live.iter().filter_map(Weak::upgrade).collect()
    };
    for wait in live {
        wait.abort(reason);
    }
}

/// Paces the "still waiting" line of one wait.
pub(crate) struct WaitLog {
    since: Instant,
    next: Instant,
}

impl WaitLog {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            since: now,
            next: now + WAIT_LOG_EVERY,
        }
    }

    /// Says what is still awaited, once per [`WAIT_LOG_EVERY`].
    pub(crate) fn tick(&mut self, what: impl FnOnce() -> String) {
        let now = Instant::now();
        if now >= self.next {
            self.next = now + WAIT_LOG_EVERY;
            eprintln!(
                "comm::p2p: still waiting ({} s): {}",
                self.since.elapsed().as_secs(),
                what()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `abort_peer_waits` is process-wide, so it is tested in its own process
    // (tests/peer_wait.rs), not beside the unit tests that connect meshes.
    #[test]
    fn the_first_abort_reason_stands() {
        let w = PeerWait::unregistered();
        assert_eq!(w.aborted(), None);
        w.abort("own fault");
        w.abort("later");
        assert_eq!(w.aborted().as_deref(), Some("own fault"));
    }
}
