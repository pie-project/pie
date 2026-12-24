//! What a fire held for room gives back while its process is away
//! ([`crate::planner::PoolPort::give_back_held`]), and takes again before it
//! goes: the leases its sets count, which an eviction's quiesce waits for,
//! and its touches of state slots and device folds, which keep a suspend
//! from moving its records. What it reserved stays its own: its pages keep
//! their ids, which a restore brings back, and its later fires are laid on
//! them.

use std::sync::{Arc, Mutex};

use crate::store::kv::working_set::{FireLeaseError, KvLeaseBack};
use crate::store::rs::{RsStore, RsWorkingSetId};

/// One fire's: built by its pipeline as it is submitted, kept with the
/// request.
pub(crate) struct FireGiveBack {
    inner: Mutex<Inner>,
}

struct Inner {
    given: bool,
    leases: Vec<KvLeaseBack>,
    rs: Option<Arc<Mutex<RsStore>>>,
    /// The seqs its recurrent-state writes were published under.
    seqs: Vec<u64>,
    /// Sets it folds by a count the device computes, marked once submitted.
    folds: Vec<RsWorkingSetId>,
}

impl FireGiveBack {
    pub(crate) fn new(
        leases: Vec<KvLeaseBack>,
        rs: Option<Arc<Mutex<RsStore>>>,
        seqs: Vec<u64>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                given: false,
                leases,
                rs,
                seqs,
                folds: Vec::new(),
            }),
        })
    }

    /// Its device folds were marked, after its submit: given back by then,
    /// they are parked at once.
    pub(crate) fn note_folds(&self, folds: Vec<RsWorkingSetId>) {
        let mut inner = self.inner.lock().unwrap();
        if inner.given
            && let Some(rs) = &inner.rs
        {
            rs.lock().unwrap().park_fire(&[], &folds);
        }
        inner.folds.extend(folds);
    }

    /// Gives its leases back and parks its touches: nothing on the card
    /// waits on it until [`Self::retake`].
    pub(crate) fn give(&self) {
        let mut inner = self.inner.lock().unwrap();
        if std::mem::replace(&mut inner.given, true) {
            return;
        }
        if let Some(rs) = &inner.rs {
            rs.lock().unwrap().park_fire(&inner.seqs, &inner.folds);
        }
        for lease in &inner.leases {
            lease.give();
        }
    }

    /// Takes its leases again, every one or none: refused while a set of
    /// its is fenced (its process evicting or away) or let go. Its touches
    /// count again with them.
    pub(crate) fn retake(&self) -> Result<(), FireLeaseError> {
        let mut inner = self.inner.lock().unwrap();
        if !inner.given {
            return Ok(());
        }
        for (at, lease) in inner.leases.iter().enumerate() {
            if let Err(error) = lease.retake() {
                for taken in &inner.leases[..at] {
                    taken.give();
                }
                return Err(error);
            }
        }
        if let Some(rs) = &inner.rs {
            rs.lock().unwrap().unpark_fire(&inner.seqs, &inner.folds);
        }
        inner.given = false;
        Ok(())
    }

    /// It fails unfired: its touches and folds count again, so that its
    /// settling lifts them as it would any fire's. Its leases go with it.
    pub(crate) fn unpark_to_fail(&self) {
        let mut inner = self.inner.lock().unwrap();
        if !std::mem::replace(&mut inner.given, false) {
            return;
        }
        if let Some(rs) = &inner.rs {
            rs.lock().unwrap().unpark_fire(&inner.seqs, &inner.folds);
        }
    }

    /// Whether it is given back.
    #[cfg(test)]
    pub(crate) fn given(&self) -> bool {
        self.inner.lock().unwrap().given
    }
}
