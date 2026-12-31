//! What a fire held for room gives back while its process is away
//! ([`crate::planner::PoolPort::give_back_held`]), and takes again before it
//! goes: the leases its sets count, which an eviction's quiesce waits for,
//! its touches of state slots and device folds, which keep a suspend
//! from moving its records, and its place in the order in which what is let
//! go comes free, or its process would wait for pages that wait for it. What
//! it reserved stays its own: its pages keep
//! their ids, which a restore brings back, and its later fires are laid on
//! them.

use std::sync::{Arc, Mutex};

use crate::store::kv::page_table::PhysicalKvPageId;
use crate::store::kv::working_set::{FireLeaseError, KvLeaseBack};
use crate::store::rs::{RsStore, RsWorkingSetId};

/// One fire's: built by its pipeline as it is submitted, kept with the
/// request.
pub(crate) struct FireGiveBack {
    inner: Mutex<Inner>,
}

/// The epochs a fire holds open in its engine's kv store.
pub(crate) struct KvEpochs {
    pub(crate) model: usize,
    pub(crate) engine: usize,
    pub(crate) seqs: Vec<u64>,
}

struct Inner {
    given: bool,
    leases: Vec<KvLeaseBack>,
    kv: Option<KvEpochs>,
    rs: Option<Arc<Mutex<RsStore>>>,
    /// The seqs its recurrent-state writes were published under.
    seqs: Vec<u64>,
    /// Sets it folds by a count the device computes, marked once submitted.
    folds: Vec<RsWorkingSetId>,
}

impl KvEpochs {
    fn with_store<T>(&self, of: impl FnOnce(&mut crate::store::kv::KvStore) -> T) -> T {
        let stores = crate::store::registry::get(self.model, self.engine);
        crate::store::registry::with_kv_lock(&stores.kv, "fire-given-back", of)
    }
}

impl FireGiveBack {
    pub(crate) fn new(
        leases: Vec<KvLeaseBack>,
        kv: Option<KvEpochs>,
        rs: Option<Arc<Mutex<RsStore>>>,
        seqs: Vec<u64>,
    ) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner {
                given: false,
                leases,
                kv,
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

    /// Gives its leases back and parks its touches and its epochs, `fire`
    /// its request: nothing waits on it until [`Self::retake`].
    pub(crate) fn give(&self, fire: &crate::engine::FireRequest) {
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
        let Some(kv) = &inner.kv else {
            return;
        };
        let (model, engine) = (kv.model, kv.engine);
        let freed = kv.with_store(|store| {
            let sets = fire.lanes.iter().filter_map(|lane| lane.ws);
            let pages = fire.lanes.iter().flat_map(|lane| &lane.pages);
            store.park_fire(&kv.seqs, sets, pages.map(|&page| PhysicalKvPageId(page)))
        });
        drop(inner);
        if freed && let Some(planner) = crate::planner::planner_for(model, engine) {
            crate::pipeline::fire::settled_off_lane(move || planner.pages_freed());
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
        if let Some(kv) = &inner.kv {
            kv.with_store(|store| store.unpark_fire(&kv.seqs));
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
