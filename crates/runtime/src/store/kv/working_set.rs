use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::page_table::WorkingSetId;
use crate::engine::EngineId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FireLeaseError {
    Released,
    Fenced,
}

impl std::fmt::Display for FireLeaseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FireLeaseError::Released => f.write_str("working set release already requested"),
            FireLeaseError::Fenced => f.write_str("working set is suspend-fenced"),
        }
    }
}

#[derive(Debug)]
struct KvLifecycle {
    released: AtomicBool,
    release_requested: AtomicBool,
    active_fire_leases: AtomicUsize,
    suspend_fence: AtomicBool,
    quiesced: tokio::sync::Notify,
    model: usize,
    engine: EngineId,
    id: WorkingSetId,
    pipeline_scope: Mutex<Option<crate::store::PipelineScope>>,
    /// Its owner's hold on the planner past its exit, given back once the
    /// pages are: the planner forgets a process only after its last set.
    departure: Mutex<Option<Arc<crate::planner::Departure>>>,
}

impl KvLifecycle {
    fn release(&self) {
        self.release_requested.store(true, Ordering::Release);
        self.maybe_release();
    }

    fn maybe_release(&self) {
        if !self.release_requested.load(Ordering::Acquire)
            || self.active_fire_leases.load(Ordering::Acquire) != 0
            || self.released.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let stores = crate::store::registry::get(self.model, self.engine);
        crate::store::registry::with_kv_lock(&stores.kv, "host-working-set", |kv| {
            // Every fire of the set has settled (its leases drop only once
            // the engine has run it), and a page another set still reads is
            // not freed with it: no fire in flight reads what this lets go,
            // so it waits on no epoch. Held behind the newest fire's, the
            // pages of each process that finished stood off the pool while
            // unrelated fires ran, and the prompt that took its place waited
            // that long to be seated (Qwen3-8B c256: 0.8 to 2 s, main 6 ms).
            let epoch = kv.retired_through();
            kv.release_working_set(self.id, epoch);
            kv.retire_idle();
        });
        stores.seats.lock().unwrap().release(self.id);
        let departure = self.departure.lock().unwrap().take();
        drop(departure);
        if let Some(planner) = crate::planner::planner_for(self.model, self.engine) {
            planner.pages_freed();
        }
    }

    fn acquire_fire_lease(this: &Arc<Self>) -> Result<KvFireLease, FireLeaseError> {
        this.count_lease()?;
        Ok(KvFireLease {
            lifecycle: Arc::clone(this),
            held: Arc::new(Mutex::new(LeaseHeld::Counted)),
        })
    }

    /// Counts a fire's lease, unless the set is fenced or let go.
    fn count_lease(&self) -> Result<(), FireLeaseError> {
        if self.release_requested.load(Ordering::Acquire) {
            return Err(FireLeaseError::Released);
        }
        self.active_fire_leases.fetch_add(1, Ordering::SeqCst);
        let refused = if self.release_requested.load(Ordering::Acquire) {
            Some(FireLeaseError::Released)
        } else if self.suspend_fence.load(Ordering::SeqCst) {
            Some(FireLeaseError::Fenced)
        } else {
            None
        };
        if let Some(refusal) = refused {
            self.uncount_lease();
            return Err(refusal);
        }
        Ok(())
    }

    fn uncount_lease(&self) {
        let previous = self.active_fire_leases.fetch_sub(1, Ordering::SeqCst);
        debug_assert!(previous > 0);
        if previous == 1 {
            self.maybe_release();
            self.quiesced.notify_waiters();
        }
    }
}

/// Whether a fire's lease is counted on its set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseHeld {
    Counted,
    /// Given back while its fire is held out of the engine
    /// ([`KvLeaseBack::give`]).
    Given,
    /// Its fire is done with it.
    Dropped,
}

pub struct KvFireLease {
    lifecycle: Arc<KvLifecycle>,
    held: Arc<Mutex<LeaseHeld>>,
}

impl KvFireLease {
    /// What gives this lease back while its fire is held out of the engine,
    /// and takes it again.
    #[must_use]
    pub fn back(&self) -> KvLeaseBack {
        KvLeaseBack {
            lifecycle: Arc::downgrade(&self.lifecycle),
            held: Arc::clone(&self.held),
        }
    }
}

impl Drop for KvFireLease {
    fn drop(&mut self) {
        let mut held = self.held.lock().unwrap();
        let counted = *held == LeaseHeld::Counted;
        *held = LeaseHeld::Dropped;
        drop(held);
        if counted {
            self.lifecycle.uncount_lease();
        }
    }
}

/// A fire's lease seen from where its fire is held: given back, its set
/// waits on it no more (an eviction's quiesce goes on); taken again, it
/// counts as before. Taken again only where a lease would be granted anew:
/// a set fenced for an eviction, or let go, refuses it.
#[derive(Clone)]
pub struct KvLeaseBack {
    lifecycle: Weak<KvLifecycle>,
    held: Arc<Mutex<LeaseHeld>>,
}

impl KvLeaseBack {
    /// Gives the lease back. Whether it was counted.
    pub fn give(&self) -> bool {
        let mut held = self.held.lock().unwrap();
        if *held != LeaseHeld::Counted {
            return false;
        }
        *held = LeaseHeld::Given;
        drop(held);
        if let Some(lifecycle) = self.lifecycle.upgrade() {
            lifecycle.uncount_lease();
        }
        true
    }

    /// Takes a lease given back again; one never given back, or done
    /// with, stands as it is.
    pub fn retake(&self) -> Result<(), FireLeaseError> {
        let mut held = self.held.lock().unwrap();
        if *held != LeaseHeld::Given {
            return Ok(());
        }
        let Some(lifecycle) = self.lifecycle.upgrade() else {
            return Err(FireLeaseError::Released);
        };
        lifecycle.count_lease()?;
        *held = LeaseHeld::Counted;
        Ok(())
    }
}

#[derive(Clone)]
pub struct KvSuspendHandle {
    lifecycle: Weak<KvLifecycle>,
}

impl KvSuspendHandle {
    #[cfg(test)]
    pub(crate) fn detached() -> Self {
        Self {
            lifecycle: Weak::new(),
        }
    }

    pub fn fence(&self) {
        if let Some(lifecycle) = self.lifecycle.upgrade() {
            lifecycle.suspend_fence.store(true, Ordering::SeqCst);
        }
    }

    pub fn unfence(&self) {
        if let Some(lifecycle) = self.lifecycle.upgrade() {
            lifecycle.suspend_fence.store(false, Ordering::SeqCst);
        }
    }

    pub fn active_leases(&self) -> usize {
        self.lifecycle.upgrade().map_or(0, |lifecycle| {
            lifecycle.active_fire_leases.load(Ordering::SeqCst)
        })
    }

    pub async fn quiesce(&self) {
        loop {
            let Some(lifecycle) = self.lifecycle.upgrade() else {
                return;
            };
            if lifecycle.active_fire_leases.load(Ordering::SeqCst) == 0 {
                return;
            }
            let notified = lifecycle.quiesced.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if lifecycle.active_fire_leases.load(Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    }
}

impl Drop for KvLifecycle {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Debug, Clone)]
pub struct KvWorkingSet {
    pub model: usize,
    pub engine: EngineId,
    pub id: WorkingSetId,
    pub page_size: u32,
    /// The adapter its passes compute with ([`artifact::adapters::served`]).
    pub adapter: Option<u32>,
    lifecycle: Arc<KvLifecycle>,
}

impl KvWorkingSet {
    pub fn new(model: usize, engine: EngineId, id: WorkingSetId, page_size: u32) -> Self {
        Self::new_with_scope(model, engine, id, page_size, None)
    }

    /// This set, its passes computed with `adapter`.
    #[must_use]
    pub fn adapted(self, adapter: Option<u32>) -> Self {
        KvWorkingSet { adapter, ..self }
    }

    fn new_with_scope(
        model: usize,
        engine: EngineId,
        id: WorkingSetId,
        page_size: u32,
        pipeline_scope: Option<crate::store::PipelineScope>,
    ) -> Self {
        KvWorkingSet {
            model,
            engine,
            id,
            page_size,
            adapter: None,
            lifecycle: Arc::new(KvLifecycle {
                released: AtomicBool::new(false),
                release_requested: AtomicBool::new(false),
                active_fire_leases: AtomicUsize::new(0),
                suspend_fence: AtomicBool::new(false),
                quiesced: tokio::sync::Notify::new(),
                model,
                engine,
                id,
                pipeline_scope: Mutex::new(pipeline_scope),
                departure: Mutex::new(None),
            }),
        }
    }

    pub fn forked(&self, id: WorkingSetId) -> Self {
        let scope = self.lifecycle.pipeline_scope.lock().unwrap().clone();
        KvWorkingSet {
            adapter: self.adapter,
            ..Self::new_with_scope(self.model, self.engine, id, self.page_size, scope)
        }
    }

    pub fn claim_pipeline_scope(
        &self,
        scope: &crate::store::PipelineScope,
    ) -> Result<(), crate::store::ScopeRefusal> {
        scope.claim(&self.lifecycle.pipeline_scope)
    }

    /// Why the pipeline this set last fired on failed, if it did.
    pub fn pipeline_failure(&self) -> Option<String> {
        let scope = self.lifecycle.pipeline_scope.lock().unwrap();
        scope
            .as_ref()
            .and_then(crate::store::PipelineScope::failure)
    }

    pub fn fire_lease(&self) -> Result<KvFireLease, FireLeaseError> {
        KvLifecycle::acquire_fire_lease(&self.lifecycle)
    }

    pub fn suspend_handle(&self) -> KvSuspendHandle {
        KvSuspendHandle {
            lifecycle: Arc::downgrade(&self.lifecycle),
        }
    }

    pub fn release(&self) {
        self.lifecycle.release();
    }

    /// This set leaves its owner alive: the owner's hold on the planner, and
    /// the seats that fed its fires, go back. A seat keeps nothing between
    /// fires, so the next fire takes any free one; none may be in flight.
    pub fn leave_owner(&self) {
        debug_assert_eq!(self.lifecycle.active_fire_leases.load(Ordering::Acquire), 0);
        drop(self.lifecycle.departure.lock().unwrap().take());
        let stores = crate::store::registry::get(self.model, self.engine);
        stores.seats.lock().unwrap().release(self.id);
    }

    /// Holds `departure` until this set is released: its owner's pages are
    /// not back before then. A set released already holds nothing.
    pub fn hold_departure(&self, departure: Arc<crate::planner::Departure>) {
        let mut held = self.lifecycle.departure.lock().unwrap();
        if !self.lifecycle.released.load(Ordering::Acquire) {
            *held = Some(departure);
        }
    }
}

#[cfg(test)]
mod pipeline_failure_tests {
    use super::*;
    use crate::store::PipelineScope;

    /// What a fire folds is frozen as the fire is prepared. A pipeline
    /// that failed left sets holding folds whose fires never ran: such a
    /// set, and a fork of it made before or after, joins no other
    /// pipeline, and is told why. A pipeline that ended well hands its
    /// sets on.
    #[test]
    fn a_set_whose_pipeline_failed_joins_no_other_nor_do_its_forks() {
        use crate::store::ScopeRefusal;
        let model = crate::store::registry::register_model(16, &[8], &[4]);
        let stores = crate::store::registry::get(model, 0);
        let fresh = || {
            crate::store::registry::with_kv_lock(&stores.kv, "test", |kv| kv.create_working_set())
        };
        for failed in [false, true] {
            let failure = crate::pipeline::fire::PipelineFailure::default();
            let scope = PipelineScope::failing_as(failure.clone(), || true);
            let ws = KvWorkingSet::new(model, 0, fresh(), 16);
            ws.claim_pipeline_scope(&scope).unwrap();
            let before = ws.forked(fresh());
            if failed {
                *failure.lock().unwrap() = Some("the fire failed".to_string());
            }
            // Its own pipeline keeps it, failed or not: that pipeline's
            // fires are refused by the failure itself.
            assert_eq!(ws.claim_pipeline_scope(&scope), Ok(()));
            scope.close();
            let after = ws.forked(fresh());
            for set in [&ws, &before, &after] {
                let next = PipelineScope::failing_as(Default::default(), || true);
                let joined = set.claim_pipeline_scope(&next);
                if failed {
                    let refused = ScopeRefusal::Failed {
                        owner: scope.id(),
                        reason: "the fire failed".to_string(),
                    };
                    assert!(
                        refused.to_string().contains("(the fire failed)"),
                        "{refused}"
                    );
                    assert_eq!(joined, Err(refused));
                } else {
                    assert_eq!(joined, Ok(()));
                }
            }
        }
    }
}
