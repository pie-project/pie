//! Runtime-side logical VM `Pin`/`Unpin` tracker & active-pin debt bridge
//! (Phase 0b / Phase 2 Track D / Rev 7 §2.4).
//!
//! When an engine exposes [`engine::VmMemory`], `VmTracker` records logical page
//! and record allocations, lazy `Unpin(Droppable)` idle prefix transitions,
//! preemption `Unpin(Preserve)` transitions, on-demand `Pin` hits, and frees
//! from [`crate::store::chunks::ShapePool`] and [`crate::store::kv::KvStore`]
//! in **exact chronological order**, then flushes them in **one coalesced
//! `apply_vm_batch`** right before `Engine::submit`.
//!
//! - `ShardEvent::EvictedDroppable` invokes the registered eviction handler
//!   (`KvStore::on_vm_evicted_pages`) so stale prefix-cache entries are
//!   immediately invalidated and subsequent hits re-prefill cleanly.
//! - `ShardEvent::CapacityChanged` with `pinned_pages > target_capacity_pages`
//!   (active-pin debt) invokes the registered debt handler
//!   (`ResidencyPlanner::preempt_for_pin_debt`), selecting Worker PLEX victims
//!   and issuing `UnpinPages { mode: UnpinMode::Preserve }` / `UnpinRecords`.
//! - Steady-state decode steps with no page deltas take a single relaxed atomic
//!   check (~2 ns, zero mutex locks, zero RPCs).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use engine::wire::{PageKind, ShardMutation, UnpinMode};
use engine::{CapacityUpdate, Engine, FrameSubmission, Result};

/// Callback invoked whenever a shard autonomously drops `Unpinned(Droppable)` pages.
pub type VmEvictionHandler = Arc<dyn Fn(PageKind, &[u32]) + Send + Sync>;

/// Callback invoked whenever `pinned_pages > target_capacity_pages` (active-pin debt).
pub type VmDebtHandler = Arc<dyn Fn(u32, CapacityUpdate) + Send + Sync>;

/// Logical resource kind tracked by a [`crate::store::chunks::ShapePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmKind {
    Page(PageKind),
    Record,
}

#[derive(Default)]
struct VmDelta {
    /// Causally ordered, adjacently coalesced mutations waiting for flush.
    ops: Vec<ShardMutation>,
    /// Logical KV pages currently unpinned (`Droppable` or `Preserve`) in the shard's `VmPool`.
    idle_unpinned_kv: HashSet<u32>,
    /// Logical KV pages autonomously evicted by the shard (`EvictedDroppable`).
    evicted_kv: Vec<u32>,
}

impl std::fmt::Debug for VmDelta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmDelta")
            .field("ops", &self.ops.len())
            .field("idle_unpinned_kv", &self.idle_unpinned_kv.len())
            .field("evicted_kv", &self.evicted_kv.len())
            .finish()
    }
}

/// Per-engine logical VM tracker bridging `KvStore`/`ShapePool`/`ResidencyPlanner`
/// with `Engine::vm_memory()`.
pub struct VmTracker {
    has_pending: AtomicBool,
    has_idle_unpinned: AtomicBool,
    max_fire_tokens: AtomicU32,
    target_capacity_pages: AtomicU32,
    pinned_pages: AtomicU32,
    alloc_ops: AtomicU64,
    unpin_ops: AtomicU64,
    unpin_preserve_ops: AtomicU64,
    pin_ops: AtomicU64,
    free_ops: AtomicU64,
    ensure_ops: AtomicU64,
    budget_ops: AtomicU64,
    flushed_batches: AtomicU64,
    last_budget_gen: AtomicU64,
    last_applied_budget: Mutex<Option<(Option<u64>, f32)>>,
    delta: Mutex<VmDelta>,
    eviction_handler: Mutex<Option<VmEvictionHandler>>,
    debt_handler: Mutex<Option<VmDebtHandler>>,
}

impl std::fmt::Debug for VmTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmTracker")
            .field("target_capacity_pages", &self.target_capacity_pages.load(Ordering::Relaxed))
            .field("pinned_pages", &self.pinned_pages.load(Ordering::Relaxed))
            .field("max_fire_tokens", &self.max_fire_tokens.load(Ordering::Relaxed))
            .field("flushed_batches", &self.flushed_batches.load(Ordering::Relaxed))
            .finish()
    }
}

impl Default for VmTracker {
    fn default() -> Self {
        Self::new(u32::MAX)
    }
}

impl VmTracker {
    #[must_use]
    pub fn new(initial_max_fire_tokens: u32) -> Self {
        Self {
            has_pending: AtomicBool::new(false),
            has_idle_unpinned: AtomicBool::new(false),
            max_fire_tokens: AtomicU32::new(initial_max_fire_tokens.max(1)),
            target_capacity_pages: AtomicU32::new(0),
            pinned_pages: AtomicU32::new(0),
            alloc_ops: AtomicU64::new(0),
            unpin_ops: AtomicU64::new(0),
            unpin_preserve_ops: AtomicU64::new(0),
            pin_ops: AtomicU64::new(0),
            free_ops: AtomicU64::new(0),
            ensure_ops: AtomicU64::new(0),
            budget_ops: AtomicU64::new(0),
            flushed_batches: AtomicU64::new(0),
            last_budget_gen: AtomicU64::new(0),
            last_applied_budget: Mutex::new(None),
            delta: Mutex::new(VmDelta::default()),
            eviction_handler: Mutex::new(None),
            debt_handler: Mutex::new(None),
        }
    }

    /// Number of `ShardMutation::UpdateBudget` transitions enacted from `policy::budgets`.
    #[must_use]
    pub fn budget_updates(&self) -> u64 {
        self.budget_ops.load(Ordering::Relaxed)
    }

    /// Registers a handler notified on every `EvictedDroppable` event (invalidates `KvStore` cache).
    pub fn set_eviction_handler(&self, handler: VmEvictionHandler) {
        *self.eviction_handler.lock().unwrap() = Some(handler);
    }

    /// Registers a handler notified when `pinned_pages > target_capacity_pages` (Worker PLEX preemption).
    pub fn set_debt_handler(&self, handler: VmDebtHandler) {
        *self.debt_handler.lock().unwrap() = Some(handler);
    }

    /// Current active-pin debt (`pinned_pages.saturating_sub(target_capacity_pages)`).
    #[must_use]
    pub fn active_pin_debt(&self) -> u32 {
        let target = self.target_capacity_pages.load(Ordering::Acquire);
        if target == 0 {
            return 0;
        }
        self.pinned_pages
            .load(Ordering::Acquire)
            .saturating_sub(target)
    }

    /// Count of logical pages queued/flushed with `UnpinMode::Preserve`.
    #[must_use]
    pub fn unpin_preserve_count(&self) -> u64 {
        self.unpin_preserve_ops.load(Ordering::Relaxed)
    }

    pub fn note_alloc(&self, kind: VmKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut d = self.delta.lock().unwrap();
        match kind {
            VmKind::Page(pk) => {
                if pk == PageKind::Kv {
                    for &id in ids {
                        d.idle_unpinned_kv.remove(&id);
                    }
                    if d.idle_unpinned_kv.is_empty() {
                        self.has_idle_unpinned.store(false, Ordering::Release);
                    }
                }
                if let Some(ShardMutation::AllocPages {
                    kind: last_kind,
                    pages,
                }) = d.ops.last_mut()
                    && *last_kind == pk
                {
                    pages.extend_from_slice(ids);
                } else {
                    d.ops.push(ShardMutation::AllocPages {
                        kind: pk,
                        pages: ids.to_vec(),
                    });
                }
            }
            VmKind::Record => {
                for &id in ids {
                    d.ops.push(ShardMutation::AllocRecord(id));
                }
            }
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_free(&self, kind: VmKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut d = self.delta.lock().unwrap();
        match kind {
            VmKind::Page(pk) => {
                if pk == PageKind::Kv {
                    for &id in ids {
                        d.idle_unpinned_kv.remove(&id);
                    }
                    if d.idle_unpinned_kv.is_empty() {
                        self.has_idle_unpinned.store(false, Ordering::Release);
                    }
                }
                if let Some(ShardMutation::FreePages {
                    kind: last_kind,
                    pages,
                }) = d.ops.last_mut()
                    && *last_kind == pk
                {
                    pages.extend_from_slice(ids);
                } else {
                    d.ops.push(ShardMutation::FreePages {
                        kind: pk,
                        pages: ids.to_vec(),
                    });
                }
            }
            VmKind::Record => {
                if let Some(ShardMutation::FreeRecords(recs)) = d.ops.last_mut() {
                    recs.extend_from_slice(ids);
                } else {
                    d.ops.push(ShardMutation::FreeRecords(ids.to_vec()));
                }
            }
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_unpin(&self, kind: PageKind, ids: &[u32], mode: UnpinMode) {
        if ids.is_empty() {
            return;
        }
        let mut d = self.delta.lock().unwrap();
        let mut newly_unpinned = Vec::new();
        for &id in ids {
            if kind == PageKind::Kv {
                // `Preserve` must always emit even if previously tracked, so swap-out runs.
                let inserted = d.idle_unpinned_kv.insert(id);
                if !inserted && mode == UnpinMode::Droppable {
                    continue;
                }
            }
            newly_unpinned.push(id);
        }
        if !newly_unpinned.is_empty() {
            if mode == UnpinMode::Preserve {
                self.unpin_preserve_ops
                    .fetch_add(newly_unpinned.len() as u64, Ordering::Relaxed);
            }
            if let Some(ShardMutation::UnpinPages {
                kind: last_kind,
                pages,
                mode: last_mode,
            }) = d.ops.last_mut()
                && *last_kind == kind
                && *last_mode == mode
            {
                pages.extend(newly_unpinned);
            } else {
                d.ops.push(ShardMutation::UnpinPages {
                    kind,
                    pages: newly_unpinned,
                    mode,
                });
            }
            if kind == PageKind::Kv {
                self.has_idle_unpinned.store(true, Ordering::Release);
            }
            self.has_pending.store(true, Ordering::Release);
        }
    }

    pub fn note_unpin_records(&self, records: &[u32], mode: UnpinMode) {
        if records.is_empty() {
            return;
        }
        let mut d = self.delta.lock().unwrap();
        if let Some(ShardMutation::UnpinRecords {
            records: last_recs,
            mode: last_mode,
        }) = d.ops.last_mut()
            && *last_mode == mode
        {
            last_recs.extend_from_slice(records);
        } else {
            d.ops.push(ShardMutation::UnpinRecords {
                records: records.to_vec(),
                mode,
            });
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn on_evicted(&self, kind: PageKind, pages: Vec<u32>) {
        if pages.is_empty() {
            return;
        }
        if kind == PageKind::Kv {
            let mut d = self.delta.lock().unwrap();
            for &id in &pages {
                d.idle_unpinned_kv.remove(&id);
            }
            if d.idle_unpinned_kv.is_empty() {
                self.has_idle_unpinned.store(false, Ordering::Release);
            }
            d.evicted_kv.extend(pages.iter().copied());
        }
        let handler = self.eviction_handler.lock().unwrap().clone();
        if let Some(cb) = handler {
            cb(kind, &pages);
        }
    }

    pub fn drain_evicted_kv(&self) -> Vec<u32> {
        std::mem::take(&mut self.delta.lock().unwrap().evicted_kv)
    }

    pub fn on_capacity(&self, update: CapacityUpdate) {
        self.target_capacity_pages
            .store(update.target_capacity_pages, Ordering::Release);
        self.pinned_pages
            .store(update.pinned_pages, Ordering::Release);
        if update.max_fire_tokens > 0 {
            self.max_fire_tokens
                .store(update.max_fire_tokens, Ordering::Release);
        }
        let debt = if update.target_capacity_pages > 0 {
            update
                .pinned_pages
                .saturating_sub(update.target_capacity_pages)
        } else {
            0
        };
        if debt > 0 {
            let handler = self.debt_handler.lock().unwrap().clone();
            if let Some(cb) = handler {
                cb(debt, update);
            }
        }
    }

    #[must_use]
    pub fn counters(&self) -> (u64, u64, u64, u64, u64, u64) {
        (
            self.alloc_ops.load(Ordering::Relaxed),
            self.unpin_ops.load(Ordering::Relaxed),
            self.pin_ops.load(Ordering::Relaxed),
            self.free_ops.load(Ordering::Relaxed),
            self.ensure_ops.load(Ordering::Relaxed),
            self.flushed_batches.load(Ordering::Relaxed),
        )
    }

    /// Flushes all pending logical VM mutations in exact causal order and ensures
    /// every page referenced by `submission` is `Pinned` and every step fits
    /// `max_fire_tokens`, in a single coalesced `apply_vm_batch` round-trip.
    ///
    /// If `PinPages` fails (e.g. `Exhausted` after transactional rollback across
    /// a `ShardGroup`), unpinned tracking state is restored cleanly so no phantom
    /// pin leaks.
    pub fn flush_before_fire(
        &self,
        engine: &mut dyn Engine,
        submission: &FrameSubmission,
    ) -> Result<()> {
        let Some(vm) = engine.vm_memory() else {
            return Ok(());
        };

        let max_step_rows = submission
            .steps
            .iter()
            .map(engine::Step::rows)
            .max()
            .unwrap_or(0);
        let cur_max_tokens = self.max_fire_tokens.load(Ordering::Acquire);
        let need_ensure = max_step_rows > cur_max_tokens;
        let has_pending = self.has_pending.load(Ordering::Acquire);
        let has_idle = self.has_idle_unpinned.load(Ordering::Acquire);
        let need_budget =
            crate::policy::budgets::needs_poll(self.last_budget_gen.load(Ordering::Acquire));

        // Zero-cost steady-state decode fast path (no lock, no allocation, no RPC).
        if !has_pending && !has_idle && !need_ensure && !need_budget {
            return Ok(());
        }

        let (mut mutations, re_pinned) = {
            let mut d = self.delta.lock().unwrap();
            self.has_pending.store(false, Ordering::Release);
            let mut ops = std::mem::take(&mut d.ops);
            let mut re_pin: Vec<u32> = Vec::new();

            // Detect prefix-cache hits or resumed preserved pages: any page in
            // `submission` currently in `idle_unpinned_kv` must be re-pinned ahead of `Fire`.
            if !d.idle_unpinned_kv.is_empty() {
                for step in &submission.steps {
                    for lane in &step.lanes {
                        for (_, pages) in &lane.tables {
                            for &page in pages {
                                if d.idle_unpinned_kv.remove(&page) {
                                    re_pin.push(page);
                                }
                            }
                        }
                        for &page in &lane.reserve {
                            if d.idle_unpinned_kv.remove(&page) {
                                re_pin.push(page);
                            }
                        }
                    }
                }
                if d.idle_unpinned_kv.is_empty() {
                    self.has_idle_unpinned.store(false, Ordering::Release);
                }
                if !re_pin.is_empty() {
                    ops.push(ShardMutation::PinPages {
                        kind: PageKind::Kv,
                        pages: re_pin.clone(),
                    });
                }
            }
            (ops, re_pin)
        };

        if need_ensure {
            mutations.push(ShardMutation::EnsureFireTokens(max_step_rows));
            self.ensure_ops.fetch_add(1, Ordering::Relaxed);
        }

        if need_budget {
            let mut bgen = self.last_budget_gen.load(Ordering::Acquire);
            let mut applied = self.last_applied_budget.lock().unwrap();
            if let Some(eff) = crate::policy::budgets::poll_change(&mut bgen, &mut applied) {
                mutations.push(ShardMutation::UpdateBudget {
                    device_bytes: eff.device_bytes,
                    yield_ratio: eff.yield_ratio,
                });
                self.budget_ops.fetch_add(1, Ordering::Relaxed);
            }
            self.last_budget_gen.store(bgen, Ordering::Release);
        }

        if mutations.is_empty() {
            return Ok(());
        }

        let (mut n_alloc, mut n_unpin, mut n_pin, mut n_free) = (0u64, 0u64, 0u64, 0u64);
        for m in &mutations {
            match m {
                ShardMutation::AllocPages { pages, .. } => n_alloc += pages.len() as u64,
                ShardMutation::UnpinPages { pages, .. } => n_unpin += pages.len() as u64,
                ShardMutation::PinPages { pages, .. } => n_pin += pages.len() as u64,
                ShardMutation::FreePages { pages, .. } => n_free += pages.len() as u64,
                _ => {}
            }
        }

        if let Err(err) = vm.apply_vm_batch(mutations) {
            // Restore unpinned tracking on transactional Pin rollback so future
            // retries know those pages still require `PinPages`.
            if !re_pinned.is_empty() {
                let mut d = self.delta.lock().unwrap();
                for page in re_pinned {
                    d.idle_unpinned_kv.insert(page);
                }
                self.has_idle_unpinned.store(true, Ordering::Release);
            }
            return Err(err);
        }

        if need_ensure {
            self.max_fire_tokens
                .fetch_max(max_step_rows, Ordering::AcqRel);
        }
        if n_alloc > 0 {
            self.alloc_ops.fetch_add(n_alloc, Ordering::Relaxed);
        }
        if n_unpin > 0 {
            self.unpin_ops.fetch_add(n_unpin, Ordering::Relaxed);
        }
        if n_pin > 0 {
            self.pin_ops.fetch_add(n_pin, Ordering::Relaxed);
        }
        if n_free > 0 {
            self.free_ops.fetch_add(n_free, Ordering::Relaxed);
        }
        let batch_n = self.flushed_batches.fetch_add(1, Ordering::Relaxed) + 1;
        if batch_n == 1 || batch_n.is_multiple_of(64) {
            tracing::info!(
                target: "runtime::store::vm",
                batches = batch_n,
                alloc_pages = self.alloc_ops.load(Ordering::Relaxed),
                unpin_pages = self.unpin_ops.load(Ordering::Relaxed),
                unpin_preserve = self.unpin_preserve_ops.load(Ordering::Relaxed),
                pin_pages = self.pin_ops.load(Ordering::Relaxed),
                free_pages = self.free_ops.load(Ordering::Relaxed),
                ensure_calls = self.ensure_ops.load(Ordering::Relaxed),
                "vm_memory batch flush"
            );
        }
        Ok(())
    }

    /// Flushes any queued mutations immediately (without a `FrameSubmission`), e.g.
    /// after active-pin debt preemption enqueues `UnpinPages { mode: Preserve }`.
    pub fn flush_pending_ops(&self, engine: &mut dyn Engine) -> Result<usize> {
        let Some(vm) = engine.vm_memory() else {
            return Ok(0);
        };
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(0);
        }
        let ops = {
            let mut d = self.delta.lock().unwrap();
            self.has_pending.store(false, Ordering::Release);
            std::mem::take(&mut d.ops)
        };
        let count = ops.len();
        if count > 0 {
            vm.apply_vm_batch(ops)?;
            self.flushed_batches.fetch_add(1, Ordering::Relaxed);
        }
        Ok(count)
    }
}

fn trackers() -> &'static RwLock<HashMap<usize, Arc<VmTracker>>> {
    static TRACKERS: OnceLock<RwLock<HashMap<usize, Arc<VmTracker>>>> = OnceLock::new();
    TRACKERS.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn register_tracker(engine_idx: usize, tracker: Arc<VmTracker>) {
    trackers().write().unwrap().insert(engine_idx, tracker);
}

#[must_use]
pub fn tracker(engine_idx: usize) -> Option<Arc<VmTracker>> {
    trackers().read().unwrap().get(&engine_idx).cloned()
}

pub fn flush_before_fire(
    engine_idx: usize,
    engine: &mut dyn Engine,
    submission: &FrameSubmission,
) -> Result<()> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(());
    };
    t.flush_before_fire(engine, submission)
}

pub fn flush_pending_ops(engine_idx: usize, engine: &mut dyn Engine) -> Result<usize> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(0);
    };
    t.flush_pending_ops(engine)
}

pub(crate) fn reset() {
    trackers().write().unwrap().clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::kv::KvStore;
    use crate::store::kv::write::PageCommit;
    use engine::fire::{FrameSubmission, FrameTicket, Lane, Step};
    use engine::load::{LoadRequest, Loaded};
    use engine::{Engine, Error, VmMemory};

    struct RejectPinEngine {
        reject_pin: bool,
        seen: Vec<ShardMutation>,
    }

    impl Engine for RejectPinEngine {
        fn committed_covers(&self) -> &'static [&'static str] {
            &[]
        }
        fn measured_at_load(&self) -> Vec<String> {
            Vec::new()
        }
        fn skips_measuring(&self) -> bool {
            true
        }
        fn kind(&self) -> &'static str {
            "mock-vm"
        }
        fn load(&mut self, _req: LoadRequest) -> Result<Loaded> {
            Err(Error::unsupported("mock-vm", "load"))
        }
        fn submit(&mut self, _frame: &FrameSubmission) -> Result<FrameTicket> {
            Ok(FrameTicket {
                id: engine::fire::FrameId(1),
                steps: Vec::new(),
                refused: Vec::new(),
            })
        }
        fn settle_frame(&mut self, _ticket: &mut FrameTicket) -> Result<()> {
            Ok(())
        }
        fn vm_memory(&mut self) -> Option<&mut dyn VmMemory> {
            Some(self)
        }
    }

    impl VmMemory for RejectPinEngine {
        fn alloc_pages(&mut self, _: PageKind, _: &[u32]) -> Result<()> {
            Ok(())
        }
        fn unpin_pages(&mut self, _: PageKind, _: &[u32], _: UnpinMode) -> Result<()> {
            Ok(())
        }
        fn pin_pages(&mut self, _: PageKind, _: &[u32]) -> Result<()> {
            Ok(())
        }
        fn free_pages(&mut self, _: PageKind, _: &[u32]) -> Result<()> {
            Ok(())
        }
        fn alloc_record(&mut self, _: u32) -> Result<()> {
            Ok(())
        }
        fn fork_record(&mut self, _: u32, _: u32) -> Result<()> {
            Ok(())
        }
        fn unpin_records(&mut self, _: &[u32], _: UnpinMode) -> Result<()> {
            Ok(())
        }
        fn pin_records(&mut self, _: &[u32]) -> Result<()> {
            Ok(())
        }
        fn free_records(&mut self, _: &[u32]) -> Result<()> {
            Ok(())
        }
        fn ensure_fire_tokens(&mut self, n: u32) -> Result<u32> {
            Ok(n)
        }
        fn update_budget(&mut self, _: Option<u64>, _: f32) -> Result<()> {
            Ok(())
        }
        fn apply_vm_batch(&mut self, ops: Vec<ShardMutation>) -> Result<()> {
            for op in &ops {
                if self.reject_pin && matches!(op, ShardMutation::PinPages { .. }) {
                    return Err(Error::Exhausted {
                        resource: "kv_pages",
                        wanted: 1,
                        available: 0,
                    });
                }
            }
            self.seen.extend(ops);
            Ok(())
        }
        fn on_evicted(&mut self, _sink: engine::EvictionSink) {}
        fn on_capacity(&mut self, _sink: engine::CapacitySink) {}
    }

    #[test]
    fn evicted_droppable_invalidates_kv_store_prefix_cache_and_pin_failure_restores_state() {
        let kv = Arc::new(Mutex::new(KvStore::new(16, [7u8; 32])));
        let tracker = Arc::new(VmTracker::new(64));

        // Wire `VmTracker` eviction handler directly to `KvStore::on_vm_evicted_pages`
        // (same wiring as `runtime::bootstrap`).
        let kv_cb = Arc::clone(&kv);
        tracker.set_eviction_handler(Arc::new(move |kind, pages| {
            if kind == PageKind::Kv {
                kv_cb.lock().unwrap().on_vm_evicted_pages(pages);
            }
        }));

        // Populate and seal a shared working set, then release it into the idle prefix cache.
        let (page_id, page_keys) = {
            let mut store = kv.lock().unwrap();
            let ws = store.create_shared_working_set();
            store.reserve(ws, 1).expect("reserve 1 page");
            let need = store.write_demand(ws, &[0]).expect("write demand");
            let mut granted = store.reserve_device_pages(need).expect("reserve device page");
            let prepared = store
                .prepare_write_reserved(ws, &[0], &mut granted)
                .expect("prepare write");
            let pid = prepared.targets()[0].dst();
            let seq = store
                .publish_prepared(
                    prepared,
                    &[PageCommit {
                        token_hashes: Vec::new(),
                        page_hash: None,
                    }],
                )
                .expect("publish prepared");
            store.settle(seq);
            let tokens: Vec<u32> = (100..116).collect();
            let slots = store
                .slot_hashes(ws, 0, &tokens, 16)
                .expect("slot_hashes")
                .expect("slots");
            let keys = store
                .page_keys(ws, 0, &slots, 16)
                .expect("page_keys")
                .expect("keys");
            store.seal_rows(ws, 0, &slots, 16).expect("seal_rows");
            store.keep_checkpoint(ws, 1, None);
            store.release_working_set(ws, 1);
            store.retire_idle();
            assert_eq!(
                store.cached_run(&keys).len(),
                1,
                "sealed prefix must be cached before EvictedDroppable"
            );
            (pid.0, keys)
        };

        // Track page in `VmTracker`, unpin as Droppable, then simulate `EvictedDroppable`.
        tracker.note_alloc(VmKind::Page(PageKind::Kv), &[page_id]);
        tracker.note_unpin(PageKind::Kv, &[page_id], UnpinMode::Droppable);
        tracker.on_evicted(PageKind::Kv, vec![page_id]);

        // Verify `KvStore::on_vm_evicted_pages` invalidated the stale prefix entry!
        assert!(
            kv.lock().unwrap().cached_run(&page_keys).is_empty(),
            "EvictedDroppable must invalidate cached prefix entry in KvStore"
        );

        // Verify transactional `PinPages` failure restores `idle_unpinned_kv` cleanly so a
        // subsequent retry still issues `PinPages` instead of silently dropping it.
        tracker.note_alloc(VmKind::Page(PageKind::Kv), &[99]);
        tracker.note_unpin(PageKind::Kv, &[99], UnpinMode::Preserve);
        let mut engine = RejectPinEngine {
            reject_pin: true,
            seen: Vec::new(),
        };
        let mut lane = Lane::default();
        lane.tables.push((::engine::chunk::ShapeId(0), vec![99]));
        let sub = FrameSubmission {
            steps: vec![Step {
                lanes: vec![lane],
                ..Step::default()
            }],
        };
        let err = tracker
            .flush_before_fire(&mut engine, &sub)
            .expect_err("mock engine must reject PinPages");
        assert!(matches!(err, Error::Exhausted { .. }));

        // Once capacity recovers, retrying `flush_before_fire` must re-issue `PinPages(99)`.
        engine.reject_pin = false;
        tracker
            .flush_before_fire(&mut engine, &sub)
            .expect("retry after rollback succeeds");
        assert!(
            engine.seen.iter().any(|op| matches!(
                op,
                ShardMutation::PinPages {
                    kind: PageKind::Kv,
                    pages
                } if pages == &[99]
            )),
            "failed PinPages must restore unpinned state so retry re-emits PinPages(99)"
        );
    }

    #[test]
    fn vm_tracker_enacts_policy_budget_lease_and_fail_closed_reversion() {
        use crate::policy::budgets;
        use std::time::Duration;

        budgets::withdraw();
        budgets::set_worker_tag("rt:test-vm-budget".to_string());
        budgets::set_static_floor(Some(16 * 1024 * 1024), 0.25);

        let tracker = VmTracker::new(64);
        let mut engine = RejectPinEngine {
            reject_pin: false,
            seen: Vec::new(),
        };
        let empty = FrameSubmission { steps: Vec::new() };

        // 1. Grant a short-lived PLEX budget lease for this worker -> flush_before_fire emits UpdateBudget.
        budgets::install(
            999,
            vec![(
                budgets::BudgetTarget {
                    worker: "rt:test-vm-budget".to_string(),
                    scope: budgets::BudgetScope::All,
                },
                budgets::BudgetDirective {
                    device_bytes: Some(8 * 1024 * 1024),
                    yield_ratio: 0.75,
                    lease_ms: 40,
                },
            )],
            None,
        );

        tracker
            .flush_before_fire(&mut engine, &empty)
            .expect("flush active lease");
        assert!(
            engine.seen.iter().any(|op| matches!(
                op,
                ShardMutation::UpdateBudget {
                    device_bytes: Some(bytes),
                    yield_ratio,
                } if *bytes == 8 * 1024 * 1024 && (*yield_ratio - 0.75).abs() < 1e-6
            )),
            "expected UpdateBudget(8 MiB, 0.75) from active lease, got {:?}",
            engine.seen
        );
        let after_lease = tracker.budget_updates();
        assert!(after_lease >= 1);

        // 2. Repeated flush with unchanged lease is a zero-op (no duplicate UpdateBudget).
        engine.seen.clear();
        tracker
            .flush_before_fire(&mut engine, &empty)
            .expect("steady-state flush");
        assert!(
            engine.seen.is_empty(),
            "unchanged lease must not re-emit UpdateBudget, got {:?}",
            engine.seen
        );

        // 3. After TTL expiry, flush_before_fire fails closed and reverts to static floor (16 MiB, 0.25).
        std::thread::sleep(Duration::from_millis(60));
        tracker
            .flush_before_fire(&mut engine, &empty)
            .expect("flush expired lease");
        assert!(
            engine.seen.iter().any(|op| matches!(
                op,
                ShardMutation::UpdateBudget {
                    device_bytes: Some(bytes),
                    yield_ratio,
                } if *bytes == 16 * 1024 * 1024 && (*yield_ratio - 0.25).abs() < 1e-6
            )),
            "expired lease must fail closed to static floor (16 MiB, 0.25), got {:?}",
            engine.seen
        );
        assert_eq!(tracker.budget_updates(), after_lease + 1);

        budgets::withdraw();
    }
}
