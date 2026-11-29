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
struct VmState {
    /// Causally ordered, adjacently coalesced mutations waiting for flush.
    ops: Vec<ShardMutation>,
    /// Logical KV pages currently unpinned (`Droppable` or `Preserve`) in the shard's `VmPool`.
    idle_unpinned_kv: HashSet<u32>,
    last_applied_budget: Option<(Option<u64>, f32)>,
    eviction_handler: Option<VmEvictionHandler>,
    debt_handler: Option<VmDebtHandler>,
    alloc_ops: u64,
    unpin_ops: u64,
    pin_ops: u64,
    free_ops: u64,
    ensure_ops: u64,
    flushed_batches: u64,
}

/// Per-engine logical VM tracker bridging `KvStore`/`ShapePool`/`ResidencyPlanner`
/// with `Engine::vm_memory()`.
pub struct VmTracker {
    has_pending: AtomicBool,
    has_idle_unpinned: AtomicBool,
    max_fire_tokens: AtomicU32,
    target_capacity_pages: AtomicU32,
    pinned_pages: AtomicU32,
    unpin_preserve_ops: AtomicU64,
    budget_ops: AtomicU64,
    last_budget_gen: AtomicU64,
    state: Mutex<VmState>,
}

impl std::fmt::Debug for VmTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmTracker")
            .field(
                "target_capacity_pages",
                &self.target_capacity_pages.load(Ordering::Relaxed),
            )
            .field("pinned_pages", &self.pinned_pages.load(Ordering::Relaxed))
            .field(
                "max_fire_tokens",
                &self.max_fire_tokens.load(Ordering::Relaxed),
            )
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
            unpin_preserve_ops: AtomicU64::new(0),
            budget_ops: AtomicU64::new(0),
            last_budget_gen: AtomicU64::new(0),
            state: Mutex::new(VmState::default()),
        }
    }

    /// Number of `ShardMutation::UpdateBudget` transitions enacted from `policy::budgets`.
    #[must_use]
    pub fn budget_updates(&self) -> u64 {
        self.budget_ops.load(Ordering::Relaxed)
    }

    /// Registers a handler notified on every `EvictedDroppable` event (invalidates `KvStore` cache).
    pub fn set_eviction_handler(&self, handler: VmEvictionHandler) {
        self.state.lock().unwrap().eviction_handler = Some(handler);
    }

    /// Registers a handler notified when `pinned_pages > target_capacity_pages` (Worker PLEX preemption).
    pub fn set_debt_handler(&self, handler: VmDebtHandler) {
        self.state.lock().unwrap().debt_handler = Some(handler);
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

    fn remove_idle_kv(&self, s: &mut VmState, kind: PageKind, ids: &[u32]) {
        if kind == PageKind::Kv {
            for &id in ids {
                s.idle_unpinned_kv.remove(&id);
            }
            if s.idle_unpinned_kv.is_empty() {
                self.has_idle_unpinned.store(false, Ordering::Release);
            }
        }
    }

    pub fn note_alloc(&self, kind: VmKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        match kind {
            VmKind::Page(pk) => {
                self.remove_idle_kv(&mut s, pk, ids);
                match s.ops.last_mut() {
                    Some(ShardMutation::AllocPages { kind, pages }) if *kind == pk => {
                        pages.extend_from_slice(ids);
                    }
                    _ => s.ops.push(ShardMutation::AllocPages { kind: pk, pages: ids.to_vec() }),
                }
            }
            VmKind::Record => s.ops.extend(ids.iter().copied().map(ShardMutation::AllocRecord)),
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_free(&self, kind: VmKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        match kind {
            VmKind::Page(pk) => {
                self.remove_idle_kv(&mut s, pk, ids);
                match s.ops.last_mut() {
                    Some(ShardMutation::FreePages { kind, pages }) if *kind == pk => {
                        pages.extend_from_slice(ids);
                    }
                    _ => s.ops.push(ShardMutation::FreePages { kind: pk, pages: ids.to_vec() }),
                }
            }
            VmKind::Record => match s.ops.last_mut() {
                Some(ShardMutation::FreeRecords(recs)) => recs.extend_from_slice(ids),
                _ => s.ops.push(ShardMutation::FreeRecords(ids.to_vec())),
            },
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_unpin(&self, kind: PageKind, ids: &[u32], mode: UnpinMode) {
        if ids.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        let newly_unpinned: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| {
                kind != PageKind::Kv
                    || s.idle_unpinned_kv.insert(id)
                    || mode != UnpinMode::Droppable
            })
            .collect();
        if newly_unpinned.is_empty() {
            return;
        }
        if mode == UnpinMode::Preserve {
            self.unpin_preserve_ops
                .fetch_add(newly_unpinned.len() as u64, Ordering::Relaxed);
        }
        match s.ops.last_mut() {
            Some(ShardMutation::UnpinPages { kind: k, pages, mode: m })
                if *k == kind && *m == mode =>
            {
                pages.extend(newly_unpinned);
            }
            _ => s.ops.push(ShardMutation::UnpinPages { kind, pages: newly_unpinned, mode }),
        }
        if kind == PageKind::Kv {
            self.has_idle_unpinned.store(true, Ordering::Release);
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_unpin_records(&self, records: &[u32], mode: UnpinMode) {
        if records.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        match s.ops.last_mut() {
            Some(ShardMutation::UnpinRecords { records: r, mode: m }) if *m == mode => {
                r.extend_from_slice(records);
            }
            _ => s.ops.push(ShardMutation::UnpinRecords { records: records.to_vec(), mode }),
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_unpin_vm(&self, kind: VmKind, ids: &[u32], mode: UnpinMode) {
        match kind {
            VmKind::Page(pk) => self.note_unpin(pk, ids, mode),
            VmKind::Record => self.note_unpin_records(ids, mode),
        }
    }

    /// Cancels not-yet-flushed `AllocPages` / `AllocRecord` ops for temporary
    /// grant IDs (falling back to `note_free` if any were already flushed).
    pub fn cancel_pending_alloc(&self, kind: VmKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let remaining: Vec<u32> = {
            let mut s = self.state.lock().unwrap();
            let mut rem: HashSet<u32> = ids.iter().copied().collect();
            match kind {
                VmKind::Page(pk) => {
                    for op in s.ops.iter_mut().rev() {
                        if let ShardMutation::AllocPages { kind: k, pages } = op
                            && *k == pk
                        {
                            pages.retain(|id| !rem.remove(id));
                            if rem.is_empty() {
                                break;
                            }
                        }
                    }
                    s.ops.retain(|op| {
                        !matches!(op, ShardMutation::AllocPages { pages, .. } if pages.is_empty())
                    });
                }
                VmKind::Record => {
                    s.ops.retain(|op| match op {
                        ShardMutation::AllocRecord(id) => !rem.remove(id),
                        _ => true,
                    });
                }
            }
            if s.ops.is_empty() {
                self.has_pending.store(false, Ordering::Release);
            }
            rem.into_iter().collect()
        };
        if !remaining.is_empty() {
            self.note_free(kind, &remaining);
        }
    }

    /// Flushes prior pending ops and then applies explicit `PinPages` / `PinRecords`
    /// ops directly without leaving failed pins in the pending queue.
    pub fn apply_vm_pins(&self, engine: &mut dyn Engine, pin_ops: Vec<ShardMutation>) -> Result<()> {
        let _ = self.flush_pending_ops(engine)?;
        if pin_ops.is_empty() {
            return Ok(());
        }
        let Some(vm) = engine.vm_memory() else {
            return Ok(());
        };
        let n_pin: u64 = pin_ops
            .iter()
            .map(|op| match op {
                ShardMutation::PinPages { pages, .. } => pages.len() as u64,
                ShardMutation::PinRecords(records) => records.len() as u64,
                _ => 0,
            })
            .sum();
        let pinned_kv: Vec<u32> = pin_ops
            .iter()
            .filter_map(|op| match op {
                ShardMutation::PinPages {
                    kind: PageKind::Kv,
                    pages,
                } => Some(pages.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        vm.apply_vm_batch(pin_ops)?;
        {
            let mut s = self.state.lock().unwrap();
            s.pin_ops += n_pin;
            if !pinned_kv.is_empty() {
                self.remove_idle_kv(&mut s, PageKind::Kv, &pinned_kv);
            }
            tracing::debug!(
                target: "runtime::store::vm",
                pinned = n_pin,
                pin_pages = s.pin_ops,
                "vm_memory pin_vm applied"
            );
        }
        Ok(())
    }

    pub fn on_evicted(&self, kind: PageKind, pages: Vec<u32>) {
        if pages.is_empty() {
            return;
        }
        let handler = {
            let mut s = self.state.lock().unwrap();
            self.remove_idle_kv(&mut s, kind, &pages);
            s.eviction_handler.clone()
        };
        if let Some(cb) = handler {
            cb(kind, &pages);
        }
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
            let handler = self.state.lock().unwrap().debt_handler.clone();
            if let Some(cb) = handler {
                cb(debt, update);
            }
        }
    }

    /// Flushes all pending logical VM mutations in exact causal order and ensures
    /// every page referenced by `submission` is `Pinned` and every step fits
    /// `max_fire_tokens`, in a single coalesced `apply_vm_batch` round-trip.
    ///
    /// If `apply_vm_batch` fails (e.g. `Exhausted` on `PinPages`), all unsent
    /// queued ops, unpinned tracking state, and budget generation are restored
    /// cleanly so no allocation/unpin/free or budget transition is ever lost.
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

        let (
            queued_ops,
            re_pinned,
            prev_budget_gen,
            prev_applied_budget,
            budget_update,
        ) = {
            let mut s = self.state.lock().unwrap();
            self.has_pending.store(false, Ordering::Release);
            let ops = std::mem::take(&mut s.ops);
            let mut re_pin: Vec<u32> = Vec::new();

            // Detect prefix-cache hits or resumed preserved pages: any page in
            // `submission` currently in `idle_unpinned_kv` must be re-pinned ahead of `Fire`.
            if !s.idle_unpinned_kv.is_empty() {
                for step in &submission.steps {
                    for lane in &step.lanes {
                        for (_, pages) in &lane.tables {
                            for &page in pages {
                                if s.idle_unpinned_kv.remove(&page) {
                                    re_pin.push(page);
                                }
                            }
                        }
                        for &page in &lane.reserve {
                            if s.idle_unpinned_kv.remove(&page) {
                                re_pin.push(page);
                            }
                        }
                    }
                }
                if s.idle_unpinned_kv.is_empty() {
                    self.has_idle_unpinned.store(false, Ordering::Release);
                }
            }

            let prev_gen = self.last_budget_gen.load(Ordering::Acquire);
            let prev_applied = s.last_applied_budget;
            let mut budget_mut = None;
            if need_budget {
                let mut bgen = prev_gen;
                if let Some(eff) =
                    crate::policy::budgets::poll_change(&mut bgen, &mut s.last_applied_budget)
                {
                    budget_mut = Some(ShardMutation::UpdateBudget {
                        device_bytes: eff.device_bytes,
                        yield_ratio: eff.yield_ratio,
                    });
                }
                self.last_budget_gen.store(bgen, Ordering::Release);
            }
            (ops, re_pin, prev_gen, prev_applied, budget_mut)
        };

        let saved_ops = if !queued_ops.is_empty() {
            queued_ops.clone()
        } else {
            Vec::new()
        };
        let mut mutations = queued_ops;
        if !re_pinned.is_empty() {
            mutations.push(ShardMutation::PinPages {
                kind: PageKind::Kv,
                pages: re_pinned.clone(),
            });
        }
        if need_ensure {
            mutations.push(ShardMutation::EnsureFireTokens(max_step_rows));
        }
        let had_budget_update = budget_update.is_some();
        if let Some(bm) = budget_update {
            mutations.push(bm);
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
            // Roll back unsent ops, unpinned tracking, and budget state so retries
            // never lose earlier AllocPages/UnpinPages/FreePages or budget updates.
            let mut s = self.state.lock().unwrap();
            if !saved_ops.is_empty() {
                let mut restored = saved_ops;
                restored.append(&mut s.ops);
                s.ops = restored;
                self.has_pending.store(true, Ordering::Release);
            }
            if !re_pinned.is_empty() {
                for page in re_pinned {
                    s.idle_unpinned_kv.insert(page);
                }
                self.has_idle_unpinned.store(true, Ordering::Release);
            }
            if need_budget {
                s.last_applied_budget = prev_applied_budget;
                self.last_budget_gen
                    .store(prev_budget_gen, Ordering::Release);
            }
            return Err(err);
        }

        if need_ensure {
            self.max_fire_tokens
                .fetch_max(max_step_rows, Ordering::AcqRel);
        }
        if had_budget_update {
            self.budget_ops.fetch_add(1, Ordering::Relaxed);
        }
        let batch_n = {
            let mut s = self.state.lock().unwrap();
            s.alloc_ops += n_alloc;
            s.unpin_ops += n_unpin;
            s.pin_ops += n_pin;
            s.free_ops += n_free;
            if need_ensure {
                s.ensure_ops += 1;
            }
            s.flushed_batches += 1;
            let n = s.flushed_batches;
            if n == 1 || n.is_multiple_of(64) {
                tracing::info!(
                    target: "runtime::store::vm",
                    batches = n,
                    alloc_pages = s.alloc_ops,
                    unpin_pages = s.unpin_ops,
                    unpin_preserve = self.unpin_preserve_ops.load(Ordering::Relaxed),
                    pin_pages = s.pin_ops,
                    free_pages = s.free_ops,
                    ensure_calls = s.ensure_ops,
                    "vm_memory batch flush"
                );
            }
            n
        };
        let _ = batch_n;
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
            let mut s = self.state.lock().unwrap();
            self.has_pending.store(false, Ordering::Release);
            std::mem::take(&mut s.ops)
        };
        let count = ops.len();
        if count > 0 {
            let backup = ops.clone();
            if let Err(err) = vm.apply_vm_batch(ops) {
                let mut s = self.state.lock().unwrap();
                let mut restored = backup;
                restored.append(&mut s.ops);
                s.ops = restored;
                self.has_pending.store(true, Ordering::Release);
                return Err(err);
            }
            self.state.lock().unwrap().flushed_batches += 1;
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

pub fn apply_vm_pins(
    engine_idx: usize,
    engine: &mut dyn Engine,
    ops: Vec<ShardMutation>,
) -> Result<()> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(());
    };
    t.apply_vm_pins(engine, ops)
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
        fn clone_pages(&mut self, _: PageKind, _: &[(u32, u32)]) -> Result<()> {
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

        // Once capacity recovers, retrying `flush_before_fire` must re-issue BOTH the
        // original AllocPages/UnpinPages AND `PinPages(99)` (lossless rollback!).
        engine.reject_pin = false;
        tracker
            .flush_before_fire(&mut engine, &sub)
            .expect("retry after rollback succeeds");
        assert!(
            engine.seen.iter().any(|op| matches!(
                op,
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages
                } if pages == &[99]
            )),
            "failed flush_before_fire must restore queued AllocPages(99) on rollback, got {:?}",
            engine.seen
        );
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

        let _lock = budgets::TEST_LOCK.lock();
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
