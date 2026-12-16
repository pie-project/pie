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
use engine::{CapacityUpdate, FrameSubmission, Result};
use shard::group::ShardGroup;

/// Callback invoked whenever a shard autonomously drops `Unpinned(Droppable)` pages.
pub type VmEvictionHandler = Arc<dyn Fn(PageKind, &[u32]) + Send + Sync>;

/// Callback invoked whenever `pinned_pages > target_capacity_pages` (active-pin debt).
pub type VmDebtHandler = Arc<dyn Fn(u32, CapacityUpdate) + Send + Sync>;

/// Callback invoked whenever the shard's stated `target_capacity_pages`
/// moves: the room the shared pool leaves under it moved with it
/// ([`crate::store::slots::SlotPool::budget_moved`]).
pub type VmCapacityListener = Arc<dyn Fn(CapacityUpdate) + Send + Sync>;

/// Compact dense bitset for logical KV page IDs (`O(1)` lookup/insert/remove,
/// zero per-element hashing or allocation).
#[derive(Default)]
struct IdleBitSet {
    words: Vec<u64>,
    len: usize,
}

impl IdleBitSet {
    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let idx = (id as usize) >> 6;
        let mask = 1u64 << (id & 63);
        if idx >= self.words.len() {
            self.words.resize(idx + 1, 0);
        }
        let w = &mut self.words[idx];
        if (*w & mask) != 0 {
            return false;
        }
        *w |= mask;
        self.len += 1;
        true
    }

    #[inline]
    fn remove(&mut self, id: u32) -> bool {
        let idx = (id as usize) >> 6;
        if idx >= self.words.len() {
            return false;
        }
        let mask = 1u64 << (id & 63);
        let w = &mut self.words[idx];
        if (*w & mask) == 0 {
            return false;
        }
        *w &= !mask;
        self.len -= 1;
        true
    }

    #[inline]
    fn contains(&self, id: u32) -> bool {
        let idx = (id as usize) >> 6;
        idx < self.words.len() && (self.words[idx] & (1u64 << (id & 63))) != 0
    }
}

#[derive(Default)]
struct VmState {
    /// Causally ordered, adjacently coalesced mutations waiting for flush.
    ops: Vec<ShardMutation>,
    /// Logical pages/records currently unpinned (`Droppable` or `Preserve`) in the shard's `VmPool`.
    idle_unpinned_kv: IdleBitSet,
    idle_unpinned_record: IdleBitSet,
    idle_unpinned_rsbuf: IdleBitSet,
    idle_unpinned_wbuf: IdleBitSet,
    last_applied_budget: Option<(Option<u64>, f32)>,
    eviction_handler: Option<VmEvictionHandler>,
    debt_handler: Option<VmDebtHandler>,
    capacity_listeners: Vec<VmCapacityListener>,
    alloc_ops: u64,
    unpin_ops: u64,
    pin_ops: u64,
    free_ops: u64,
    ensure_ops: u64,
    flushed_batches: u64,
}

impl VmState {
    #[inline]
    fn idle_set_mut(&mut self, kind: PageKind) -> &mut IdleBitSet {
        match kind {
            PageKind::Kv => &mut self.idle_unpinned_kv,
            PageKind::Record => &mut self.idle_unpinned_record,
            PageKind::RsBuffer => &mut self.idle_unpinned_rsbuf,
            PageKind::WindowBuffer => &mut self.idle_unpinned_wbuf,
        }
    }
}

/// Cancels unflushed `AllocPages`/`UnpinPages`/`PinPages` ops for any `(kind, id)`
/// that is subsequently freed by a `FreePages(kind, id)` in `ops` (unless used as a
/// `ClonePages` source before the free). Keeps the trailing `FreePages` intact so
/// any partial allocation that already landed on the shard is still freed safely.
fn cancel_freed_allocs(ops: &mut Vec<ShardMutation>) {
    if ops.len() < 2 {
        return;
    }
    let mut freed_after: HashSet<(PageKind, u32)> = HashSet::new();
    for op in ops.iter_mut().rev() {
        match op {
            ShardMutation::FreePages { kind, pages } => {
                for &id in pages.iter() {
                    freed_after.insert((*kind, id));
                }
            }
            ShardMutation::AllocPages { kind, pages } => {
                pages.retain(|&id| !freed_after.contains(&(*kind, id)));
            }
            ShardMutation::UnpinPages { kind, pages, .. } => {
                pages.retain(|&id| !freed_after.contains(&(*kind, id)));
            }
            ShardMutation::PinPages { kind, pages } => {
                pages.retain(|&id| !freed_after.contains(&(*kind, id)));
            }
            ShardMutation::ClonePages { kind, pairs } => {
                for &(src, dst) in pairs.iter() {
                    freed_after.remove(&(*kind, src));
                    freed_after.remove(&(*kind, dst));
                }
            }
            _ => {}
        }
    }
    ops.retain(|op| {
        !matches!(
            op,
            ShardMutation::AllocPages { pages, .. }
                | ShardMutation::UnpinPages { pages, .. }
                | ShardMutation::PinPages { pages, .. }
                | ShardMutation::FreePages { pages, .. }
                if pages.is_empty()
        )
    });
}

/// Splits out `FreePages` and `UnpinPages` for `(kind, id)` entries that do NOT
/// depend on an earlier `AllocPages`/`ClonePages`/`PinPages` in `ops`, returning
/// `(reclaim_ops, remaining_ops)`. Reclaim ops are guaranteed never to exhaust
/// device capacity and can safely run ahead of allocations.
fn split_independent_reclaim(ops: Vec<ShardMutation>) -> (Vec<ShardMutation>, Vec<ShardMutation>) {
    let mut created_or_pinned: HashSet<(PageKind, u32)> = HashSet::new();
    let mut reclaim = Vec::new();
    let mut rest = Vec::new();
    for op in ops {
        match op {
            ShardMutation::FreePages { kind, pages } => {
                let (dep, indep): (Vec<u32>, Vec<u32>) = pages
                    .into_iter()
                    .partition(|&id| created_or_pinned.contains(&(kind, id)));
                if !indep.is_empty() {
                    reclaim.push(ShardMutation::FreePages { kind, pages: indep });
                }
                if !dep.is_empty() {
                    rest.push(ShardMutation::FreePages { kind, pages: dep });
                }
            }
            ShardMutation::UnpinPages { kind, pages, mode } => {
                let (dep, indep): (Vec<u32>, Vec<u32>) = pages
                    .into_iter()
                    .partition(|&id| created_or_pinned.contains(&(kind, id)));
                if !indep.is_empty() {
                    reclaim.push(ShardMutation::UnpinPages {
                        kind,
                        pages: indep,
                        mode,
                    });
                }
                if !dep.is_empty() {
                    rest.push(ShardMutation::UnpinPages {
                        kind,
                        pages: dep,
                        mode,
                    });
                }
            }
            ShardMutation::AllocPages { kind, ref pages }
            | ShardMutation::PinPages { kind, ref pages } => {
                for &id in pages {
                    created_or_pinned.insert((kind, id));
                }
                rest.push(op);
            }
            ShardMutation::ClonePages { kind, ref pairs } => {
                for &(src, dst) in pairs {
                    created_or_pinned.insert((kind, src));
                    created_or_pinned.insert((kind, dst));
                }
                rest.push(op);
            }
            other => rest.push(other),
        }
    }
    (reclaim, rest)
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
    /// Shared by every take of pages ([`take_pages`]), held alone across
    /// a guest take ([`guest_take`]): see there.
    take_gate: RwLock<()>,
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
            take_gate: RwLock::new(()),
        }
    }

    /// Held from a pool's check of the target to its [`Self::note_alloc`]:
    /// no guest take runs between them ([`guest_take`]).
    pub fn kv_take(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.take_gate.read().unwrap()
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

    /// Adds a listener told each time the stated target moves (a shared
    /// pool bound by it: its room moved, [`crate::store::slots::SlotPool::budget_moved`]).
    pub fn add_capacity_listener(&self, listener: VmCapacityListener) {
        self.state.lock().unwrap().capacity_listeners.push(listener);
    }

    /// The kv pages the shard last stated it can hand out (`0`: none stated).
    #[must_use]
    pub fn target_capacity_pages(&self) -> u32 {
        self.target_capacity_pages.load(Ordering::Acquire)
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

    fn remove_idle(&self, s: &mut VmState, kind: PageKind, ids: &[u32]) {
        let set = s.idle_set_mut(kind);
        for &id in ids {
            set.remove(id);
        }
        if kind == PageKind::Kv && s.idle_unpinned_kv.is_empty() {
            self.has_idle_unpinned.store(false, Ordering::Release);
        }
    }

    pub fn note_alloc(&self, kind: PageKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        self.remove_idle(&mut s, kind, ids);
        match s.ops.last_mut() {
            Some(ShardMutation::AllocPages { kind: k, pages }) if *k == kind => {
                pages.extend_from_slice(ids);
            }
            _ => s.ops.push(ShardMutation::AllocPages {
                kind,
                pages: ids.to_vec(),
            }),
        }
        self.has_pending.store(true, Ordering::Release);
    }

    pub fn note_free(&self, kind: PageKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        crate::scheduler::worker::room_freed();
        let mut s = self.state.lock().unwrap();
        self.remove_idle(&mut s, kind, ids);
        match s.ops.last_mut() {
            Some(ShardMutation::FreePages { kind: k, pages }) if *k == kind => {
                pages.extend_from_slice(ids);
            }
            _ => s.ops.push(ShardMutation::FreePages {
                kind,
                pages: ids.to_vec(),
            }),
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
            .filter(|&id| s.idle_set_mut(kind).insert(id) || mode != UnpinMode::Droppable)
            .collect();
        if newly_unpinned.is_empty() {
            return;
        }
        if mode == UnpinMode::Preserve {
            self.unpin_preserve_ops
                .fetch_add(newly_unpinned.len() as u64, Ordering::Relaxed);
        }
        match s.ops.last_mut() {
            Some(ShardMutation::UnpinPages {
                kind: k,
                pages,
                mode: m,
            }) if *k == kind && *m == mode => {
                pages.extend(newly_unpinned);
            }
            _ => s.ops.push(ShardMutation::UnpinPages {
                kind,
                pages: newly_unpinned,
                mode,
            }),
        }
        if kind == PageKind::Kv {
            self.has_idle_unpinned.store(true, Ordering::Release);
        }
        self.has_pending.store(true, Ordering::Release);
    }

    /// Re-pins idle droppable logical IDs when adopting a cached checkpoint:
    /// - If an ID's `UnpinPages(Droppable)` has not yet been flushed to the shard,
    ///   cancels it in place and clears it from `idle_set` (zero shard RPC).
    /// - If an ID's unpin was ALREADY flushed to the shard, returns `PinPages` ops
    ///   that the caller MUST apply synchronously via `pin_vm` before exposing the
    ///   adopted checkpoint (preventing any race where a shard eviction drops the
    ///   record before an asynchronous queued pin lands).
    pub fn try_repin_local_or_build_ops(&self, kind: PageKind, ids: &[u32]) -> Vec<ShardMutation> {
        if ids.is_empty() {
            return Vec::new();
        }
        let mut s = self.state.lock().unwrap();
        let mut unpinned_ids: Vec<u32> = Vec::new();
        {
            let set = s.idle_set_mut(kind);
            for &id in ids {
                if set.contains(id) {
                    unpinned_ids.push(id);
                }
            }
        }
        if unpinned_ids.is_empty() {
            return Vec::new();
        }
        let mut cancelable = IdleBitSet::default();
        for &id in &unpinned_ids {
            cancelable.insert(id);
        }
        let mut cancelled = IdleBitSet::default();
        for op in s.ops.iter_mut().rev() {
            if cancelable.is_empty() {
                break;
            }
            match op {
                ShardMutation::UnpinPages {
                    kind: k,
                    pages,
                    mode: UnpinMode::Droppable,
                } if *k == kind => {
                    pages.retain(|&p| {
                        if cancelable.remove(p) {
                            cancelled.insert(p);
                            false
                        } else {
                            true
                        }
                    });
                }
                ShardMutation::UnpinPages { kind: k, pages, .. }
                | ShardMutation::AllocPages { kind: k, pages }
                | ShardMutation::FreePages { kind: k, pages }
                | ShardMutation::PinPages { kind: k, pages }
                    if *k == kind =>
                {
                    for &p in pages.iter() {
                        cancelable.remove(p);
                    }
                }
                _ => {}
            }
        }
        if !cancelled.is_empty() {
            s.ops.retain(|op| {
                !matches!(
                    op,
                    ShardMutation::UnpinPages {
                        kind: k,
                        pages,
                        mode: UnpinMode::Droppable,
                    } if *k == kind && pages.is_empty()
                )
            });
            let cancelled_vec: Vec<u32> = unpinned_ids
                .iter()
                .copied()
                .filter(|&p| cancelled.contains(p))
                .collect();
            self.remove_idle(&mut s, kind, &cancelled_vec);
            unpinned_ids.retain(|&p| !cancelled.contains(p));
        }
        self.has_pending.store(!s.ops.is_empty(), Ordering::Release);
        if unpinned_ids.is_empty() {
            Vec::new()
        } else {
            vec![ShardMutation::PinPages {
                kind,
                pages: unpinned_ids,
            }]
        }
    }

    #[cfg(test)]
    pub fn pending_ops_snapshot(&self) -> Vec<ShardMutation> {
        self.state.lock().unwrap().ops.clone()
    }

    #[cfg(test)]
    pub fn clear_pending_for_test(&self) {
        self.state.lock().unwrap().ops.clear();
    }

    /// Cancels not-yet-flushed `AllocPages` ops for temporary grant IDs
    /// (falling back to `note_free` if any were already flushed).
    pub fn cancel_pending_alloc(&self, kind: PageKind, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let remaining: Vec<u32> = {
            let mut s = self.state.lock().unwrap();
            let mut rem: HashSet<u32> = ids.iter().copied().collect();
            for op in s.ops.iter_mut().rev() {
                if let ShardMutation::AllocPages { kind: k, pages } = op
                    && *k == kind
                {
                    pages.retain(|id| !rem.remove(id));
                    if rem.is_empty() {
                        break;
                    }
                }
            }
            s.ops.retain(
                |op| !matches!(op, ShardMutation::AllocPages { pages, .. } if pages.is_empty()),
            );
            if s.ops.is_empty() {
                self.has_pending.store(false, Ordering::Release);
            }
            rem.into_iter().collect()
        };
        if !remaining.is_empty() {
            self.note_free(kind, &remaining);
        }
    }

    /// Flushes prior pending ops and then applies explicit `PinPages` ops
    /// directly without leaving failed pins in the pending queue.
    pub fn apply_vm_pins(
        &self,
        engine: &mut ShardGroup,
        pin_ops: Vec<ShardMutation>,
    ) -> Result<()> {
        let _ = self.flush_pending_ops(engine)?;
        if pin_ops.is_empty() || !engine.supports_vm_memory() {
            return Ok(());
        }
        for op in pin_ops {
            let pinned = match &op {
                ShardMutation::PinPages { kind, pages } => Some((*kind, pages.clone())),
                _ => None,
            };
            engine.apply_vm_batch(vec![op])?;
            // A later kind may fail. Record this success so release can undo it.
            if let Some((kind, pages)) = pinned {
                let mut s = self.state.lock().unwrap();
                s.pin_ops += pages.len() as u64;
                self.remove_idle(&mut s, kind, &pages);
            }
        }
        Ok(())
    }

    pub fn on_evicted(&self, kind: PageKind, pages: Vec<u32>) {
        if pages.is_empty() {
            return;
        }
        // A lookup racing invalidation still needs to pin until final release.
        let handler = self.state.lock().unwrap().eviction_handler.clone();
        if let Some(cb) = handler {
            cb(kind, &pages);
        }
    }

    pub fn on_capacity(&self, update: CapacityUpdate) {
        let before = self
            .target_capacity_pages
            .swap(update.target_capacity_pages, Ordering::AcqRel);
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
        // The target moved: the room the pools bound by it leave moved
        // with it, and no take or give of theirs tells that.
        if before != update.target_capacity_pages {
            let listeners = self.state.lock().unwrap().capacity_listeners.clone();
            for listener in listeners {
                listener(update);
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
        engine: &mut ShardGroup,
        submission: &FrameSubmission,
    ) -> Result<()> {
        if !engine.supports_vm_memory() {
            return Ok(());
        }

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

        let (mut queued_ops, mut re_pinned, prev_budget_gen, prev_applied_budget, budget_update) = {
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
                                if s.idle_unpinned_kv.remove(page) {
                                    re_pin.push(page);
                                }
                            }
                        }
                        for &page in &lane.reserve {
                            if s.idle_unpinned_kv.remove(page) {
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

        // Cancel redundant unflushed `UnpinPages(Kv, Droppable)` + `PinPages(Kv)`
        // pairs for back-to-back prefix-cache hits: if a page's droppable unpin
        // never left the worker, it is still pinned on the shard, so dropping
        // both the unpin and the re-pin avoids touching the shard's LRU at all.
        if !re_pinned.is_empty() && !queued_ops.is_empty() {
            let mut cancelable = IdleBitSet::default();
            for &p in &re_pinned {
                cancelable.insert(p);
            }
            let mut cancelled = IdleBitSet::default();
            for op in queued_ops.iter_mut().rev() {
                if cancelable.is_empty() {
                    break;
                }
                match op {
                    ShardMutation::UnpinPages {
                        kind: PageKind::Kv,
                        pages,
                        mode: UnpinMode::Droppable,
                    } => {
                        pages.retain(|&p| {
                            if cancelable.remove(p) {
                                cancelled.insert(p);
                                false
                            } else {
                                true
                            }
                        });
                    }
                    ShardMutation::UnpinPages {
                        kind: PageKind::Kv,
                        pages,
                        mode: UnpinMode::Preserve,
                    }
                    | ShardMutation::AllocPages {
                        kind: PageKind::Kv,
                        pages,
                    }
                    | ShardMutation::FreePages {
                        kind: PageKind::Kv,
                        pages,
                    }
                    | ShardMutation::PinPages {
                        kind: PageKind::Kv,
                        pages,
                    } => {
                        for &p in pages.iter() {
                            cancelable.remove(p);
                        }
                    }
                    _ => {}
                }
            }
            if !cancelled.is_empty() {
                queued_ops.retain(|op| {
                    !matches!(
                        op,
                        ShardMutation::UnpinPages {
                            kind: PageKind::Kv,
                            pages,
                            mode: UnpinMode::Droppable,
                        } if pages.is_empty()
                    )
                });
                re_pinned.retain(|&p| !cancelled.contains(p));
            }
        }

        cancel_freed_allocs(&mut queued_ops);
        let (reclaim_first, rest_ops) = split_independent_reclaim(queued_ops);
        let mut mutations = Vec::with_capacity(
            reclaim_first.len()
                + rest_ops.len()
                + usize::from(!re_pinned.is_empty())
                + usize::from(need_ensure)
                + usize::from(budget_update.is_some()),
        );
        // Apply independent frees/unpins first so retries after a failed AllocPages
        // always reclaim capacity on the shard before any new allocation runs, and
        // re-pin cache hits ahead of allocations so they cannot be evicted mid-batch.
        let mut saved_ops = Vec::with_capacity(reclaim_first.len() + rest_ops.len());
        saved_ops.extend(reclaim_first.iter().cloned());
        saved_ops.extend(rest_ops.iter().cloned());
        mutations.extend(reclaim_first);
        if !re_pinned.is_empty() {
            mutations.push(ShardMutation::PinPages {
                kind: PageKind::Kv,
                pages: re_pinned.clone(),
            });
        }
        mutations.extend(rest_ops);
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

        if let Err(err) = engine.apply_vm_batch(mutations) {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let said = SAID.fetch_add(1, Ordering::Relaxed);
            if said < 8 || said.is_power_of_two() {
                let planner = crate::planner::planners()
                    .first()
                    .map(|planner| planner.pool_line())
                    .unwrap_or_default();
                tracing::warn!(
                    target: "runtime::store::vm",
                    %err,
                    refusals = said + 1,
                    alloc_pages = n_alloc,
                    unpin_pages = n_unpin,
                    pin_pages = n_pin,
                    free_pages = n_free,
                    re_pinned = re_pinned.len(),
                    ensure_rows = need_ensure.then_some(max_step_rows),
                    %planner,
                    shared = %shared_line(),
                    shard_pinned = self.pinned_pages.load(Ordering::Relaxed),
                    shard_target = self.target_capacity_pages.load(Ordering::Relaxed),
                    "vm flush refused"
                );
            }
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
    pub fn flush_pending_ops(&self, engine: &mut ShardGroup) -> Result<usize> {
        if !self.has_pending.load(Ordering::Acquire) || !engine.supports_vm_memory() {
            return Ok(0);
        }
        let mut ops = {
            let mut s = self.state.lock().unwrap();
            self.has_pending.store(false, Ordering::Release);
            std::mem::take(&mut s.ops)
        };
        cancel_freed_allocs(&mut ops);
        let (reclaim, rest) = split_independent_reclaim(ops);
        let mut ordered = Vec::with_capacity(reclaim.len() + rest.len());
        ordered.extend(reclaim);
        ordered.extend(rest);
        let count = ordered.len();
        if count > 0 {
            let backup = ordered.clone();
            if let Err(err) = engine.apply_vm_batch(ordered) {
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

    /// Flushes only independent `FreePages` / `UnpinPages` ops (after cancelling
    /// any dead-on-arrival `AllocPages` followed by `FreePages`), leaving any
    /// unrelated pending allocations in `s.ops`. Safe to call on the bind path
    /// (`RegisterChannelsBind`) even after an earlier `AllocPages` failed.
    pub fn flush_reclaim_ops(&self, engine: &mut ShardGroup) -> Result<usize> {
        if !self.has_pending.load(Ordering::Acquire) || !engine.supports_vm_memory() {
            return Ok(0);
        }
        let reclaim = {
            let mut s = self.state.lock().unwrap();
            let mut ops = std::mem::take(&mut s.ops);
            cancel_freed_allocs(&mut ops);
            let (reclaim, rest) = split_independent_reclaim(ops);
            s.ops = rest;
            self.has_pending.store(!s.ops.is_empty(), Ordering::Release);
            reclaim
        };
        let count = reclaim.len();
        if count > 0 {
            let (mut n_unpin, mut n_free) = (0u64, 0u64);
            for m in &reclaim {
                match m {
                    ShardMutation::UnpinPages { pages, .. } => n_unpin += pages.len() as u64,
                    ShardMutation::FreePages { pages, .. } => n_free += pages.len() as u64,
                    _ => {}
                }
            }
            let backup = reclaim.clone();
            if let Err(err) = engine.apply_vm_batch(reclaim) {
                let mut s = self.state.lock().unwrap();
                let mut restored = backup;
                restored.append(&mut s.ops);
                s.ops = restored;
                self.has_pending.store(true, Ordering::Release);
                return Err(err);
            }
            let mut s = self.state.lock().unwrap();
            s.unpin_ops += n_unpin;
            s.free_ops += n_free;
            s.flushed_batches += 1;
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

pub fn unregister_tracker(engine_idx: usize) {
    trackers().write().unwrap().remove(&engine_idx);
}

#[must_use]
pub fn tracker(engine_idx: usize) -> Option<Arc<VmTracker>> {
    trackers().read().unwrap().get(&engine_idx).cloned()
}

/// Takes the read gate before the allocation takes any store lock.
pub(crate) fn take_pages<T>(engine_idx: usize, allocate: impl FnOnce() -> T) -> T {
    let tracker = tracker(engine_idx);
    let _taking = tracker.as_deref().map(VmTracker::kv_take);
    allocate()
}

/// The runtime's shared pool as it stands, for a refusal's diagnosis.
fn shared_line() -> String {
    // Model 0's engine 0: on a multi-engine host the line describes that engine.
    let Some(stores) = crate::store::registry::try_get(0, 0) else {
        return String::new();
    };
    let Some(shared) = stores.shared.as_ref() else {
        return String::new();
    };
    let shared = shared.lock().unwrap();
    let room = shared.room();
    let line = format!(
        "{room:?} used_state_chunks={} state_chunks_now={} records_available={}",
        shared.used_state_chunks(),
        shared.state_chunks_now(),
        shared.records_available()
    );
    drop(shared);
    let kv = crate::store::registry::with_kv_lock(&stores.kv, "vm-refusal-line", |kv| {
        format!(
            " kv pages_out={} available={} reclaimable_cache={} vm_suspended={} live_sets={}",
            kv.pages_out(),
            kv.available_pages(),
            kv.reclaimable_cache_pages(),
            kv.vm_suspended_total(),
            kv.live_working_sets()
        )
    });
    line + &kv
}

pub fn flush_before_fire(
    engine_idx: usize,
    engine: &mut ShardGroup,
    submission: &FrameSubmission,
) -> Result<()> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(());
    };
    t.flush_before_fire(engine, submission)
}

/// Runs `take`, a guest take on the shard (a channel's ring, an instance's
/// state), with every page the runtime has taken on the shard before it and
/// none taken while it runs.
///
/// The shard lays guest state in chunks it finds free, and its kv target
/// falls by what that takes. A page the runtime took against the target
/// whose alloc had not yet reached the shard left its chunk looking free:
/// the guest took it, the target fell under what the runtime had handed
/// out, and the fires holding those pages were refused room with no one
/// left to give it (the 2 GiB Qwen3-30B-A3B stall). So takes of pages wait
/// here ([`take_pages`]), what is pending goes to the shard first
/// (frees and unpins alone when the rest is refused), and the target the
/// take leaves is stated before a page is taken against it again: a shard
/// tells its capacity events from inside the apply, and a remote one writes
/// them ahead of the apply's reply on the one stream, which its client's
/// reader tells before it hands the reply over
/// (`shard::remote` `a_remote_apply_returns_after_the_target_it_states_is_told`).
pub fn guest_take<T>(
    engine_idx: usize,
    engine: &mut ShardGroup,
    take: impl FnOnce(&mut ShardGroup) -> T,
) -> T {
    let Some(t) = tracker(engine_idx) else {
        return take(engine);
    };
    let _alone = t.take_gate.write().unwrap();
    if let Err(error) = t.flush_pending_ops(engine) {
        tracing::debug!(
            %error,
            engine_idx,
            "guest take: pending vm ops refused; frees and unpins alone"
        );
        if let Err(error) = t.flush_reclaim_ops(engine) {
            tracing::warn!(%error, engine_idx, "guest take: flush_reclaim_ops failed");
        }
    }
    take(engine)
}

pub fn flush_pending_ops(engine_idx: usize, engine: &mut ShardGroup) -> Result<usize> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(0);
    };
    t.flush_pending_ops(engine)
}

pub fn flush_reclaim_ops(engine_idx: usize, engine: &mut ShardGroup) -> Result<usize> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(0);
    };
    t.flush_reclaim_ops(engine)
}

pub fn apply_vm_pins(
    engine_idx: usize,
    engine: &mut ShardGroup,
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
    use engine::Error;
    use engine::caps::{
        Capabilities, DeviceFacts, FireLimits, GuestCost, HostOps, LibraryForms, MixedLanes,
        PoolFacts,
    };
    use engine::chunk::ChunkFacts;
    use engine::fire::{FrameSubmission, Lane, Step};
    use engine::load::{Budgets, Checkpoint, LoadFacts, LoadRequest, Loaded, Residency};
    use engine::program::ReadoutFacts;
    use engine::transfer::MemoryDomain;
    use engine::wire::{
        ApplyAck, ApplyResult, Backend, ChannelHoldPolicy, FrameAck, FramePacket, ShardFacts,
        ShardLoadPlan,
    };
    use engine::{StatedSteps, StepRules};
    use eta_ir::registry::{GeometryClass, PortMask};
    use shard::Shard;

    struct RejectPinBackend {
        reject_pin: Arc<AtomicBool>,
        seen: Arc<Mutex<Vec<ShardMutation>>>,
        sink: Option<engine::wire::EventSink>,
    }

    impl Backend for RejectPinBackend {
        fn kind(&self) -> &str {
            "mock-vm"
        }
        fn open(&mut self, _plan: ShardLoadPlan) -> Result<ShardFacts> {
            let caps = Capabilities {
                device: DeviceFacts {
                    backend: "cpu".into(),
                    domain: MemoryDomain::HostPinned,
                    sms: 1,
                    unified_memory: true,
                    fp8_native: false,
                    native_mxfp4_moe: false,
                    storage_alignment: 64,
                    storage_max_tile_bytes: 0,
                    codegen_backend: None,
                    library_forms: LibraryForms::default(),
                },
                pools: PoolFacts::default(),
                chunks: ChunkFacts::default(),
                limits: FireLimits {
                    max_lanes: 16,
                    max_tokens: 2048,
                    max_page_refs: 256,
                    max_context: 2048,
                    prefill_rows: 0,
                    prefill_lanes: 0,
                    max_readouts: 0,
                    replayed_rows: 0,
                    dispatch_depth: 1,
                    max_images: 0,
                    max_patch_rows: 0,
                    max_clips: 0,
                    max_voxel_rows: 0,
                },
                ports: PortMask::NONE,
                geometry: GeometryClass::Host,
                kv_handle: None,
                media_encode: false,
                rs_verbs: false,
                windowed_state: false,
                rs_snapshots: 0,
                bidirectional_attention: false,
                adapter_attachments: false,
                has_lora: false,
                has_attn_page_mask: false,
                draft_block: 0,
                draft_mask_token: 0,
                draft_proposals_from: 0,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
                classes: poem_ir::LaneClasses::default(),
                guest_cost: GuestCost::default(),
                frames_in_flight: 1,
                mixed_lanes: MixedLanes::default(),
                host_ops: HostOps::default(),
                steps: StatedSteps::default(),
                pages_per_lane: false,
                hold_for_arrivals: false,
            };
            Ok(ShardFacts {
                kind: "mock-vm".into(),
                page_size: 16,
                loaded: Loaded {
                    caps,
                    facts: LoadFacts::default(),
                },
                device_facts: None,
                readout_facts: ReadoutFacts::default(),
                fire_ceiling: None,
                tap_groups: None,
                cover_fingerprint: None,
                kernel_consensus_digest: None,
                committed_covers: Vec::new(),
                skips_measuring: true,
                measured_at_load: Vec::new(),
                asynchronous: false,
                disk_kv_tier: false,
                supports_programs: true,
                supports_channels: false,
                channel_hold_policy: ChannelHoldPolicy::None,
                supports_peers: false,
                supports_taps: false,
                supports_vm_memory: true,
                vm_swap_pages: 0,
                vm_host_chunks: 0,
                vm_disk_chunks: 0,
                shard_layout: None,
            })
        }
        fn set_event_sink(&mut self, sink: engine::wire::EventSink) {
            self.sink = Some(sink);
        }
        fn apply(&mut self, ops: Vec<ShardMutation>) -> Result<ApplyAck> {
            if let [ShardMutation::BindInstance(binding)] = ops.as_slice() {
                let sink = self.sink.as_ref().unwrap();
                sink(engine::wire::ShardEvent::EvictedDroppable {
                    kind: PageKind::Kv,
                    pages: vec![5],
                });
                sink(engine::wire::ShardEvent::CapacityChanged {
                    target_capacity_pages: 1,
                    pinned_pages: 2,
                    max_fire_tokens: 0,
                    pressure: 0.0,
                    host_room: None,
                });
                return Ok(ApplyAck {
                    results: vec![ApplyResult::BoundInstance(engine::BoundInstance {
                        id: engine::InstanceId(1),
                        program: binding.program,
                        geometry: binding.geometry,
                        standing_guest_bytes: 0,
                    })],
                });
            }
            let n = ops.len();
            for op in ops {
                if self.reject_pin.load(Ordering::Acquire)
                    && matches!(
                        op,
                        ShardMutation::PinPages {
                            kind: PageKind::Kv,
                            ..
                        }
                    )
                {
                    return Err(Error::Exhausted {
                        resource: "kv_pages",
                        wanted: 1,
                        available: 0,
                    });
                }
                self.seen.lock().unwrap().push(op);
            }
            Ok(ApplyAck {
                results: vec![ApplyResult::Unit; n],
            })
        }
        fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
            Ok(FrameAck {
                frame_id: p.frame_id,
                steps: Vec::new(),
                refused: Vec::new(),
                live_tallies: Vec::new(),
            })
        }
    }

    fn open_mock_vm_group(
        reject_pin: bool,
    ) -> (ShardGroup, Arc<AtomicBool>, Arc<Mutex<Vec<ShardMutation>>>) {
        let reject = Arc::new(AtomicBool::new(reject_pin));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut group = ShardGroup::solo(Shard::local(Box::new(RejectPinBackend {
            reject_pin: Arc::clone(&reject),
            seen: Arc::clone(&seen),
            sink: None,
        })));
        let req = LoadRequest {
            trace: poem_ir::Trace {
                name: "test".into(),
                platform: poem_ir::Platform::Cuda,
                params: Vec::new(),
                caches: Vec::new(),
                banks: Vec::new(),
                ragged_axes: Vec::new(),
                cover_hints: Vec::new(),
                covers: Vec::new(),
                values: Vec::new(),
                nodes: Vec::new(),
                outputs: Vec::new(),
                drafter: None,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
            },
            checkpoint: Checkpoint::None,
            budgets: Budgets::default(),
            residency: Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: StepRules::default(),
        };
        let _ = group.load(req).expect("open mock vm group");
        (group, reject, seen)
    }

    #[test]
    fn evicted_droppable_invalidates_kv_store_prefix_cache_and_pin_failure_restores_state() {
        let kv = Arc::new(Mutex::new(KvStore::new(16, [7u8; 32])));
        let tracker = Arc::new(VmTracker::new(64));
        let kv_cb = Arc::clone(&kv);
        let callback_tracker = Arc::downgrade(&tracker);
        tracker.set_eviction_handler(Arc::new(move |kind, pages| {
            if kind == PageKind::Kv {
                let pin = ShardMutation::PinPages {
                    kind,
                    pages: pages.to_vec(),
                };
                assert_eq!(
                    callback_tracker
                        .upgrade()
                        .unwrap()
                        .try_repin_local_or_build_ops(kind, pages),
                    [pin],
                    "a lookup during invalidation must still pin the evicted page"
                );
                kv_cb.lock().unwrap().on_vm_evicted_pages(pages);
            }
        }));

        let (page, keys) = {
            let mut store = kv.lock().unwrap();
            let ws = store.create_shared_working_set();
            store.reserve(ws, 1).unwrap();
            let mut granted = store.reserve_device_pages(1).unwrap();
            let prepared = store
                .prepare_write_reserved(ws, &[0], &mut granted)
                .unwrap();
            let page = prepared.targets()[0].dst().0;
            let commit = PageCommit {
                token_hashes: Vec::new(),
                page_hash: None,
            };
            let seq = store.publish_prepared(prepared, &[commit]).unwrap();
            store.settle(seq);
            let slots = store.slot_hashes(ws, 0, &[100; 16], 16).unwrap().unwrap();
            let keys = store.page_keys(ws, 0, &slots, 16).unwrap().unwrap();
            store.seal_rows(ws, 0, &slots, 16).unwrap();
            store.keep_checkpoint(ws, 1, None);
            store.release_working_set(ws, 1);
            assert_eq!(store.cached_run(&keys).len(), 1);
            (page, keys)
        };

        let kind = PageKind::Kv;
        let (mut engine, reject, seen) = open_mock_vm_group(true);
        tracker.note_alloc(kind, &[page]);
        tracker.note_unpin(kind, &[page], UnpinMode::Droppable);
        tracker.flush_pending_ops(&mut engine).unwrap();
        tracker.on_evicted(kind, vec![page]);
        assert!(kv.lock().unwrap().cached_run(&keys).is_empty());
        assert_eq!(tracker.try_repin_local_or_build_ops(kind, &[page]).len(), 1);
        tracker.note_free(kind, &[page]);
        assert!(
            tracker
                .try_repin_local_or_build_ops(kind, &[page])
                .is_empty()
        );
        tracker.note_alloc(kind, &[page]);
        assert!(
            tracker
                .try_repin_local_or_build_ops(kind, &[page])
                .is_empty()
        );
        tracker.flush_pending_ops(&mut engine).unwrap();

        let retry_page = 99;
        tracker.note_alloc(kind, &[retry_page]);
        tracker.note_unpin(kind, &[retry_page], UnpinMode::Preserve);
        let mut lane = Lane::default();
        lane.tables
            .push((::engine::chunk::ShapeId(0), vec![retry_page]));
        let sub = FrameSubmission {
            steps: vec![Step {
                lanes: vec![lane],
                ..Step::default()
            }],
        };
        assert!(matches!(
            tracker.flush_before_fire(&mut engine, &sub),
            Err(Error::Exhausted { .. })
        ));

        // Once capacity returns, the retry must replay all three mutations.
        seen.lock().unwrap().clear();
        reject.store(false, Ordering::Release);
        tracker.flush_before_fire(&mut engine, &sub).unwrap();
        let ops = std::mem::take(&mut *seen.lock().unwrap());
        assert!(ops.contains(&ShardMutation::AllocPages {
            kind,
            pages: vec![retry_page],
        }));
        assert!(ops.contains(&ShardMutation::UnpinPages {
            kind,
            pages: vec![retry_page],
            mode: UnpinMode::Preserve,
        }));
        assert!(ops.contains(&ShardMutation::PinPages {
            kind,
            pages: vec![retry_page],
        }));

        // A Record pin can succeed before the KV pin is refused.
        let record = PageKind::Record;
        let record_page = 1;
        tracker.note_alloc(record, &[record_page]);
        tracker.note_unpin(record, &[record_page], UnpinMode::Droppable);
        tracker.note_unpin(kind, &[retry_page], UnpinMode::Droppable);
        tracker.flush_pending_ops(&mut engine).unwrap();
        seen.lock().unwrap().clear();
        reject.store(true, Ordering::Release);

        let mut pins = tracker.try_repin_local_or_build_ops(record, &[record_page]);
        pins.extend(tracker.try_repin_local_or_build_ops(kind, &[retry_page]));
        assert!(matches!(
            tracker.apply_vm_pins(&mut engine, pins),
            Err(Error::Exhausted { .. })
        ));
        assert_eq!(
            *seen.lock().unwrap(),
            [ShardMutation::PinPages {
                kind: record,
                pages: vec![record_page],
            }]
        );

        tracker.note_unpin(record, &[record_page], UnpinMode::Droppable);
        tracker.flush_pending_ops(&mut engine).unwrap();
        assert!(seen.lock().unwrap().contains(&ShardMutation::UnpinPages {
            kind: record,
            pages: vec![record_page],
            mode: UnpinMode::Droppable,
        }));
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
        let (mut engine, _, seen) = open_mock_vm_group(false);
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
            seen.lock().unwrap().iter().any(|op| matches!(
                op,
                ShardMutation::UpdateBudget {
                    device_bytes: Some(bytes),
                    yield_ratio,
                } if *bytes == 8 * 1024 * 1024 && (*yield_ratio - 0.75).abs() < 1e-6
            )),
            "expected UpdateBudget(8 MiB, 0.75) from active lease, got {:?}",
            *seen.lock().unwrap()
        );
        let after_lease = tracker.budget_updates();
        assert!(after_lease >= 1);

        // 2. Repeated flush with unchanged lease is a zero-op (no duplicate UpdateBudget).
        seen.lock().unwrap().clear();
        tracker
            .flush_before_fire(&mut engine, &empty)
            .expect("steady-state flush");
        assert!(
            seen.lock().unwrap().is_empty(),
            "unchanged lease must not re-emit UpdateBudget, got {:?}",
            *seen.lock().unwrap()
        );

        // 3. After TTL expiry, flush_before_fire fails closed and reverts to static floor (16 MiB, 0.25).
        std::thread::sleep(Duration::from_millis(60));
        tracker
            .flush_before_fire(&mut engine, &empty)
            .expect("flush expired lease");
        assert!(
            seen.lock().unwrap().iter().any(|op| matches!(
                op,
                ShardMutation::UpdateBudget {
                    device_bytes: Some(bytes),
                    yield_ratio,
                } if *bytes == 16 * 1024 * 1024 && (*yield_ratio - 0.25).abs() < 1e-6
            )),
            "expired lease must fail closed to static floor (16 MiB, 0.25), got {:?}",
            *seen.lock().unwrap()
        );
        assert_eq!(tracker.budget_updates(), after_lease + 1);

        budgets::withdraw();
    }

    #[test]
    fn flush_before_fire_cancels_unflushed_droppable_unpin_against_prefix_hit() {
        let _lock = crate::policy::budgets::TEST_LOCK.lock();
        crate::policy::budgets::withdraw();
        let tracker = VmTracker::new(64);
        let (mut engine, _, seen) = open_mock_vm_group(false);
        let empty = FrameSubmission { steps: Vec::new() };
        tracker.flush_before_fire(&mut engine, &empty).unwrap();
        seen.lock().unwrap().clear();

        // Simulate pages 1..=4 already allocated on shard, then released as
        // Droppable by a finished request and immediately reused (1..=3) by the
        // next prefix-hit request before any flush occurred.
        tracker.note_unpin(PageKind::Kv, &[1, 2, 3, 4], UnpinMode::Droppable);
        let mut lane = Lane::default();
        lane.tables
            .push((::engine::chunk::ShapeId(0), vec![1, 2, 3]));
        let sub = FrameSubmission {
            steps: vec![Step {
                lanes: vec![lane],
                ..Step::default()
            }],
        };

        tracker
            .flush_before_fire(&mut engine, &sub)
            .expect("flush with cancelled droppable unpins");
        let ops = seen.lock().unwrap();
        assert_eq!(
            *ops,
            vec![ShardMutation::UnpinPages {
                kind: PageKind::Kv,
                pages: vec![4],
                mode: UnpinMode::Droppable,
            }],
            "pages 1..=3 should cancel out of both UnpinPages and PinPages"
        );
        drop(ops);
        seen.lock().unwrap().clear();

        // When all pages hit again, no shard RPC is emitted at all.
        tracker.note_unpin(PageKind::Kv, &[1, 2, 3], UnpinMode::Droppable);
        tracker
            .flush_before_fire(&mut engine, &sub)
            .expect("fully cancelled flush");
        assert!(
            seen.lock().unwrap().is_empty(),
            "fully cancelled prefix hit must emit zero shard mutations"
        );
    }

    #[test]
    fn a_guest_take_waits_for_a_take_of_pages_and_lands_its_alloc_first() {
        // The 2 GiB Qwen3-30B-A3B stall: a guest take ran between a pool's
        // take of a kv page and that alloc reaching the shard, laid guest
        // state in the page's chunk, and the shard's target fell under what
        // the runtime had handed out.
        let engine_idx = 9_731;
        let tracker = Arc::new(VmTracker::new(64));
        register_tracker(engine_idx, Arc::clone(&tracker));
        let (mut engine, _, seen) = open_mock_vm_group(false);
        tracker.note_alloc(PageKind::Kv, &[1]);

        let (taking, taken) = std::sync::mpsc::channel();
        let pool = Arc::clone(&tracker);
        let take = std::thread::spawn(move || {
            let _taking = pool.kv_take();
            taking.send(()).unwrap();
            // The pool checked the target; its alloc is noted a while after.
            std::thread::sleep(std::time::Duration::from_millis(50));
            pool.note_alloc(PageKind::Kv, &[2]);
        });
        taken.recv().unwrap();
        let laid = guest_take(engine_idx, &mut engine, |_| {
            // No page is taken while the guest's is.
            assert!(tracker.take_gate.try_read().is_err());
            seen.lock().unwrap().clone()
        });
        take.join().unwrap();
        unregister_tracker(engine_idx);

        let allocs: Vec<u32> = laid
            .iter()
            .filter_map(|op| match op {
                ShardMutation::AllocPages {
                    kind: PageKind::Kv,
                    pages,
                } => Some(pages.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(
            allocs,
            vec![1, 2],
            "the shard holds every page taken before the guest lays its state"
        );
        assert!(tracker.take_gate.try_read().is_ok());
    }
    mod guest_take;
}
