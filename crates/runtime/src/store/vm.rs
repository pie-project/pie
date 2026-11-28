//! Runtime-side logical VM `Pin`/`Unpin` tracker (Phase 0b / Rev 7 §2.4).
//!
//! When an engine exposes [`engine::VmMemory`], `VmTracker` records logical page
//! and record allocations, lazy `Unpin(Droppable)` idle prefix transitions,
//! on-demand `Pin` hits, and frees from [`crate::store::chunks::ShapePool`] and
//! [`crate::store::kv::KvStore`] in **exact chronological order**, then flushes
//! them in **one coalesced `apply_vm_batch`** right before `Engine::submit`.
//!
//! Steady-state decode steps with no page deltas take a single relaxed atomic
//! check (~2 ns, zero mutex locks, zero RPCs).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use engine::wire::{PageKind, ShardMutation, UnpinMode};
use engine::{CapacityUpdate, Engine, FrameSubmission, Result};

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
    /// Logical KV pages currently unpinned (`Droppable`) in the shard's `VmPool`.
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

/// Per-engine logical VM tracker bridging `KvStore`/`ShapePool` with `Engine::vm_memory()`.
#[derive(Debug)]
pub struct VmTracker {
    has_pending: AtomicBool,
    has_idle_unpinned: AtomicBool,
    max_fire_tokens: AtomicU32,
    target_capacity_pages: AtomicU32,
    pinned_pages: AtomicU32,
    alloc_ops: AtomicU64,
    unpin_ops: AtomicU64,
    pin_ops: AtomicU64,
    free_ops: AtomicU64,
    ensure_ops: AtomicU64,
    flushed_batches: AtomicU64,
    delta: Mutex<VmDelta>,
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
            pin_ops: AtomicU64::new(0),
            free_ops: AtomicU64::new(0),
            ensure_ops: AtomicU64::new(0),
            flushed_batches: AtomicU64::new(0),
            delta: Mutex::new(VmDelta::default()),
        }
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
            if kind == PageKind::Kv && !d.idle_unpinned_kv.insert(id) {
                continue;
            }
            newly_unpinned.push(id);
        }
        if !newly_unpinned.is_empty() {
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
            d.evicted_kv.extend(pages);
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

        // Zero-cost steady-state decode fast path (no lock, no allocation, no RPC).
        if !has_pending && !has_idle && !need_ensure {
            return Ok(());
        }

        let mut mutations = {
            let mut d = self.delta.lock().unwrap();
            self.has_pending.store(false, Ordering::Release);
            let mut ops = std::mem::take(&mut d.ops);

            // Detect prefix-cache hits: any page in `submission` currently in
            // `idle_unpinned_kv` must be re-pinned ahead of `Fire`.
            if !d.idle_unpinned_kv.is_empty() {
                let mut re_pin: Vec<u32> = Vec::new();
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
                        pages: re_pin,
                    });
                }
            }
            ops
        };

        if need_ensure {
            mutations.push(ShardMutation::EnsureFireTokens(max_step_rows));
            self.ensure_ops.fetch_add(1, Ordering::Relaxed);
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

        vm.apply_vm_batch(mutations)?;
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
                pin_pages = self.pin_ops.load(Ordering::Relaxed),
                free_pages = self.free_ops.load(Ordering::Relaxed),
                ensure_calls = self.ensure_ops.load(Ordering::Relaxed),
                "vm_memory batch flush"
            );
        }
        Ok(())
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

pub(crate) fn reset() {
    trackers().write().unwrap().clear();
}
