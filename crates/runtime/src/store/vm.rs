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
pub type VmCapacityListener = Arc<dyn Fn() + Send + Sync>;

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
    /// Idle ids their retention lets on the host, still to be stated so
    /// ([`VmTracker::note_movable`]).
    movable: HashSet<(PageKind, u32)>,
    /// Put out before the shard placed them ([`leave_unplaced`]): nothing
    /// was written there and the shard knows none, so what brings them back
    /// allocates them.
    unplaced: HashSet<(PageKind, u32)>,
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
    /// Whether anything waits for a flush.
    fn pending(&self) -> bool {
        !self.ops.is_empty() || !self.movable.is_empty()
    }

    /// The queue as a flush sends it. Read here and not as a page is put out:
    /// a flush under way has the allocation then, and brings it back refused.
    /// `read`: the put out kv pages the fire it goes ahead of names.
    fn take_ops(&mut self, read: &[u32]) -> Vec<ShardMutation> {
        let mut ops = std::mem::take(&mut self.ops);
        for (kind, id) in leave_unplaced(&mut ops, read) {
            self.idle_set_mut(kind).remove(id);
            self.unplaced.insert((kind, id));
        }
        ops
    }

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

/// Makes a `FreePages` of the `UnpinPages(Preserve)` in `ops` of what they
/// allocate and nothing else in them names, and answers those: put out before
/// it was placed, a chat's prompt was asked room for ahead of the release that
/// would give it, and every flush was refused for chats that were away. The
/// allocation goes in [`cancel_freed_allocs`]; the free stays, for a refused
/// batch may have placed the page, and is nothing to a shard that has not.
///
/// What a copy here writes or reads stays, its content being kept, and so
/// does what the fire at hand names (`read`). Any other step queued to write
/// there holds its set's lease, and the set is not put out before that is
/// back; what a running set reads too, or a pin holds, is not put out at all
/// ([`crate::store::kv::KvStore::vm_suspend`]).
fn leave_unplaced(ops: &mut Vec<ShardMutation>, read: &[u32]) -> HashSet<(PageKind, u32)> {
    let mut fresh: HashSet<(PageKind, u32)> = HashSet::new();
    let mut left: HashSet<(PageKind, u32)> = HashSet::new();
    let mut at = 0;
    while at < ops.len() {
        let mut free = None;
        match &mut ops[at] {
            ShardMutation::AllocPages { kind, pages } => {
                let ids = pages.iter().map(|&id| (*kind, id));
                fresh.extend(ids.filter(|(kind, id)| *kind != PageKind::Kv || !read.contains(id)));
            }
            ShardMutation::UnpinPages {
                kind,
                pages,
                mode: UnpinMode::Preserve,
            } => {
                let (gone, stay) = (pages.iter()).partition(|&&id| fresh.remove(&(*kind, id)));
                *pages = stay;
                let gone: Vec<u32> = gone;
                left.extend(gone.iter().map(|&id| (*kind, id)));
                free = (!gone.is_empty()).then_some(ShardMutation::FreePages {
                    kind: *kind,
                    pages: gone,
                });
            }
            ShardMutation::UnpinPages { kind, pages, .. }
            | ShardMutation::PinPages { kind, pages }
            | ShardMutation::FreePages { kind, pages } => {
                // (let go since, the id may be another page's by now)
                for &id in pages.iter() {
                    fresh.remove(&(*kind, id));
                    left.remove(&(*kind, id));
                }
            }
            ShardMutation::ClonePages { kind, pairs } => {
                for id in pairs.iter().flat_map(|&(src, dst)| [src, dst]) {
                    fresh.remove(&(*kind, id));
                }
            }
            _ => {}
        }
        if let Some(free) = free {
            ops.insert(at, free);
            at += 1;
        }
        at += 1;
    }
    left
}

/// The records the lanes of `submission` read or write.
fn records_of(submission: &FrameSubmission) -> HashSet<u32> {
    let mut named = HashSet::new();
    for lane in submission.steps.iter().flat_map(|step| &step.lanes) {
        let pieces = lane.record.pieces().iter();
        named.extend(pieces.flat_map(|(_, refs)| refs.iter().flatten()));
        let landed = lane.rs_snapshots.iter().flat_map(|snap| &snap.fixed);
        named.extend(landed.flat_map(|(_, ids)| ids));
    }
    named
}

/// The records among `units` (a pin's, a snapshot's), for the caller of a
/// flush that names them ([`VmTracker::flush_pending_ops`]).
pub fn records_among<'a>(units: impl IntoIterator<Item = (PageKind, &'a [u32])>) -> HashSet<u32> {
    (units.into_iter())
        .filter(|(kind, _)| *kind == PageKind::Record)
        .flat_map(|(_, ids)| ids.iter().copied())
        .collect()
}

/// The records `ops` allocate that are not `named`, nor copied by another
/// op: a later fire's, taken when its pass was submitted.
fn unread_records(ops: &[ShardMutation], named: &HashSet<u32>) -> HashSet<u32> {
    let mut unread: HashSet<u32> = HashSet::new();
    for op in ops {
        if let ShardMutation::AllocPages {
            kind: PageKind::Record,
            pages,
        } = op
        {
            unread.extend(pages.iter().filter(|id| !named.contains(id)));
        }
    }
    for op in ops {
        if let ShardMutation::ClonePages {
            kind: PageKind::Record,
            pairs,
        } = op
        {
            for (src, dst) in pairs {
                unread.remove(src);
                unread.remove(dst);
            }
        }
    }
    unread
}

/// `ops` without what they do to the `unread` records, and that, each in
/// order.
fn put_off(
    ops: Vec<ShardMutation>,
    unread: &HashSet<u32>,
) -> (Vec<ShardMutation>, Vec<ShardMutation>) {
    let (mut now, mut later) = (Vec::with_capacity(ops.len()), Vec::new());
    for mut op in ops {
        if let ShardMutation::AllocPages {
            kind: PageKind::Record,
            pages,
        }
        | ShardMutation::PinPages {
            kind: PageKind::Record,
            pages,
        }
        | ShardMutation::FreePages {
            kind: PageKind::Record,
            pages,
        }
        | ShardMutation::UnpinPages {
            kind: PageKind::Record,
            pages,
            ..
        } = &mut op
        {
            let (theirs, ours): (Vec<u32>, Vec<u32>) =
                pages.iter().copied().partition(|id| unread.contains(id));
            if !theirs.is_empty() {
                *pages = theirs;
                later.push(op.clone());
                if ours.is_empty() {
                    continue;
                }
                if let ShardMutation::AllocPages { pages, .. }
                | ShardMutation::PinPages { pages, .. }
                | ShardMutation::FreePages { pages, .. }
                | ShardMutation::UnpinPages { pages, .. } = &mut op
                {
                    *pages = ours;
                }
            }
        }
        now.push(op);
    }
    (now, later)
}

/// Applies `ops`; refused room, again without the records they allocate that
/// are not `named` ([`unread_records`]), whose ops are returned to wait for
/// the caller that names them, and how many those are.
fn apply_for(
    engine: &mut ShardGroup,
    ops: Vec<ShardMutation>,
    named: &HashSet<u32>,
) -> Result<(Vec<ShardMutation>, u64)> {
    let unread = unread_records(&ops, named);
    if unread.is_empty() {
        engine.apply_vm_batch(ops)?;
        return Ok((Vec::new(), 0));
    }
    match engine.apply_vm_batch(ops.clone()) {
        Err(engine::Error::Exhausted { .. }) => {}
        applied => return applied.map(|()| (Vec::new(), 0)),
    }
    let (mut now, later) = put_off(ops, &unread);
    // What took ahead of the refused op stays on the shard: those of these
    // that did give their room back, unwritten.
    now.insert(
        0,
        ShardMutation::FreePages {
            kind: PageKind::Record,
            pages: unread.iter().copied().collect(),
        },
    );
    engine.apply_vm_batch(now)?;
    Ok((later, unread.len() as u64))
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

/// Guest state a shard placed itself: an instance's, or a channel's ring,
/// which outlives the instance it was opened with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GuestItem {
    Instance(engine::InstanceId),
    Channel(engine::ChannelId),
}

/// What one bind had the shard place: an instance and the channels opened
/// with it.
#[derive(Debug)]
struct GuestBound {
    holder: Option<crate::inferlet::process::ProcessId>,
    /// The chunks it opened, less those its closes freed.
    chunks: u32,
    /// Its items not closed.
    live: u32,
}

/// Who holds the guest state a shard placed, bind by bind.
#[derive(Debug, Default)]
struct Guests {
    next: u64,
    bound: HashMap<u64, GuestBound>,
    of: HashMap<GuestItem, u64>,
}

/// When the device is asked again for the segments it refused the pool
/// ([`ShardMutation::BackMore`]), while a need is short: at once, then after
/// 1, 2, 4 and 8 s and each 8 s. It starts over once the device backed one,
/// or nobody was short for a while.
#[derive(Debug, Default)]
struct AskAgain {
    /// Where the shard states its pool ends for it
    /// ([`engine::CapacityUpdate::refused_at`]).
    refused_at: Option<u32>,
    asked: Option<crate::rt::Instant>,
    /// Times asked since it started over.
    times: u32,
    out: bool,
}

impl AskAgain {
    const LEAST: std::time::Duration = std::time::Duration::from_secs(1);
    const MOST: std::time::Duration = std::time::Duration::from_secs(8);

    fn stated(&mut self, refused_at: Option<u32>) {
        if refused_at.is_none() || refused_at > self.refused_at {
            self.times = 0;
        }
        self.refused_at = refused_at;
    }

    /// Whether to ask now, noted as asked.
    fn due(&mut self, now: crate::rt::Instant) -> bool {
        if self.refused_at.is_none() || self.out {
            return false;
        }
        let wait = (Self::LEAST * (1 << self.times.saturating_sub(1).min(3))).min(Self::MOST);
        match self.asked.map(|at| now - at) {
            Some(since) if since < wait => return false,
            Some(since) if since >= wait + Self::MOST => self.times = 0,
            _ => {}
        }
        self.asked = Some(now);
        self.times = self.times.saturating_add(1);
        self.out = true;
        true
    }
}

/// Per-engine logical VM tracker bridging `KvStore`/`ShapePool`/`ResidencyPlanner`
/// with `Engine::vm_memory()`.
pub struct VmTracker {
    pub(crate) release_idle: AtomicBool,
    has_pending: AtomicBool,
    has_idle_unpinned: AtomicBool,
    max_fire_tokens: AtomicU32,
    /// The load's activation rungs and what each holds of a step's replay:
    /// what a step asks ([`engine::chunk::ChunkFacts::step_rows`]).
    rungs: Option<engine::chunk::ChunkFacts>,
    /// The shard's last statement, one word so it is read whole: the kv
    /// target in pages (low half) and the guest chunks it is net of (high
    /// half; [`engine::CapacityUpdate::guest_chunks`]).
    stated: AtomicU64,
    pinned_pages: AtomicU32,
    unpin_preserve_ops: AtomicU64,
    budget_ops: AtomicU64,
    last_budget_gen: AtomicU64,
    /// The shard said what room its host has: its budget moves with it.
    host_room_stated: AtomicBool,
    /// A fire went to the shard since [`Self::idle`] was last asked.
    fired: AtomicBool,
    state: Mutex<VmState>,
    /// Shared by every take of pages ([`take_pages`]), held alone across
    /// a guest take ([`guest_take`]): see there.
    take_gate: RwLock<()>,
    /// The guest chunks the shard last stated open.
    guest_open: AtomicU32,
    guest_closes: AtomicU64,
    ask_again: Mutex<AskAgain>,
    guests: Mutex<Guests>,
}

impl std::fmt::Debug for VmTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmTracker")
            .field("target_capacity_pages", &self.target_capacity_pages())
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
            release_idle: AtomicBool::new(false),
            has_pending: AtomicBool::new(false),
            has_idle_unpinned: AtomicBool::new(false),
            max_fire_tokens: AtomicU32::new(initial_max_fire_tokens.max(1)),
            rungs: None,
            stated: AtomicU64::new(0),
            pinned_pages: AtomicU32::new(0),
            unpin_preserve_ops: AtomicU64::new(0),
            budget_ops: AtomicU64::new(0),
            last_budget_gen: AtomicU64::new(0),
            host_room_stated: AtomicBool::new(false),
            fired: AtomicBool::new(false),
            state: Mutex::new(VmState::default()),
            take_gate: RwLock::new(()),
            guest_open: AtomicU32::new(0),
            ask_again: Mutex::default(),
            guest_closes: AtomicU64::new(0),
            guests: Mutex::default(),
        }
    }

    /// The tracker of a load of `chunks`: a step asks the rung that holds its
    /// replay besides its own rows.
    #[must_use]
    pub fn over(mut self, chunks: &engine::chunk::ChunkFacts) -> Self {
        self.rungs = Some(chunks.clone());
        self
    }

    /// Whether shape `id` is the load's kv list.
    fn lists_kv(&self, id: engine::ShapeId) -> bool {
        let list = self.rungs.as_ref().and_then(|facts| facts.kv_list());
        list.is_some_and(|list| list.id == id)
    }

    /// The guest chunks open on the shard: read on the lane before a bind or
    /// a close, for what that opens or frees. The shard states them from
    /// inside the apply.
    #[must_use]
    pub fn guest_open(&self) -> u32 {
        self.guest_open.load(Ordering::Acquire)
    }

    /// `items` are bound together, the shard's guest state having stood at
    /// `before` chunks: they are booked as one until the last of them closes.
    pub fn guest_bound(&self, items: impl IntoIterator<Item = GuestItem>, before: u32) {
        let opened = self.guest_open().saturating_sub(before);
        let mut guests = self.guests.lock().unwrap();
        guests.next += 1;
        let of = guests.next;
        let mut live = 0;
        for item in items {
            guests.of.insert(item, of);
            live += 1;
        }
        let holder = None;
        let bound = GuestBound {
            holder,
            chunks: opened,
            live,
        };
        guests.bound.insert(of, bound);
    }

    /// `pid` holds what was bound with `item`, unless that closed meanwhile.
    pub fn guest_held_by(&self, item: GuestItem, pid: crate::inferlet::process::ProcessId) {
        let mut guests = self.guests.lock().unwrap();
        if let Some(of) = guests.of.get(&item).copied()
            && let Some(bound) = guests.bound.get_mut(&of)
        {
            bound.holder = Some(pid);
        }
    }

    /// `items` closed, the shard's guest state having stood at `before`
    /// chunks: what they freed is off the books of what they were bound with.
    /// Room given back whatever the shard's counts say: a close that opens no
    /// chunk may still leave a part to one user, or a hole beside another.
    pub fn guest_closed(&self, items: impl IntoIterator<Item = GuestItem>, before: u32) {
        let mut freed = before.saturating_sub(self.guest_open());
        let mut guests = self.guests.lock().unwrap();
        for item in items {
            let Some(of) = guests.of.remove(&item) else {
                continue;
            };
            let Some(bound) = guests.bound.get_mut(&of) else {
                continue;
            };
            let gone = freed.min(bound.chunks);
            bound.chunks -= gone;
            freed -= gone;
            bound.live -= 1;
            if bound.live == 0 {
                guests.bound.remove(&of);
            }
        }
        drop(guests);
        self.guest_closes.fetch_add(1, Ordering::AcqRel);
        self.room_moved();
    }

    /// The closes of guest state so far.
    #[must_use]
    pub fn guest_closes(&self) -> u64 {
        self.guest_closes.load(Ordering::Acquire)
    }

    fn room_moved(&self) {
        let listeners = self.state.lock().unwrap().capacity_listeners.clone();
        for listener in listeners {
            listener();
        }
    }

    /// The chunks the shard opened for what `pid` has bound and not closed;
    /// `None` with nothing left. What it holds may lie in chunks another's
    /// bind opened, and be none of its own.
    #[must_use]
    pub fn guest_chunks_of(&self, pid: crate::inferlet::process::ProcessId) -> Option<u32> {
        (self.guests.lock().unwrap().bound.values())
            .filter(|bound| bound.holder == Some(pid))
            .map(|bound| bound.chunks)
            .reduce(|all, chunks| all + chunks)
    }

    /// Held from a pool's check of the target to its [`Self::note_alloc`]:
    /// no guest take runs between them ([`guest_take`]).
    pub fn kv_take(&self) -> std::sync::RwLockReadGuard<'_, ()> {
        self.take_gate.read().unwrap()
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
        self.stated().0
    }

    /// The kv pages the shard last stated it can hand out, and the guest
    /// chunks that target is net of, from one statement.
    #[must_use]
    pub fn stated(&self) -> (u32, u32) {
        let word = self.stated.load(Ordering::Acquire);
        (word as u32, (word >> 32) as u32)
    }

    /// Current active-pin debt (`pinned_pages.saturating_sub(target_capacity_pages)`).
    #[must_use]
    #[cfg(test)]
    pub fn active_pin_debt(&self) -> u32 {
        let target = self.target_capacity_pages();
        if target == 0 {
            return 0;
        }
        self.pinned_pages
            .load(Ordering::Acquire)
            .saturating_sub(target)
    }

    /// Count of logical pages queued/flushed with `UnpinMode::Preserve`.
    #[must_use]
    #[cfg(test)]
    pub fn unpin_preserve_count(&self) -> u64 {
        self.unpin_preserve_ops.load(Ordering::Relaxed)
    }

    fn remove_idle(&self, s: &mut VmState, kind: PageKind, ids: &[u32]) {
        let set = s.idle_set_mut(kind);
        for &id in ids {
            set.remove(id);
        }
        if !s.movable.is_empty() {
            for &id in ids {
                s.movable.remove(&(kind, id));
            }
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
        if !s.unplaced.is_empty() {
            for &id in ids {
                s.unplaced.remove(&(kind, id));
            }
        }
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

    /// States the idle ones of `ids` as cache that may lie on the host
    /// ([`UnpinMode::Movable`]), at the next flush. Kept apart from the
    /// ordered ops: an id taken up again before then is in use, and is not
    /// stated ([`Self::remove_idle`]).
    pub fn note_movable(&self, kind: PageKind, ids: &[u32]) {
        let mut s = self.state.lock().unwrap();
        for &id in ids {
            if s.idle_set_mut(kind).contains(id) {
                s.movable.insert((kind, id));
            }
        }
        if !s.movable.is_empty() {
            self.has_pending.store(true, Ordering::Release);
        }
    }

    /// Whether `id` is put out and was never placed: nothing reads it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn is_unplaced(&self, kind: PageKind, id: u32) -> bool {
        self.state.lock().unwrap().unplaced.contains(&(kind, id))
    }

    #[cfg(test)]
    pub fn stands_idle(&self, kind: PageKind, id: u32) -> bool {
        (self.state.lock().unwrap().idle_set_mut(kind)).contains(id)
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
        self.has_pending.store(s.pending(), Ordering::Release);
        if unpinned_ids.is_empty() {
            Vec::new()
        } else {
            vec![ShardMutation::PinPages {
                kind,
                pages: unpinned_ids,
            }]
        }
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
            self.has_pending.store(s.pending(), Ordering::Release);
            rem.into_iter().collect()
        };
        if !remaining.is_empty() {
            self.note_free(kind, &remaining);
        }
    }

    /// Flushes prior pending ops and then applies explicit `PinPages` ops
    /// directly without leaving failed pins in the pending queue. What of
    /// them was never placed is allocated, ahead of them; refused one, they
    /// give that back, and it stays unplaced.
    pub fn apply_vm_pins(
        &self,
        engine: &mut ShardGroup,
        mut pin_ops: Vec<ShardMutation>,
    ) -> Result<()> {
        // Room asked for waits on no allocation queued: one may be short of it.
        if !matches!(pin_ops[..], [ShardMutation::BackMore { .. }]) {
            let pinned = pin_ops.iter().filter_map(|op| match op {
                ShardMutation::PinPages { kind, pages } => Some((*kind, &pages[..])),
                _ => None,
            });
            self.flush_pending_ops(engine, &records_among(pinned))?;
        }
        if pin_ops.is_empty() || !engine.supports_vm_memory() {
            return Ok(());
        }
        let anew = self.split_unplaced(&mut pin_ops);
        let allocs = anew.iter().map(|(kind, pages)| ShardMutation::AllocPages {
            kind: *kind,
            pages: pages.clone(),
        });
        for op in allocs.chain(pin_ops) {
            let pinned = match &op {
                ShardMutation::PinPages { kind, pages } => Some((*kind, pages.clone())),
                _ => None,
            };
            if let Err(error) = engine.apply_vm_batch(vec![op]) {
                let frees = anew
                    .into_iter()
                    .map(|(kind, pages)| ShardMutation::FreePages { kind, pages });
                engine.apply_vm_batch(frees.collect())?;
                return Err(error);
            }
            // A later kind may fail. Record this success so release can undo it.
            if let Some((kind, pages)) = pinned {
                let mut s = self.state.lock().unwrap();
                s.pin_ops += pages.len() as u64;
                self.remove_idle(&mut s, kind, &pages);
            }
        }
        if !anew.is_empty() {
            let mut s = self.state.lock().unwrap();
            for (kind, pages) in anew {
                s.alloc_ops += pages.len() as u64;
                for id in pages {
                    s.unplaced.remove(&(kind, id));
                }
            }
        }
        Ok(())
    }

    /// Takes out of `pins` what was never placed, kind by kind.
    fn split_unplaced(&self, pins: &mut Vec<ShardMutation>) -> Vec<(PageKind, Vec<u32>)> {
        let s = self.state.lock().unwrap();
        let mut anew = Vec::new();
        if s.unplaced.is_empty() {
            return anew;
        }
        pins.retain_mut(|op| {
            let ShardMutation::PinPages { kind, pages } = op else {
                return true;
            };
            let (new, stay): (Vec<u32>, Vec<u32>) =
                (pages.iter()).partition(|&&id| s.unplaced.contains(&(*kind, id)));
            *pages = stay;
            if !new.is_empty() {
                anew.push((*kind, new));
            }
            !pages.is_empty()
        });
        anew
    }

    /// Whether the device is to be asked again now for the segments it
    /// refused ([`AskAgain`]), a need being short; the asker says when it
    /// answered ([`Self::answered`]).
    pub fn ask_again(&self) -> bool {
        self.ask_again
            .lock()
            .unwrap()
            .due(crate::rt::Instant::now())
    }

    pub fn answered(&self) {
        self.ask_again.lock().unwrap().out = false;
    }

    /// Whether the pool ends short of what it was stated because the device
    /// refused it a segment ([`engine::CapacityUpdate::refused_at`]).
    pub fn device_refuses(&self) -> bool {
        self.ask_again.lock().unwrap().refused_at.is_some()
    }

    /// Whether the device was asked and has not answered.
    pub fn asking(&self) -> bool {
        self.ask_again.lock().unwrap().out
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
        let stated =
            u64::from(update.target_capacity_pages) | (u64::from(update.guest_chunks) << 32);
        self.guest_open.store(update.guest_open, Ordering::Release);
        if update.host_room.is_some() {
            self.host_room_stated.store(true, Ordering::Release);
        }
        self.ask_again.lock().unwrap().stated(update.refused_at);
        let before = self.stated.swap(stated, Ordering::AcqRel);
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
        // The target moved, or the guest it is net of: the room the pools
        // bound by it leave moved with it, and no take or give of theirs
        // tells that.
        if before != stated {
            self.room_moved();
        }
    }

    /// Flushes all pending logical VM mutations in exact causal order and ensures
    /// every page referenced by `submission` is `Pinned` and every step fits
    /// `max_fire_tokens`, in a single coalesced `apply_vm_batch` round-trip.
    ///
    /// If `apply_vm_batch` fails (e.g. `Exhausted` on `PinPages`), all unsent
    /// queued ops, unpinned tracking state, and budget generation are restored
    /// cleanly so no allocation/unpin/free or budget transition is ever lost.
    ///
    /// A record is allocated as its pass is submitted, however many fires go
    /// before it: refused room for one no lane of `submission` names, the
    /// batch goes again without it, and it waits for its own fire. A clip's
    /// decode, sent behind its denoiser's steps, would else have the next step
    /// refused for a record the steps' own room is given back to.
    pub fn flush_before_fire(
        &self,
        engine: &mut ShardGroup,
        submission: &FrameSubmission,
    ) -> Result<()> {
        if !engine.supports_vm_memory() {
            return Ok(());
        }
        self.fired.store(true, Ordering::Relaxed);

        let max_step_rows = submission
            .steps
            .iter()
            .map(|step| match &self.rungs {
                Some(rungs) => rungs.step_rows(step),
                None => step.rows(),
            })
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
                        // (the kv list's, whose pages the lanes' tables name)
                        let copied = (lane.slot_copies.iter())
                            .filter(|(id, _)| self.lists_kv(*id))
                            .flat_map(|(_, pairs)| pairs.iter().map(|&[src, _]| src));
                        for page in lane.reserve.iter().copied().chain(copied) {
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

            let ops = s.take_ops(&re_pin);

            // What is still idle of the cache that may move down, behind
            // the unpins that left it so.
            let mut movable: Vec<(PageKind, u32)> = std::mem::take(&mut s.movable)
                .into_iter()
                .filter(|&(kind, id)| s.idle_set_mut(kind).contains(id))
                .collect();
            movable.sort_unstable();
            let mut ops = ops;
            for of in movable.chunk_by(|a, b| a.0 == b.0) {
                ops.push(ShardMutation::UnpinPages {
                    kind: of[0].0,
                    pages: of.iter().map(|&(_, id)| id).collect(),
                    mode: UnpinMode::Movable,
                });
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

        let applied = apply_for(engine, mutations, &records_of(submission)).map(|(later, off)| {
            n_alloc = n_alloc.saturating_sub(off);
            self.put_back(later);
        });
        if let Err(err) = applied {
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
                    standing_rows = cur_max_tokens,
                    %planner,
                    shared = %shared_line(),
                    shard_pinned = self.pinned_pages.load(Ordering::Relaxed),
                    shard_target = self.target_capacity_pages(),
                    "vm flush refused"
                );
            }
            // Roll back unsent ops, unpinned tracking, and budget state so retries
            // never lose earlier AllocPages/UnpinPages/FreePages or budget updates.
            let mut s = self.state.lock().unwrap();
            // What was stated movable is stated again as it stands then.
            saved_ops.retain(|op| match op {
                ShardMutation::UnpinPages {
                    kind,
                    pages,
                    mode: UnpinMode::Movable,
                } => {
                    s.movable.extend(pages.iter().map(|&id| (*kind, id)));
                    false
                }
                _ => true,
            });
            if !s.movable.is_empty() {
                self.has_pending.store(true, Ordering::Release);
            }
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

    /// Whether the shard's budget moves with something no fire tells it: a
    /// yield to the system's pressure, or its host's room. Where it does
    /// not, an idle shard is left asleep.
    fn budget_moves_alone(&self) -> bool {
        let yields = (self.state.lock().unwrap().last_applied_budget)
            .is_some_and(|(_, yield_ratio)| yield_ratio > 0.0);
        yields || self.host_room_stated.load(Ordering::Acquire)
    }

    /// Whether no fire went since this was last asked: each looks at the
    /// budget itself.
    fn idle(&self) -> bool {
        !self.fired.swap(false, Ordering::Relaxed)
    }

    /// What a fire does for the budget, with none to do it: the queued
    /// unpins reach the shard (what a finished request left is idle there
    /// only then), a budget a policy moved or a lapsed lease left is applied,
    /// and the shard ticks ([`ShardMutation::TickBudget`]).
    pub fn look_at_budget(&self, engine: &mut ShardGroup) -> Result<()> {
        if !engine.supports_vm_memory() {
            return Ok(());
        }
        // A need refused room here waits for its own fire; the budget is
        // looked at all the same.
        let flushed = self.flush_pending_ops(engine, &HashSet::new());
        let mut ops = Vec::with_capacity(2);
        let mut seen = self.last_budget_gen.load(Ordering::Acquire);
        if crate::policy::budgets::needs_poll(seen) {
            let mut s = self.state.lock().unwrap();
            if let Some(eff) =
                crate::policy::budgets::poll_change(&mut seen, &mut s.last_applied_budget)
            {
                ops.push(ShardMutation::UpdateBudget {
                    device_bytes: eff.device_bytes,
                    yield_ratio: eff.yield_ratio,
                });
                self.budget_ops.fetch_add(1, Ordering::Relaxed);
            }
            self.last_budget_gen.store(seen, Ordering::Release);
        }
        ops.push(ShardMutation::TickBudget);
        // A budget the shard could not come down to stands there, and its
        // ticks try again.
        engine.apply_vm_batch(ops)?;
        flushed.map(|_| ())
    }

    /// Queues `ops` ahead of what was queued since they were taken.
    fn put_back(&self, mut ops: Vec<ShardMutation>) {
        if ops.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        ops.append(&mut s.ops);
        s.ops = ops;
        self.has_pending.store(true, Ordering::Release);
    }

    /// Flushes any queued mutations immediately (without a `FrameSubmission`), e.g.
    /// after active-pin debt preemption enqueues `UnpinPages { mode: Preserve }`.
    ///
    /// `named` are the records what follows the flush reads or writes: refused
    /// room for another, a later fire's, it goes again without that one, which
    /// waits as [`Self::flush_before_fire`] has it wait. One request's pin or
    /// snapshot is not refused for a record another's decode waits on.
    pub fn flush_pending_ops(
        &self,
        engine: &mut ShardGroup,
        named: &HashSet<u32>,
    ) -> Result<usize> {
        if !self.has_pending.load(Ordering::Acquire) || !engine.supports_vm_memory() {
            return Ok(0);
        }
        let mut ops = {
            let mut s = self.state.lock().unwrap();
            self.has_pending
                .store(!s.movable.is_empty(), Ordering::Release);
            s.take_ops(&[])
        };
        cancel_freed_allocs(&mut ops);
        let (reclaim, rest) = split_independent_reclaim(ops);
        let mut ordered = Vec::with_capacity(reclaim.len() + rest.len());
        ordered.extend(reclaim);
        ordered.extend(rest);
        let count = ordered.len();
        if count > 0 {
            let backup = ordered.clone();
            match apply_for(engine, ordered, named) {
                Ok((later, _)) => self.put_back(later),
                Err(err) => {
                    self.put_back(backup);
                    return Err(err);
                }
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
            let mut ops = s.take_ops(&[]);
            cancel_freed_allocs(&mut ops);
            let (reclaim, rest) = split_independent_reclaim(ops);
            s.ops = rest;
            self.has_pending.store(s.pending(), Ordering::Release);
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

#[cfg(test)]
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
        "{room:?} used_state_chunks={} records_available={}",
        shared.used_state_chunks(),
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
    if let Err(error) = t.flush_pending_ops(engine, &HashSet::new()) {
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

pub fn flush_pending_ops(
    engine_idx: usize,
    engine: &mut ShardGroup,
    named: &HashSet<u32>,
) -> Result<usize> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(0);
    };
    t.flush_pending_ops(engine, named)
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

pub fn look_at_budget(engine_idx: usize, engine: &mut ShardGroup) -> Result<()> {
    let Some(t) = tracker(engine_idx) else {
        return Ok(());
    };
    t.look_at_budget(engine)
}

/// Has `engine_idx`'s shards look at their budget while no fire does: each
/// [`IDLE_LOOK`] where it moves by itself, else once a policy or a lease
/// moves it. Ends with the load.
pub(crate) fn watch_budget(engine_idx: usize) {
    let Some(watched) = tracker(engine_idx).map(|t| Arc::downgrade(&t)) else {
        return;
    };
    crate::rt::spawn(async move {
        loop {
            let current = || {
                let t = watched.upgrade()?;
                tracker(engine_idx)
                    .is_some_and(|now| Arc::ptr_eq(&now, &t))
                    .then_some(t)
            };
            let Some(t) = current() else { return };
            let (seen, alone) = (
                t.last_budget_gen.load(Ordering::Acquire),
                t.budget_moves_alone(),
            );
            drop(t);
            let moved = crate::policy::budgets::until_poll(seen);
            if alone {
                let _ = crate::rt::time::timeout(IDLE_LOOK, moved).await;
            } else {
                moved.await;
            }
            let Some(t) = current() else { return };
            let idle = t.idle();
            drop(t);
            if !idle {
                // The fires look; a move they have yet to see is theirs.
                crate::rt::time::sleep(IDLE_LOOK).await;
                continue;
            }
            if let Err(error) = crate::scheduler::look_at_budget(engine_idx).await {
                tracing::warn!(engine = engine_idx, %error, "an idle engine could not look at its memory budget");
                crate::rt::time::sleep(IDLE_LOOK).await;
            }
        }
    });
}

/// How long an idle engine whose budget moves by itself leaves it unread.
const IDLE_LOOK: std::time::Duration = std::time::Duration::from_secs(1);

pub(crate) fn reset() {
    trackers().write().unwrap().clear();
}

#[cfg(test)]
pub(crate) mod tests {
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
        /// The pages and records it has room for, and those that lie there:
        /// what a batch took before the op refused stays, as a shard's does.
        room: usize,
        held: HashSet<(PageKind, u32)>,
        card: Option<Arc<Mutex<Card>>>,
    }

    /// What a shard's card holds: an op takes all of its room or none, what
    /// is unpinned lies below, and what never lay here is not pinned.
    #[derive(Default)]
    pub(crate) struct Card {
        pub(crate) room: usize,
        pub(crate) held: HashSet<(PageKind, u32)>,
        pub(crate) below: HashSet<(PageKind, u32)>,
    }

    impl Card {
        fn takes(&mut self, op: &ShardMutation) -> Result<()> {
            let ids = |kind: PageKind, pages: &[u32]| -> Vec<_> {
                pages.iter().map(|&id| (kind, id)).collect()
            };
            match op {
                ShardMutation::AllocPages { kind, pages }
                | ShardMutation::PinPages { kind, pages } => {
                    let pin = matches!(op, ShardMutation::PinPages { .. });
                    let mut new = ids(*kind, pages);
                    new.retain(|id| !self.held.contains(id));
                    if let Some(&(_, id)) = new.iter().find(|id| self.below.contains(id) != pin) {
                        return Err(Error::NotResident { kind: "Kv", id });
                    }
                    if self.held.len() + new.len() > self.room {
                        return Err(Error::Exhausted {
                            resource: "kv_pages",
                            wanted: 1,
                            available: 0,
                        });
                    }
                    self.below.retain(|id| !new.contains(id));
                    self.held.extend(new);
                }
                ShardMutation::UnpinPages { kind, pages, .. } => {
                    for id in ids(*kind, pages) {
                        if self.held.remove(&id) {
                            self.below.insert(id);
                        }
                    }
                }
                ShardMutation::FreePages { kind, pages } => {
                    for id in ids(*kind, pages) {
                        self.held.remove(&id);
                        self.below.remove(&id);
                    }
                }
                _ => {}
            }
            Ok(())
        }
    }

    impl RejectPinBackend {
        fn takes(&mut self, op: &ShardMutation) -> bool {
            match op {
                ShardMutation::AllocPages { kind, pages } => pages.iter().all(|&id| {
                    self.held.contains(&(*kind, id))
                        || self.held.len() < self.room && self.held.insert((*kind, id))
                }),
                ShardMutation::FreePages { kind, pages } => {
                    self.held.retain(|(k, id)| k != kind || !pages.contains(id));
                    true
                }
                _ => true,
            }
        }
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
                    beside_rows: 0,
                    prefill_lanes: 0,
                    max_readouts: 0,
                    max_plane_readouts: 0,
                    replayed_rows: 0,
                    dispatch_depth: 1,
                    max_images: 0,
                    max_patch_rows: 0,
                    max_clips: 0,
                    mask_bits: 0,
                },
                ports: PortMask::NONE,
                geometry: GeometryClass::Host,
                media_encode: false,
                rs_verbs: false,
                windowed_state: false,
                rs_snapshots: 0,
                picture_row_cuts: false,
                picture_ceilings: false,
                bidirectional_attention: false,
                adapter_attachments: false,
                has_lora: false,
                has_attn_page_mask: false,
                facts: poem_ir::Facts::default(),
                inputs: Vec::new(),
                classes: poem_ir::LaneClasses::default(),
                guest_cost: GuestCost::default(),
                frames_in_flight: 1,
                mixed_lanes: MixedLanes::default(),
                host_ops: HostOps::default(),
                ring_cells: None,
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
                cover_fingerprint: None,
                kernel_consensus_digest: None,
                committed_covers: Vec::new(),
                skips_measuring: true,
                measured_at_load: Vec::new(),
                asynchronous: false,
                disk_kv_tier: false,
                supports_programs: false,
                supports_channels: false,
                channel_hold_policy: ChannelHoldPolicy::None,
                supports_peers: false,
                supports_vm_memory: true,
                vm_packs_records: false,
                vm_swap_pages: 0,
                vm_host_chunks: 0,
                vm_disk_chunks: 0,
                shard_layout: None,
            })
        }
        fn apply(&mut self, ops: Vec<ShardMutation>) -> Result<ApplyAck> {
            let n = ops.len();
            for op in ops {
                if let Some(card) = &self.card {
                    card.lock().unwrap().takes(&op)?;
                } else if !self.takes(&op)
                    || self.reject_pin.load(Ordering::Acquire)
                        && matches!(
                            op,
                            ShardMutation::PinPages {
                                kind: PageKind::Kv,
                                ..
                            } | ShardMutation::AllocPages {
                                kind: PageKind::Record,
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

    pub(crate) fn open_mock_vm_group(
        reject_pin: bool,
    ) -> (ShardGroup, Arc<AtomicBool>, Arc<Mutex<Vec<ShardMutation>>>) {
        open_mock_vm_group_of(reject_pin, usize::MAX)
    }

    fn open_mock_vm_group_of(
        reject_pin: bool,
        room: usize,
    ) -> (ShardGroup, Arc<AtomicBool>, Arc<Mutex<Vec<ShardMutation>>>) {
        open_mock(reject_pin, room, None)
    }

    /// A shard over a card of `room` pages, and that card.
    pub(crate) fn open_card(room: usize) -> (ShardGroup, Arc<Mutex<Card>>) {
        let card = Arc::new(Mutex::new(Card {
            room,
            ..Card::default()
        }));
        (open_mock(false, 0, Some(Arc::clone(&card))).0, card)
    }

    fn open_mock(
        reject_pin: bool,
        room: usize,
        card: Option<Arc<Mutex<Card>>>,
    ) -> (ShardGroup, Arc<AtomicBool>, Arc<Mutex<Vec<ShardMutation>>>) {
        let reject = Arc::new(AtomicBool::new(reject_pin));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut group = ShardGroup::solo(Shard::local(Box::new(RejectPinBackend {
            reject_pin: Arc::clone(&reject),
            seen: Arc::clone(&seen),
            room,
            held: HashSet::new(),
            card,
        })));
        let req = LoadRequest {
            trace: poem_ir::Trace {
                name: "test".into(),
                platform: poem_ir::Platform::Cuda,
                params: Vec::new(),
                caches: Vec::new(),
                banks: Vec::new(),
                drafting: Default::default(),
                token_rows: Vec::new(),
                patches: None,
                ragged_axes: Vec::new(),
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
            contract: None,
        };
        let _ = group.load(req).expect("open mock vm group");
        (group, reject, seen)
    }

    /// With no fire, a look hands the shard what a finished request left
    /// idle and then ticks its budget; a floor or a lease moved since is
    /// applied first, once. An engine whose budget moves with nothing is not
    /// looked at by the clock, and one that fires is left to its fires.
    #[test]
    fn an_idle_shard_looks_at_its_budget_with_no_fire() {
        let _lock = crate::policy::budgets::TEST_LOCK.lock();
        crate::policy::budgets::set_static_floor(None, 0.0);
        let tracker = VmTracker::new(64);
        let (mut engine, _, seen) = open_mock_vm_group(false);
        tracker.note_alloc(PageKind::Kv, &[1, 2]);
        tracker
            .flush_before_fire(&mut engine, &fire_over(&[1, 2]))
            .unwrap();
        assert!(!tracker.idle(), "it fired");
        assert!(tracker.idle() && !tracker.budget_moves_alone());

        crate::policy::budgets::set_static_floor(None, 1.0);
        tracker.note_unpin(PageKind::Kv, &[1, 2], UnpinMode::Droppable);
        for budgets in [1, 0] {
            seen.lock().unwrap().clear();
            tracker.look_at_budget(&mut engine).unwrap();
            let seen = seen.lock().unwrap();
            let at = |of: fn(&ShardMutation) -> bool| seen.iter().filter(|op| of(op)).count();
            assert_eq!(
                at(|op| matches!(op, ShardMutation::UnpinPages { .. })),
                budgets
            );
            assert_eq!(
                at(|op| matches!(op, ShardMutation::UpdateBudget { .. })),
                budgets
            );
            assert!(matches!(seen.last(), Some(ShardMutation::TickBudget)));
        }
        assert!(tracker.budget_moves_alone() && tracker.idle());
        crate::policy::budgets::set_static_floor(
            None,
            crate::policy::budgets::DEFAULT_STATIC_YIELD_RATIO,
        );
    }

    /// While a need is short of a segment the device refused, it is asked at
    /// once, after 1, 2, 4 and 8 s and each 8 s; from 1 s again once it
    /// backed one or nobody was short for a while; never twice at a time.
    #[test]
    fn a_refused_segment_is_asked_for_again_ever_more_rarely() {
        let began = crate::rt::Instant::now();
        let mut ask = AskAgain::default();
        // Asked each 100 ms from `from` for `span` s, answered at once: the
        // seconds it was due at.
        let due = |ask: &mut AskAgain, from: u64, span: u64| -> Vec<u64> {
            (from * 10..=(from + span) * 10)
                .filter(|tenth| {
                    let due = ask.due(began + std::time::Duration::from_millis(tenth * 100));
                    ask.out = false;
                    due
                })
                .map(|tenth| tenth / 10 - from)
                .collect()
        };
        assert!(due(&mut ask, 0, 10).is_empty(), "none was refused");
        ask.stated(Some(5));
        assert_eq!(due(&mut ask, 0, 32), [0, 1, 3, 7, 15, 23, 31]);
        ask.stated(Some(5));
        assert!(due(&mut ask, 32, 5).is_empty(), "stated again, none backed");
        ask.stated(Some(6));
        assert_eq!(due(&mut ask, 38, 3), [0, 1, 3], "it backed one");
        assert_eq!(due(&mut ask, 3600, 3), [0, 1, 3], "quiet for an hour");
        assert!(ask.due(began + std::time::Duration::from_secs(7200)));
        assert!(
            !ask.due(began + std::time::Duration::from_secs(7300)),
            "unanswered"
        );
    }

    /// The pages the shard was told may lie on the host.
    fn stated_movable(seen: &Mutex<Vec<ShardMutation>>) -> Vec<u32> {
        (std::mem::take(&mut *seen.lock().unwrap()).into_iter())
            .flat_map(|op| match op {
                ShardMutation::UnpinPages {
                    pages,
                    mode: UnpinMode::Movable,
                    ..
                } => pages,
                _ => Vec::new(),
            })
            .collect()
    }

    fn fire_over(pages: &[u32]) -> FrameSubmission {
        let mut lane = Lane::default();
        lane.tables
            .push((::engine::chunk::ShapeId(0), pages.to_vec()));
        FrameSubmission {
            steps: vec![Step {
                lanes: vec![lane],
                ..Step::default()
            }],
            cleared: ::engine::fire::TOP_RUNG,
        }
    }

    /// A decode step whose lane replays more buffered rows than its own rung
    /// lays scratch for asks the shard for the rung that does.
    #[test]
    fn a_step_asks_the_rung_that_holds_its_replay() {
        let rung = |rows: u64| ::engine::RungReplay {
            own_max: None,
            carried_max: None,
            scratch: ::engine::ScratchBytes {
                slot_bytes: vec![256],
                lane_bytes: 0,
                lane_cap: None,
                room_bytes: rows * 256 + 256,
                pad: 256,
            },
        };
        let chunks = ::engine::chunk::ChunkFacts {
            act_chunks: vec![(32, 1), (64, 2), (256, 3)],
            act_replay: vec![rung(32), rung(64), rung(256)],
            ..Default::default()
        };
        let tracker = VmTracker::new(32).over(&chunks);
        let (mut engine, _, seen) = open_mock_vm_group(false);
        let mut asked = |replayed: u32| {
            let mut fire = fire_over(&[1]);
            let lane = &mut fire.steps[0].lanes[0];
            lane.tokens = vec![7];
            lane.replay_stated = Some(::engine::LaneReplay {
                replayed,
                one_run: true,
            });
            seen.lock().unwrap().clear();
            tracker.flush_before_fire(&mut engine, &fire).unwrap();
            seen.lock().unwrap().iter().find_map(|op| match op {
                ShardMutation::EnsureFireTokens(tokens) => Some(*tokens),
                _ => None,
            })
        };
        assert_eq!(asked(31), None, "the first rung holds 32 rows");
        assert_eq!(asked(40), Some(64));
        assert_eq!(asked(100), Some(256));
    }

    /// A page is stated movable while it is idle and no longer: one a fire
    /// takes up again before the statement leaves is not unpinned under it,
    /// nor is one taken up between a refused flush and the next.
    #[test]
    fn a_page_taken_up_again_is_not_stated_movable() {
        let kind = PageKind::Kv;
        let tracker = VmTracker::new(64);
        let (mut engine, reject, seen) = open_mock_vm_group(false);
        let pages = [1, 2, 3, 4];
        tracker.note_alloc(kind, &pages);
        tracker.note_movable(kind, &pages);
        tracker.note_unpin(kind, &pages, UnpinMode::Droppable);
        tracker
            .flush_before_fire(&mut engine, &fire_over(&[9]))
            .unwrap();
        assert!(stated_movable(&seen).is_empty(), "none was idle when noted");

        tracker.note_movable(kind, &pages);
        // A lookup adopts page 2, and a fire reads page 1 in a flush refused.
        let pins = tracker.try_repin_local_or_build_ops(kind, &[2]);
        tracker.apply_vm_pins(&mut engine, pins).unwrap();
        reject.store(true, Ordering::Release);
        tracker.note_alloc(kind, &[50]);
        assert!(
            tracker
                .flush_before_fire(&mut engine, &fire_over(&[1, 50]))
                .is_err()
        );
        seen.lock().unwrap().clear();
        reject.store(false, Ordering::Release);
        // Page 3 is taken up before the retry.
        let pins = tracker.try_repin_local_or_build_ops(kind, &[3]);
        tracker.apply_vm_pins(&mut engine, pins).unwrap();
        assert!(stated_movable(&seen).is_empty());
        tracker
            .flush_before_fire(&mut engine, &fire_over(&[1, 50]))
            .unwrap();
        assert_eq!(stated_movable(&seen), vec![4]);
    }

    /// Every owner's tiers.
    struct Row(u8);

    impl crate::policy::retention::Keys for Row {
        fn key_at(&self, _: Option<crate::planner::ProcessId>, _: u64) -> i64 {
            0
        }
        fn cache_tiers_at(&self, _: Option<crate::planner::ProcessId>, _: u64) -> u8 {
            self.0
        }
    }

    /// A page of `token`s sealed and kept by a set since let go: its id and
    /// its key.
    fn one_kept_page(
        store: &mut KvStore,
        token: u32,
    ) -> (u32, Vec<crate::store::kv::hash::Hash256>) {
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
        let slots = store.slot_hashes(ws, 0, &[token; 16], 16).unwrap().unwrap();
        let keys = store.page_keys(ws, 0, &slots, 16).unwrap().unwrap();
        store.seal_rows(ws, 0, &slots, 16, &[]).unwrap();
        store.keep_checkpoint(ws, 1, None);
        store.release_working_set(ws, seq);
        (page, keys)
    }

    /// Idle cache its row lets on the host gives back its device room when
    /// the runtime is short, and is still found: a hit takes room for it
    /// first, and only as much as was granted. One the shard dropped is
    /// found no more, and frees no room twice. Under a row of the device
    /// alone it goes, as before.
    #[test]
    fn idle_cache_set_aside_gives_its_room_and_is_found_again() {
        use crate::policy::retention::{DEVICE, HOST};
        let tracker = Arc::new(VmTracker::new(64));
        let mut store = KvStore::new(4, [7u8; 32]);
        store.attach_vm_tracker(Arc::clone(&tracker));
        let (_, first) = one_kept_page(&mut store, 100);
        let (second_page, second) = one_kept_page(&mut store, 200);
        assert_eq!(store.available_pages(), 2);

        assert_eq!(store.reclaim_cache(2, Row(DEVICE | HOST)), 2);
        assert_eq!(store.available_pages(), 4, "their room went back");
        assert_eq!(store.reclaim_cache(1, Row(DEVICE | HOST)), 0);
        assert!(store.cached_run(&first).is_empty(), "no hit maps it yet");
        let run = store.cached_run_any_tier(&first);
        assert_eq!((run.len(), store.below_device(&run)), (1, 1));

        assert!(store.take_up(&run, &mut Vec::new()).unwrap().is_none());
        let mut granted = store.reserve_device_pages(1).unwrap();
        let pin = store.take_up(&run, &mut granted).unwrap().unwrap();
        assert!(granted.is_empty());
        assert_eq!(store.available_pages(), 3);
        let run = store.cached_run(&first);
        let (held, pins) = store.hold_run(&run).unwrap();
        assert_eq!(pins.len(), 1, "pinned on the shard before it is mapped");
        store.put_down(held);
        assert_eq!(store.reclaim_cache(1, Row(DEVICE | HOST)), 0, "held");
        store.put_down(pin);

        store.on_vm_evicted_pages(&[second_page]);
        assert!(store.cached_run_any_tier(&second).is_empty());
        assert_eq!(store.available_pages(), 3);

        assert_eq!(store.reclaim_cache(1, Row(DEVICE)), 1);
        assert!(store.cached_run_any_tier(&first).is_empty());
        assert_eq!(store.available_pages(), 4);
    }

    /// Whether idle cache may lie on the host is its row's to say: under
    /// `[device]` nothing is stated and it is dropped for room as before;
    /// a row that lets it there is acted on though it comes after the set
    /// was let go.
    #[test]
    fn a_device_only_row_leaves_idle_cache_droppable() {
        use crate::policy::retention::{DEVICE, HOST};
        let tracker = Arc::new(VmTracker::new(64));
        let mut store = KvStore::new(16, [7u8; 32]);
        store.attach_vm_tracker(Arc::clone(&tracker));
        let (page, _) = one_kept_page(&mut store, 100);

        let (mut engine, _, seen) = open_mock_vm_group(false);
        store.restate_movable(&Row(DEVICE));
        tracker
            .flush_before_fire(&mut engine, &fire_over(&[60]))
            .unwrap();
        assert!(stated_movable(&seen).is_empty());
        store.restate_movable(&Row(DEVICE | HOST));
        tracker
            .flush_before_fire(&mut engine, &fire_over(&[60]))
            .unwrap();
        assert_eq!(stated_movable(&seen), vec![page]);
    }

    /// A fire goes though the pool has no room for a record a later fire
    /// reads, which is asked for again until its own fire, and that one is
    /// refused without it: a clip's decode, submitted behind 50 steps, had
    /// the next step refused and the request failed (Wan2 1.3B under 20 GiB).
    #[test]
    fn a_later_fires_record_refuses_no_fire_before_it() {
        let tracker = VmTracker::new(64);
        let (mut engine, reject, seen) = open_mock_vm_group(true);
        let record = [7];
        let laid = |seen: &Mutex<Vec<ShardMutation>>| {
            let alloc = ShardMutation::AllocPages {
                kind: PageKind::Record,
                pages: record.to_vec(),
            };
            seen.lock().unwrap().contains(&alloc)
        };
        tracker.note_alloc(PageKind::Kv, &[1]);
        tracker.note_alloc(PageKind::Record, &record);
        let step = fire_over(&[1]);
        tracker.flush_before_fire(&mut engine, &step).unwrap();
        tracker.flush_before_fire(&mut engine, &step).unwrap();
        assert!(!laid(&seen));

        let mut decode = fire_over(&[1]);
        decode.steps[0].lanes[0].record = ::engine::fire::LaneRecord::Pieces(vec![(
            ::engine::chunk::ShapeId(u32::MAX),
            vec![[7, 7]],
        )]);
        assert!(tracker.flush_before_fire(&mut engine, &decode).is_err());
        reject.store(false, Ordering::Release);
        tracker.flush_before_fire(&mut engine, &decode).unwrap();
        assert!(laid(&seen));
    }

    /// A chat put out before its pages and its record were placed asks no
    /// room: they are allocated as it comes back, beside a pin of what did lie
    /// on the card, and given back where that return is refused. What a flush
    /// refused had placed of them goes too.
    #[test]
    fn what_a_chat_put_out_never_had_placed_is_allocated_as_it_returns() {
        let (kv, record) = (PageKind::Kv, PageKind::Record);
        let tracker = VmTracker::new(64);
        let (mut engine, card) = open_card(4);
        let flush = |engine: &mut ShardGroup| tracker.flush_pending_ops(engine, &HashSet::new());
        let held = |ids: &[(PageKind, u32)]| {
            let card = card.lock().unwrap();
            assert_eq!(card.held, ids.iter().copied().collect());
        };
        tracker.note_alloc(kv, &[1]);
        flush(&mut engine).unwrap();
        // The record is placed and the pages behind it are not; a flush under
        // way holds the allocations as the chat is put out.
        tracker.note_alloc(record, &[7]);
        tracker.note_alloc(kv, &[2, 3, 4]);
        tracker.note_alloc(kv, &[9]);
        let named = HashSet::from([7]);
        assert!(tracker.flush_pending_ops(&mut engine, &named).is_err());
        held(&[(kv, 1), (record, 7)]);
        for (kind, ids) in [(kv, &[1, 2, 3, 4][..]), (record, &[7])] {
            tracker.note_unpin(kind, ids, UnpinMode::Preserve);
        }
        flush(&mut engine).unwrap();
        held(&[(kv, 9)]);
        assert_eq!(card.lock().unwrap().below, HashSet::from([(kv, 1)]));

        let back = || {
            [(kv, &[1, 2, 3, 4][..]), (record, &[7])].map(|(kind, ids)| ShardMutation::PinPages {
                kind,
                pages: ids.to_vec(),
            })
        };
        // Refused, at the record or at the pin behind it.
        for room in [4, 5] {
            card.lock().unwrap().room = room;
            assert!(tracker.apply_vm_pins(&mut engine, back().to_vec()).is_err());
            held(&[(kv, 9)]);
            assert!(tracker.is_unplaced(kv, 2) && tracker.is_unplaced(record, 7));
        }
        card.lock().unwrap().room = 6;
        tracker.apply_vm_pins(&mut engine, back().to_vec()).unwrap();
        held(&[(kv, 1), (kv, 2), (kv, 3), (kv, 4), (kv, 9), (record, 7)]);
        assert!(!tracker.is_unplaced(kv, 2));
        // Placed now, it lies below as any other put out.
        tracker.note_unpin(kv, &[2], UnpinMode::Preserve);
        flush(&mut engine).unwrap();
        assert!(card.lock().unwrap().below.contains(&(kv, 2)));
    }

    /// What a queued copy writes or reads keeps its place, and so does idle
    /// cache; an id given back and taken anew is a new page.
    #[test]
    fn what_holds_or_is_to_hold_bytes_is_not_taken_for_unplaced() {
        let kind = PageKind::Kv;
        let pages = |ids: &[u32]| ids.to_vec();
        let alloc = |ids: &[u32]| ShardMutation::AllocPages {
            kind,
            pages: pages(ids),
        };
        let unpin = |ids: &[u32], mode| ShardMutation::UnpinPages {
            kind,
            pages: pages(ids),
            mode,
        };
        let free = |ids: &[u32]| ShardMutation::FreePages {
            kind,
            pages: pages(ids),
        };
        let copy = ShardMutation::ClonePages {
            kind,
            pairs: vec![(1, 2)],
        };
        let kept = UnpinMode::Preserve;
        let mut ops = vec![alloc(&[1, 2, 3]), copy.clone(), unpin(&[1, 2, 3], kept)];
        assert_eq!(leave_unplaced(&mut ops, &[]), HashSet::from([(kind, 3)]));
        cancel_freed_allocs(&mut ops);
        let left = [alloc(&[1, 2]), copy, free(&[3]), unpin(&[1, 2], kept)];
        assert_eq!(ops, left);

        let cache = vec![alloc(&[1]), unpin(&[1], UnpinMode::Droppable)];
        let mut ops = cache.clone();
        assert!(leave_unplaced(&mut ops, &[]).is_empty());
        assert_eq!(ops, cache);

        // Named by the fire at hand; and let go and taken anew.
        let mut ops = vec![alloc(&[1]), unpin(&[1], kept)];
        let named = ops.clone();
        assert!(leave_unplaced(&mut ops, &[1]).is_empty());
        assert_eq!(ops, named);
        ops.extend([free(&[1]), alloc(&[1])]);
        assert!(leave_unplaced(&mut ops, &[]).is_empty());

        let tracker = VmTracker::new(64);
        let (mut engine, card) = open_card(1);
        let mut flush = || tracker.flush_pending_ops(&mut engine, &HashSet::new());
        tracker.note_alloc(kind, &[1]);
        tracker.note_unpin(kind, &[1], kept);
        flush().unwrap();
        assert!(tracker.is_unplaced(kind, 1));
        tracker.note_free(kind, &[1]);
        assert!(!tracker.is_unplaced(kind, 1));
        tracker.note_alloc(kind, &[1]);
        flush().unwrap();
        assert_eq!(card.lock().unwrap().held.len(), 1);
    }

    /// Records of later fires, taken ahead of the page this fire reads, give
    /// their room back to it.
    #[test]
    fn a_later_fires_record_keeps_no_room_a_fire_was_refused() {
        let tracker = VmTracker::new(64);
        let (mut engine, _, seen) = open_mock_vm_group_of(false, 2);
        tracker.note_alloc(PageKind::Record, &[7, 8]);
        tracker.note_alloc(PageKind::Kv, &[1]);
        tracker
            .flush_before_fire(&mut engine, &fire_over(&[1]))
            .unwrap();
        tracker.note_free(PageKind::Kv, &[1]);
        tracker
            .flush_pending_ops(&mut engine, &HashSet::new())
            .unwrap();
        let laid = ShardMutation::AllocPages {
            kind: PageKind::Record,
            pages: vec![7, 8],
        };
        assert_eq!(seen.lock().unwrap().last(), Some(&laid));
    }

    /// While one request's decode waits for room, another's pin and snapshot
    /// go; what names the record that waits is refused, until there is room.
    #[test]
    fn a_record_one_request_waits_for_refuses_nothing_of_another() {
        let tracker = VmTracker::new(64);
        let (mut engine, _, seen) = open_mock_vm_group_of(false, 3);
        let (theirs, own) = (7, 3);
        tracker.note_alloc(PageKind::Kv, &[1, 2]);
        tracker.note_alloc(PageKind::Record, &[own]);
        tracker.note_alloc(PageKind::Record, &[theirs]);
        let step = fire_over(&[1]);
        tracker.flush_before_fire(&mut engine, &step).unwrap();

        let pin = ShardMutation::PinPages {
            kind: PageKind::Kv,
            pages: vec![2],
        };
        tracker
            .apply_vm_pins(&mut engine, vec![pin.clone()])
            .unwrap();
        assert_eq!(seen.lock().unwrap().last(), Some(&pin));
        let snapshot = |id: u32| records_among([(PageKind::Record, &[id][..])]);
        tracker
            .flush_pending_ops(&mut engine, &snapshot(own))
            .unwrap();
        let waits = tracker.flush_pending_ops(&mut engine, &snapshot(theirs));
        assert!(matches!(waits, Err(Error::Exhausted { .. })));

        tracker.note_free(PageKind::Kv, &[1]);
        tracker
            .flush_pending_ops(&mut engine, &snapshot(theirs))
            .unwrap();
        let laid = ShardMutation::AllocPages {
            kind: PageKind::Record,
            pages: vec![theirs],
        };
        assert_eq!(seen.lock().unwrap().last(), Some(&laid));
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
            store.seal_rows(ws, 0, &slots, 16, &[]).unwrap();
            store.keep_checkpoint(ws, 1, None);
            store.release_working_set(ws, 1);
            assert_eq!(store.cached_run(&keys).len(), 1);
            (page, keys)
        };

        let kind = PageKind::Kv;
        let (mut engine, reject, seen) = open_mock_vm_group(true);
        tracker.note_alloc(kind, &[page]);
        tracker.note_unpin(kind, &[page], UnpinMode::Droppable);
        tracker
            .flush_pending_ops(&mut engine, &HashSet::new())
            .unwrap();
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
        tracker
            .flush_pending_ops(&mut engine, &HashSet::new())
            .unwrap();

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
            cleared: ::engine::fire::TOP_RUNG,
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
        tracker
            .flush_pending_ops(&mut engine, &HashSet::new())
            .unwrap();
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
        tracker
            .flush_pending_ops(&mut engine, &HashSet::new())
            .unwrap();
        assert!(seen.lock().unwrap().contains(&ShardMutation::UnpinPages {
            kind: record,
            pages: vec![record_page],
            mode: UnpinMode::Droppable,
        }));
    }

    mod guest_take;
}
