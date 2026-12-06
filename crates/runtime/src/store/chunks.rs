//! The stores' slot ids, taken from [`SlotPool`]s.
//!
//! An engine states one shared pool as chunks ([`ChunkFacts`]). Stores
//! registered without one (`registry::register_model_with_swap`) keep
//! *pinned* pools: a run of chunks of their own, one slot a chunk. Each such
//! run is one [`ShapePool`]: a `SlotPool` of one shape whose chunk `c` is
//! the store's id `base + c`. A `SlotPool` opens its lowest free chunk first,
//! as the stores' own pools did, so the ids handed to the engine are the
//! ones it was handed before.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use crate::policy::pressure::{Bytes, Meter, Tier};
use crate::store::registry;

use ::engine::chunk::{ChunkFacts, SlotKind};

use super::kv::page_table::WorkingSetId;
use super::pool::PoolId;
use super::shared::{Shared, SharedPool, TokenShape};
use super::slots::{Demand, Holder, ShapeId, ShapeKind, Slot, SlotPool, SlotPoolFacts, SlotShape};

/// The holder a store's own allocations are taken under: the store's
/// table, which refcounts them, holds each id it hands out.
pub const STORE: Holder = Holder::WorkingSet(u64::MAX);

/// Where a [`ShapePool`]'s ids come from.
#[derive(Clone, Debug)]
enum Backing {
    /// A pinned shape's own pool: id `base + c` is chunk `c`.
    Own(Box<SlotPool>),
    /// A list or ring shape of an engine's shared pool: an id is the slot
    /// ref, and the null chunk's ref 0 is never handed out.
    Shape(Shared, ShapeId),
    /// The fixed records of an engine's shared pool: id `base + r` is
    /// record `r`, a slot of every fixed shape for each of its pieces.
    Records(Shared),
}

/// Unbounded logical ID allocator paired with bounded `SharedPool` device credits,
/// allowing suspended working sets to retain their logical IDs in `VmPool` while
/// releasing active-pin credits for new requests.
#[derive(Clone, Debug, Default)]
struct VmIdMap {
    next_id: u32,
    free_ids: Vec<u32>,
    /// Logical id (relative to `base`) -> borrowed `SharedPool` credit ref (`Some`)
    /// while resident, or `None` while suspended (`Unpin(Preserve)`).
    live: std::collections::HashMap<u32, Option<u32>>,
    suspended_count: usize,
}

impl VmIdMap {
    fn starting_at(start: u32) -> Self {
        Self {
            next_id: start,
            ..Self::default()
        }
    }

    fn mint(&mut self, credit: u32) -> u32 {
        let lid = if let Some(id) = self.free_ids.pop() {
            id
        } else {
            let id = self.next_id;
            self.next_id = self.next_id.checked_add(1).expect("logical vm id overflow");
            id
        };
        self.live.insert(lid, Some(credit));
        lid
    }
}

/// One store's ids of one shape: a pinned shape's own run (see the module
/// docs), or a shape of an engine's shared pool ([`super::shared`]).
#[derive(Clone, Debug)]
pub struct ShapePool<I> {
    slots: Backing,
    kind: ShapeKind,
    slot_bytes: u64,
    base: u32,
    /// The most ids that may be out: a shared pool's under its smallest
    /// rung ([`Self::capacity`] is what may be out now).
    capacity: u32,
    /// One past the highest id there may be.
    ids_end: u32,
    /// Ids let go, each batch waiting on the fire at its epoch.
    pending: Vec<(u64, Vec<I>)>,
    /// Optional Phase 0b logical VM `Pin`/`Unpin` tracker.
    vm: Option<(Arc<crate::store::vm::VmTracker>, ::engine::wire::PageKind)>,
    vm_ids: Option<VmIdMap>,
    id: PhantomData<I>,
}

/// The waiter a store's shortfall is recorded under in a shared pool, one a
/// store: the shape's id, the records' past every shape's.
fn waiter(backing: &Backing) -> u64 {
    match backing {
        Backing::Shape(_, shape) => u64::from(*shape),
        Backing::Own(_) | Backing::Records(_) => u64::MAX,
    }
}

impl<I: PoolId> ShapePool<I> {
    /// Calls `signal` each time this pool's ids come free, where they come
    /// from: its own slot pool, or the shared one it takes a shape of.
    pub fn set_room_signal(&self, signal: super::slots::RoomSignal, tier: super::slots::RoomTier) {
        match &self.slots {
            Backing::Own(pool) => pool.set_room_signal(signal, tier, Some(0)),
            Backing::Shape(shared, shape) => {
                shared
                    .lock()
                    .unwrap()
                    .pool()
                    .set_room_signal(signal, tier, Some(*shape));
            }
            Backing::Records(shared) => {
                shared
                    .lock()
                    .unwrap()
                    .pool()
                    .set_room_signal(signal, tier, None);
            }
        }
    }

    /// `capacity` ids from `base`, every one committed.
    pub fn new(kind: ShapeKind, slot_bytes: u64, base: u32, capacity: u32) -> Self {
        base.checked_add(capacity)
            .expect("pool id range overflows u32");
        let slots = SlotPool::new(SlotPoolFacts {
            chunk_bytes: slot_bytes,
            total_chunks: capacity,
            segment_chunks: 1,
            committed_segments: capacity,
            reserved_chunks: 0,
            shapes: vec![SlotShape {
                kind,
                slot_bytes,
                slots_per_chunk: 1,
            }],
            act_chunks: Vec::new(),
            span_on_demand: false,
            act_span: None,
        });
        Self {
            slots: Backing::Own(Box::new(slots)),
            kind,
            slot_bytes,
            base,
            capacity,
            ids_end: base + capacity,
            pending: Vec::new(),
            vm: None,
            vm_ids: None,
            id: PhantomData,
        }
    }

    /// The slot refs of `shared`'s per-token shape `shape` as ids. Its
    /// capacity is what the state chunks would hold of it alone; its ids run
    /// to every ref the pool's chunks could name.
    pub fn shared(shared: &Shared, shape: TokenShape) -> Self {
        Self::shared_from(shared, shape, 0)
    }

    /// [`Self::shared`] with id `base + r` naming slot ref `r`, for a store
    /// that numbers another pool's ids below them.
    pub fn shared_from(shared: &Shared, shape: TokenShape, base: u32) -> Self {
        let (kind, capacity, ids_end) = {
            let pool = shared.lock().unwrap();
            let slots = pool.pool();
            let kind = slots.shape(shape.pool).map_or(ShapeKind::List, |s| s.kind);
            let refs = |chunks: u32| {
                u32::try_from(u64::from(chunks) * u64::from(shape.slots_per_chunk))
                    .unwrap_or(u32::MAX)
            };
            let state = slots
                .total_chunks()
                .saturating_sub(slots.reserved_chunks())
                .saturating_sub(slots.act_chunks(0));
            (kind, refs(state), refs(slots.total_chunks()))
        };
        base.checked_add(ids_end)
            .expect("pool id range overflows u32");
        Self {
            slots: Backing::Shape(Arc::clone(shared), shape.pool),
            kind,
            slot_bytes: shape.slot_bytes,
            base,
            capacity,
            ids_end: base + ids_end,
            pending: Vec::new(),
            vm: None,
            vm_ids: None,
            id: PhantomData,
        }
    }

    /// `shared`'s fixed records as ids from `base`.
    pub fn records(shared: &Shared, base: u32) -> Self {
        let (capacity, slot_bytes) = {
            let pool = shared.lock().unwrap();
            let bytes = pool
                .fixed()
                .iter()
                .map(|shape| shape.slot_bytes * u64::from(shape.pieces))
                .sum();
            (pool.records_most(), bytes)
        };
        base.checked_add(capacity)
            .expect("pool id range overflows u32");
        Self {
            slots: Backing::Records(Arc::clone(shared)),
            kind: ShapeKind::Fixed,
            slot_bytes,
            base,
            capacity,
            ids_end: base + capacity,
            pending: Vec::new(),
            vm: None,
            vm_ids: None,
            id: PhantomData,
        }
    }

    /// Returns the backing `SlotPool`/`SharedPool` credit ref for logical `id`,
    /// or `None` when `id` is currently VM-suspended (holds no device credit) or
    /// outside this pool's base range.
    pub fn credit_ref(&self, id: I) -> Option<u32> {
        let rel = id.index().checked_sub(self.base)?;
        if let Some(vm_ids) = &self.vm_ids {
            vm_ids.live.get(&rel).copied().flatten()
        } else {
            Some(rel)
        }
    }

    /// The engine's slot refs id `id` names, by the engine's shape: one
    /// ref of a list shape, every piece of a record; none in a pinned
    /// pool, whose ids are the engine's own.
    pub fn slot_refs(&self, id: I) -> Vec<(::engine::chunk::ShapeId, Vec<u32>)> {
        let Some(at) = self.credit_ref(id) else {
            return Vec::new();
        };
        match &self.slots {
            Backing::Own(_) => Vec::new(),
            Backing::Shape(shared, shape) => shared
                .lock()
                .unwrap()
                .engine_shape(*shape)
                .map(|engine| vec![(engine, vec![at])])
                .unwrap_or_default(),
            Backing::Records(shared) => shared.lock().unwrap().record_refs(at),
        }
    }

    /// One past the highest id the pool may hand out.
    pub fn ids_end(&self) -> u32 {
        self.ids_end
    }

    /// The shared pool and its shape these ids are slot refs of; `None`
    /// for a pinned run or the records.
    pub fn shared_shape(&self) -> Option<(Shared, ShapeId)> {
        match &self.slots {
            Backing::Shape(shared, shape) => Some((Arc::clone(shared), *shape)),
            Backing::Own(_) | Backing::Records(_) => None,
        }
    }

    /// The shared pool backing this pool (for either `Shape` or `Records`).
    #[must_use]
    pub fn shared_pool(&self) -> Option<&Shared> {
        match &self.slots {
            Backing::Shape(shared, _) | Backing::Records(shared) => Some(shared),
            Backing::Own(_) => None,
        }
    }

    /// Attaches a Phase 0b logical VM `Pin`/`Unpin` tracker to this pool.
    ///
    /// For shared list/ring shapes (`Backing::Shape`), ref `0` is the reserved
    /// null-chunk sentinel (e.g. `pipeline::fire::rs::note_reads` treats `id == 0`
    /// as unmapped/null), so logical IDs start at `1` just like `SharedPool`.
    pub fn attach_vm(
        &mut self,
        tracker: Arc<crate::store::vm::VmTracker>,
        kind: ::engine::wire::PageKind,
    ) {
        let first_id = match self.slots {
            Backing::Shape(_, _) => 1,
            Backing::Own(_) | Backing::Records(_) => 0,
        };
        self.vm = Some((tracker, kind));
        self.vm_ids = Some(VmIdMap::starting_at(first_id));
    }

    /// Re-bases this pool's logical ID band `[base, base + width)` before any
    /// allocations occur (used by `RsStore` to give every sub-pool a strictly
    /// disjoint logical ID band well below `DISK_ROWS`).
    pub fn set_vm_band(&mut self, base: u32, width: u32) {
        debug_assert!(
            self.vm_ids.as_ref().is_none_or(|m| m.live.is_empty()),
            "set_vm_band must be called before any allocation"
        );
        self.base = base;
        self.ids_end = base.saturating_add(width);
    }

    /// Returns the number of logical IDs currently held in VM-suspended state.
    #[must_use]
    pub fn vm_suspended_count(&self) -> usize {
        self.vm_ids.as_ref().map_or(0, |m| m.suspended_count)
    }

    /// Suspends `ids` in VM mode: releases their device credits back to the
    /// backing credit pool while retaining their logical IDs in `VmPool` via
    /// `Unpin(Preserve)`. Returns the relative logical IDs that were unpinned.
    pub fn vm_suspend(&mut self, ids: &[I]) -> Vec<u32> {
        if ids.is_empty() {
            return Vec::new();
        }
        let (Some((tracker, kind)), Some(vm_ids)) = (&self.vm, &mut self.vm_ids) else {
            return Vec::new();
        };
        let mut credits = Vec::with_capacity(ids.len());
        let mut suspended_lids = Vec::with_capacity(ids.len());
        for &id in ids {
            let lid = id.index().saturating_sub(self.base);
            if let Some(slot @ Some(_)) = vm_ids.live.get_mut(&lid) {
                credits.push(slot.take().unwrap());
                vm_ids.suspended_count += 1;
                suspended_lids.push(lid);
            }
        }
        if !suspended_lids.is_empty() {
            tracker.note_unpin(*kind, &suspended_lids, ::engine::wire::UnpinMode::Preserve);
        }
        self.return_credits(&credits);
        suspended_lids
    }

    /// Transfers device credits from freshly granted temporary IDs `granted_dummy`
    /// onto previously suspended logical IDs `saved_ids`, cancelling the dummy
    /// pending allocs so only `PinPages`/`PinRecords` for `saved_ids` hits `VmPool`.
    pub fn vm_resume(&mut self, saved_ids: &[I], granted_dummy: Vec<I>) -> Vec<u32> {
        let (Some((tracker, kind)), Some(vm_ids)) = (&self.vm, &mut self.vm_ids) else {
            return Vec::new();
        };
        let mut dummy_lids = Vec::with_capacity(granted_dummy.len());
        let mut credits = Vec::with_capacity(granted_dummy.len());
        for dummy in granted_dummy {
            let dlid = dummy.index().saturating_sub(self.base);
            if let Some(Some(credit)) = vm_ids.live.remove(&dlid) {
                credits.push(credit);
                vm_ids.free_ids.push(dlid);
                dummy_lids.push(dlid);
            }
        }
        if !dummy_lids.is_empty() {
            tracker.cancel_pending_alloc(*kind, &dummy_lids);
        }
        let mut resumed = Vec::with_capacity(saved_ids.len());
        let mut credit_it = credits.into_iter();
        for &id in saved_ids {
            let lid = id.index().saturating_sub(self.base);
            if let Some(slot @ None) = vm_ids.live.get_mut(&lid)
                && let Some(credit) = credit_it.next()
            {
                *slot = Some(credit);
                vm_ids.suspended_count = vm_ids.suspended_count.saturating_sub(1);
                resumed.push(lid);
            }
        }
        let leftover: Vec<u32> = credit_it.collect();
        if !leftover.is_empty() {
            self.return_credits(&leftover);
        }
        resumed
    }

    /// Reverses `vm_resume` when `PinPages`/`PinRecords` fails on the shard:
    /// returns device credits to the backing pool while keeping `ids` suspended.
    pub fn vm_abort_resume(&mut self, ids: &[I]) {
        let Some(vm_ids) = &mut self.vm_ids else {
            return;
        };
        let mut credits = Vec::with_capacity(ids.len());
        for &id in ids {
            let lid = id.index().saturating_sub(self.base);
            if let Some(slot @ Some(_)) = vm_ids.live.get_mut(&lid) {
                credits.push(slot.take().unwrap());
                vm_ids.suspended_count += 1;
            }
        }
        self.return_credits(&credits);
    }

    fn return_credits(&mut self, credits: &[u32]) {
        if credits.is_empty() {
            return;
        }
        match &mut self.slots {
            Backing::Own(pool) => {
                let slots: Vec<Slot> = credits
                    .iter()
                    .map(|&chunk| Slot { chunk, index: 0 })
                    .collect();
                pool.release(STORE, &slots, 0);
            }
            Backing::Shape(shared, shape) => {
                shared.lock().unwrap().give_refs(*shape, credits);
            }
            Backing::Records(shared) => {
                shared.lock().unwrap().give_records(credits);
            }
        }
    }

    /// Returns the attached logical VM tracker, if any.
    #[must_use]
    pub fn vm_tracker(&self) -> Option<&Arc<crate::store::vm::VmTracker>> {
        self.vm.as_ref().map(|(t, _)| t)
    }

    /// Returns the VM `PageKind` attached to this pool, if any.
    #[must_use]
    pub fn vm_kind(&self) -> Option<::engine::wire::PageKind> {
        self.vm.as_ref().map(|(_, k)| *k)
    }

    /// Converts a VM-relative logical ID back into this pool's slot ID.
    #[must_use]
    pub fn slot_for_vm_id(&self, lid: u32) -> I {
        I::from_index(self.base.saturating_add(lid))
    }

    /// Marks `ids` as `UnpinMode::Droppable` on the attached VM tracker (idle cache).
    pub fn vm_unpin_droppable(&self, ids: &[I]) {
        if ids.is_empty() {
            return;
        }
        let Some((tracker, kind)) = &self.vm else {
            return;
        };
        let lids: Vec<u32> = ids
            .iter()
            .map(|id| id.index().saturating_sub(self.base))
            .collect();
        tracker.note_unpin(*kind, &lids, ::engine::wire::UnpinMode::Droppable);
    }

    /// Locally cancels unflushed droppable unpins for `ids`, returning synchronous
    /// `PinPages` ops for any IDs whose unpin was already flushed to the shard.
    pub fn vm_repin_or_ops(&self, ids: &[I]) -> Vec<::engine::wire::ShardMutation> {
        if ids.is_empty() {
            return Vec::new();
        }
        let Some((tracker, kind)) = &self.vm else {
            return Vec::new();
        };
        let lids: Vec<u32> = ids
            .iter()
            .map(|id| id.index().saturating_sub(self.base))
            .collect();
        tracker.try_repin_local_or_build_ops(*kind, &lids)
    }

    /// `n` ids from the partly filled chunks outside logical chunks
    /// `outside`, opening none ([`super::shared::SharedPool::take_refs_outside`]);
    /// `None` for a pool of no shared shape, or short of them.
    pub fn try_alloc_outside(
        &mut self,
        n: usize,
        outside: &std::collections::BTreeSet<u32>,
    ) -> Option<Vec<I>> {
        let (shared, shape) = self.shared_shape()?;
        let credits = shared
            .lock()
            .unwrap()
            .take_refs_outside(shape, n as u64, outside)?;
        let refs: Vec<u32> = if let Some(vm_ids) = &mut self.vm_ids {
            credits.into_iter().map(|c| vm_ids.mint(c)).collect()
        } else {
            credits
        };
        if let Some((tracker, kind)) = &self.vm {
            tracker.note_alloc(*kind, &refs);
        }
        Some(
            refs.into_iter()
                .map(|r| I::from_index(self.base + r))
                .collect(),
        )
    }

    /// Whether the ids are an engine's shared pool's.
    pub fn is_shared(&self) -> bool {
        !matches!(self.slots, Backing::Own(_))
    }

    fn slots_of(&self, ids: &[I]) -> Vec<Slot> {
        ids.iter()
            .filter_map(|&id| self.credit_ref(id).map(|chunk| Slot { chunk, index: 0 }))
            .collect()
    }

    /// The shared pool's slots `ids` name.
    fn shared_slots(&self, pool: &SharedPool, ids: &[I]) -> Vec<Slot> {
        match &self.slots {
            Backing::Shape(_, shape) => ids
                .iter()
                .filter_map(|&id| self.credit_ref(id).map(|c| pool.slot(*shape, c)))
                .collect(),
            Backing::Records(_) => ids
                .iter()
                .filter_map(|&id| self.credit_ref(id))
                .flat_map(|c| pool.record_slots(c))
                .collect(),
            Backing::Own(_) => unreachable!("a pinned pool's slots are its own"),
        }
    }

    /// Runs `f` on the slot pool `ids` live in, with their slots there.
    fn with_slots<T>(&mut self, ids: &[I], f: impl FnOnce(&mut SlotPool, Vec<Slot>) -> T) -> T {
        match &self.slots {
            Backing::Own(_) => {
                let slots = self.slots_of(ids);
                let Backing::Own(pool) = &mut self.slots else {
                    unreachable!()
                };
                f(pool, slots)
            }
            Backing::Shape(shared, _) | Backing::Records(shared) => {
                let shared = Arc::clone(shared);
                let mut pool = shared.lock().unwrap();
                let slots = self.shared_slots(&pool, ids);
                f(pool.pool_mut(), slots)
            }
        }
    }

    /// The `n` lowest free ids, ascending, or none when fewer than `n`
    /// stand free.
    pub fn try_alloc_n(&mut self, n: usize) -> Option<Vec<I>> {
        if self.vm_target_capacity().is_some() && n > self.available() {
            return None;
        }
        let credits: Vec<u32> = match &mut self.slots {
            Backing::Own(pool) => pool
                .acquire(STORE, 0, n as u64)
                .ok()?
                .into_iter()
                .map(|slot| slot.chunk)
                .collect(),
            Backing::Shape(shared, shape) => shared.lock().unwrap().take_refs(*shape, n as u64)?,
            Backing::Records(shared) => shared.lock().unwrap().take_records(n)?,
        };
        let refs: Vec<u32> = if let Some(vm_ids) = &mut self.vm_ids {
            credits.into_iter().map(|c| vm_ids.mint(c)).collect()
        } else {
            credits
        };
        if let Some((tracker, kind)) = &self.vm {
            tracker.note_alloc(*kind, &refs);
        }
        Some(
            refs.into_iter()
                .map(|r| I::from_index(self.base + r))
                .collect(),
        )
    }

    /// `ids` go back once the fire at `epoch` retires.
    pub fn recycle_after_epoch(&mut self, ids: Vec<I>, epoch: u64) {
        if !ids.is_empty() {
            tracing::debug!(
                target: "runtime::store::kv",
                epoch,
                ids = ?ids.iter().map(|id| id.index()).collect::<Vec<_>>(),
                "pool ids let go behind an epoch"
            );
            self.pending.push((epoch, ids));
        }
    }

    /// Keeps of `ids` those let go and still waiting on a fire's
    /// retirement.
    pub fn retain_pending(&self, ids: &mut std::collections::HashSet<I>)
    where
        I: std::hash::Hash + Eq,
    {
        if ids.is_empty() {
            return;
        }
        let pending: std::collections::HashSet<I> = self
            .pending
            .iter()
            .flat_map(|(_, batch)| batch.iter().copied())
            .collect();
        ids.retain(|id| pending.contains(id));
    }

    /// `ids`, which no fire has touched, go back now.
    pub fn release_reserved(&mut self, ids: Vec<I>) {
        self.give_back(&ids);
    }

    pub fn retire_through(&mut self, epoch: u64) {
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].0 <= epoch {
                let (_, ids) = self.pending.swap_remove(i);
                self.give_back(&ids);
            } else {
                i += 1;
            }
        }
    }

    fn give_back(&mut self, ids: &[I]) {
        if ids.is_empty() {
            return;
        }
        tracing::debug!(
            target: "runtime::store::kv",
            base = self.base,
            ids = ?ids.iter().map(|id| id.index()).collect::<Vec<_>>(),
            "pool ids given back"
        );
        if let (Some((tracker, kind)), Some(vm_ids)) = (&self.vm, &mut self.vm_ids) {
            let mut freed_lids = Vec::with_capacity(ids.len());
            let mut credits = Vec::with_capacity(ids.len());
            for &id in ids {
                let lid = id.index().saturating_sub(self.base);
                match vm_ids.live.remove(&lid) {
                    Some(Some(credit)) => {
                        credits.push(credit);
                        vm_ids.free_ids.push(lid);
                        freed_lids.push(lid);
                    }
                    Some(None) => {
                        vm_ids.suspended_count = vm_ids.suspended_count.saturating_sub(1);
                        vm_ids.free_ids.push(lid);
                        freed_lids.push(lid);
                    }
                    None => {}
                }
            }
            if !freed_lids.is_empty() {
                tracker.note_free(*kind, &freed_lids);
            }
            self.return_credits(&credits);
            return;
        }
        let credits: Vec<u32> = ids.iter().map(|id| id.index() - self.base).collect();
        if let Some((tracker, kind)) = &self.vm {
            tracker.note_free(*kind, &credits);
        }
        self.return_credits(&credits);
    }

    /// One past the highest offset still out.
    pub fn high_end(&self) -> u32 {
        let Backing::Own(pool) = &self.slots else {
            return self.capacity;
        };
        (0..self.capacity)
            .rev()
            .find(|&segment| pool.segments().used(segment) > 0)
            .map_or(0, |segment| segment + 1)
    }

    /// Free ids. A VM-backed pool enforces a single combined chunk budget across
    /// KV, RS records, RS buffers, and window buffers matching the shard's last
    /// stated `target_capacity_pages`, so KV and RS cannot overcommit together.
    pub fn available(&self) -> usize {
        let raw = self.raw_available();
        let Some((tracker, kind)) = self.vm.as_ref() else {
            return raw;
        };
        let target_kv = tracker.target_capacity_pages();
        if target_kv == 0 {
            return raw;
        }
        match (kind, &self.slots) {
            (::engine::wire::PageKind::Kv, Backing::Shape(shared, shape)) => {
                let combined_kv = shared.lock().unwrap().vm_kv_available_pages(*shape, target_kv);
                let by_kv_target =
                    raw.saturating_sub(self.raw_capacity().saturating_sub(target_kv) as usize);
                raw.min(by_kv_target).min(combined_kv)
            }
            (::engine::wire::PageKind::Kv, _) => {
                raw.saturating_sub(self.raw_capacity().saturating_sub(target_kv) as usize)
            }
            (::engine::wire::PageKind::Record, Backing::Records(shared)) => {
                let s = shared.lock().unwrap();
                let rem_chunks = s.vm_combined_free_chunks(target_kv);
                raw.min(s.records_fitting(rem_chunks) as usize)
            }
            (
                ::engine::wire::PageKind::RsBuffer | ::engine::wire::PageKind::WindowBuffer,
                Backing::Shape(shared, shape),
            ) => {
                let s = shared.lock().unwrap();
                let rem_chunks = s.vm_combined_free_chunks(target_kv);
                let partial = s.pool().partial_free(*shape);
                let combined = partial.saturating_add(u64::from(s.shape_slots_fitting(*shape, rem_chunks)));
                raw.min(usize::try_from(combined).unwrap_or(usize::MAX))
            }
            _ => raw,
        }
    }

    /// The slots this VM-backed pool can hand out under the shard's last stated
    /// `target_capacity_pages`: guest state and a trimmed budget take chunks
    /// beside KV/RS state, so both KV and RS pools must respect the reduced ceiling.
    fn vm_target_capacity(&self) -> Option<u32> {
        let (tracker, kind) = self.vm.as_ref()?;
        let target_kv = tracker.target_capacity_pages();
        if target_kv == 0 {
            return None;
        }
        match (kind, &self.slots) {
            (::engine::wire::PageKind::Kv, _) => Some(target_kv),
            (::engine::wire::PageKind::Record, Backing::Records(shared)) => {
                let s = shared.lock().unwrap();
                let chunks = s.kv_chunks_for_pages(target_kv);
                Some(s.records_fitting(chunks))
            }
            (
                ::engine::wire::PageKind::RsBuffer | ::engine::wire::PageKind::WindowBuffer,
                Backing::Shape(shared, shape),
            ) => {
                let s = shared.lock().unwrap();
                let chunks = s.kv_chunks_for_pages(target_kv);
                Some(s.shape_slots_fitting(*shape, chunks))
            }
            _ => None,
        }
    }

    fn raw_available(&self) -> usize {
        match &self.slots {
            Backing::Own(pool) => pool.available(0) as usize,
            Backing::Shape(shared, shape) => {
                shared.lock().unwrap().pool().available(*shape) as usize
            }
            Backing::Records(shared) => shared.lock().unwrap().records_available() as usize,
        }
    }

    /// Ids handed out. A shared pool's list or ring shape
    /// counts the slots held of it: its segments not yet committed are room
    /// it grows into, not ids out.
    pub fn out(&self) -> u32 {
        match &self.slots {
            Backing::Shape(shared, shape) => {
                let demand = shared.lock().unwrap().pool().shape_demand(*shape);
                u32::try_from(demand.live + demand.cached).unwrap_or(u32::MAX)
            }
            Backing::Own(_) | Backing::Records(_) => {
                self.capacity().saturating_sub(self.available() as u32)
            }
        }
    }

    /// Ids that may be out at once: a shared pool's under its current
    /// rung (a smaller rung's room counts once the rung is lowered).
    pub fn capacity(&self) -> u32 {
        let raw = self.raw_capacity();
        self.vm_target_capacity().map_or(raw, |target| raw.min(target))
    }

    fn raw_capacity(&self) -> u32 {
        match &self.slots {
            Backing::Own(_) => self.capacity,
            Backing::Shape(shared, shape) => shared
                .lock()
                .unwrap()
                .shape_capacity(*shape)
                .min(self.capacity),
            Backing::Records(shared) => shared.lock().unwrap().records_capacity(),
        }
    }

    pub fn base(&self) -> u32 {
        self.base
    }

    /// Whether `id` is one this pool may hand out: in a shared pool's
    /// shape, any slot ref of its chunks.
    pub fn owns(&self, id: I) -> bool {
        if let Some(vm_ids) = &self.vm_ids {
            return id
                .index()
                .checked_sub(self.base)
                .is_some_and(|rel| vm_ids.live.contains_key(&rel));
        }
        (self.base..self.ids_end).contains(&id.index())
    }

    pub fn contains(&self, id: I) -> bool {
        if let Some(vm_ids) = &self.vm_ids {
            return id
                .index()
                .checked_sub(self.base)
                .is_some_and(|rel| vm_ids.live.contains_key(&rel));
        }
        (self.base..self.base.saturating_add(self.capacity)).contains(&id.index())
    }

    pub fn kind(&self) -> ShapeKind {
        self.kind
    }

    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    /// Adds `holder`'s reference to ids the store holds: a cache entry or a
    /// snapshot keeping them. Dropped with [`Self::unshare`] before the
    /// store lets them go.
    pub fn share(&mut self, holder: Holder, ids: &[I]) {
        self.with_slots(ids, |pool, slots| pool.share(holder, &slots));
    }

    /// Drops `holder`'s reference again. An id holding no cache reference
    /// is passed over: the store's own count, not this, decides when an id
    /// goes, so a hold that went astray never stops a release.
    pub fn unshare(&mut self, holder: Holder, ids: &[I]) {
        self.with_slots(ids, |pool, slots| {
            let slots: Vec<Slot> = slots
                .into_iter()
                .filter(|&slot| {
                    let held = pool.refs(slot).1 > 0;
                    debug_assert!(held, "{slot:?} lets go a cache hold it never took");
                    held
                })
                .collect();
            if pool.held_by(&holder) >= slots.len() as u64 {
                pool.release(holder, &slots, 0);
            }
        });
    }

    /// The cache entries holding a reference on `id`.
    pub fn cache_refs(&self, id: I) -> u32 {
        match &self.slots {
            Backing::Own(pool) => self
                .credit_ref(id)
                .map_or(0, |chunk| pool.refs(Slot { chunk, index: 0 }).1),
            Backing::Shape(shared, _) | Backing::Records(shared) => {
                let pool = shared.lock().unwrap();
                self.shared_slots(&pool, &[id])
                    .first()
                    .map_or(0, |&slot| pool.pool().refs(slot).1)
            }
        }
    }

    /// Ids `holder` holds a reference on (slots, in a shared pool's records).
    pub fn held_by(&self, holder: &Holder) -> u64 {
        match &self.slots {
            Backing::Own(pool) => pool.held_by(holder),
            Backing::Shape(shared, _) | Backing::Records(shared) => {
                shared.lock().unwrap().pool().held_by(holder)
            }
        }
    }

    /// Records that waiters are short `ids` of this pool, replacing what
    /// they were short before.
    pub fn wait(&mut self, ids: u64) {
        let waiter = waiter(&self.slots);
        match &mut self.slots {
            Backing::Own(pool) => {
                if ids == 0 {
                    pool.unwait(0);
                } else {
                    pool.wait(0, 0, ids);
                }
            }
            Backing::Shape(shared, shape) => {
                let mut shared = shared.lock().unwrap();
                if ids == 0 {
                    shared.pool_mut().unwait(waiter);
                } else {
                    shared.pool_mut().wait(waiter, *shape, ids);
                }
            }
            Backing::Records(shared) => {
                let mut shared = shared.lock().unwrap();
                let first = shared.fixed().first().copied();
                match first {
                    Some(shape) if ids > 0 => {
                        shared
                            .pool_mut()
                            .wait(waiter, shape.pool, ids * u64::from(shape.pieces))
                    }
                    _ => shared.pool_mut().unwait(waiter),
                }
            }
        }
    }

    /// What is held and wanted of this pool, in bytes.
    pub fn demand(&self) -> Demand {
        let shape_demand = |pool: &SlotPool, shape: ShapeId| {
            let demand = pool.shape_demand(shape);
            let bytes = pool.shape(shape).map_or(0, |s| s.slot_bytes);
            Demand {
                live: demand.live * bytes,
                wanted: (demand.live + demand.cached + demand.waiting) * bytes,
            }
        };
        match &self.slots {
            Backing::Own(pool) => pool.demand(),
            Backing::Shape(shared, shape) => shape_demand(shared.lock().unwrap().pool(), *shape),
            Backing::Records(shared) => {
                let shared = shared.lock().unwrap();
                shared
                    .fixed()
                    .iter()
                    .map(|shape| shape_demand(shared.pool(), shape.pool))
                    .fold(Demand::default(), |sum, demand| Demand {
                        live: sum.live + demand.live,
                        wanted: sum.wanted + demand.wanted,
                    })
            }
        }
    }
}

/// Where a lane's state rides when the runtime binds none of its own: a
/// fixed slot of the seat shape, which takes no memory, held by the lane's
/// working set. A working set holds one for each lane it fires at once;
/// lane `i` of its group rides its `i`th.
#[derive(Debug)]
pub struct Seats {
    slots: SlotPool,
    /// The seats there are in all.
    capacity: u32,
    /// The seats are the model's state slots, not the fixed count a model
    /// without any gets.
    of_state_slots: bool,
    held: HashMap<WorkingSetId, Vec<Slot>>,
    /// A working set let its seats go: a fire short of seats looks again.
    freed: Arc<tokio::sync::Notify>,
}

/// The seats a model without state slots holds at once at most.
const SEATS_UNBOUNDED: u32 = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeatsShort {
    pub need: u32,
    pub have: u32,
    /// The seats there are in all.
    pub capacity: u32,
    /// The seats are the model's state slots; `false` for a model with
    /// none, whose seats are the fixed count of [`SEATS_UNBOUNDED`].
    pub of_state_slots: bool,
}

impl std::fmt::Display for SeatsShort {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.of_state_slots {
            write!(
                formatter,
                "this fire seats {} more sequence(s) than the pools have room for \
                 ({} seat(s) free of the {} the state slots give)",
                self.need, self.have, self.capacity
            )
        } else {
            write!(
                formatter,
                "this fire seats {} more sequence(s) than a model without state \
                 slots seats at once ({} seat(s) free of {}, a fixed count: such \
                 a model's seats take no memory)",
                self.need, self.have, self.capacity
            )
        }
    }
}

impl Seats {
    /// As many seats as there are state slots; a model without any seats
    /// as many lanes as it fires.
    pub fn new(state_slots: u32) -> Self {
        let capacity = if state_slots == 0 {
            SEATS_UNBOUNDED
        } else {
            state_slots
        };
        Self {
            slots: SlotPool::new(SlotPoolFacts {
                chunk_bytes: 0,
                total_chunks: capacity,
                segment_chunks: capacity.max(1),
                committed_segments: u32::from(capacity > 0),
                reserved_chunks: 0,
                shapes: vec![SlotShape {
                    kind: ShapeKind::Fixed,
                    slot_bytes: 0,
                    slots_per_chunk: 1,
                }],
                act_chunks: Vec::new(),
                span_on_demand: false,
                act_span: None,
            }),
            capacity,
            of_state_slots: state_slots != 0,
            held: HashMap::new(),
            freed: Arc::new(tokio::sync::Notify::new()),
        }
    }

    /// The seats of `ws`'s first `lanes` lanes, taking what it lacks.
    pub fn seats(&mut self, ws: WorkingSetId, lanes: usize) -> Result<Vec<u32>, SeatsShort> {
        let lanes = u32::try_from(lanes).unwrap_or(u32::MAX);
        let have = self.held.get(&ws).map_or(0, |held| held.len() as u32);
        if have < lanes {
            let need = lanes - have;
            let fresh = self
                .slots
                .acquire(Holder::WorkingSet(ws.to_bits()), 0, u64::from(need))
                .map_err(|_| SeatsShort {
                    need,
                    have: self.slots.available(0) as u32,
                    capacity: self.capacity,
                    of_state_slots: self.of_state_slots,
                })?;
            self.held.entry(ws).or_default().extend(fresh);
        }
        Ok(self.held.get(&ws).map_or_else(Vec::new, |held| {
            held[..lanes as usize]
                .iter()
                .map(|slot| slot.chunk)
                .collect()
        }))
    }

    /// `ws` lets its seats go.
    pub fn release(&mut self, ws: WorkingSetId) {
        if let Some(held) = self.held.remove(&ws) {
            self.slots
                .release(Holder::WorkingSet(ws.to_bits()), &held, 0);
            self.freed.notify_waiters();
        }
    }

    /// Fires once a working set lets its seats go.
    pub fn freed(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.freed)
    }

    /// Whether `need` seats could ever stand free at once.
    pub fn could_seat(&self, need: u32) -> bool {
        need <= self.slots.total_chunks()
    }

    #[cfg(test)]
    pub fn available(&self) -> u32 {
        self.slots.available(0) as u32
    }
}

/// One pinned shape's runs, as the stores take them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShapeRun {
    pub slot_bytes: u64,
    /// Device ids, from `ids_from`.
    pub device: u32,
    pub ids_from: u32,
    /// The slot ref of the device run's first slot: id `i` is ref
    /// `i - ids_from + ref_from`.
    pub ref_from: u32,
    pub host: u32,
    pub disk: u32,
}

/// What a store needs of an engine's [`ChunkFacts`]: the shared pool's
/// geometry, the stores drawing their ids from a [`SharedPool`] built of the
/// same facts. Stores registered without a shared pool
/// (`registry::register_model_with_swap`) state their pinned pools' counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorePools {
    /// The shapes share one pool: the counts below are not stated.
    pub shared: bool,
    pub page_size: u32,
    pub kv: ShapeRun,
    pub state: ShapeRun,
    pub buffer: ShapeRun,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ChunkFactsError {
    #[error("shape {0} is pinned; the stores take an engine's shared pool alone")]
    Pinned(u32),
}

impl StorePools {
    /// The stores' pools as `facts` states them: one shared pool, or none
    /// where the engine states no shape.
    pub fn of(facts: &ChunkFacts) -> Result<Self, ChunkFactsError> {
        if let Some(shape) = facts.shapes.iter().find(|shape| shape.pinned.is_some()) {
            return Err(ChunkFactsError::Pinned(shape.id.0));
        }
        if facts.shapes.is_empty() {
            return Ok(Self::default());
        }
        Ok(Self::shared(facts))
    }

    /// A shared pool's geometry: the kv list's tokens a slot and the rs
    /// list's slot bytes as the buffer's.
    fn shared(facts: &ChunkFacts) -> Self {
        let mut pools = Self {
            shared: true,
            ..Self::default()
        };
        for shape in &facts.shapes {
            let run = ShapeRun {
                slot_bytes: shape.slot_bytes,
                ..ShapeRun::default()
            };
            match shape.kind {
                // The rs buffer's list (CONTRACT-BC 18): its tokens are
                // the rs store's, not the kv page size.
                // The window buffer (CONTRACT-BC 21) is the rs store's
                // buffer as the rs list is: a load states one of them.
                SlotKind::List { .. } if shape.role == ::engine::chunk::SlotRole::RsBuffer => {
                    pools.buffer = run;
                }
                // A hybrid's window buffer is a pool beside its rs list,
                // which stays the buffer here.
                SlotKind::List { .. } if shape.role == ::engine::chunk::SlotRole::WindowBuffer => {
                    if !facts
                        .shapes
                        .iter()
                        .any(|s| s.role == ::engine::chunk::SlotRole::RsBuffer)
                    {
                        pools.buffer = run;
                    }
                }
                // A list of its own window is refused by the shared pool
                // ([`SharedPool::new`]).
                SlotKind::List { tokens, .. } => {
                    pools.page_size = tokens;
                    pools.kv = run;
                }
                // An instance's tables and a ring are taken on demand, no
                // part of a record (`super::roles`).
                SlotKind::Fixed { .. } if !shape.role.replayable() => {}
                SlotKind::Fixed { pieces } => {
                    pools.state.slot_bytes += shape.slot_bytes * u64::from(pieces);
                }
            }
        }
        pools
    }
}

/// The worker policy's byte attrs, read from the stores' slot pools: each
/// shape's slots at its own size. What a cache entry alone holds is cache:
/// the kv store's idle cache pages, the rs checkpoints' rows.
pub struct SlotMeter;

impl SlotMeter {
    fn engine(stores: &registry::Stores, tier: Tier) -> Option<Bytes> {
        // Idle cache parked on the host is cache there too, not live: what
        // a host short of room sends on down to disk.
        let host_cached = |kv: &super::kv::KvStore| {
            u64::from(kv.host_cache_pages()) * kv.page_pool().slot_bytes()
        };
        // A shared pool's host tier is one pool of chunks every shape
        // shares (CONTRACT-BC 22): its bytes are its chunks'.
        if tier == Tier::Host && stores.shared.is_some() {
            let Some(host) = &stores.host else {
                return Some(Bytes::default());
            };
            let cached =
                registry::with_kv_lock(&stores.kv, "policy-pressure", |kv| host_cached(kv));
            let (total, opened, live) = host.lock().unwrap().tier_bytes();
            return Some(Bytes {
                total,
                state: opened,
                live: live.saturating_sub(cached),
                wanted: opened,
                act: 0,
            });
        }
        let (kv, kv_page_bytes, capacity, cached, host_free, host_capacity, host_cache) =
            registry::with_kv_lock(&stores.kv, "policy-pressure", |kv| {
                let pool = kv.page_pool();
                (
                    pool.demand(),
                    pool.slot_bytes(),
                    u64::from(pool.capacity()),
                    u64::from(kv.reclaimable_cache_pages()),
                    kv.host_swap_available() as u64,
                    u64::from(kv.host_swap_capacity()),
                    host_cached(kv),
                )
            });
        // A page of unknown size leaves the tier unread.
        if capacity > 0 && kv_page_bytes == 0 {
            return None;
        }
        let rs = stores.rs.lock().unwrap();
        let (slot_bytes, page_bytes) = rs.unit_bytes();
        let rows = |units: super::rs::RsUnits| {
            u64::from(units.slots) * slot_bytes + u64::from(units.pages) * page_bytes
        };
        Some(match tier {
            Tier::Device => {
                let state = rs.device_demand();
                let total = kv_page_bytes * capacity + rows(rs.capacity());
                let kv_cached = cached * kv_page_bytes;
                // Instance tables and rings on the device: state, none of
                // it cache (no token rebuilds them).
                let roles = stores
                    .roles
                    .as_ref()
                    .map_or(0, |roles| roles.lock().unwrap().device_bytes());
                Bytes {
                    total,
                    state: kv.live + state.live + roles,
                    live: kv.live.saturating_sub(kv_cached)
                        + state.live.saturating_sub(rows(rs.cache_only()))
                        + roles,
                    wanted: kv.wanted + state.wanted + roles,
                    act: 0,
                }
            }
            Tier::Host => {
                let total = host_capacity * kv_page_bytes + rows(rs.host_capacity());
                let held = (host_capacity - host_free.min(host_capacity)) * kv_page_bytes
                    + rows(rs.host_capacity().sub(rs.host_available()));
                Bytes {
                    total,
                    state: held,
                    live: held.saturating_sub(host_cache),
                    wanted: held,
                    act: 0,
                }
            }
        })
    }
}

impl Meter for SlotMeter {
    fn bytes(&self, tier: Tier) -> Option<Bytes> {
        let all = registry::all_for_model(0);
        if all.is_empty() {
            return None;
        }
        let mut sum = Bytes::default();
        for stores in &all {
            let bytes = Self::engine(stores, tier)?;
            sum = Bytes {
                total: sum.total + bytes.total,
                state: sum.state + bytes.state,
                live: sum.live + bytes.live,
                wanted: sum.wanted + bytes.wanted,
                act: sum.act + bytes.act,
            };
        }
        Some(sum)
    }
}

#[cfg(test)]
mod seats_tests {
    use super::{SEATS_UNBOUNDED, Seats};
    use crate::store::genmap::GenMap;
    use crate::store::kv::page_table::WorkingSetId;

    fn working_set() -> WorkingSetId {
        GenMap::<_, ()>::new().insert(())
    }

    /// A fire past a stateless model's seats is refused with the seats
    /// there are and why, not "0 of the 0 the state slots give".
    #[test]
    fn a_stateless_model_short_of_seats_names_its_real_count() {
        let mut seats = Seats::new(0);
        let short = seats
            .seats(working_set(), SEATS_UNBOUNDED as usize + 1)
            .unwrap_err();
        assert_eq!(short.capacity, SEATS_UNBOUNDED);
        assert_eq!(short.have, SEATS_UNBOUNDED);
        assert!(!short.of_state_slots);
        let message = short.to_string();
        assert!(
            message.contains(&format!("free of {SEATS_UNBOUNDED}"))
                && message.contains("without state slots"),
            "{message}"
        );
    }

    /// A VM kv pool hands out no more than the shard last stated it can back:
    /// guest state and a trimmed budget take chunks beside kv, and a page past
    /// that is refused at the shard (`kv_pages exhausted`) with the frame
    /// already built, where a refusal here is a shortage the planner preempts
    /// for.
    #[test]
    fn a_vm_kv_pool_holds_to_the_capacity_the_shard_states() {
        use std::sync::{Arc, Mutex};

        use crate::store::kv::page_table::PhysicalKvPageId;
        use crate::store::shared::SharedPool;
        use crate::store::vm::VmTracker;
        use ::engine::CapacityUpdate;
        use ::engine::chunk::{
            ChunkFacts, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole, SlotShape,
        };

        let facts = ChunkFacts {
            chunk_bytes: 4096,
            total_chunks: 4,
            segment_chunks: 1,
            segments: SegmentFacts {
                committed: 4,
                max: 4,
                ..SegmentFacts::default()
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![SlotShape {
                id: ShapeId(1),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: 1024,
                slots_per_chunk: 4,
                sets_per_working_set: 1,
                rows: vec![],
                pinned: None,
                role: SlotRole::State,
            }],
            ..ChunkFacts::default()
        };
        let shared = Arc::new(Mutex::new(
            SharedPool::new(&facts, 256).expect("shared pool"),
        ));
        let list = shared.lock().unwrap().list().expect("list shape");
        let mut pool: super::ShapePool<PhysicalKvPageId> = super::ShapePool::shared(&shared, list);
        let tracker = Arc::new(VmTracker::new(16));
        pool.attach_vm(Arc::clone(&tracker), ::engine::wire::PageKind::Kv);
        assert_eq!(
            (pool.capacity(), pool.available()),
            (12, 12),
            "no capacity stated yet"
        );

        let stated = |target| CapacityUpdate {
            target_capacity_pages: target,
            pinned_pages: 0,
            max_fire_tokens: 0,
            pressure: 0.0,
            host_room: None,
        };
        tracker.on_capacity(stated(7));
        assert_eq!((pool.capacity(), pool.available()), (7, 7));
        let held = pool.try_alloc_n(5).expect("5 of the 7 stated");
        assert!(
            pool.try_alloc_n(3).is_none(),
            "3 past the 2 the shard still backs"
        );
        assert_eq!(pool.available(), 2);

        // Guest state closed: the shard states its room back, and it is handed out.
        tracker.on_capacity(stated(12));
        assert_eq!(pool.available(), 7);
        assert_eq!(pool.try_alloc_n(7).map(|ids| ids.len()), Some(7));
        assert_eq!(held.len(), 5);
    }

    /// Regression: VM-backed RS record pool must also respect shard
    /// `CapacityChanged` (`target_capacity_pages`), preventing runtime RsStore from
    /// over-allocating beyond the shard's real physical chunk limit.
    #[test]
    fn vm_rs_record_pool_respects_shard_target_capacity() {
        use std::sync::{Arc, Mutex};
        use crate::store::rs::RsSlotId;
        use crate::store::shared::SharedPool;
        use crate::store::vm::VmTracker;
        use ::engine::chunk::{
            ChunkFacts, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole, SlotShape,
        };

        let facts = ChunkFacts {
            chunk_bytes: 4096,
            total_chunks: 11, // 1 null + 10 usable chunks
            segment_chunks: 11,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                ..SegmentFacts::default()
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![
                SlotShape {
                    id: ShapeId(0),
                    kind: SlotKind::List {
                        tokens: 16,
                        rate: 1,
                        window: None,
                    },
                    slot_bytes: 1024,
                    slots_per_chunk: 4,
                    sets_per_working_set: 1,
                    rows: vec![],
                    pinned: None,
                    role: SlotRole::State,
                },
                SlotShape {
                    id: ShapeId(1),
                    kind: SlotKind::Fixed { pieces: 2 },
                    slot_bytes: 4096,
                    slots_per_chunk: 1,
                    sets_per_working_set: 1,
                    rows: vec![],
                    pinned: None,
                    role: SlotRole::State,
                },
            ],
            ..ChunkFacts::default()
        };
        let shared = Arc::new(Mutex::new(SharedPool::new(&facts, 256).unwrap()));
        let mut records: super::ShapePool<RsSlotId> = super::ShapePool::records(&shared, 0);
        let tracker = Arc::new(VmTracker::new(16));
        records.attach_vm(Arc::clone(&tracker), ::engine::wire::PageKind::Record);
        assert_eq!((records.capacity(), records.available()), (5, 5));

        // Shard trims/uses 4 chunks => 6 chunks left => 24 KV pages => only 3 records fit.
        tracker.on_capacity(::engine::CapacityUpdate {
            target_capacity_pages: 24,
            pinned_pages: 0,
            max_fire_tokens: 16,
            pressure: 0.0,
            host_room: None,
        });
        assert_eq!((records.capacity(), records.available()), (3, 3));

        // Combined KV + RS budget enforcement:
        // Attach KV to the same SharedPool & VmTracker and allocate 4 chunks (16 KV pages).
        // Only 2 chunks remain under the 6-chunk combined ceiling => RS must see 1 record
        // (NOT 3), and after RS takes that 1 record (2 chunks), BOTH KV and RS see 0!
        let list = shared.lock().unwrap().list().unwrap();
        let mut kv: super::ShapePool<crate::store::kv::page_table::PhysicalKvPageId> =
            super::ShapePool::shared(&shared, list);
        kv.attach_vm(Arc::clone(&tracker), ::engine::wire::PageKind::Kv);
        let _kv_held = kv.try_alloc_n(16).expect("4 KV chunks fit in 6-chunk ceiling");
        assert_eq!(
            records.available(),
            1,
            "with 4/6 chunks held by KV, RS must see only 1 2-chunk record remaining"
        );
        let _rs_held = records.try_alloc_n(1).expect("1 RS record takes last 2 chunks");
        assert_eq!(records.available(), 0, "combined 6/6 chunks used => RS=0");
        assert_eq!(kv.available(), 0, "combined 6/6 chunks used => KV=0");
        assert!(kv.try_alloc_n(1).is_none());
        assert!(records.try_alloc_n(1).is_none());
    }

    #[test]
    fn vm_suspend_alloc_beyond_capacity_maps_credits_safely() {
        use std::sync::{Arc, Mutex};

        use crate::store::kv::page_table::PhysicalKvPageId;
        use crate::store::shared::SharedPool;
        use crate::store::vm::VmTracker;
        use ::engine::chunk::{
            ChunkFacts, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind, SlotRole, SlotShape,
        };

        let facts = ChunkFacts {
            chunk_bytes: 4096,
            total_chunks: 4,
            segment_chunks: 1,
            segments: SegmentFacts {
                committed: 4,
                max: 4,
                ..SegmentFacts::default()
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![SlotShape {
                id: ShapeId(1),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: 1024,
                slots_per_chunk: 4,
                sets_per_working_set: 1,
                rows: vec![],
                pinned: None,
                role: SlotRole::State,
            }],
            ..ChunkFacts::default()
        };
        let shared = Arc::new(Mutex::new(
            SharedPool::new(&facts, 256).expect("shared pool"),
        ));
        let list = shared.lock().unwrap().list().expect("list shape");
        let mut pool: super::ShapePool<PhysicalKvPageId> = super::ShapePool::shared(&shared, list);
        let tracker = Arc::new(VmTracker::new(16));
        pool.attach_vm(Arc::clone(&tracker), ::engine::wire::PageKind::Kv);

        // Fill all 12 device slots (3 non-reserved chunks * 4 slots/chunk).
        let first = pool.try_alloc_n(12).expect("initial 12 slots");
        // Ref 0 is the reserved null-chunk sentinel; Backing::Shape logical IDs
        // must never mint 0 (regression test for RsStore note_reads id != 0).
        assert!(
            first.iter().all(|id| id.0 >= 1),
            "Backing::Shape VM pool must never mint null sentinel ID 0: {first:?}"
        );
        assert!(pool.try_alloc_n(1).is_none());

        // Suspend all 12 logical pages (releases device credits back to SharedPool).
        let unpinned = pool.vm_suspend(&first);
        assert_eq!(unpinned.len(), 12);
        assert_eq!(pool.vm_suspended_count(), 12);
        for &id in &first {
            assert_eq!(pool.credit_ref(id), None);
            assert!(pool.slot_refs(id).is_empty());
        }

        // Allocate 12 more pages: logical IDs now exceed physical pool capacity (12..24),
        // yet credit_ref and slot_refs must map to valid SharedPool credit refs (< 16).
        let second = pool.try_alloc_n(12).expect("second 12 slots after suspend");
        assert!(second.iter().any(|id| id.0 >= 16));
        let sp = shared.lock().unwrap();
        for &id in &second {
            let credit = pool.credit_ref(id).expect("resident page has credit");
            let slot = sp.slot(list.pool, credit);
            assert!(sp.pool().physical(slot.chunk).is_some());
        }
        drop(sp);
        for &id in &second {
            let refs = pool.slot_refs(id);
            assert_eq!(refs.len(), 1);
            assert!(refs[0].1[0] < 16);
        }
    }
}
