//! Autonomous shard-side physical pool controller (`VmPool`) implementing the
//! Phase 0b / Rev 7 §2.4 logical VM `Pin`/`Unpin` contract and shard-local
//! OS-pressure memory governor over any [`DeviceDriver`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use engine::channel::{ChannelId, ChannelRegistration};
use engine::chunk::{
    ChunkFacts, ChunkTable, Evacuation, Growth, Reserved, ReservedRun, ResidentWeight,
    SegmentFacts, ShapeId, SlotCopy, SlotKind, SlotRole, WeightAtom, WeightResidency, WeightShape,
};
use engine::driver::DeviceDriver;
use engine::error::{Error, Result};
use engine::fire::{LaneRecord, Step};
use engine::program::{
    BindExtents, Footprint, InstanceBinding, InstanceId, ProgramId, RingSlots, ScratchPlace,
};
use engine::transfer::{DeviceReach, MemoryDomain};
use engine::wire::{PageKind, ShardEvent, Trim, UnpinMode};
use eta_ir::registry::GeometryClass;

type RecordPieces = Vec<(ShapeId, Vec<u32>)>;
type ChunkReclaim = (bool, u64, PageKind, u32);
type ChunkRunCost = (u64, u64, usize);

#[derive(Debug, Clone)]
struct OpenChunk {
    shape: ShapeId,
    slots_per_chunk: u32,
    free_indices: Vec<u32>,
    pinned_run: Option<(u32, u32)>,
}

impl OpenChunk {
    fn new(shape: ShapeId, slots_per_chunk: u32) -> Self {
        Self {
            shape,
            slots_per_chunk,
            free_indices: (0..slots_per_chunk).rev().collect(),
            pinned_run: None,
        }
    }
    fn is_empty(&self) -> bool {
        self.free_indices.len() as u32 == self.slots_per_chunk
    }
    fn alloc_one(&mut self, logical_chunk: u32) -> Option<u32> {
        self.free_indices
            .pop()
            .map(|idx| logical_chunk * self.slots_per_chunk + idx)
    }
    fn alloc_contiguous(&mut self, logical_chunk: u32, count: u32) -> Option<Vec<u32>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if (self.free_indices.len() as u32) < count {
            return None;
        }
        let mut free_set = vec![false; self.slots_per_chunk as usize];
        for &idx in &self.free_indices {
            free_set[idx as usize] = true;
        }
        let (mut run_start, mut run_len) = (0u32, 0u32);
        for (idx, &is_free) in free_set.iter().enumerate() {
            if is_free {
                if run_len == 0 {
                    run_start = idx as u32;
                }
                run_len += 1;
                if run_len == count {
                    break;
                }
            } else {
                run_len = 0;
            }
        }
        if run_len < count {
            return None;
        }
        let end = run_start + count;
        self.free_indices
            .retain(|&idx| idx < run_start || idx >= end);
        Some(
            (run_start..end)
                .map(|i| logical_chunk * self.slots_per_chunk + i)
                .collect(),
        )
    }
    fn free_one(&mut self, slot_ref: u32) {
        let idx = slot_ref % self.slots_per_chunk;
        debug_assert!(!self.free_indices.contains(&idx));
        self.free_indices.push(idx);
    }
}

#[derive(Debug, Default, Clone)]
struct TierPool {
    domain: Option<MemoryDomain>,
    total_chunks: u32,
    free_chunks: BTreeSet<u32>,
    open: BTreeMap<u32, OpenChunk>,
}

impl TierPool {
    fn new(domain: MemoryDomain, total_chunks: u32) -> Self {
        Self {
            domain: (total_chunks > 0).then_some(domain),
            total_chunks,
            free_chunks: (0..total_chunks).collect(),
            open: BTreeMap::new(),
        }
    }
    fn available(&self) -> bool {
        self.domain.is_some() && self.total_chunks > 0
    }
    fn alloc_slot(&mut self, shape: ShapeId, slots_per_chunk: u32) -> Option<u32> {
        if !self.available() {
            return None;
        }
        for (&chunk, open) in &mut self.open {
            if open.shape == shape
                && let Some(slot) = open.alloc_one(chunk)
            {
                return Some(slot);
            }
        }
        let chunk = self.free_chunks.pop_last()?;
        let mut open = OpenChunk::new(shape, slots_per_chunk);
        let slot = open.alloc_one(chunk)?;
        self.open.insert(chunk, open);
        Some(slot)
    }
    fn alloc_pieces(
        &mut self,
        shapes: &HashMap<ShapeId, ShapeMeta>,
        pieces: &[(ShapeId, Vec<u32>)],
    ) -> Option<RecordPieces> {
        let mut dst = Vec::with_capacity(pieces.len());
        for (shape, src_slots) in pieces {
            let spc = shapes[shape].slots_per_chunk;
            dst.push((*shape, Vec::with_capacity(src_slots.len())));
            let (_, slots) = dst.last_mut().unwrap();
            for _ in src_slots {
                let Some(slot) = self.alloc_slot(*shape, spc) else {
                    self.free_pieces(shapes, dst);
                    return None;
                };
                slots.push(slot);
            }
        }
        Some(dst)
    }

    fn free_pieces(&mut self, shapes: &HashMap<ShapeId, ShapeMeta>, pieces: RecordPieces) {
        for (shape, slots) in pieces {
            if let Some(meta) = shapes.get(&shape) {
                for slot in slots {
                    self.free_slot(meta.slots_per_chunk, slot);
                }
            }
        }
    }

    fn free_slot(&mut self, slots_per_chunk: u32, slot_ref: u32) {
        let chunk = slot_ref / slots_per_chunk.max(1);
        if let Some(open) = self.open.get_mut(&chunk) {
            open.free_one(slot_ref);
            if open.is_empty() {
                self.open.remove(&chunk);
                self.free_chunks.insert(chunk);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PageState {
    Pinned {
        device_slot: u32,
    },
    UnpinnedResident {
        device_slot: u32,
        mode: UnpinMode,
        tick: u64,
    },
    Swapped {
        domain: MemoryDomain,
        tier_slot: u32,
        tick: u64,
    },
}

#[derive(Debug, Clone)]
enum RecordState {
    Pinned {
        pieces: RecordPieces,
    },
    UnpinnedResident {
        pieces: RecordPieces,
        mode: UnpinMode,
        tick: u64,
    },
    Swapped {
        domain: MemoryDomain,
        pieces: RecordPieces,
        tick: u64,
    },
}

#[derive(Debug, Default)]
struct OwnedGuestInstance {
    instance_slots: Vec<u32>,
    ring_slots: Vec<RingSlots>,
    adapter_slots: Vec<u32>,
    shared_adapter_key: Option<(Vec<ChannelId>, u32)>,
    shared_adapter_gen: u64,
    scratch: ScratchPlace,
    pair_key: Option<(ProgramId, BindExtents, GeometryClass)>,
}

#[derive(Debug)]
struct OwnedSharedAdapter {
    generation: u64,
    slots: Vec<u32>,
    refs: u32,
}

/// Physical allocation returned by [`VmPool::prepare_channel`]: either a
/// single-chunk slot run (`slots`) or a multi-chunk contiguous run (`chunks`).
#[derive(Debug, Default, Clone)]
pub struct ChannelAlloc {
    pub slots: Vec<u32>,
    pub chunks: Option<(u32, u32)>,
}

#[derive(Debug)]
struct OwnedGuestPair {
    place: ScratchPlace,
    generation: u64,
    refs: u32,
}

#[derive(Debug, Clone, Copy)]
struct ShapeMeta {
    id: ShapeId,
    slots_per_chunk: u32,
    slot_bytes: u64,
    pieces: u32,
}

pub struct OwnedGuestInstanceGuard {
    owned: OwnedGuestInstance,
}

/// Autonomous shard-side physical memory pool behind the Phase 0b logical VM `Pin`/`Unpin` contract.
pub struct VmPool {
    initialized: bool,
    supports_pool: bool,
    supports_tiers: bool,
    facts: ChunkFacts,
    device_domain: MemoryDomain,
    shapes_by_id: HashMap<ShapeId, ShapeMeta>,
    kv_shape: Option<ShapeMeta>,
    rs_buf_shape: Option<ShapeMeta>,
    win_buf_shape: Option<ShapeMeta>,
    record_shapes: Vec<ShapeMeta>,
    /// Where a record's first shape is its windowed layers' ring (one
    /// window-buffer page a piece) and rings grow on demand: the ring shape
    /// and the rows a ring piece holds. A record then holds only the ring
    /// pages its lanes' rows reach (`ring_need`), never past the shape's
    /// pieces; the engine is handed the record padded to its full pieces
    /// ([`VmPool::padded`]).
    ring: Option<(ShapeId, u32)>,
    instance_shape: Option<ShapeMeta>,
    channel_shape: Option<ShapeMeta>,
    adapter_shape: Option<ShapeMeta>,
    table: ChunkTable,
    reserved_chunks: BTreeSet<u32>,
    fixed_weight_chunks: u64,
    /// The chunks lent to the engine's own weight caches (shapes it fills
    /// itself, `WeightShape::lendable`), by the shape each is lent to. Not
    /// reserved: kv counts them as room, and takes them back when no free
    /// chunk is left ([`VmPool::give_back_lent`]).
    lent: BTreeMap<u32, ShapeId>,
    /// The shapes the engine fills itself, lent chunks.
    rings: Vec<WeightShape>,
    /// The weight residency last told the engine, resent with the lent
    /// chunks it leaves out when some are taken back.
    weight_residency: Option<WeightResidency>,
    committed_segments: u32,
    trim_open_chunks: Option<usize>,
    max_segments: u32,
    segment_chunks: u32,
    budget_chunks: u32,
    base_device_bytes: Option<u64>,
    yield_ratio: f32,
    pressure_source: Option<engine::pressure::Source>,
    last_pressure: f64,
    last_pressure_failed: bool,
    #[cfg(not(target_arch = "wasm32"))]
    last_pressure_at: Option<std::time::Instant>,
    /// The kv capacity (pages) last stated in a `CapacityChanged`.
    reported_kv_target: Option<u32>,
    #[cfg(not(target_arch = "wasm32"))]
    last_tick_at: Option<std::time::Instant>,
    current_rung_idx: usize,
    open_chunks: BTreeMap<u32, OpenChunk>,
    /// Per-shape index of non-full, non-pinned open chunks so `try_alloc_slot_below`
    /// runs in O(1) instead of linearly scanning all open chunks on every allocation.
    non_full_chunks: HashMap<ShapeId, BTreeSet<u32>>,
    free_logical: BTreeSet<u32>,
    host_tier: TierPool,
    disk_tier: TierPool,
    host_swap_out_pages: u64,
    host_swap_in_pages: u64,
    host_swap_out_records: u64,
    host_swap_in_records: u64,
    tick: u64,
    kv_pages: Vec<Option<PageState>>,
    kv_live_count: usize,
    pinned_kv_count: u32,
    /// Kv pages stay in the slots they were given ([`Self::bar_kv_moves`]).
    kv_moves_barred: bool,
    /// Instances bound whose programs compute their geometry on the device:
    /// each keeps page lists there, by device slot, across fires.
    device_geometry: HashSet<InstanceId>,
    /// A step's records are growing: the steps of its frame before it are
    /// translated already, to the slots their pages had.
    growing_records: bool,
    /// Kv chunks emptied into the others' free slots
    /// ([`Self::relocate_kv_chunk`]).
    kv_chunks_relocated: u64,
    pages: HashMap<(PageKind, u32), PageState>,
    droppable_lru: BTreeSet<(u64, PageKind, u32)>,
    preserve_lru: BTreeSet<(u64, PageKind, u32)>,
    records: HashMap<u32, RecordState>,
    guest_channels: HashMap<ChannelId, Vec<u32>>,
    guest_channel_runs: HashMap<ChannelId, (u32, u32)>,
    guest_instances: HashMap<InstanceId, OwnedGuestInstance>,
    guest_pairs: HashMap<(ProgramId, BindExtents, GeometryClass), OwnedGuestPair>,
    shared_adapters: HashMap<(Vec<ChannelId>, u32), OwnedSharedAdapter>,
    /// Closing shared adapter entries that still have `refs > 0`, keyed by
    /// unique generation so a subsequent insert for the same channel key can
    /// never overwrite and leak their slots.
    retiring_adapters: HashMap<u64, OwnedSharedAdapter>,
    program_facts_cache: HashMap<ProgramId, engine::program::ProgramFacts>,
    guest_state_cache: HashMap<(ProgramId, BindExtents, GeometryClass), engine::GuestState>,
    next_pair_gen: u64,
    next_adapter_gen: u64,
}

impl Default for VmPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for VmPool {
    fn drop(&mut self) {
        if self.initialized {
            tracing::info!(
                host_chunks = self.host_tier.total_chunks,
                disk_chunks = self.disk_tier.total_chunks,
                host_swap_out_pages = self.host_swap_out_pages,
                host_swap_in_pages = self.host_swap_in_pages,
                host_swap_out_records = self.host_swap_out_records,
                host_swap_in_records = self.host_swap_in_records,
                "vm_pool shutdown host tier swap summary"
            );
        }
    }
}

impl VmPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            initialized: false,
            supports_pool: true,
            supports_tiers: true,
            facts: ChunkFacts::default(),
            device_domain: MemoryDomain::Device {
                ordinal: 0,
                reach: DeviceReach::Peer,
            },
            shapes_by_id: HashMap::new(),
            kv_shape: None,
            rs_buf_shape: None,
            win_buf_shape: None,
            record_shapes: Vec::new(),
            ring: None,
            instance_shape: None,
            channel_shape: None,
            adapter_shape: None,
            table: ChunkTable::default(),
            reserved_chunks: BTreeSet::new(),
            fixed_weight_chunks: 0,
            lent: BTreeMap::new(),
            rings: Vec::new(),
            weight_residency: None,
            committed_segments: 0,
            trim_open_chunks: None,
            max_segments: 0,
            segment_chunks: 1,
            budget_chunks: 0,
            base_device_bytes: None,
            yield_ratio: 0.0,
            pressure_source: None,
            last_pressure: 0.0,
            last_pressure_failed: false,
            #[cfg(not(target_arch = "wasm32"))]
            last_pressure_at: None,
            reported_kv_target: None,
            #[cfg(not(target_arch = "wasm32"))]
            last_tick_at: None,
            current_rung_idx: 0,
            open_chunks: BTreeMap::new(),
            non_full_chunks: HashMap::new(),
            free_logical: BTreeSet::new(),
            host_tier: TierPool::default(),
            disk_tier: TierPool::default(),
            host_swap_out_pages: 0,
            host_swap_in_pages: 0,
            host_swap_out_records: 0,
            host_swap_in_records: 0,
            tick: 1,
            kv_pages: Vec::new(),
            kv_live_count: 0,
            pinned_kv_count: 0,
            kv_moves_barred: false,
            device_geometry: HashSet::new(),
            growing_records: false,
            kv_chunks_relocated: 0,
            pages: HashMap::new(),
            droppable_lru: BTreeSet::new(),
            preserve_lru: BTreeSet::new(),
            records: HashMap::new(),
            guest_channels: HashMap::new(),
            guest_channel_runs: HashMap::new(),
            guest_instances: HashMap::new(),
            guest_pairs: HashMap::new(),
            shared_adapters: HashMap::new(),
            retiring_adapters: HashMap::new(),
            program_facts_cache: HashMap::new(),
            guest_state_cache: HashMap::new(),
            next_pair_gen: 1,
            next_adapter_gen: 1,
        }
    }

    pub fn set_capabilities(&mut self, supports_pool: bool, supports_tiers: bool) {
        self.supports_pool = supports_pool;
        self.supports_tiers = supports_tiers;
    }

    /// Overrides the OS memory-pressure source (used in tests and custom host hooks).
    pub fn set_pressure_source(&mut self, source: Option<engine::pressure::Source>) {
        self.pressure_source = source;
        self.last_pressure_failed = false;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.last_pressure_at = None;
            self.last_tick_at = None;
        }
    }

    /// Whether a sequence's state is pinned, its kv pages or its records:
    /// work in flight, a fire coming.
    #[must_use]
    pub fn holds_pinned_state(&self) -> bool {
        self.pinned_kv_pages() > 0
            || self
                .records
                .values()
                .any(|record| matches!(record, RecordState::Pinned { .. }))
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    fn lru_mut(&mut self, mode: UnpinMode) -> &mut BTreeSet<(u64, PageKind, u32)> {
        match mode {
            UnpinMode::Droppable => &mut self.droppable_lru,
            UnpinMode::Preserve => &mut self.preserve_lru,
        }
    }

    fn tier_mut(&mut self, domain: MemoryDomain) -> Option<&mut TierPool> {
        match domain {
            MemoryDomain::HostPinned => Some(&mut self.host_tier),
            MemoryDomain::LocalDisk => Some(&mut self.disk_tier),
            _ => None,
        }
    }

    #[inline]
    fn page_get(&self, kind: PageKind, id: u32) -> Option<PageState> {
        if kind == PageKind::Kv {
            self.kv_pages.get(id as usize).copied().flatten()
        } else {
            self.pages.get(&(kind, id)).copied()
        }
    }

    #[inline]
    fn page_put(&mut self, kind: PageKind, id: u32, state: PageState) -> Option<PageState> {
        if kind == PageKind::Kv {
            let idx = id as usize;
            if idx >= self.kv_pages.len() {
                self.kv_pages.resize(idx + 1, None);
            }
            let prev = self.kv_pages[idx].replace(state);
            if prev.is_none() {
                self.kv_live_count += 1;
            }
            let was_pinned = matches!(prev, Some(PageState::Pinned { .. }));
            let is_pinned = matches!(state, PageState::Pinned { .. });
            if is_pinned && !was_pinned {
                self.pinned_kv_count = self.pinned_kv_count.saturating_add(1);
            } else if !is_pinned && was_pinned {
                self.pinned_kv_count = self.pinned_kv_count.saturating_sub(1);
            }
            prev
        } else {
            self.pages.insert((kind, id), state)
        }
    }

    #[inline]
    fn page_take(&mut self, kind: PageKind, id: u32) -> Option<PageState> {
        if kind == PageKind::Kv {
            let prev = self.kv_pages.get_mut(id as usize).and_then(Option::take);
            if prev.is_some() {
                self.kv_live_count = self.kv_live_count.saturating_sub(1);
            }
            if matches!(prev, Some(PageState::Pinned { .. })) {
                self.pinned_kv_count = self.pinned_kv_count.saturating_sub(1);
            }
            prev
        } else {
            self.pages.remove(&(kind, id))
        }
    }

    fn set_page_state(&mut self, kind: PageKind, id: u32, state: PageState) {
        let prev = self.page_put(kind, id, state);
        if let Some(PageState::UnpinnedResident { mode, tick, .. }) = prev {
            self.lru_mut(mode).remove(&(tick, kind, id));
        }
        if let PageState::UnpinnedResident { mode, tick, .. } = state {
            self.lru_mut(mode).insert((tick, kind, id));
        }
    }

    /// Transitions a resident page to `Pinned` without touching the LRU sets.
    /// Stale LRU entries are ignored by `next_eviction_page` and pruned lazily.
    #[inline]
    fn set_page_pinned_lazy_lru(&mut self, kind: PageKind, id: u32, device_slot: u32) {
        let _ = self.page_put(kind, id, PageState::Pinned { device_slot });
    }

    fn compact_lru_if_bloated(&mut self, mode: UnpinMode) {
        let live = self.kv_live_count + self.pages.len();
        let len = match mode {
            UnpinMode::Droppable => self.droppable_lru.len(),
            UnpinMode::Preserve => self.preserve_lru.len(),
        };
        if len <= live.saturating_mul(4).saturating_add(512) {
            return;
        }
        let mut stale = Vec::new();
        {
            let lru = match mode {
                UnpinMode::Droppable => &self.droppable_lru,
                UnpinMode::Preserve => &self.preserve_lru,
            };
            for &(tick, kind, id) in lru {
                let keep = matches!(
                    self.page_get(kind, id),
                    Some(PageState::UnpinnedResident {
                        mode: cur_mode,
                        tick: cur_tick,
                        ..
                    }) if cur_mode == mode && cur_tick == tick
                );
                if !keep {
                    stale.push((tick, kind, id));
                }
            }
        }
        let lru = self.lru_mut(mode);
        for key in stale {
            lru.remove(&key);
        }
    }

    fn remove_page_state(&mut self, kind: PageKind, id: u32) -> Option<PageState> {
        let prev = self.page_take(kind, id);
        if let Some(PageState::UnpinnedResident { mode, tick, .. }) = prev {
            self.lru_mut(mode).remove(&(tick, kind, id));
        }
        prev
    }

    fn eviction_pages(
        &self,
        mode: UnpinMode,
    ) -> impl Iterator<Item = (u64, PageKind, u32, u32, ShapeMeta)> + '_ {
        let lru = match mode {
            UnpinMode::Droppable => &self.droppable_lru,
            UnpinMode::Preserve => &self.preserve_lru,
        };
        lru.iter().filter_map(move |&(tick, kind, id)| {
            let PageState::UnpinnedResident {
                device_slot,
                mode: cur_mode,
                tick: cur_tick,
            } = self.page_get(kind, id)?
            else {
                return None;
            };
            let shape = self.shape_for_kind(kind).ok()?;
            (cur_mode == mode && cur_tick == tick).then_some((tick, kind, id, device_slot, shape))
        })
    }

    fn next_eviction_page(
        &self,
        mode: UnpinMode,
        prefer_shape: Option<ShapeId>,
        min_phys: Option<u32>,
    ) -> Option<(u64, PageKind, u32, u32, ShapeMeta)> {
        let mut fallback = None;
        for (tick, kind, id, device_slot, shape) in self.eviction_pages(mode) {
            if let Some(floor) = min_phys {
                if self
                    .table
                    .physical(device_slot / shape.slots_per_chunk.max(1))
                    .is_some_and(|p| p >= floor)
                {
                    return Some((tick, kind, id, device_slot, shape));
                }
                continue;
            }
            if prefer_shape.is_none() || prefer_shape == Some(shape.id) {
                return Some((tick, kind, id, device_slot, shape));
            }
            fallback.get_or_insert((tick, kind, id, device_slot, shape));
        }
        fallback
    }

    fn oldest_unpinned_record(&self, target_mode: UnpinMode) -> Option<u32> {
        self.records
            .iter()
            .filter_map(|(&id, s)| match s {
                RecordState::UnpinnedResident { mode, tick, .. } if *mode == target_mode => {
                    Some((*tick, id))
                }
                _ => None,
            })
            .min_by_key(|&(t, _)| t)
            .map(|(_, id)| id)
    }

    pub fn init(
        &mut self,
        facts: &ChunkFacts,
        device_domain: MemoryDomain,
        initial_table: Option<ChunkTable>,
    ) {
        self.facts = facts.clone();
        self.device_domain = device_domain;
        self.shapes_by_id.clear();
        (
            self.kv_shape,
            self.rs_buf_shape,
            self.win_buf_shape,
            self.instance_shape,
            self.channel_shape,
            self.adapter_shape,
        ) = (None, None, None, None, None, None);
        self.record_shapes.clear();
        self.ring = None;
        let mut ring_shape = None;
        let mut ring_tokens = 0u32;

        for s in &facts.shapes {
            let pieces = match s.kind {
                SlotKind::Fixed { pieces } => pieces.max(1),
                SlotKind::List { .. } => 1,
            };
            let meta = ShapeMeta {
                id: s.id,
                slots_per_chunk: s.slots_per_chunk.max(1),
                slot_bytes: s.slot_bytes,
                pieces,
            };
            self.shapes_by_id.insert(s.id, meta);
            match (s.role, s.kind) {
                (SlotRole::State, SlotKind::List { window: None, .. }) => {
                    self.kv_shape.get_or_insert(meta);
                }
                (SlotRole::RsBuffer, _) => self.rs_buf_shape = Some(meta),
                (SlotRole::WindowBuffer, kind) => {
                    if let SlotKind::List { tokens, .. } = kind {
                        ring_tokens = tokens;
                    }
                    self.win_buf_shape = Some(meta)
                }
                (SlotRole::Ring | SlotRole::State, SlotKind::Fixed { .. }) => {
                    if s.role == SlotRole::Ring {
                        ring_shape.get_or_insert(meta.id);
                    }
                    self.record_shapes.push(meta)
                }
                (SlotRole::Instance, _) => self.instance_shape = Some(meta),
                (SlotRole::Channel, _) => self.channel_shape = Some(meta),
                (SlotRole::Adapter, _) => self.adapter_shape = Some(meta),
                _ => {}
            }
        }
        // A ring piece holds whole window-buffer pages; a ring grows a piece
        // at a time, by the rows a piece holds.
        let grows = facts.ring_grows;
        if let (true, Some(id), Some(buffer)) = (grows, ring_shape, self.win_buf_shape)
            && ring_tokens > 0
            && self.record_shapes.first().is_some_and(|m| m.id == id)
        {
            let piece = self.shapes_by_id[&id];
            let per_piece = (piece.slot_bytes / buffer.slot_bytes.max(1)).max(1);
            let rows = u64::from(ring_tokens) * per_piece;
            if piece.pieces > 1 {
                self.ring = Some((id, u32::try_from(rows).unwrap_or(u32::MAX)));
            }
        }

        self.table = initial_table.unwrap_or_else(|| ChunkTable::identity(facts.total_chunks));
        self.reserved_chunks.clear();
        self.fixed_weight_chunks = 0;
        for run in &facts.reserved {
            self.reserved_chunks
                .extend(run.first..run.first.saturating_add(run.chunks));
        }
        if facts.total_chunks > 0 {
            self.reserved_chunks.insert(0);
        }

        self.segment_chunks = facts.segment_chunks.max(1);
        self.committed_segments = facts.segments.committed;
        self.max_segments = facts.segments.max.max(facts.segments.committed);
        let held = if facts.chunk_bytes > 0 {
            u32::try_from(facts.held_bytes.div_ceil(facts.chunk_bytes)).unwrap_or(0)
        } else {
            0
        };
        self.budget_chunks = facts.total_chunks.saturating_sub(held);
        self.current_rung_idx = facts.act_chunks.len().saturating_sub(1);

        self.open_chunks.clear();
        self.non_full_chunks.clear();
        self.lent.clear();
        self.rings.clear();
        self.weight_residency = None;
        self.free_logical = (0..facts.total_chunks)
            .filter(|l| !self.reserved_chunks.contains(l))
            .collect();
        self.host_tier = TierPool::new(MemoryDomain::HostPinned, facts.host_chunks);
        self.disk_tier = TierPool::new(MemoryDomain::LocalDisk, facts.disk_chunks);
        self.host_swap_out_pages = 0;
        self.host_swap_in_pages = 0;
        self.host_swap_out_records = 0;
        self.host_swap_in_records = 0;
        self.kv_pages.clear();
        self.kv_live_count = 0;
        self.pinned_kv_count = 0;
        self.pages.clear();
        self.droppable_lru.clear();
        self.preserve_lru.clear();
        self.records.clear();
        self.guest_channels.clear();
        self.guest_channel_runs.clear();
        self.guest_instances.clear();
        self.guest_pairs.clear();
        self.shared_adapters.clear();
        self.program_facts_cache.clear();
        self.guest_state_cache.clear();
        self.reported_kv_target = None;
        self.initialized = true;
    }

    /// Reserves physical pool chunks for streamable/MAPPED weight shapes
    /// (`ChunkFacts::weights`, e.g. MoE routed experts or PLE tables) and
    /// delivers the initial [`WeightResidency`] to [`Engine::weights`] before
    /// the first fire, updating `held_bytes` and `budget_chunks` from the
    /// engine's post-arming answer.
    pub fn boot_weights(&mut self, engine: &mut dyn DeviceDriver) -> Result<()> {
        if !self.initialized || self.facts.weights.is_empty() {
            return Ok(());
        }
        // The shapes the engine fills itself take no floor and no held
        // slots of the pool: they are lent the chunks no state needs once
        // the others are seated (`lend_to_rings`).
        let (rings, weights): (Vec<WeightShape>, Vec<WeightShape>) = self
            .facts
            .weights
            .iter()
            .cloned()
            .partition(|w| w.lendable > 0);
        let chunks_all: u32 = weights
            .iter()
            .map(|w| w.count.div_ceil(w.slots_per_chunk.max(1)))
            .fold(0u32, u32::saturating_add);
        let chunks_floor: u32 = weights
            .iter()
            .map(|w| w.floor_slots.div_ceil(w.slots_per_chunk.max(1)))
            .fold(0u32, u32::saturating_add);

        let avail = self.state_chunks_capacity();
        // Keep at least 1 chunk of state headroom when choosing held vs streaming.
        // With none but the engine's own caches, nothing the runtime names
        // is evicted: the set is held.
        let held = (weights.is_empty() && !rings.is_empty())
            || (chunks_all > 0 && chunks_all.saturating_add(1) <= avail);
        if !held && chunks_floor > avail {
            return Err(Error::Impossible(format!(
                "VmPool cannot seat weight staging floor: needs {chunks_floor} chunks, has {avail}"
            )));
        }

        let mut residency = WeightResidency {
            held,
            ..WeightResidency::default()
        };
        let reserved_before_weights = self.reserved_chunks.len();

        for w in &weights {
            let spc = w.slots_per_chunk.max(1);
            if held {
                if let Some(seated_first) = w.seated {
                    if w.count > 0 {
                        let first_c = seated_first / spc;
                        let last_c = (seated_first + w.count - 1) / spc;
                        while self.committed_phys_limit() <= last_c {
                            if !self.try_commit_more_segments(engine)? {
                                break;
                            }
                        }
                        for c in first_c..=last_c {
                            self.free_logical.remove(&c);
                            self.reserved_chunks.insert(c);
                        }
                        for atom in 0..w.count {
                            residency.resident.push(ResidentWeight {
                                atom: WeightAtom { shape: w.id, atom },
                                slot: seated_first + atom,
                            });
                        }
                    }
                    continue;
                }
                let need_chunks = w.count.div_ceil(spc);
                let mut atom = 0u32;
                for _ in 0..need_chunks {
                    let logical = self.claim_weight_chunk(engine)?;
                    for idx in 0..spc {
                        if atom >= w.count {
                            break;
                        }
                        residency.resident.push(ResidentWeight {
                            atom: WeightAtom { shape: w.id, atom },
                            slot: logical.saturating_mul(spc).saturating_add(idx),
                        });
                        atom += 1;
                    }
                }
            } else {
                let need_chunks = w.floor_slots.div_ceil(spc);
                let mut staging = Vec::with_capacity(w.floor_slots as usize);
                for _ in 0..need_chunks {
                    let logical = self.claim_weight_chunk(engine)?;
                    for idx in 0..spc {
                        if staging.len() >= w.floor_slots as usize {
                            break;
                        }
                        staging.push(logical.saturating_mul(spc).saturating_add(idx));
                    }
                }
                residency.staging.push((w.id, staging));
            }
        }
        self.fixed_weight_chunks = (self.reserved_chunks.len() - reserved_before_weights) as u64;
        if !rings.is_empty() {
            self.rings = rings;
            self.lend_to_rings(engine, None)?;
            residency.staging.extend(self.ring_staging());
        }
        residency.backed_chunks = Some(self.fixed_weight_chunks + self.lent.len() as u64);
        if !self.rings.is_empty() {
            self.weight_residency = Some(residency.clone());
        }

        let new_held_bytes = engine.set_weight_residency(&residency)?;
        self.facts.held_bytes = new_held_bytes;
        let held_chunks = if self.facts.chunk_bytes > 0 {
            u32::try_from(new_held_bytes.div_ceil(self.facts.chunk_bytes)).unwrap_or(0)
        } else {
            0
        };
        self.budget_chunks = self.facts.total_chunks.saturating_sub(held_chunks);
        Ok(())
    }

    /// Lends the engine's own weight caches the chunks no state needs now:
    /// every chunk the pool can back below the activation, at most `cap`
    /// chunks where given: the budget bounds the loan as it bounds state,
    /// nothing beside it, and none is held back. Split across the caches in
    /// proportion to what one fire reads of each (its floor's bytes: a
    /// routed bank's experts take the loan, a token-id table a fire reads a
    /// few rows of a sliver), none past what it states
    /// (`WeightShape::lendable`). Segments are backed only as far as the
    /// loan needs. State comes first: lent chunks stay its room, a request
    /// that finds no free chunk takes back what it lacks
    /// ([`Self::give_back_lent`]).
    fn lend_to_rings(&mut self, engine: &mut dyn DeviceDriver, cap: Option<u32>) -> Result<()> {
        let room = self
            .rings
            .iter()
            .map(|w| w.lendable.div_ceil(w.slots_per_chunk.max(1)))
            .fold(0u32, u32::saturating_add)
            .min(cap.unwrap_or(u32::MAX));
        let free_below = |this: &Self| {
            let limit = this.committed_phys_limit();
            this.free_logical
                .iter()
                .filter(|&&l| this.table.physical(l).is_some_and(|p| p < limit))
                .count()
        };
        while u32::try_from(free_below(self)).unwrap_or(u32::MAX) < room
            && self.try_commit_more_segments(engine)?
        {}
        let limit = self.committed_phys_limit();
        let spare = u32::try_from(free_below(self))
            .unwrap_or(u32::MAX)
            .min(room);
        let wants: Vec<(u32, u128)> = self
            .rings
            .iter()
            .map(|w| {
                (
                    w.lendable.div_ceil(w.slots_per_chunk.max(1)),
                    u128::from(w.floor_slots.max(1)) * u128::from(w.slot_bytes),
                )
            })
            .collect();
        let chunks = split_lend(spare, &wants);
        for (w, take) in self.rings.clone().iter().zip(chunks) {
            for _ in 0..take {
                let Some(logical) = self.take_free_logical_below(limit) else {
                    break;
                };
                self.lent.insert(logical, w.id);
            }
        }
        tracing::info!(
            lent = self.lent.len(),
            chunk_bytes = self.facts.chunk_bytes,
            "shard pool: lends the engine's own weight caches the chunks no state needs now, \
             within the budget; state takes back what it lacks"
        );
        Ok(())
    }

    fn evict_cold(
        &mut self,
        shape: ShapeMeta,
        need: u32,
        records: bool,
        events: &mut Vec<ShardEvent>,
    ) {
        while !self.lent.is_empty() && need > self.slots_free_for(shape) {
            if let Some((_, kind, id, slot, cold)) = self
                .next_eviction_page(UnpinMode::Droppable, Some(shape.id), None)
                .filter(|p| p.4.id == shape.id)
            {
                self.remove_page_state(kind, id);
                self.free_device_slot(cold, slot);
                Self::push_evicted(events, kind, id);
            } else if let Some(id) = records
                .then(|| self.oldest_unpinned_record(UnpinMode::Droppable))
                .flatten()
            {
                if let Some(RecordState::UnpinnedResident { pieces, .. }) = self.records.remove(&id)
                {
                    self.free_record_device_pieces(pieces);
                    Self::push_evicted(events, PageKind::Record, id);
                }
            } else {
                break;
            }
        }
    }

    fn relend_rings(&mut self, engine: &mut dyn DeviceDriver) -> Result<()> {
        if self.rings.is_empty() {
            return Ok(());
        }
        let limit = self.committed_phys_limit();
        let free = self
            .free_logical
            .iter()
            .filter(|&&l| self.table.physical(l).is_some_and(|p| p < limit))
            .count();
        if free == 0 {
            return Ok(());
        }
        let wants: Vec<(u32, u128)> = self
            .rings
            .iter()
            .map(|w| {
                let has = self.lent.values().filter(|&&id| id == w.id).count();
                (
                    w.lendable
                        .div_ceil(w.slots_per_chunk.max(1))
                        .saturating_sub(u32::try_from(has).unwrap_or(u32::MAX)),
                    u128::from(w.floor_slots.max(1)) * u128::from(w.slot_bytes),
                )
            })
            .collect();
        let chunks = split_lend(u32::try_from(free).unwrap_or(u32::MAX), &wants);
        let mut grew = false;
        for (w, take) in self.rings.clone().iter().zip(chunks) {
            for _ in 0..take {
                let Some(logical) = self.take_free_logical_below(limit) else {
                    break;
                };
                self.lent.insert(logical, w.id);
                grew = true;
            }
        }
        if grew {
            self.update_ring_residency(engine)?;
        }
        Ok(())
    }

    /// Each engine-filled cache's lent slots, as its residency staging.
    fn ring_staging(&self) -> Vec<(ShapeId, Vec<u32>)> {
        self.rings
            .iter()
            .map(|w| {
                let spc = w.slots_per_chunk.max(1);
                let slots: Vec<u32> = self
                    .lent
                    .iter()
                    .filter(|(_, shape)| **shape == w.id)
                    .flat_map(|(&logical, _)| (0..spc).map(move |k| logical * spc + k))
                    .take(w.lendable as usize)
                    .collect();
                (w.id, slots)
            })
            .collect()
    }

    /// Takes back from the engine's weight caches `wanted` lent chunks and
    /// every one at or past physical chunk `above` (those first, then the
    /// highest), and tells the engine the residency without them: the atoms
    /// they held are filled again on their next read. Whether any came back.
    fn give_back_lent(
        &mut self,
        engine: &mut dyn DeviceDriver,
        wanted: u32,
        above: Option<u32>,
    ) -> Result<bool> {
        if self.lent.is_empty() {
            return Ok(false);
        }
        let mut order: Vec<(u32, u32)> = self
            .lent
            .keys()
            .map(|&l| (self.table.physical(l).unwrap_or(0), l))
            .collect();
        order.sort_unstable_by(|a, b| b.cmp(a));
        let past: Vec<u32> = above.map_or_else(Vec::new, |limit| {
            order
                .iter()
                .filter(|(p, _)| *p >= limit)
                .map(|&(_, l)| l)
                .collect()
        });
        let batch = wanted.max(u32::try_from(past.len()).unwrap_or(u32::MAX));
        let taken: Vec<u32> = past
            .iter()
            .copied()
            .chain(order.iter().map(|&(_, l)| l).filter(|l| !past.contains(l)))
            .take(batch as usize)
            .collect();
        self.return_lent(engine, &taken)
    }

    /// Takes the lent chunks `taken` (logical) back as free, the engine told
    /// the residency left. Answers whether any came back.
    fn return_lent(&mut self, engine: &mut dyn DeviceDriver, taken: &[u32]) -> Result<bool> {
        for logical in taken {
            self.lent.remove(logical);
            self.free_logical.insert(*logical);
        }
        self.update_ring_residency(engine)?;
        tracing::debug!(
            taken = taken.len(),
            lent = self.lent.len(),
            "shard pool: took lent chunks back from the engine's weight caches"
        );
        Ok(!taken.is_empty())
    }

    fn update_ring_residency(&mut self, engine: &mut dyn DeviceDriver) -> Result<()> {
        let mut residency = self.weight_residency.clone().unwrap_or_default();
        let staging = self.ring_staging();
        residency
            .staging
            .retain(|(id, _)| !staging.iter().any(|(ring, _)| ring == id));
        residency.staging.extend(staging);
        residency.backed_chunks = Some(self.fixed_weight_chunks + self.lent.len() as u64);
        engine.set_weight_residency(&residency)?;
        self.weight_residency = Some(residency);
        Ok(())
    }

    /// The bytes lent to the engine's weight caches, cut to at most `cap`
    /// where given: every lent chunk comes back and the loan is split again
    /// within the cap (the chunks a cache keeps keep their atoms), the
    /// engine told the residency. Answers the bytes lent after.
    pub fn cap_weight_loan(
        &mut self,
        engine: &mut dyn DeviceDriver,
        cap: Option<u64>,
    ) -> Result<u64> {
        let chunk = self.facts.chunk_bytes.max(1);
        let lent = |this: &Self| u64::try_from(this.lent.len()).unwrap_or(u64::MAX) * chunk;
        let Some(cap) = cap.filter(|&cap| cap < lent(self)) else {
            return Ok(lent(self));
        };
        let freed: Vec<u32> = self.lent.keys().copied().collect();
        self.lent.clear();
        self.free_logical.extend(freed);
        self.lend_to_rings(engine, Some(u32::try_from(cap / chunk).unwrap_or(u32::MAX)))?;
        self.update_ring_residency(engine)?;
        Ok(lent(self))
    }

    fn claim_weight_chunk(&mut self, engine: &mut dyn DeviceDriver) -> Result<u32> {
        loop {
            if let Some(logical) = self.take_free_logical_below(self.committed_phys_limit()) {
                self.reserved_chunks.insert(logical);
                return Ok(logical);
            }
            if !self.try_commit_more_segments(engine)? {
                return Err(Error::Exhausted {
                    resource: "weight_chunks",
                    wanted: 1,
                    available: 0,
                });
            }
        }
    }

    /// Logical KV swap capacity (HostPinned + LocalDisk pages) managed
    /// autonomously by this shard's `VmPool`.
    #[must_use]
    pub fn swap_kv_pages(&self) -> u32 {
        if !self.initialized {
            return 0;
        }
        let spc = self.kv_shape.map_or(1, |s| s.slots_per_chunk.max(1));
        self.facts
            .host_chunks
            .saturating_add(self.facts.disk_chunks)
            .saturating_mul(spc)
    }

    /// Physical host-tier chunks managed autonomously by this shard's `VmPool`.
    #[must_use]
    pub fn host_chunks(&self) -> u32 {
        if !self.initialized {
            return 0;
        }
        self.facts.host_chunks
    }

    /// Physical disk-tier chunks managed autonomously by this shard's `VmPool`.
    #[must_use]
    pub fn disk_chunks(&self) -> u32 {
        if !self.initialized {
            return 0;
        }
        self.facts.disk_chunks
    }

    #[must_use]
    pub fn logical_chunk_facts(&self) -> ChunkFacts {
        if !self.initialized {
            return self.facts.clone();
        }
        // Export capacity with full max-activation-rung headroom reserved so
        // pinned state handed out at rung 0 can ALWAYS evacuate below the
        // highest activation rung without returning `Error::Exhausted`.
        let total_chunks = self.kv_chunks_capacity().max(1).saturating_add(1);
        ChunkFacts {
            chunk_bytes: self.facts.chunk_bytes.max(1),
            total_chunks,
            segment_chunks: total_chunks,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: self
                .facts
                .shapes
                .iter()
                .filter(|s| {
                    !matches!(
                        s.role,
                        SlotRole::Instance | SlotRole::Channel | SlotRole::Adapter
                    )
                })
                .cloned()
                .collect(),
            act_chunks: self.facts.act_chunks.iter().map(|&(t, _)| (t, 0)).collect(),
            act_replay: self.facts.act_replay.clone(),
            rs_compact: self.facts.rs_compact,
            rs_scratch_per_fire: self.facts.rs_scratch_per_fire,
            snapshots_per_lane: self.facts.snapshots_per_lane,
            ring_grows: self.facts.ring_grows,
            eager_rungs: self.facts.eager_rungs.clone(),
            held_bytes: 0,
            outside_bytes: self.facts.outside_bytes,
            span_backed_on_demand: false,
            act_span_chunks: None,
            host_chunks: 0,
            disk_chunks: 0,
            disk_persistent: false,
            disk_kept: false,
            record_bytes: self.facts.record_bytes,
            windowed: self.facts.windowed.clone(),
            weights: Vec::new(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.tick;
        self.tick = self.tick.wrapping_add(1).max(1);
        t
    }
    fn current_act_chunks(&self) -> u32 {
        self.facts
            .act_chunks
            .get(self.current_rung_idx)
            .map_or(0, |&(_, c)| c)
    }
    fn max_act_chunks(&self) -> u32 {
        self.facts
            .act_chunks
            .iter()
            .map(|&(_, c)| c)
            .max()
            .unwrap_or(0)
    }
    fn reserved_top_chunks(&self) -> u32 {
        self.current_act_chunks()
            .max(self.facts.act_span_chunks.unwrap_or(0))
    }
    fn max_reserved_top_chunks(&self) -> u32 {
        self.max_act_chunks()
            .max(self.facts.act_span_chunks.unwrap_or(0))
    }
    #[must_use]
    pub fn max_fire_tokens(&self) -> u32 {
        self.facts
            .act_chunks
            .get(self.current_rung_idx)
            .map_or(u32::MAX, |&(t, _)| t)
    }
    pub fn set_current_rung_idx(&mut self, idx: usize) {
        if !self.facts.act_chunks.is_empty() {
            self.current_rung_idx = idx.min(self.facts.act_chunks.len() - 1);
        }
    }
    fn state_phys_limit(&self) -> u32 {
        self.facts
            .total_chunks
            .min(self.budget_chunks)
            .saturating_sub(self.reserved_top_chunks())
    }
    fn committed_phys_limit(&self) -> u32 {
        self.committed_segments
            .saturating_mul(self.segment_chunks)
            .min(self.state_phys_limit())
    }
    fn state_chunks_capacity(&self) -> u32 {
        self.state_phys_limit()
            .saturating_sub(self.reserved_chunks.len() as u32)
    }

    /// Physical chunks reserved for shard-managed guest state (`Instance`, `Channel`,
    /// `Adapter`, scratch/pair) so runtime's logical KV pool cannot exhaust the pool
    /// out from under concurrent guest binds: one chunk per present guest role.
    fn guest_reserve_chunks(&self) -> u32 {
        let roles = u32::from(self.instance_shape.is_some())
            + u32::from(self.channel_shape.is_some())
            + u32::from(self.adapter_shape.is_some());
        if roles == 0 {
            return 0;
        }
        let cap = self.state_chunks_capacity();
        roles.min(cap.saturating_sub(1))
    }

    fn is_state_shape(&self, id: ShapeId) -> bool {
        Some(id) == self.kv_shape.map(|s| s.id)
            || Some(id) == self.rs_buf_shape.map(|s| s.id)
            || Some(id) == self.win_buf_shape.map(|s| s.id)
            || self.record_shapes.iter().any(|m| m.id == id)
    }

    fn guest_chunks_used(&self) -> u32 {
        self.open_chunks
            .values()
            .filter(|c| !self.is_state_shape(c.shape))
            .count() as u32
    }

    /// Usable state chunks guaranteed available even after raising to the
    /// highest activation rung (pigeonhole invariant for `evacuate_above`).
    fn safe_state_chunks_capacity(&self) -> u32 {
        self.facts
            .total_chunks
            .min(self.budget_chunks)
            .saturating_sub(self.max_reserved_top_chunks())
            .saturating_sub(self.reserved_chunks.len() as u32)
    }

    fn kv_chunks_capacity(&self) -> u32 {
        self.safe_state_chunks_capacity()
            .saturating_sub(self.guest_chunks_used().max(self.guest_reserve_chunks()))
    }

    /// Whether this pool places pages of `kind`: a stage holding no layer
    /// that reads a kind (DeepSeek V4's first two layers read only their
    /// window, no paged kv) has no shape for it, and the runtime's verbs
    /// over that kind's pages, which every stage is sent, place nothing.
    fn places(&self, kind: PageKind) -> bool {
        self.shape_for_kind(kind).is_ok()
    }

    fn shape_for_kind(&self, kind: PageKind) -> Result<ShapeMeta> {
        match kind {
            PageKind::Kv => self.kv_shape,
            PageKind::RsBuffer => self.rs_buf_shape,
            PageKind::WindowBuffer => self.win_buf_shape,
            PageKind::Record => None,
        }
        .ok_or_else(|| Error::Invalid(format!("VmPool has no shape for PageKind::{kind:?}")))
    }

    #[must_use]
    pub fn pinned_kv_pages(&self) -> u32 {
        self.pinned_kv_count
    }

    #[must_use]
    pub fn target_kv_capacity_pages(&self) -> u32 {
        self.kv_shape.map_or(0, |kv| {
            // One walk of the open chunks for both tallies: the target is
            // asked after every batch a shard applies, and a pool's open
            // chunks run to tens of thousands.
            let (guest, slack) = self.open_chunk_tallies(kv.id);
            let capacity = self
                .safe_state_chunks_capacity()
                .saturating_sub(guest.max(self.guest_reserve_chunks()));
            let chunks = capacity.saturating_sub(slack + self.headroom_of(capacity));
            u32::try_from(u64::from(chunks).saturating_mul(u64::from(kv.slots_per_chunk)))
                .unwrap_or(u32::MAX)
        })
    }

    /// [`Self::guest_chunks_used`], and the slack, in one walk of the open
    /// chunks (`kv` the kv shape): the slack is
    /// whole chunks' worth of free slots inside the chunks the state shapes
    /// beside kv (records, rs and window buffers) hold open: room only that
    /// shape can use. The runtime charges those shapes as if packed, so a
    /// target that left this slack in would state kv room no slot backs, and
    /// a fire granted against it would find no device slot.
    fn open_chunk_tallies(&self, kv: ShapeId) -> (u32, u32) {
        let mut guest = 0u32;
        // (shape, free slots, slots a chunk): a pool holds a handful of
        // shapes beside kv.
        let mut free: Vec<(ShapeId, u64, u32)> = Vec::new();
        for chunk in self.open_chunks.values() {
            if chunk.shape == kv {
                continue;
            }
            if !self.is_state_shape(chunk.shape) {
                guest += 1;
                continue;
            }
            let at = match free.iter().position(|(shape, _, _)| *shape == chunk.shape) {
                Some(at) => at,
                None => {
                    free.push((chunk.shape, 0, chunk.slots_per_chunk.max(1)));
                    free.len() - 1
                }
            };
            free[at].1 += chunk.free_indices.len() as u64;
        }
        let slack = free
            .iter()
            .map(|&(_, slots, spc)| u32::try_from(slots / u64::from(spc)).unwrap_or(u32::MAX))
            .sum();
        (guest, slack)
    }

    /// Chunks the kv target keeps back for slack the non-kv state shapes may
    /// open later, given the kv chunks' capacity: kv granted against room
    /// that slack then takes has no slot when its fire lands. Only on a pool
    /// that holds such shapes; 4 chunks at most, and a pool keeps back one
    /// chunk in 64 of its kv chunks at most.
    fn headroom_of(&self, kv_capacity: u32) -> u32 {
        const HEADROOM: u32 = 4;
        let holds_non_kv = self.rs_buf_shape.is_some()
            || self.win_buf_shape.is_some()
            || !self.record_shapes.is_empty();
        if !holds_non_kv {
            return 0;
        }
        // A small pool keeps back a share, not the whole headroom: one chunk
        // in 64 at most.
        HEADROOM.min(kv_capacity / 64)
    }

    #[must_use]
    pub fn capacity_event(&self, pressure: f32, host_room: Option<i64>) -> ShardEvent {
        ShardEvent::CapacityChanged {
            target_capacity_pages: self.target_kv_capacity_pages(),
            pinned_pages: self.pinned_kv_pages(),
            max_fire_tokens: self.max_fire_tokens(),
            pressure,
            host_room,
        }
    }

    /// A `CapacityChanged` when the kv the pool can hand out moved since the
    /// last one stated. Guest state (instance scratch, channel slots) takes
    /// chunks beside kv, so binding or closing a guest moves it; the runtime
    /// sizes its kv pool by the last stated figure, and a pool that states
    /// more than it holds is refused at the shard.
    pub fn capacity_event_if_changed(&mut self) -> Option<ShardEvent> {
        if !self.initialized || self.kv_shape.is_none() {
            return None;
        }
        let target = self.target_kv_capacity_pages();
        if self.reported_kv_target == Some(target) {
            return None;
        }
        self.reported_kv_target = Some(target);
        Some(self.capacity_event(self.last_pressure as f32, None))
    }

    fn take_free_logical_below(&mut self, phys_limit: u32) -> Option<u32> {
        let chosen = self
            .free_logical
            .iter()
            .copied()
            .find(|&l| self.table.physical(l).is_some_and(|p| p < phys_limit))?;
        self.free_logical.remove(&chosen);
        Some(chosen)
    }

    fn try_commit_more_segments(&mut self, engine: &mut dyn DeviceDriver) -> Result<bool> {
        if !self.supports_pool || self.facts.segments.growth == Growth::Fixed {
            return Ok(false);
        }
        let max_segs = self
            .state_phys_limit()
            .div_ceil(self.segment_chunks)
            .min(self.max_segments);
        if self.committed_segments >= max_segs {
            return Ok(false);
        }
        let next = self.committed_segments + 1;
        engine.commit_segments(next)?;
        self.committed_segments = next;
        Ok(true)
    }

    /// Commits, in one growth, the segments a batch's new records and kv
    /// pages lack of committed room: `records` records new to the pool and
    /// `kv_pages` kv pages. Taken a slot at a time, the pool grows a segment
    /// a call, and a segment's growth costs its residency commit and its
    /// heaps' first touch once a call; a batch of records grows the
    /// segments it needs together. What is committed is what the batch
    /// takes, within the budget the pool would grow to anyway
    /// ([`Self::try_commit_more_segments`]).
    pub fn grow_ahead(
        &mut self,
        engine: &mut dyn DeviceDriver,
        records: u32,
        kv_pages: u32,
    ) -> Result<()> {
        if !self.initialized
            || !self.supports_pool
            || self.facts.segments.growth == Growth::Fixed
            || (records == 0 && kv_pages == 0)
        {
            return Ok(());
        }
        let max_segs = self
            .state_phys_limit()
            .div_ceil(self.segment_chunks)
            .min(self.max_segments);
        if self.committed_segments >= max_segs {
            return Ok(());
        }
        // Each tally stops once it covers what the batch takes: a batch
        // that fits, as most do, pays a few chunks' look, not a walk of a
        // pool of thousands (it runs on every batch that allocates).
        let limit = self.committed_phys_limit();
        let below = |l: u32| self.table.physical(l).is_some_and(|p| p < limit);
        let open_free = |shape: ShapeMeta, wanted: u64| -> u64 {
            let mut free = 0u64;
            if let Some(set) = self.non_full_chunks.get(&shape.id) {
                for chunk in set
                    .iter()
                    .filter(|&&l| below(l))
                    .filter_map(|l| self.open_chunks.get(l))
                    .filter(|c| c.pinned_run.is_none())
                {
                    free += chunk.free_indices.len() as u64;
                    if free >= wanted {
                        break;
                    }
                }
            }
            free
        };
        let mut chunks = 0u64;
        let mut want = |shape: ShapeMeta, slots: u64| {
            let lacking = slots.saturating_sub(open_free(shape, slots));
            chunks += lacking.div_ceil(u64::from(shape.slots_per_chunk.max(1)));
        };
        if records > 0 {
            for meta in &self.record_shapes {
                want(
                    *meta,
                    u64::from(self.pieces_of(*meta, Some(1))) * u64::from(records),
                );
            }
        }
        if kv_pages > 0
            && let Some(kv) = self.kv_shape
        {
            want(kv, u64::from(kv_pages));
        }
        if chunks == 0 {
            return Ok(());
        }
        let free = self
            .free_logical
            .iter()
            .filter(|&&l| below(l))
            .take(usize::try_from(chunks).unwrap_or(usize::MAX))
            .count() as u64;
        let short = chunks.saturating_sub(free);
        if short == 0 {
            return Ok(());
        }
        let segments = u32::try_from(short.div_ceil(u64::from(self.segment_chunks.max(1))))
            .unwrap_or(u32::MAX);
        let target = self
            .committed_segments
            .saturating_add(segments)
            .min(max_segs);
        match engine.commit_segments(target) {
            Ok(()) => self.committed_segments = target,
            // The batch can still make room when its frees run.
            Err(Error::Exhausted { .. }) => {}
            Err(err) => return Err(err),
        }
        Ok(())
    }

    fn remove_open_chunk(&mut self, logical: u32) {
        if let Some(chunk) = self.open_chunks.remove(&logical)
            && let Some(set) = self.non_full_chunks.get_mut(&chunk.shape)
        {
            set.remove(&logical);
        }
    }

    fn try_alloc_slot_below(&mut self, meta: ShapeMeta, limit: u32) -> Option<u32> {
        let candidate = self.non_full_chunks.get(&meta.id).and_then(|set| {
            set.iter().copied().find(|&logical| {
                self.table.physical(logical).is_some_and(|p| p < limit)
                    && self
                        .open_chunks
                        .get(&logical)
                        .is_some_and(|c| c.pinned_run.is_none() && !c.free_indices.is_empty())
            })
        });
        if let Some(logical) = candidate
            && let Some(chunk) = self.open_chunks.get_mut(&logical)
            && chunk.pinned_run.is_none()
            && let Some(slot) = chunk.alloc_one(logical)
        {
            if chunk.free_indices.is_empty()
                && let Some(set) = self.non_full_chunks.get_mut(&meta.id)
            {
                set.remove(&logical);
            }
            return Some(slot);
        }
        let logical = self.take_free_logical_below(limit)?;
        let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
        let slot = chunk.alloc_one(logical).expect("fresh chunk has free slot");
        if chunk.pinned_run.is_none() && !chunk.free_indices.is_empty() {
            self.non_full_chunks
                .entry(meta.id)
                .or_default()
                .insert(logical);
        }
        self.open_chunks.insert(logical, chunk);
        Some(slot)
    }

    /// Kv pages stay in the slots they were given: a pool one of several
    /// shards (a stage's or a rank's), whose steps are resolved to device
    /// slots before the fire that carries them.
    pub fn bar_kv_moves(&mut self, barred: bool) {
        self.kv_moves_barred = barred;
    }

    /// `id` is bound to a program that computes its geometry on the device.
    pub fn note_device_geometry(&mut self, id: InstanceId) {
        self.device_geometry.insert(id);
    }

    /// Kv chunks emptied into the others' free slots so far.
    #[must_use]
    pub fn kv_chunks_relocated(&self) -> u64 {
        self.kv_chunks_relocated
    }

    /// Whether a live kv page may be moved to another device slot now. Only
    /// the pool holds a page's slot (a fire's tables are translated as it
    /// is submitted, [`Self::translate_step`]), but for: another shard of
    /// its group, a program that keeps page lists on the device, and the
    /// steps of the frame being translated.
    fn kv_pages_may_move(&self) -> bool {
        self.supports_tiers
            && !self.kv_moves_barred
            && !self.growing_records
            && self.device_geometry.is_empty()
    }

    /// Empties kv chunk `victim` into free slots of the other kv chunks
    /// below `limit`, on the device, and gives the chunk back: its live
    /// pages, pinned ones too, keep their ids and what they hold, at new
    /// slots. The copy is ordered on the engine's stream behind every fire
    /// submitted and ahead of every later one, so a fire in flight reads
    /// and writes the old slots and the next one the new. `false`, with
    /// nothing moved, where the others have not the room.
    fn relocate_kv_chunk(
        &mut self,
        engine: &mut dyn DeviceDriver,
        victim: u32,
        limit: u32,
    ) -> Result<bool> {
        let Some(kv) = self.kv_shape else {
            return Ok(false);
        };
        let spc = kv.slots_per_chunk.max(1);
        let Some(live) = self
            .open_chunks
            .get(&victim)
            .filter(|chunk| chunk.shape == kv.id && chunk.pinned_run.is_none())
            .map(|chunk| chunk.slots_per_chunk as usize - chunk.free_indices.len())
        else {
            return Ok(false);
        };
        let moved: Vec<(u32, PageState, u32)> = self
            .kv_pages
            .iter()
            .enumerate()
            .filter_map(|(id, state)| {
                let state = (*state)?;
                let slot = match state {
                    PageState::Pinned { device_slot }
                    | PageState::UnpinnedResident { device_slot, .. } => device_slot,
                    PageState::Swapped { .. } => return None,
                };
                (slot / spc == victim).then_some((id as u32, state, slot))
            })
            .collect();
        // Every live slot of it is a kv page the pool knows: one that is
        // not (a slot taken and not yet stated) stays where it is.
        if moved.len() != live {
            return Ok(false);
        }
        let room: usize = self.non_full_chunks.get(&kv.id).map_or(0, |set| {
            set.iter()
                .filter(|&&l| l != victim && self.table.physical(l).is_some_and(|p| p < limit))
                .filter_map(|l| self.open_chunks.get(l))
                .map(|chunk| chunk.free_indices.len())
                .sum()
        });
        if room < live {
            return Ok(false);
        }
        // Out of the chunks a slot is taken from, so none of its own is.
        let listed = self
            .non_full_chunks
            .get_mut(&kv.id)
            .is_some_and(|set| set.remove(&victim));
        let mut taken = Vec::with_capacity(live);
        for _ in 0..live {
            match self.try_alloc_slot_below(kv, limit) {
                Some(slot) => taken.push(slot),
                None => break,
            }
        }
        let copied = if taken.len() == live && live > 0 {
            engine.copy_kv(&engine::KvCopy {
                src: self.device_domain,
                dst: self.device_domain,
                src_page_ids: moved.iter().map(|&(_, _, slot)| slot).collect(),
                dst_page_ids: taken.clone(),
                moves: Vec::new(),
                windowed: Vec::new(),
            })
        } else {
            Ok(())
        };
        // Whoever takes the chunk next may zero it from the host, which no stream orders.
        let copied = copied.and_then(|()| engine.settle_copies());
        if taken.len() != live || copied.is_err() {
            for slot in taken {
                self.free_device_slot(kv, slot);
            }
            if listed {
                self.non_full_chunks
                    .entry(kv.id)
                    .or_default()
                    .insert(victim);
            }
            return copied.map(|()| false);
        }
        for (&(id, state, _), &slot) in moved.iter().zip(&taken) {
            // Its mode and tick stand, so its place in the eviction order
            // does too.
            let state = match state {
                PageState::Pinned { .. } => PageState::Pinned { device_slot: slot },
                PageState::UnpinnedResident { mode, tick, .. } => PageState::UnpinnedResident {
                    device_slot: slot,
                    mode,
                    tick,
                },
                swapped @ PageState::Swapped { .. } => swapped,
            };
            self.page_put(PageKind::Kv, id, state);
        }
        for &(_, _, slot) in &moved {
            self.free_device_slot(kv, slot);
        }
        self.kv_chunks_relocated += 1;
        if self.kv_chunks_relocated <= 8 || self.kv_chunks_relocated.is_power_of_two() {
            tracing::info!(
                target: "shard::vm_pool",
                chunk = victim,
                pages = live,
                relocated = self.kv_chunks_relocated,
                "vm_pool: a kv chunk emptied into the others' free slots"
            );
        }
        Ok(true)
    }

    /// Frees one whole chunk below `limit` where kv's free slots lie
    /// scattered over its chunks: the emptiest kv chunk is emptied into the
    /// others ([`Self::relocate_kv_chunk`]). The runtime counts kv pages as
    /// if packed, so room it grants a shape that takes whole chunks (a
    /// state record) is there only once kv is packed.
    fn free_chunk_by_packing_kv(
        &mut self,
        engine: &mut dyn DeviceDriver,
        limit: u32,
    ) -> Result<bool> {
        if !self.kv_pages_may_move() {
            return Ok(false);
        }
        let Some(kv) = self.kv_shape else {
            return Ok(false);
        };
        let mut victims: Vec<(usize, u32)> = self
            .non_full_chunks
            .get(&kv.id)
            .into_iter()
            .flatten()
            .filter(|&&l| self.table.physical(l).is_some_and(|p| p < limit))
            .filter_map(|&l| {
                let chunk = self.open_chunks.get(&l)?;
                chunk
                    .pinned_run
                    .is_none()
                    .then_some((chunk.free_indices.len(), l))
            })
            .collect();
        // The emptiest first: the fewest pages to move.
        victims.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, victim) in victims.into_iter().take(4) {
            if self.relocate_kv_chunk(engine, victim, limit)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn alloc_device_slot(
        &mut self,
        engine: &mut dyn DeviceDriver,
        meta: ShapeMeta,
        events: &mut Vec<ShardEvent>,
    ) -> Result<u32> {
        let limit = self.committed_phys_limit();
        if let Some(slot) = self.try_alloc_slot_below(meta, limit) {
            return Ok(slot);
        }
        let refusal = match self.try_commit_more_segments(engine) {
            Ok(true) => {
                if let Some(slot) = self.try_alloc_slot_below(meta, self.committed_phys_limit()) {
                    return Ok(slot);
                }
                None
            }
            Ok(false) => None,
            Err(err @ Error::Exhausted { .. }) => Some(err),
            Err(err) => return Err(err),
        };
        if self.reclaim_until(
            engine,
            Some(meta.id),
            self.committed_phys_limit(),
            false,
            events,
        )? && let Some(slot) = self.try_alloc_slot_below(meta, self.committed_phys_limit())
        {
            return Ok(slot);
        }
        // No chunk is free, but kv's free slots may add up to one: a shape
        // that is not kv takes a chunk kv is packed out of.
        if self.kv_shape.is_some_and(|kv| kv.id != meta.id)
            && self.free_chunk_by_packing_kv(engine, self.committed_phys_limit())?
            && let Some(slot) = self.try_alloc_slot_below(meta, self.committed_phys_limit())
        {
            return Ok(slot);
        }
        // Short only of what the pressure governor trimmed: live state is
        // never given up for a yield, so the slot comes from the budget
        // before it, and the debt this leaves (`pinned_pages` past
        // `target_capacity_pages`) has the runtime preempt by priority until
        // the pool is back within the trimmed target.
        let trimmed = self.budget_chunks;
        let hard = self.hard_budget_chunks();
        if hard > trimmed {
            self.budget_chunks = hard;
            // A higher limit can expose slots in segments already backed.
            let mut slot = self.try_alloc_slot_below(meta, self.committed_phys_limit());
            while slot.is_none()
                && refusal.is_none()
                && self
                    .try_commit_more_segments(engine)
                    .inspect_err(|_| self.budget_chunks = trimmed)?
            {
                slot = self.try_alloc_slot_below(meta, self.committed_phys_limit());
            }
            self.budget_chunks = trimmed;
            if let Some(slot) = slot {
                events.push(self.capacity_event(self.last_pressure as f32, None));
                return Ok(slot);
            }
        }
        self.log_exhausted(meta);
        Err(refusal.unwrap_or(Error::Exhausted {
            resource: "kv_pages",
            wanted: 1,
            available: 0,
        }))
    }

    /// Says, now and then, how the pool stood when a slot could not be had.
    fn log_exhausted(&self, meta: ShapeMeta) {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n >= 8 && !n.is_power_of_two() {
            return;
        }
        let limit = self.committed_phys_limit();
        let free_below = self
            .free_logical
            .iter()
            .filter(|&&l| self.table.physical(l).is_some_and(|p| p < limit))
            .count();
        let kv_chunks = self
            .kv_shape
            .and_then(|s| self.non_full_chunks.get(&s.id))
            .map_or(0, BTreeSet::len);
        let mut by_shape: std::collections::BTreeMap<u32, (u32, u32)> = Default::default();
        for (&logical, chunk) in &self.open_chunks {
            let below = self.table.physical(logical).is_some_and(|p| p < limit);
            let e = by_shape.entry(chunk.shape.0).or_default();
            if below { e.0 += 1 } else { e.1 += 1 }
        }
        let by_shape = format!("{by_shape:?}");
        tracing::warn!(
            target: "shard::vm_pool",
            refusals = n + 1,
            by_shape_below_above = %by_shape,
            guest_used = self.guest_chunks_used(),
            guest_reserve = self.guest_reserve_chunks(),
            safe_state = self.safe_state_chunks_capacity(),
            target_pages = self.target_kv_capacity_pages(),
            shape = ?meta.id,
            total_chunks = self.facts.total_chunks,
            budget_chunks = self.budget_chunks,
            reserved_top = self.reserved_top_chunks(),
            rung = self.current_rung_idx,
            committed_limit = limit,
            free_logical = self.free_logical.len(),
            free_below,
            kv_non_full_chunks = kv_chunks,
            kv_live = self.kv_live_count,
            pinned_kv = self.pinned_kv_count,
            preserve_lru = self.preserve_lru.len(),
            droppable_lru = self.droppable_lru.len(),
            records = self.records.len(),
            lent = self.lent.len(),
            reserved = self.reserved_chunks.len(),
            host_free_chunks = self.host_tier.free_chunks.len(),
            "vm_pool: no device slot"
        );
    }

    fn free_device_slot(&mut self, meta: ShapeMeta, slot_ref: u32) {
        let logical = slot_ref / meta.slots_per_chunk.max(1);
        let mut should_remove = false;
        let mut mark_non_full = None;
        if let Some(chunk) = self.open_chunks.get_mut(&logical) {
            chunk.free_one(slot_ref);
            if chunk.is_empty() && chunk.pinned_run.is_none() {
                should_remove = true;
            } else if chunk.pinned_run.is_none() && !chunk.free_indices.is_empty() {
                mark_non_full = Some(chunk.shape);
            }
        }
        if should_remove {
            self.remove_open_chunk(logical);
            self.free_logical.insert(logical);
        } else if let Some(shape) = mark_non_full {
            self.non_full_chunks
                .entry(shape)
                .or_default()
                .insert(logical);
        }
    }

    fn reclaim_until(
        &mut self,
        engine: &mut dyn DeviceDriver,
        prefer_shape: Option<ShapeId>,
        limit: u32,
        need_whole_chunk: bool,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let satisfied = |this: &Self| -> bool {
            if need_whole_chunk {
                this.free_logical
                    .iter()
                    .any(|&l| this.table.physical(l).is_some_and(|p| p < limit))
            } else {
                prefer_shape.is_some_and(|s| this.has_slot_or_chunk_below(s, limit))
            }
        };
        while let Some((_, kind, id, slot, shape)) =
            self.next_eviction_page(UnpinMode::Droppable, prefer_shape, None)
        {
            self.remove_page_state(kind, id);
            self.free_device_slot(shape, slot);
            Self::push_evicted(events, kind, id);
            if satisfied(self) {
                return Ok(true);
            }
        }
        while let Some(id) = self.oldest_unpinned_record(UnpinMode::Droppable) {
            if let Some(RecordState::UnpinnedResident { pieces, .. }) = self.records.remove(&id) {
                self.free_record_device_pieces(pieces);
                Self::push_evicted(events, PageKind::Record, id);
            }
            if satisfied(self) {
                return Ok(true);
            }
        }
        if self
            .lent
            .keys()
            .any(|&l| self.table.physical(l).is_some_and(|p| p < limit))
            && self.give_back_lent(engine, 1, None)?
            && satisfied(self)
        {
            return Ok(true);
        }
        while let Some((tick, kind, id, slot, shape)) =
            self.next_eviction_page(UnpinMode::Preserve, prefer_shape, None)
        {
            if !self.swap_out_page(engine, kind, id, slot, shape, tick)? {
                break;
            }
            if satisfied(self) {
                return Ok(true);
            }
        }
        while let Some(id) = self.oldest_unpinned_record(UnpinMode::Preserve) {
            if !self.swap_out_record(engine, id)? {
                break;
            }
            if satisfied(self) {
                return Ok(true);
            }
        }
        Ok(satisfied(self))
    }

    /// The slots of `shape` state can take without a give-back: free ones
    /// in its open chunks, every free chunk backed below the limit, and the
    /// chunks still to back up to it.
    fn slots_free_for(&self, shape: ShapeMeta) -> u32 {
        let limit = self.committed_phys_limit();
        let below = |l: u32| self.table.physical(l).is_some_and(|p| p < limit);
        let open: usize = self.non_full_chunks.get(&shape.id).map_or(0, |set| {
            set.iter()
                .filter(|&&l| below(l))
                .filter_map(|l| self.open_chunks.get(l))
                .map(|c| c.free_indices.len())
                .sum()
        });
        let free = self.free_logical.iter().filter(|&&l| below(l)).count();
        let to_back = if self.supports_pool && self.facts.segments.growth != Growth::Fixed {
            self.state_phys_limit().saturating_sub(limit)
        } else {
            0
        };
        let chunks = u32::try_from(free)
            .unwrap_or(u32::MAX)
            .saturating_add(to_back);
        u32::try_from(open)
            .unwrap_or(u32::MAX)
            .saturating_add(chunks.saturating_mul(shape.slots_per_chunk.max(1)))
    }

    fn has_slot_or_chunk_below(&self, shape: ShapeId, limit: u32) -> bool {
        self.non_full_chunks.get(&shape).is_some_and(|set| {
            set.iter()
                .any(|&l| self.table.physical(l).is_some_and(|p| p < limit))
        }) || self
            .free_logical
            .iter()
            .any(|&l| self.table.physical(l).is_some_and(|p| p < limit))
    }

    fn push_evicted(events: &mut Vec<ShardEvent>, kind: PageKind, id: u32) {
        if let Some(ShardEvent::EvictedDroppable { kind: last, pages }) = events.last_mut()
            && *last == kind
        {
            pages.push(id);
            return;
        }
        events.push(ShardEvent::EvictedDroppable {
            kind,
            pages: vec![id],
        });
    }

    fn copy_piece_lists(
        &self,
        engine: &mut dyn DeviceDriver,
        src: MemoryDomain,
        dst: MemoryDomain,
        src_pieces: &[(ShapeId, Vec<u32>)],
        dst_pieces: &[(ShapeId, Vec<u32>)],
        settle: bool,
    ) -> Result<()> {
        if !self.supports_tiers {
            return Err(Error::unsupported(engine.kind(), "copy_slots"));
        }
        for ((shape_id, s_slots), (_, d_slots)) in src_pieces.iter().zip(dst_pieces) {
            engine.copy_slots(&SlotCopy {
                shape: *shape_id,
                src,
                dst,
                slots: s_slots
                    .iter()
                    .copied()
                    .zip(d_slots.iter().copied())
                    .collect(),
                runs: Vec::new(),
            })?;
        }
        if settle {
            engine.settle_copies()?;
        }
        Ok(())
    }

    fn swap_out_page(
        &mut self,
        engine: &mut dyn DeviceDriver,
        kind: PageKind,
        id: u32,
        device_slot: u32,
        shape: ShapeMeta,
        tick: u64,
    ) -> Result<bool> {
        if !self.supports_tiers {
            return Ok(false);
        }
        let (dst, tier_slot) =
            if let Some(s) = self.host_tier.alloc_slot(shape.id, shape.slots_per_chunk) {
                (MemoryDomain::HostPinned, s)
            } else if let Some(s) = self.disk_tier.alloc_slot(shape.id, shape.slots_per_chunk) {
                (MemoryDomain::LocalDisk, s)
            } else {
                return Ok(false);
            };
        let copy = SlotCopy {
            shape: shape.id,
            src: self.device_domain,
            dst,
            slots: vec![(device_slot, tier_slot)],
            runs: Vec::new(),
        };
        if let Err(err) = engine
            .copy_slots(&copy)
            .and_then(|()| engine.settle_copies())
        {
            self.free_tier_slot(dst, shape.slots_per_chunk, tier_slot);
            return Err(err);
        }
        self.free_device_slot(shape, device_slot);
        if matches!(dst, MemoryDomain::HostPinned) {
            self.host_swap_out_pages += 1;
            let n = self.host_swap_out_pages;
            if n == 1 || n.is_multiple_of(64) {
                tracing::info!(
                    target: "shard::vm_pool",
                    host_swap_out_pages = self.host_swap_out_pages,
                    host_swap_in_pages = self.host_swap_in_pages,
                    host_swap_out_records = self.host_swap_out_records,
                    host_swap_in_records = self.host_swap_in_records,
                    "vm_pool host tier swap_out page"
                );
            }
        }
        self.set_page_state(
            kind,
            id,
            PageState::Swapped {
                domain: dst,
                tier_slot,
                tick,
            },
        );
        Ok(true)
    }

    fn free_record_tier_pieces(&mut self, domain: MemoryDomain, pieces: RecordPieces) {
        let tier = match domain {
            MemoryDomain::HostPinned => &mut self.host_tier,
            MemoryDomain::LocalDisk => &mut self.disk_tier,
            _ => return,
        };
        tier.free_pieces(&self.shapes_by_id, pieces);
    }

    fn swap_out_record(&mut self, engine: &mut dyn DeviceDriver, id: u32) -> Result<bool> {
        let (pieces, tick) = match self.records.get(&id) {
            Some(RecordState::UnpinnedResident {
                pieces,
                mode: UnpinMode::Preserve,
                tick,
            }) => (pieces.clone(), *tick),
            _ => return Ok(false),
        };
        if !self.supports_tiers {
            return Ok(false);
        }
        let tiers = [&mut self.host_tier, &mut self.disk_tier];
        let Some((domain, dst_pieces)) = tiers.into_iter().find_map(|tier| {
            let domain = tier.domain?;
            Some((domain, tier.alloc_pieces(&self.shapes_by_id, &pieces)?))
        }) else {
            return Ok(false);
        };
        if let Err(err) = self.copy_piece_lists(
            engine,
            self.device_domain,
            domain,
            &pieces,
            &dst_pieces,
            true,
        ) {
            self.free_record_tier_pieces(domain, dst_pieces);
            return Err(err);
        }
        self.free_record_device_pieces(pieces);
        if matches!(domain, MemoryDomain::HostPinned) {
            self.host_swap_out_records += 1;
            let n = self.host_swap_out_records;
            if n == 1 || n.is_multiple_of(16) {
                tracing::info!(
                    target: "shard::vm_pool",
                    host_swap_out_pages = self.host_swap_out_pages,
                    host_swap_in_pages = self.host_swap_in_pages,
                    host_swap_out_records = self.host_swap_out_records,
                    host_swap_in_records = self.host_swap_in_records,
                    "vm_pool host tier swap_out record"
                );
            }
        }
        self.records.insert(
            id,
            RecordState::Swapped {
                domain,
                pieces: dst_pieces,
                tick,
            },
        );
        Ok(true)
    }

    fn free_tier_slot(&mut self, domain: MemoryDomain, slots_per_chunk: u32, slot_ref: u32) {
        if let Some(t) = self.tier_mut(domain) {
            t.free_slot(slots_per_chunk, slot_ref);
        }
    }

    // --- Logical VM 4-Verb Pages ---

    pub fn alloc_pages(
        &mut self,
        engine: &mut dyn DeviceDriver,
        kind: PageKind,
        pages: &[u32],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pages.is_empty() || !self.places(kind) {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        // A page already swapped out is brought back as a pin brings it: an
        // allocation asks for the page pinned, and a batch the runtime sends
        // again after a later op in it failed repeats allocations that took,
        // whose pages may have been unpinned and swapped out since.
        let swapped: Vec<u32> = pages
            .iter()
            .copied()
            .filter(|&lid| matches!(self.page_get(kind, lid), Some(PageState::Swapped { .. })))
            .collect();
        if !swapped.is_empty() {
            self.pin_pages(engine, kind, &swapped, events)?;
        }
        // State comes before the weight caches' loan: what the request
        // lacks of free room is taken back in one give-back, not a chunk
        // per page.
        let fresh = pages
            .iter()
            .filter(|&&lid| self.page_get(kind, lid).is_none())
            .count();
        self.evict_cold(
            shape,
            u32::try_from(fresh).unwrap_or(u32::MAX),
            false,
            events,
        );
        let lacking = u32::try_from(fresh)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.slots_free_for(shape));
        if lacking > 0 && !self.lent.is_empty() {
            let chunks = lacking.div_ceil(shape.slots_per_chunk.max(1));
            self.give_back_lent(engine, chunks, None)?;
        }
        let mut newly = Vec::with_capacity(pages.len());
        let rollback = |this: &mut Self, newly: Vec<(u32, u32)>| {
            for (lid, slot) in newly {
                this.remove_page_state(kind, lid);
                this.free_device_slot(shape, slot);
            }
        };
        for &lid in pages {
            if let Some(existing) = self.page_get(kind, lid) {
                match existing {
                    PageState::Pinned { .. } => continue,
                    PageState::UnpinnedResident { device_slot, .. } => {
                        self.set_page_pinned_lazy_lru(kind, lid, device_slot);
                        continue;
                    }
                    PageState::Swapped { .. } => {
                        rollback(self, newly);
                        return Err(Error::Invalid(format!(
                            "AllocPages({kind:?}, {lid}): page is swapped; use PinPages"
                        )));
                    }
                }
            }
            match self.alloc_device_slot(engine, shape, events) {
                Ok(slot) => {
                    self.set_page_state(kind, lid, PageState::Pinned { device_slot: slot });
                    newly.push((lid, slot));
                }
                Err(err) => {
                    rollback(self, newly);
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    pub fn unpin_pages(
        &mut self,
        engine: &mut dyn DeviceDriver,
        kind: PageKind,
        pages: &[u32],
        mode: UnpinMode,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pages.is_empty() || !self.places(kind) {
            return Ok(());
        }
        let tick = self.next_tick();
        for &lid in pages {
            if let Some(state) = self.page_get(kind, lid) {
                match state {
                    PageState::Pinned { device_slot }
                    | PageState::UnpinnedResident { device_slot, .. } => {
                        self.set_page_state(
                            kind,
                            lid,
                            PageState::UnpinnedResident {
                                device_slot,
                                mode,
                                tick,
                            },
                        );
                    }
                    PageState::Swapped {
                        domain, tier_slot, ..
                    } if mode == UnpinMode::Droppable => {
                        let shape = self.shape_for_kind(kind)?;
                        self.remove_page_state(kind, lid);
                        self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
                    }
                    PageState::Swapped { .. } => {}
                }
            }
        }
        self.compact_lru_if_bloated(mode);
        if self.committed_segments.saturating_mul(self.segment_chunks) > self.state_phys_limit() {
            self.reclaim_to_budget(engine, events)?;
        }
        Ok(())
    }

    pub fn pin_pages(
        &mut self,
        engine: &mut dyn DeviceDriver,
        kind: PageKind,
        pages: &[u32],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pages.is_empty() || !self.places(kind) {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        // Validate every page exists and detect whether any page is swapped
        // before mutating state so the common resident-only fast path does
        // zero heap allocations and zero LRU tree updates.
        let mut any_swapped = false;
        for &lid in pages {
            match self.page_get(kind, lid) {
                Some(PageState::Swapped { .. }) => any_swapped = true,
                Some(_) => {}
                None => {
                    return Err(Error::NotResident {
                        kind: match kind {
                            PageKind::Kv => "Kv",
                            PageKind::RsBuffer => "RsBuffer",
                            PageKind::WindowBuffer => "WindowBuffer",
                            PageKind::Record => "Record",
                        },
                        id: lid,
                    });
                }
            }
        }
        if !any_swapped {
            for &lid in pages {
                if let Some(PageState::UnpinnedResident { device_slot, .. }) =
                    self.page_get(kind, lid)
                {
                    self.set_page_pinned_lazy_lru(kind, lid, device_slot);
                }
            }
            return Ok(());
        }

        let (mut flipped, mut swapped) = (Vec::new(), Vec::new());
        for &lid in pages {
            match self.page_get(kind, lid).unwrap() {
                PageState::Pinned { .. } => {}
                prev @ PageState::UnpinnedResident { device_slot, .. } => {
                    self.set_page_pinned_lazy_lru(kind, lid, device_slot);
                    flipped.push((lid, prev));
                }
                PageState::Swapped {
                    domain,
                    tier_slot,
                    tick,
                } => swapped.push((lid, domain, tier_slot, tick)),
            }
        }

        let mut allocated = Vec::with_capacity(swapped.len());
        let rollback = |this: &mut Self,
                        allocated: Vec<(u32, MemoryDomain, u32, u64, u32)>,
                        flipped: Vec<(u32, PageState)>| {
            for (_, _, _, _, dev) in allocated {
                this.free_device_slot(shape, dev);
            }
            for (lid, prev) in flipped {
                this.set_page_state(kind, lid, prev);
            }
        };
        for (lid, domain, tier_slot, tick) in swapped {
            match self.alloc_device_slot(engine, shape, events) {
                Ok(dev) => allocated.push((lid, domain, tier_slot, tick, dev)),
                Err(err) => {
                    rollback(self, allocated, flipped);
                    return Err(err);
                }
            }
        }
        let mut by_domain: BTreeMap<u8, (MemoryDomain, Vec<(u32, u32)>)> = BTreeMap::new();
        for &(_, domain, tier_slot, _, dev) in &allocated {
            let key = match domain {
                MemoryDomain::HostPinned => 0,
                MemoryDomain::LocalDisk => 1,
                _ => 2,
            };
            by_domain
                .entry(key)
                .or_insert_with(|| (domain, Vec::new()))
                .1
                .push((tier_slot, dev));
        }
        let copy_res = (|| -> Result<()> {
            if !self.supports_tiers {
                return Err(Error::unsupported(engine.kind(), "copy_slots"));
            }
            for (_, (src, slots)) in by_domain {
                engine.copy_slots(&SlotCopy {
                    shape: shape.id,
                    src,
                    dst: self.device_domain,
                    slots,
                    runs: Vec::new(),
                })?;
            }
            engine.settle_copies()
        })();
        if let Err(err) = copy_res {
            rollback(self, allocated, flipped);
            return Err(err);
        }
        let mut swapped_in_host = 0u64;
        for (lid, domain, tier_slot, _, device_slot) in allocated {
            if matches!(domain, MemoryDomain::HostPinned) {
                swapped_in_host += 1;
            }
            self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
            self.set_page_state(kind, lid, PageState::Pinned { device_slot });
        }
        if swapped_in_host > 0 {
            let prev = self.host_swap_in_pages;
            self.host_swap_in_pages += swapped_in_host;
            if prev == 0 || (self.host_swap_in_pages / 64) > (prev / 64) {
                tracing::info!(
                    target: "shard::vm_pool",
                    host_swap_out_pages = self.host_swap_out_pages,
                    host_swap_in_pages = self.host_swap_in_pages,
                    host_swap_out_records = self.host_swap_out_records,
                    host_swap_in_records = self.host_swap_in_records,
                    "vm_pool host tier swap_in pages"
                );
            }
        }
        Ok(())
    }

    pub fn free_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if !self.initialized || pages.is_empty() || !self.places(kind) {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        for &lid in pages {
            if let Some(state) = self.remove_page_state(kind, lid) {
                match state {
                    PageState::Pinned { device_slot }
                    | PageState::UnpinnedResident { device_slot, .. } => {
                        self.free_device_slot(shape, device_slot)
                    }
                    PageState::Swapped {
                        domain, tier_slot, ..
                    } => self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot),
                }
            }
        }
        Ok(())
    }

    /// Logical CoW page cloning (`src_logical -> dst_logical`): resolves physical
    /// backing autonomously whether `src` is device-resident or swapped to Host/Disk,
    /// and ensures `dst` is pinned on the device before copying. Returns once the
    /// copies have run: the caller may then free `src` to an owner that writes it.
    pub fn clone_pages(
        &mut self,
        engine: &mut dyn DeviceDriver,
        kind: PageKind,
        pairs: &[(u32, u32)],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pairs.is_empty() || !self.places(kind) {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        let active: Vec<(u32, u32)> = pairs.iter().copied().filter(|(s, d)| s != d).collect();
        if active.is_empty() {
            return Ok(());
        }
        for &(src, dst) in &active {
            if self.page_get(kind, src).is_none() {
                return Err(Error::Invalid(format!(
                    "ClonePages({kind:?}, {src} -> {dst}): unknown or evicted source page"
                )));
            }
        }
        let mut missing_dst = Vec::new();
        let mut unpinned_dst = Vec::new();
        for &(_, dst) in &active {
            match self.page_get(kind, dst) {
                None => missing_dst.push(dst),
                Some(PageState::Pinned { .. }) => {}
                Some(PageState::UnpinnedResident { .. } | PageState::Swapped { .. }) => {
                    unpinned_dst.push(dst);
                }
            }
        }
        if !missing_dst.is_empty() {
            self.alloc_pages(engine, kind, &missing_dst, events)?;
        }
        if !unpinned_dst.is_empty() {
            self.pin_pages(engine, kind, &unpinned_dst, events)?;
        }
        let mut dev_pairs = Vec::new();
        let mut by_domain: BTreeMap<u8, (MemoryDomain, Vec<(u32, u32)>)> = BTreeMap::new();
        for &(src, dst) in &active {
            let dst_slot = match self.page_get(kind, dst) {
                Some(PageState::Pinned { device_slot }) => device_slot,
                other => {
                    return Err(Error::Invalid(format!(
                        "ClonePages({kind:?}, {src} -> {dst}): destination not pinned ({other:?})"
                    )));
                }
            };
            match self.page_get(kind, src) {
                Some(
                    PageState::Pinned { device_slot }
                    | PageState::UnpinnedResident { device_slot, .. },
                ) => {
                    dev_pairs.push((device_slot, dst_slot));
                }
                Some(PageState::Swapped {
                    domain, tier_slot, ..
                }) => {
                    let key = match domain {
                        MemoryDomain::HostPinned => 0,
                        MemoryDomain::LocalDisk => 1,
                        _ => 2,
                    };
                    by_domain
                        .entry(key)
                        .or_insert_with(|| (domain, Vec::new()))
                        .1
                        .push((tier_slot, dst_slot));
                }
                None => {
                    return Err(Error::Invalid(format!(
                        "ClonePages({kind:?}, {src} -> {dst}): source evicted during destination allocation"
                    )));
                }
            }
        }
        if !self.supports_tiers {
            return Err(Error::unsupported(engine.kind(), "clone_pages"));
        }
        if !dev_pairs.is_empty() {
            if kind == PageKind::Kv {
                let (src_page_ids, dst_page_ids): (Vec<u32>, Vec<u32>) =
                    dev_pairs.into_iter().unzip();
                engine.copy_kv(&engine::KvCopy {
                    src: self.device_domain,
                    dst: self.device_domain,
                    src_page_ids,
                    dst_page_ids,
                    moves: Vec::new(),
                    windowed: Vec::new(),
                })?;
            } else {
                engine.copy_slots(&SlotCopy {
                    shape: shape.id,
                    src: self.device_domain,
                    dst: self.device_domain,
                    slots: dev_pairs,
                    runs: Vec::new(),
                })?;
            }
        }
        for (_, (src, slots)) in by_domain {
            engine.copy_slots(&SlotCopy {
                shape: shape.id,
                src,
                dst: self.device_domain,
                slots,
                runs: Vec::new(),
            })?;
        }
        engine.settle_copies()
    }

    // --- Logical VM Records ---

    /// The pieces a record of shape `meta` takes: every one, but where its
    /// ring grows, the `ring` pieces asked for (at least one).
    fn pieces_of(&self, meta: ShapeMeta, ring: Option<u32>) -> u32 {
        match (self.ring, ring) {
            (Some((id, _)), Some(n)) if id == meta.id => n.clamp(1, meta.pieces),
            _ => meta.pieces,
        }
    }

    /// The ring pieces `pieces` holds (`None` where rings do not grow).
    fn ring_len(&self, pieces: &[(ShapeId, Vec<u32>)]) -> Option<u32> {
        let (id, _) = self.ring?;
        pieces
            .iter()
            .find(|(shape, _)| *shape == id)
            .map(|(_, slots)| slots.len() as u32)
    }

    /// The ring pieces a lane's rows `[0, end)` reach: its ring needs no
    /// more while they span no more than the ring holds unwrapped.
    fn ring_need(&self, end: u32) -> Option<u32> {
        let (id, rows) = self.ring?;
        let full = self.shapes_by_id.get(&id)?.pieces;
        Some(end.div_ceil(rows.max(1)).clamp(1, full))
    }

    /// `pieces` as the engine is handed them: a grown ring padded to its
    /// shape's pieces by its first piece. A fire reads and writes only the
    /// ring pages its rows reach ([`Self::grow_step_records`] maps them
    /// first), so a padding piece is never read nor written.
    fn padded(&self, pieces: &[(ShapeId, Vec<u32>)]) -> RecordPieces {
        let Some((id, _)) = self.ring else {
            return pieces.to_vec();
        };
        pieces
            .iter()
            .map(|(shape, slots)| {
                let mut slots = slots.clone();
                if *shape == id
                    && let (Some(&first), Some(meta)) =
                        (slots.first(), self.shapes_by_id.get(shape))
                {
                    slots.resize(meta.pieces as usize, first);
                }
                (*shape, slots)
            })
            .collect()
    }

    /// Maps the record `id`'s ring to `want` pieces, where it holds fewer.
    fn grow_record(
        &mut self,
        engine: &mut dyn DeviceDriver,
        id: u32,
        want: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        let Some((ring, _)) = self.ring else {
            return Ok(());
        };
        let Some(meta) = self.shapes_by_id.get(&ring).copied() else {
            return Ok(());
        };
        let want = want.min(meta.pieces);
        let have = match self.records.get(&id) {
            Some(RecordState::Pinned { pieces }) => self.ring_len(pieces).unwrap_or(meta.pieces),
            // A fire names only pinned records: translating it says so.
            _ => return Ok(()),
        };
        if have >= want {
            return Ok(());
        }
        self.evict_cold(meta, want - have, true, events);
        // What the growth lacks of free room is taken back from the weight
        // caches' loan in one give-back, as a record's pieces are.
        let lacking = (want - have)
            .saturating_sub(self.slots_free_for(meta))
            .div_ceil(meta.slots_per_chunk.max(1));
        if lacking > 0 && !self.lent.is_empty() {
            self.give_back_lent(engine, lacking, None)?;
        }
        let mut added = Vec::with_capacity((want - have) as usize);
        for _ in have..want {
            match self.alloc_device_slot(engine, meta, events) {
                Ok(slot) => added.push(slot),
                Err(err) => {
                    for slot in added {
                        self.free_device_slot(meta, slot);
                    }
                    return Err(err);
                }
            }
        }
        if let Some(RecordState::Pinned { pieces }) = self.records.get_mut(&id)
            && let Some((_, slots)) = pieces.iter_mut().find(|(shape, _)| *shape == ring)
        {
            slots.extend(added);
        } else {
            for slot in added {
                self.free_device_slot(meta, slot);
            }
        }
        Ok(())
    }

    /// Maps, before `step` is translated, the ring pages each lane's rows
    /// reach in the records it names: the record it reads, the one it
    /// writes and those its snapshots land in, all to one length (the
    /// engine composes a lane's table over its ring as one length, a
    /// snapshot's ring as long as the lane's).
    pub fn grow_step_records(
        &mut self,
        engine: &mut dyn DeviceDriver,
        step: &Step,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        // No kv page moves for it: the frame's earlier steps are translated.
        self.growing_records = true;
        let grown = self.grow_step_records_held(engine, step, events);
        self.growing_records = false;
        grown
    }

    fn grow_step_records_held(
        &mut self,
        engine: &mut dyn DeviceDriver,
        step: &Step,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || self.ring.is_none() {
            return Ok(());
        }
        let mut groups: Vec<(Vec<u32>, u32)> = Vec::new();
        for lane in &step.lanes {
            let LaneRecord::Pieces(pieces) = &lane.record else {
                continue;
            };
            if pieces.len() != 1 || pieces[0].1.len() != 1 {
                continue;
            }
            let [run, cow] = pieces[0].1[0];
            let end = [
                lane.kv.held.saturating_add(lane.tokens.len() as u32),
                lane.kv.write_end,
                lane.positions
                    .iter()
                    .max()
                    .map_or(0, |&p| p.saturating_add(1)),
            ]
            .into_iter()
            .max()
            .unwrap_or(0);
            let Some(need) = self.ring_need(end) else {
                return Ok(());
            };
            let mut ids = vec![run, cow];
            ids.extend(lane.rs_snapshots.iter().filter_map(logical_snapshot));
            groups.push((ids, need));
        }
        // Lanes sharing a record share its length: grown until every group
        // agrees.
        for _ in 0..4 {
            let mut changed = false;
            for (ids, need) in &groups {
                let want = ids
                    .iter()
                    .filter_map(|id| match self.records.get(id) {
                        Some(RecordState::Pinned { pieces }) => self.ring_len(pieces),
                        _ => None,
                    })
                    .fold(*need, u32::max);
                for &id in ids {
                    let before = match self.records.get(&id) {
                        Some(RecordState::Pinned { pieces }) => self.ring_len(pieces),
                        _ => None,
                    };
                    if before.is_some_and(|n| n < want) {
                        self.grow_record(engine, id, want, events)?;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }

    fn alloc_record_pieces(
        &mut self,
        engine: &mut dyn DeviceDriver,
        ring: Option<u32>,
        events: &mut Vec<ShardEvent>,
    ) -> Result<RecordPieces> {
        let shapes = self.record_shapes.clone();
        for meta in &shapes {
            self.evict_cold(*meta, self.pieces_of(*meta, ring), true, events);
        }
        // What the record's pieces lack of free room is taken back from the
        // weight caches' loan in one give-back, not a chunk a piece.
        let lacking: u32 = shapes
            .iter()
            .map(|meta| {
                self.pieces_of(*meta, ring)
                    .saturating_sub(self.slots_free_for(*meta))
                    .div_ceil(meta.slots_per_chunk.max(1))
            })
            .sum();
        if lacking > 0 && !self.lent.is_empty() {
            self.give_back_lent(engine, lacking, None)?;
        }
        let mut out = Vec::with_capacity(shapes.len());
        for meta in shapes {
            let count = self.pieces_of(meta, ring);
            let mut slots = Vec::with_capacity(count as usize);
            for _ in 0..count {
                match self.alloc_device_slot(engine, meta, events) {
                    Ok(s) => slots.push(s),
                    Err(err) => {
                        for s in slots {
                            self.free_device_slot(meta, s);
                        }
                        self.free_record_device_pieces(out);
                        return Err(err);
                    }
                }
            }
            out.push((meta.id, slots));
        }
        Ok(out)
    }

    fn free_record_device_pieces(&mut self, pieces: RecordPieces) {
        for (sid, slots) in pieces {
            if let Some(&meta) = self.shapes_by_id.get(&sid) {
                for s in slots {
                    self.free_device_slot(meta, s);
                }
            }
        }
    }

    fn drop_existing_record(&mut self, id: u32) {
        if let Some(prev) = self.records.remove(&id) {
            match prev {
                RecordState::Pinned { pieces } | RecordState::UnpinnedResident { pieces, .. } => {
                    self.free_record_device_pieces(pieces)
                }
                RecordState::Swapped { domain, pieces, .. } => {
                    self.free_record_tier_pieces(domain, pieces)
                }
            }
        }
    }

    pub fn alloc_record(
        &mut self,
        engine: &mut dyn DeviceDriver,
        id: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || self.record_shapes.is_empty() {
            return Ok(());
        }
        match self.records.get(&id) {
            Some(RecordState::Pinned { .. }) => return Ok(()),
            Some(RecordState::UnpinnedResident { .. }) => {
                if let Some(RecordState::UnpinnedResident { pieces, .. }) = self.records.remove(&id)
                {
                    self.records.insert(id, RecordState::Pinned { pieces });
                }
                return Ok(());
            }
            Some(RecordState::Swapped { .. }) => {
                return Err(Error::Invalid(format!(
                    "AllocRecord({id}): swapped; use PinRecords"
                )));
            }
            None => {}
        }
        // A new record's ring holds one piece until a lane's rows reach
        // past it.
        let pieces = self.alloc_record_pieces(engine, Some(1), events)?;
        self.records.insert(id, RecordState::Pinned { pieces });
        Ok(())
    }

    pub fn fork_record(
        &mut self,
        engine: &mut dyn DeviceDriver,
        src: u32,
        dst: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || self.record_shapes.is_empty() {
            return Ok(());
        }
        let (src_domain, src_pieces) = match self.records.get(&src) {
            Some(RecordState::Pinned { pieces } | RecordState::UnpinnedResident { pieces, .. }) => {
                (self.device_domain, pieces.clone())
            }
            Some(RecordState::Swapped { domain, pieces, .. }) => (*domain, pieces.clone()),
            None => {
                return Err(Error::Invalid(format!(
                    "ForkRecord({src} -> {dst}): source missing"
                )));
            }
        };
        let ring = self.ring_len(&src_pieces);
        let dst_pieces = self.alloc_record_pieces(engine, ring, events)?;
        if let Err(err) = self.copy_piece_lists(
            engine,
            src_domain,
            self.device_domain,
            &src_pieces,
            &dst_pieces,
            src_domain != self.device_domain,
        ) {
            self.free_record_device_pieces(dst_pieces);
            return Err(err);
        }
        self.drop_existing_record(dst);
        self.records
            .insert(dst, RecordState::Pinned { pieces: dst_pieces });
        Ok(())
    }

    pub fn unpin_records(
        &mut self,
        engine: &mut dyn DeviceDriver,
        records: &[u32],
        mode: UnpinMode,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || records.is_empty() {
            return Ok(());
        }
        let tick = self.next_tick();
        for &id in records {
            if let Some(entry) = self.records.remove(&id) {
                match entry {
                    RecordState::Pinned { pieces }
                    | RecordState::UnpinnedResident { pieces, .. } => {
                        self.records
                            .insert(id, RecordState::UnpinnedResident { pieces, mode, tick });
                    }
                    RecordState::Swapped {
                        domain,
                        pieces,
                        tick: pt,
                    } => {
                        if mode == UnpinMode::Droppable {
                            self.free_record_tier_pieces(domain, pieces);
                        } else {
                            self.records.insert(
                                id,
                                RecordState::Swapped {
                                    domain,
                                    pieces,
                                    tick: pt,
                                },
                            );
                        }
                    }
                }
            }
        }
        if self.committed_segments.saturating_mul(self.segment_chunks) > self.state_phys_limit() {
            self.reclaim_to_budget(engine, events)?;
        }
        Ok(())
    }

    pub fn pin_records(
        &mut self,
        engine: &mut dyn DeviceDriver,
        records: &[u32],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || records.is_empty() {
            return Ok(());
        }
        for &id in records {
            if !self.records.contains_key(&id) {
                return Err(Error::NotResident { kind: "Record", id });
            }
        }
        let (mut flipped, mut swapped) = (Vec::new(), Vec::new());
        for &id in records {
            match self.records.get(&id).cloned().unwrap() {
                RecordState::Pinned { .. } => {}
                prev @ RecordState::UnpinnedResident { .. } => {
                    if let RecordState::UnpinnedResident { pieces, .. } = &prev {
                        self.records.insert(
                            id,
                            RecordState::Pinned {
                                pieces: pieces.clone(),
                            },
                        );
                    }
                    flipped.push((id, prev));
                }
                RecordState::Swapped { domain, pieces, .. } => swapped.push((id, domain, pieces)),
            }
        }
        if swapped.is_empty() {
            return Ok(());
        }

        let mut allocated: Vec<(u32, MemoryDomain, RecordPieces, RecordPieces)> =
            Vec::with_capacity(swapped.len());
        let rollback = |this: &mut Self,
                        allocated: Vec<(u32, MemoryDomain, RecordPieces, RecordPieces)>,
                        flipped: Vec<(u32, RecordState)>| {
            for (_, _, _, dst) in allocated {
                this.free_record_device_pieces(dst);
            }
            for (rid, prev) in flipped {
                this.records.insert(rid, prev);
            }
        };
        for (id, domain, src_pieces) in swapped {
            let ring = self.ring_len(&src_pieces);
            match self.alloc_record_pieces(engine, ring, events) {
                Ok(dst_pieces) => allocated.push((id, domain, src_pieces, dst_pieces)),
                Err(err) => {
                    rollback(self, allocated, flipped);
                    return Err(err);
                }
            }
        }
        let copy_res = (|| -> Result<()> {
            for (_, domain, src_p, dst_p) in &allocated {
                self.copy_piece_lists(engine, *domain, self.device_domain, src_p, dst_p, false)?;
            }
            if self.supports_tiers {
                engine.settle_copies()?;
            }
            Ok(())
        })();
        if let Err(err) = copy_res {
            rollback(self, allocated, flipped);
            return Err(err);
        }
        let mut swapped_in_host = 0u64;
        for (id, domain, src_pieces, dst_pieces) in allocated {
            if matches!(domain, MemoryDomain::HostPinned) {
                swapped_in_host += 1;
            }
            self.free_record_tier_pieces(domain, src_pieces);
            self.records
                .insert(id, RecordState::Pinned { pieces: dst_pieces });
        }
        if swapped_in_host > 0 {
            let prev = self.host_swap_in_records;
            self.host_swap_in_records += swapped_in_host;
            if prev == 0 || (self.host_swap_in_records / 16) > (prev / 16) {
                tracing::info!(
                    target: "shard::vm_pool",
                    host_swap_out_pages = self.host_swap_out_pages,
                    host_swap_in_pages = self.host_swap_in_pages,
                    host_swap_out_records = self.host_swap_out_records,
                    host_swap_in_records = self.host_swap_in_records,
                    "vm_pool host tier swap_in records"
                );
            }
        }
        Ok(())
    }

    pub fn free_records(&mut self, records: &[u32]) -> Result<()> {
        if self.initialized {
            for &id in records {
                self.drop_existing_record(id);
            }
        }
        Ok(())
    }

    // --- Autonomous Rung (`EnsureFireTokens`), Budget (`UpdateBudget`), & OS-Pressure Governor ---

    pub fn ensure_fire_tokens(
        &mut self,
        engine: &mut dyn DeviceDriver,
        min_tokens: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<u32> {
        if !self.initialized || self.facts.act_chunks.is_empty() {
            return Ok(min_tokens);
        }
        let target_idx = self
            .facts
            .act_chunks
            .iter()
            .position(|&(t, _)| t >= min_tokens)
            .ok_or_else(|| {
                Error::Impossible(format!(
                    "EnsureFireTokens({min_tokens}) exceeds max rung {}",
                    self.facts.act_chunks.last().map_or(0, |&(t, _)| t)
                ))
            })?;
        let old_tokens = self.max_fire_tokens();
        let (target_tokens, target_act) = self.facts.act_chunks[target_idx];
        if target_idx <= self.current_rung_idx {
            return Ok(old_tokens);
        }

        let target_top = target_act.max(self.facts.act_span_chunks.unwrap_or(0));
        let new_limit = self
            .facts
            .total_chunks
            .min(self.budget_chunks)
            .saturating_sub(target_top);
        self.evacuate_above(engine, new_limit, events)?;
        if self.supports_pool {
            engine.set_rung(old_tokens, target_tokens)?;
        }
        self.current_rung_idx = target_idx;
        events.push(self.capacity_event(
            self.last_pressure as f32,
            engine.host_room().and_then(|r| r().ok()),
        ));
        Ok(target_tokens)
    }

    fn sample_pressure(&mut self, engine: &dyn DeviceDriver, force: bool) -> f64 {
        if self.yield_ratio <= 0.0 {
            self.last_pressure = 0.0;
            return 0.0;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.pressure_source.is_none() {
                let resolved = if engine.host_room().is_some() {
                    engine::pressure::Source::of_this_system_beside_own()
                        .or_else(|_| engine::pressure::Source::of_this_system())
                } else {
                    engine::pressure::Source::of_this_system()
                };
                match resolved {
                    Ok(src) => self.pressure_source = Some(src),
                    Err(why) => {
                        if !self.last_pressure_failed {
                            tracing::warn!(%why, "shard memory governor: OS memory pressure source unavailable; reading 0");
                            self.last_pressure_failed = true;
                        }
                        self.last_pressure = 0.0;
                        return 0.0;
                    }
                }
            }
            let Some(source) = self.pressure_source.as_ref() else {
                return 0.0;
            };
            if !force
                && let (Some(at), Some(period)) = (self.last_pressure_at, source.period())
                && at.elapsed() < period
            {
                return self.last_pressure;
            }
            self.last_pressure_at = Some(std::time::Instant::now());
            match source.sample_beside(|| engine.own_memory_in_use()) {
                Ok(sample) => {
                    self.last_pressure_failed = false;
                    self.last_pressure = sample.pressure.clamp(0.0, 1.0);
                }
                Err(why) => {
                    if !self.last_pressure_failed {
                        tracing::warn!(source = source.name(), %why, "shard memory governor: pressure read failed; reading 0");
                        self.last_pressure_failed = true;
                    }
                    self.last_pressure = 0.0;
                }
            }
            self.last_pressure
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (engine, force);
            0.0
        }
    }

    /// The budget before the pressure governor's yield: the stated
    /// `budget_device`, else the pool less the held weights.
    fn hard_budget_chunks(&self) -> u32 {
        let (chunk_bytes, max_chunks) = (self.facts.chunk_bytes.max(1), self.facts.total_chunks);
        let min_top = self
            .facts
            .act_chunks
            .first()
            .map_or(0, |&(_, c)| c)
            .max(self.facts.act_span_chunks.unwrap_or(0));
        let min_floor = (self.reserved_chunks.len() as u32 + min_top + 1).min(max_chunks);
        match self.base_device_bytes {
            Some(bytes) => u32::try_from(bytes / chunk_bytes)
                .unwrap_or(max_chunks)
                .clamp(min_floor, max_chunks),
            None => max_chunks
                .saturating_sub(
                    u32::try_from(self.facts.held_bytes.div_ceil(chunk_bytes)).unwrap_or(0),
                )
                .clamp(min_floor, max_chunks),
        }
    }

    fn compute_effective_budget_chunks(
        &self,
        engine: &dyn DeviceDriver,
        pressure: f64,
    ) -> (u32, Option<i64>) {
        let (chunk_bytes, max_chunks) = (self.facts.chunk_bytes.max(1), self.facts.total_chunks);
        let min_top = self
            .facts
            .act_chunks
            .first()
            .map_or(0, |&(_, c)| c)
            .max(self.facts.act_span_chunks.unwrap_or(0));
        let min_floor = (self.reserved_chunks.len() as u32 + min_top + 1).min(max_chunks);
        let hard_chunks = self.hard_budget_chunks();
        let floor_bytes = u64::from(min_floor).saturating_mul(chunk_bytes);
        let ceiling_bytes = u64::from(hard_chunks).saturating_mul(chunk_bytes);
        let metal = engine.kind() == "metal";
        let pressure = if metal { 0.0 } else { pressure };
        let mut target_bytes = engine::memory::target(
            floor_bytes,
            ceiling_bytes,
            f64::from(self.yield_ratio),
            pressure,
        );
        let host_room = engine.host_room().and_then(|r| r().ok());
        if let Some(room) = host_room {
            let committed_chunks = self
                .committed_segments
                .saturating_mul(self.segment_chunks)
                .saturating_add(self.max_reserved_top_chunks())
                .min(max_chunks);
            let committed_bytes = u64::from(committed_chunks).saturating_mul(chunk_bytes);
            let room_cap = if room < 0 {
                committed_bytes.saturating_sub(room.unsigned_abs())
            } else {
                committed_bytes.saturating_add(room as u64)
            };
            target_bytes = target_bytes.min(room_cap).max(floor_bytes);
        }
        let target_chunks = u32::try_from(target_bytes / chunk_bytes)
            .unwrap_or(max_chunks)
            .clamp(min_floor, max_chunks);
        (target_chunks, host_room)
    }

    fn apply_effective_budget(
        &mut self,
        engine: &mut dyn DeviceDriver,
        target_chunks: u32,
        pressure: f64,
        host_room: Option<i64>,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        self.budget_chunks = target_chunks;
        let old_tokens = self.max_fire_tokens();
        let mut new_idx = self.current_rung_idx;
        while new_idx > 0
            && self.reserved_chunks.len() as u32 + self.facts.act_chunks[new_idx].1 + 1
                > self.budget_chunks
        {
            new_idx -= 1;
        }
        if new_idx != self.current_rung_idx {
            let new_tokens = self.facts.act_chunks[new_idx].0;
            if self.supports_pool {
                engine.set_rung(old_tokens, new_tokens)?;
            }
            self.current_rung_idx = new_idx;
        }
        self.reclaim_to_budget(engine, events)?;
        tracing::debug!(pressure, target_chunks, "shard applied memory budget");
        events.push(self.capacity_event(pressure as f32, host_room));
        Ok(())
    }

    pub fn update_budget(
        &mut self,
        engine: &mut dyn DeviceDriver,
        device_bytes: Option<u64>,
        yield_ratio: f32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized {
            return Ok(());
        }
        self.base_device_bytes = device_bytes;
        self.yield_ratio = if yield_ratio.is_finite() {
            yield_ratio.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pressure = self.sample_pressure(engine, true);
        let (target_chunks, host_room) = self.compute_effective_budget_chunks(engine, pressure);
        self.apply_effective_budget(engine, target_chunks, pressure, host_room, events)
    }

    /// Periodic shard-local OS-pressure tick (rate-limited to 250 ms on native).
    /// Returns `true` if effective `budget_chunks` changed and reclaim/release ran.
    pub fn tick_pressure(
        &mut self,
        engine: &mut dyn DeviceDriver,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        if !self.initialized {
            return Ok(false);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(last) = self.last_tick_at
                && last.elapsed() < std::time::Duration::from_millis(250)
            {
                return Ok(false);
            }
            self.last_tick_at = Some(std::time::Instant::now());
        }
        self.relend_rings(engine)?;
        if self.yield_ratio <= 0.0 && engine.host_room().is_none() {
            return Ok(false);
        }
        self.tick_pressure_now(engine, events)
    }

    /// The least a pressure tick moves the budget by: a segment, the least
    /// the pool backs or gives back. A reading that wavers by less leaves
    /// the budget where it is: every move evicts or regrows state, may
    /// change the rung, and backs or gives back segments, which a wavering
    /// reading did on every tick.
    fn budget_step(&self) -> u32 {
        self.segment_chunks.max(1)
    }

    /// Unthrottled OS-pressure evaluation (for tests and explicit budget ticks).
    /// The budget moves by a step ([`Self::budget_step`]) or more, or at
    /// once where the device's memory is past what the host can give it.
    pub fn tick_pressure_now(
        &mut self,
        engine: &mut dyn DeviceDriver,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        if !self.initialized || (self.yield_ratio <= 0.0 && engine.host_room().is_none()) {
            return Ok(false);
        }
        let pressure = self.sample_pressure(engine, false);
        let (target_chunks, host_room) = self.compute_effective_budget_chunks(engine, pressure);
        let over = host_room.is_some_and(|room| room < 0);
        if target_chunks == self.budget_chunks
            || (target_chunks.abs_diff(self.budget_chunks) < self.budget_step() && !over)
        {
            return Ok(false);
        }
        tracing::info!(
            from = self.budget_chunks,
            to = target_chunks,
            room = ?host_room,
            committed_segments = self.committed_segments,
            "pressure tick moves the budget"
        );
        self.apply_effective_budget(engine, target_chunks, pressure, host_room, events)?;
        Ok(true)
    }

    pub(crate) fn idle(
        &mut self,
        engine: &mut dyn DeviceDriver,
        trim: Trim<'_>,
    ) -> Result<Option<f64>> {
        let elastic = self.supports_pool && self.facts.segments.growth != Growth::Fixed;
        let poll = elastic && self.committed_segments > 1 && self.yield_ratio > 0.0;
        let poll = poll && engine.kind() == "metal";
        let reading = poll.then(|| self.sample_pressure(engine, trim.is_some()));
        let idle = trim
            .filter(|_| reading.unwrap_or_default() > 0.0)
            .and_then(|claim| claim());
        let occupancy = idle.as_ref().map(|_| self.open_chunks.len());
        if occupancy != self.trim_open_chunks {
            let released = occupancy.map_or(Ok(()), |_| {
                self.release_unused_segments(engine, self.segment_chunks)
            });
            match released {
                Ok(()) => self.trim_open_chunks = occupancy,
                Err(error @ Error::Exhausted { .. }) => {
                    static WARN: std::sync::Once = std::sync::Once::new();
                    WARN.call_once(|| tracing::warn!(%error, "idle segment release refused"));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(reading)
    }

    fn reclaim_to_budget(
        &mut self,
        engine: &mut dyn DeviceDriver,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        let (target_limit, target_state) = (self.state_phys_limit(), self.state_chunks_capacity());
        while self.open_chunks.len() as u32 > target_state
            || self.has_open_chunk_at_or_above(target_limit)
        {
            let cand = self
                .next_eviction_page(UnpinMode::Droppable, None, Some(target_limit))
                .or_else(|| self.next_eviction_page(UnpinMode::Droppable, None, None));
            let Some((_, kind, id, slot, shape)) = cand else {
                break;
            };
            self.remove_page_state(kind, id);
            self.free_device_slot(shape, slot);
            Self::push_evicted(events, kind, id);
        }
        while self.open_chunks.len() as u32 > target_state
            || self.has_open_chunk_at_or_above(target_limit)
        {
            let cand = self
                .next_eviction_page(UnpinMode::Preserve, None, Some(target_limit))
                .or_else(|| self.next_eviction_page(UnpinMode::Preserve, None, None));
            let Some((tick, kind, id, slot, shape)) = cand else {
                break;
            };
            if !self.swap_out_page(engine, kind, id, slot, shape, tick)? {
                break;
            }
        }
        if self.has_open_chunk_at_or_above(target_limit)
            || self
                .lent
                .keys()
                .any(|&l| self.table.physical(l).is_some_and(|p| p >= target_limit))
        {
            let _ = self.evacuate_above(engine, target_limit, events);
        }
        let _ = self.release_unused_segments(engine, target_limit);
        Ok(())
    }

    fn release_unused_segments(
        &mut self,
        engine: &mut dyn DeviceDriver,
        target_limit: u32,
    ) -> Result<()> {
        if self.supports_pool && self.facts.segments.growth != Growth::Fixed {
            let target_segs = target_limit
                .div_ceil(self.segment_chunks)
                .max(1)
                .min(self.committed_segments);
            let mut releasable = 0u32;
            while self.committed_segments - releasable > target_segs {
                let seg_start = (self.committed_segments - releasable - 1) * self.segment_chunks;
                let seg_end = seg_start + self.segment_chunks;
                let in_seg = |&l: &u32| {
                    self.table
                        .physical(l)
                        .is_some_and(|p| p >= seg_start && p < seg_end)
                };
                if self.open_chunks.keys().any(in_seg)
                    || self.reserved_chunks.iter().any(in_seg)
                    || self.lent.keys().any(in_seg)
                {
                    break;
                }
                releasable += 1;
            }
            if releasable > 0 {
                let target = self.committed_segments.saturating_sub(releasable);
                engine.release_segments(target)?;
                self.committed_segments = target;
            }
        }
        Ok(())
    }

    fn has_open_chunk_at_or_above(&self, phys_limit: u32) -> bool {
        self.open_chunks
            .keys()
            .any(|&l| self.table.physical(l).is_some_and(|p| p >= phys_limit))
    }

    fn evacuate_above(
        &mut self,
        engine: &mut dyn DeviceDriver,
        new_limit: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        // A lent chunk past the limit is the activation's or gone: taken
        // back before anything moves.
        if self
            .lent
            .keys()
            .any(|&l| self.table.physical(l).is_some_and(|p| p >= new_limit))
        {
            self.give_back_lent(engine, 0, Some(new_limit))?;
        }
        while self.has_open_chunk_at_or_above(new_limit) {
            if let Some((_, kind, id, slot, shape)) =
                self.next_eviction_page(UnpinMode::Droppable, None, Some(new_limit))
            {
                self.remove_page_state(kind, id);
                self.free_device_slot(shape, slot);
                Self::push_evicted(events, kind, id);
                continue;
            }
            if let Some((tick, kind, id, slot, shape)) =
                self.next_eviction_page(UnpinMode::Preserve, None, Some(new_limit))
                && self.swap_out_page(engine, kind, id, slot, shape, tick)?
            {
                continue;
            }
            break;
        }
        let mut to_move = Vec::new();
        for (&logical, chunk) in &self.open_chunks {
            if self.table.physical(logical).is_some_and(|p| p >= new_limit) {
                if chunk.pinned_run.is_some() {
                    return Err(Error::Exhausted {
                        resource: "contiguous_chunks",
                        wanted: 1,
                        available: 0,
                    });
                }
                to_move.push(logical);
            }
        }
        if to_move.is_empty() {
            return Ok(());
        }

        let collect_free_dsts = |this: &Self| -> Vec<u32> {
            let committed_limit = this.committed_segments.saturating_mul(this.segment_chunks);
            this.free_logical
                .iter()
                .filter_map(|&l| {
                    let p = this.table.physical(l)?;
                    (p < new_limit && p < committed_limit).then_some(p)
                })
                .collect()
        };
        let mut free_dsts = collect_free_dsts(self);
        while free_dsts.len() < to_move.len() {
            let before = free_dsts.len();
            if !self.reclaim_until(engine, None, new_limit, true, events)? {
                break;
            }
            free_dsts = collect_free_dsts(self);
            if free_dsts.len() <= before {
                break;
            }
        }
        // Fewer free chunks below than chunks to move, but kv's free slots
        // below may hold what lies above: a kv chunk above is emptied into
        // them and moves nowhere, and kv below is packed for the chunks a
        // shape moved whole still needs ([`Self::relocate_kv_chunk`]).
        if free_dsts.len() < to_move.len() && self.kv_pages_may_move() {
            let mut still = Vec::with_capacity(to_move.len());
            for logical in to_move {
                if !self.relocate_kv_chunk(engine, logical, new_limit)? {
                    still.push(logical);
                }
            }
            to_move = still;
            free_dsts = collect_free_dsts(self);
            while free_dsts.len() < to_move.len() {
                if !self.free_chunk_by_packing_kv(engine, new_limit)? {
                    break;
                }
                free_dsts = collect_free_dsts(self);
            }
            if to_move.is_empty() {
                return Ok(());
            }
        }
        if free_dsts.len() < to_move.len() {
            return Err(Error::Exhausted {
                resource: "chunks",
                wanted: to_move.len() as u64,
                available: free_dsts.len() as u64,
            });
        }
        let evacuation = Evacuation {
            moves: to_move.into_iter().zip(free_dsts).collect(),
        };
        if !self.supports_pool {
            return Err(Error::unsupported(engine.kind(), "evacuate"));
        }
        engine.evacuate(&evacuation)?;
        self.table.apply(&evacuation)
    }

    // --- Autonomous Guest Roles ---

    fn alloc_contiguous_slots(
        &mut self,
        engine: &mut dyn DeviceDriver,
        meta: ShapeMeta,
        count: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let limit = self.committed_phys_limit();
        let mut hit = None;
        if let Some(set) = self.non_full_chunks.get(&meta.id) {
            for &logical in set {
                if self.table.physical(logical).is_some_and(|p| p < limit)
                    && let Some(chunk) = self.open_chunks.get_mut(&logical)
                    && chunk.pinned_run.is_none()
                    && let Some(slots) = chunk.alloc_contiguous(logical, count)
                {
                    let became_full = chunk.free_indices.is_empty();
                    hit = Some((logical, slots, became_full));
                    break;
                }
            }
        }
        if let Some((logical, slots, became_full)) = hit {
            if became_full && let Some(set) = self.non_full_chunks.get_mut(&meta.id) {
                set.remove(&logical);
            }
            return Ok(slots);
        }
        let logical = if let Some(l) = self.take_free_logical_below(limit) {
            l
        } else if self.try_commit_more_segments(engine)?
            && let Some(l) = self.take_free_logical_below(self.committed_phys_limit())
        {
            l
        } else {
            self.reclaim_until(
                engine,
                Some(meta.id),
                self.committed_phys_limit(),
                true,
                events,
            )?;
            self.take_free_logical_below(self.committed_phys_limit())
                .ok_or(Error::Exhausted {
                    resource: "chunks",
                    wanted: 1,
                    available: 0,
                })?
        };
        let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
        let slots = chunk.alloc_contiguous(logical, count).ok_or_else(|| {
            Error::Impossible(format!(
                "requested {count} contiguous slots exceeds slots_per_chunk {}",
                meta.slots_per_chunk
            ))
        })?;
        if !chunk.free_indices.is_empty() {
            self.non_full_chunks
                .entry(meta.id)
                .or_default()
                .insert(logical);
        }
        self.open_chunks.insert(logical, chunk);
        Ok(slots)
    }

    fn alloc_footprint(
        &mut self,
        engine: &mut dyn DeviceDriver,
        meta: ShapeMeta,
        fp: Footprint,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Vec<u32>> {
        if fp.slots == 0 {
            return Ok(Vec::new());
        }
        if fp.contiguous {
            return self.alloc_contiguous_slots(engine, meta, fp.slots, events);
        }
        let mut slots = Vec::with_capacity(fp.slots as usize);
        for _ in 0..fp.slots {
            match self.alloc_device_slot(engine, meta, events) {
                Ok(s) => slots.push(s),
                Err(err) => {
                    for s in slots {
                        self.free_device_slot(meta, s);
                    }
                    return Err(err);
                }
            }
        }
        Ok(slots)
    }

    fn alloc_scratch_place(
        &mut self,
        engine: &mut dyn DeviceDriver,
        bytes: u64,
        run_chunks: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<ScratchPlace> {
        let Some(meta) = self.instance_shape.filter(|_| bytes > 0) else {
            return Ok(ScratchPlace::None);
        };
        if run_chunks <= 1
            && meta.slot_bytes > 0
            && bytes
                <= meta
                    .slot_bytes
                    .saturating_mul(u64::from(meta.slots_per_chunk))
        {
            let slots_needed = u32::try_from(bytes.div_ceil(meta.slot_bytes)).unwrap_or(u32::MAX);
            if slots_needed <= meta.slots_per_chunk {
                let slots = self.alloc_contiguous_slots(engine, meta, slots_needed, events)?;
                return Ok(ScratchPlace::Run {
                    first: slots[0],
                    slots: slots_needed,
                });
            }
        }
        let run = run_chunks.max(1);
        let num_pieces = u32::try_from(
            bytes.div_ceil(u64::from(run).saturating_mul(self.facts.chunk_bytes.max(1))),
        )
        .unwrap_or(1);
        let mut pieces = Vec::with_capacity(num_pieces as usize);
        for _ in 0..num_pieces {
            match self.alloc_contiguous_chunk_run(engine, meta, run, events) {
                Ok(first) => pieces.push(first),
                Err(err) => {
                    self.free_scratch_place(ScratchPlace::Chunks { run, pieces });
                    return Err(err);
                }
            }
        }
        Ok(ScratchPlace::Chunks { run, pieces })
    }

    fn find_chunk_run(
        &self,
        run: u32,
        limit: u32,
        blockers: &HashMap<u32, Vec<ChunkReclaim>>,
    ) -> Option<(u32, BTreeSet<ChunkReclaim>, ChunkRunCost)> {
        let mut best = None;
        for start in 0..=limit.checked_sub(run)? {
            if start % self.segment_chunks > self.segment_chunks - run {
                continue;
            }
            let mut loans = 0;
            let mut actions = BTreeSet::<ChunkReclaim>::new();
            let usable = (start..start + run).all(|phys| {
                let logical = self.table.logical(phys).unwrap();
                let lent = self.lent.contains_key(&logical);
                loans += usize::from(lent);
                if lent || self.free_logical.contains(&logical) {
                    return true;
                }
                let Some((chunk, entries)) =
                    self.open_chunks.get(&logical).zip(blockers.get(&logical))
                else {
                    return false;
                };
                if chunk.pinned_run.is_some()
                    || chunk.free_indices.len() + entries.len() != chunk.slots_per_chunk as usize
                {
                    return false;
                }
                actions.extend(entries);
                true
            });
            let Some((swap, drop)) = usable.then(|| self.chunk_reclaim_cost(&actions)).flatten()
            else {
                continue;
            };
            let cost = (swap, drop, loans);
            if best.as_ref().is_none_or(|(_, _, old)| cost < *old) {
                best = Some((start, actions, cost));
                if cost == (0, 0, 0) {
                    break;
                }
            }
        }
        best
    }

    fn chunk_reclaim_cost(&self, actions: &BTreeSet<ChunkReclaim>) -> Option<(u64, u64)> {
        let (mut swap, mut drop) = (0, 0);
        let mut tiers = None;
        for &(droppable, _, kind, id) in actions {
            let page;
            let pieces = if kind == PageKind::Record {
                let RecordState::UnpinnedResident { pieces, .. } = &self.records[&id] else {
                    return None;
                };
                pieces.as_slice()
            } else {
                page = [(self.shape_for_kind(kind).ok()?.id, vec![0])];
                &page
            };
            let bytes: u64 = pieces
                .iter()
                .map(|(shape, slots)| self.shapes_by_id[shape].slot_bytes * slots.len() as u64)
                .sum();
            if droppable {
                drop += bytes;
            } else {
                if !self.supports_tiers {
                    return None;
                }
                let tiers =
                    tiers.get_or_insert_with(|| [self.host_tier.clone(), self.disk_tier.clone()]);
                tiers
                    .iter_mut()
                    .find_map(|tier| tier.alloc_pieces(&self.shapes_by_id, pieces))?;
                swap += bytes;
            }
        }
        Some((swap, drop))
    }

    fn chunk_reclaim_actions(&self) -> HashMap<u32, Vec<ChunkReclaim>> {
        let mut blockers: HashMap<u32, Vec<_>> = HashMap::new();
        for mode in [UnpinMode::Droppable, UnpinMode::Preserve] {
            let drop = mode == UnpinMode::Droppable;
            for (tick, kind, id, slot, shape) in self.eviction_pages(mode) {
                blockers
                    .entry(slot / shape.slots_per_chunk)
                    .or_default()
                    .push((drop, tick, kind, id));
            }
        }
        for (&id, state) in &self.records {
            let RecordState::UnpinnedResident { pieces, mode, tick } = state else {
                continue;
            };
            let action = (*mode == UnpinMode::Droppable, *tick, PageKind::Record, id);
            for (shape, slots) in pieces {
                let spc = self.shapes_by_id[shape].slots_per_chunk;
                for slot in slots {
                    blockers.entry(slot / spc).or_default().push(action);
                }
            }
        }
        blockers
    }

    /// Opens a run of `run` adjacent chunks below `limit` where enough
    /// chunks are free but none lie together: the open chunks in a window
    /// of `run` are moved onto free chunks outside it (an evacuation: the
    /// engine copies them, and their slots keep their logical ids), the
    /// window with the fewest to move. A chunk of another run stays where
    /// it is, and so does all of it where kv pages may not move now
    /// ([`Self::kv_pages_may_move`]). Whether a run now stands free.
    fn open_run_by_moving(
        &mut self,
        engine: &mut dyn DeviceDriver,
        run: u32,
        limit: u32,
    ) -> Result<bool> {
        if !self.supports_pool || !self.kv_pages_may_move() || run == 0 {
            return Ok(false);
        }
        let free: BTreeSet<u32> = self
            .free_logical
            .iter()
            .filter_map(|&logical| self.table.physical(logical))
            .filter(|&phys| phys < limit)
            .collect();
        if (free.len() as u64) < u64::from(run) {
            return Ok(false);
        }
        let mut best: Option<(u32, Vec<u32>)> = None;
        for start in 0..=limit.saturating_sub(run) {
            if start % self.segment_chunks > self.segment_chunks.saturating_sub(run) {
                continue;
            }
            let window = start..start + run;
            let mut movers = Vec::new();
            let clear = window.clone().all(|phys| {
                let Some(logical) = self.table.logical(phys) else {
                    return false;
                };
                if self.free_logical.contains(&logical) || self.lent.contains_key(&logical) {
                    return true;
                }
                match self.open_chunks.get(&logical) {
                    Some(chunk) if chunk.pinned_run.is_none() => {
                        movers.push(logical);
                        true
                    }
                    _ => false,
                }
            });
            let outside = free.iter().filter(|phys| !window.contains(phys)).count();
            if clear
                && movers.len() <= outside
                && best
                    .as_ref()
                    .is_none_or(|(_, old)| movers.len() < old.len())
            {
                best = Some((start, movers));
            }
        }
        let Some((start, movers)) = best else {
            return Ok(false);
        };
        let window = start..start + run;
        let moves: Vec<(u32, u32)> = movers
            .into_iter()
            .zip(free.iter().copied().filter(|phys| !window.contains(phys)))
            .collect();
        if !moves.is_empty() {
            let evacuation = Evacuation { moves };
            engine.evacuate(&evacuation)?;
            self.table.apply(&evacuation)?;
        }
        Ok(true)
    }

    fn alloc_contiguous_chunk_run(
        &mut self,
        engine: &mut dyn DeviceDriver,
        meta: ShapeMeta,
        run: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<u32> {
        let exhausted = |this: &Self| Error::Exhausted {
            resource: "chunks",
            wanted: u64::from(run),
            available: this
                .free_logical
                .iter()
                .filter(|&&logical| {
                    this.table
                        .physical(logical)
                        .is_some_and(|p| p < this.committed_phys_limit())
                })
                .count() as u64,
        };
        if run == 0 || run > self.segment_chunks {
            return Err(exhausted(self));
        }
        let (start_phys, actions, _) = loop {
            let limit = self.committed_phys_limit();
            let window = self.find_chunk_run(run, limit, &HashMap::new());
            if matches!(window, Some((_, _, (0, 0, 0))))
                || !self.try_commit_more_segments(engine)?
            {
                let window = window
                    .or_else(|| self.find_chunk_run(run, limit, &self.chunk_reclaim_actions()));
                // Free chunks enough, lying apart: the chunks in the way are
                // moved out into free ones, and the run stands where they
                // were. The runtime counts the pool's room in chunks, not
                // where they lie, so room it counts for a run is there only
                // once the run is opened.
                let window = match window {
                    Some(window) => window,
                    None if self.open_run_by_moving(engine, run, limit)? => self
                        .find_chunk_run(run, limit, &HashMap::new())
                        .ok_or_else(|| exhausted(self))?,
                    None => return Err(exhausted(self)),
                };
                break window;
            }
        };
        // Settle preserved data before discarding any page or returning a loan.
        for (droppable, tick, kind, id) in actions {
            if droppable {
                if kind == PageKind::Record {
                    self.drop_existing_record(id);
                } else {
                    self.free_pages(kind, &[id])?;
                }
                Self::push_evicted(events, kind, id);
                continue;
            }
            let swapped = if kind == PageKind::Record {
                self.swap_out_record(engine, id)?
            } else {
                let Some(PageState::UnpinnedResident { device_slot, .. }) = self.page_get(kind, id)
                else {
                    unreachable!("planned an unpinned resident page");
                };
                let shape = self.shape_for_kind(kind)?;
                self.swap_out_page(engine, kind, id, device_slot, shape, tick)?
            };
            if !swapped {
                return Err(exhausted(self));
            }
        }
        let taken: Vec<_> = (start_phys..start_phys + run)
            .filter_map(|phys| self.table.logical(phys))
            .filter(|logical| self.lent.contains_key(logical))
            .collect();
        if !taken.is_empty() {
            self.return_lent(engine, &taken)?;
        }
        let first_logical = self.table.logical(start_phys).unwrap();
        for off in 0..run {
            let logical = self.table.logical(start_phys + off).unwrap();
            self.free_logical.remove(&logical);
            let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
            chunk.free_indices.clear();
            chunk.pinned_run = Some((first_logical, run));
            self.open_chunks.insert(logical, chunk);
        }
        Ok(first_logical)
    }

    fn free_scratch_place(&mut self, place: ScratchPlace) {
        let Some(meta) = self.instance_shape else {
            return;
        };
        match place {
            ScratchPlace::None => {}
            ScratchPlace::Run { first, slots } => {
                for off in 0..slots {
                    self.free_device_slot(meta, first + off);
                }
            }
            ScratchPlace::Chunks { run, pieces } => {
                for first in pieces {
                    self.free_chunk_run(first, run);
                }
            }
        }
    }

    pub fn prepare_channel(
        &mut self,
        engine: &mut dyn DeviceDriver,
        reg: &mut ChannelRegistration,
        events: &mut Vec<ShardEvent>,
    ) -> Result<ChannelAlloc> {
        if !self.initialized || !reg.slots.is_empty() || reg.chunks.is_some() {
            return Ok(ChannelAlloc::default());
        }
        let Some(meta) = self.channel_shape else {
            return Ok(ChannelAlloc::default());
        };
        let Some(facts) = engine.ring_facts(reg)? else {
            return Ok(ChannelAlloc::default());
        };
        if facts.footprint.contiguous && facts.footprint.slots > meta.slots_per_chunk {
            let run = facts.footprint.slots.div_ceil(meta.slots_per_chunk.max(1));
            let first = self.alloc_contiguous_chunk_run(engine, meta, run, events)?;
            reg.chunks = Some((first, run));
            return Ok(ChannelAlloc {
                slots: Vec::new(),
                chunks: Some((first, run)),
            });
        }
        let slots = self.alloc_footprint(engine, meta, facts.footprint, events)?;
        reg.slots = slots.clone();
        Ok(ChannelAlloc {
            slots,
            chunks: None,
        })
    }

    /// What [`Self::prepare_channel`] opens for `reg` at most, in the shape
    /// it lays it: its ring in chunks of its own, none in room an open
    /// chunk has left.
    pub fn channel_need(
        &self,
        engine: &mut dyn DeviceDriver,
        reg: &ChannelRegistration,
        need: &mut GuestNeed,
    ) -> Result<()> {
        if !self.initialized || !reg.slots.is_empty() || reg.chunks.is_some() {
            return Ok(());
        }
        let Some(meta) = self.channel_shape else {
            return Ok(());
        };
        let Some(facts) = engine.ring_facts(reg)? else {
            return Ok(());
        };
        if facts.footprint.contiguous && facts.footprint.slots > meta.slots_per_chunk {
            need.run(
                facts.footprint.slots.div_ceil(meta.slots_per_chunk.max(1)),
                1,
            );
        } else {
            need.footprint(meta, facts.footprint);
        }
        Ok(())
    }

    /// What [`Self::prepare_instance`] opens for `binding` at most, in the
    /// shape it lays it: each part it takes (tables, rings, adapter,
    /// scratch, the pair's state) in chunks of its own, none in room an
    /// open chunk has left, a run of adjacent chunks where the part lies in
    /// one. A bind refused short of room waits for all of it: what one of
    /// its parts lacked when the take stopped is not what the bind needs,
    /// for the parts taken before it went back with the refusal. A ring of
    /// a channel `opening` names is that channel's, opened beside the bind.
    pub fn instance_need(
        &mut self,
        engine: &mut dyn DeviceDriver,
        binding: &InstanceBinding,
        opening: &[ChannelId],
        need: &mut GuestNeed,
    ) -> Result<()> {
        if !self.initialized {
            return Ok(());
        }
        let pfacts = if let Some(cached) = self.program_facts_cache.get(&binding.program) {
            cached.clone()
        } else {
            let fetched = engine.program_facts(binding.program)?;
            self.program_facts_cache
                .insert(binding.program, fetched.clone());
            fetched
        };
        let state_key = (binding.program, binding.extents, binding.geometry);
        let gstate = if let Some(&cached) = self.guest_state_cache.get(&state_key) {
            cached
        } else {
            let fetched =
                engine.guest_state(binding.program, &binding.extents, binding.geometry)?;
            self.guest_state_cache.insert(state_key, fetched);
            fetched
        };
        if binding.instance_slots.is_empty()
            && let Some(meta) = self.instance_shape
        {
            need.footprint(meta, pfacts.instance);
        }
        if binding.ring_slots.is_empty()
            && let Some(meta) = self.channel_shape
        {
            for ring in &pfacts.rings {
                let held = binding
                    .channels
                    .get(ring.channel as usize)
                    .is_some_and(|id| {
                        opening.contains(id)
                            || self.guest_channels.contains_key(id)
                            || self.guest_channel_runs.contains_key(id)
                    });
                if !held {
                    need.footprint(meta, ring.footprint);
                }
            }
        }
        if binding.adapter_slots.is_empty()
            && let Some(meta) = self.adapter_shape
        {
            let mut adapter_channels: Vec<ChannelId> = pfacts
                .adapter_channels
                .iter()
                .filter_map(|&ch| binding.channels.get(ch as usize).copied())
                .collect();
            adapter_channels.sort_unstable();
            adapter_channels.dedup();
            let shared = !adapter_channels.is_empty()
                && self
                    .shared_adapters
                    .contains_key(&(adapter_channels, pfacts.adapter.slots));
            if !shared {
                need.footprint(meta, pfacts.adapter);
            }
        }
        if matches!(binding.scratch, ScratchPlace::None) {
            self.scratch_need(gstate.instance_bytes(), gstate.chunks_a_piece(), need);
        }
        if matches!(binding.pair, ScratchPlace::None)
            && !self
                .guest_pairs
                .contains_key(&(binding.program, binding.extents, binding.geometry))
        {
            self.scratch_need(gstate.per_pair, gstate.chunks_a_piece(), need);
        }
        Ok(())
    }

    /// What [`Self::alloc_scratch_place`] opens for `bytes` laid in runs of
    /// `run_chunks`: a chunk where a chunk's slots hold it, else its
    /// pieces, each a run of `run_chunks` adjacent chunks.
    fn scratch_need(&self, bytes: u64, run_chunks: u32, need: &mut GuestNeed) {
        let Some(meta) = self.instance_shape.filter(|_| bytes > 0) else {
            return;
        };
        if run_chunks <= 1
            && meta.slot_bytes > 0
            && bytes.div_ceil(meta.slot_bytes) <= u64::from(meta.slots_per_chunk)
        {
            need.singles = need.singles.saturating_add(1);
            return;
        }
        let run = run_chunks.max(1);
        let pieces = bytes.div_ceil(u64::from(run).saturating_mul(self.facts.chunk_bytes.max(1)));
        need.run(run, u32::try_from(pieces).unwrap_or(u32::MAX));
    }

    /// The chunks free below the committed limit now.
    #[must_use]
    pub fn free_chunks_below_limit(&self) -> u32 {
        let limit = self.committed_phys_limit();
        let free = self
            .free_logical
            .iter()
            .filter(|&&logical| self.table.physical(logical).is_some_and(|p| p < limit))
            .count();
        u32::try_from(free).unwrap_or(u32::MAX)
    }

    pub fn track_channel(&mut self, id: ChannelId, alloc: ChannelAlloc) {
        if !alloc.slots.is_empty() {
            self.guest_channels.insert(id, alloc.slots);
        }
        if let Some(run) = alloc.chunks {
            self.guest_channel_runs.insert(id, run);
        }
    }
    pub fn release_channel(&mut self, id: ChannelId) {
        if let Some(slots) = self.guest_channels.remove(&id) {
            self.release_untracked_channel_slots(slots);
        }
        if let Some((first, run)) = self.guest_channel_runs.remove(&id) {
            self.free_chunk_run(first, run);
        }
        // Remove any persistent shared adapter entries backed by `id` from the
        // live table immediately: free slots now if `refs == 0`, otherwise move
        // into `retiring_adapters` keyed by generation so a subsequent insert
        // for the same key can never overwrite and leak live slots.
        let matching_keys: Vec<(Vec<ChannelId>, u32)> = self
            .shared_adapters
            .keys()
            .filter(|key| key.0.contains(&id))
            .cloned()
            .collect();
        for key in matching_keys {
            if let Some(removed) = self.shared_adapters.remove(&key) {
                if removed.refs == 0 {
                    if let Some(m) = self.adapter_shape {
                        for s in removed.slots {
                            self.free_device_slot(m, s);
                        }
                    }
                } else {
                    self.retiring_adapters.insert(removed.generation, removed);
                }
            }
        }
    }
    pub fn release_untracked_channel(&mut self, alloc: ChannelAlloc) {
        self.release_untracked_channel_slots(alloc.slots);
        if let Some((first, run)) = alloc.chunks {
            self.free_chunk_run(first, run);
        }
    }
    fn free_chunk_run(&mut self, first: u32, run: u32) {
        if let Some(start_phys) = self.table.physical(first) {
            for off in 0..run {
                if let Some(logical) = self.table.logical(start_phys + off) {
                    self.remove_open_chunk(logical);
                    self.free_logical.insert(logical);
                }
            }
        }
    }
    pub fn release_untracked_channel_slots(&mut self, slots: Vec<u32>) {
        if let Some(meta) = self.channel_shape {
            for s in slots {
                self.free_device_slot(meta, s);
            }
        }
    }

    pub fn forget_program(&mut self, id: ProgramId) {
        self.program_facts_cache.remove(&id);
        self.guest_state_cache.retain(|(prog, ..), _| *prog != id);
    }

    pub fn prepare_instance(
        &mut self,
        engine: &mut dyn DeviceDriver,
        binding: &mut InstanceBinding,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Option<OwnedGuestInstanceGuard>> {
        if !self.initialized {
            return Ok(None);
        }
        let pfacts = if let Some(cached) = self.program_facts_cache.get(&binding.program) {
            cached.clone()
        } else {
            let fetched = engine.program_facts(binding.program)?;
            self.program_facts_cache
                .insert(binding.program, fetched.clone());
            fetched
        };
        let state_key = (binding.program, binding.extents, binding.geometry);
        let gstate = if let Some(&cached) = self.guest_state_cache.get(&state_key) {
            cached
        } else {
            let fetched =
                engine.guest_state(binding.program, &binding.extents, binding.geometry)?;
            self.guest_state_cache.insert(state_key, fetched);
            fetched
        };

        let mut loans = self.lent.clone();
        let mut owned = OwnedGuestInstance::default();
        let res = (|| -> Result<()> {
            if binding.instance_slots.is_empty()
                && pfacts.instance.slots > 0
                && let Some(meta) = self.instance_shape
            {
                let slots = self.alloc_footprint(engine, meta, pfacts.instance, events)?;
                binding.instance_slots = slots.clone();
                owned.instance_slots = slots;
            }
            if binding.ring_slots.is_empty()
                && !pfacts.rings.is_empty()
                && let Some(meta) = self.channel_shape
            {
                for ring in &pfacts.rings {
                    if binding
                        .channels
                        .get(ring.channel as usize)
                        .is_some_and(|id| {
                            self.guest_channels.contains_key(id)
                                || self.guest_channel_runs.contains_key(id)
                        })
                    {
                        continue;
                    }
                    let slots = self.alloc_footprint(engine, meta, ring.footprint, events)?;
                    if !slots.is_empty() {
                        let rs = RingSlots {
                            channel: ring.channel,
                            slots,
                        };
                        binding.ring_slots.push(rs.clone());
                        owned.ring_slots.push(rs);
                    }
                }
            }
            if binding.adapter_slots.is_empty()
                && pfacts.adapter.slots > 0
                && let Some(meta) = self.adapter_shape
            {
                // Key persistent shared adapter slots strictly on the program's
                // adapter weight channels (`pfacts.adapter_channels`), NEVER on
                // all `binding.seeds` (which also contain ephemeral per-step
                // token/indptr/readout channels whose close would prematurely
                // free live adapter slots while the adapter channels stay open).
                let mut adapter_channels: Vec<ChannelId> = pfacts
                    .adapter_channels
                    .iter()
                    .filter_map(|&ch| binding.channels.get(ch as usize).copied())
                    .collect();
                adapter_channels.sort_unstable();
                adapter_channels.dedup();
                if !adapter_channels.is_empty() {
                    let key = (adapter_channels, pfacts.adapter.slots);
                    let adapter_gen = if let Some(existing) = self.shared_adapters.get_mut(&key) {
                        existing.refs += 1;
                        binding.adapter_slots = existing.slots.clone();
                        existing.generation
                    } else {
                        let slots = self.alloc_footprint(engine, meta, pfacts.adapter, events)?;
                        binding.adapter_slots = slots.clone();
                        let generation = self.next_adapter_gen;
                        self.next_adapter_gen = self.next_adapter_gen.wrapping_add(1).max(1);
                        self.shared_adapters.insert(
                            key.clone(),
                            OwnedSharedAdapter {
                                generation,
                                slots,
                                refs: 1,
                            },
                        );
                        generation
                    };
                    owned.shared_adapter_key = Some(key);
                    owned.shared_adapter_gen = adapter_gen;
                } else {
                    let slots = self.alloc_footprint(engine, meta, pfacts.adapter, events)?;
                    binding.adapter_slots = slots.clone();
                    owned.adapter_slots = slots;
                }
            }
            if matches!(binding.scratch, ScratchPlace::None) && gstate.instance_bytes() > 0 {
                let place = self.alloc_scratch_place(
                    engine,
                    gstate.instance_bytes(),
                    gstate.chunks_a_piece(),
                    events,
                )?;
                binding.scratch = place.clone();
                owned.scratch = place;
            }
            if matches!(binding.pair, ScratchPlace::None) && gstate.per_pair > 0 {
                let key = (binding.program, binding.extents, binding.geometry);
                if let Some(existing) = self.guest_pairs.get_mut(&key) {
                    existing.refs += 1;
                    binding.pair = existing.place.clone();
                    binding.pair_generation = existing.generation;
                } else {
                    let place = self.alloc_scratch_place(
                        engine,
                        gstate.per_pair,
                        gstate.chunks_a_piece(),
                        events,
                    )?;
                    let pair_gen = self.next_pair_gen;
                    self.next_pair_gen = self.next_pair_gen.wrapping_add(1).max(1);
                    binding.pair = place.clone();
                    binding.pair_generation = pair_gen;
                    self.guest_pairs.insert(
                        key,
                        OwnedGuestPair {
                            place,
                            generation: pair_gen,
                            refs: 1,
                        },
                    );
                }
                owned.pair_key = Some(key);
            }
            Ok(())
        })();
        if let Err(err) = res {
            self.free_owned_guest_instance(owned);
            loans.retain(|logical, _| self.free_logical.contains(logical));
            if !loans.is_empty() {
                self.lent.extend(&loans);
                self.update_ring_residency(engine).inspect_err(|_| {
                    self.lent.retain(|logical, _| !loans.contains_key(logical));
                })?;
                self.free_logical
                    .retain(|logical| !loans.contains_key(logical));
            }
            return Err(err);
        }
        Ok(Some(OwnedGuestInstanceGuard { owned }))
    }

    pub fn track_instance(&mut self, id: InstanceId, guard: Option<OwnedGuestInstanceGuard>) {
        if let Some(g) = guard {
            self.guest_instances.insert(id, g.owned);
        }
    }
    pub fn release_instance_guard(&mut self, guard: Option<OwnedGuestInstanceGuard>) {
        if let Some(g) = guard {
            self.free_owned_guest_instance(g.owned);
        }
    }
    pub fn release_instance(&mut self, id: InstanceId) {
        self.device_geometry.remove(&id);
        if let Some(owned) = self.guest_instances.remove(&id) {
            self.free_owned_guest_instance(owned);
        }
    }

    fn free_owned_guest_instance(&mut self, owned: OwnedGuestInstance) {
        if let Some(m) = self.instance_shape {
            for s in owned.instance_slots {
                self.free_device_slot(m, s);
            }
        }
        if let Some(m) = self.channel_shape {
            for rs in owned.ring_slots {
                for s in rs.slots {
                    self.free_device_slot(m, s);
                }
            }
        }
        if let Some(m) = self.adapter_shape {
            for s in owned.adapter_slots {
                self.free_device_slot(m, s);
            }
        }
        if owned.shared_adapter_gen != 0
            && let Some(entry) = self.retiring_adapters.get_mut(&owned.shared_adapter_gen)
        {
            entry.refs = entry.refs.saturating_sub(1);
            if entry.refs == 0
                && let Some(removed) = self.retiring_adapters.remove(&owned.shared_adapter_gen)
                && let Some(m) = self.adapter_shape
            {
                for s in removed.slots {
                    self.free_device_slot(m, s);
                }
            }
        } else if let Some(key) = owned.shared_adapter_key
            && let Some(entry) = self.shared_adapters.get_mut(&key)
            && entry.generation == owned.shared_adapter_gen
        {
            entry.refs = entry.refs.saturating_sub(1);
        }
        self.free_scratch_place(owned.scratch);
        if let Some(key) = owned.pair_key
            && let Some(pair) = self.guest_pairs.get_mut(&key)
        {
            pair.refs = pair.refs.saturating_sub(1);
            if pair.refs == 0
                && let Some(removed) = self.guest_pairs.remove(&key)
            {
                self.free_scratch_place(removed.place);
            }
        }
    }

    // --- Logical -> Physical Translation ---

    pub fn translate_page(&self, kind: PageKind, logical: u32) -> Result<u32> {
        if !self.is_initialized() {
            return Ok(logical);
        }
        match self.page_get(kind, logical) {
            Some(
                PageState::Pinned { device_slot } | PageState::UnpinnedResident { device_slot, .. },
            ) => Ok(device_slot),
            Some(PageState::Swapped { .. }) => Err(Error::Invalid(format!(
                "{kind:?} data-plane referenced swapped page {logical}"
            ))),
            None => Err(Error::Invalid(format!(
                "{kind:?} data-plane referenced unallocated page {logical}"
            ))),
        }
    }

    pub fn translate_kv_page(&self, logical: u32) -> Result<u32> {
        self.translate_page(PageKind::Kv, logical)
    }

    pub fn reverse_translate_kv_pages(&self, phys: Vec<u32>) -> Vec<u32> {
        if !self.is_initialized() || phys.is_empty() {
            return phys;
        }
        let phys_to_logical: HashMap<u32, u32> = self
            .kv_pages
            .iter()
            .enumerate()
            .filter_map(|(lid, state)| match (*state)? {
                PageState::Pinned { device_slot }
                | PageState::UnpinnedResident { device_slot, .. } => {
                    Some((device_slot, lid as u32))
                }
                PageState::Swapped { .. } => None,
            })
            .collect();
        phys.into_iter()
            .map(|p| phys_to_logical.get(&p).copied().unwrap_or(p))
            .collect()
    }

    pub fn translate_step(&self, step: &mut Step) -> Result<()> {
        if !self.is_initialized() {
            return Ok(());
        }
        let (kv_id, rs_id, win_id) = (
            self.kv_shape.map(|s| s.id),
            self.rs_buf_shape.map(|s| s.id),
            self.win_buf_shape.map(|s| s.id),
        );
        let shape_kind = |sid: ShapeId| -> Option<PageKind> {
            if Some(sid) == kv_id {
                Some(PageKind::Kv)
            } else if Some(sid) == rs_id {
                Some(PageKind::RsBuffer)
            } else if Some(sid) == win_id {
                Some(PageKind::WindowBuffer)
            } else {
                None
            }
        };
        let rs_verb_kind = if rs_id.is_some() {
            Some(PageKind::RsBuffer)
        } else if win_id.is_some() {
            Some(PageKind::WindowBuffer)
        } else {
            None
        };
        for lane in &mut step.lanes {
            for (shape_id, pages) in &mut lane.tables {
                if let Some(kind) = shape_kind(*shape_id) {
                    for p in pages.iter_mut() {
                        if kind != PageKind::Kv && *p == u32::MAX {
                            continue;
                        }
                        *p = self.resolve_pinned_page(kind, *p)?;
                    }
                }
            }
            if let engine::fire::RsVerb::Buffer { pages, .. } = &mut lane.rs
                && let Some(kind) = rs_verb_kind
            {
                for p in pages.iter_mut() {
                    if *p == u32::MAX {
                        continue;
                    }
                    *p = self.resolve_pinned_page(kind, *p)?;
                }
            }
            for (shape_id, pairs) in &mut lane.slot_copies {
                if let Some(kind) = shape_kind(*shape_id) {
                    for pair in pairs.iter_mut() {
                        pair[0] = self.resolve_pinned_page(kind, pair[0])?;
                        pair[1] = self.resolve_pinned_page(kind, pair[1])?;
                    }
                }
            }
            if kv_id.is_some() {
                for p in &mut lane.reserve {
                    *p = self.resolve_pinned_page(PageKind::Kv, *p)?;
                }
            }
            if let LaneRecord::Pieces(pieces) = &mut lane.record
                && !self.record_shapes.is_empty()
                && pieces.len() == 1
                && pieces[0].1.len() == 1
            {
                let [run_id, cow_id] = pieces[0].1[0];
                let run_p = self.padded(self.resolve_pinned_record(run_id)?);
                let cow_p = self.padded(self.resolve_pinned_record(cow_id)?);
                *pieces = run_p
                    .iter()
                    .zip(cow_p.iter())
                    .map(|((sid, rs), (_, cs))| {
                        (
                            *sid,
                            rs.iter()
                                .copied()
                                .zip(cs.iter().copied())
                                .map(|(r, c)| [r, c])
                                .collect(),
                        )
                    })
                    .collect();
            }
            if !self.record_shapes.is_empty() {
                for snap in &mut lane.rs_snapshots {
                    if let Some(id) = logical_snapshot(snap) {
                        snap.fixed = self.padded(self.resolve_pinned_record(id)?).to_vec();
                    }
                }
            }
        }
        Ok(())
    }

    /// The device slots of each unit of `slots` (a page, or a whole
    /// record's pieces), pinned for the caller's read or write: each unit
    /// not pinned already is pinned here (from a swapped tier where it lies
    /// there) and named back, for [`Self::release_units`] to unpin and no
    /// other. A unit a fire holds pinned stays as that fire left it.
    #[allow(clippy::type_complexity, reason = "units, and what was pinned")]
    pub fn pin_units(
        &mut self,
        engine: &mut dyn DeviceDriver,
        slots: &[(PageKind, Vec<u32>)],
        saved: &[Vec<Vec<u8>>],
        events: &mut Vec<ShardEvent>,
    ) -> Result<(Vec<Vec<(ShapeId, u32)>>, Vec<(PageKind, Vec<u32>)>)> {
        if !self.initialized {
            return Err(Error::Invalid(
                "a snapshot's slots on a shard whose pool is not the VM's".into(),
            ));
        }
        let mut pinned = Vec::new();
        for (kind, lids) in slots {
            let fresh: Vec<u32> = lids
                .iter()
                .copied()
                .filter(|&lid| match kind {
                    PageKind::Record => {
                        !matches!(self.records.get(&lid), Some(RecordState::Pinned { .. }))
                    }
                    kind => !matches!(self.page_get(*kind, lid), Some(PageState::Pinned { .. })),
                })
                .collect();
            if fresh.is_empty() {
                continue;
            }
            let done = match kind {
                PageKind::Record => self.pin_records(engine, &fresh, events),
                kind => self.pin_pages(engine, *kind, &fresh, events),
            };
            if let Err(error) = done {
                let _ = self.release_units(engine, &pinned, events);
                return Err(error);
            }
            pinned.push((*kind, fresh));
        }
        let ids = slots
            .iter()
            .flat_map(|(kind, lids)| lids.iter().map(move |&lid| (*kind, lid)));
        // Growth can pack KV pages, so resolve their slots only afterward.
        let grown = ids.clone().zip(saved).try_for_each(|((kind, id), unit)| {
            if kind == PageKind::Record
                && let Some(RecordState::Pinned { pieces }) = self.records.get(&id)
                && let Some(ring) = self.ring_len(pieces)
            {
                let have: usize = pieces.iter().map(|(_, slots)| slots.len()).sum();
                let missing = u32::try_from(unit.len().saturating_sub(have)).unwrap_or(u32::MAX);
                self.grow_record(engine, id, ring.saturating_add(missing), events)?;
            }
            Ok(())
        });
        if let Err(error) = grown {
            let _ = self.release_units(engine, &pinned, events);
            return Err(error);
        }
        let units = ids
            .map(|(kind, lid)| match kind {
                PageKind::Record => Ok(self
                    .resolve_pinned_record(lid)?
                    .iter()
                    .flat_map(|(shape, refs)| refs.iter().map(move |&slot| (*shape, slot)))
                    .collect()),
                kind => Ok(vec![(
                    self.shape_for_kind(kind)?.id,
                    self.resolve_pinned_page(kind, lid)?,
                )]),
            })
            .collect::<Result<Vec<_>>>();
        match units {
            Ok(units) => Ok((units, pinned)),
            Err(error) => {
                let _ = self.release_units(engine, &pinned, events);
                Err(error)
            }
        }
    }

    /// Unpins what [`Self::pin_units`] pinned, its bytes kept.
    pub fn release_units(
        &mut self,
        engine: &mut dyn DeviceDriver,
        pinned: &[(PageKind, Vec<u32>)],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        for (kind, lids) in pinned {
            match kind {
                PageKind::Record => {
                    self.unpin_records(engine, lids, UnpinMode::Preserve, events)?;
                }
                kind => self.unpin_pages(engine, *kind, lids, UnpinMode::Preserve, events)?,
            }
        }
        Ok(())
    }

    fn resolve_pinned_page(&self, kind: PageKind, lid: u32) -> Result<u32> {
        match self.page_get(kind, lid) {
            Some(PageState::Pinned { device_slot }) => Ok(device_slot),
            Some(PageState::UnpinnedResident { .. }) => Err(Error::Invalid(format!(
                "Fire referenced unpinned {kind:?} page {lid}"
            ))),
            Some(PageState::Swapped { .. }) => Err(Error::Invalid(format!(
                "Fire referenced swapped {kind:?} page {lid}"
            ))),
            None => Err(Error::Invalid(format!(
                "Fire referenced unallocated {kind:?} page {lid}"
            ))),
        }
    }

    fn resolve_pinned_record(&self, lid: u32) -> Result<&[(ShapeId, Vec<u32>)]> {
        match self.records.get(&lid) {
            Some(RecordState::Pinned { pieces }) => Ok(pieces.as_slice()),
            _ => Err(Error::Invalid(format!(
                "Fire referenced unpinned or unallocated record {lid}"
            ))),
        }
    }
}

/// Splits `spare` chunks across caches that want `(chunks, bytes)` each: in
/// proportion to their bytes, none past its chunks, what a capped one leaves
/// shared again among the rest.
/// What a bind's guest takes open at most, in the shape they lay it:
/// `runs` maps a run's length to the runs of that many adjacent chunks,
/// `singles` the chunks that lie on their own
/// ([`VmPool::instance_need`], [`VmPool::channel_need`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GuestNeed {
    pub runs: BTreeMap<u32, u32>,
    pub singles: u32,
}

impl GuestNeed {
    /// `pieces` runs of `run` adjacent chunks; a run of one is a single.
    fn run(&mut self, run: u32, pieces: u32) {
        if pieces == 0 {
            return;
        }
        if run <= 1 {
            self.singles = self.singles.saturating_add(pieces);
        } else {
            let at = self.runs.entry(run).or_default();
            *at = at.saturating_add(pieces);
        }
    }

    /// A part of footprint `fp` in shape `meta`: slots in one run of a
    /// chunk lie in one chunk, single slots take a chunk for each chunk's
    /// worth of them.
    fn footprint(&mut self, meta: ShapeMeta, fp: Footprint) {
        if fp.slots == 0 {
            return;
        }
        let chunks = if fp.contiguous {
            1
        } else {
            fp.slots.div_ceil(meta.slots_per_chunk.max(1))
        };
        self.singles = self.singles.saturating_add(chunks);
    }

    /// Whether nothing is needed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.singles == 0 && self.runs.values().all(|&pieces| pieces == 0)
    }

    /// Every chunk of it.
    #[must_use]
    pub fn chunks(&self) -> u32 {
        self.runs
            .iter()
            .map(|(&run, &pieces)| run.saturating_mul(pieces))
            .fold(self.singles, u32::saturating_add)
    }
}

fn split_lend(spare: u32, wants: &[(u32, u128)]) -> Vec<u32> {
    let mut given = vec![0u32; wants.len()];
    let mut spare = u128::from(spare);
    let mut open: Vec<usize> = (0..wants.len()).filter(|&k| wants[k].0 > 0).collect();
    while !open.is_empty() && spare > 0 {
        let weight: u128 = open.iter().map(|&k| wants[k].1.max(1)).sum();
        let share = |k: usize| spare * wants[k].1.max(1) / weight.max(1);
        let capped: Vec<usize> = open
            .iter()
            .copied()
            .filter(|&k| share(k) >= u128::from(wants[k].0 - given[k]))
            .collect();
        if capped.is_empty() {
            let mut left = spare;
            for &k in &open {
                let take = share(k);
                left -= take;
                given[k] += u32::try_from(take).unwrap_or(u32::MAX);
            }
            // What rounding left over goes to the heaviest first.
            open.sort_by_key(|&k| std::cmp::Reverse(wants[k].1));
            for &k in open.iter().cycle().take(open.len() * 2) {
                if left == 0 {
                    break;
                }
                if given[k] < wants[k].0 {
                    given[k] += 1;
                    left -= 1;
                }
            }
            break;
        }
        for &k in &capped {
            spare = spare.saturating_sub(u128::from(wants[k].0 - given[k]));
            given[k] = wants[k].0;
        }
        open.retain(|k| !capped.contains(k));
    }
    given
}

/// The logical record a snapshot names the runtime's way under the shard's
/// VmPool: one id under the sentinel shape (`ShapeId(u32::MAX)`), as a
/// lane's [`LaneRecord`] names its `[run, cow]`.
fn logical_snapshot(snap: &engine::fire::RsSnapshot) -> Option<u32> {
    match snap.fixed.as_slice() {
        [(engine::chunk::ShapeId(u32::MAX), ids)] => ids.first().copied(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::chunk::{
        ChunkFacts, Growth, SegmentFacts, SlotKind, SlotRole, SlotShape, WeightKind, WeightShape,
    };
    use engine::driver::DriverLoaded;
    use engine::fire::{FrameId, FrameSubmission, FrameTicket, Lane};
    use engine::load::LoadRequest;
    use engine::transfer::{DeviceReach, KvCopy};

    fn dev_domain() -> MemoryDomain {
        MemoryDomain::Device {
            ordinal: 0,
            reach: DeviceReach::Private,
        }
    }

    struct MockPoolEngine {
        table: ChunkTable,
        refused_bytes: Option<u64>,
        host_room_bytes: Option<i64>,
        own_bytes: std::cell::Cell<Option<u64>>,
        fail_copy: bool,
        fail_kv_copy: bool,
        kv_copies: Vec<KvCopy>,
        kv_copies_settled: usize,
        rungs: Vec<(u32, u32)>,
        residencies: Vec<WeightResidency>,
        released_to: Vec<u32>,
    }
    impl MockPoolEngine {
        fn new(n: u32) -> Self {
            Self {
                table: ChunkTable::identity(n),
                refused_bytes: None,
                host_room_bytes: None,
                own_bytes: std::cell::Cell::new(None),
                fail_copy: false,
                fail_kv_copy: false,
                kv_copies: Vec::new(),
                kv_copies_settled: 0,
                rungs: Vec::new(),
                residencies: Vec::new(),
                released_to: Vec::new(),
            }
        }
    }

    impl DeviceDriver for MockPoolEngine {
        fn kind(&self) -> &'static str {
            "mock"
        }
        fn host_room(&self) -> Option<engine::HostRoom> {
            let bytes = self.host_room_bytes?;
            Some(std::sync::Arc::new(move || Ok(bytes)))
        }
        fn own_memory_in_use(&self) -> Option<u64> {
            self.own_bytes.take()
        }
        fn load(&mut self, _: LoadRequest) -> Result<DriverLoaded> {
            Err(Error::unsupported("mock", "load"))
        }
        fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
            Err(Error::unsupported("mock", "submit"))
        }
        fn chunk_table(&mut self) -> Result<ChunkTable> {
            Ok(self.table.clone())
        }
        fn commit_segments(&mut self, _: u32) -> Result<()> {
            if let Some(bytes) = self.refused_bytes {
                return Err(Error::Exhausted {
                    resource: "device memory",
                    wanted: bytes,
                    available: 0,
                });
            }
            Ok(())
        }
        fn release_segments(&mut self, target: u32) -> Result<()> {
            self.released_to.push(target);
            Ok(())
        }
        fn set_rung(&mut self, f: u32, t: u32) -> Result<()> {
            self.rungs.push((f, t));
            Ok(())
        }
        fn evacuate(&mut self, ev: &Evacuation) -> Result<()> {
            self.table.apply(ev)
        }
        fn copy_slots(&mut self, _: &SlotCopy) -> Result<()> {
            if self.fail_copy {
                Err(Error::Device("injected".into()))
            } else {
                Ok(())
            }
        }
        fn copy_kv(&mut self, copy: &KvCopy) -> Result<()> {
            if self.fail_kv_copy {
                return Err(Error::Device("injected".into()));
            }
            self.kv_copies.push(copy.clone());
            Ok(())
        }
        fn settle_copies(&mut self) -> Result<()> {
            self.kv_copies_settled = self.kv_copies.len();
            Ok(())
        }
        fn set_weight_residency(&mut self, residency: &WeightResidency) -> Result<u64> {
            self.residencies.push(residency.clone());
            Ok(0)
        }
    }

    fn init_pool(total: u32, host: u32, disk: u32, with_record: bool) -> (VmPool, MockPoolEngine) {
        let mk = |id, kind, role| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes: 1024,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role,
        };
        let mut shapes = vec![
            mk(
                0,
                SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                SlotRole::State,
            ),
            mk(1, SlotKind::Fixed { pieces: 1 }, SlotRole::Instance),
        ];
        if with_record {
            shapes.push(mk(2, SlotKind::Fixed { pieces: 2 }, SlotRole::State));
        }
        let facts = ChunkFacts {
            chunk_bytes: 2048,
            total_chunks: total,
            segment_chunks: total,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            shapes,
            act_chunks: vec![(64, 0)],
            host_chunks: host,
            disk_chunks: disk,
            ..ChunkFacts::default()
        };
        let (mut pool, eng) = (VmPool::new(), MockPoolEngine::new(total));
        pool.init(&facts, dev_domain(), Some(eng.table.clone()));
        (pool, eng)
    }

    #[test]
    fn snapshot_pins_the_saved_ring_slots_in_order() {
        let (mut pool, mut driver) = init_pool(8, 0, 0, true);
        let mut facts = pool.facts.clone();
        facts.shapes[0].role = SlotRole::WindowBuffer;
        facts.shapes[2].role = SlotRole::Ring;
        facts.ring_grows = true;
        pool.init(&facts, dev_domain(), None);

        let events = &mut Vec::new();
        let records = [(PageKind::Record, vec![1])];
        pool.alloc_record(&mut driver, 1, events).unwrap();
        let first = pool.resolve_pinned_record(1).unwrap()[0].1[0];
        let saved = [vec![vec![0]; 2]];
        let (units, pinned) = pool
            .pin_units(&mut driver, &records, &saved, events)
            .unwrap();
        assert_eq!(units[0].len(), saved[0].len(), "saved ring width");
        assert_eq!(units[0], [(ShapeId(2), first), (ShapeId(2), first + 1)]);
        assert!(pinned.is_empty());

        pool.unpin_records(&mut driver, &[1], UnpinMode::Preserve, events)
            .unwrap();
        let oversized = [vec![vec![0]; 3]];
        let (units, pinned) = pool
            .pin_units(&mut driver, &records, &oversized, events)
            .unwrap();
        // The snapshot caller refuses the mismatched unit before writing.
        assert_eq!(units[0].len(), 2);
        pool.release_units(&mut driver, &pinned, events).unwrap();
        assert!(pool.resolve_pinned_record(1).is_err());
    }

    #[test]
    fn commit_refusal_reclaims_an_idle_page() {
        let (mut pool, mut driver) = init_pool(4, 0, 0, false);
        pool.segment_chunks = 2;
        pool.max_segments = 2;
        pool.facts.segments.growth = Growth::Bottom;
        driver.refused_bytes = Some(2 * pool.facts.chunk_bytes);
        let kind = PageKind::Kv;
        let events = &mut Vec::new();
        pool.alloc_pages(&mut driver, kind, &[0, 1], events)
            .unwrap();
        pool.unpin_pages(&mut driver, kind, &[0], UnpinMode::Droppable, events)
            .unwrap();
        pool.alloc_pages(&mut driver, kind, &[2], events)
            .expect("reclaim the idle page after a refused commit");
        assert!(pool.translate_kv_page(0).is_err());
        assert!(pool.translate_kv_page(2).is_ok());
    }

    /// Guest state takes chunks beside kv: binding it lowers the kv the pool
    /// can hand out, closing it raises it, and each move is stated once so
    /// the runtime's kv pool follows (Metal served 4 x 256 tokens at 134
    /// stated pages and failed at 69 real ones).
    #[test]
    fn guest_chunks_restate_the_kv_capacity_once_per_move() {
        let (mut pool, mut eng) = init_pool(8, 0, 0, false);
        let target = |e: Option<ShardEvent>| match e {
            Some(ShardEvent::CapacityChanged {
                target_capacity_pages,
                ..
            }) => Some(target_capacity_pages),
            _ => None,
        };
        let first = target(pool.capacity_event_if_changed()).expect("first statement");
        assert!(
            pool.capacity_event_if_changed().is_none(),
            "unchanged: not stated again"
        );

        let meta = pool.instance_shape.unwrap();
        let mut ev = Vec::new();
        let run = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
            .unwrap();
        let lowered = target(pool.capacity_event_if_changed()).expect("guest bind restates");
        assert!(lowered < first, "{lowered} < {first}");

        pool.free_scratch_place(ScratchPlace::Chunks {
            run: 2,
            pieces: vec![run],
        });
        assert_eq!(target(pool.capacity_event_if_changed()), Some(first));
    }

    #[test]
    fn guest_run_reclaims_until_three_chunks_are_adjacent() {
        let (mut pool, mut eng) = init_pool(8, 0, 0, false);
        let mut events = Vec::new();
        let pages = [1, 2, 3, 4, 5, 6];
        pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
            .unwrap();
        pool.unpin_pages(
            &mut eng,
            PageKind::Kv,
            &pages,
            UnpinMode::Droppable,
            &mut events,
        )
        .unwrap();
        pool.budget_chunks = 6;

        // Chunks 4 and 5 are free below the limit. Only chunk 3 needs clearing.
        let meta = pool.instance_shape.unwrap();
        let first = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 3, &mut events)
            .unwrap();
        assert_eq!(pool.table.physical(first), Some(3));
        assert!(matches!(
            events.as_slice(),
            [ShardEvent::EvictedDroppable { kind: PageKind::Kv, pages }] if pages == &[5, 6]
        ));
        assert!(matches!(
            pool.alloc_contiguous_chunk_run(&mut eng, meta, 3, &mut events),
            Err(Error::Exhausted {
                resource: "chunks",
                wanted: 3,
                available: 0,
            })
        ));
    }

    #[test]
    fn refused_guest_runs_keep_droppable_pages() {
        for (budget, droppable) in [(6, &[1, 2, 3, 4][..]), (5, &[9, 10][..])] {
            let (mut pool, mut eng) = init_pool(6, 0, 0, false);
            pool.segment_chunks = 2;
            pool.committed_segments = 3;
            let mut events = Vec::new();
            let pages: Vec<_> = (1..=10).collect();
            pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
                .unwrap();
            pool.free_pages(PageKind::Kv, &[7, 8]).unwrap();
            pool.unpin_pages(
                &mut eng,
                PageKind::Kv,
                droppable,
                UnpinMode::Droppable,
                &mut events,
            )
            .unwrap();
            pool.budget_chunks = budget;
            let meta = pool.instance_shape.unwrap();

            for _ in 0..2 {
                assert!(matches!(
                    pool.alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut events),
                    Err(Error::Exhausted {
                        resource: "chunks",
                        ..
                    })
                ));
                assert!(events.is_empty());
            }
        }
    }

    /// A bind whose parts take chunks one after another, refused at a later
    /// part: the refusal names what that part lacked, while the bind needs
    /// every chunk its parts open, the earlier ones having gone back with
    /// the refusal. That whole need is what the bind waits for
    /// (`instance_chunks_most`, the shard core's refusal of it): room for
    /// the part alone stands at once and the bind is short again.
    #[test]
    fn a_bind_refused_at_a_later_part_needs_every_part_s_chunks() {
        let (mut pool, mut eng) = init_pool(8, 0, 0, false);
        let mut events = Vec::new();
        // Five of eight chunks held by pinned kv (two pages a chunk).
        let pages: Vec<u32> = (1..=10).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
            .unwrap();
        let binding = InstanceBinding::default();
        pool.program_facts_cache.insert(
            binding.program,
            engine::ProgramFacts {
                instance: Footprint {
                    bytes: 2048,
                    slots: 2,
                    contiguous: true,
                },
                ..Default::default()
            },
        );
        // Tables a chunk, then scratch of two runs of two chunks.
        pool.guest_state_cache.insert(
            (binding.program, binding.extents, binding.geometry),
            engine::GuestState {
                scratch: 4 * pool.facts.chunk_bytes,
                run: 2,
                ..Default::default()
            },
        );
        let need = |pool: &mut VmPool, eng: &mut MockPoolEngine| {
            let mut need = GuestNeed::default();
            pool.instance_need(eng, &binding, &[], &mut need).unwrap();
            need
        };
        let whole = need(&mut pool, &mut eng);
        assert_eq!(
            whole,
            GuestNeed {
                runs: [(2, 2)].into_iter().collect(),
                singles: 1,
            },
            "a chunk of tables and two runs of two"
        );
        assert_eq!(whole.chunks(), 5);
        let refused = pool.prepare_instance(&mut eng, &mut binding.clone(), &mut events);
        let Err(Error::Exhausted {
            resource: "chunks",
            wanted,
            ..
        }) = refused
        else {
            panic!("short of chunks: {:?}", refused.err());
        };
        assert!(
            u64::from(whole.chunks()) > wanted,
            "the part it stopped at ({wanted}) is not the bind's need ({whole:?})"
        );
        assert!(
            pool.open_chunks
                .iter()
                .all(|(_, chunk)| { Some(chunk.shape) == pool.kv_shape.map(|kv| kv.id) })
        );
        assert_eq!(
            need(&mut pool, &mut eng),
            whole,
            "the parts went back: the need stands"
        );
    }

    /// Free chunks enough for a run, none adjacent: the chunks in the way
    /// are moved out (an evacuation) and the run lands, so room the runtime
    /// counts in chunks is room the run takes. Where the free chunks are
    /// fewer than the run, nothing moves and the run is refused.
    #[test]
    fn a_run_lands_in_free_chunks_that_lie_apart() {
        let (mut pool, mut eng) = init_pool(8, 0, 0, false);
        let mut events = Vec::new();
        // Kv in chunks 1 to 7 (two pages a chunk), then every other chunk's
        // pages freed: chunks 2, 4 and 6 free, none adjacent.
        let pages: Vec<u32> = (1..=14).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
            .unwrap();
        let chunk_of = |pool: &VmPool, page: u32| match pool.page_get(PageKind::Kv, page) {
            Some(PageState::Pinned { device_slot }) => {
                pool.table.physical(device_slot / 2).unwrap()
            }
            other => panic!("page {page}: {other:?}"),
        };
        let freed: Vec<u32> = pages
            .iter()
            .copied()
            .filter(|&page| chunk_of(&pool, page) % 2 == 0)
            .collect();
        pool.free_pages(PageKind::Kv, &freed).unwrap();
        let limit = pool.committed_phys_limit();
        assert_eq!(pool.free_chunks_below_limit(), 3);
        assert!(
            pool.find_chunk_run(3, limit, &HashMap::new()).is_none(),
            "no run of three lies free"
        );
        let meta = pool.instance_shape.unwrap();
        let first = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 3, &mut events)
            .expect("the chunks in the way move out");
        let start = pool.table.physical(first).unwrap();
        for off in 0..3 {
            let logical = pool.table.logical(start + off).unwrap();
            assert_eq!(pool.open_chunks[&logical].pinned_run, Some((first, 3)));
        }
        // Every kv page kept at its slot, its chunk moved whole.
        for page in pages.iter().copied().filter(|page| !freed.contains(page)) {
            assert!(matches!(
                pool.page_get(PageKind::Kv, page),
                Some(PageState::Pinned { .. })
            ));
        }
        assert_eq!(pool.free_chunks_below_limit(), 0);
        assert!(matches!(
            pool.alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut events),
            Err(Error::Exhausted {
                resource: "chunks",
                wanted: 2,
                available: 0,
            })
        ));
    }

    #[test]
    fn weight_backing_counts_chunks_across_lends_and_returns() {
        let (mut pool, mut eng) = lending_pool();
        let mut fixed = pool.facts.weights[0].clone();
        fixed.id = ShapeId(11);
        fixed.lendable = 0;
        fixed.count = 3;
        pool.facts.weights.push(fixed);

        pool.boot_weights(&mut eng).unwrap();
        assert_eq!(eng.residencies.last().unwrap().backed_chunks, Some(17));
        pool.cap_weight_loan(&mut eng, Some(3 * 1024)).unwrap();
        assert_eq!(eng.residencies.last().unwrap().backed_chunks, Some(5));
        let returned = *pool.lent.keys().next().unwrap();
        pool.return_lent(&mut eng, &[returned]).unwrap();
        assert_eq!(eng.residencies.last().unwrap().backed_chunks, Some(4));
    }

    #[test]
    fn failed_multi_piece_bind_restores_weight_loans() {
        let (mut pool, mut eng) = lending_pool();
        pool.instance_shape = pool.kv_shape;
        pool.boot_weights(&mut eng).unwrap();
        pool.budget_chunks = 4;
        let loans = pool.lent.clone();
        let staging = eng.residencies[0].staging.clone();
        let binding = InstanceBinding::default();
        pool.program_facts_cache
            .insert(binding.program, engine::ProgramFacts::default());
        pool.guest_state_cache.insert(
            (binding.program, binding.extents, binding.geometry),
            engine::GuestState {
                scratch: 4 * pool.facts.chunk_bytes,
                run: 2,
                ..Default::default()
            },
        );

        for _ in 0..2 {
            let mut events = Vec::new();
            assert!(matches!(
                pool.prepare_instance(&mut eng, &mut binding.clone(), &mut events),
                Err(Error::Exhausted {
                    resource: "chunks",
                    ..
                })
            ));
            assert_eq!(pool.lent, loans);
            assert!(loans.keys().all(|loan| !pool.free_logical.contains(loan)));
            assert_eq!(eng.residencies.last().unwrap().staging, staging);
            assert!(pool.open_chunks.is_empty());
            assert!(events.is_empty());
        }
    }

    #[test]
    fn failed_bind_keeps_the_loan_chunk_owned_by_a_shared_adapter() {
        let (sample, _) = lending_pool();
        let (mut pool, mut eng) = lending_pool_with(4, sample.facts.weights.clone());
        pool.adapter_shape = pool.kv_shape;
        pool.instance_shape = pool.kv_shape;
        pool.boot_weights(&mut eng).unwrap();
        let mut binding = InstanceBinding {
            channels: vec![ChannelId(42)],
            ..Default::default()
        };
        pool.program_facts_cache.insert(
            binding.program,
            engine::ProgramFacts {
                adapter: Footprint {
                    bytes: 512,
                    slots: 1,
                    contiguous: true,
                },
                adapter_channels: vec![0],
                ..Default::default()
            },
        );
        pool.guest_state_cache.insert(
            (binding.program, binding.extents, binding.geometry),
            engine::GuestState {
                scratch: 4 * pool.facts.chunk_bytes,
                run: 2,
                ..Default::default()
            },
        );

        assert!(matches!(
            pool.prepare_instance(&mut eng, &mut binding, &mut Vec::new()),
            Err(Error::Exhausted {
                resource: "chunks",
                ..
            })
        ));
        let adapter = &pool.shared_adapters[&(binding.channels, 1)];
        let logical = adapter.slots[0] / 2;
        assert!(pool.open_chunks.contains_key(&logical));
        assert!(!pool.lent.contains_key(&logical));
        assert!(
            eng.residencies
                .last()
                .unwrap()
                .staging
                .iter()
                .all(|(_, slots)| { slots.iter().all(|slot| slot / 2 != logical) })
        );
    }

    #[test]
    fn a_run_chooses_the_window_with_the_smaller_swap() {
        for host_chunks in [1, 2] {
            let (mut pool, mut eng) = init_pool(6, host_chunks, 0, true);
            pool.segment_chunks = 2;
            pool.committed_segments = 3;
            let record = &mut pool.record_shapes[0];
            record.slots_per_chunk = 1;
            record.slot_bytes = pool.facts.chunk_bytes;
            pool.shapes_by_id.insert(record.id, *record);
            let mut events = Vec::new();
            pool.alloc_pages(&mut eng, PageKind::Kv, &[1, 2], &mut events)
                .unwrap();
            pool.alloc_record(&mut eng, 1, &mut events).unwrap();
            pool.unpin_records(&mut eng, &[1], UnpinMode::Preserve, &mut events)
                .unwrap();
            pool.alloc_pages(&mut eng, PageKind::Kv, &[3, 4], &mut events)
                .unwrap();
            pool.unpin_pages(
                &mut eng,
                PageKind::Kv,
                &[3, 4],
                UnpinMode::Preserve,
                &mut events,
            )
            .unwrap();

            let meta = pool.instance_shape.unwrap();
            let first = pool
                .alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut events)
                .unwrap();
            assert_eq!(pool.table.physical(first), Some(4));
            assert!(matches!(
                pool.records.get(&1),
                Some(RecordState::UnpinnedResident { .. })
            ));
        }
    }

    #[test]
    fn guest_run_reclaims_only_until_a_lent_chunk_completes_the_window() {
        let (mut pool, mut eng) = init_pool(6, 0, 0, false);
        pool.segment_chunks = 2;
        pool.committed_segments = 3;
        pool.max_segments = 3;
        let mut events = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[1, 2, 3, 4], &mut events)
            .unwrap();
        for logical in [3, 4] {
            assert!(pool.free_logical.remove(&logical));
            pool.lent.insert(logical, ShapeId(10));
        }
        pool.alloc_pages(&mut eng, PageKind::Kv, &[5, 6], &mut events)
            .unwrap();
        pool.unpin_pages(
            &mut eng,
            PageKind::Kv,
            &[3, 4, 5],
            UnpinMode::Droppable,
            &mut events,
        )
        .unwrap();

        // Evicting pages 3 and 4 frees chunk 2 beside lent chunk 3.
        // Chunk 4's loan and chunk 5's droppable page can stay.
        let meta = pool.instance_shape.unwrap();
        let first = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut events)
            .unwrap();
        assert_eq!(pool.table.physical(first), Some(2));
        assert!(!pool.lent.contains_key(&3));
        assert!(pool.lent.contains_key(&4));
        assert!(pool.page_get(PageKind::Kv, 5).is_some());
    }

    /// A live page short only of what the pressure governor trimmed comes
    /// from the budget before the trim, with the debt stated for the runtime
    /// to preempt by: a yield never fails live state (Metal under macOS
    /// pressure trimmed 355 chunks to 260 and failed every lane of a frame).
    #[test]
    fn a_live_page_short_of_a_yield_trim_is_seated_and_stated_as_debt() {
        let (mut pool, mut eng) = init_pool(6, 0, 0, false);
        pool.budget_chunks = 3;
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[1, 2, 3, 4], &mut ev)
            .unwrap();
        ev.clear();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[5], &mut ev)
            .unwrap();
        assert_eq!(pool.budget_chunks, 3, "the trimmed target stands");
        assert!(
            ev.iter().any(|e| matches!(e,
            ShardEvent::CapacityChanged { target_capacity_pages, pinned_pages, .. }
                if pinned_pages >= target_capacity_pages)),
            "{ev:?}"
        );
        pool.budget_chunks = 6;
        pool.alloc_pages(&mut eng, PageKind::Kv, &[6, 7, 8, 9, 10], &mut ev)
            .unwrap();
        assert!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[11], &mut ev)
                .is_err(),
            "past the hard budget is refused"
        );
    }

    #[test]
    fn evacuate_above_refuses_splitting_pinned_contiguous_run() {
        let (mut pool, mut eng) = init_pool(4, 0, 0, false);
        let mut ev = Vec::new();
        let meta = pool.instance_shape.unwrap();
        assert_eq!(
            pool.alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
                .unwrap(),
            1
        );
        assert!(matches!(
            pool.evacuate_above(&mut eng, 2, &mut ev),
            Err(Error::Exhausted {
                resource: "contiguous_chunks",
                ..
            })
        ));
    }

    #[test]
    fn pin_records_rolls_back_resident_and_allocated_slots_on_failure() {
        let (mut pool, mut eng) = init_pool(3, 2, 0, true);
        let mut ev = Vec::new();
        pool.alloc_record(&mut eng, 1, &mut ev).unwrap();
        pool.alloc_record(&mut eng, 2, &mut ev).unwrap();
        pool.unpin_records(&mut eng, &[1], UnpinMode::Preserve, &mut ev)
            .unwrap();
        pool.alloc_record(&mut eng, 3, &mut ev).unwrap();
        assert!(matches!(
            pool.records.get(&1),
            Some(RecordState::Swapped { .. })
        ));
        pool.free_records(&[3]).unwrap();
        pool.unpin_records(&mut eng, &[2], UnpinMode::Preserve, &mut ev)
            .unwrap();
        let free_before = pool.free_logical.len();
        eng.fail_copy = true;
        assert!(pool.pin_records(&mut eng, &[2, 1], &mut ev).is_err());
        assert!(matches!(
            pool.records.get(&2),
            Some(RecordState::UnpinnedResident { .. })
        ));
        assert!(matches!(
            pool.records.get(&1),
            Some(RecordState::Swapped { .. })
        ));
        assert_eq!(pool.free_logical.len(), free_before);
    }

    #[test]
    fn swap_out_record_falls_back_from_full_host_tier_to_disk() {
        let (mut pool, mut eng) = init_pool(2, 1, 1, true);
        let mut ev = Vec::new();
        pool.alloc_record(&mut eng, 1, &mut ev).unwrap();
        pool.unpin_records(&mut eng, &[1], UnpinMode::Preserve, &mut ev)
            .unwrap();
        pool.alloc_record(&mut eng, 2, &mut ev).unwrap();
        assert!(matches!(
            pool.records.get(&1),
            Some(RecordState::Swapped {
                domain: MemoryDomain::HostPinned,
                ..
            })
        ));
        pool.unpin_records(&mut eng, &[2], UnpinMode::Preserve, &mut ev)
            .unwrap();
        pool.alloc_record(&mut eng, 3, &mut ev).unwrap();
        assert!(matches!(
            pool.records.get(&2),
            Some(RecordState::Swapped {
                domain: MemoryDomain::LocalDisk,
                ..
            })
        ));
    }

    #[test]
    fn lru_eviction_evicts_oldest_droppable_page_first() {
        let (mut pool, mut eng) = init_pool(2, 0, 0, false);
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[10, 20], &mut ev)
            .unwrap();
        pool.unpin_pages(&mut eng, PageKind::Kv, &[20], UnpinMode::Droppable, &mut ev)
            .unwrap();
        pool.unpin_pages(&mut eng, PageKind::Kv, &[10], UnpinMode::Droppable, &mut ev)
            .unwrap();
        ev.clear();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[30], &mut ev)
            .unwrap();
        assert!(
            pool.page_get(PageKind::Kv, 20).is_none() && pool.page_get(PageKind::Kv, 10).is_some()
        );
        assert!(ev.iter().any(|e| matches!(e, ShardEvent::EvictedDroppable { kind: PageKind::Kv, pages } if pages == &[20])));
    }

    #[test]
    fn translate_step_errors_on_unknown_or_unpinned_record() {
        let (mut pool, mut eng) = init_pool(2, 0, 0, true);
        let mut ev = Vec::new();
        pool.alloc_record(&mut eng, 5, &mut ev).unwrap();
        let mut step = Step {
            lanes: vec![Lane {
                record: LaneRecord::Pieces(vec![(ShapeId(2), vec![[5, 99]])]),
                ..Lane::default()
            }],
            ..Step::default()
        };
        assert!(
            pool.translate_step(&mut step)
                .unwrap_err()
                .to_string()
                .contains("99")
        );
    }

    #[test]
    fn state_phys_limit_respects_act_span_chunks_segment_rounding() {
        // Mirror Metal/GPU pool where act_chunks=(128, 343) rounds up to segment-aligned act_span_chunks=348,
        // leaving top_first = 663 - 348 = 315. VmPool must never allocate physical chunk >= 315.
        let mut facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 663,
            segment_chunks: 63,
            segments: SegmentFacts {
                committed: 5,
                max: 11,
                growth: Growth::TwoEnded,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![SlotShape {
                id: ShapeId(0),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                role: SlotRole::State,
                slot_bytes: 1024,
                slots_per_chunk: 1,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
            }],
            act_chunks: vec![(128, 343)],
            act_span_chunks: Some(348),
            ..ChunkFacts::default()
        };
        let mut pool = VmPool::new();
        pool.init(&facts, dev_domain(), None);
        assert_eq!(pool.state_phys_limit(), 315);
        assert_eq!(pool.committed_phys_limit(), 315);
        // Without act_span_chunks, falls back to current_act_chunks (663 - 343 = 320).
        facts.act_span_chunks = None;
        let mut pool2 = VmPool::new();
        pool2.init(&facts, dev_domain(), None);
        assert_eq!(pool2.state_phys_limit(), 320);
    }

    #[test]
    fn translate_step_resolves_rs_buffer_unmapped_slot_copies_and_snapshots() {
        let mk = |id, kind, role| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes: 512,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role,
        };
        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 16,
            segment_chunks: 16,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![
                mk(
                    0,
                    SlotKind::List {
                        tokens: 16,
                        rate: 1,
                        window: None,
                    },
                    SlotRole::State,
                ),
                mk(
                    1,
                    SlotKind::List {
                        tokens: 16,
                        rate: 1,
                        window: None,
                    },
                    SlotRole::RsBuffer,
                ),
                mk(2, SlotKind::Fixed { pieces: 2 }, SlotRole::State),
            ],
            ..ChunkFacts::default()
        };
        let mut eng = MockPoolEngine::new(16);
        let mut pool = VmPool::new();
        pool.init(&facts, dev_domain(), None);
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::RsBuffer, &[10, 11], &mut ev)
            .unwrap();
        pool.alloc_record(&mut eng, 7, &mut ev).unwrap();
        pool.alloc_record(&mut eng, 8, &mut ev).unwrap();
        let phys_10 = pool.resolve_pinned_page(PageKind::RsBuffer, 10).unwrap();
        let phys_11 = pool.resolve_pinned_page(PageKind::RsBuffer, 11).unwrap();
        let rec_8 = pool.resolve_pinned_record(8).unwrap().to_vec();

        let mut step = Step {
            lanes: vec![Lane {
                tables: vec![(ShapeId(1), vec![u32::MAX, 10])],
                rs: engine::fire::RsVerb::Buffer {
                    pages: vec![u32::MAX, 11],
                    base: 0,
                    folded: 0,
                    fold: engine::fire::FoldLen::Host(0),
                    lineage: engine::fire::Lineage::Set,
                },
                slot_copies: vec![(ShapeId(1), vec![[10, 11]])],
                record: LaneRecord::Pieces(vec![(ShapeId(u32::MAX), vec![[7, 8]])]),
                rs_snapshots: vec![engine::fire::RsSnapshot {
                    row: 0,
                    fixed: vec![(ShapeId(u32::MAX), vec![8])],
                }],
                ..Lane::default()
            }],
            ..Step::default()
        };
        pool.translate_step(&mut step).unwrap();
        let lane = &step.lanes[0];
        assert_eq!(lane.tables[0].1, vec![u32::MAX, phys_10]);
        assert!(
            matches!(&lane.rs, engine::fire::RsVerb::Buffer { pages, .. } if *pages == vec![u32::MAX, phys_11])
        );
        assert_eq!(lane.slot_copies[0].1, vec![[phys_10, phys_11]]);
        assert_eq!(lane.rs_snapshots[0].fixed, rec_8);
    }

    /// A pool of 20 chunks of 1 KiB, segments of 2: a kv list of 2 slots a
    /// chunk, and one weight shape the engine fills itself, lendable 30
    /// slots of 2 a chunk (15 chunks).
    fn lending_pool() -> (VmPool, MockPoolEngine) {
        lending_pool_of(vec![WeightShape {
            id: ShapeId(10),
            kind: WeightKind::Expert,
            slot_bytes: 512,
            slots_per_chunk: 2,
            count: 34,
            floor_slots: 0,
            name: "routed".into(),
            seated: None,
            lendable: 30,
        }])
    }

    fn lending_pool_of(weights: Vec<WeightShape>) -> (VmPool, MockPoolEngine) {
        lending_pool_with(20, weights)
    }

    /// A pool of `total` chunks of 1 KiB, every segment backed.
    fn lending_pool_with(total: u32, weights: Vec<WeightShape>) -> (VmPool, MockPoolEngine) {
        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: total,
            segment_chunks: 2,
            segments: SegmentFacts {
                committed: total / 2,
                max: total / 2,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![SlotShape {
                id: ShapeId(0),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: 512,
                slots_per_chunk: 2,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::State,
            }],
            weights,
            ..ChunkFacts::default()
        };
        let eng = MockPoolEngine::new(total);
        let mut pool = VmPool::new();
        pool.init(&facts, dev_domain(), None);
        (pool, eng)
    }

    #[test]
    fn an_engine_filled_cache_is_lent_the_chunks_no_state_needs() {
        let (mut pool, mut eng) = lending_pool();
        let kv_before = pool.target_kv_capacity_pages();
        pool.boot_weights(&mut eng).unwrap();
        assert_eq!(eng.residencies.len(), 1);
        let res = &eng.residencies[0];
        assert!(res.held && res.resident.is_empty());
        // 19 free chunks, all lendable: the shape takes 15 (its 30 slots).
        let (shape, slots) = &res.staging[0];
        assert_eq!(*shape, ShapeId(10));
        assert_eq!(slots.len(), 30);
        assert_eq!(pool.lent.len(), 15);
        // Lent, not reserved: kv still counts them as its room.
        assert_eq!(pool.target_kv_capacity_pages(), kv_before);
    }

    #[test]
    fn a_run_takes_back_one_window_of_lent_chunks_side_by_side() {
        let (mut pool, mut eng) = lending_pool_of(vec![WeightShape {
            id: ShapeId(10),
            kind: WeightKind::Expert,
            slot_bytes: 512,
            slots_per_chunk: 2,
            count: 40,
            floor_slots: 0,
            name: "routed".into(),
            seated: None,
            lendable: 38,
        }]);
        pool.boot_weights(&mut eng).unwrap();
        assert_eq!(pool.lent.len(), 19, "every chunk but the null one is lent");
        let meta = ShapeMeta {
            id: ShapeId(0),
            slots_per_chunk: 2,
            slot_bytes: 512,
            pieces: 1,
        };
        let mut ev = Vec::new();
        let first = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
            .unwrap();
        assert!(ev.is_empty(), "nothing was evicted: {ev:?}");
        assert_eq!(
            pool.lent.len(),
            17,
            "only the window's two chunks came back"
        );
        let phys = pool.table.physical(first).unwrap();
        assert_eq!(phys % 2, 0, "the run lies in one segment");
    }

    #[test]
    fn a_kv_page_with_no_free_chunk_takes_a_lent_chunk_back() {
        let (mut pool, mut eng) = lending_pool();
        pool.boot_weights(&mut eng).unwrap();
        let lent: BTreeSet<u32> = pool.lent.keys().copied().collect();
        // Four chunks free (19 less 15 lent): eight pages fill them; the
        // ninth takes back the one chunk it lacks.
        let mut ev = Vec::new();
        let pages: Vec<u32> = (1..=9).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut ev)
            .unwrap();
        assert!(ev.is_empty(), "no kv page was evicted: {ev:?}");
        assert_eq!(
            eng.residencies.len(),
            2,
            "the engine is told the loan shrank"
        );
        let taken = eng.residencies[0].staging[0].1.len() - eng.residencies[1].staging[0].1.len();
        assert_eq!(taken, 2, "the one chunk the ninth page lacks came back");
        let returned: Vec<u32> = lent
            .iter()
            .copied()
            .filter(|l| !pool.lent.contains_key(l))
            .collect();
        assert_eq!(returned.len(), 1);
        let chunks: BTreeSet<u32> = (1..=9)
            .map(|p| pool.resolve_pinned_page(PageKind::Kv, p).unwrap() / 2)
            .collect();
        assert!(
            chunks.contains(&returned[0]),
            "a page lies in the returned chunk"
        );
        let still: BTreeSet<u32> = eng.residencies[1].staging[0]
            .1
            .iter()
            .map(|slot| slot / 2)
            .collect();
        assert!(
            !still.contains(&returned[0]),
            "a returned chunk is no longer lent"
        );
    }

    #[test]
    fn a_rows_table_is_lent_by_what_one_fire_reads_so_the_experts_take_the_rest() {
        // A token-id table far larger in all than the routed bank, of
        // which one fire reads a sliver: weighed by its floor it is lent
        // what the experts leave, not the loan its size would claim.
        let (mut pool, mut eng) = lending_pool_of(vec![
            WeightShape {
                id: ShapeId(10),
                kind: WeightKind::Expert,
                slot_bytes: 512,
                slots_per_chunk: 2,
                count: 64,
                floor_slots: 4,
                name: "routed".into(),
                seated: None,
                lendable: 60,
            },
            WeightShape {
                id: ShapeId(11),
                kind: WeightKind::Rows,
                slot_bytes: 8,
                slots_per_chunk: 128,
                count: 100_000,
                floor_slots: 4,
                name: "engram".into(),
                seated: None,
                lendable: 99_996,
            },
        ]);
        let kv_before = pool.target_kv_capacity_pages();
        pool.boot_weights(&mut eng).unwrap();
        let lent_to = |id| pool.lent.values().filter(|&&s| s == ShapeId(id)).count();
        assert_eq!(pool.lent.len(), 19, "every free chunk is lent");
        assert_eq!(lent_to(10), 19, "the experts take the loan");
        assert_eq!(lent_to(11), 0, "the table's floor is a sliver of it");
        // The engine holds each floor itself: the pool claims none of it.
        assert_eq!(pool.target_kv_capacity_pages(), kv_before);
    }

    fn routed(lendable: u32) -> WeightShape {
        WeightShape {
            id: ShapeId(10),
            kind: WeightKind::Expert,
            slot_bytes: 512,
            slots_per_chunk: 2,
            count: lendable + 4,
            floor_slots: 4,
            name: "routed".into(),
            seated: None,
            lendable,
        }
    }

    #[test]
    fn a_loan_takes_every_free_chunk_and_kv_takes_back_what_it_lacks() {
        let (mut pool, mut eng) = lending_pool_with(160, vec![routed(400)]);
        pool.boot_weights(&mut eng).unwrap();
        // 159 chunks state may take (the null chunk aside): none held back.
        assert_eq!(pool.lent.len(), 159);
        // Two kv pages a chunk: 36 pages lack 18 chunks, taken back at once.
        let mut ev = Vec::new();
        let pages: Vec<u32> = (1..=36).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut ev)
            .unwrap();
        assert!(ev.is_empty(), "no kv page was evicted: {ev:?}");
        assert_eq!(eng.residencies.len(), 2, "one give-back for 36 pages");
        assert_eq!(pool.lent.len(), 141);
        // The 37th lacks one chunk and takes back that one; the 38th fits
        // in it.
        pool.alloc_pages(&mut eng, PageKind::Kv, &[37], &mut ev)
            .unwrap();
        assert_eq!(eng.residencies.len(), 3);
        assert_eq!(pool.lent.len(), 140);
        pool.alloc_pages(&mut eng, PageKind::Kv, &[38], &mut ev)
            .unwrap();
        assert_eq!(eng.residencies.len(), 3, "the 38th takes nothing back");
        assert!(ev.is_empty());
    }

    #[test]
    fn a_loan_cut_to_its_stages_least_is_split_again_within_the_cut() {
        let (mut pool, mut eng) = lending_pool();
        pool.boot_weights(&mut eng).unwrap();
        assert_eq!(pool.cap_weight_loan(&mut eng, None).unwrap(), 15 * 1024);
        assert_eq!(eng.residencies.len(), 1, "asking changes nothing");
        assert_eq!(
            pool.cap_weight_loan(&mut eng, Some(5 * 1024 + 100))
                .unwrap(),
            5 * 1024
        );
        assert_eq!(pool.lent.len(), 5);
        let res = eng.residencies.last().unwrap();
        assert_eq!(res.staging.len(), 1);
        assert_eq!(res.staging[0].1.len(), 10, "the engine is told the cut");
        assert_eq!(
            pool.cap_weight_loan(&mut eng, Some(20 * 1024)).unwrap(),
            5 * 1024,
            "a cap above the loan grows nothing"
        );
    }

    #[test]
    fn a_lent_share_follows_each_caches_weight_and_stops_at_its_want() {
        assert_eq!(split_lend(10, &[(100, 3), (100, 1)]), vec![8, 2]);
        assert_eq!(split_lend(10, &[(2, 3), (100, 1)]), vec![2, 8]);
        assert_eq!(split_lend(10, &[(2, 1), (3, 1)]), vec![2, 3]);
        assert_eq!(split_lend(0, &[(2, 1)]), vec![0]);
    }

    #[test]
    fn boot_weights_reserves_chunks_and_notifies_engine_residency() {
        let mk = |id, kind, role| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes: 512,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role,
        };
        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 10,
            segment_chunks: 10,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![mk(
                0,
                SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                SlotRole::State,
            )],
            weights: vec![WeightShape {
                id: ShapeId(10),
                kind: WeightKind::Expert,
                slot_bytes: 512,
                slots_per_chunk: 2,
                count: 5,
                floor_slots: 2,
                name: "moe.experts".into(),
                seated: None,
                lendable: 0,
            }],
            held_bytes: 2048,
            ..ChunkFacts::default()
        };
        let mut eng = MockPoolEngine::new(10);
        let mut pool = VmPool::new();
        pool.init(&facts, dev_domain(), None);
        pool.boot_weights(&mut eng).unwrap();
        assert_eq!(eng.residencies.len(), 1);
        let res = &eng.residencies[0];
        assert!(res.held && res.staging.is_empty());
        assert_eq!(res.resident.len(), 5);
        // 5 atoms @ 2 slots/chunk = 3 chunks reserved, plus chunk 0 => 4 reserved chunks;
        // set_residency returned 0 held_bytes, so 6 state chunks remain for KV.
        assert_eq!(pool.state_chunks_capacity(), 6);
        let weight_chunks: BTreeSet<u32> = res.resident.iter().map(|r| r.slot / 2).collect();
        assert_eq!(weight_chunks.len(), 3);
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[1, 2], &mut ev)
            .unwrap();
        let kv_chunk = pool.resolve_pinned_page(PageKind::Kv, 1).unwrap() / 2;
        assert!(
            !weight_chunks.contains(&kv_chunk),
            "KV page must never overlap reserved weight chunk"
        );
    }

    #[test]
    fn translate_kv_copy_and_reverse_translate_beam_list_handle_non_identity_pages() {
        let mk = |id, kind, role| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes: 512,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role,
        };
        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 6,
            segment_chunks: 6,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![mk(
                0,
                SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                SlotRole::State,
            )],
            ..ChunkFacts::default()
        };
        let mut eng = MockPoolEngine::new(6);
        let mut pool = VmPool::new();
        pool.init(&facts, dev_domain(), None);
        let mut ev = Vec::new();
        // Logical IDs 100 and 200 map to physical slots 2 and 3 (non-identity).
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 200], &mut ev)
            .unwrap();
        let p100 = pool.translate_kv_page(100).unwrap();
        let p200 = pool.translate_kv_page(200).unwrap();
        assert_ne!(p100, 100);
        assert_ne!(p200, 200);

        let rev = pool.reverse_translate_kv_pages(vec![p200, p100, 9999]);
        assert_eq!(rev, vec![200, 100, 9999]);
    }

    #[test]
    fn logical_chunk_facts_reserves_guest_chunks_and_exposes_swap_capacity() {
        let mk = |id, kind, role| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes: 512,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role,
        };
        let facts = ChunkFacts {
            chunk_bytes: 1024,
            total_chunks: 18, // 1 null + 17 state
            segment_chunks: 18,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            reserved: vec![ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1,
            }],
            shapes: vec![
                mk(
                    0,
                    SlotKind::List {
                        tokens: 16,
                        rate: 1,
                        window: None,
                    },
                    SlotRole::State,
                ),
                mk(1, SlotKind::Fixed { pieces: 1 }, SlotRole::Instance),
                mk(2, SlotKind::Fixed { pieces: 1 }, SlotRole::Channel),
            ],
            host_chunks: 64,
            disk_chunks: 128,
            ..ChunkFacts::default()
        };
        let mut pool = VmPool::new();
        pool.init(&facts, dev_domain(), None);
        let logical = pool.logical_chunk_facts();
        // 17 state chunks minus 2 guest role chunks (Instance + Channel) = 15 KV chunks + 1 null = 16.
        // Physical swap tiers stay shard-private; runtime sees only scalar `swap_kv_pages()`.
        assert_eq!(logical.total_chunks, 16);
        assert_eq!(logical.host_chunks, 0);
        assert_eq!(logical.disk_chunks, 0);
        assert_eq!(pool.swap_kv_pages(), (64 + 128) * 2);
        assert_eq!(pool.target_kv_capacity_pages(), 30);
    }

    #[test]
    fn vm_pool_clone_pages_handles_resident_and_swapped_sources() {
        let (mut pool, mut eng) = init_pool(3, 4, 0, false);
        let mut ev = Vec::new();
        // Device holds 3 chunks * 2 slots = 6 KV pages (after 1 guest chunk reserved -> 4 pages).
        pool.alloc_pages(&mut eng, PageKind::Kv, &[10, 11], &mut ev)
            .unwrap();
        // Resident -> newly allocated destination (auto-allocated by clone_pages).
        pool.clone_pages(&mut eng, PageKind::Kv, &[(10, 20), (11, 11)], &mut ev)
            .unwrap();
        assert_eq!(eng.kv_copies_settled, 1, "settled before reuse");
        assert_ne!(
            pool.translate_kv_page(10).unwrap(),
            pool.translate_kv_page(20).unwrap()
        );

        // Swap logical page 10 to HostPinned by unpinning Preserve and filling the 4 KV slots.
        pool.unpin_pages(&mut eng, PageKind::Kv, &[10], UnpinMode::Preserve, &mut ev)
            .unwrap();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[30, 31], &mut ev)
            .unwrap();
        assert!(matches!(
            pool.page_get(PageKind::Kv, 10),
            Some(PageState::Swapped {
                domain: MemoryDomain::HostPinned,
                ..
            })
        ));

        // Free one device page so destination 40 fits, then clone directly from swapped source 10.
        pool.free_pages(PageKind::Kv, &[31]).unwrap();
        pool.clone_pages(&mut eng, PageKind::Kv, &[(10, 40)], &mut ev)
            .unwrap();
        assert!(matches!(
            pool.page_get(PageKind::Kv, 40),
            Some(PageState::Pinned { .. })
        ));
        // Unknown source page must fail cleanly.
        assert!(
            pool.clone_pages(&mut eng, PageKind::Kv, &[(999, 41)], &mut ev)
                .is_err()
        );
    }

    /// A batch sent again after a later op in it failed repeats its
    /// allocations; one whose page was unpinned and swapped out meanwhile
    /// brings the page back pinned instead of refusing it.
    #[test]
    fn vm_pool_alloc_pages_again_brings_a_swapped_page_back() {
        let (mut pool, mut eng) = init_pool(3, 4, 0, false);
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[10, 11], &mut ev)
            .unwrap();
        pool.unpin_pages(&mut eng, PageKind::Kv, &[10], UnpinMode::Preserve, &mut ev)
            .unwrap();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[30, 31, 32], &mut ev)
            .unwrap();
        assert!(matches!(
            pool.page_get(PageKind::Kv, 10),
            Some(PageState::Swapped { .. })
        ));
        // No device slot free: the repeat waits for room, it is not refused
        // as an invalid submission.
        assert!(matches!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[10], &mut ev),
            Err(Error::Exhausted { .. })
        ));
        assert!(matches!(
            pool.page_get(PageKind::Kv, 10),
            Some(PageState::Swapped { .. })
        ));
        // With a slot freed, the repeated batch lands: the page is pinned.
        pool.free_pages(PageKind::Kv, &[31]).unwrap();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[10, 11], &mut ev)
            .unwrap();
        assert!(matches!(
            pool.page_get(PageKind::Kv, 10),
            Some(PageState::Pinned { .. })
        ));
        assert!(matches!(
            pool.page_get(PageKind::Kv, 11),
            Some(PageState::Pinned { .. })
        ));
    }

    #[test]
    fn host_room_counts_backed_activation_span_once() {
        const CHUNK_BYTES: i64 = 2048;
        let mut facts = ChunkFacts {
            chunk_bytes: CHUNK_BYTES as u64,
            total_chunks: 20,
            segment_chunks: 2,
            segments: SegmentFacts {
                committed: 0,
                max: 10,
                growth: Growth::TwoEnded,
            },
            act_chunks: vec![(64, 3)],
            act_span_chunks: Some(4),
            shapes: vec![SlotShape {
                id: ShapeId(0),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: CHUNK_BYTES as u64,
                slots_per_chunk: 1,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::State,
            }],
            ..ChunkFacts::default()
        };
        for (case, committed, room_chunks) in [("gap", 4, 4), ("no gap", 10, -4)] {
            facts.segments.committed = committed;
            let (mut pool, mut eng) = (VmPool::new(), MockPoolEngine::new(facts.total_chunks));
            eng.host_room_bytes = Some(room_chunks * CHUNK_BYTES);
            pool.init(&facts, dev_domain(), None);
            pool.update_budget(&mut eng, None, 0.0, &mut Vec::new())
                .unwrap();
            assert_eq!(pool.target_kv_capacity_pages(), 11, "{case}");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn os_pressure_governor_shrinks_releases_segments_and_recovers() {
        let dir = std::env::temp_dir().join(format!("pie-shard-gov-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let pfile = dir.join("pressure");
        std::fs::write(&pfile, "0.0").unwrap();

        let mk = |id, kind, role| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes: 1024,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role,
        };
        let facts = ChunkFacts {
            chunk_bytes: 2048,
            total_chunks: 8,
            segment_chunks: 2,
            segments: SegmentFacts {
                committed: 4,
                max: 4,
                growth: Growth::Bottom,
            },
            shapes: vec![mk(
                0,
                SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                SlotRole::State,
            )],
            act_chunks: vec![(64, 0)],
            host_chunks: 4,
            disk_chunks: 0,
            ..ChunkFacts::default()
        };
        let (mut pool, mut eng) = (VmPool::new(), MockPoolEngine::new(8));
        pool.init(&facts, dev_domain(), Some(eng.table.clone()));
        pool.set_pressure_source(Some(engine::pressure::Source::File(pfile.clone())));

        let mut ev = Vec::new();
        // Enable full OS-pressure yielding (as on unified memory) with pressure = 0.0.
        pool.update_budget(&mut eng, None, 1.0, &mut ev).unwrap();
        let full_budget = pool.budget_chunks;
        assert_eq!(full_budget, 8);

        // Allocate and unpin Droppable pages across the upper segments.
        let pages: Vec<u32> = (0..10).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut ev)
            .unwrap();
        pool.unpin_pages(
            &mut eng,
            PageKind::Kv,
            &pages,
            UnpinMode::Droppable,
            &mut ev,
        )
        .unwrap();
        ev.clear();

        // Spike OS pressure to 1.0 -> tick_pressure_now shrinks to floor, evicts droppable pages,
        // releases elastic segments back to the OS, and emits CapacityChanged(pressure=1.0).
        std::fs::write(&pfile, "1.0").unwrap();
        assert!(pool.tick_pressure_now(&mut eng, &mut ev).unwrap());
        assert!(
            pool.budget_chunks < full_budget,
            "budget must shrink under pressure=1.0"
        );
        assert!(
            !eng.released_to.is_empty(),
            "elastic segments must be released under pressure"
        );
        assert!(
            ev.iter().any(|e| matches!(e, ShardEvent::CapacityChanged { pressure, .. } if (*pressure - 1.0).abs() < 1e-3)),
            "CapacityChanged must report live OS pressure"
        );

        // Ease OS pressure back to 0.0 -> budget recovers to full ceiling.
        ev.clear();
        std::fs::write(&pfile, "0.0").unwrap();
        assert!(pool.tick_pressure_now(&mut eng, &mut ev).unwrap());
        assert_eq!(
            pool.budget_chunks, full_budget,
            "budget must recover when pressure eases"
        );
        let _ = std::fs::remove_dir_all(&dir);
        #[cfg(target_os = "macos")]
        {
            eng.own_bytes.set(Some(u64::MAX));
            pool.set_pressure_source(Some(engine::pressure::Source::MacosBesideOwn));
            let pressure = pool.sample_pressure(&eng, true);
            assert_eq!(eng.own_bytes.get(), None, "the pool must ask its driver");
            assert_eq!(pressure, 0.0);
        }
    }

    /// A pressure reading that wavers by less than a step leaves the budget
    /// and the segments as they are; one that moves it by a step moves it.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_pressure_reading_that_wavers_by_less_than_a_step_leaves_the_budget() {
        let dir = std::env::temp_dir().join(format!("pie-shard-waver-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let pfile = dir.join("pressure");
        std::fs::write(&pfile, "0.0").unwrap();
        let facts = ChunkFacts {
            chunk_bytes: 2048,
            total_chunks: 8,
            segment_chunks: 2,
            segments: SegmentFacts {
                committed: 4,
                max: 4,
                growth: Growth::Bottom,
            },
            shapes: vec![SlotShape {
                id: ShapeId(0),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: 1024,
                slots_per_chunk: 2,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::State,
            }],
            act_chunks: vec![(64, 0)],
            host_chunks: 4,
            disk_chunks: 0,
            ..ChunkFacts::default()
        };
        let (mut pool, mut eng) = (VmPool::new(), MockPoolEngine::new(8));
        pool.init(&facts, dev_domain(), Some(eng.table.clone()));
        pool.set_pressure_source(Some(engine::pressure::Source::File(pfile.clone())));
        let mut ev = Vec::new();
        pool.update_budget(&mut eng, None, 1.0, &mut ev).unwrap();
        assert_eq!(pool.budget_chunks, 8);

        // 0.1 asks for 7 chunks of 8: less than the step (a segment, 2).
        std::fs::write(&pfile, "0.1").unwrap();
        assert!(!pool.tick_pressure_now(&mut eng, &mut ev).unwrap());
        assert_eq!(pool.budget_chunks, 8);
        assert!(eng.released_to.is_empty());

        // 0.5 asks for 4: a step and more, so the budget moves.
        std::fs::write(&pfile, "0.5").unwrap();
        assert!(pool.tick_pressure_now(&mut eng, &mut ev).unwrap());
        assert!(pool.budget_chunks <= 5, "{}", pool.budget_chunks);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pool whose every chunk kv holds, two of them half empty: kv pages
    /// `0..8` in four chunks, pages 1 and 3 freed.
    fn pool_with_scattered_kv_slots() -> (VmPool, MockPoolEngine, Vec<u32>) {
        let (mut pool, mut eng) = init_pool(6, 0, 0, true);
        let mut ev = Vec::new();
        // Kv pages until no chunk is free and none has a free slot.
        let mut pages = Vec::new();
        for page in 0..64 {
            if pool.free_logical.is_empty() && pool.non_full_chunks.values().all(BTreeSet::is_empty)
            {
                break;
            }
            if pool
                .alloc_pages(&mut eng, PageKind::Kv, &[page], &mut ev)
                .is_err()
            {
                break;
            }
            pages.push(page);
        }
        assert!(pages.len() >= 6, "kv took {} pages", pages.len());
        assert!(pool.free_logical.is_empty(), "kv holds every chunk");
        // One page out of each of two chunks: two free slots, no free chunk.
        let slots = slots_of(&pool, &pages);
        let first = pages[0];
        let other = pages
            .iter()
            .zip(&slots)
            .find(|&(_, &slot)| slot / 2 != slots[0] / 2)
            .map(|(&page, _)| page)
            .expect("a page in another chunk");
        pool.free_pages(PageKind::Kv, &[first, other]).unwrap();
        assert!(
            pool.free_logical.is_empty(),
            "two chunks half empty, none free"
        );
        pages.retain(|&page| page != first && page != other);
        (pool, eng, pages)
    }

    fn slots_of(pool: &VmPool, pages: &[u32]) -> Vec<u32> {
        pages
            .iter()
            .map(|&page| match pool.page_get(PageKind::Kv, page) {
                Some(PageState::Pinned { device_slot })
                | Some(PageState::UnpinnedResident { device_slot, .. }) => device_slot,
                state => panic!("page {page} is {state:?}"),
            })
            .collect()
    }

    #[test]
    /// The runtime counts kv pages as if packed, so a state record it was
    /// granted room for finds kv's free slots scattered over chunks and no
    /// chunk free. The pool packs kv: the emptiest chunk's pinned page moves
    /// to another chunk's free slot, on the device, and the record takes the
    /// chunk. Every page keeps its id and its pin.
    fn a_record_short_of_a_chunk_takes_one_kv_is_packed_out_of() {
        let (mut pool, mut eng, live) = pool_with_scattered_kv_slots();
        let before = slots_of(&pool, &live);
        let pinned = pool.pinned_kv_pages();
        let mut ev = Vec::new();
        pool.alloc_record(&mut eng, 1, &mut ev)
            .expect("kv's two free slots make the record's chunk");
        assert_eq!(pool.kv_chunks_relocated(), 1);
        assert_eq!(pool.pinned_kv_pages(), pinned, "no page lost its pin");
        let after = slots_of(&pool, &live);
        let mut unique = after.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), live.len(), "no two pages share a slot");
        // One page moved, and the copy the engine was sent is that move.
        let moved: Vec<(u32, u32)> = before
            .iter()
            .zip(&after)
            .filter(|(old, new)| old != new)
            .map(|(&old, &new)| (old, new))
            .collect();
        assert_eq!(moved.len(), 1, "{before:?} -> {after:?}");
        assert_eq!(eng.kv_copies.len(), 1);
        assert_eq!(eng.kv_copies[0].src_page_ids, vec![moved[0].0]);
        assert_eq!(eng.kv_copies[0].dst_page_ids, vec![moved[0].1]);
        assert_eq!(eng.kv_copies_settled, 1, "settled before reuse");
        // The record's chunk is none a kv page lies in.
        let record_chunk = moved[0].0 / 2;
        assert!(after.iter().all(|slot| slot / 2 != record_chunk));
        assert_eq!(
            pool.open_chunks.get(&record_chunk).map(|chunk| chunk.shape),
            Some(ShapeId(2))
        );
        for &page in &live {
            pool.resolve_pinned_page(PageKind::Kv, page)
                .expect("every page still fires");
        }
        // Kv is packed now: the next record has no room, and says so.
        assert!(pool.alloc_record(&mut eng, 2, &mut ev).is_err());
        assert_eq!(pool.kv_chunks_relocated(), 1);
    }

    #[test]
    /// A copy the engine refuses moves nothing: every page is where it was,
    /// the slots taken for the move are free again, and the move goes
    /// through once the engine takes it.
    fn a_kv_chunk_whose_copy_fails_keeps_its_pages_where_they_were() {
        let (mut pool, mut eng, live) = pool_with_scattered_kv_slots();
        let before = slots_of(&pool, &live);
        let mut ev = Vec::new();
        eng.fail_kv_copy = true;
        assert!(pool.alloc_record(&mut eng, 1, &mut ev).is_err());
        assert_eq!(slots_of(&pool, &live), before);
        assert_eq!(pool.kv_chunks_relocated(), 0);
        assert!(pool.free_logical.is_empty());
        let free: usize = pool
            .open_chunks
            .values()
            .map(|chunk| chunk.free_indices.len())
            .sum();
        assert_eq!(free, 2, "the two free slots are free again");
        eng.fail_kv_copy = false;
        pool.alloc_record(&mut eng, 1, &mut ev)
            .expect("the move goes through");
        assert_eq!(pool.kv_chunks_relocated(), 1);
    }

    #[test]
    /// No kv page moves where a slot may be held outside the pool: another
    /// shard of the group, or a program that keeps page lists on the
    /// device. The record is refused, as before.
    fn no_kv_page_moves_where_its_slot_is_held_outside_the_pool() {
        let (mut pool, mut eng, live) = pool_with_scattered_kv_slots();
        let before = slots_of(&pool, &live);
        let mut ev = Vec::new();
        pool.bar_kv_moves(true);
        assert!(pool.alloc_record(&mut eng, 1, &mut ev).is_err());
        pool.bar_kv_moves(false);
        pool.note_device_geometry(InstanceId(7));
        assert!(pool.alloc_record(&mut eng, 1, &mut ev).is_err());
        assert_eq!(slots_of(&pool, &live), before);
        assert!(eng.kv_copies.is_empty());
        pool.release_instance(InstanceId(7));
        pool.alloc_record(&mut eng, 1, &mut ev)
            .expect("its instance closed, kv packs");
    }

    #[test]
    /// A raise needs the top chunk back and no chunk below is free to take
    /// it whole, but kv's free slots below hold its pages: they move there
    /// on the device and the chunk is vacated. Barred from moving pages,
    /// the raise is refused as before.
    fn a_chunk_above_a_new_limit_is_emptied_into_kv_slots_below_it() {
        let (mut pool, mut eng, live) = pool_with_scattered_kv_slots();
        let top = pool
            .open_chunks
            .keys()
            .filter_map(|&l| pool.table.physical(l))
            .max()
            .unwrap();
        let mut ev = Vec::new();
        pool.bar_kv_moves(true);
        assert!(matches!(
            pool.evacuate_above(&mut eng, top, &mut ev),
            Err(Error::Exhausted {
                resource: "chunks",
                ..
            })
        ));
        pool.bar_kv_moves(false);
        let pinned = pool.pinned_kv_pages();
        pool.evacuate_above(&mut eng, top, &mut ev)
            .expect("the top chunk's pages fit kv's free slots below");
        assert!(!pool.has_open_chunk_at_or_above(top));
        assert_eq!(pool.kv_chunks_relocated(), 1);
        assert_eq!(eng.kv_copies.len(), 1);
        assert_eq!(pool.pinned_kv_pages(), pinned);
        let mut slots = slots_of(&pool, &live);
        assert!(
            slots
                .iter()
                .all(|slot| pool.table.physical(slot / 2).is_some_and(|p| p < top)),
            "every page lies below the limit: {slots:?}"
        );
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), live.len(), "no two pages share a slot");
    }
}
