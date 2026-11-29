//! Autonomous shard-side physical pool controller (`VmPool`) implementing the
//! Phase 0b / Rev 7 §2.4 logical VM `Pin`/`Unpin` contract over any [`Engine`]
//! exposing [`ChunkFacts`], [`Pool`], and [`Tiers`] (specifically 1-GPU `engine-cuda`).
//!
//! Responsibilities owned exclusively by the shard:
//! - Physical chunk allocation, `ChunkTable` tracking, and dynamic CUDA VMM
//!   segment `commit`/`release` + `evacuate`.
//! - Logical page 4-verb lifecycle (`AllocPages`, `UnpinPages`, `PinPages`,
//!   `FreePages`) across `PageKind::{Kv, RsBuffer, WindowBuffer}` with lazy VRAM
//!   retention, autonomous `Droppable` eviction (`EvictedDroppable`), and
//!   transparent `Preserve` swap-out/swap-in over `HostPinned`/`LocalDisk`.
//! - Logical record lifecycle (`AllocRecord`, `ForkRecord`, `UnpinRecords`,
//!   `PinRecords`, `FreeRecords`) with device/tier CoW copy.
//! - Autonomous activation rung management (`EnsureFireTokens`) and budget
//!   enforcement (`UpdateBudget` -> active-pin debt `CapacityChanged`).
//! - Autonomous guest-role slot placement (`SlotRole::{Instance, Channel, Adapter}`,
//!   scratch, and refcounted pair tables).
//! - Fast logical-to-physical translation of `Step` lanes on `Fire`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use engine::channel::{ChannelId, ChannelRegistration};
use engine::chunk::{
    ChunkFacts, ChunkTable, Evacuation, Growth, Reserved, ReservedRun, SegmentFacts, ShapeId,
    SlotCopy, SlotKind, SlotRole,
};
use engine::error::{Error, Result};
use engine::fire::{LaneRecord, Step};
use engine::program::{
    BindExtents, Footprint, GuestState, InstanceBinding, InstanceId, ProgramFacts, ProgramId,
    RingSlots, ScratchPlace,
};
use engine::transfer::{DeviceReach, MemoryDomain};
use engine::wire::{PageKind, ShardEvent, UnpinMode};
use engine::Engine;
use eta_ir::registry::GeometryClass;

type RecordPieces = Vec<(ShapeId, Vec<u32>)>;

#[derive(Debug, Clone)]
struct OpenChunk {
    shape: ShapeId,
    slots_per_chunk: u32,
    free_indices: Vec<u32>,
    /// True when this chunk belongs to a multi-chunk contiguous guest scratch/pair run.
    pinned_run: Option<(u32, u32)>,
}

impl OpenChunk {
    fn new(shape: ShapeId, slots_per_chunk: u32) -> Self {
        let mut free_indices = Vec::with_capacity(slots_per_chunk as usize);
        for i in (0..slots_per_chunk).rev() {
            free_indices.push(i);
        }
        Self {
            shape,
            slots_per_chunk,
            free_indices,
            pinned_run: None,
        }
    }

    fn used(&self) -> u32 {
        self.slots_per_chunk.saturating_sub(self.free_indices.len() as u32)
    }

    fn is_empty(&self) -> bool {
        self.used() == 0
    }

    fn alloc_one(&mut self, logical_chunk: u32) -> Option<u32> {
        let idx = self.free_indices.pop()?;
        Some(logical_chunk * self.slots_per_chunk + idx)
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
        let mut run_start = None;
        let mut run_len = 0u32;
        for (idx, &is_free) in free_set.iter().enumerate() {
            if is_free {
                if run_len == 0 {
                    run_start = Some(idx as u32);
                }
                run_len += 1;
                if run_len == count {
                    break;
                }
            } else {
                run_start = None;
                run_len = 0;
            }
        }
        if run_len < count {
            return None;
        }
        let start = run_start?;
        let end = start + count;
        self.free_indices.retain(|&idx| idx < start || idx >= end);
        Some((start..end).map(|i| logical_chunk * self.slots_per_chunk + i).collect())
    }

    fn free_one(&mut self, slot_ref: u32) {
        let idx = slot_ref % self.slots_per_chunk;
        debug_assert!(!self.free_indices.contains(&idx));
        self.free_indices.push(idx);
    }
}

/// Off-device tier chunk/slot allocator (`HostPinned` or `LocalDisk`).
#[derive(Debug, Default)]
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
        let chunk = *self.free_chunks.iter().next()?;
        self.free_chunks.remove(&chunk);
        let mut open = OpenChunk::new(shape, slots_per_chunk);
        let slot = open.alloc_one(chunk)?;
        self.open.insert(chunk, open);
        Some(slot)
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
        pieces: Vec<(ShapeId, Vec<u32>)>,
    },
    UnpinnedResident {
        pieces: Vec<(ShapeId, Vec<u32>)>,
        mode: UnpinMode,
        tick: u64,
    },
    Swapped {
        domain: MemoryDomain,
        pieces: Vec<(ShapeId, Vec<u32>)>,
        tick: u64,
    },
}

#[derive(Debug, Default)]
struct OwnedGuestInstance {
    instance_slots: Vec<u32>,
    ring_slots: Vec<RingSlots>,
    adapter_slots: Vec<u32>,
    scratch: ScratchPlace,
    pair_key: Option<(ProgramId, BindExtents, GeometryClass)>,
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

/// Autonomous shard-side physical memory pool behind the Phase 0b logical VM
/// `Pin`/`Unpin` contract.
pub struct VmPool {
    /// True once initialized from a real `ChunkFacts` load.
    initialized: bool,
    facts: ChunkFacts,
    device_domain: MemoryDomain,

    // Shape lookup tables derived from `facts.shapes`.
    shapes_by_id: HashMap<ShapeId, ShapeMeta>,
    kv_shape: Option<ShapeMeta>,
    rs_buf_shape: Option<ShapeMeta>,
    win_buf_shape: Option<ShapeMeta>,
    /// Fixed record shapes in order (`Ring` first if present, then `State` fixed shapes).
    record_shapes: Vec<ShapeMeta>,
    instance_shape: Option<ShapeMeta>,
    channel_shape: Option<ShapeMeta>,
    adapter_shape: Option<ShapeMeta>,

    // Physical device chunk & segment state.
    table: ChunkTable,
    reserved_chunks: BTreeSet<u32>,
    committed_segments: u32,
    max_segments: u32,
    segment_chunks: u32,
    budget_chunks: u32,
    current_rung_idx: usize,
    open_chunks: BTreeMap<u32, OpenChunk>,
    /// Free logical chunks currently mapped to physical chunks `< total_chunks`.
    free_logical: BTreeSet<u32>,

    // Off-device tiers.
    host_tier: TierPool,
    disk_tier: TierPool,

    // Logical VM page & record tables with O(log N) LRU indexes for unpinned pages.
    tick: u64,
    pages: HashMap<(PageKind, u32), PageState>,
    droppable_lru: BTreeSet<(u64, PageKind, u32)>,
    preserve_lru: BTreeSet<(u64, PageKind, u32)>,
    records: HashMap<u32, RecordState>,

    // Autonomous guest-role slot ownership.
    guest_channels: HashMap<ChannelId, Vec<u32>>,
    guest_instances: HashMap<InstanceId, OwnedGuestInstance>,
    guest_pairs: HashMap<(ProgramId, BindExtents, GeometryClass), OwnedGuestPair>,
    next_pair_gen: u64,
}

impl Default for VmPool {
    fn default() -> Self {
        Self::new()
    }
}

impl VmPool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            initialized: false,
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
            instance_shape: None,
            channel_shape: None,
            adapter_shape: None,
            table: ChunkTable::default(),
            reserved_chunks: BTreeSet::new(),
            committed_segments: 0,
            max_segments: 0,
            segment_chunks: 1,
            budget_chunks: 0,
            current_rung_idx: 0,
            open_chunks: BTreeMap::new(),
            free_logical: BTreeSet::new(),
            host_tier: TierPool::default(),
            disk_tier: TierPool::default(),
            tick: 1,
            pages: HashMap::new(),
            droppable_lru: BTreeSet::new(),
            preserve_lru: BTreeSet::new(),
            records: HashMap::new(),
            guest_channels: HashMap::new(),
            guest_instances: HashMap::new(),
            guest_pairs: HashMap::new(),
            next_pair_gen: 1,
        }
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    fn set_page_state(&mut self, kind: PageKind, id: u32, state: PageState) {
        if let Some(PageState::UnpinnedResident { mode, tick, .. }) =
            self.pages.insert((kind, id), state)
        {
            match mode {
                UnpinMode::Droppable => {
                    self.droppable_lru.remove(&(tick, kind, id));
                }
                UnpinMode::Preserve => {
                    self.preserve_lru.remove(&(tick, kind, id));
                }
            }
        }
        if let PageState::UnpinnedResident { mode, tick, .. } = state {
            match mode {
                UnpinMode::Droppable => {
                    self.droppable_lru.insert((tick, kind, id));
                }
                UnpinMode::Preserve => {
                    self.preserve_lru.insert((tick, kind, id));
                }
            }
        }
    }

    fn remove_page_state(&mut self, kind: PageKind, id: u32) -> Option<PageState> {
        let prev = self.pages.remove(&(kind, id));
        if let Some(PageState::UnpinnedResident { mode, tick, .. }) = prev {
            match mode {
                UnpinMode::Droppable => {
                    self.droppable_lru.remove(&(tick, kind, id));
                }
                UnpinMode::Preserve => {
                    self.preserve_lru.remove(&(tick, kind, id));
                }
            }
        }
        prev
    }

    /// Picks the oldest unpinned resident page of `mode`, optionally preferring or
    /// restricting to chunks at/above `min_phys` or matching `prefer_shape`.
    /// O(log N) on the common un-filtered path via `droppable_lru` / `preserve_lru`.
    fn next_eviction_page(
        &self,
        mode: UnpinMode,
        prefer_shape: Option<ShapeId>,
        min_phys: Option<u32>,
    ) -> Option<(u64, PageKind, u32, u32, ShapeMeta)> {
        let lru = match mode {
            UnpinMode::Droppable => &self.droppable_lru,
            UnpinMode::Preserve => &self.preserve_lru,
        };
        if prefer_shape.is_none() && min_phys.is_none() {
            let &(tick, kind, id) = lru.iter().next()?;
            let shape = self.shape_for_kind(kind).ok()?;
            let Some(PageState::UnpinnedResident { device_slot, .. }) =
                self.pages.get(&(kind, id))
            else {
                return None;
            };
            return Some((tick, kind, id, *device_slot, shape));
        }
        let mut fallback: Option<(u64, PageKind, u32, u32, ShapeMeta)> = None;
        for &(tick, kind, id) in lru {
            let Ok(shape) = self.shape_for_kind(kind) else {
                continue;
            };
            let Some(&PageState::UnpinnedResident { device_slot, .. }) =
                self.pages.get(&(kind, id))
            else {
                continue;
            };
            if let Some(floor) = min_phys {
                let logical = device_slot / shape.slots_per_chunk.max(1);
                if self.table.physical(logical).is_some_and(|p| p >= floor) {
                    return Some((tick, kind, id, device_slot, shape));
                }
                continue;
            }
            if prefer_shape == Some(shape.id) {
                return Some((tick, kind, id, device_slot, shape));
            }
            if fallback.is_none() {
                fallback = Some((tick, kind, id, device_slot, shape));
            }
        }
        fallback
    }

    /// Initializes the physical pool from the underlying engine's real [`ChunkFacts`]
    /// and [`ChunkTable`].
    pub fn init(
        &mut self,
        facts: &ChunkFacts,
        device_domain: MemoryDomain,
        initial_table: Option<ChunkTable>,
    ) {
        self.facts = facts.clone();
        self.device_domain = device_domain;
        self.shapes_by_id.clear();
        self.kv_shape = None;
        self.rs_buf_shape = None;
        self.win_buf_shape = None;
        self.record_shapes.clear();
        self.instance_shape = None;
        self.channel_shape = None;
        self.adapter_shape = None;

        for shape in &facts.shapes {
            let pieces = match shape.kind {
                SlotKind::Fixed { pieces } => pieces.max(1),
                SlotKind::List { .. } => 1,
            };
            let meta = ShapeMeta {
                id: shape.id,
                slots_per_chunk: shape.slots_per_chunk.max(1),
                slot_bytes: shape.slot_bytes,
                pieces,
            };
            self.shapes_by_id.insert(shape.id, meta);
            match (shape.role, shape.kind) {
                (SlotRole::State, SlotKind::List { window: None, .. }) => {
                    if self.kv_shape.is_none() {
                        self.kv_shape = Some(meta);
                    }
                }
                (SlotRole::RsBuffer, _) => self.rs_buf_shape = Some(meta),
                (SlotRole::WindowBuffer, _) => self.win_buf_shape = Some(meta),
                (SlotRole::Ring, SlotKind::Fixed { .. }) => self.record_shapes.push(meta),
                (SlotRole::State, SlotKind::Fixed { .. }) => self.record_shapes.push(meta),
                (SlotRole::Instance, _) => self.instance_shape = Some(meta),
                (SlotRole::Channel, _) => self.channel_shape = Some(meta),
                (SlotRole::Adapter, _) => self.adapter_shape = Some(meta),
                _ => {}
            }
        }

        self.table = initial_table.unwrap_or_else(|| ChunkTable::identity(facts.total_chunks));
        self.reserved_chunks.clear();
        for run in &facts.reserved {
            for c in run.first..run.first.saturating_add(run.chunks) {
                self.reserved_chunks.insert(c);
            }
        }
        // Chunk 0 is always the reserved null chunk.
        if facts.total_chunks > 0 {
            self.reserved_chunks.insert(0);
        }

        self.segment_chunks = facts.segment_chunks.max(1);
        self.committed_segments = facts.segments.committed;
        self.max_segments = facts.segments.max.max(facts.segments.committed);
        let held_chunks = if facts.chunk_bytes > 0 {
            u32::try_from(facts.held_bytes.div_ceil(facts.chunk_bytes)).unwrap_or(0)
        } else {
            0
        };
        self.budget_chunks = facts.total_chunks.saturating_sub(held_chunks);
        // Default to the widest stated rung (same starting point as `#1709` load).
        self.current_rung_idx = facts.act_chunks.len().saturating_sub(1);

        self.open_chunks.clear();
        self.free_logical.clear();
        for logical in 0..facts.total_chunks {
            if !self.reserved_chunks.contains(&logical) {
                self.free_logical.insert(logical);
            }
        }

        self.host_tier = TierPool::new(MemoryDomain::HostPinned, facts.host_chunks);
        self.disk_tier = TierPool::new(MemoryDomain::LocalDisk, facts.disk_chunks);
        self.pages.clear();
        self.droppable_lru.clear();
        self.preserve_lru.clear();
        self.records.clear();
        self.guest_channels.clear();
        self.guest_instances.clear();
        self.guest_pairs.clear();
        self.initialized = true;
    }

    /// Builds the logical-only [`ChunkFacts`] exposed to `runtime`.
    ///
    /// Presents a flat, `Growth::Fixed`, zero-tier, zero-guest-role logical pool matching
    /// the shard's state capacity so `runtime` skips `Pool::commit`/`release`/`evacuate`,
    /// `Tiers::copy`, and guest-role slot micromanagement while retaining exact `StepFacts`
    /// rungs (`act_chunks` with 0 runtime activation chunks).
    #[must_use]
    pub fn logical_chunk_facts(&self) -> ChunkFacts {
        if !self.initialized {
            return self.facts.clone();
        }
        let state_chunks = self.state_chunks_capacity().max(1);
        let total_chunks = state_chunks.saturating_add(1);
        let shapes = self
            .facts
            .shapes
            .iter()
            .filter(|shape| {
                !matches!(
                    shape.role,
                    SlotRole::Instance | SlotRole::Channel | SlotRole::Adapter
                )
            })
            .cloned()
            .collect();
        let act_chunks = self
            .facts
            .act_chunks
            .iter()
            .map(|&(tokens, _)| (tokens, 0u32))
            .collect();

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
            shapes,
            act_chunks,
            act_replay: self.facts.act_replay.clone(),
            rs_compact: self.facts.rs_compact,
            rs_scratch_per_fire: self.facts.rs_scratch_per_fire,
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

    #[must_use]
    pub fn max_fire_tokens(&self) -> u32 {
        self.facts
            .act_chunks
            .get(self.current_rung_idx)
            .map_or(u32::MAX, |&(tokens, _)| tokens)
    }

    /// Physical upper bound (exclusive) available for state chunks under the current
    /// activation rung and total pool size.
    fn state_phys_limit(&self) -> u32 {
        self.facts
            .total_chunks
            .saturating_sub(self.current_act_chunks())
            .min(self.budget_chunks.saturating_sub(self.current_act_chunks()))
    }

    /// Physical upper bound (exclusive) currently backed by committed segments
    /// and below the activation span.
    fn committed_phys_limit(&self) -> u32 {
        let seg_end = self.committed_segments.saturating_mul(self.segment_chunks);
        seg_end.min(self.state_phys_limit())
    }

    fn state_chunks_capacity(&self) -> u32 {
        self.state_phys_limit()
            .saturating_sub(self.reserved_chunks.len() as u32)
    }

    fn shape_for_kind(&self, kind: PageKind) -> Result<ShapeMeta> {
        let found = match kind {
            PageKind::Kv => self.kv_shape,
            PageKind::RsBuffer => self.rs_buf_shape,
            PageKind::WindowBuffer => self.win_buf_shape,
        };
        found.ok_or_else(|| Error::Invalid(format!("VmPool has no shape for PageKind::{kind:?}")))
    }

    /// Returns the number of logical KV pages currently `Pinned`.
    #[must_use]
    pub fn pinned_kv_pages(&self) -> u32 {
        self.pages
            .iter()
            .filter(|((k, _), s)| *k == PageKind::Kv && matches!(s, PageState::Pinned { .. }))
            .count() as u32
    }

    /// Returns the target KV page capacity under the current budget and activation rung.
    #[must_use]
    pub fn target_kv_capacity_pages(&self) -> u32 {
        let Some(kv) = self.kv_shape else {
            return 0;
        };
        u32::try_from(
            u64::from(self.state_chunks_capacity())
                .saturating_mul(u64::from(kv.slots_per_chunk)),
        )
        .unwrap_or(u32::MAX)
    }

    /// Builds a [`ShardEvent::CapacityChanged`] snapshot reflecting active-pin debt.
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

    /// Finds a free logical chunk whose current physical location is `< phys_limit`.
    fn take_free_logical_below(&mut self, phys_limit: u32) -> Option<u32> {
        let chosen = self
            .free_logical
            .iter()
            .copied()
            .find(|&logical| {
                self.table
                    .physical(logical)
                    .is_some_and(|phys| phys < phys_limit)
            })?;
        self.free_logical.remove(&chosen);
        Some(chosen)
    }

    /// Ensures committed segments cover at least one free physical chunk `< state_phys_limit()`,
    /// committing additional segments via `Pool::commit` if permitted by budget.
    fn try_commit_more_segments(&mut self, engine: &mut dyn Engine) -> Result<bool> {
        if self.facts.segments.growth == Growth::Fixed {
            return Ok(false);
        }
        let max_budget_segs = self
            .state_phys_limit()
            .div_ceil(self.segment_chunks)
            .min(self.max_segments);
        if self.committed_segments >= max_budget_segs {
            return Ok(false);
        }
        // `Pool::commit(n)` backs the first `n` segments (prefix count, not delta).
        let Some(pool) = engine.pool() else {
            return Ok(false);
        };
        let next = self.committed_segments + 1;
        pool.commit(next)?;
        self.committed_segments = next;
        Ok(true)
    }

    /// Allocates a single physical device slot for `meta`, growing segments or
    /// autonomously reclaiming `Unpinned` (`Droppable` then `Preserve`) entries if needed.
    fn alloc_device_slot(
        &mut self,
        engine: &mut dyn Engine,
        meta: ShapeMeta,
        events: &mut Vec<ShardEvent>,
    ) -> Result<u32> {
        let limit = self.committed_phys_limit();
        // Fast path 1: existing open chunk of the same shape below `limit`.
        for (&logical, chunk) in &mut self.open_chunks {
            if chunk.shape == meta.id
                && chunk.pinned_run.is_none()
                && self.table.physical(logical).is_some_and(|p| p < limit)
                && let Some(slot) = chunk.alloc_one(logical)
            {
                return Ok(slot);
            }
        }

        // Fast path 2: open a free logical chunk already backed by committed segments.
        if let Some(logical) = self.take_free_logical_below(limit) {
            let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
            let slot = chunk.alloc_one(logical).expect("fresh chunk has free slot");
            self.open_chunks.insert(logical, chunk);
            return Ok(slot);
        }

        // Path 3: commit another VMM segment up to budget ceiling.
        if self.try_commit_more_segments(engine)? {
            let new_limit = self.committed_phys_limit();
            if let Some(logical) = self.take_free_logical_below(new_limit) {
                let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
                let slot = chunk.alloc_one(logical).expect("fresh chunk has free slot");
                self.open_chunks.insert(logical, chunk);
                return Ok(slot);
            }
        }

        // Path 4: autonomously reclaim Unpinned(Droppable) then Unpinned(Preserve).
        if self.reclaim_one_slot_or_chunk(engine, meta.id, events)? {
            let limit = self.committed_phys_limit();
            for (&logical, chunk) in &mut self.open_chunks {
                if chunk.shape == meta.id
                    && chunk.pinned_run.is_none()
                    && self.table.physical(logical).is_some_and(|p| p < limit)
                    && let Some(slot) = chunk.alloc_one(logical)
                {
                    return Ok(slot);
                }
            }
            if let Some(logical) = self.take_free_logical_below(limit) {
                let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
                let slot = chunk.alloc_one(logical).expect("fresh chunk has free slot");
                self.open_chunks.insert(logical, chunk);
                return Ok(slot);
            }
        }

        Err(Error::Exhausted {
            resource: "kv_pages",
            wanted: 1,
            available: 0,
        })
    }

    fn free_device_slot(&mut self, meta: ShapeMeta, slot_ref: u32) {
        let logical = slot_ref / meta.slots_per_chunk.max(1);
        if let Some(chunk) = self.open_chunks.get_mut(&logical) {
            chunk.free_one(slot_ref);
            if chunk.is_empty() && chunk.pinned_run.is_none() {
                self.open_chunks.remove(&logical);
                self.free_logical.insert(logical);
            }
        }
    }

    /// Reclaims `Unpinned(Droppable)` pages/records first, then swaps `Unpinned(Preserve)`
    /// pages/records to `HostPinned`/`LocalDisk`, until `goal` is satisfied.
    fn reclaim_one_slot_or_chunk(
        &mut self,
        engine: &mut dyn Engine,
        wanted_shape: ShapeId,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let limit = self.committed_phys_limit();
        self.reclaim_until(engine, Some(wanted_shape), limit, false, events)
    }

    fn reclaim_until(
        &mut self,
        engine: &mut dyn Engine,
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
            } else if let Some(shape) = prefer_shape {
                this.has_slot_or_chunk_below(shape, limit)
            } else {
                false
            }
        };

        // Phase A: evict oldest Droppable pages (O(log N) via `droppable_lru`).
        while let Some((_, kind, id, device_slot, shape)) =
            self.next_eviction_page(UnpinMode::Droppable, prefer_shape, None)
        {
            self.remove_page_state(kind, id);
            self.free_device_slot(shape, device_slot);
            Self::push_evicted(events, kind, id);
            if satisfied(self) {
                return Ok(true);
            }
        }

        // Phase B: evict oldest Droppable records.
        while let Some((_, id)) = self
            .records
            .iter()
            .filter_map(|(&id, state)| match state {
                RecordState::UnpinnedResident {
                    mode: UnpinMode::Droppable,
                    tick,
                    ..
                } => Some((*tick, id)),
                _ => None,
            })
            .min_by_key(|&(tick, _)| tick)
        {
            if let Some(RecordState::UnpinnedResident { pieces, .. }) = self.records.remove(&id) {
                self.free_record_device_pieces(pieces);
            }
            if satisfied(self) {
                return Ok(true);
            }
        }

        // Phase C: swap oldest Preserve pages to HostPinned / LocalDisk.
        while let Some((tick, kind, id, device_slot, shape)) =
            self.next_eviction_page(UnpinMode::Preserve, prefer_shape, None)
        {
            if !self.swap_out_page(engine, kind, id, device_slot, shape, tick)? {
                break;
            }
            if satisfied(self) {
                return Ok(true);
            }
        }

        // Phase D: swap oldest Preserve records to HostPinned / LocalDisk.
        while let Some((_, id)) = self
            .records
            .iter()
            .filter_map(|(&id, state)| match state {
                RecordState::UnpinnedResident {
                    mode: UnpinMode::Preserve,
                    tick,
                    ..
                } => Some((*tick, id)),
                _ => None,
            })
            .min_by_key(|&(tick, _)| tick)
        {
            if !self.swap_out_record(engine, id)? {
                break;
            }
            if satisfied(self) {
                return Ok(true);
            }
        }

        Ok(satisfied(self))
    }

    fn has_slot_or_chunk_below(&self, shape: ShapeId, phys_limit: u32) -> bool {
        if self.open_chunks.iter().any(|(&logical, c)| {
            c.shape == shape
                && c.pinned_run.is_none()
                && !c.free_indices.is_empty()
                && self.table.physical(logical).is_some_and(|p| p < phys_limit)
        }) {
            return true;
        }
        self.free_logical
            .iter()
            .any(|&logical| self.table.physical(logical).is_some_and(|p| p < phys_limit))
    }

    fn push_evicted(events: &mut Vec<ShardEvent>, kind: PageKind, id: u32) {
        if let Some(ShardEvent::EvictedDroppable {
            kind: last_kind,
            pages,
        }) = events.last_mut()
            && *last_kind == kind
        {
            pages.push(id);
            return;
        }
        events.push(ShardEvent::EvictedDroppable {
            kind,
            pages: vec![id],
        });
    }

    fn swap_out_page(
        &mut self,
        engine: &mut dyn Engine,
        kind: PageKind,
        id: u32,
        device_slot: u32,
        shape: ShapeMeta,
        tick: u64,
    ) -> Result<bool> {
        let (dst_domain, tier_slot) =
            if let Some(slot) = self.host_tier.alloc_slot(shape.id, shape.slots_per_chunk) {
                (MemoryDomain::HostPinned, slot)
            } else if let Some(slot) = self.disk_tier.alloc_slot(shape.id, shape.slots_per_chunk) {
                (MemoryDomain::LocalDisk, slot)
            } else {
                return Ok(false);
            };

        let Some(tiers) = engine.tiers() else {
            self.free_tier_slot(dst_domain, shape.slots_per_chunk, tier_slot);
            return Ok(false);
        };
        let copy = SlotCopy {
            shape: shape.id,
            src: self.device_domain,
            dst: dst_domain,
            slots: vec![(device_slot, tier_slot)],
            runs: Vec::new(),
        };
        if let Err(err) = tiers.copy(&copy).and_then(|()| tiers.settle()) {
            self.free_tier_slot(dst_domain, shape.slots_per_chunk, tier_slot);
            return Err(err);
        }
        self.free_device_slot(shape, device_slot);
        self.set_page_state(
            kind,
            id,
            PageState::Swapped {
                domain: dst_domain,
                tier_slot,
                tick,
            },
        );
        Ok(true)
    }

    fn alloc_record_tier_pieces(
        &mut self,
        domain: MemoryDomain,
        pieces: &[(ShapeId, Vec<u32>)],
    ) -> Result<Option<RecordPieces>> {
        let mut dst_pieces: RecordPieces = Vec::with_capacity(pieces.len());
        let mut alloc_ok = true;
        for (shape_id, src_slots) in pieces {
            let meta = *self
                .shapes_by_id
                .get(shape_id)
                .ok_or_else(|| Error::Invalid(format!("unknown record shape {shape_id}")))?;
            let mut tier_slots = Vec::with_capacity(src_slots.len());
            for _ in src_slots {
                let allocated = match domain {
                    MemoryDomain::HostPinned => {
                        self.host_tier.alloc_slot(meta.id, meta.slots_per_chunk)
                    }
                    MemoryDomain::LocalDisk => {
                        self.disk_tier.alloc_slot(meta.id, meta.slots_per_chunk)
                    }
                    _ => None,
                };
                if let Some(s) = allocated {
                    tier_slots.push(s);
                } else {
                    alloc_ok = false;
                    break;
                }
            }
            dst_pieces.push((*shape_id, tier_slots));
            if !alloc_ok {
                break;
            }
        }
        if !alloc_ok {
            self.free_record_tier_pieces(domain, dst_pieces);
            return Ok(None);
        }
        Ok(Some(dst_pieces))
    }

    fn free_record_tier_pieces(&mut self, domain: MemoryDomain, pieces: Vec<(ShapeId, Vec<u32>)>) {
        for (sid, slots) in pieces {
            if let Some(&meta) = self.shapes_by_id.get(&sid) {
                for s in slots {
                    self.free_tier_slot(domain, meta.slots_per_chunk, s);
                }
            }
        }
    }

    fn swap_out_record(&mut self, engine: &mut dyn Engine, id: u32) -> Result<bool> {
        let (pieces, tick) = match self.records.get(&id) {
            Some(RecordState::UnpinnedResident {
                pieces,
                mode: UnpinMode::Preserve,
                tick,
            }) => (pieces.clone(), *tick),
            _ => return Ok(false),
        };
        if engine.tiers().is_none() {
            return Ok(false);
        }
        // Try HostPinned first; if HostPinned is full, fall back to LocalDisk.
        let mut chosen = None;
        for domain in [MemoryDomain::HostPinned, MemoryDomain::LocalDisk] {
            let avail = match domain {
                MemoryDomain::HostPinned => self.host_tier.available(),
                MemoryDomain::LocalDisk => self.disk_tier.available(),
                _ => false,
            };
            if avail && let Some(dst_pieces) = self.alloc_record_tier_pieces(domain, &pieces)? {
                chosen = Some((domain, dst_pieces));
                break;
            }
        }
        let Some((try_domain, dst_pieces)) = chosen else {
            return Ok(false);
        };

        let copy_res = (|| -> Result<()> {
            let tiers = engine.tiers().expect("checked above");
            for ((shape_id, src_slots), (_, tier_slots)) in pieces.iter().zip(&dst_pieces) {
                let copy = SlotCopy {
                    shape: *shape_id,
                    src: self.device_domain,
                    dst: try_domain,
                    slots: src_slots
                        .iter()
                        .copied()
                        .zip(tier_slots.iter().copied())
                        .collect(),
                    runs: Vec::new(),
                };
                tiers.copy(&copy)?;
            }
            tiers.settle()?;
            Ok(())
        })();
        if let Err(err) = copy_res {
            self.free_record_tier_pieces(try_domain, dst_pieces);
            return Err(err);
        }
        self.free_record_device_pieces(pieces);
        self.records.insert(
            id,
            RecordState::Swapped {
                domain: try_domain,
                pieces: dst_pieces,
                tick,
            },
        );
        Ok(true)
    }

    fn free_tier_slot(&mut self, domain: MemoryDomain, slots_per_chunk: u32, slot_ref: u32) {
        match domain {
            MemoryDomain::HostPinned => self.host_tier.free_slot(slots_per_chunk, slot_ref),
            MemoryDomain::LocalDisk => self.disk_tier.free_slot(slots_per_chunk, slot_ref),
            _ => {}
        }
    }

    // -------------------------------------------------------------------------
    // Logical VM 4-Verb Pages
    // -------------------------------------------------------------------------

    pub fn alloc_pages(
        &mut self,
        engine: &mut dyn Engine,
        kind: PageKind,
        pages: &[u32],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pages.is_empty() {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        let mut newly_allocated: Vec<(u32, u32)> = Vec::with_capacity(pages.len());

        for &logical_id in pages {
            if let Some(existing) = self.pages.get(&(kind, logical_id)).copied() {
                match existing {
                    PageState::Pinned { .. } => continue,
                    PageState::UnpinnedResident { device_slot, .. } => {
                        self.set_page_state(kind, logical_id, PageState::Pinned { device_slot });
                        continue;
                    }
                    PageState::Swapped { .. } => {
                        for (lid, slot) in newly_allocated {
                            self.remove_page_state(kind, lid);
                            self.free_device_slot(shape, slot);
                        }
                        return Err(Error::Invalid(format!(
                            "AllocPages({kind:?}, {logical_id}): page is currently swapped; use PinPages"
                        )));
                    }
                }
            }
            match self.alloc_device_slot(engine, shape, events) {
                Ok(device_slot) => {
                    self.set_page_state(kind, logical_id, PageState::Pinned { device_slot });
                    newly_allocated.push((logical_id, device_slot));
                }
                Err(err) => {
                    for (lid, slot) in newly_allocated {
                        self.remove_page_state(kind, lid);
                        self.free_device_slot(shape, slot);
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    pub fn unpin_pages(
        &mut self,
        engine: &mut dyn Engine,
        kind: PageKind,
        pages: &[u32],
        mode: UnpinMode,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pages.is_empty() {
            return Ok(());
        }
        let tick = self.next_tick();
        for &logical_id in pages {
            if let Some(state) = self.pages.get(&(kind, logical_id)).copied() {
                match state {
                    PageState::Pinned { device_slot }
                    | PageState::UnpinnedResident { device_slot, .. } => {
                        self.set_page_state(
                            kind,
                            logical_id,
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
                        self.remove_page_state(kind, logical_id);
                        self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
                    }
                    PageState::Swapped { .. } => {}
                }
            }
        }
        if self.committed_segments.saturating_mul(self.segment_chunks) > self.state_phys_limit() {
            self.reclaim_to_budget(engine, events)?;
        }
        Ok(())
    }

    pub fn pin_pages(
        &mut self,
        engine: &mut dyn Engine,
        kind: PageKind,
        pages: &[u32],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || pages.is_empty() {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;

        for &logical_id in pages {
            if !self.pages.contains_key(&(kind, logical_id)) {
                return Err(Error::Invalid(format!(
                    "PinPages({kind:?}, {logical_id}): page was evicted or never allocated"
                )));
            }
        }

        let mut flipped_resident: Vec<(u32, PageState)> = Vec::new();
        let mut swapped_to_restore: Vec<(u32, MemoryDomain, u32, u64)> = Vec::new();

        for &logical_id in pages {
            match *self.pages.get(&(kind, logical_id)).unwrap() {
                PageState::Pinned { .. } => {}
                prev @ PageState::UnpinnedResident { device_slot, .. } => {
                    self.set_page_state(kind, logical_id, PageState::Pinned { device_slot });
                    flipped_resident.push((logical_id, prev));
                }
                PageState::Swapped {
                    domain,
                    tier_slot,
                    tick,
                } => {
                    swapped_to_restore.push((logical_id, domain, tier_slot, tick));
                }
            }
        }

        if swapped_to_restore.is_empty() {
            return Ok(());
        }

        let mut allocated: Vec<(u32, MemoryDomain, u32, u64, u32)> =
            Vec::with_capacity(swapped_to_restore.len());
        for (logical_id, domain, tier_slot, tick) in swapped_to_restore {
            match self.alloc_device_slot(engine, shape, events) {
                Ok(device_slot) => {
                    allocated.push((logical_id, domain, tier_slot, tick, device_slot));
                }
                Err(err) => {
                    for (_, _, _, _, dev_slot) in allocated {
                        self.free_device_slot(shape, dev_slot);
                    }
                    for (lid, prev) in flipped_resident {
                        self.set_page_state(kind, lid, prev);
                    }
                    return Err(err);
                }
            }
        }

        let mut by_domain: BTreeMap<u8, (MemoryDomain, Vec<(u32, u32)>)> = BTreeMap::new();
        for &(_, domain, tier_slot, _, device_slot) in &allocated {
            let key = match domain {
                MemoryDomain::HostPinned => 0,
                MemoryDomain::LocalDisk => 1,
                _ => 2,
            };
            by_domain
                .entry(key)
                .or_insert_with(|| (domain, Vec::new()))
                .1
                .push((tier_slot, device_slot));
        }

        let copy_res = (|| -> Result<()> {
            let engine_kind = engine.kind();
            let tiers = engine
                .tiers()
                .ok_or_else(|| Error::unsupported(engine_kind, "copy_slots"))?;
            for (_, (src, pairs)) in by_domain {
                let copy = SlotCopy {
                    shape: shape.id,
                    src,
                    dst: self.device_domain,
                    slots: pairs,
                    runs: Vec::new(),
                };
                tiers.copy(&copy)?;
            }
            tiers.settle()?;
            Ok(())
        })();

        if let Err(err) = copy_res {
            for (_, _, _, _, dev_slot) in allocated {
                self.free_device_slot(shape, dev_slot);
            }
            for (lid, prev) in flipped_resident {
                self.set_page_state(kind, lid, prev);
            }
            return Err(err);
        }

        for (logical_id, domain, tier_slot, _, device_slot) in allocated {
            self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
            self.set_page_state(kind, logical_id, PageState::Pinned { device_slot });
        }
        Ok(())
    }

    pub fn free_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if !self.initialized || pages.is_empty() {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        for &logical_id in pages {
            if let Some(state) = self.remove_page_state(kind, logical_id) {
                match state {
                    PageState::Pinned { device_slot }
                    | PageState::UnpinnedResident { device_slot, .. } => {
                        self.free_device_slot(shape, device_slot);
                    }
                    PageState::Swapped {
                        domain, tier_slot, ..
                    } => {
                        self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
                    }
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Logical VM Records (`AllocRecord`, `ForkRecord`, `Unpin`/`Pin`/`Free`)
    // -------------------------------------------------------------------------

    fn alloc_record_pieces(
        &mut self,
        engine: &mut dyn Engine,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Vec<(ShapeId, Vec<u32>)>> {
        let shapes = self.record_shapes.clone();
        let mut out: Vec<(ShapeId, Vec<u32>)> = Vec::with_capacity(shapes.len());
        for meta in shapes {
            let mut slots = Vec::with_capacity(meta.pieces as usize);
            for _ in 0..meta.pieces {
                match self.alloc_device_slot(engine, meta, events) {
                    Ok(slot) => slots.push(slot),
                    Err(err) => {
                        for s in slots {
                            self.free_device_slot(meta, s);
                        }
                        for (sid, prev_slots) in out {
                            if let Some(&m) = self.shapes_by_id.get(&sid) {
                                for s in prev_slots {
                                    self.free_device_slot(m, s);
                                }
                            }
                        }
                        return Err(err);
                    }
                }
            }
            out.push((meta.id, slots));
        }
        Ok(out)
    }

    fn free_record_device_pieces(&mut self, pieces: Vec<(ShapeId, Vec<u32>)>) {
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
                    self.free_record_device_pieces(pieces);
                }
                RecordState::Swapped { domain, pieces, .. } => {
                    self.free_record_tier_pieces(domain, pieces);
                }
            }
        }
    }

    pub fn alloc_record(
        &mut self,
        engine: &mut dyn Engine,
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
                    "AllocRecord({id}): record is currently swapped; use PinRecords"
                )));
            }
            None => {}
        }
        let pieces = self.alloc_record_pieces(engine, events)?;
        self.records.insert(id, RecordState::Pinned { pieces });
        Ok(())
    }

    pub fn fork_record(
        &mut self,
        engine: &mut dyn Engine,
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
                    "ForkRecord({src} -> {dst}): source record does not exist"
                )));
            }
        };

        let dst_pieces = self.alloc_record_pieces(engine, events)?;
        let copy_res = (|| -> Result<()> {
            let engine_kind = engine.kind();
            let tiers = engine
                .tiers()
                .ok_or_else(|| Error::unsupported(engine_kind, "copy_slots"))?;
            for ((shape_id, s_slots), (_, d_slots)) in src_pieces.iter().zip(&dst_pieces) {
                let copy = SlotCopy {
                    shape: *shape_id,
                    src: src_domain,
                    dst: self.device_domain,
                    slots: s_slots.iter().copied().zip(d_slots.iter().copied()).collect(),
                    runs: Vec::new(),
                };
                tiers.copy(&copy)?;
            }
            if src_domain != self.device_domain {
                tiers.settle()?;
            }
            Ok(())
        })();

        if let Err(err) = copy_res {
            self.free_record_device_pieces(dst_pieces);
            return Err(err);
        }
        // Release any previous record occupying `dst` so slots never leak.
        self.drop_existing_record(dst);
        self.records
            .insert(dst, RecordState::Pinned { pieces: dst_pieces });
        Ok(())
    }

    pub fn unpin_records(
        &mut self,
        engine: &mut dyn Engine,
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
                        self.records.insert(
                            id,
                            RecordState::UnpinnedResident { pieces, mode, tick },
                        );
                    }
                    RecordState::Swapped {
                        domain,
                        pieces,
                        tick: prev_tick,
                    } => {
                        if mode == UnpinMode::Droppable {
                            self.free_record_tier_pieces(domain, pieces);
                        } else {
                            self.records.insert(
                                id,
                                RecordState::Swapped {
                                    domain,
                                    pieces,
                                    tick: prev_tick,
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
        engine: &mut dyn Engine,
        records: &[u32],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || records.is_empty() {
            return Ok(());
        }
        for &id in records {
            if !self.records.contains_key(&id) {
                return Err(Error::Invalid(format!(
                    "PinRecords({id}): record was evicted or never allocated"
                )));
            }
        }
        // Phase 1: flip resident records to Pinned (recording previous states for rollback)
        // and collect all swapped records before mutating any tier slots.
        let mut flipped_resident: Vec<(u32, RecordState)> = Vec::new();
        let mut swapped_to_restore: Vec<(u32, MemoryDomain, RecordPieces)> = Vec::new();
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
                    flipped_resident.push((id, prev));
                }
                RecordState::Swapped { domain, pieces, .. } => {
                    swapped_to_restore.push((id, domain, pieces));
                }
            }
        }
        if swapped_to_restore.is_empty() {
            return Ok(());
        }

        // Phase 2: allocate device pieces for ALL swapped records atomically.
        struct RestoredRecord {
            id: u32,
            domain: MemoryDomain,
            src_pieces: RecordPieces,
            dst_pieces: RecordPieces,
        }
        let mut allocated: Vec<RestoredRecord> = Vec::with_capacity(swapped_to_restore.len());
        for (id, domain, src_pieces) in swapped_to_restore {
            match self.alloc_record_pieces(engine, events) {
                Ok(dst_pieces) => allocated.push(RestoredRecord {
                    id,
                    domain,
                    src_pieces,
                    dst_pieces,
                }),
                Err(err) => {
                    for r in allocated {
                        self.free_record_device_pieces(r.dst_pieces);
                    }
                    for (rid, prev) in flipped_resident {
                        self.records.insert(rid, prev);
                    }
                    return Err(err);
                }
            }
        }

        // Phase 3: copy all restored records; rollback everything on failure.
        let copy_res = (|| -> Result<()> {
            let engine_kind = engine.kind();
            let tiers = engine
                .tiers()
                .ok_or_else(|| Error::unsupported(engine_kind, "copy_slots"))?;
            for r in &allocated {
                for ((shape_id, s_slots), (_, d_slots)) in r.src_pieces.iter().zip(&r.dst_pieces) {
                    let copy = SlotCopy {
                        shape: *shape_id,
                        src: r.domain,
                        dst: self.device_domain,
                        slots: s_slots.iter().copied().zip(d_slots.iter().copied()).collect(),
                        runs: Vec::new(),
                    };
                    tiers.copy(&copy)?;
                }
            }
            tiers.settle()?;
            Ok(())
        })();
        if let Err(err) = copy_res {
            for r in allocated {
                self.free_record_device_pieces(r.dst_pieces);
            }
            for (rid, prev) in flipped_resident {
                self.records.insert(rid, prev);
            }
            return Err(err);
        }

        for r in allocated {
            self.free_record_tier_pieces(r.domain, r.src_pieces);
            self.records.insert(
                r.id,
                RecordState::Pinned {
                    pieces: r.dst_pieces,
                },
            );
        }
        Ok(())
    }

    pub fn free_records(&mut self, records: &[u32]) -> Result<()> {
        if !self.initialized || records.is_empty() {
            return Ok(());
        }
        for &id in records {
            self.drop_existing_record(id);
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Autonomous Rung (`EnsureFireTokens`) & Budget (`UpdateBudget`)
    // -------------------------------------------------------------------------

    pub fn ensure_fire_tokens(
        &mut self,
        engine: &mut dyn Engine,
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
            .position(|&(tokens, _)| tokens >= min_tokens)
            .ok_or_else(|| {
                Error::Impossible(format!(
                    "EnsureFireTokens({min_tokens}) exceeds maximum stated rung {}",
                    self.facts
                        .act_chunks
                        .last()
                        .map_or(0, |&(tokens, _)| tokens)
                ))
            })?;

        let old_tokens = self.max_fire_tokens();
        let (target_tokens, target_act_chunks) = self.facts.act_chunks[target_idx];
        if target_idx <= self.current_rung_idx {
            return Ok(old_tokens);
        }

        let new_limit = self
            .facts
            .total_chunks
            .saturating_sub(target_act_chunks)
            .min(self.budget_chunks.saturating_sub(target_act_chunks));
        self.evacuate_above(engine, new_limit, events)?;

        if let Some(pool) = engine.pool() {
            pool.set_rung(old_tokens, target_tokens)?;
        }
        self.current_rung_idx = target_idx;
        events.push(self.capacity_event(0.0, None));
        Ok(target_tokens)
    }

    pub fn update_budget(
        &mut self,
        engine: &mut dyn Engine,
        device_bytes: Option<u64>,
        _yield_ratio: f32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized {
            return Ok(());
        }
        let chunk_bytes = self.facts.chunk_bytes.max(1);
        let max_chunks = self.facts.total_chunks;
        let min_floor = self.reserved_chunks.len() as u32
            + self.facts.act_chunks.first().map_or(0, |&(_, c)| c)
            + 1;
        self.budget_chunks = match device_bytes {
            Some(bytes) => {
                let requested = u32::try_from(bytes / chunk_bytes).unwrap_or(max_chunks);
                requested.clamp(min_floor.min(max_chunks), max_chunks)
            }
            None => {
                let held_chunks =
                    u32::try_from(self.facts.held_bytes.div_ceil(chunk_bytes)).unwrap_or(0);
                max_chunks.saturating_sub(held_chunks)
            }
        };

        // Step down rung if the current rung's activation + reserved chunks cannot fit budget,
        // and sync the underlying engine pool so activation spans stay consistent.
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
            if let Some(pool) = engine.pool() {
                pool.set_rung(old_tokens, new_tokens)?;
            }
            self.current_rung_idx = new_idx;
        }

        self.reclaim_to_budget(engine, events)?;
        events.push(self.capacity_event(0.0, None));
        Ok(())
    }

    /// Reclaims `Unpinned` (`Droppable` then `Preserve`) entries, evacuates live
    /// chunks above the new budget ceiling, and releases top segments back to the device.
    fn reclaim_to_budget(
        &mut self,
        engine: &mut dyn Engine,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        let target_limit = self.state_phys_limit();
        let target_state_chunks = self.state_chunks_capacity();

        // 1. Evict Droppable pages (prefer chunks >= target_limit, else oldest globally).
        while self.open_chunks.len() as u32 > target_state_chunks
            || self.has_open_chunk_at_or_above(target_limit)
        {
            let candidate = self
                .next_eviction_page(UnpinMode::Droppable, None, Some(target_limit))
                .or_else(|| self.next_eviction_page(UnpinMode::Droppable, None, None));
            let Some((_, kind, id, device_slot, shape)) = candidate else {
                break;
            };
            self.remove_page_state(kind, id);
            self.free_device_slot(shape, device_slot);
            Self::push_evicted(events, kind, id);
        }

        // 2. Swap Preserve pages if still over target.
        while self.open_chunks.len() as u32 > target_state_chunks
            || self.has_open_chunk_at_or_above(target_limit)
        {
            let candidate = self
                .next_eviction_page(UnpinMode::Preserve, None, Some(target_limit))
                .or_else(|| self.next_eviction_page(UnpinMode::Preserve, None, None));
            let Some((tick, kind, id, device_slot, shape)) = candidate else {
                break;
            };
            if !self.swap_out_page(engine, kind, id, device_slot, shape, tick)? {
                break;
            }
        }

        // 3. Evacuate any remaining live chunks >= target_limit down into < target_limit.
        if self.has_open_chunk_at_or_above(target_limit) {
            let _ = self.evacuate_above(engine, target_limit, events);
        }

        // 4. Release freed top segments above target_limit via `Pool::release`.
        if self.facts.segments.growth != Growth::Fixed {
            let target_segs = target_limit
                .div_ceil(self.segment_chunks)
                .max(1)
                .min(self.committed_segments);
            let mut releasable = 0u32;
            while self.committed_segments - releasable > target_segs {
                let seg_idx = self.committed_segments - releasable - 1;
                let seg_start = seg_idx * self.segment_chunks;
                let seg_end = seg_start + self.segment_chunks;
                let occupied = self.open_chunks.keys().any(|&logical| {
                    self.table
                        .physical(logical)
                        .is_some_and(|p| p >= seg_start && p < seg_end)
                }) || self
                    .reserved_chunks
                    .iter()
                    .any(|&logical| {
                        self.table
                            .physical(logical)
                            .is_some_and(|p| p >= seg_start && p < seg_end)
                    });
                if occupied {
                    break;
                }
                releasable += 1;
            }
            if releasable > 0 {
                let target = self.committed_segments.saturating_sub(releasable);
                if let Some(pool) = engine.pool()
                    && pool.release(target).is_ok()
                {
                    self.committed_segments = target;
                }
            }
        }
        Ok(())
    }

    fn has_open_chunk_at_or_above(&self, phys_limit: u32) -> bool {
        self.open_chunks.keys().any(|&logical| {
            self.table
                .physical(logical)
                .is_some_and(|p| p >= phys_limit)
        })
    }

    /// Evacuates every movable open chunk whose physical chunk is `>= new_limit` down
    /// into free physical chunks `< new_limit` via `Pool::evacuate`.
    ///
    /// Never splits multi-chunk contiguous `pinned_run` scratch allocations.
    fn evacuate_above(
        &mut self,
        engine: &mut dyn Engine,
        new_limit: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        while self.has_open_chunk_at_or_above(new_limit) {
            if let Some((_, kind, id, device_slot, shape)) =
                self.next_eviction_page(UnpinMode::Droppable, None, Some(new_limit))
            {
                self.remove_page_state(kind, id);
                self.free_device_slot(shape, device_slot);
                Self::push_evicted(events, kind, id);
                continue;
            }
            if let Some((tick, kind, id, device_slot, shape)) =
                self.next_eviction_page(UnpinMode::Preserve, None, Some(new_limit))
                && self.swap_out_page(engine, kind, id, device_slot, shape, tick)?
            {
                continue;
            }
            break;
        }

        let mut to_move = Vec::new();
        for (&logical, chunk) in &self.open_chunks {
            if self.table.physical(logical).is_some_and(|p| p >= new_limit) {
                if chunk.pinned_run.is_some() {
                    // Contiguous scratch runs cannot be split chunk-by-chunk across
                    // arbitrary non-contiguous physical destinations.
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
                .filter_map(|&logical| {
                    let phys = this.table.physical(logical)?;
                    (phys < new_limit && phys < committed_limit).then_some(phys)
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

        if free_dsts.len() < to_move.len() {
            return Err(Error::Exhausted {
                resource: "chunks",
                wanted: to_move.len() as u64,
                available: free_dsts.len() as u64,
            });
        }

        let moves: Vec<(u32, u32)> = to_move.into_iter().zip(free_dsts).collect();
        let evacuation = Evacuation { moves };
        let engine_kind = engine.kind();
        let pool = engine
            .pool()
            .ok_or_else(|| Error::unsupported(engine_kind, "evacuate"))?;
        pool.evacuate(&evacuation)?;
        self.table.apply(&evacuation)?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Autonomous Guest Roles (`Instance`, `Channel`, `Adapter`, `Scratch`, `Pair`)
    // -------------------------------------------------------------------------

    fn alloc_contiguous_slots(
        &mut self,
        engine: &mut dyn Engine,
        meta: ShapeMeta,
        count: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Vec<u32>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let limit = self.committed_phys_limit();
        for (&logical, chunk) in &mut self.open_chunks {
            if chunk.shape == meta.id
                && chunk.pinned_run.is_none()
                && self.table.physical(logical).is_some_and(|p| p < limit)
                && let Some(slots) = chunk.alloc_contiguous(logical, count)
            {
                return Ok(slots);
            }
        }
        // Open a fresh chunk for the contiguous run.
        let logical = if let Some(l) = self.take_free_logical_below(limit) {
            l
        } else if self.try_commit_more_segments(engine)?
            && let Some(l) = self.take_free_logical_below(self.committed_phys_limit())
        {
            l
        } else {
            self.reclaim_one_slot_or_chunk(engine, meta.id, events)?;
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
        self.open_chunks.insert(logical, chunk);
        Ok(slots)
    }

    fn alloc_footprint(
        &mut self,
        engine: &mut dyn Engine,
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
        engine: &mut dyn Engine,
        bytes: u64,
        run_chunks: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<ScratchPlace> {
        if bytes == 0 {
            return Ok(ScratchPlace::None);
        }
        let Some(meta) = self.instance_shape else {
            return Ok(ScratchPlace::None);
        };
        let chunk_capacity_bytes = meta.slot_bytes.saturating_mul(u64::from(meta.slots_per_chunk));
        if run_chunks <= 1 && bytes <= chunk_capacity_bytes && meta.slot_bytes > 0 {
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
        let piece_bytes = u64::from(run).saturating_mul(self.facts.chunk_bytes.max(1));
        let num_pieces = u32::try_from(bytes.div_ceil(piece_bytes)).unwrap_or(1);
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

    fn alloc_contiguous_chunk_run(
        &mut self,
        engine: &mut dyn Engine,
        meta: ShapeMeta,
        run: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<u32> {
        for _ in 0..4 {
            let limit = self.committed_phys_limit();
            // Find `run` adjacent physical chunks inside one segment that are all free.
            let mut found_phys = None;
            let mut p = 0u32;
            while p + run <= limit {
                let seg_a = p / self.segment_chunks;
                let seg_b = (p + run - 1) / self.segment_chunks;
                if seg_a != seg_b {
                    p = (seg_a + 1) * self.segment_chunks;
                    continue;
                }
                let all_free = (p..p + run).all(|phys| {
                    self.table
                        .logical(phys)
                        .is_some_and(|l| self.free_logical.contains(&l))
                });
                if all_free {
                    found_phys = Some(p);
                    break;
                }
                p += 1;
            }
            if let Some(start_phys) = found_phys {
                let first_logical = self.table.logical(start_phys).unwrap();
                for offset in 0..run {
                    let logical = self.table.logical(start_phys + offset).unwrap();
                    self.free_logical.remove(&logical);
                    let mut chunk = OpenChunk::new(meta.id, meta.slots_per_chunk);
                    chunk.free_indices.clear();
                    chunk.pinned_run = Some((first_logical, run));
                    self.open_chunks.insert(logical, chunk);
                }
                return Ok(first_logical);
            }
            if !self.try_commit_more_segments(engine)?
                && !self.reclaim_one_slot_or_chunk(engine, meta.id, events)?
            {
                break;
            }
        }
        Err(Error::Exhausted {
            resource: "chunks",
            wanted: u64::from(run),
            available: 0,
        })
    }

    fn free_scratch_place(&mut self, place: ScratchPlace) {
        let Some(meta) = self.instance_shape else {
            return;
        };
        match place {
            ScratchPlace::None => {}
            ScratchPlace::Run { first, slots } => {
                for offset in 0..slots {
                    self.free_device_slot(meta, first + offset);
                }
            }
            ScratchPlace::Chunks { run, pieces } => {
                for first in pieces {
                    if let Some(start_phys) = self.table.physical(first) {
                        for offset in 0..run {
                            if let Some(logical) = self.table.logical(start_phys + offset) {
                                self.open_chunks.remove(&logical);
                                self.free_logical.insert(logical);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Populates `registration.slots` autonomously whenever `engine.channels_ref().ring_facts(reg)`
    /// reports a device channel footprint and `registration.slots.is_empty()`.
    pub fn prepare_channel(
        &mut self,
        engine: &mut dyn Engine,
        reg: &mut ChannelRegistration,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Vec<u32>> {
        if !self.initialized || !reg.slots.is_empty() {
            return Ok(Vec::new());
        }
        let Some(meta) = self.channel_shape else {
            return Ok(Vec::new());
        };
        let Some(facts) = engine
            .channels_ref()
            .map_or(Ok(None), |ch| ch.ring_facts(reg))?
        else {
            return Ok(Vec::new());
        };
        let slots = self.alloc_footprint(engine, meta, facts.footprint, events)?;
        reg.slots = slots.clone();
        Ok(slots)
    }

    pub fn track_channel(&mut self, id: ChannelId, slots: Vec<u32>) {
        if !slots.is_empty() {
            self.guest_channels.insert(id, slots);
        }
    }

    pub fn release_channel(&mut self, id: ChannelId) {
        if let Some(slots) = self.guest_channels.remove(&id)
            && let Some(meta) = self.channel_shape
        {
            for s in slots {
                self.free_device_slot(meta, s);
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

    /// Populates guest-role slots on `binding` autonomously.
    pub fn prepare_instance(
        &mut self,
        engine: &mut dyn Engine,
        binding: &mut InstanceBinding,
        events: &mut Vec<ShardEvent>,
    ) -> Result<Option<OwnedGuestInstanceGuard>> {
        if !self.initialized {
            return Ok(None);
        }
        let Some(programs) = engine.programs_ref() else {
            return Ok(None);
        };
        let pfacts: ProgramFacts = programs.facts(binding.program)?;
        let gstate: GuestState =
            programs.guest_state(binding.program, &binding.extents, binding.geometry)?;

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
                    let covered = binding
                        .channels
                        .get(ring.channel as usize)
                        .is_some_and(|id| self.guest_channels.contains_key(id));
                    if covered {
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
                let slots = self.alloc_footprint(engine, meta, pfacts.adapter, events)?;
                binding.adapter_slots = slots.clone();
                owned.adapter_slots = slots;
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
        if let Some(owned) = self.guest_instances.remove(&id) {
            self.free_owned_guest_instance(owned);
        }
    }

    fn free_owned_guest_instance(&mut self, owned: OwnedGuestInstance) {
        if let Some(meta) = self.instance_shape {
            for s in owned.instance_slots {
                self.free_device_slot(meta, s);
            }
        }
        if let Some(meta) = self.channel_shape {
            for rs in owned.ring_slots {
                for s in rs.slots {
                    self.free_device_slot(meta, s);
                }
            }
        }
        if let Some(meta) = self.adapter_shape {
            for s in owned.adapter_slots {
                self.free_device_slot(meta, s);
            }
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

    // -------------------------------------------------------------------------
    // Logical -> Physical Step Translation on `Fire`
    // -------------------------------------------------------------------------

    /// Translates a single resident logical KV page ID (`Pinned` or `UnpinnedResident`)
    /// to its live physical device page ID for shard-side KV export/import.
    pub fn translate_kv_page(&self, logical: u32) -> Result<u32> {
        if !self.is_initialized() {
            return Ok(logical);
        }
        match self.pages.get(&(PageKind::Kv, logical)) {
            Some(PageState::Pinned { device_slot })
            | Some(PageState::UnpinnedResident { device_slot, .. }) => Ok(*device_slot),
            Some(PageState::Swapped { .. }) => Err(Error::Invalid(format!(
                "KV data-plane referenced swapped Kv page {logical}"
            ))),
            None => Err(Error::Invalid(format!(
                "KV data-plane referenced unallocated Kv page {logical}"
            ))),
        }
    }

    /// Translates logical page IDs (`tables`, `reserve`) and logical record IDs
    /// (`record`) in `step` to live physical device slot refs, verifying every
    /// referenced page/record is currently `Pinned`.
    pub fn translate_step(&self, step: &mut Step) -> Result<()> {
        if !self.is_initialized() {
            return Ok(());
        }
        let kv_id = self.kv_shape.map(|s| s.id);
        let rs_id = self.rs_buf_shape.map(|s| s.id);
        let win_id = self.win_buf_shape.map(|s| s.id);

        for lane in &mut step.lanes {
            for (shape_id, pages) in &mut lane.tables {
                let kind = if Some(*shape_id) == kv_id {
                    Some(PageKind::Kv)
                } else if Some(*shape_id) == rs_id {
                    Some(PageKind::RsBuffer)
                } else if Some(*shape_id) == win_id {
                    Some(PageKind::WindowBuffer)
                } else {
                    None
                };
                if let Some(kind) = kind {
                    for page_ref in pages.iter_mut() {
                        *page_ref = self.resolve_pinned_page(kind, *page_ref)?;
                    }
                }
            }
            if !lane.reserve.is_empty() && kv_id.is_some() {
                for page_ref in &mut lane.reserve {
                    *page_ref = self.resolve_pinned_page(PageKind::Kv, *page_ref)?;
                }
            }
            if let LaneRecord::Pieces(pieces) = &mut lane.record
                && !self.record_shapes.is_empty()
                && pieces.len() == 1
                && pieces[0].1.len() == 1
            {
                let [run_logical, cow_logical] = pieces[0].1[0];
                let run_pieces = self.resolve_pinned_record(run_logical).ok_or_else(|| {
                    Error::Invalid(format!(
                        "Fire referenced unpinned or unallocated record {run_logical}"
                    ))
                })?;
                let cow_pieces = self.resolve_pinned_record(cow_logical).ok_or_else(|| {
                    Error::Invalid(format!(
                        "Fire referenced unpinned or unallocated record {cow_logical}"
                    ))
                })?;
                let translated = run_pieces
                    .iter()
                    .zip(cow_pieces.iter())
                    .map(|((sid, r_slots), (_, c_slots))| {
                        (
                            *sid,
                            r_slots
                                .iter()
                                .copied()
                                .zip(c_slots.iter().copied())
                                .map(|(r, c)| [r, c])
                                .collect(),
                        )
                    })
                    .collect();
                *pieces = translated;
            }
        }
        Ok(())
    }

    fn resolve_pinned_page(&self, kind: PageKind, logical_id: u32) -> Result<u32> {
        match self.pages.get(&(kind, logical_id)) {
            Some(PageState::Pinned { device_slot }) => Ok(*device_slot),
            Some(PageState::UnpinnedResident { .. }) => Err(Error::Invalid(format!(
                "Fire referenced unpinned {kind:?} page {logical_id}"
            ))),
            Some(PageState::Swapped { .. }) => Err(Error::Invalid(format!(
                "Fire referenced swapped {kind:?} page {logical_id}"
            ))),
            None => Err(Error::Invalid(format!(
                "Fire referenced unallocated {kind:?} page {logical_id}"
            ))),
        }
    }

    fn resolve_pinned_record(&self, logical_id: u32) -> Option<&[(ShapeId, Vec<u32>)]> {
        match self.records.get(&logical_id) {
            Some(RecordState::Pinned { pieces }) => Some(pieces.as_slice()),
            _ => None,
        }
    }
}

/// Guard holding provisionally allocated guest-role slots during `BindInstance`.
pub struct OwnedGuestInstanceGuard {
    owned: OwnedGuestInstance,
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::chunk::{ChunkFacts, Growth, SegmentFacts, SlotKind, SlotRole, SlotShape};
    use engine::fire::{FrameSubmission, FrameTicket, Lane};
    use engine::load::{LoadRequest, Loaded};
    use engine::program::ReadoutFacts;
    use engine::transfer::{DeviceReach, KvCopy, StateCopy};
    use engine::{Pool, Tiers};

    fn test_device_domain() -> MemoryDomain {
        MemoryDomain::Device {
            ordinal: 0,
            reach: DeviceReach::Private,
        }
    }

    struct MockPoolEngine {
        table: ChunkTable,
        fail_copy: bool,
        copies: Vec<(MemoryDomain, MemoryDomain)>,
        rungs: Vec<(u32, u32)>,
    }

    impl MockPoolEngine {
        fn new(total_chunks: u32) -> Self {
            Self {
                table: ChunkTable::identity(total_chunks),
                fail_copy: false,
                copies: Vec::new(),
                rungs: Vec::new(),
            }
        }
    }

    impl Engine for MockPoolEngine {
        fn kind(&self) -> &'static str {
            "mock"
        }
        fn committed_covers(&self) -> &'static [&'static str] {
            &[]
        }
        fn skips_measuring(&self) -> bool {
            true
        }
        fn measured_at_load(&self) -> Vec<String> {
            Vec::new()
        }
        fn load(&mut self, _req: LoadRequest) -> Result<Loaded> {
            Err(Error::unsupported("mock", "load"))
        }
        fn readout_facts(&self) -> Result<ReadoutFacts> {
            Ok(ReadoutFacts::default())
        }
        fn submit(&mut self, _frame: &FrameSubmission) -> Result<FrameTicket> {
            Err(Error::unsupported("mock", "submit"))
        }
        fn settle_frame(&mut self, _ticket: &mut FrameTicket) -> Result<()> {
            Ok(())
        }
        fn pool(&mut self) -> Option<&mut dyn Pool> {
            Some(self)
        }
        fn tiers(&mut self) -> Option<&mut dyn Tiers> {
            Some(self)
        }
    }

    impl Pool for MockPoolEngine {
        fn commit(&mut self, _segments: u32) -> Result<()> {
            Ok(())
        }
        fn release(&mut self, _segments: u32) -> Result<()> {
            Ok(())
        }
        fn set_rung(&mut self, from: u32, to: u32) -> Result<()> {
            self.rungs.push((from, to));
            Ok(())
        }
        fn evacuate(&mut self, evacuation: &Evacuation) -> Result<()> {
            self.table.apply(evacuation)?;
            Ok(())
        }
        fn chunk_table(&self) -> Result<ChunkTable> {
            Ok(self.table.clone())
        }
    }

    impl Tiers for MockPoolEngine {
        fn copy(&mut self, copy: &SlotCopy) -> Result<()> {
            if self.fail_copy {
                return Err(Error::Device("injected tier copy failure".into()));
            }
            self.copies.push((copy.src, copy.dst));
            Ok(())
        }
        fn copy_landing(&mut self, copy: &SlotCopy, _token: u64) -> Result<bool> {
            self.copy(copy)?;
            Ok(true)
        }
        fn settle(&mut self) -> Result<()> {
            Ok(())
        }
        fn read(&mut self, _slots: &[(ShapeId, Vec<u32>)]) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }
        fn write(&mut self, _slots: &[(ShapeId, Vec<u32>)], _bytes: &[u8]) -> Result<()> {
            Ok(())
        }
        fn copy_kv(&mut self, _copy: &KvCopy) -> Result<()> {
            Ok(())
        }
        fn copy_state(&mut self, _copy: &StateCopy) -> Result<()> {
            Ok(())
        }
    }

    fn sample_facts(
        total_chunks: u32,
        host_chunks: u32,
        disk_chunks: u32,
        with_record: bool,
    ) -> ChunkFacts {
        let mut shapes = vec![
            SlotShape {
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
            },
            SlotShape {
                id: ShapeId(1),
                kind: SlotKind::Fixed { pieces: 1 },
                slot_bytes: 1024,
                slots_per_chunk: 2,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::Instance,
            },
        ];
        if with_record {
            shapes.push(SlotShape {
                id: ShapeId(2),
                kind: SlotKind::Fixed { pieces: 2 },
                slot_bytes: 1024,
                slots_per_chunk: 2,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::State,
            });
        }
        ChunkFacts {
            chunk_bytes: 2048,
            total_chunks,
            segment_chunks: total_chunks,
            segments: SegmentFacts {
                committed: 1,
                max: 1,
                growth: Growth::Fixed,
            },
            shapes,
            act_chunks: vec![(64, 0)],
            host_chunks,
            disk_chunks,
            ..ChunkFacts::default()
        }
    }

    #[test]
    fn evacuate_above_refuses_splitting_pinned_contiguous_run() {
        let mut pool = VmPool::new();
        let facts = sample_facts(4, 0, 0, false);
        let mut eng = MockPoolEngine::new(4);
        pool.init(&facts, test_device_domain(), Some(eng.table.clone()));

        let mut events = Vec::new();
        let meta = pool.instance_shape.unwrap();
        let first = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut events)
            .expect("alloc 2-chunk contiguous run");
        // Chunk 0 is Reserved::Null, so contiguous run occupies physical chunks 1..3;
        // evacuating above 2 would split it.
        assert_eq!(first, 1);
        let err = pool
            .evacuate_above(&mut eng, 2, &mut events)
            .expect_err("must refuse splitting multi-chunk pinned_run");
        assert!(matches!(
            err,
            Error::Exhausted {
                resource: "contiguous_chunks",
                ..
            }
        ));
    }

    #[test]
    fn pin_records_rolls_back_resident_and_allocated_slots_on_failure() {
        let mut pool = VmPool::new();
        // Chunk 0 is Null; 2 usable device chunks (each holds 1 record of 2 slots), 2 host chunks.
        let facts = sample_facts(3, 2, 0, true);
        let mut eng = MockPoolEngine::new(3);
        pool.init(&facts, test_device_domain(), Some(eng.table.clone()));
        let mut events = Vec::new();

        pool.alloc_record(&mut eng, 1, &mut events).unwrap();
        pool.alloc_record(&mut eng, 2, &mut events).unwrap();
        // Unpin record 1 (Preserve) and swap it out by allocating record 3, then free record 3
        // so 1 free chunk remains; unpin record 2 as resident.
        pool.unpin_records(&mut eng, &[1], UnpinMode::Preserve, &mut events)
            .unwrap();
        pool.alloc_record(&mut eng, 3, &mut events).unwrap();
        assert!(matches!(
            pool.records.get(&1),
            Some(RecordState::Swapped { .. })
        ));
        pool.free_records(&[3]).unwrap();
        pool.unpin_records(&mut eng, &[2], UnpinMode::Preserve, &mut events)
            .unwrap();
        assert!(matches!(
            pool.records.get(&2),
            Some(RecordState::UnpinnedResident { .. })
        ));

        let free_before = pool.free_logical.len();
        eng.fail_copy = true;
        assert!(pool.pin_records(&mut eng, &[2, 1], &mut events).is_err());

        // Record 2 MUST be rolled back to UnpinnedResident and record 1 still Swapped,
        // with zero leaked chunks.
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
        let mut pool = VmPool::new();
        // Chunk 0 is Null; 1 usable device chunk (1 record), 1 host chunk, 1 disk chunk.
        let facts = sample_facts(2, 1, 1, true);
        let mut eng = MockPoolEngine::new(2);
        pool.init(&facts, test_device_domain(), Some(eng.table.clone()));
        let mut events = Vec::new();

        pool.alloc_record(&mut eng, 1, &mut events).unwrap();
        pool.unpin_records(&mut eng, &[1], UnpinMode::Preserve, &mut events)
            .unwrap();
        // Record 2 forces record 1 into HostPinned.
        pool.alloc_record(&mut eng, 2, &mut events).unwrap();
        assert!(matches!(
            pool.records.get(&1),
            Some(RecordState::Swapped {
                domain: MemoryDomain::HostPinned,
                ..
            })
        ));
        pool.unpin_records(&mut eng, &[2], UnpinMode::Preserve, &mut events)
            .unwrap();
        // Record 3 forces record 2 to spill past full HostPinned into LocalDisk.
        pool.alloc_record(&mut eng, 3, &mut events).unwrap();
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
        let mut pool = VmPool::new();
        // Chunk 0 is Null; 1 usable device chunk = 2 KV slots.
        let facts = sample_facts(2, 0, 0, false);
        let mut eng = MockPoolEngine::new(2);
        pool.init(&facts, test_device_domain(), Some(eng.table.clone()));
        let mut events = Vec::new();

        pool.alloc_pages(&mut eng, PageKind::Kv, &[10, 20], &mut events)
            .unwrap();
        // Unpin 20 first (older tick), then 10 (newer tick).
        pool.unpin_pages(&mut eng, PageKind::Kv, &[20], UnpinMode::Droppable, &mut events)
            .unwrap();
        pool.unpin_pages(&mut eng, PageKind::Kv, &[10], UnpinMode::Droppable, &mut events)
            .unwrap();

        events.clear();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[30], &mut events)
            .unwrap();
        // Page 20 (oldest) MUST be evicted, while page 10 stays resident.
        assert!(!pool.pages.contains_key(&(PageKind::Kv, 20)));
        assert!(pool.pages.contains_key(&(PageKind::Kv, 10)));
        assert!(events.iter().any(|e| matches!(
            e,
            ShardEvent::EvictedDroppable {
                kind: PageKind::Kv,
                pages
            } if pages == &[20]
        )));
    }

    #[test]
    fn translate_step_errors_on_unknown_or_unpinned_record() {
        let mut pool = VmPool::new();
        let facts = sample_facts(2, 0, 0, true);
        let mut eng = MockPoolEngine::new(2);
        pool.init(&facts, test_device_domain(), Some(eng.table.clone()));
        let mut events = Vec::new();

        pool.alloc_record(&mut eng, 5, &mut events).unwrap();
        let mut step = Step {
            lanes: vec![Lane {
                record: LaneRecord::Pieces(vec![(ShapeId(2), vec![[5, 99]])]),
                ..Lane::default()
            }],
            ..Step::default()
        };
        let err = pool
            .translate_step(&mut step)
            .expect_err("must error on unknown logical record 99");
        assert!(err.to_string().contains("99"));
    }
}
