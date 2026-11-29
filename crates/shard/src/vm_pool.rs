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
    yield_ratio: f32,
    current_rung_idx: usize,
    open_chunks: BTreeMap<u32, OpenChunk>,
    /// Free logical chunks currently mapped to physical chunks `< total_chunks`.
    free_logical: BTreeSet<u32>,

    // Off-device tiers.
    host_tier: TierPool,
    disk_tier: TierPool,

    // Logical VM page & record tables.
    tick: u64,
    pages: HashMap<(PageKind, u32), PageState>,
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
            yield_ratio: 0.0,
            current_rung_idx: 0,
            open_chunks: BTreeMap::new(),
            free_logical: BTreeSet::new(),
            host_tier: TierPool::default(),
            disk_tier: TierPool::default(),
            tick: 1,
            pages: HashMap::new(),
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

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.initialized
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
    /// pages/records to `HostPinned`/`LocalDisk`, until at least one slot of `wanted_shape`
    /// OR one whole free chunk is available.
    fn reclaim_one_slot_or_chunk(
        &mut self,
        engine: &mut dyn Engine,
        wanted_shape: ShapeId,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let limit = self.committed_phys_limit();
        // Phase A: evict oldest Droppable pages (preferring `wanted_shape`, else any).
        loop {
            let candidate = self
                .pages
                .iter()
                .filter_map(|(&(kind, id), state)| match *state {
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: UnpinMode::Droppable,
                        tick,
                    } => {
                        let shape = self.shape_for_kind(kind).ok()?;
                        let same_shape = shape.id == wanted_shape;
                        Some((!same_shape, tick, kind, id, device_slot, shape))
                    }
                    _ => None,
                })
                .min_by_key(|&(diff_shape, tick, _, _, _, _)| (diff_shape, tick));

            let Some((_, _, kind, id, device_slot, shape)) = candidate else {
                break;
            };
            self.pages.remove(&(kind, id));
            self.free_device_slot(shape, device_slot);
            Self::push_evicted(events, kind, id);

            if self.has_slot_or_chunk_below(wanted_shape, limit) {
                return Ok(true);
            }
        }

        // Phase B: evict oldest Droppable records.
        loop {
            let candidate = self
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
                .min_by_key(|&(tick, _)| tick);
            let Some((_, id)) = candidate else {
                break;
            };
            if let Some(RecordState::UnpinnedResident { pieces, .. }) = self.records.remove(&id) {
                for (shape_id, slots) in pieces {
                    if let Some(&meta) = self.shapes_by_id.get(&shape_id) {
                        for s in slots {
                            self.free_device_slot(meta, s);
                        }
                    }
                }
            }
            if self.has_slot_or_chunk_below(wanted_shape, limit) {
                return Ok(true);
            }
        }

        // Phase C: swap oldest Preserve pages to HostPinned / LocalDisk.
        loop {
            let candidate = self
                .pages
                .iter()
                .filter_map(|(&(kind, id), state)| match *state {
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: UnpinMode::Preserve,
                        tick,
                    } => {
                        let shape = self.shape_for_kind(kind).ok()?;
                        let same_shape = shape.id == wanted_shape;
                        Some((!same_shape, tick, kind, id, device_slot, shape))
                    }
                    _ => None,
                })
                .min_by_key(|&(diff_shape, tick, _, _, _, _)| (diff_shape, tick));

            let Some((_, tick, kind, id, device_slot, shape)) = candidate else {
                break;
            };
            if !self.swap_out_page(engine, kind, id, device_slot, shape, tick)? {
                break;
            }
            if self.has_slot_or_chunk_below(wanted_shape, limit) {
                return Ok(true);
            }
        }

        // Phase D: swap oldest Preserve records to HostPinned / LocalDisk.
        loop {
            let candidate = self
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
                .min_by_key(|&(tick, _)| tick);

            let Some((_, id)) = candidate else {
                break;
            };
            if !self.swap_out_record(engine, id)? {
                break;
            }
            if self.has_slot_or_chunk_below(wanted_shape, limit) {
                return Ok(true);
            }
        }

        Ok(self.has_slot_or_chunk_below(wanted_shape, limit))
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
        self.pages.insert(
            (kind, id),
            PageState::Swapped {
                domain: dst_domain,
                tier_slot,
                tick,
            },
        );
        Ok(true)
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
        let Some(tiers) = engine.tiers() else {
            return Ok(false);
        };
        // Try HostPinned first, then LocalDisk.
        let try_domain = if self.host_tier.available() {
            MemoryDomain::HostPinned
        } else if self.disk_tier.available() {
            MemoryDomain::LocalDisk
        } else {
            return Ok(false);
        };

        let mut dst_pieces: Vec<(ShapeId, Vec<u32>)> = Vec::with_capacity(pieces.len());
        let mut alloc_ok = true;
        for (shape_id, src_slots) in &pieces {
            let meta = *self
                .shapes_by_id
                .get(shape_id)
                .ok_or_else(|| Error::Invalid(format!("unknown record shape {shape_id}")))?;
            let mut tier_slots = Vec::with_capacity(src_slots.len());
            for _ in src_slots {
                let allocated = match try_domain {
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
            for (shape_id, slots) in dst_pieces {
                if let Some(&meta) = self.shapes_by_id.get(&shape_id) {
                    for s in slots {
                        self.free_tier_slot(try_domain, meta.slots_per_chunk, s);
                    }
                }
            }
            return Ok(false);
        }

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
            if let Err(err) = tiers.copy(&copy) {
                for (sid, slots) in dst_pieces {
                    if let Some(&meta) = self.shapes_by_id.get(&sid) {
                        for s in slots {
                            self.free_tier_slot(try_domain, meta.slots_per_chunk, s);
                        }
                    }
                }
                return Err(err);
            }
        }
        tiers.settle()?;
        for (shape_id, src_slots) in pieces {
            if let Some(&meta) = self.shapes_by_id.get(&shape_id) {
                for s in src_slots {
                    self.free_device_slot(meta, s);
                }
            }
        }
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
            if let Some(existing) = self.pages.get(&(kind, logical_id)) {
                match *existing {
                    PageState::Pinned { .. } => continue,
                    PageState::UnpinnedResident { device_slot, .. } => {
                        self.pages
                            .insert((kind, logical_id), PageState::Pinned { device_slot });
                        continue;
                    }
                    PageState::Swapped { .. } => {
                        // Rollback any newly allocated pages before failing.
                        for (lid, slot) in newly_allocated {
                            self.pages.remove(&(kind, lid));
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
                    self.pages
                        .insert((kind, logical_id), PageState::Pinned { device_slot });
                    newly_allocated.push((logical_id, device_slot));
                }
                Err(err) => {
                    for (lid, slot) in newly_allocated {
                        self.pages.remove(&(kind, lid));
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
            if let Some(state) = self.pages.get_mut(&(kind, logical_id)) {
                match *state {
                    PageState::Pinned { device_slot } => {
                        *state = PageState::UnpinnedResident {
                            device_slot,
                            mode,
                            tick,
                        };
                    }
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: cur_mode,
                        ..
                    } => {
                        // Downgrading Preserve -> Droppable is permitted; upgrading stays Preserve.
                        let next_mode = if cur_mode == UnpinMode::Droppable
                            || mode == UnpinMode::Droppable
                        {
                            mode
                        } else {
                            UnpinMode::Preserve
                        };
                        *state = PageState::UnpinnedResident {
                            device_slot,
                            mode: next_mode,
                            tick,
                        };
                    }
                    PageState::Swapped {
                        domain, tier_slot, ..
                    } if mode == UnpinMode::Droppable => {
                        let shape = self.shape_for_kind(kind)?;
                        self.pages.remove(&(kind, logical_id));
                        self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
                    }
                    PageState::Swapped { .. } => {}
                }
            }
        }
        // If we currently have segment overhang past budget, pay it down now.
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

        // Phase 1: validate every requested logical page exists (none evicted).
        for &logical_id in pages {
            if !self.pages.contains_key(&(kind, logical_id)) {
                return Err(Error::Invalid(format!(
                    "PinPages({kind:?}, {logical_id}): page was evicted or never allocated"
                )));
            }
        }

        // Phase 2: pin resident pages first (zero copy), recording prior states for atomic rollback.
        let mut flipped_resident: Vec<(u32, PageState)> = Vec::new();
        let mut swapped_to_restore: Vec<(u32, MemoryDomain, u32, u64)> = Vec::new();

        for &logical_id in pages {
            match *self.pages.get(&(kind, logical_id)).unwrap() {
                PageState::Pinned { .. } => {}
                prev @ PageState::UnpinnedResident { device_slot, .. } => {
                    self.pages
                        .insert((kind, logical_id), PageState::Pinned { device_slot });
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

        // Phase 3: allocate device slots for all swapped pages; rollback cleanly on failure.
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
                        self.pages.insert((kind, lid), prev);
                    }
                    return Err(err);
                }
            }
        }

        // Phase 4: batch-copy restored pages by source domain via `Tiers::copy`.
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
                self.pages.insert((kind, lid), prev);
            }
            return Err(err);
        }

        for (logical_id, domain, tier_slot, _, device_slot) in allocated {
            self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
            self.pages
                .insert((kind, logical_id), PageState::Pinned { device_slot });
        }
        Ok(())
    }

    pub fn free_pages(&mut self, kind: PageKind, pages: &[u32]) -> Result<()> {
        if !self.initialized || pages.is_empty() {
            return Ok(());
        }
        let shape = self.shape_for_kind(kind)?;
        for &logical_id in pages {
            if let Some(state) = self.pages.remove(&(kind, logical_id)) {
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

    pub fn alloc_record(
        &mut self,
        engine: &mut dyn Engine,
        id: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized || self.record_shapes.is_empty() {
            return Ok(());
        }
        if matches!(self.records.get(&id), Some(RecordState::Pinned { .. })) {
            return Ok(());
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
                            for (sid, slots) in pieces {
                                if let Some(&meta) = self.shapes_by_id.get(&sid) {
                                    for s in slots {
                                        self.free_tier_slot(domain, meta.slots_per_chunk, s);
                                    }
                                }
                            }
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
        for &id in records {
            let entry = self.records.get(&id).cloned().unwrap();
            match entry {
                RecordState::Pinned { .. } => {}
                RecordState::UnpinnedResident { pieces, .. } => {
                    self.records.insert(id, RecordState::Pinned { pieces });
                }
                RecordState::Swapped {
                    domain,
                    pieces: src_pieces,
                    ..
                } => {
                    let dst_pieces = self.alloc_record_pieces(engine, events)?;
                    let copy_res = (|| -> Result<()> {
                        let engine_kind = engine.kind();
                        let tiers = engine
                            .tiers()
                            .ok_or_else(|| Error::unsupported(engine_kind, "copy_slots"))?;
                        for ((shape_id, s_slots), (_, d_slots)) in
                            src_pieces.iter().zip(&dst_pieces)
                        {
                            let copy = SlotCopy {
                                shape: *shape_id,
                                src: domain,
                                dst: self.device_domain,
                                slots: s_slots
                                    .iter()
                                    .copied()
                                    .zip(d_slots.iter().copied())
                                    .collect(),
                                runs: Vec::new(),
                            };
                            tiers.copy(&copy)?;
                        }
                        tiers.settle()?;
                        Ok(())
                    })();
                    if let Err(err) = copy_res {
                        self.free_record_device_pieces(dst_pieces);
                        return Err(err);
                    }
                    for (sid, slots) in src_pieces {
                        if let Some(&meta) = self.shapes_by_id.get(&sid) {
                            for s in slots {
                                self.free_tier_slot(domain, meta.slots_per_chunk, s);
                            }
                        }
                    }
                    self.records
                        .insert(id, RecordState::Pinned { pieces: dst_pieces });
                }
            }
        }
        Ok(())
    }

    pub fn free_records(&mut self, records: &[u32]) -> Result<()> {
        if !self.initialized || records.is_empty() {
            return Ok(());
        }
        for &id in records {
            if let Some(entry) = self.records.remove(&id) {
                match entry {
                    RecordState::Pinned { pieces }
                    | RecordState::UnpinnedResident { pieces, .. } => {
                        self.free_record_device_pieces(pieces);
                    }
                    RecordState::Swapped { domain, pieces, .. } => {
                        for (sid, slots) in pieces {
                            if let Some(&meta) = self.shapes_by_id.get(&sid) {
                                for s in slots {
                                    self.free_tier_slot(domain, meta.slots_per_chunk, s);
                                }
                            }
                        }
                    }
                }
            }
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
        // Evacuate any live state chunks occupying `[new_limit .. total_chunks)`.
        self.evacuate_above(engine, new_limit, events)?;

        if let Some(pool) = engine.pool() {
            let _ = pool.set_rung(old_tokens, target_tokens);
        }
        self.current_rung_idx = target_idx;
        events.push(self.capacity_event(0.0, None));
        Ok(target_tokens)
    }

    pub fn update_budget(
        &mut self,
        engine: &mut dyn Engine,
        device_bytes: Option<u64>,
        yield_ratio: f32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.initialized {
            return Ok(());
        }
        self.yield_ratio = yield_ratio.clamp(0.0, 1.0);
        let chunk_bytes = self.facts.chunk_bytes.max(1);
        let max_chunks = self.facts.total_chunks;
        let min_floor = self
            .reserved_chunks
            .len() as u32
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

        // Step down rung if the current rung's activation + reserved chunks cannot fit budget.
        while self.current_rung_idx > 0
            && self.reserved_chunks.len() as u32 + self.current_act_chunks() + 1
                > self.budget_chunks
        {
            self.current_rung_idx -= 1;
        }

        self.reclaim_to_budget(engine, events)?;
        events.push(self.capacity_event(0.0, None));
        Ok(())
    }

    /// Reclaims `Unpinned` (`Droppable` then `Preserve`) entries, evacuates live
    /// chunks above the new budget ceiling, and releases top segments back to CUDA.
    fn reclaim_to_budget(
        &mut self,
        engine: &mut dyn Engine,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        let target_limit = self.state_phys_limit();
        let target_state_chunks = self.state_chunks_capacity();

        // 1. Evict Droppable pages while live state chunks exceed target or any live chunk sits >= target_limit.
        while self.open_chunks.len() as u32 > target_state_chunks
            || self.has_open_chunk_at_or_above(target_limit)
        {
            let candidate = self
                .pages
                .iter()
                .filter_map(|(&(kind, id), state)| match *state {
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: UnpinMode::Droppable,
                        tick,
                    } => {
                        let shape = self.shape_for_kind(kind).ok()?;
                        let logical = device_slot / shape.slots_per_chunk.max(1);
                        let high = self
                            .table
                            .physical(logical)
                            .is_some_and(|p| p >= target_limit);
                        Some((!high, tick, kind, id, device_slot, shape))
                    }
                    _ => None,
                })
                .min_by_key(|&(not_high, tick, _, _, _, _)| (not_high, tick));

            let Some((_, _, kind, id, device_slot, shape)) = candidate else {
                break;
            };
            self.pages.remove(&(kind, id));
            self.free_device_slot(shape, device_slot);
            Self::push_evicted(events, kind, id);
        }

        // 2. Swap Preserve pages to HostPinned / LocalDisk if still over target.
        while self.open_chunks.len() as u32 > target_state_chunks
            || self.has_open_chunk_at_or_above(target_limit)
        {
            let candidate = self
                .pages
                .iter()
                .filter_map(|(&(kind, id), state)| match *state {
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: UnpinMode::Preserve,
                        tick,
                    } => {
                        let shape = self.shape_for_kind(kind).ok()?;
                        let logical = device_slot / shape.slots_per_chunk.max(1);
                        let high = self
                            .table
                            .physical(logical)
                            .is_some_and(|p| p >= target_limit);
                        Some((!high, tick, kind, id, device_slot, shape))
                    }
                    _ => None,
                })
                .min_by_key(|&(not_high, tick, _, _, _, _)| (not_high, tick));

            let Some((_, tick, kind, id, device_slot, shape)) = candidate else {
                break;
            };
            if !self.swap_out_page(engine, kind, id, device_slot, shape, tick)? {
                break;
            }
        }

        // 3. Evacuate any remaining live chunks >= target_limit down into < target_limit.
        if self.has_open_chunk_at_or_above(target_limit) {
            // Best-effort evacuation: if active pinned pages still exceed target_limit,
            // we keep them resident and report active-pin debt via CapacityChanged!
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
            // `Pool::release(n)` releases every segment at and past `n` (new prefix count).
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

    /// Evacuates every open chunk whose physical chunk is `>= new_limit` down into
    /// free physical chunks `< new_limit` via `Pool::evacuate`.
    fn evacuate_above(
        &mut self,
        engine: &mut dyn Engine,
        new_limit: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        // First reclaim any unpinned pages/records sitting in chunks >= new_limit.
        while self.has_open_chunk_at_or_above(new_limit) {
            let high_droppable = self
                .pages
                .iter()
                .filter_map(|(&(kind, id), state)| match *state {
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: UnpinMode::Droppable,
                        tick,
                    } => {
                        let shape = self.shape_for_kind(kind).ok()?;
                        let logical = device_slot / shape.slots_per_chunk.max(1);
                        self.table
                            .physical(logical)
                            .is_some_and(|p| p >= new_limit)
                            .then_some((tick, kind, id, device_slot, shape))
                    }
                    _ => None,
                })
                .min_by_key(|&(tick, _, _, _, _)| tick);
            if let Some((_, kind, id, device_slot, shape)) = high_droppable {
                self.pages.remove(&(kind, id));
                self.free_device_slot(shape, device_slot);
                Self::push_evicted(events, kind, id);
                continue;
            }
            let high_preserve = self
                .pages
                .iter()
                .filter_map(|(&(kind, id), state)| match *state {
                    PageState::UnpinnedResident {
                        device_slot,
                        mode: UnpinMode::Preserve,
                        tick,
                    } => {
                        let shape = self.shape_for_kind(kind).ok()?;
                        let logical = device_slot / shape.slots_per_chunk.max(1);
                        self.table
                            .physical(logical)
                            .is_some_and(|p| p >= new_limit)
                            .then_some((tick, kind, id, device_slot, shape))
                    }
                    _ => None,
                })
                .min_by_key(|&(tick, _, _, _, _)| tick);
            if let Some((tick, kind, id, device_slot, shape)) = high_preserve
                && self.swap_out_page(engine, kind, id, device_slot, shape, tick)?
            {
                continue;
            }
            break;
        }

        let to_move: Vec<u32> = self
            .open_chunks
            .keys()
            .copied()
            .filter(|&logical| {
                self.table
                    .physical(logical)
                    .is_some_and(|p| p >= new_limit)
            })
            .collect();
        if to_move.is_empty() {
            return Ok(());
        }

        // Collect free physical destinations `< new_limit` (below committed_segments).
        let mut free_dsts: Vec<u32> = self
            .free_logical
            .iter()
            .filter_map(|&logical| {
                let phys = self.table.physical(logical)?;
                let backed = phys < self.committed_segments.saturating_mul(self.segment_chunks);
                (phys < new_limit && backed).then_some(phys)
            })
            .collect();

        // If short on free destinations below new_limit, reclaim unpinned pages below new_limit too.
        while free_dsts.len() < to_move.len() {
            let Some(kv) = self.kv_shape else {
                break;
            };
            if !self.reclaim_one_slot_or_chunk(engine, kv.id, events)? {
                break;
            }
            free_dsts = self
                .free_logical
                .iter()
                .filter_map(|&logical| {
                    let phys = self.table.physical(logical)?;
                    let backed =
                        phys < self.committed_segments.saturating_mul(self.segment_chunks);
                    (phys < new_limit && backed).then_some(phys)
                })
                .collect();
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
            let first = self.alloc_contiguous_chunk_run(engine, meta, run, events)?;
            pieces.push(first);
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
                // Skip rings already covered by an externally registered shared channel
                // (mirroring `runtime::store::roles::bind::take_instance`); own rings
                // still carry a `ChannelId` in `binding.channels` and must be allocated.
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
        if !self.is_active() {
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
        if !self.is_active() {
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
                && !self.records.is_empty()
                && pieces.len() == 1
                && pieces[0].1.len() == 1
            {
                let [run_logical, cow_logical] = pieces[0].1[0];
                if let (Some(run_pieces), Some(cow_pieces)) = (
                    self.resolve_pinned_record(run_logical),
                    self.resolve_pinned_record(cow_logical),
                ) {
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
