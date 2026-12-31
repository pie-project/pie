//! Autonomous shard-side physical pool controller (`VmPool`) implementing the
//! Phase 0b / Rev 7 §2.4 logical VM `Pin`/`Unpin` contract and shard-local
//! OS-pressure memory governor over any [`DeviceDriver`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::packing;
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
use engine::wire::{PageKind, ShardEvent, UnpinMode};
use eta_ir::registry::GeometryClass;

type RecordPieces = Vec<(ShapeId, Vec<u32>)>;
/// One idle page or record a reclaim takes off the device, how by its mode:
/// `(mode, last use, kind, id)`.
type ChunkReclaim = (UnpinMode, u64, PageKind, u32);
/// The bytes that go for a chunk, what is dearer to lose first: work set
/// aside, copied out; idle cache the host may take; idle cache dropped.
type ReclaimCost = [u64; 3];

const fn cost_at(mode: UnpinMode) -> usize {
    match mode {
        UnpinMode::Preserve => 0,
        UnpinMode::Movable => 1,
        UnpinMode::Droppable => 2,
    }
}

/// What goes for a run of chunks, and the loans taken back for it.
type ChunkRunCost = (ReclaimCost, usize);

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
        mode: UnpinMode,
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
        mode: UnpinMode,
        tick: u64,
    },
}

#[derive(Debug, Default)]
struct OwnedGuestInstance {
    instance_slots: Vec<u32>,
    instance_chunks: Option<(u32, u32)>,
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

/// When a refused reclaim is tried again: a second on (at a tick each 250
/// ms), then twice as long at each refusal, a minute at most. A try waits
/// for the queue.
#[derive(Clone, Copy, Debug)]
struct Again {
    /// The ticks left to pass, of `pause`.
    left: u32,
    pause: u32,
}

impl Again {
    fn after(last: Option<Again>) -> Again {
        let pause = last.map_or(4, |last| (last.pause * 2).min(240));
        Again { left: pause, pause }
    }

    /// A tick passes: whether it tries again.
    fn tick(&mut self) -> bool {
        self.left = self.left.saturating_sub(1);
        self.left == 0
    }
}

/// The most bytes of idle pages on their way to the host at once. Pages leave
/// a copy at a time, asked as state takes room: under a few copies' worth,
/// they leave no faster than a full load takes their room, and what one slow
/// copy leaves short is never made up, the oldest pages dropped for it. More
/// would keep what is asked back from the host waiting behind them.
const LEAVING_BYTES: u64 = 256 << 20;

/// A copy of idle pages to the host is late past this: no one waits on it or
/// on the copies behind it while idle cache is there to drop instead.
#[cfg(not(target_arch = "wasm32"))]
const LATE: std::time::Duration = std::time::Duration::from_secs(1);

/// Idle pages of one shape on their way to the host in one copy.
#[derive(Debug)]
struct Leaving {
    shape: ShapeMeta,
    pages: Vec<LandingPage>,
    #[cfg(not(target_arch = "wasm32"))]
    since: std::time::Instant,
    steps_sent: u64,
    /// That it is late was said.
    said: bool,
}

impl Leaving {
    fn late(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        return self.since.elapsed() > LATE;
        #[cfg(target_arch = "wasm32")]
        false
    }
}

/// An idle page on its way to the host ([`VmPool::move_idle_ahead`]).
#[derive(Debug, Clone, Copy)]
struct LandingPage {
    kind: PageKind,
    id: u32,
    tick: u64,
    device_slot: u32,
    tier_slot: u32,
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
    /// The chunks lent to the engine's own weight caches (shapes it fills
    /// itself, `WeightShape::lendable`), by the shape each is lent to. Not
    /// reserved: kv counts them as room, and takes them back when no free
    /// chunk is left ([`VmPool::give_back_lent`]).
    lent: BTreeMap<u32, ShapeId>,
    /// The shapes the engine fills itself, lent chunks.
    rings: Vec<WeightShape>,
    /// The streamed shapes whose atoms the runtime names in lent chunks
    /// ([`Self::lend_to_named`]).
    named: Vec<WeightShape>,
    /// Which of its shape's chunks each chunk ever lent to a named shape
    /// holds: chunk `k` holds the shape's atoms `k * slots_per_chunk` on in
    /// [`spread_atom`]'s order. Kept past a give-back, so a loan a refused
    /// bind restores holds what it held.
    named_places: BTreeMap<u32, u32>,
    /// The atoms named when the loan was made, and the tenths of them last
    /// said to be given up.
    named_at_boot: (u32, u32),
    /// The weight residency last told the engine, resent with the lent
    /// chunks it leaves out when some are taken back.
    weight_residency: Option<WeightResidency>,
    committed_segments: u32,
    max_segments: u32,
    /// The segments the device refused to back more than, until it is asked
    /// again ([`Self::back_more`]).
    refused_at: Option<u32>,
    segment_chunks: u32,
    /// The chunks a run of chunks may lie across (`ChunkFacts::run_chunks`).
    run_chunks: u32,
    budget_chunks: u32,
    base_device_bytes: Option<u64>,
    /// [`Self::promise_context`].
    promised_context: u32,
    yield_ratio: f32,
    #[cfg(not(target_arch = "wasm32"))]
    pressure_source: Option<engine::pressure::Source>,
    last_pressure: f64,
    #[cfg(not(target_arch = "wasm32"))]
    last_pressure_failed: bool,
    #[cfg(not(target_arch = "wasm32"))]
    last_pressure_at: Option<std::time::Instant>,
    /// The kv target (pages), the open guest chunks and the segments the
    /// device refused more than, last stated in a `CapacityChanged`.
    reported_kv_target: Option<(u32, u32, Option<u32>)>,
    #[cfg(not(target_arch = "wasm32"))]
    last_tick_at: Option<std::time::Instant>,
    /// The last reclaim was refused, and when it is tried again.
    reclaim_due: Option<Again>,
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
    /// Said once that this load's chunks may not move.
    said_barred: bool,
    /// The windows kept for the runs of the bind being placed
    /// ([`Self::make_room_for`]).
    windows: Vec<packing::Run>,
    /// Instances bound whose programs compute their geometry on the device:
    /// each keeps page lists there, by device slot, across fires.
    device_geometry: HashSet<InstanceId>,
    /// A step's records are growing: the steps of its frame before it are
    /// translated already, to the slots their pages had.
    growing_records: bool,
    /// Kv chunks emptied into the others' free slots
    /// ([`Self::relocate_kv_chunk`]).
    kv_chunks_relocated: u64,
    record_chunks_relocated: u64,
    pages: HashMap<(PageKind, u32), PageState>,
    droppable_lru: BTreeSet<(u64, PageKind, u32)>,
    movable_lru: BTreeSet<(u64, PageKind, u32)>,
    /// Idle pages on their way to the host, by the token of their copy:
    /// each page's kind and id, the device slot it left, which goes back
    /// once the copy is told landed, and its host slot.
    landing: BTreeMap<u64, Leaving>,
    /// Steps translated for the device, counted for what a late copy says.
    steps_sent: std::sync::atomic::AtomicU64,
    /// What the engine told of copies since the pool last looked.
    landed: std::sync::Arc<std::sync::Mutex<Vec<(u64, engine::Landing)>>>,
    next_landing: u64,
    /// The idle cache on the host tier ([`UnpinMode::Movable`]), oldest
    /// first: what goes when the tier's room is wanted. An entry whose page
    /// came back or left stays till it is met ([`Self::oldest_below`]).
    idle_below: BTreeSet<(u64, PageKind, u32)>,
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
            lent: BTreeMap::new(),
            rings: Vec::new(),
            named: Vec::new(),
            named_places: BTreeMap::new(),
            named_at_boot: (0, 0),
            weight_residency: None,
            committed_segments: 0,
            max_segments: 0,
            refused_at: None,
            segment_chunks: 1,
            run_chunks: 1,
            budget_chunks: 0,
            base_device_bytes: None,
            yield_ratio: 0.0,
            promised_context: 0,
            #[cfg(not(target_arch = "wasm32"))]
            pressure_source: None,
            last_pressure: 0.0,
            #[cfg(not(target_arch = "wasm32"))]
            last_pressure_failed: false,
            #[cfg(not(target_arch = "wasm32"))]
            last_pressure_at: None,
            reported_kv_target: None,
            #[cfg(not(target_arch = "wasm32"))]
            last_tick_at: None,
            reclaim_due: None,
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
            said_barred: false,
            windows: Vec::new(),
            device_geometry: HashSet::new(),
            growing_records: false,
            kv_chunks_relocated: 0,
            record_chunks_relocated: 0,
            pages: HashMap::new(),
            droppable_lru: BTreeSet::new(),
            movable_lru: BTreeSet::new(),
            landing: BTreeMap::new(),
            steps_sent: std::sync::atomic::AtomicU64::new(0),
            landed: std::sync::Arc::default(),
            next_landing: 0,
            idle_below: BTreeSet::new(),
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
            UnpinMode::Movable => &mut self.movable_lru,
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
        match state {
            PageState::UnpinnedResident { mode, tick, .. } => {
                self.lru_mut(mode).insert((tick, kind, id));
            }
            PageState::Swapped {
                mode: UnpinMode::Movable,
                tick,
                ..
            } => {
                self.idle_below.insert((tick, kind, id));
            }
            _ => {}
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
            UnpinMode::Movable => self.movable_lru.len(),
            UnpinMode::Preserve => self.preserve_lru.len(),
        };
        if len <= live.saturating_mul(4).saturating_add(512) {
            return;
        }
        let mut stale = Vec::new();
        {
            let lru = match mode {
                UnpinMode::Droppable => &self.droppable_lru,
                UnpinMode::Movable => &self.movable_lru,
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
            UnpinMode::Movable => &self.movable_lru,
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
        for run in &facts.reserved {
            self.reserved_chunks
                .extend(run.first..run.first.saturating_add(run.chunks));
        }
        if facts.total_chunks > 0 {
            self.reserved_chunks.insert(0);
        }

        self.segment_chunks = facts.segment_chunks.max(1);
        self.run_chunks = facts.run_chunks.max(self.segment_chunks);
        self.committed_segments = facts.segments.committed;
        self.max_segments = facts.segments.max.max(facts.segments.committed);
        self.refused_at = None;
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
        self.named.clear();
        self.named_places.clear();
        self.named_at_boot = (0, 0);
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
        self.movable_lru.clear();
        self.landing.clear();
        self.idle_below.clear();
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
        self.promised_context = 0;
        self.initialized = true;
    }

    /// The longest context one lane is served at, which no pressure takes
    /// from the pool ([`Self::promised_chunks`]). 0, as [`Self::init`]
    /// leaves it: none is promised.
    pub fn promise_context(&mut self, tokens: u32) {
        self.promised_context = tokens;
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
        // Held only where the widest fire's rows fit beside them
        // ([`engine::chunk::holds_whole`]), as the engine that seated them judged.
        // With none but the engine's own caches, nothing the runtime names
        // is evicted: the set is held. One the engine states reclaimable
        // is lent its chunks instead, which state takes back.
        let held = (weights.is_empty() && !rings.is_empty())
            || (chunks_all > 0
                && !weights.iter().any(|w| w.reclaimable)
                && engine::chunk::holds_whole(avail, chunks_all, self.facts.fire_chunks));
        if !held && chunks_floor > avail {
            return Err(Error::Impossible(format!(
                "VmPool cannot seat weight staging floor: needs {chunks_floor} chunks, has {avail}"
            )));
        }

        let mut residency = WeightResidency {
            held,
            ..WeightResidency::default()
        };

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
        if !rings.is_empty() {
            self.rings = rings;
            self.lend_to_rings(engine, None)?;
            residency.staging.extend(self.ring_staging());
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
        if !held && self.rings.is_empty() && !weights.is_empty() {
            self.named = weights;
            self.weight_residency = Some(residency);
            self.lend_to_named(engine)?;
        }
        Ok(())
    }

    /// Lends a streaming load's weights the chunks no state needs now, once
    /// the engine has said what it holds back: every chunk the pool can
    /// back but the widest fire's rows' and the guests' (what a first
    /// request takes), so one is not taken back at once. The loan is
    /// state's room, counted as such from here on: a request that finds no
    /// free chunk takes back what it lacks ([`Self::give_back_lent`]), the
    /// engine reading those atoms from its host copy again. Nothing refills
    /// what was given back.
    ///
    /// Each shape is lent chunks in proportion to its atoms, and a chunk's
    /// atoms lie spread over the shape's layers ([`spread_atom`]): any
    /// chunk given back costs every layer alike.
    fn lend_to_named(&mut self, engine: &mut dyn DeviceDriver) -> Result<()> {
        let keep = self.loan_keeps();
        let all = self
            .named
            .iter()
            .map(|w| w.count.div_ceil(w.slots_per_chunk.max(1)))
            .fold(0u32, u32::saturating_add);
        // Within what the pool may take, and backed no further: a pool
        // stated whole states chunks past what the card holds.
        let room = all.min(self.safe_state_chunks_capacity().saturating_sub(keep));
        let free_below = |this: &Self| {
            let limit = this.committed_phys_limit();
            let below = |&&l: &&u32| this.table.physical(l).is_some_and(|p| p < limit);
            u32::try_from(this.free_logical.iter().filter(below).count()).unwrap_or(u32::MAX)
        };
        while free_below(self) < room.saturating_add(keep)
            && self.try_commit_more_segments(engine)?
        {}
        let limit = self.committed_phys_limit();
        let spare = free_below(self).saturating_sub(keep).min(room);
        let wants: Vec<(u32, u128)> = self
            .named
            .iter()
            .map(|w| {
                let chunks = w.count.div_ceil(w.slots_per_chunk.max(1));
                (chunks, u128::from(chunks))
            })
            .collect();
        for (w, take) in self.named.clone().iter().zip(split_lend(spare, &wants)) {
            let staging = staging_chunks(w, take);
            for at in 0..take {
                let Some(logical) = self.take_free_logical_below(limit) else {
                    break;
                };
                self.lent.insert(logical, w.id);
                if let Some(place) = at.checked_sub(staging) {
                    self.named_places.insert(logical, place);
                }
            }
        }
        if self.lent.is_empty() {
            return Ok(());
        }
        self.update_weight_residency(engine)?;
        let named = self.named_atoms().len();
        self.named_at_boot = (u32::try_from(named).unwrap_or(u32::MAX), 0);
        let all: u64 = self.named.iter().map(|w| u64::from(w.count)).sum();
        tracing::info!(
            "this load streams its weights: {named} of {all} atoms are held on the device in \
             the {} chunks no state needs now, the rest read from the host; state takes chunks \
             back as it needs them",
            self.lent.len()
        );
        Ok(())
    }

    /// The slots of the chunks lent to named shapes that hold no atom: what
    /// their misses are staged through past the floor ([`staging_chunks`]).
    fn lent_staging(&self) -> Vec<(ShapeId, Vec<u32>)> {
        (self.named.iter())
            .map(|w| {
                let spc = w.slots_per_chunk.max(1);
                let slots = (self.lent.iter())
                    .filter(|&(l, shape)| *shape == w.id && !self.named_places.contains_key(l))
                    .flat_map(|(&l, _)| (0..spc).map(move |k| l * spc + k))
                    .collect();
                (w.id, slots)
            })
            .collect()
    }

    /// The atoms the chunks lent to named shapes hold, each in its slot.
    fn named_atoms(&self) -> Vec<ResidentWeight> {
        let mut atoms = Vec::new();
        for w in &self.named {
            let spc = w.slots_per_chunk.max(1);
            for (&logical, _) in self.lent.iter().filter(|(_, shape)| **shape == w.id) {
                let Some(&place) = self.named_places.get(&logical) else {
                    continue;
                };
                atoms.extend(
                    (0..spc)
                        .map(|idx| (idx, place * spc + idx))
                        .take_while(|&(_, nth)| nth < w.count)
                        .map(|(idx, nth)| ResidentWeight {
                            atom: WeightAtom {
                                shape: w.id,
                                atom: spread_atom(nth, w.count),
                            },
                            slot: logical * spc + idx,
                        }),
                );
            }
        }
        atoms
    }

    /// Says, a tenth at a time, how much of what the load held on the device
    /// state has taken back since.
    fn say_given_up(&mut self) {
        let (at_boot, said) = self.named_at_boot;
        if at_boot == 0 {
            return;
        }
        let now = u32::try_from(self.named_atoms().len()).unwrap_or(u32::MAX);
        let tenths = (at_boot.saturating_sub(now)).saturating_mul(10) / at_boot;
        if tenths > said {
            self.named_at_boot.1 = tenths;
            tracing::info!(
                "state took back room the load's weights were held in: {now} of the {at_boot} \
                 atoms held at boot are left on the device, the rest read from the host"
            );
        }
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

    /// Opens `chunks` chunks for state that finds none free while some are
    /// lent, what costs least first. Records' free slots that add up to a
    /// chunk give it by a pack, which loses nothing, but not to records
    /// (`of`), whose room those slots are already. Then idle state goes,
    /// past the share the pool keeps of it (the room the loan left free at
    /// boot): moved to the tiers below, a chunk it alone holds at a time, the
    /// one used longest ago first. An atom given back costs every fire after
    /// it, and an idle prefix one copy when its conversation comes back. What
    /// that does not open is taken back from the loan. Whether any opened.
    fn open_for_state(
        &mut self,
        engine: &mut dyn DeviceDriver,
        of: Option<ShapeId>,
        chunks: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let mut opened = 0;
        if !self.named.is_empty() {
            let limit = self.committed_phys_limit();
            let packs = !of.is_some_and(|shape| self.is_record_shape(shape));
            while packs && opened < chunks && self.free_chunk_by_packing_records(engine, limit)? {
                opened += 1;
            }
            let share = self.loan_keeps();
            let late = self.copies_late(events);
            while !late && opened < chunks && self.move_idle_chunk_down(engine, share, events)? {
                opened += 1;
            }
        }
        if opened >= chunks {
            return Ok(opened > 0);
        }
        Ok(self.give_back_lent(engine, chunks - opened, None)? || opened > 0)
    }

    /// The chunks a loan to named atoms leaves free at boot, and the idle
    /// state's share of the pool after: the widest fire's rows' and the
    /// guests'.
    fn loan_keeps(&self) -> u32 {
        self.facts.fire_chunks.max(1) + self.guest_reserve_chunks()
    }

    /// Moves the idle state of one chunk below the device, where idle state
    /// alone holds more than `share` whole chunks: of those, the chunk whose
    /// newest use is the oldest. Whether a chunk opened: not where the tiers
    /// below have no room for it.
    fn move_idle_chunk_down(
        &mut self,
        engine: &mut dyn DeviceDriver,
        share: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let limit = self.committed_phys_limit();
        let idle: Vec<(u64, u32, Vec<ChunkReclaim>)> = self
            .chunk_reclaim_actions()
            .into_iter()
            .filter(|(logical, held)| {
                self.table.physical(*logical).is_some_and(|p| p < limit)
                    && self.open_chunks.get(logical).is_some_and(|chunk| {
                        chunk.pinned_run.is_none()
                            && chunk.free_indices.len() + held.len()
                                == chunk.slots_per_chunk as usize
                    })
            })
            .map(|(logical, held)| {
                let used = held.iter().map(|&(_, tick, ..)| tick).max().unwrap_or(0);
                (used, logical, held)
            })
            .collect();
        if u32::try_from(idle.len()).unwrap_or(u32::MAX) <= share {
            return Ok(false);
        }
        let Some((_, logical, held)) = idle.into_iter().min_by_key(|&(used, at, _)| (used, at))
        else {
            return Ok(false);
        };
        let actions: BTreeSet<ChunkReclaim> = held.into_iter().collect();
        if self.chunk_reclaim_cost(&actions).is_none() {
            return Ok(false);
        }
        Ok(self.reclaim_all(engine, actions, events)? && self.free_logical.contains(&logical))
    }

    /// Takes off the device what a reclaim names, each by its mode; whether
    /// all of it left: work set aside stays where no tier has room for it.
    fn reclaim_all(
        &mut self,
        engine: &mut dyn DeviceDriver,
        actions: BTreeSet<ChunkReclaim>,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let mut idle = Vec::new();
        for (mode, tick, kind, id) in actions {
            if kind == PageKind::Record {
                match mode {
                    UnpinMode::Droppable => {
                        self.drop_existing_record(id);
                        Self::push_evicted(events, kind, id);
                    }
                    UnpinMode::Movable => self.move_or_drop_record(engine, id, events)?,
                    UnpinMode::Preserve => {
                        if !self.swap_out_record(engine, id, events)? {
                            return Ok(false);
                        }
                    }
                }
                continue;
            }
            match mode {
                UnpinMode::Droppable => {
                    self.free_pages(kind, &[id])?;
                    Self::push_evicted(events, kind, id);
                }
                UnpinMode::Movable => idle.push((tick, kind, id)),
                UnpinMode::Preserve => {
                    if !self.swap_out_page(engine, kind, id, events)? {
                        return Ok(false);
                    }
                }
            }
        }
        self.move_or_drop_pages(engine, &idle, events)?;
        Ok(true)
    }

    /// Starts moving the idle pages used longest ago to the host while state
    /// still finds room, so it seldom waits for one to leave: as many as
    /// leave `shape` the slots two of the widest fires take, counting what is
    /// free, what is on its way out, and what may be dropped at no cost, and
    /// no more at once than [`LEAVING_BYTES`]. No one waits for the copy, and
    /// its slots go back once it landed.
    fn move_idle_ahead(
        &mut self,
        engine: &mut dyn DeviceDriver,
        shape: ShapeMeta,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.supports_tiers || self.movable_lru.is_empty() {
            return Ok(());
        }
        if self.copies_late(events) {
            return Ok(());
        }
        let leaving: usize = self.landing.values().map(|of| of.pages.len()).sum();
        let ahead = (self.facts.fire_chunks.max(1) * 2).saturating_mul(shape.slots_per_chunk);
        let short = (ahead as usize)
            .saturating_sub(self.slots_free_for(shape) as usize)
            .saturating_sub(leaving)
            .saturating_sub(self.droppable_lru.len());
        let most = LEAVING_BYTES * u64::from(shape.slots_per_chunk) / self.facts.chunk_bytes.max(1);
        let most = usize::try_from(most).unwrap_or(usize::MAX).max(1);
        let short = short.min(most.saturating_sub(leaving));
        let oldest: Vec<(u64, PageKind, u32, u32)> = self
            .eviction_pages(UnpinMode::Movable)
            .filter(|(.., of)| of.id == shape.id)
            .map(|(tick, kind, id, slot, _)| (tick, kind, id, slot))
            .take(short)
            .collect();
        let mut pages = Vec::with_capacity(oldest.len());
        for (tick, kind, id, device_slot) in oldest {
            let Some(tier_slot) = self.host_slot(shape, tick, events) else {
                break;
            };
            pages.push(LandingPage {
                kind,
                id,
                tick,
                device_slot,
                tier_slot,
            });
        }
        if pages.is_empty() {
            return Ok(());
        }
        if self.next_landing == 0 {
            let told = std::sync::Arc::clone(&self.landed);
            engine.on_landed(std::sync::Arc::new(move |token, landing| {
                told.lock().unwrap().push((token, landing));
            }));
        }
        self.next_landing += 1;
        let token = self.next_landing;
        let copy = SlotCopy {
            shape: shape.id,
            src: self.device_domain,
            dst: MemoryDomain::HostPinned,
            slots: pages.iter().map(|p| (p.device_slot, p.tier_slot)).collect(),
            runs: Vec::new(),
        };
        let landed = match engine.copy_landing(&copy, token) {
            Ok(landed) => landed,
            Err(err) => {
                for page in pages {
                    self.free_tier_slot(
                        MemoryDomain::HostPinned,
                        shape.slots_per_chunk,
                        page.tier_slot,
                    );
                }
                return Err(err);
            }
        };
        for page in &pages {
            self.host_swap_out_pages += 1;
            self.set_page_state(
                page.kind,
                page.id,
                PageState::Swapped {
                    domain: MemoryDomain::HostPinned,
                    tier_slot: page.tier_slot,
                    mode: UnpinMode::Movable,
                    tick: page.tick,
                },
            );
        }
        let leaving = Leaving {
            shape,
            pages,
            #[cfg(not(target_arch = "wasm32"))]
            since: std::time::Instant::now(),
            steps_sent: self.steps_sent.load(std::sync::atomic::Ordering::Relaxed),
            said: false,
        };
        self.landing.insert(token, leaving);
        if landed {
            self.end_landing(token, true, events);
        }
        Ok(())
    }

    /// Gives back the device slots of the copies told landed since.
    fn take_landed(&mut self, events: &mut Vec<ShardEvent>) {
        let told = std::mem::take(&mut *self.landed.lock().unwrap());
        for (token, landing) in told {
            self.end_landing(token, landing == engine::Landing::Landed, events);
        }
    }

    /// Whether a copy of idle pages to the host has been under way past
    /// [`LATE`], those told landed taken first: said once a copy with what it
    /// may wait on.
    fn copies_late(&mut self, events: &mut Vec<ShardEvent>) -> bool {
        self.take_landed(events);
        let chunk_bytes = self.facts.chunk_bytes;
        let bytes: u64 = (self.landing.values())
            .map(|of| of.pages.len() as u64 * chunk_bytes / u64::from(of.shape.slots_per_chunk))
            .sum();
        let (moves, sent) = (self.landing.len(), &self.steps_sent);
        let Some(oldest) = self.landing.values_mut().next().filter(|of| of.late()) else {
            return false;
        };
        if !std::mem::replace(&mut oldest.said, true) {
            #[cfg(not(target_arch = "wasm32"))]
            tracing::warn!(
                target: "shard::vm_pool",
                under_way_ms = oldest.since.elapsed().as_millis() as u64,
                in_flight_mib = bytes >> 20,
                moves,
                steps_sent_since = sent
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .saturating_sub(oldest.steps_sent),
                host_free = %engine::host_memory::available().map_or_else(
                    |why| why,
                    |free| format!("{} MiB", free.bytes() >> 20),
                ),
                "vm_pool: a copy of idle cache to the host is late; idle cache is dropped for \
                 room until it lands"
            );
            #[cfg(target_arch = "wasm32")]
            let _ = (bytes, moves, sent, oldest.steps_sent);
        }
        true
    }

    /// Waits for every copy on its way out: for what must find a chunk's
    /// slots free or a page's.
    fn land_all(
        &mut self,
        engine: &mut dyn DeviceDriver,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        self.take_landed(events);
        if self.landing.is_empty() {
            return Ok(false);
        }
        engine.settle_copies()?;
        self.take_landed(events);
        while let Some(&token) = self.landing.keys().next() {
            self.end_landing(token, true, events);
        }
        Ok(true)
    }

    /// [`Self::land_all`], refused for room where a copy is late: what asks
    /// can go without the room.
    fn land_in_time(
        &mut self,
        engine: &mut dyn DeviceDriver,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        if self.copies_late(events) {
            return Err(Error::Exhausted {
                resource: "chunks",
                wanted: 1,
                available: 0,
            });
        }
        self.land_all(engine, events)
    }

    fn end_landing(&mut self, token: u64, landed: bool, events: &mut Vec<ShardEvent>) {
        let Some(Leaving { shape, pages, .. }) = self.landing.remove(&token) else {
            return;
        };
        for page in pages {
            self.free_device_slot(shape, page.device_slot);
            // A copy that failed left nothing on the host to read.
            let there = matches!(self.page_get(page.kind, page.id),
                Some(PageState::Swapped { tier_slot, .. }) if tier_slot == page.tier_slot);
            if !landed && there && self.free_pages(page.kind, &[page.id]).is_ok() {
                Self::push_evicted(events, page.kind, page.id);
            }
        }
    }

    /// Takes the idle pages used longest ago off the device, as many as one
    /// chunk holds: moved in one copy, so a request waits for that at most
    /// and not for one a page. Whether there were any.
    fn move_oldest_idle(
        &mut self,
        engine: &mut dyn DeviceDriver,
        prefer_shape: Option<ShapeId>,
        min_phys: Option<u32>,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let Some((.., first)) = self.next_eviction_page(UnpinMode::Movable, prefer_shape, min_phys)
        else {
            return Ok(false);
        };
        let spc = first.slots_per_chunk.max(1);
        let above = |slot: u32| {
            min_phys.is_none_or(|floor| self.table.physical(slot / spc).is_some_and(|p| p >= floor))
        };
        let batch: Vec<(u64, PageKind, u32)> = self
            .eviction_pages(UnpinMode::Movable)
            .filter(|&(.., slot, shape)| shape.id == first.id && above(slot))
            .map(|(tick, kind, id, ..)| (tick, kind, id))
            .take(spc as usize)
            .collect();
        self.move_or_drop_pages(engine, &batch, events)?;
        Ok(!batch.is_empty())
    }

    /// Moves idle pages to the host in one copy a shape, dropping those the
    /// tier has no room for past the work set aside there and what was used
    /// after them.
    fn move_or_drop_pages(
        &mut self,
        engine: &mut dyn DeviceDriver,
        pages: &[(u64, PageKind, u32)],
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        type Move = (u64, PageKind, u32, u32, u32);
        let mut moves: BTreeMap<ShapeId, (ShapeMeta, Vec<Move>)> = BTreeMap::new();
        for &(tick, kind, id) in pages {
            let Some(PageState::UnpinnedResident { device_slot, .. }) = self.page_get(kind, id)
            else {
                continue;
            };
            let shape = self.shape_for_kind(kind)?;
            if let Some(tier_slot) = self.host_slot(shape, tick, events) {
                let of = moves.entry(shape.id).or_insert_with(|| (shape, Vec::new()));
                of.1.push((tick, kind, id, device_slot, tier_slot));
            } else {
                self.remove_page_state(kind, id);
                self.free_device_slot(shape, device_slot);
                Self::push_evicted(events, kind, id);
            }
        }
        if moves.is_empty() {
            return Ok(());
        }
        let copied = moves
            .values()
            .try_for_each(|(shape, moves)| {
                engine.copy_slots(&SlotCopy {
                    shape: shape.id,
                    src: self.device_domain,
                    dst: MemoryDomain::HostPinned,
                    slots: moves.iter().map(|&(.., from, to)| (from, to)).collect(),
                    runs: Vec::new(),
                })
            })
            .and_then(|()| engine.settle_copies());
        for (shape, moves) in moves.into_values() {
            for (tick, kind, id, device_slot, tier_slot) in moves {
                if copied.is_err() {
                    self.free_tier_slot(MemoryDomain::HostPinned, shape.slots_per_chunk, tier_slot);
                    continue;
                }
                self.free_device_slot(shape, device_slot);
                self.host_swap_out_pages += 1;
                self.set_page_state(
                    kind,
                    id,
                    PageState::Swapped {
                        domain: MemoryDomain::HostPinned,
                        tier_slot,
                        mode: UnpinMode::Movable,
                        tick,
                    },
                );
            }
        }
        copied
    }

    /// Moves an idle record to the host, or drops it where the tier has no
    /// room for it, as [`Self::move_or_drop_pages`] does a page.
    fn move_or_drop_record(
        &mut self,
        engine: &mut dyn DeviceDriver,
        id: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if !self.swap_out_record(engine, id, events)? {
            self.drop_existing_record(id);
            Self::push_evicted(events, PageKind::Record, id);
        }
        Ok(())
    }

    /// Gives up the record unpinned in `mode` that was used longest ago:
    /// cache moves to the host or is dropped, what is preserved only moves.
    /// Whether one went.
    fn give_up_oldest_record(
        &mut self,
        engine: &mut dyn DeviceDriver,
        mode: UnpinMode,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let Some(id) = self.oldest_unpinned_record(mode) else {
            return Ok(false);
        };
        if mode == UnpinMode::Preserve {
            return self.swap_out_record(engine, id, events);
        }
        self.move_or_drop_record(engine, id, events)?;
        Ok(true)
    }

    /// The idle cache on the host used longest ago.
    fn oldest_below(&mut self) -> Option<(u64, PageKind, u32)> {
        while let Some(&(tick, kind, id)) = self.idle_below.first() {
            let there = |mode, at| mode == UnpinMode::Movable && at == tick;
            let stands = if kind == PageKind::Record {
                matches!(self.records.get(&id), Some(RecordState::Swapped { mode, tick, .. })
                    if there(*mode, *tick))
            } else {
                matches!(self.page_get(kind, id), Some(PageState::Swapped { mode, tick, .. })
                    if there(mode, tick))
            };
            if stands {
                return Some((tick, kind, id));
            }
            self.idle_below.pop_first();
        }
        None
    }

    /// Of `ids`, on their way back up, those that wait below as idle cache,
    /// which wait there no more: a take of the same pin may send something
    /// down, and what is idle makes room for it ([`Self::oldest_below`]), its
    /// bytes gone before they were read. A pin that fails gives them back
    /// ([`Self::wait_below`]).
    fn no_idle_below(&mut self, kind: PageKind, ids: &[u32]) -> Vec<u32> {
        let idle = |id: &u32| match kind {
            PageKind::Record => matches!(
                self.records.get(id),
                Some(RecordState::Swapped { mode, .. }) if *mode == UnpinMode::Movable
            ),
            _ => matches!(
                self.page_get(kind, *id),
                Some(PageState::Swapped { mode, .. }) if mode == UnpinMode::Movable
            ),
        };
        let idle: Vec<u32> = ids.iter().copied().filter(idle).collect();
        self.wait_below(kind, &idle, UnpinMode::Preserve);
        idle
    }

    /// `ids`, which lie below the device, wait there as `mode` says.
    fn wait_below(&mut self, kind: PageKind, ids: &[u32], as_mode: UnpinMode) {
        for &id in ids {
            let tick = if kind == PageKind::Record {
                let Some(RecordState::Swapped { mode, tick, .. }) = self.records.get_mut(&id)
                else {
                    continue;
                };
                *mode = as_mode;
                *tick
            } else {
                let Some(PageState::Swapped {
                    domain,
                    tier_slot,
                    tick,
                    ..
                }) = self.page_get(kind, id)
                else {
                    continue;
                };
                let state = PageState::Swapped {
                    domain,
                    tier_slot,
                    mode: as_mode,
                    tick,
                };
                let _ = self.page_put(kind, id, state);
                tick
            };
            if as_mode == UnpinMode::Movable {
                self.idle_below.insert((tick, kind, id));
            }
        }
    }

    /// Drops the idle cache on the host used longest ago, where that was
    /// before `before`; whether any was.
    fn drop_oldest_below(&mut self, before: u64, events: &mut Vec<ShardEvent>) -> bool {
        let Some((_, kind, id)) = self.oldest_below().filter(|&(tick, ..)| tick < before) else {
            return false;
        };
        if kind == PageKind::Record {
            self.drop_existing_record(id);
        } else if self.free_pages(kind, &[id]).is_err() {
            return false;
        }
        Self::push_evicted(events, kind, id);
        true
    }

    /// A slot of the host tier, idle cache used `before` then giving way
    /// for it.
    fn host_slot(
        &mut self,
        shape: ShapeMeta,
        before: u64,
        events: &mut Vec<ShardEvent>,
    ) -> Option<u32> {
        if !self.supports_tiers {
            return None;
        }
        loop {
            let slot = self.host_tier.alloc_slot(shape.id, shape.slots_per_chunk);
            if slot.is_some() || !self.drop_oldest_below(before, events) {
                return slot;
            }
        }
    }

    /// Takes the lent chunks `taken` (logical) back as free, the engine told
    /// the residency left. Answers whether any came back.
    fn return_lent(&mut self, engine: &mut dyn DeviceDriver, taken: &[u32]) -> Result<bool> {
        for logical in taken {
            self.lent.remove(logical);
            self.free_logical.insert(*logical);
        }
        self.update_weight_residency(engine)?;
        tracing::debug!(
            taken = taken.len(),
            lent = self.lent.len(),
            "shard pool: took lent chunks back from the engine's weight caches"
        );
        Ok(!taken.is_empty())
    }

    fn update_weight_residency(&mut self, engine: &mut dyn DeviceDriver) -> Result<()> {
        let mut residency = self.weight_residency.clone().unwrap_or_default();
        let mut staging = self.ring_staging();
        for (id, lent) in self.lent_staging() {
            // (the floor's slots, claimed at boot, stay)
            let spc = |w: &&WeightShape| w.id == id;
            let spc = (self.named.iter().find(spc)).map_or(1, |w| w.slots_per_chunk.max(1));
            let mut slots: Vec<u32> = (residency.staging.iter())
                .filter(|(shape, _)| *shape == id)
                .flat_map(|(_, slots)| slots.iter().copied())
                .filter(|slot| self.reserved_chunks.contains(&(slot / spc)))
                .collect();
            slots.extend(lent);
            staging.push((id, slots));
        }
        residency
            .staging
            .retain(|(id, _)| !staging.iter().any(|(ring, _)| ring == id));
        residency.staging.extend(staging);
        if !self.named.is_empty() {
            residency.resident = self.named_atoms();
        }
        engine.set_weight_residency(&residency)?;
        self.weight_residency = Some(residency);
        self.say_given_up();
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
        if !self.named.is_empty() {
            let over = (lent(self) - cap).div_ceil(chunk);
            self.give_back_lent(engine, u32::try_from(over).unwrap_or(u32::MAX), None)?;
            return Ok(lent(self));
        }
        let freed: Vec<u32> = self.lent.keys().copied().collect();
        self.lent.clear();
        self.free_logical.extend(freed);
        self.lend_to_rings(engine, Some(u32::try_from(cap / chunk).unwrap_or(u32::MAX)))?;
        self.update_weight_residency(engine)?;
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
            run_chunks: 0,
            // (the guests' own reserve among it, which the runtime's count
            // leaves out)
            pass_room: self.facts.pass_room.map(|room| engine::chunk::PassRoom {
                run_chunks: self.run_chunks,
                chunks: self.safe_state_chunks_capacity(),
                ..room
            }),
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
            fire_chunks: self.facts.fire_chunks,
            outside_bytes: self.facts.outside_bytes,
            span_backed_on_demand: false,
            act_span_chunks: None,
            host_chunks: 0,
            disk_chunks: 0,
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
    pub fn safe_state_chunks_capacity(&self) -> u32 {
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

    /// The bytes a unit of `kind` takes: a page's slot, or a record's pieces
    /// at their most.
    pub fn unit_bytes(&self, kind: PageKind) -> Result<u64> {
        Ok(match kind {
            PageKind::Record => (self.record_shapes.iter())
                .map(|shape| u64::from(shape.pieces) * shape.slot_bytes)
                .sum(),
            kind => self.shape_for_kind(kind)?.slot_bytes,
        })
    }

    #[must_use]
    pub fn pinned_kv_pages(&self) -> u32 {
        self.pinned_kv_count
    }

    #[must_use]
    pub fn target_kv_capacity_pages(&self) -> u32 {
        self.stated_kv().0
    }

    /// The kv target in pages, and the guest chunks it is net of
    /// ([`engine::CapacityUpdate::guest_chunks`]): those the guest holds
    /// open, or the reserve kept for it where that is more.
    fn stated_kv(&self) -> (u32, u32) {
        self.kv_shape.map_or((0, 0), |kv| {
            // One walk of the open chunks for both tallies: the target is
            // asked after every batch a shard applies, and a pool's open
            // chunks run to tens of thousands.
            let (guest, slack) = self.open_chunk_tallies(kv.id);
            let netted = guest.max(self.guest_reserve_chunks());
            let capacity = self.safe_state_chunks_capacity().saturating_sub(netted);
            // Less what it gives as it is asked, the records packed. A record
            // is not given it ([`Self::alloc_device_slot`]): of one shape it
            // takes those free slots as they lie, of two a part could need a
            // chunk that only the other's give.
            let packs = match self.record_chunks_to_pack(self.committed_phys_limit())[..] {
                [(_, chunks)] if self.record_shapes.len() == 1 => chunks,
                _ => 0,
            };
            let slack = slack.saturating_sub(packs);
            let chunks = capacity.saturating_sub(slack + self.headroom_of(capacity));
            let pages =
                u32::try_from(u64::from(chunks).saturating_mul(u64::from(kv.slots_per_chunk)))
                    .unwrap_or(u32::MAX);
            (pages, netted)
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
        let (target_capacity_pages, guest_chunks) = self.stated_kv();
        ShardEvent::CapacityChanged {
            target_capacity_pages,
            guest_chunks,
            guest_open: self.guest_chunks_used(),
            refused_at: self.refused_at,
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
        let target = (
            self.target_kv_capacity_pages(),
            self.guest_chunks_used(),
            self.refused_at,
        );
        if self.reported_kv_target == Some(target) {
            return None;
        }
        self.reported_kv_target = Some(target);
        Some(self.capacity_event(self.last_pressure as f32, None))
    }

    fn take_free_logical_below(&mut self, phys_limit: u32) -> Option<u32> {
        // One outside the windows kept for a bind's runs, while there is one.
        let below = |l: u32| self.table.physical(l).filter(|&p| p < phys_limit);
        let mut free = self.free_logical.iter().copied();
        let kept = |p: u32| {
            self.windows
                .iter()
                .any(|&(at, len)| (at..at + len).contains(&p))
        };
        let chosen = free
            .clone()
            .find(|&l| below(l).is_some_and(|p| !kept(p)))
            .or_else(|| free.find(|&l| below(l).is_some()))?;
        self.free_logical.remove(&chosen);
        Some(chosen)
    }

    /// The segments state may take under the budget, of those the engine
    /// states and did not refuse.
    fn segments_wanted(&self) -> u32 {
        self.state_phys_limit()
            .div_ceil(self.segment_chunks.max(1))
            .min(self.max_segments)
            .min(self.refused_at.unwrap_or(u32::MAX))
    }

    /// The chunks the pool ends at where the device refused it a segment,
    /// the activation's among them.
    fn chunks_not_refused(&self) -> u32 {
        self.refused_at.map_or(u32::MAX, |at| {
            at.saturating_mul(self.segment_chunks)
                .saturating_add(self.max_reserved_top_chunks())
        })
    }

    /// Asks the device again for the segments it refused, which another
    /// program may have let go since: one at least, then more until `chunks`
    /// stand free, it refuses again or the budget ends. The pool states no
    /// more than what is backed after it, so nothing is promised that the
    /// next segment, not asked for, might be refused.
    pub fn back_more(
        &mut self,
        engine: &mut dyn DeviceDriver,
        chunks: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        let Some(at) = self.refused_at.take() else {
            return Ok(());
        };
        let budget = |this: &Self, engine: &dyn DeviceDriver| {
            this.compute_effective_budget_chunks(engine, this.last_pressure)
        };
        self.budget_chunks = budget(self, engine).0;
        let mut asked = false;
        while !asked || self.free_chunks_below_limit() < chunks {
            asked = true;
            if self.committed_segments >= self.segments_wanted()
                || engine.commit_segments(self.committed_segments + 1).is_err()
            {
                break;
            }
            self.committed_segments += 1;
        }
        let backed = self.committed_segments.max(at);
        self.refused_at = (backed < self.max_segments).then_some(backed);
        if backed > at {
            tracing::info!(
                "the device backs {backed} segments of the state pool, where it refused more \
                 than {at}"
            );
        }
        let (target, host_room) = budget(self, engine);
        self.apply_effective_budget(engine, target, self.last_pressure, host_room, events)
    }

    fn try_commit_more_segments(&mut self, engine: &mut dyn DeviceDriver) -> Result<bool> {
        if !self.supports_pool || self.facts.segments.growth == Growth::Fixed {
            return Ok(false);
        }
        if self.committed_segments >= self.segments_wanted() {
            return Ok(false);
        }
        let next = self.committed_segments + 1;
        if let Err(why) = engine.commit_segments(next) {
            // A segment is backed whole, and the budget may end inside one:
            // the card can lack the rest of it. The pool is then what is
            // backed, and says so ([`Self::target_kv_capacity_pages`]):
            // state takes back a loan or moves out for its room, where the
            // chunks stated and never backed would fail the request that
            // came to need them.
            let before = self.safe_state_chunks_capacity();
            self.refused_at = Some(self.committed_segments);
            self.budget_chunks = self.budget_chunks.min(self.chunks_not_refused());
            tracing::warn!(
                "the device backs no segment of the state pool past its {} ({why}): the pool \
                 holds {} chunks where {before} were stated",
                self.committed_segments,
                self.safe_state_chunks_capacity()
            );
            return Ok(false);
        }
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
        let max_segs = self.segments_wanted();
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

    /// Whether this load's pool packs records at all: what stands of
    /// [`Self::kv_pages_may_move`] from its load on.
    #[must_use]
    pub fn packs_records(&self) -> bool {
        self.is_initialized() && self.supports_tiers && !self.kv_moves_barred
    }

    /// `id` is bound to a program that computes its geometry on the device.
    pub fn note_device_geometry(&mut self, id: InstanceId) {
        self.device_geometry.insert(id);
    }

    /// Record chunks emptied into the others' free slots so far.
    #[must_use]
    pub fn record_chunks_relocated(&self) -> u64 {
        self.record_chunks_relocated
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
        !self.growing_records && self.kv_pages_may_move_between_frames()
    }

    /// [`Self::kv_pages_may_move`], but for the frame being translated.
    fn kv_pages_may_move_between_frames(&self) -> bool {
        self.supports_tiers && !self.kv_moves_barred && self.device_geometry.is_empty()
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

    /// A free slot of `meta` in an open chunk below `limit` other than
    /// `except`, the fullest such chunk first, so a move fills holes and
    /// never opens a chunk.
    fn take_slot_in_open_chunk(&mut self, meta: ShapeMeta, limit: u32, except: u32) -> Option<u32> {
        let logical = self
            .non_full_chunks
            .get(&meta.id)?
            .iter()
            .copied()
            .filter(|&l| l != except && self.table.physical(l).is_some_and(|p| p < limit))
            .filter_map(|l| {
                let chunk = self.open_chunks.get(&l)?;
                (chunk.pinned_run.is_none() && !chunk.free_indices.is_empty())
                    .then_some((chunk.free_indices.len(), l))
            })
            .min()?
            .1;
        let chunk = self.open_chunks.get_mut(&logical)?;
        let slot = chunk.alloc_one(logical)?;
        if chunk.free_indices.is_empty()
            && let Some(set) = self.non_full_chunks.get_mut(&meta.id)
        {
            set.remove(&logical);
        }
        Some(slot)
    }

    /// Empties chunk `victim` of a record shape into free slots of that
    /// shape's other chunks below `limit`, on the device, and gives the
    /// chunk back: each record with pieces in it, pinned or unpinned on the
    /// device, keeps its id, its state and its place in the eviction order,
    /// at new slots ([`DeviceDriver::move_record`]: ordered behind every
    /// fire submitted, ahead of every later one, which names the new
    /// pieces). The old slots go back as the moves return: the engine's
    /// stream orders every later write into them behind the copies, and
    /// [`DeviceDriver::settle_copies`] waits only for moves between tiers. `false`, with nothing moved, where the others have not the
    /// room or a slot of the chunk is none a record holds.
    fn relocate_record_chunk(
        &mut self,
        engine: &mut dyn DeviceDriver,
        victim: u32,
        limit: u32,
    ) -> Result<bool> {
        let Some(meta) = self
            .open_chunks
            .get(&victim)
            .filter(|chunk| chunk.pinned_run.is_none())
            .and_then(|chunk| {
                self.record_shapes
                    .iter()
                    .copied()
                    .find(|m| m.id == chunk.shape)
            })
        else {
            return Ok(false);
        };
        let live = self.open_chunks[&victim].slots_per_chunk as usize
            - self.open_chunks[&victim].free_indices.len();
        let spc = meta.slots_per_chunk.max(1);
        let in_victim = |pieces: &RecordPieces| {
            pieces
                .iter()
                .filter(|(shape, _)| *shape == meta.id)
                .flat_map(|(_, slots)| slots)
                .filter(|&&slot| slot / spc == victim)
                .count()
        };
        let movers: Vec<(u32, RecordPieces, usize)> = self
            .records
            .iter()
            .filter_map(|(&id, state)| match state {
                RecordState::Pinned { pieces } | RecordState::UnpinnedResident { pieces, .. } => {
                    let n = in_victim(pieces);
                    (n > 0).then(|| (id, pieces.clone(), n))
                }
                RecordState::Swapped { .. } => None,
            })
            .collect();
        // Every live slot of it is a record's piece the pool knows.
        if live == 0 || movers.iter().map(|(_, _, n)| n).sum::<usize>() != live {
            return Ok(false);
        }
        let room: usize = self.non_full_chunks.get(&meta.id).map_or(0, |set| {
            set.iter()
                .filter(|&&l| l != victim && self.table.physical(l).is_some_and(|p| p < limit))
                .filter_map(|l| self.open_chunks.get(l))
                .filter(|chunk| chunk.pinned_run.is_none())
                .map(|chunk| chunk.free_indices.len())
                .sum()
        });
        if room < live {
            return Ok(false);
        }
        // Out of the chunks a slot is taken from, so none of its own is.
        let listed = self
            .non_full_chunks
            .get_mut(&meta.id)
            .is_some_and(|set| set.remove(&victim));
        let mut moved: Vec<(u32, RecordPieces, RecordPieces)> = Vec::with_capacity(movers.len());
        let mut short = false;
        'records: for (id, from, _) in movers {
            let mut to = from.clone();
            for (shape, slots) in &mut to {
                if *shape != meta.id {
                    continue;
                }
                for slot in slots.iter_mut().filter(|slot| **slot / spc == victim) {
                    match self.take_slot_in_open_chunk(meta, limit, victim) {
                        Some(new) => *slot = new,
                        None => {
                            short = true;
                            moved.push((id, from, to));
                            break 'records;
                        }
                    }
                }
            }
            moved.push((id, from, to));
        }
        let new_slots = |from: &RecordPieces, to: &RecordPieces| -> Vec<u32> {
            from.iter()
                .zip(to)
                .flat_map(|((_, a), (_, b))| a.iter().zip(b))
                .filter(|(a, b)| a != b)
                .map(|(_, &b)| b)
                .collect()
        };
        let undo = |this: &mut Self, moved: &[(u32, RecordPieces, RecordPieces)]| {
            for (_, from, to) in moved {
                for slot in new_slots(from, to) {
                    this.free_device_slot(meta, slot);
                }
            }
            if listed {
                this.non_full_chunks
                    .entry(meta.id)
                    .or_default()
                    .insert(victim);
            }
        };
        if short {
            undo(self, &moved);
            return Ok(false);
        }
        // Each record the engine moved is moved: it names the new pieces and
        // forgot the old, so it stays moved whatever a later one answers.
        let mut done = 0;
        let mut failed = None;
        for (_, from, to) in &moved {
            // (a grown ring padded, as every fire names the record)
            let (from, to) = (self.padded(from), self.padded(to));
            match engine.move_record(self.device_domain, &from, &to) {
                Ok(()) => done += 1,
                Err(err) => {
                    failed = Some(err);
                    break;
                }
            }
        }
        // Moves between tiers land first; the moves within the device are
        // ordered by the engine's stream, not waited for.
        let settled = if done > 0 {
            engine.settle_copies()
        } else {
            Ok(())
        };
        let rest = moved.split_off(done);
        if failed.is_some() || settled.is_err() {
            undo(self, &rest);
        }
        let pieces = moved.len();
        for (id, from, to) in moved {
            let old: Vec<(ShapeId, u32)> = from
                .iter()
                .zip(&to)
                .flat_map(|((shape, a), (_, b))| {
                    a.iter()
                        .zip(b)
                        .filter(|(a, b)| a != b)
                        .map(|(&a, _)| (*shape, a))
                })
                .collect();
            let state = match self.records.remove(&id) {
                Some(RecordState::Pinned { .. }) => RecordState::Pinned { pieces: to },
                Some(RecordState::UnpinnedResident { mode, tick, .. }) => {
                    RecordState::UnpinnedResident {
                        pieces: to,
                        mode,
                        tick,
                    }
                }
                other => unreachable!("a record moved on the device was {other:?}"),
            };
            self.records.insert(id, state);
            // Its old slots go back only once the copy has read them.
            if settled.is_ok() {
                for (shape, slot) in old {
                    if let Some(&shape_meta) = self.shapes_by_id.get(&shape) {
                        self.free_device_slot(shape_meta, slot);
                    }
                }
            }
        }
        settled?;
        if let Some(err) = failed {
            // An engine that cannot move a record keeps its chunks as they
            // lie: nothing more moves, and the pool says no as before.
            return match err {
                Error::Unsupported { .. } => Ok(false),
                err => Err(err),
            };
        }
        self.record_chunks_relocated += 1;
        tracing::debug!(
            target: "shard::vm_pool",
            chunk = victim,
            slots = live,
            records = pieces,
            relocated = self.record_chunks_relocated,
            "vm_pool: a record chunk emptied into the others' free slots"
        );
        Ok(true)
    }

    /// The chunks of `shape` below `limit` that a pack takes part in, with
    /// the free slots of each.
    fn packable_chunks(
        &self,
        shape: ShapeId,
        limit: u32,
    ) -> impl Iterator<Item = (usize, u32)> + '_ {
        let chunks = self.non_full_chunks.get(&shape).into_iter().flatten();
        chunks.filter_map(move |&logical| {
            let below = self.table.physical(logical).is_some_and(|p| p < limit);
            let chunk = self.open_chunks.get(&logical)?;
            (below && chunk.pinned_run.is_none()).then_some((chunk.free_indices.len(), logical))
        })
    }

    /// The record shapes whose free slots below `limit` add up to whole
    /// chunks, and to how many: what [`Self::free_chunk_by_packing_records`]
    /// frees one after another, and so what the stated target counts on
    /// ([`Self::stated_kv`]). None where nothing may move.
    fn record_chunks_to_pack(&self, limit: u32) -> Vec<(ShapeId, u32)> {
        if !self.kv_pages_may_move_between_frames() {
            return Vec::new();
        }
        (self.record_shapes.iter())
            .filter_map(|meta| {
                let free: usize = (self.packable_chunks(meta.id, limit)).map(|(n, _)| n).sum();
                let chunks = free as u32 / meta.slots_per_chunk.max(1);
                (chunks > 0).then_some((meta.id, chunks))
            })
            .collect()
    }

    /// Frees one whole chunk below `limit` where a record shape's free
    /// slots lie scattered over its chunks (a parked record leaves its
    /// slots, not its chunks): the emptiest chunk of that shape is emptied
    /// into the others ([`Self::relocate_record_chunk`]). The runtime
    /// counts records as if packed, so room it grants kv is there only once
    /// the records are packed. Never into the victim, and only where the
    /// others' free slots hold all of it: each move wins a whole chunk.
    fn free_chunk_by_packing_records(
        &mut self,
        engine: &mut dyn DeviceDriver,
        limit: u32,
    ) -> Result<bool> {
        if !self.kv_pages_may_move() {
            return Ok(false);
        }
        // (not of a shape that gives none: its chunks, the emptier, were all
        // that was tried)
        let shapes = self.record_chunks_to_pack(limit);
        let mut victims: Vec<(usize, u32)> = (shapes.iter())
            .flat_map(|&(shape, _)| self.packable_chunks(shape, limit))
            .collect();
        // The emptiest first: the fewest pieces to move.
        victims.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for (_, victim) in victims.into_iter().take(4) {
            if self.relocate_record_chunk(engine, victim, limit)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn is_record_shape(&self, shape: ShapeId) -> bool {
        self.record_shapes.iter().any(|meta| meta.id == shape)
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
        // Records' free slots that add up to a chunk give it first: a pack
        // loses nothing, where reclaiming moves or drops idle state. Not for a
        // record: a take for one moves no record, for who takes may hold the
        // places of others (a return holds those it brings back).
        if !self.is_record_shape(meta.id)
            && self.free_chunk_by_packing_records(engine, self.committed_phys_limit())?
            && let Some(slot) = self.try_alloc_slot_below(meta, self.committed_phys_limit())
        {
            return Ok(slot);
        }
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
        // A chunk lent to the engine's weight caches is state's room: taken
        // back before any page is evicted (the atoms in it are filled again
        // on their next read).
        if self
            .lent
            .keys()
            .any(|&l| self.table.physical(l).is_some_and(|p| p < limit))
            && self.open_for_state(engine, prefer_shape, 1, events)?
            && satisfied(self)
        {
            return Ok(true);
        }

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
        // Records go one at a time: what one leaves lies scattered over the
        // chunks of others, and may be a chunk once those are packed (not
        // for a record, as in [`Self::alloc_device_slot`]).
        let packs = !prefer_shape.is_some_and(|shape| self.is_record_shape(shape));
        while self.give_up_oldest_record(engine, UnpinMode::Droppable, events)? {
            if satisfied(self)
                || (packs && self.free_chunk_by_packing_records(engine, limit)? && satisfied(self))
            {
                return Ok(true);
            }
        }
        self.take_landed(events);
        if satisfied(self) {
            return Ok(true);
        }
        // Room was wanted faster than idle pages leave
        // ([`Self::move_idle_ahead`]): the oldest is dropped, and no fire
        // waits for a copy. A load that lends its room to experts computes a
        // prefix again at many times the copy's cost, and waits, but for no
        // late one.
        let drops = self.named.is_empty() || self.copies_late(events);
        while drops
            && let Some((_, kind, id, slot, shape)) =
                self.next_eviction_page(UnpinMode::Movable, prefer_shape, None)
        {
            self.remove_page_state(kind, id);
            self.free_device_slot(shape, slot);
            Self::push_evicted(events, kind, id);
            if satisfied(self) {
                return Ok(true);
            }
        }
        if self.land_all(engine, events)? && satisfied(self) {
            return Ok(true);
        }
        while self.move_oldest_idle(engine, prefer_shape, None, events)? {
            if satisfied(self) {
                return Ok(true);
            }
        }
        while self.give_up_oldest_record(engine, UnpinMode::Movable, events)? {
            if satisfied(self)
                || (packs && self.free_chunk_by_packing_records(engine, limit)? && satisfied(self))
            {
                return Ok(true);
            }
        }
        while let Some((_, kind, id, ..)) =
            self.next_eviction_page(UnpinMode::Preserve, prefer_shape, None)
        {
            if !self.swap_out_page(engine, kind, id, events)? {
                break;
            }
            if satisfied(self) {
                return Ok(true);
            }
        }
        while self.give_up_oldest_record(engine, UnpinMode::Preserve, events)? {
            if satisfied(self)
                || (packs && self.free_chunk_by_packing_records(engine, limit)? && satisfied(self))
            {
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
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let Some(PageState::UnpinnedResident {
            device_slot, tick, ..
        }) = self.page_get(kind, id)
        else {
            return Ok(false);
        };
        let shape = self.shape_for_kind(kind)?;
        if !self.supports_tiers {
            return Ok(false);
        }
        // Work set aside comes before idle cache on the host.
        let (dst, tier_slot) = if let Some(s) = self.host_slot(shape, u64::MAX, events) {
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
                mode: UnpinMode::Preserve,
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

    /// Moves an unpinned record below the device; whether a tier had room:
    /// the host, idle cache there giving way (to an idle record, only what
    /// was used before it), else the disk for work set aside.
    fn swap_out_record(
        &mut self,
        engine: &mut dyn DeviceDriver,
        id: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let (pieces, mode, tick) = match self.records.get(&id) {
            Some(RecordState::UnpinnedResident { pieces, mode, tick })
                if *mode != UnpinMode::Droppable =>
            {
                (pieces.clone(), *mode, *tick)
            }
            _ => return Ok(false),
        };
        if !self.supports_tiers {
            return Ok(false);
        }
        let idle = mode == UnpinMode::Movable;
        let before = if idle { tick } else { u64::MAX };
        let placed = loop {
            let host = self.host_tier.alloc_pieces(&self.shapes_by_id, &pieces);
            if host.is_some() || !self.drop_oldest_below(before, events) {
                break host.map(|dst| (MemoryDomain::HostPinned, dst));
            }
        };
        let placed = placed.or_else(|| {
            let dst = (!idle)
                .then(|| self.disk_tier.alloc_pieces(&self.shapes_by_id, &pieces))
                .flatten()?;
            Some((MemoryDomain::LocalDisk, dst))
        });
        let Some((domain, dst_pieces)) = placed else {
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
                mode,
                tick,
            },
        );
        if idle {
            self.idle_below.insert((tick, PageKind::Record, id));
        }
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
        let lacking = u32::try_from(fresh)
            .unwrap_or(u32::MAX)
            .saturating_sub(self.slots_free_for(shape));
        if lacking > 0 && !self.lent.is_empty() {
            let chunks = lacking.div_ceil(shape.slots_per_chunk.max(1));
            self.open_for_state(engine, Some(shape.id), chunks, events)?;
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
        self.move_idle_ahead(engine, shape, events)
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
                    PageState::Pinned { device_slot } => self.set_page_state(
                        kind,
                        lid,
                        PageState::UnpinnedResident {
                            device_slot,
                            mode,
                            tick,
                        },
                    ),
                    // Idle state said to be movable was not used again: it
                    // keeps its age.
                    PageState::UnpinnedResident {
                        device_slot,
                        tick: since,
                        ..
                    } => self.set_page_state(
                        kind,
                        lid,
                        PageState::UnpinnedResident {
                            device_slot,
                            mode,
                            tick: if mode == UnpinMode::Movable {
                                since
                            } else {
                                tick
                            },
                        },
                    ),
                    PageState::Swapped {
                        domain, tier_slot, ..
                    } if mode == UnpinMode::Droppable => {
                        let shape = self.shape_for_kind(kind)?;
                        self.remove_page_state(kind, lid);
                        self.free_tier_slot(domain, shape.slots_per_chunk, tier_slot);
                    }
                    PageState::Swapped {
                        domain,
                        tier_slot,
                        tick,
                        ..
                    } => self.set_page_state(
                        kind,
                        lid,
                        PageState::Swapped {
                            domain,
                            tier_slot,
                            mode,
                            tick,
                        },
                    ),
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
        // Up behind a late copy, idle pages would hold the lane as long as it
        // does: they stay where they are, and what asked computes its rows.
        let idle_only = |this: &Self| {
            pages.iter().all(|&lid| {
                !matches!(this.page_get(kind, lid),
                    Some(PageState::Swapped { mode, .. }) if !mode.is_idle())
            })
        };
        if any_swapped && self.copies_late(events) && idle_only(self) {
            return Err(Error::Exhausted {
                resource: "copies from the host behind a late one",
                wanted: 1,
                available: 0,
            });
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
                    ..
                } => swapped.push((lid, domain, tier_slot, tick)),
            }
        }

        let idle = self.no_idle_below(kind, pages);
        let mut allocated = Vec::with_capacity(swapped.len());
        let rollback = |this: &mut Self,
                        allocated: Vec<(u32, MemoryDomain, u32, u64, u32)>,
                        flipped: Vec<(u32, PageState)>| {
            this.wait_below(kind, &idle, UnpinMode::Movable);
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
            Ok(())
        })();
        // What was sent lands first, all of it or not: the slots of a pin that
        // failed go back for anyone to write.
        let settled = engine.settle_copies();
        if let Err(err) = copy_res.and(settled) {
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
        let copied = (|| -> Result<()> {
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
            Ok(())
        })();
        // (landed first, all of it or not, as a pin that fails)
        let settled = engine.settle_copies();
        copied.and(settled)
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
        // What the growth lacks of free room is taken back from the weight
        // caches' loan in one give-back, as a record's pieces are.
        let lacking = (want - have)
            .saturating_sub(self.slots_free_for(meta))
            .div_ceil(meta.slots_per_chunk.max(1));
        if lacking > 0 && !self.lent.is_empty() {
            self.open_for_state(engine, Some(meta.id), lacking, events)?;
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
            self.open_for_state(
                engine,
                self.record_shapes.first().map(|m| m.id),
                lacking,
                events,
            )?;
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
                    RecordState::Pinned { pieces } => {
                        self.records
                            .insert(id, RecordState::UnpinnedResident { pieces, mode, tick });
                    }
                    // (as a page's, in [`Self::unpin_pages`])
                    RecordState::UnpinnedResident {
                        pieces,
                        tick: since,
                        ..
                    } => {
                        let tick = if mode == UnpinMode::Movable {
                            since
                        } else {
                            tick
                        };
                        self.records
                            .insert(id, RecordState::UnpinnedResident { pieces, mode, tick });
                    }
                    RecordState::Swapped {
                        domain,
                        pieces,
                        tick: pt,
                        ..
                    } => {
                        if mode == UnpinMode::Droppable {
                            self.free_record_tier_pieces(domain, pieces);
                        } else {
                            self.records.insert(
                                id,
                                RecordState::Swapped {
                                    domain,
                                    pieces,
                                    mode,
                                    tick: pt,
                                },
                            );
                            if mode == UnpinMode::Movable {
                                self.idle_below.insert((pt, PageKind::Record, id));
                            }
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

        let idle = self.no_idle_below(PageKind::Record, records);
        let mut allocated: Vec<(u32, MemoryDomain, RecordPieces, RecordPieces)> =
            Vec::with_capacity(swapped.len());
        let rollback = |this: &mut Self,
                        allocated: Vec<(u32, MemoryDomain, RecordPieces, RecordPieces)>,
                        flipped: Vec<(u32, RecordState)>| {
            this.wait_below(PageKind::Record, &idle, UnpinMode::Movable);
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
            Ok(())
        })();
        // What was sent lands first, all of it or not: the slots of a pin that
        // failed go back for anyone to write.
        let copy_res = if self.supports_tiers {
            let settled = engine.settle_copies();
            copy_res.and(settled)
        } else {
            copy_res
        };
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
        // Refused for room, the rung says so: the fires asking it fit the
        // one standing apart, and go so rather than wait for the room.
        self.evacuate_above(engine, new_limit, events)
            .map_err(|err| match err {
                Error::Exhausted {
                    wanted, available, ..
                } => Error::Exhausted {
                    resource: engine::error::FIRE_RUNG,
                    wanted,
                    available,
                },
                err => err,
            })?;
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
            let reading = || {
                if engine.idle_only_yield()
                    && !matches!(source, engine::pressure::Source::File(_))
                    && !engine::pressure::Source::macos_warns()?
                {
                    return Ok(0.0);
                }
                source
                    .sample_beside(|| engine.own_memory_in_use())
                    .map(|sample| sample.pressure)
            };
            match reading() {
                Ok(pressure) => {
                    self.last_pressure_failed = false;
                    self.last_pressure = pressure.clamp(0.0, 1.0);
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
    /// `budget_device`, else the pool less the held weights; no more than
    /// the device backs where it refused a segment.
    fn hard_budget_chunks(&self) -> u32 {
        let backed = self.chunks_not_refused().max(self.floor_chunks());
        self.stated_budget_chunks().min(backed)
    }

    /// The chunks no rung lends to state.
    fn least_top_chunks(&self) -> u32 {
        let first = self.facts.act_chunks.first().map_or(0, |&(_, c)| c);
        first.max(self.facts.act_span_chunks.unwrap_or(0))
    }

    /// The least a pool runs at, the device refusing it more or no context
    /// promised: its reserved chunks, the narrowest rung's and one of state.
    fn floor_chunks(&self) -> u32 {
        (self.reserved_chunks.len() as u32 + self.least_top_chunks() + 1)
            .min(self.facts.total_chunks)
    }

    /// The least any budget leaves the pool, whoever sets it (a yield to the
    /// system's pressure, the host's room, a policy, a lease that lapsed):
    /// what the load promised, one lane at the full `max_context` (its kv, its
    /// record and the one a copy lands in, a page of each buffer) beside the
    /// reserved chunks, the widest rung's, the guests' and one more of each of
    /// theirs, and what is kept of the kv for slack. Under it no request is
    /// served, and with nothing to run nothing would raise the budget again.
    ///
    /// The host may have less than this: the pool asks for it all the same,
    /// and only a segment the device refuses ends it sooner
    /// ([`Self::hard_budget_chunks`]).
    fn promised_chunks(&self) -> u32 {
        let bare = self.floor_chunks();
        let (Some(kv), 1..) = (self.kv_shape, self.promised_context) else {
            return bare;
        };
        let pages = self
            .promised_context
            .div_ceil(self.facts.page_tokens().max(1));
        let kv = pages.div_ceil(kv.slots_per_chunk);
        let records: u32 = (self.record_shapes.iter())
            .map(|m| m.pieces.saturating_mul(2).div_ceil(m.slots_per_chunk))
            .sum();
        let one = |shape: Option<ShapeMeta>| u32::from(shape.is_some());
        [
            self.reserved_chunks.len() as u32,
            self.max_reserved_top_chunks(),
            kv,
            self.headroom_of(u32::MAX),
            records,
            one(self.rs_buf_shape) + one(self.win_buf_shape),
            self.guest_chunks_used(),
            one(self.instance_shape) + one(self.channel_shape) + one(self.adapter_shape),
        ]
        .into_iter()
        .fold(0, u32::saturating_add)
        .clamp(bare, self.facts.total_chunks.max(bare))
    }

    /// [`Self::hard_budget_chunks`] of a device that refuses no segment.
    fn stated_budget_chunks(&self) -> u32 {
        let (chunk_bytes, max_chunks) = (self.facts.chunk_bytes.max(1), self.facts.total_chunks);
        let bare = self.floor_chunks();
        let held = u32::try_from(self.facts.held_bytes.div_ceil(chunk_bytes)).unwrap_or(0);
        let whole = max_chunks.saturating_sub(held).clamp(bare, max_chunks);
        match self.base_device_bytes {
            Some(bytes) => u32::try_from(bytes / chunk_bytes)
                .unwrap_or(max_chunks)
                .clamp(self.promised_chunks().min(whole), max_chunks),
            None => whole,
        }
    }

    /// The longest run of adjacent chunks state may ever take: within one
    /// buffer, past every chunk held for the load's life (the engine's own, and
    /// weights it doesn't stream) and below the narrowest rung's. No room given
    /// back makes a longer one.
    fn longest_run(&self) -> u32 {
        let limit = (self.stated_budget_chunks()).saturating_sub(self.least_top_chunks());
        let state = (0..limit)
            .filter(|&phys| {
                let logical = self.table.logical(phys);
                logical.is_some_and(|logical| !self.reserved_chunks.contains(&logical))
            })
            .collect();
        let runs = self.stretches_of(&state);
        runs.into_iter().map(|(_, len)| len).max().unwrap_or(0)
    }

    fn compute_effective_budget_chunks(
        &self,
        engine: &dyn DeviceDriver,
        pressure: f64,
    ) -> (u32, Option<i64>) {
        let (chunk_bytes, max_chunks) = (self.facts.chunk_bytes.max(1), self.facts.total_chunks);
        let hard_chunks = self.hard_budget_chunks();
        let min_floor = self.promised_chunks().min(hard_chunks);
        let floor_bytes = u64::from(min_floor).saturating_mul(chunk_bytes);
        let ceiling_bytes = u64::from(hard_chunks).saturating_mul(chunk_bytes);
        let pressure = if engine.idle_only_yield() {
            0.0
        } else {
            pressure
        };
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
        // The budget stands whether or not the pool is down to it yet.
        let reclaimed = self.reclaim_to_budget(engine, events);
        self.reclaim_due = (reclaimed.is_err()).then(|| Again::after(self.reclaim_due));
        events.push(self.capacity_event(pressure as f32, host_room));
        reclaimed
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
        if !self.initialized || (self.yield_ratio <= 0.0 && engine.host_room().is_none()) {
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
    /// once where the device's memory is past what the host can give it, or
    /// the budget under what the load promised ([`Self::promised_chunks`]).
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
        let over = host_room.is_some_and(|room| room < 0)
            || self.budget_chunks < self.promised_chunks().min(self.hard_budget_chunks());
        let due = self.reclaim_due.as_mut().map(Again::tick);
        // A refused reclaim is not tried before its time; a budget that
        // grows moves nothing.
        if due == Some(false) && target_chunks <= self.budget_chunks {
            return Ok(false);
        }
        if due != Some(true)
            && (target_chunks == self.budget_chunks
                || (target_chunks.abs_diff(self.budget_chunks) < self.budget_step() && !over))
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

    pub(crate) fn idle_pressure(
        &mut self,
        engine: &mut dyn DeviceDriver,
        release: &dyn Fn() -> bool,
    ) -> Option<(f64, bool)> {
        let elastic = self.supports_pool && self.facts.segments.growth != Growth::Fixed;
        let poll = elastic && self.committed_segments > 1 && self.yield_ratio > 0.0;
        if !poll || !engine.idle_only_yield() {
            return None;
        }
        let pressure = self.sample_pressure(engine, true);
        let done = pressure > 0.0 && release() && self.release_tail(engine, self.segment_chunks);
        Some((pressure, done))
    }

    fn reclaim_to_budget(
        &mut self,
        engine: &mut dyn DeviceDriver,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        let target_limit = self.state_phys_limit();
        self.take_landed(events);
        if self.has_open_chunk_at_or_above(target_limit) {
            self.land_all(engine, events)?;
        }
        self.give_up_oldest(engine, target_limit, events)?;
        if self.has_open_chunk_at_or_above(target_limit)
            || self
                .lent
                .keys()
                .any(|&l| self.table.physical(l).is_some_and(|p| p >= target_limit))
        {
            match self.evacuate_above(engine, target_limit, events) {
                // (no room below: what lies above keeps its segments)
                Ok(()) | Err(Error::Exhausted { .. }) => {}
                Err(refused) => return Err(refused),
            }
        }
        self.release_tail(engine, target_limit);
        Ok(())
    }

    fn release_tail(&mut self, engine: &mut dyn DeviceDriver, target_limit: u32) -> bool {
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
                if engine.release_segments(target).is_ok() {
                    self.committed_segments = target;
                    return true;
                }
            }
        }
        false
    }

    /// The chunks past `limit` that find no room below it, one lent to the
    /// engine's weight caches counted as room: what has to be emptied. Where
    /// the engine moves no chunk, every one past `limit`.
    fn chunks_past(&self, limit: u32) -> usize {
        let backed = self.committed_segments.saturating_mul(self.segment_chunks);
        let within = |l: &u32, end: u32| self.table.physical(*l).is_some_and(|p| p < end);
        let past = (self.open_chunks.keys())
            .filter(|l| !within(l, limit))
            .count();
        if past == 0 || !self.supports_pool {
            return past;
        }
        let room = (self.free_logical.iter())
            .chain(self.lent.keys())
            .filter(|l| within(l, limit.min(backed)))
            .count();
        past.saturating_sub(room)
    }

    /// Takes idle state off the device until what stays fits below `limit`,
    /// what was used longest ago first, pages and records alike: a chat's
    /// pages and the record they lead to were left one after the other, and
    /// each serves nobody without the other. Each goes as a fire's need
    /// sends it ([`Self::reclaim_all`]). Partly filled chunks are packed
    /// before anything goes, and nothing goes that the room is not short of.
    /// State set aside goes last, while a tier has room for it.
    fn give_up_oldest(
        &mut self,
        engine: &mut dyn DeviceDriver,
        limit: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<()> {
        if self.chunks_past(limit) == 0 {
            return Ok(());
        }
        let past = |this: &Self, slot: u32, spc: u32| {
            (this.table.physical(slot / spc)).is_some_and(|p| p >= limit)
        };
        let mut held: Vec<ChunkReclaim> = Vec::new();
        for mode in [
            UnpinMode::Droppable,
            UnpinMode::Movable,
            UnpinMode::Preserve,
        ] {
            held.extend(
                self.eviction_pages(mode)
                    // (a chunk that cannot move is emptied where it lies)
                    .filter(|&(.., slot, of)| {
                        self.supports_pool || past(self, slot, of.slots_per_chunk)
                    })
                    .map(|(tick, kind, id, ..)| (mode, tick, kind, id)),
            );
        }
        held.extend(self.records.iter().filter_map(|(&id, state)| match state {
            RecordState::UnpinnedResident { pieces, mode, tick }
                if self.supports_pool
                    || pieces.iter().any(|(shape, slots)| {
                        let spc = self.shapes_by_id[shape].slots_per_chunk;
                        slots.iter().any(|&slot| past(self, slot, spc))
                    }) =>
            {
                Some((*mode, *tick, PageKind::Record, id))
            }
            _ => None,
        }));
        held.sort_unstable_by_key(|&(mode, tick, kind, id)| (!mode.is_idle(), tick, kind, id));
        let mut held = held.into_iter().peekable();
        loop {
            let lacking = self.chunks_past(limit);
            if lacking == 0 {
                return Ok(());
            }
            if self.free_chunk_by_packing_kv(engine, u32::MAX)?
                || self.free_chunk_by_packing_records(engine, u32::MAX)?
            {
                continue;
            }
            let Some(first) = held.next() else {
                return Ok(());
            };
            let mut going = BTreeSet::from([first]);
            if first.2 != PageKind::Record {
                let spc = self.shape_for_kind(first.2)?.slots_per_chunk as usize;
                while going.len() < lacking.saturating_mul(spc)
                    && let Some(next) =
                        held.next_if(|of| (of.0, of.1, of.2) == (first.0, first.1, first.2))
                {
                    going.insert(next);
                }
            }
            if !self.reclaim_all(engine, going, events)? {
                return Ok(());
            }
        }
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
        if self.has_open_chunk_at_or_above(new_limit) {
            self.land_in_time(engine, events)?;
        }
        // A lent chunk past the limit is the activation's or gone: taken
        // back before anything moves.
        if self
            .lent
            .keys()
            .any(|&l| self.table.physical(l).is_some_and(|p| p >= new_limit))
        {
            self.give_back_lent(engine, 0, Some(new_limit))?;
        }
        // What finds room below is moved there, idle or not.
        let short = |this: &Self| {
            let lent = |l: &u32| this.table.physical(*l).is_some_and(|p| p < new_limit);
            this.has_open_chunk_at_or_above(new_limit)
                && (this.chunks_past(new_limit) > 0 || this.lent.keys().any(lent))
        };
        while short(self) {
            if let Some((_, kind, id, slot, shape)) =
                self.next_eviction_page(UnpinMode::Droppable, None, Some(new_limit))
            {
                self.remove_page_state(kind, id);
                self.free_device_slot(shape, slot);
                Self::push_evicted(events, kind, id);
                continue;
            }
            if self.move_oldest_idle(engine, None, Some(new_limit), events)? {
                continue;
            }
            if let Some((_, kind, id, ..)) =
                self.next_eviction_page(UnpinMode::Preserve, None, Some(new_limit))
                && self.swap_out_page(engine, kind, id, events)?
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
        // Still short once the moves on the device are made, with chunks
        // lent to the engine's weight caches below: those lacking are opened
        // as for any state, in the order and for the reason
        // [`Self::open_for_state`] gives (records packed, idle state past the
        // pool's share, the loan last), and what that emptied or opened
        // read again.
        if free_dsts.len() < to_move.len()
            && self
                .lent
                .keys()
                .any(|&l| self.table.physical(l).is_some_and(|p| p < new_limit))
        {
            let lacking = u32::try_from(to_move.len() - free_dsts.len()).unwrap_or(u32::MAX);
            self.open_for_state(engine, None, lacking, events)?;
            to_move.retain(|logical| self.open_chunks.contains_key(logical));
            free_dsts = collect_free_dsts(self);
        }
        // Pages on their way to the host free their slots as they land, and
        // the chunk of one is no chunk to move until then.
        if free_dsts.len() < to_move.len() && self.land_in_time(engine, events)? {
            to_move.retain(|logical| self.open_chunks.contains_key(logical));
            free_dsts = collect_free_dsts(self);
        }
        // Still short once the moves on the device are made: idle state
        // goes below the device for every chunk lacking, in this one call,
        // the chunks it opens chosen before anything is copied
        // ([`Self::idle_chunks_to_open`]). Where what is idle cannot open
        // them all, nothing goes and the refusal stands at once.
        if free_dsts.len() < to_move.len() {
            let committed = self.committed_segments.saturating_mul(self.segment_chunks);
            let lacking = to_move.len() - free_dsts.len();
            let opens = self.idle_chunks_to_open(new_limit, committed.min(new_limit), lacking);
            if opens.len() < lacking {
                return Err(Error::Exhausted {
                    resource: "chunks",
                    wanted: to_move.len() as u64,
                    available: (free_dsts.len() + opens.len()) as u64,
                });
            }
            let mut gone = HashSet::new();
            for (chunk, actions, relocate) in opens {
                let actions = actions
                    .into_iter()
                    .filter(|&(.., kind, id)| gone.insert((kind, id)))
                    .collect();
                self.reclaim_all(engine, actions, events)?;
                if relocate {
                    let below = committed.min(new_limit);
                    if !self.relocate_kv_chunk(engine, chunk, below)? {
                        self.relocate_record_chunk(engine, chunk, below)?;
                    }
                }
            }
            // A record's pieces lie in more than one chunk: what went may
            // have emptied a chunk above as well.
            to_move.retain(|logical| self.open_chunks.contains_key(logical));
            free_dsts = collect_free_dsts(self);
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
        } else if self.free_chunk_by_packing_records(engine, self.committed_phys_limit())?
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
            if start % self.run_chunks > self.run_chunks - run {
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
            let Some(bytes) = usable.then(|| self.chunk_reclaim_cost(&actions)).flatten() else {
                continue;
            };
            let cost = (bytes, loans);
            if best.as_ref().is_none_or(|(_, _, old)| cost < *old) {
                best = Some((start, actions, cost));
                if cost == ([0; 3], 0) {
                    break;
                }
            }
        }
        best
    }

    fn chunk_reclaim_cost(&self, actions: &BTreeSet<ChunkReclaim>) -> Option<ReclaimCost> {
        let mut cost = [0; 3];
        let mut tiers = None;
        for &(mode, _, kind, id) in actions {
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
            cost[cost_at(mode)] += bytes;
            if !mode.is_idle() {
                if !self.supports_tiers {
                    return None;
                }
                let tiers = tiers.get_or_insert_with(|| self.tiers_for_set_aside());
                tiers
                    .iter_mut()
                    .find_map(|tier| tier.alloc_pieces(&self.shapes_by_id, pieces))?;
            }
        }
        Some(cost)
    }

    /// The tiers below as work set aside finds them: the idle cache on the
    /// host gives way to it ([`Self::host_slot`]).
    fn tiers_for_set_aside(&self) -> [TierPool; 2] {
        let mut host = self.host_tier.clone();
        for &(tick, kind, id) in &self.idle_below {
            if kind == PageKind::Record {
                if let Some(RecordState::Swapped {
                    pieces,
                    mode: UnpinMode::Movable,
                    tick: at,
                    ..
                }) = self.records.get(&id)
                    && *at == tick
                {
                    host.free_pieces(&self.shapes_by_id, pieces.clone());
                }
            } else if let Some(PageState::Swapped {
                tier_slot,
                mode: UnpinMode::Movable,
                tick: at,
                ..
            }) = self.page_get(kind, id)
                && at == tick
                && let Ok(shape) = self.shape_for_kind(kind)
            {
                host.free_slot(shape.slots_per_chunk, tier_slot);
            }
        }
        [host, self.disk_tier.clone()]
    }

    /// The chunks idle state keeps from being free, up to `wanted` of
    /// them, each with what goes below the device for it, chosen one at a
    /// time, the cheapest next ([`ReclaimCost`]): one at or past
    /// `limit` that then empties and needs no move, or one below `below`
    /// whose live slots move into free slots of its shape there (`true`:
    /// relocated after), counting as room the idle slots of other chunks,
    /// the most first, whose state then goes too. Read before anything
    /// goes, so a move copies out only what opens its chunks, and none where
    /// they cannot all open.
    ///
    /// Each choice reads the other chunks of a shape once, ranked, with
    /// running sums of their idle slots and of their pages' bytes, so a
    /// candidate's cost is a bound read from sums: exact for pages, and
    /// low only by the records it shares with others, whose bytes count
    /// once. Candidates are costed exactly (and the tiers asked) in the
    /// order of their bounds, until a bound passes the best cost found.
    fn idle_chunks_to_open(
        &self,
        limit: u32,
        below: u32,
        wanted: usize,
    ) -> Vec<(u32, Vec<ChunkReclaim>, bool)> {
        let movable = |shape: ShapeId| {
            self.kv_pages_may_move()
                && (self.kv_shape.is_some_and(|kv| kv.id == shape)
                    || self.record_shapes.iter().any(|m| m.id == shape))
        };
        let below_it = |logical: u32| self.table.physical(logical).is_some_and(|p| p < below);
        let open = |logical: &u32| {
            self.open_chunks
                .get(logical)
                .filter(|chunk| chunk.pinned_run.is_none())
        };
        // Each chunk's idle slots, by what frees them, and the chunks each
        // action frees slots in.
        let mut idle: HashMap<u32, Vec<ChunkReclaim>> = self
            .chunk_reclaim_actions()
            .into_iter()
            .filter(|(logical, _)| open(logical).is_some())
            .collect();
        let mut frees_in: HashMap<ChunkReclaim, Vec<u32>> = HashMap::new();
        for (&logical, held) in &idle {
            for &action in held {
                let chunks = frees_in.entry(action).or_default();
                if !chunks.contains(&logical) {
                    chunks.push(logical);
                }
            }
        }
        let mut room: HashMap<ShapeId, usize> = HashMap::new();
        for (&logical, chunk) in &self.open_chunks {
            if chunk.pinned_run.is_none() && below_it(logical) {
                *room.entry(chunk.shape).or_default() += chunk.free_indices.len();
            }
        }
        // The bytes of the pages held, and whether records are among them, to
        // be counted once.
        let page_bytes = |held: &[ChunkReclaim]| {
            let (mut cost, mut records): (ReclaimCost, _) = ([0; 3], false);
            for &(mode, _, kind, _) in held {
                if kind == PageKind::Record {
                    records = true;
                    continue;
                }
                cost[cost_at(mode)] += self
                    .shape_for_kind(kind)
                    .map_or(0, |meta| self.shapes_by_id[&meta.id].slot_bytes);
            }
            (cost, records)
        };
        let record_bytes = |id: u32| -> u64 {
            match self.records.get(&id) {
                Some(RecordState::UnpinnedResident { pieces, .. }) => pieces
                    .iter()
                    .map(|(shape, slots)| self.shapes_by_id[shape].slot_bytes * slots.len() as u64)
                    .sum(),
                _ => 0,
            }
        };
        let plus = |a: ReclaimCost, b: ReclaimCost| -> ReclaimCost {
            std::array::from_fn(|k| a[k] + b[k])
        };
        // What goes, live slots moved, the chunk.
        type Cost = (ReclaimCost, usize, u32);
        let mut opens = Vec::new();
        while opens.len() < wanted {
            // Per shape, the chunks below whose idle slots are room for
            // another's live ones: the most slots first, with running sums.
            #[derive(Default)]
            struct Ranked {
                order: Vec<u32>,
                at: HashMap<u32, usize>,
                slots: Vec<usize>,
                bytes: Vec<ReclaimCost>,
            }
            let mut ranked: HashMap<ShapeId, Ranked> = HashMap::new();
            let mut listed: Vec<(ShapeId, usize, u32)> = idle
                .iter()
                .filter(|&(&other, held)| !held.is_empty() && below_it(other))
                .filter_map(|(&other, held)| open(&other).map(|o| (o.shape, held.len(), other)))
                .collect();
            listed.sort_unstable_by_key(|&(_, slots, other)| std::cmp::Reverse((slots, other)));
            for (shape, slots, other) in listed {
                let r = ranked.entry(shape).or_insert_with(|| Ranked {
                    slots: vec![0],
                    bytes: vec![[0; 3]],
                    ..Ranked::default()
                });
                let (bytes, _) = page_bytes(&idle[&other]);
                r.at.insert(other, r.order.len());
                r.order.push(other);
                r.slots.push(r.slots[r.order.len() - 1] + slots);
                r.bytes.push(plus(r.bytes[r.order.len() - 1], bytes));
            }
            // Each candidate: its bound, and how many of the ranked it reads.
            let mut bounds: Vec<(Cost, usize)> = Vec::new();
            for (&logical, held) in &idle {
                let Some(chunk) = open(&logical) else {
                    continue;
                };
                let phys = self.table.physical(logical).unwrap_or(u32::MAX);
                if phys >= below && phys < limit {
                    continue;
                }
                let Some(live) = (chunk.slots_per_chunk as usize)
                    .checked_sub(chunk.free_indices.len() + held.len())
                else {
                    continue;
                };
                if live > 0 && (phys >= limit || !movable(chunk.shape)) {
                    continue;
                }
                // Its own free slots leave with it: no room for its live ones.
                let own = if below_it(logical) {
                    chunk.free_indices.len()
                } else {
                    0
                };
                let free = room
                    .get(&chunk.shape)
                    .copied()
                    .unwrap_or(0)
                    .saturating_sub(own);
                let short = live.saturating_sub(free);
                let (mut cost, records) = page_bytes(held);
                if records {
                    let ids: BTreeSet<(UnpinMode, u32)> = held
                        .iter()
                        .filter(|a| a.2 == PageKind::Record)
                        .map(|a| (a.0, a.3))
                        .collect();
                    for (mode, id) in ids {
                        cost[cost_at(mode)] += record_bytes(id);
                    }
                }
                let mut read = 0;
                if short > 0 {
                    let Some(r) = ranked.get(&chunk.shape) else {
                        continue;
                    };
                    // Read past itself, its own slots not counted.
                    let me = r.at.get(&logical).copied();
                    let without = |m: usize, sums: &[usize]| match me {
                        Some(p) if m > p => sums[m] - sums[p + 1] + sums[p],
                        _ => sums[m],
                    };
                    // The fewest read that make up the room it lacks.
                    let n = r.order.len();
                    if without(n, &r.slots) < short {
                        continue;
                    }
                    let (mut m, mut hi) = (0, n);
                    while m < hi {
                        let mid = (m + hi) / 2;
                        if without(mid, &r.slots) >= short {
                            hi = mid;
                        } else {
                            m = mid + 1;
                        }
                    }
                    cost = plus(
                        cost,
                        match me {
                            Some(p) if m > p => std::array::from_fn(|k| {
                                r.bytes[m][k] - r.bytes[p + 1][k] + r.bytes[p][k]
                            }),
                            _ => r.bytes[m],
                        },
                    );
                    read = m;
                }
                bounds.push(((cost, live, logical), read));
            }
            bounds.sort_unstable();
            let mut best: Option<(Cost, BTreeSet<ChunkReclaim>)> = None;
            for (bound, read) in bounds {
                if best.as_ref().is_some_and(|(key, _)| bound > *key) {
                    break;
                }
                let logical = bound.2;
                let mut actions: BTreeSet<ChunkReclaim> = idle[&logical].iter().copied().collect();
                if read > 0 {
                    let shape = self.open_chunks[&logical].shape;
                    for &other in ranked[&shape].order[..read]
                        .iter()
                        .filter(|&&o| o != logical)
                    {
                        actions.extend(idle[&other].iter().copied());
                    }
                }
                let Some(cost) = self.chunk_reclaim_cost(&actions) else {
                    continue;
                };
                let key = (cost, bound.1, logical);
                if best.as_ref().is_none_or(|(old, _)| key < *old) {
                    best = Some((key, actions));
                }
            }
            let Some(((_, live, logical), actions)) = best else {
                break;
            };
            let chunk = &self.open_chunks[&logical];
            if below_it(logical) {
                let left = room.entry(chunk.shape).or_default();
                *left = left.saturating_sub(chunk.free_indices.len());
            }
            idle.remove(&logical);
            // What goes frees its slots in the chunks that stay: room.
            let touched: BTreeSet<u32> = actions
                .iter()
                .flat_map(|action| frees_in.get(action).into_iter().flatten().copied())
                .collect();
            for other in touched {
                let Some(held) = idle.get_mut(&other) else {
                    continue;
                };
                let before = held.len();
                held.retain(|action| !actions.contains(action));
                if below_it(other) {
                    *room.entry(self.open_chunks[&other].shape).or_default() += before - held.len();
                }
            }
            let left = room.entry(chunk.shape).or_default();
            *left = left.saturating_sub(live);
            opens.push((logical, actions.into_iter().collect(), live > 0));
        }
        opens
    }

    fn chunk_reclaim_actions(&self) -> HashMap<u32, Vec<ChunkReclaim>> {
        let mut blockers: HashMap<u32, Vec<_>> = HashMap::new();
        for mode in [
            UnpinMode::Droppable,
            UnpinMode::Movable,
            UnpinMode::Preserve,
        ] {
            for (tick, kind, id, slot, shape) in self.eviction_pages(mode) {
                blockers
                    .entry(slot / shape.slots_per_chunk)
                    .or_default()
                    .push((mode, tick, kind, id));
            }
        }
        for (&id, state) in &self.records {
            let RecordState::UnpinnedResident { pieces, mode, tick } = state else {
                continue;
            };
            let action = (*mode, *tick, PageKind::Record, id);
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
            if start % self.run_chunks > self.run_chunks.saturating_sub(run) {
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
            self.move_chunks(engine, moves)?;
        }
        Ok(true)
    }

    fn move_chunks(&mut self, engine: &mut dyn DeviceDriver, moves: Vec<(u32, u32)>) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let evacuation = Evacuation { moves };
        engine.evacuate(&evacuation)?;
        self.table.apply(&evacuation)
    }

    /// The physical chunks free below `limit`.
    fn free_below(&self, limit: u32) -> BTreeSet<u32> {
        self.free_logical
            .iter()
            .filter_map(|&logical| self.table.physical(logical))
            .filter(|&phys| phys < limit)
            .collect()
    }

    /// Moves the loose chunks in `window` onto free ones outside it, those
    /// kept for a bind's other runs last. Nothing moves where chunks may not,
    /// or where one in the window stays put.
    fn clear_window(
        &mut self,
        engine: &mut dyn DeviceDriver,
        (start, len): packing::Run,
        limit: u32,
    ) -> Result<()> {
        let free = self.free_below(limit);
        let kept = |phys: u32| {
            self.windows
                .iter()
                .any(|&(at, run)| (at..at + run).contains(&phys))
        };
        let window = start..start + len;
        let (kept, mut outside): (Vec<u32>, Vec<u32>) = free
            .iter()
            .copied()
            .filter(|phys| !window.contains(phys))
            .partition(|&phys| kept(phys));
        outside.extend(kept);
        let movers: Vec<u32> = window
            .filter(|phys| !free.contains(phys))
            .filter_map(|phys| self.table.logical(phys))
            .collect();
        let loose = |logical: &u32| {
            let open = self.open_chunks.get(logical);
            open.is_some_and(|chunk| chunk.pinned_run.is_none())
        };
        if !movers.iter().all(loose) || !self.kv_pages_may_move() {
            return Ok(());
        }
        self.move_chunks(engine, movers.into_iter().zip(outside).collect())
    }

    /// The stretches below `limit` a run may lie in, whole parts cut at the
    /// chunks that stay put, and the runs placed in them.
    fn stretches(&self, limit: u32) -> (Vec<packing::Run>, Vec<packing::Run>) {
        let mut movable = BTreeSet::new();
        let mut placed = BTreeSet::new();
        for phys in 0..limit {
            let Some(logical) = self.table.logical(phys) else {
                continue;
            };
            let open = self.open_chunks.get(&logical);
            if let Some((first, len)) = open.and_then(|chunk| chunk.pinned_run) {
                let Some(start) = self.table.physical(first).filter(|s| s + len <= limit) else {
                    continue;
                };
                placed.insert((start, len));
            } else if open.is_none() && !self.free_logical.contains(&logical) {
                continue;
            }
            movable.insert(phys);
        }
        (self.stretches_of(&movable), placed.into_iter().collect())
    }

    /// `chunks` as stretches a run may lie in: adjacent, within one part.
    fn stretches_of(&self, chunks: &BTreeSet<u32>) -> Vec<packing::Run> {
        let mut stretches: Vec<packing::Run> = Vec::new();
        for &phys in chunks {
            match stretches.last_mut() {
                Some((start, len))
                    if *start + *len == phys && !phys.is_multiple_of(self.run_chunks) =>
                {
                    *len += 1;
                }
                _ => stretches.push((phys, 1)),
            }
        }
        stretches
    }

    /// The chunks a refused `need` lacks of those free: by count, and by the
    /// runs of it the best arrangement of the pool leaves out, where chunks
    /// may move and moves lead there. No more than are in use.
    pub fn lacks(&self, need: &GuestNeed) -> u32 {
        let limit = self.committed_phys_limit();
        let free = self.free_below(limit);
        let count = u32::try_from(free.len()).unwrap_or(u32::MAX);
        let runs = need.lengths();
        let left_out = if self.supports_pool && self.kv_pages_may_move() {
            let (stretches, placed) = self.stretches(limit);
            packing::left_out(&stretches, &placed, &runs)
        } else {
            0
        };
        let left_out = match left_out {
            0 => packing::left_out(&self.stretches_of(&free), &[], &runs),
            left_out => left_out,
        };
        let used = self.safe_state_chunks_capacity().saturating_sub(count);
        need.chunks()
            .saturating_sub(count)
            .max(left_out)
            .clamp(1, used.max(1))
    }

    /// The bind the windows were kept for is over, however it ended.
    pub fn forget_windows(&mut self) {
        self.windows.clear();
    }

    /// Lays the free chunks so that a bind's whole `need` stands in them
    /// before its first part is placed, wherever some arrangement of the
    /// pool holds it: segments left to back come first, then runs placed
    /// already move, each whole ([`packing::make_room`]), and its runs' windows
    /// are kept for them ([`Self::alloc_contiguous_chunk_run`]). Part by
    /// part it would come too late, the first run taking the room the others
    /// need. A run keeps its chunks adjacent and its logical ids, and the
    /// engine points what is laid in it at its new place, as for any chunk
    /// moved.
    pub fn make_room_for(&mut self, engine: &mut dyn DeviceDriver, need: &GuestNeed) -> Result<()> {
        self.forget_windows();
        if need.runs.is_empty() || !self.supports_pool {
            return Ok(());
        }
        let runs = need.lengths();
        // As the free chunks lie, the single ones in what the runs leave:
        // then nothing moves.
        loop {
            let free = self.free_below(self.committed_phys_limit());
            if free.len() as u64 >= u64::from(need.chunks())
                && let Some(windows) = packing::windows(&self.stretches_of(&free), &runs)
            {
                self.windows = windows;
                return Ok(());
            }
            if !self.try_commit_more_segments(engine)? {
                break;
            }
        }
        let limit = self.committed_phys_limit();
        // Room the target states for records to be packed out of.
        while self.free_chunks_below_limit() < need.chunks()
            && self.free_chunk_by_packing_records(engine, limit)?
        {}
        let free = self.free_chunks_below_limit();
        if free < need.chunks() {
            return Ok(());
        }
        if !self.kv_pages_may_move() {
            if !std::mem::replace(&mut self.said_barred, true) {
                tracing::warn!(
                    tiers = self.supports_tiers,
                    group = self.kv_moves_barred,
                    device_geometry = self.device_geometry.len(),
                    "chunks of this pool may not move: guest state is refused room that lies in \
                     pieces"
                );
            }
            return Ok(());
        }
        let (stretches, placed) = self.stretches(limit);
        match packing::make_room(&stretches, &placed, &runs, free) {
            packing::Packed::Moves(packing::Moves { moves, windows }) => {
                for (from, to, len) in moves {
                    self.clear_window(engine, (to, len), limit)?;
                    let run = (from..from + len)
                        .filter_map(|phys| self.table.logical(phys))
                        .zip(to..)
                        .collect();
                    self.move_chunks(engine, run)?;
                }
                self.windows = windows;
            }
            packing::Packed::Never => {}
            packing::Packed::NotReached => tracing::warn!(
                ?stretches,
                ?placed,
                ?runs,
                free,
                "a bind's room is there in pieces, and no moves were found that join them: it is \
                 refused"
            ),
        }
        Ok(())
    }

    /// Gives up one idle record, cache first, where fewer than `run` chunks
    /// are free and packs would make up for it with every idle record gone:
    /// what waits for room asks again and again. Whether one went.
    fn give_up_record_to_pack(
        &mut self,
        engine: &mut dyn DeviceDriver,
        run: u32,
        events: &mut Vec<ShardEvent>,
    ) -> Result<bool> {
        let free = self.free_chunks_below_limit();
        if free >= run || !self.kv_pages_may_move() {
            return Ok(false);
        }
        let limit = self.committed_phys_limit();
        let gives = |meta: &ShapeMeta| {
            let open: usize = self.packable_chunks(meta.id, limit).map(|(n, _)| n).sum();
            let idle = (self.records.values())
                .filter_map(|state| match state {
                    RecordState::UnpinnedResident { pieces, .. } => Some(pieces),
                    _ => None,
                })
                .flatten()
                .filter(|(shape, _)| *shape == meta.id);
            let idle: usize = idle.map(|(_, slots)| slots.len()).sum();
            (open + idle) as u32 / meta.slots_per_chunk.max(1)
        };
        if free + self.record_shapes.iter().map(gives).sum::<u32>() < run {
            return Ok(false);
        }
        for mode in [
            UnpinMode::Droppable,
            UnpinMode::Movable,
            UnpinMode::Preserve,
        ] {
            if self.give_up_oldest_record(engine, mode, events)? {
                return Ok(true);
            }
        }
        Ok(false)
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
        if run == 0 {
            return Err(exhausted(self));
        }
        // No room given back makes this one: refused for good, never waited for.
        let most = self.longest_run();
        if run > most {
            return Err(Error::Impossible(format!(
                "a run of {run} adjacent chunks of guest state, where this load's pool holds \
                 one of at most {most} beside the weights held in it"
            )));
        }
        self.take_landed(events);
        // The window kept for it, once the loose chunks in it moved away.
        let mut kept = None;
        if let Some(at) = self.windows.iter().position(|&(_, len)| len == run) {
            let (start, _) = self.windows.swap_remove(at);
            let limit = self.committed_phys_limit();
            self.clear_window(engine, (start, run), limit)?;
            let free = self.free_below(limit);
            kept = (start..start + run)
                .all(|phys| free.contains(&phys))
                .then_some(start);
        }
        let (start_phys, actions, _) = loop {
            if let Some(start) = kept {
                break (start, BTreeSet::new(), ([0; 3], 0));
            }
            let limit = self.committed_phys_limit();
            let window = self.find_chunk_run(run, limit, &HashMap::new());
            let free = matches!(window, Some((_, _, ([0, 0, 0], 0))));
            if !free && self.land_all(engine, events)? {
                continue;
            }
            if free || !self.try_commit_more_segments(engine)? {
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
                    None if self.free_chunk_by_packing_records(engine, limit)? => continue,
                    None if self.give_up_record_to_pack(engine, run, events)? => continue,
                    None => return Err(exhausted(self)),
                };
                break window;
            }
        };
        // Settle preserved data before discarding any page or returning a loan.
        if !self.reclaim_all(engine, actions, events)? {
            return Err(exhausted(self));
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
                && binding.instance_chunks.is_none()
                && pfacts.instance.slots > 0
                && let Some(meta) = self.instance_shape
            {
                // Tables larger than a chunk (an epilogue holding a whole
                // decoded picture) take a run of adjacent chunks, as a ring
                // that outgrows one does.
                if pfacts.instance.contiguous && pfacts.instance.slots > meta.slots_per_chunk {
                    let run = pfacts.instance.slots.div_ceil(meta.slots_per_chunk.max(1));
                    let first = self.alloc_contiguous_chunk_run(engine, meta, run, events)?;
                    binding.instance_chunks = Some((first, run));
                    owned.instance_chunks = Some((first, run));
                } else {
                    let slots = self.alloc_footprint(engine, meta, pfacts.instance, events)?;
                    binding.instance_slots = slots.clone();
                    owned.instance_slots = slots;
                }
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
                    // A ring larger than a chunk takes a run of adjacent
                    // chunks, as a device channel's does (`prepare_channel`).
                    if ring.footprint.contiguous && ring.footprint.slots > meta.slots_per_chunk {
                        let run = ring.footprint.slots.div_ceil(meta.slots_per_chunk.max(1));
                        let first = self.alloc_contiguous_chunk_run(engine, meta, run, events)?;
                        let rs = RingSlots {
                            channel: ring.channel,
                            slots: Vec::new(),
                            chunks: Some((first, run)),
                        };
                        binding.ring_slots.push(rs.clone());
                        owned.ring_slots.push(rs);
                        continue;
                    }
                    let slots = self.alloc_footprint(engine, meta, ring.footprint, events)?;
                    if !slots.is_empty() {
                        let rs = RingSlots {
                            channel: ring.channel,
                            slots,
                            chunks: None,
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
                self.update_weight_residency(engine).inspect_err(|_| {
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
            if let Some((first, run)) = owned.instance_chunks {
                self.free_chunk_run(first, run);
            }
        }
        if let Some(m) = self.channel_shape {
            for rs in owned.ring_slots {
                for s in rs.slots {
                    self.free_device_slot(m, s);
                }
                if let Some((first, run)) = rs.chunks {
                    self.free_chunk_run(first, run);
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
        self.steps_sent
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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

    /// The length of each of its runs.
    fn lengths(&self) -> Vec<u32> {
        self.runs
            .iter()
            .flat_map(|(&run, &pieces)| std::iter::repeat_n(run, pieces as usize))
            .collect()
    }

    /// A part of footprint `fp` in shape `meta`, a chunk for each chunk's
    /// worth of slots: adjacent chunks where its slots lie in one run.
    fn footprint(&mut self, meta: ShapeMeta, fp: Footprint) {
        if fp.slots == 0 {
            return;
        }
        let chunks = fp.slots.div_ceil(meta.slots_per_chunk.max(1));
        if fp.contiguous {
            self.run(chunks, 1);
        } else {
            self.run(1, chunks);
        }
    }

    /// It as a wait counts it, in runs of its longest and single chunks:
    /// as many of the longest as hold every run, a shorter one laid where a
    /// longer leaves it room, so that where those stand each part lands.
    /// Where a pool of `most` chunks never holds that many, each shorter
    /// run by its chunks, no more than the parts take.
    #[must_use]
    pub fn asked(&self, most: u32) -> (Vec<(u32, u32)>, u32) {
        let Some((&longest, &alike)) = self.runs.last_key_value() else {
            return (Vec::new(), self.singles);
        };
        let mut left: Vec<u32> = Vec::new();
        for (&run, &pieces) in self.runs.iter().rev() {
            for _ in 0..pieces {
                match left.iter_mut().find(|left| **left >= run) {
                    Some(left) => *left -= run,
                    None => left.push(longest - run),
                }
            }
        }
        let pieces = u32::try_from(left.len()).unwrap_or(u32::MAX);
        let held = longest.saturating_mul(pieces);
        if held.saturating_add(self.singles) <= most {
            return (vec![(longest, pieces)], self.singles);
        }
        let apart = self.chunks() - longest.saturating_mul(alike);
        (vec![(longest, alike)], apart)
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

/// The `nth` atom, of a shape's `count`, in the order chunks take them: a
/// stride about the golden ratio's share of the shape and prime to it, so
/// any run of it lies spread over the whole (an expert of a layer is `layer
/// * experts + expert`) and every atom comes once.
fn spread_atom(nth: u32, count: u32) -> u32 {
    let gcd = |mut a: u64, mut b: u64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let count = u64::from(count.max(1));
    let mut stride = (count * 618 / 1000).max(1);
    while gcd(stride, count) != 1 {
        stride += 1;
    }
    u32::try_from(u64::from(nth) * stride % count).unwrap_or(0)
}

/// Of `take` chunks lent to `w`, those left without atoms for its misses to
/// be staged through, past its floor's: as many slots as the atoms one read
/// names ([`WeightShape::staged`]) miss on average with the rest held, so
/// none where every atom is.
fn staging_chunks(w: &WeightShape, take: u32) -> u32 {
    let spc = w.slots_per_chunk.max(1);
    let all = w.count.div_ceil(spc).max(1);
    let missed =
        (u64::from(w.staged) * u64::from(all.saturating_sub(take))).div_ceil(u64::from(all));
    let past = u32::try_from(missed).unwrap_or(u32::MAX);
    past.saturating_sub(w.floor_slots).div_ceil(spc).min(take)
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
    use engine::fire::{FrameId, FrameSubmission, FrameTicket};
    use engine::load::LoadRequest;
    use engine::transfer::{DeviceReach, KvCopy};

    mod fleet;

    fn dev_domain() -> MemoryDomain {
        MemoryDomain::Device {
            ordinal: 0,
            reach: DeviceReach::Private,
        }
    }

    struct MockPoolEngine {
        table: ChunkTable,
        kv_copies: Vec<KvCopy>,
        kv_copies_settled: usize,
        /// Records moved, `(from, to)`, as the pool asked.
        record_moves: Vec<(RecordPieces, RecordPieces)>,
        /// What an engine keeps of a record by its first piece (a fold
        /// ahead of the runtime's count), as CUDA does.
        keyed: HashMap<u32, u32>,
        /// The record move that fails, counted from 0.
        fail_move: Option<usize>,
        /// The copy between tiers that fails, counted from 0.
        fail_copy: Option<usize>,
        /// Copies between tiers not waited for yet.
        unsettled: usize,
        /// Evacuations are refused, the table as it stood.
        refuse_evacuations: bool,
        residencies: Vec<WeightResidency>,
        /// The slots each copy between tiers moved.
        slot_copies: Vec<SlotCopy>,
        /// What the slots written to hold, which a copy carries.
        contents: HashMap<(MemoryDomain, ShapeId, u32), u64>,
        /// The most segments the device backs.
        backs: u32,
        /// The bytes it holds back, answered to a residency.
        held_bytes: u64,
        /// What its host can still give, where it states that.
        host_room: Option<i64>,
        /// Copies to the host land when told, their tokens kept here.
        lands_later: bool,
        landing: Vec<u64>,
        sink: Option<engine::LandingSink>,
    }
    impl MockPoolEngine {
        fn new(n: u32) -> Self {
            Self {
                table: ChunkTable::identity(n),
                kv_copies: Vec::new(),
                kv_copies_settled: 0,
                record_moves: Vec::new(),
                keyed: HashMap::new(),
                fail_move: None,
                fail_copy: None,
                unsettled: 0,
                refuse_evacuations: false,
                residencies: Vec::new(),
                slot_copies: Vec::new(),
                contents: HashMap::new(),
                backs: u32::MAX,
                held_bytes: 0,
                host_room: None,
                lands_later: false,
                landing: Vec::new(),
                sink: None,
            }
        }
    }

    impl DeviceDriver for MockPoolEngine {
        fn kind(&self) -> &'static str {
            "mock"
        }
        fn host_room(&self) -> Option<engine::HostRoom> {
            let room = self.host_room?;
            Some(std::sync::Arc::new(move || Ok(room)))
        }
        fn copy_landing(&mut self, copy: &SlotCopy, token: u64) -> Result<bool> {
            self.copy_slots(copy)?;
            if self.lands_later {
                self.landing.push(token);
            }
            Ok(!self.lands_later)
        }
        fn on_landed(&mut self, sink: engine::LandingSink) {
            self.sink = Some(sink);
        }
        fn load(&mut self, _: LoadRequest) -> Result<DriverLoaded> {
            Err(Error::unsupported("mock", "load"))
        }
        fn submit(&mut self, _: FrameId, _: &FrameSubmission) -> Result<FrameTicket> {
            Err(Error::unsupported("mock", "submit"))
        }
        fn commit_segments(&mut self, segments: u32) -> Result<()> {
            if segments > self.backs {
                return Err(Error::Exhausted {
                    resource: "device memory",
                    wanted: 1,
                    available: 0,
                });
            }
            Ok(())
        }
        fn release_segments(&mut self, _: u32) -> Result<()> {
            Ok(())
        }
        fn set_rung(&mut self, _: u32, _: u32) -> Result<()> {
            Ok(())
        }
        fn evacuate(&mut self, ev: &Evacuation) -> Result<()> {
            if self.refuse_evacuations {
                return Err(Error::Device("the queue refused the copies".into()));
            }
            self.table.apply(ev)
        }
        fn copy_slots(&mut self, copy: &SlotCopy) -> Result<()> {
            if self.fail_copy == Some(self.slot_copies.len()) {
                return Err(Error::Device("the copy faulted".into()));
            }
            self.unsettled += 1;
            for &(from, to) in &copy.slots {
                if let Some(&held) = self.contents.get(&(copy.src, copy.shape, from)) {
                    self.contents.insert((copy.dst, copy.shape, to), held);
                }
            }
            self.slot_copies.push(copy.clone());
            Ok(())
        }
        fn move_record(
            &mut self,
            _: MemoryDomain,
            from: &[(ShapeId, Vec<u32>)],
            to: &[(ShapeId, Vec<u32>)],
        ) -> Result<()> {
            if self.fail_move == Some(self.record_moves.len()) {
                return Err(Error::Device("the move faulted".into()));
            }
            let key = |pieces: &[(ShapeId, Vec<u32>)]| pieces[0].1[0];
            if let Some(kept) = self.keyed.remove(&key(from)) {
                self.keyed.insert(key(to), kept);
            }
            self.record_moves.push((from.to_vec(), to.to_vec()));
            Ok(())
        }
        fn copy_kv(&mut self, copy: &KvCopy) -> Result<()> {
            self.kv_copies.push(copy.clone());
            Ok(())
        }
        fn settle_copies(&mut self) -> Result<()> {
            self.kv_copies_settled = self.kv_copies.len();
            self.unsettled = 0;
            Ok(())
        }
        fn set_weight_residency(&mut self, residency: &WeightResidency) -> Result<u64> {
            self.residencies.push(residency.clone());
            Ok(self.held_bytes)
        }
    }

    /// Two records come back in one pin and the second's copy faults: what the
    /// first's still brings lands before its slots go back, for whoever takes
    /// them next may write them on another stream.
    #[test]
    fn a_pin_that_fails_halfway_waits_for_what_it_sent() {
        let (mut pool, mut eng) = init_pool(16, 8, 0, true);
        let mut events = Vec::new();
        for id in [1, 2] {
            pool.alloc_record(&mut eng, id, &mut events).unwrap();
        }
        pool.unpin_records(&mut eng, &[1, 2], UnpinMode::Preserve, &mut events)
            .unwrap();
        for id in [1, 2] {
            assert!(pool.swap_out_record(&mut eng, id, &mut events).unwrap());
        }
        eng.settle_copies().unwrap();
        eng.fail_copy = Some(eng.slot_copies.len() + 1);
        assert!(pool.pin_records(&mut eng, &[1, 2], &mut events).is_err());
        assert_eq!(eng.unsettled, 0, "slots went back under a copy into them");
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

    /// Free chunks that hold a bind's runs by count and lie in pieces around
    /// the runs placed already: those move, each whole and where its logical
    /// ids say, and every part of the need is placed. flux2's state as one of
    /// two requests gives way to the other: six runs of eleven behind a hole
    /// of seventeen, and three more asked of what is left; and in parts of 37
    /// chunks, where no run crosses into the next and each holds three.
    /// Where the need stands as the chunks lie, its single ones beside its
    /// runs, nothing moves.
    #[test]
    fn placed_runs_make_room_for_a_bind_s_whole_need() {
        // The chunks, the part, what lies in the pool in order (free or a
        // run) and whether any of it moves.
        let hole = |len| (true, len);
        let run = |len| (false, len);
        let six = vec![run(11); 6];
        // Each part holds two runs, no window for a third but in the last.
        let apart = [
            vec![hole(4), run(11), hole(5), run(11), hole(5)],
            vec![hole(5), run(11), hole(5), run(11), hole(5)],
            vec![run(11); 2],
        ];
        let stands = vec![
            hole(22),
            run(11),
            hole(1),
            run(11),
            hole(3),
            run(22),
            hole(17),
        ];
        for (chunks, part, lies, moves) in [
            (105, 105, [vec![hole(17)], six].concat(), true),
            (111, 37, apart.concat(), true),
            (88, 88, stands, false),
        ] {
            let (mut pool, mut eng) = init_pool(chunks, 0, 0, false);
            pool.run_chunks = part;
            let meta = pool.instance_shape.unwrap();
            let mut events = Vec::new();
            let mut lay = |pool: &mut VmPool, eng: &mut MockPoolEngine, run| {
                pool.alloc_contiguous_chunk_run(eng, meta, run, &mut events)
                    .unwrap()
            };
            let (mut holes, mut runs) = (Vec::new(), Vec::new());
            for &(free, len) in &lies {
                let first = lay(&mut pool, &mut eng, len);
                if free {
                    holes.push((first, len))
                } else {
                    runs.push((first, len))
                }
            }
            for (first, len) in holes {
                pool.free_chunk_run(first, len);
            }
            let mut need = GuestNeed::default();
            need.run(11, 3);
            need.singles = 3;
            assert!(pool.free_chunks_below_limit() >= need.chunks());
            let before = eng.table.clone();
            pool.make_room_for(&mut eng, &need).unwrap();
            for _ in 0..need.singles {
                pool.take_free_logical_below(chunks).unwrap();
            }
            for _ in 0..3 {
                lay(&mut pool, &mut eng, 11);
            }
            assert_eq!(eng.table != before, moves, "{part}: {lies:?}");
            for (first, len) in runs {
                let start = pool.table.physical(first).unwrap();
                assert!(start % part + len <= part);
                for at in 0..len {
                    let logical = pool.table.logical(start + at).unwrap();
                    assert_eq!(pool.open_chunks[&logical].pinned_run, Some((first, len)));
                    assert_eq!(eng.table.physical(logical), Some(start + at));
                }
            }
        }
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
        // Each statement names the guest it is net of: target and guest
        // together are the same state chunks, whatever the guest holds.
        let spc = pool.kv_shape.unwrap().slots_per_chunk;
        let whole = |(pages, guest): (u32, u32)| pages / spc + guest;
        let after = pool.stated_kv();
        assert_eq!(after.1, 2, "net of the bind's run");
        pool.free_scratch_place(ScratchPlace::Chunks {
            run: 2,
            pieces: vec![run],
        });
        assert_eq!(whole(after), whole(pool.stated_kv()));
        let run = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
            .unwrap();
        let _ = pool.capacity_event_if_changed();

        pool.free_scratch_place(ScratchPlace::Chunks {
            run: 2,
            pieces: vec![run],
        });
        assert_eq!(target(pool.capacity_event_if_changed()), Some(first));
    }

    /// A refused bind leaves nothing behind: its windows are forgotten, kv
    /// lies where one was, chunks may not move, and a run of that length moves
    /// none of it. Nor does a window kept still.
    #[test]
    fn a_window_kept_for_a_bind_moves_nothing_where_chunks_may_not_move() {
        for forgotten in [true, false] {
            let (mut pool, mut eng) = init_pool(12, 0, 0, false);
            let mut need = GuestNeed::default();
            need.run(4, 1);
            pool.make_room_for(&mut eng, &need).unwrap();
            assert_eq!(pool.windows, [(1, 4)]);
            if forgotten {
                pool.forget_windows();
            }
            let kv = pool.kv_shape.unwrap();
            for phys in 1..5 {
                let logical = pool.table.logical(phys).unwrap();
                pool.free_logical.remove(&logical);
                let chunk = OpenChunk::new(kv.id, kv.slots_per_chunk);
                pool.open_chunks.insert(logical, chunk);
            }
            pool.note_device_geometry(InstanceId(1));
            let before = eng.table.clone();
            let meta = pool.instance_shape.unwrap();
            pool.alloc_contiguous_chunk_run(&mut eng, meta, 4, &mut Vec::new())
                .expect("the chunks past the kv");
            assert_eq!(eng.table, before);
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

    /// A part in one run past a chunk is asked as that run, as it is laid.
    #[test]
    fn a_part_past_a_chunk_is_needed_as_its_run() {
        let (pool, _) = init_pool(8, 0, 0, false);
        let meta = pool.kv_shape.unwrap();
        let mut need = GuestNeed::default();
        for contiguous in [true, false] {
            need.footprint(
                meta,
                Footprint {
                    bytes: 0,
                    slots: 3 * meta.slots_per_chunk,
                    contiguous,
                },
            );
        }
        assert_eq!((&need.runs, need.singles), (&[(3, 1)].into(), 3));
        // Two runs of two beside the three: three runs of three hold them
        // where the pool does, else they are counted by their chunks.
        need.run(2, 2);
        assert_eq!(need.asked(12), (vec![(3, 3)], 3));
        assert_eq!(need.asked(11), (vec![(3, 1)], 7));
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
            reclaimable: false,
            staged: 0,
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

    /// A run longer than a segment lies across those of one buffer; one no
    /// buffer holds is refused as impossible, never as short of room.
    #[test]
    fn a_run_lies_across_the_segments_of_a_buffer() {
        let (mut pool, mut eng) = lending_pool_with(16, Vec::new());
        pool.run_chunks = 8;
        let meta = pool.shapes_by_id[&ShapeId(0)];
        let mut run = |n| pool.alloc_contiguous_chunk_run(&mut eng, meta, n, &mut Vec::new());
        assert_eq!(run(5).expect("chunks 1 to 5"), 1);
        assert_eq!(run(7).expect("past chunk 8, where a buffer ends"), 8);
        assert!(matches!(run(9), Err(Error::Impossible(_))));
    }

    /// Beside 10 chunks of weights held for the load's life, 9 are state's: a
    /// longer run is refused as impossible, where a request waited for room no
    /// other held. One the state in the way leaves short is short of room.
    #[test]
    fn a_run_past_what_held_weights_leave_is_impossible() {
        let weights = WeightShape {
            id: ShapeId(10),
            kind: WeightKind::Expert,
            slot_bytes: 512,
            slots_per_chunk: 2,
            count: 20,
            floor_slots: 4,
            name: "routed".into(),
            seated: None,
            lendable: 0,
            reclaimable: false,
            staged: 0,
        };
        let (mut pool, mut eng) = lending_pool_of(vec![weights]);
        pool.run_chunks = 20;
        pool.boot_weights(&mut eng).unwrap();
        assert!(eng.residencies.last().unwrap().held);
        let meta = pool.shapes_by_id[&ShapeId(0)];
        let mut run = |n| pool.alloc_contiguous_chunk_run(&mut eng, meta, n, &mut Vec::new());
        assert!(matches!(run(10), Err(Error::Impossible(_))));
        run(5).expect("half of what they leave");
        assert!(matches!(run(9), Err(Error::Exhausted { .. })));
    }

    /// Weights of 17 chunks fit the pool's 19 with two to spare: held where
    /// the engine states its widest fire takes no more; where it takes
    /// three, streamed, but for the atoms the chunks past it hold.
    #[test]
    fn weights_are_held_only_where_the_widest_fire_fits_beside_them() {
        let experts = WeightShape {
            id: ShapeId(10),
            kind: WeightKind::Expert,
            slot_bytes: 512,
            slots_per_chunk: 2,
            count: 34,
            floor_slots: 4,
            name: "routed".into(),
            seated: None,
            lendable: 0,
            reclaimable: false,
            staged: 0,
        };
        for (fire, held) in [(0, true), (2, true), (3, false)] {
            let (mut pool, mut eng) = lending_pool_of(vec![experts.clone()]);
            pool.facts.fire_chunks = fire;
            pool.boot_weights(&mut eng).unwrap();
            let told = eng.residencies.last().unwrap();
            assert_eq!(told.held, held, "a fire of {fire} chunks");
            assert_eq!(told.resident.len(), if held { 34 } else { 28 });
            assert_eq!(told.staging.is_empty(), held);
        }
        // One stated reclaimable is lent its chunks instead, every atom in
        // one, and state growing past the rest takes them back.
        let (mut pool, mut eng) = lending_pool_of(vec![WeightShape {
            floor_slots: 0,
            reclaimable: true,
            ..experts
        }]);
        pool.boot_weights(&mut eng).unwrap();
        let told = eng.residencies.last().unwrap();
        assert!(!told.held);
        assert_eq!((told.resident.len(), pool.lent.len()), (34, 17));
        for page in 1..=pool.target_kv_capacity_pages() {
            pool.alloc_pages(&mut eng, PageKind::Kv, &[page], &mut Vec::new())
                .unwrap_or_else(|why| panic!("page {page}: {why}"));
        }
        assert!(pool.lent.len() < 17, "state took chunks back");
        assert!(eng.residencies.last().unwrap().resident.len() < 34);
    }

    /// A pool of 40 chunks and a mixture of 10 layers of 10 experts, two a
    /// chunk: 50 chunks, so it streams them, through 2 of staging.
    fn streaming_pool() -> (VmPool, MockPoolEngine) {
        lending_pool_with(
            40,
            vec![WeightShape {
                id: ShapeId(10),
                kind: WeightKind::Expert,
                slot_bytes: 512,
                slots_per_chunk: 2,
                count: 100,
                floor_slots: 4,
                name: "routed".into(),
                seated: None,
                lendable: 0,
                reclaimable: false,
                staged: 0,
            }],
        )
    }

    /// The chunks a residency reads atoms from.
    fn chunks_named(residency: &WeightResidency) -> BTreeSet<u32> {
        residency.resident.iter().map(|r| r.slot / 2).collect()
    }

    /// A load that streams holds what atoms its idle chunks take, each once
    /// and spread over the layers; the room is state's, so what the runtime
    /// is told it may take is what it would be with nothing lent.
    #[test]
    fn a_streaming_load_holds_what_its_idle_chunks_take() {
        let (mut pool, mut eng) = streaming_pool();
        pool.boot_weights(&mut eng).unwrap();
        // 40 less the null chunk, 2 of staging and the one a fire takes.
        assert_eq!(pool.lent.len(), 36);
        let told = eng.residencies.last().unwrap();
        assert!(!told.held);
        assert_eq!(told.staging.len(), 1, "the floor stays");
        let atoms: BTreeSet<u32> = told.resident.iter().map(|r| r.atom.atom).collect();
        assert_eq!((told.resident.len(), atoms.len()), (72, 72));
        for layer in 0..10 {
            let held = atoms.iter().filter(|&&atom| atom / 10 == layer).count();
            assert!((6..=8).contains(&held), "layer {layer} holds {held} of 10");
        }
        let target = pool.target_kv_capacity_pages();
        pool.lent.clear();
        assert_eq!(pool.target_kv_capacity_pages(), target, "counted once");

        // One that stages a layer's 40 experts, of which 12 are missed at 36
        // of 50 chunks held, is left the slots its floor of 4 is short of.
        let (mut pool, mut eng) = streaming_pool();
        pool.facts.weights[0].staged = 40;
        pool.boot_weights(&mut eng).unwrap();
        let told = eng.residencies.last().unwrap();
        let slots: BTreeSet<u32> = told.staging[0].1.iter().copied().collect();
        assert_eq!(
            (told.staging.len(), slots.len(), told.resident.len()),
            (1, 12, 64)
        );
        assert!(told.resident.iter().all(|r| !slots.contains(&r.slot)));
        pool.give_back_lent(&mut eng, 36, None).unwrap();
        let told = eng.residencies.last().unwrap();
        assert_eq!((told.staging[0].1.len(), told.resident.len()), (4, 0));

        // A pool that states more chunks than its budget lends within the
        // budget, and backs no segment past it.
        let (mut pool, mut eng) = streaming_pool();
        (pool.committed_segments, eng.held_bytes) = (2, 19 * 1024);
        pool.facts.segments.growth = Growth::Bottom;
        pool.supports_pool = true;
        pool.boot_weights(&mut eng).unwrap();
        assert_eq!((pool.budget_chunks, pool.lent.len()), (21, 17));
        assert_eq!(pool.committed_segments, 11);
    }

    /// A budget that ends inside a segment the card cannot back whole: the
    /// pool is what is backed, stated so from the load on, and state then
    /// fills all of it with no request failing on the segment refused.
    #[test]
    fn a_loan_ends_where_the_device_refuses_a_segment() {
        let (mut pool, mut eng) = streaming_pool();
        pool.supports_pool = true;
        pool.facts.segments.growth = Growth::Bottom;
        (pool.committed_segments, eng.backs) = (2, 15);
        let stated = pool.target_kv_capacity_pages();
        pool.boot_weights(&mut eng).unwrap();
        assert_eq!((pool.committed_segments, pool.lent.len()), (15, 26));
        let target = pool.target_kv_capacity_pages();
        assert!(target < stated, "{target} of {stated}");
        let mut events = Vec::new();
        for page in 1..=target {
            pool.alloc_pages(&mut eng, PageKind::Kv, &[page], &mut events)
                .unwrap_or_else(|why| panic!("page {page} of {target}: {why}"));
        }
    }

    /// A batch whose pages grow the pool at once by segments the device has no
    /// memory for is short of room, as a slot taken alone is: what fits of them
    /// is backed, the page past it is held, and goes once the memory is back.
    #[test]
    fn a_batch_the_device_has_no_segment_for_waits_for_room() {
        let (mut pool, mut eng) = lending_pool_with(40, Vec::new());
        pool.supports_pool = true;
        pool.facts.segments.growth = Growth::Bottom;
        (pool.committed_segments, eng.backs) = (2, 5);
        let mut events = Vec::new();
        let mut batch = |pool: &mut VmPool, eng: &mut MockPoolEngine| {
            pool.grow_ahead(eng, 0, 30)?;
            (1..=30).try_for_each(|page| pool.alloc_pages(eng, PageKind::Kv, &[page], &mut events))
        };
        let held = batch(&mut pool, &mut eng).expect_err("the device holds 5 segments");
        // (the runtime holds a frame by that word)
        assert!(held.to_string().contains("exhausted"), "{held}");
        assert_eq!((pool.committed_segments, pool.refused_at), (5, Some(5)));
        eng.backs = u32::MAX;
        pool.back_more(&mut eng, 30, &mut Vec::new()).unwrap();
        batch(&mut pool, &mut eng).expect("the memory is back");
    }

    /// Another program held the memory of the pool's last segments and lets
    /// it go: asked again, the pool backs what the need takes and one
    /// segment at least, states that and no more, and every page stated is
    /// placed. A budget stated anew promises nothing past the refusal.
    #[test]
    fn a_refused_segment_is_backed_once_the_device_has_room() {
        let (mut pool, mut eng) = streaming_pool();
        pool.supports_pool = true;
        pool.facts.segments.growth = Growth::Bottom;
        (pool.committed_segments, eng.backs) = (2, 5);
        let mut events = Vec::new();
        let mut placed = 0;
        let mut fill = |pool: &mut VmPool, eng: &mut MockPoolEngine| {
            for page in placed + 1..=pool.target_kv_capacity_pages() {
                pool.alloc_pages(eng, PageKind::Kv, &[page], &mut Vec::new())
                    .unwrap_or_else(|why| panic!("page {page}: {why}"));
                placed = page;
            }
        };
        pool.back_more(&mut eng, 1, &mut events).unwrap();
        assert_eq!(pool.committed_segments, 2, "none was refused");
        while pool.try_commit_more_segments(&mut eng).unwrap() {}
        assert_eq!(pool.refused_at, Some(5));
        fill(&mut pool, &mut eng);
        let refused = pool.target_kv_capacity_pages();

        pool.update_budget(&mut eng, None, 0.0, &mut events)
            .unwrap();
        pool.back_more(&mut eng, 1, &mut events).unwrap();
        assert_eq!(pool.target_kv_capacity_pages(), refused, "still held");

        eng.backs = 9;
        pool.back_more(&mut eng, 0, &mut events).unwrap();
        assert_eq!(pool.refused_at, Some(6), "one at least");
        pool.back_more(&mut eng, u32::MAX, &mut events).unwrap();
        assert_eq!(pool.refused_at, Some(9), "refused again");
        assert!(pool.target_kv_capacity_pages() > refused);
        fill(&mut pool, &mut eng);

        eng.backs = u32::MAX;
        pool.back_more(&mut eng, u32::MAX, &mut events).unwrap();
        fill(&mut pool, &mut eng);
        assert!(pool.committed_segments > 9);
    }

    /// Whatever cuts the budget to its least (all of it yielded at full
    /// pressure, a host with no room, a policy's budget), a tick or the
    /// budget itself gives back idle pages and segments with no fire, and
    /// one lane at the longest context the load promised, its record and a
    /// bind are served there. The cause gone, a tick states the whole pool
    /// again, and every page of it is placed.
    #[test]
    fn the_least_budget_serves_a_lane_and_goes_with_no_fire() {
        let read = std::env::temp_dir().join(format!("pie-pressure-{}", std::process::id()));
        for cause in ["pressure", "host", "policy"] {
            std::fs::write(&read, "0").unwrap();
            let (mut pool, mut eng) = init_pool(96, 0, 0, true);
            pool.supports_pool = true;
            pool.facts.segments.growth = Growth::Bottom;
            (pool.segment_chunks, pool.max_segments) = (1, 96);
            pool.committed_segments = 96;
            pool.facts.act_chunks = vec![(64, 1), (256, 6)];
            // 20 pages of 16 tokens.
            pool.promise_context(320);
            pool.pressure_source = Some(engine::pressure::Source::File(read.clone()));
            let yields = if cause == "pressure" { 1.0 } else { 0.0 };
            let mut events = Vec::new();
            pool.update_budget(&mut eng, None, yields, &mut events)
                .unwrap();
            let whole = pool.target_kv_capacity_pages();
            let place = |pool: &mut VmPool, eng: &mut MockPoolEngine, pages: &[u32]| {
                pool.alloc_pages(eng, PageKind::Kv, pages, &mut Vec::new())
                    .unwrap_or_else(|why| panic!("{cause}, {} pages: {why}", pages.len()));
            };
            let idle: Vec<u32> = (1..=whole).collect();
            place(&mut pool, &mut eng, &idle);
            let mode = UnpinMode::Droppable;
            pool.unpin_pages(&mut eng, PageKind::Kv, &idle, mode, &mut events)
                .unwrap();

            match cause {
                "pressure" => std::fs::write(&read, "1").unwrap(),
                "host" => eng.host_room = Some(-(1 << 40)),
                _ => pool
                    .update_budget(&mut eng, Some(1), yields, &mut events)
                    .unwrap(),
            }
            pool.tick_pressure_now(&mut eng, &mut events).unwrap();
            assert!(pool.committed_segments < 48, "{cause}: segments stay");
            let least = pool.target_kv_capacity_pages();
            assert!((20..whole).contains(&least), "{cause}: {least} of {whole}");
            let lane: Vec<u32> = (1000..1020).collect();
            place(&mut pool, &mut eng, &lane);
            for record in [1, 2] {
                pool.alloc_record(&mut eng, record, &mut events).unwrap();
            }
            let table = pool.instance_shape.unwrap();
            let bound = pool
                .alloc_contiguous_chunk_run(&mut eng, table, 1, &mut events)
                .unwrap();
            pool.free_chunk_run(bound, 1);
            pool.free_records(&[1, 2]).unwrap();
            pool.free_pages(PageKind::Kv, &lane).unwrap();

            events.clear();
            match cause {
                "pressure" => std::fs::write(&read, "0").unwrap(),
                "host" => eng.host_room = Some(1 << 40),
                _ => pool
                    .update_budget(&mut eng, None, yields, &mut events)
                    .unwrap(),
            }
            pool.tick_pressure_now(&mut eng, &mut events).unwrap();
            assert!(events.iter().any(|event| matches!(
                event,
                ShardEvent::CapacityChanged { target_capacity_pages, .. }
                    if *target_capacity_pages == whole
            )));
            let pages: Vec<u32> = (2000..2000 + whole).collect();
            place(&mut pool, &mut eng, &pages);
        }
        std::fs::remove_file(&read).unwrap();
    }

    /// Six chats, each a chunk of kv (pages `2k + 1` and `2k + 2`) and a
    /// record of four chunks (`100 + k`), in segments of a chunk; idle in
    /// that order, and then all said to be movable at once, records first.
    fn idle_chats(host: u32) -> (VmPool, MockPoolEngine) {
        let (mut pool, mut eng) = record_pool(4, 1, 48);
        pool.supports_pool = true;
        pool.supports_tiers = host > 0;
        pool.host_tier = TierPool::new(MemoryDomain::HostPinned, host);
        pool.facts.segments.growth = Growth::Bottom;
        (pool.segment_chunks, pool.max_segments) = (1, 48);
        pool.committed_segments = 48;
        let (kv, ev) = (PageKind::Kv, &mut Vec::new());
        for k in 0..6 {
            pool.alloc_pages(&mut eng, kv, &[2 * k + 1, 2 * k + 2], ev)
                .unwrap();
            pool.alloc_record(&mut eng, 100 + k, ev).unwrap();
        }
        for k in 0..6 {
            let pages = [2 * k + 1, 2 * k + 2];
            pool.unpin_pages(&mut eng, kv, &pages, UnpinMode::Droppable, ev)
                .unwrap();
            pool.unpin_records(&mut eng, &[100 + k], UnpinMode::Droppable, ev)
                .unwrap();
        }
        let (pages, records): (Vec<u32>, Vec<u32>) = ((1..=12).collect(), (100..106).collect());
        pool.unpin_records(&mut eng, &records, UnpinMode::Movable, ev)
            .unwrap();
        pool.unpin_pages(&mut eng, kv, &pages, UnpinMode::Movable, ev)
            .unwrap();
        (pool, eng)
    }

    /// A budget cut to its least takes idle records off the device as it
    /// takes idle pages, and the segments under both go back: to the host
    /// where a tier has room for them, else dropped and told.
    #[test]
    fn idle_records_leave_with_their_pages_and_segments() {
        for host in [0, 40] {
            let (mut pool, mut eng) = idle_chats(host);
            let mut events = Vec::new();
            pool.update_budget(&mut eng, Some(1), 0.0, &mut events)
                .unwrap();
            assert!(pool.open_chunks.is_empty(), "{:?}", pool.open_chunks);
            assert!(pool.committed_segments <= 2, "{}", pool.committed_segments);
            let kept = |id| record_swapped(&pool, id);
            assert_eq!((100..106).all(kept), host > 0);
            assert_eq!(evicted(&events).is_empty(), host > 0);
        }
    }

    /// A budget three chunks short of what is idle costs the oldest chat
    /// alone, its pages and its record: the others keep both, and what of
    /// theirs lies past the limit is moved below it.
    #[test]
    fn a_budget_a_little_short_costs_the_oldest_chat_alone() {
        let (mut pool, mut eng) = idle_chats(0);
        let limit = pool.open_chunks.len() as u32 + pool.reserved_chunks.len() as u32 - 3;
        let top = pool.max_reserved_top_chunks();
        let bytes = u64::from(limit + top) * pool.facts.chunk_bytes;
        let mut events = Vec::new();
        pool.update_budget(&mut eng, Some(bytes), 0.0, &mut events)
            .unwrap();
        assert!(!pool.has_open_chunk_at_or_above(limit));
        assert_eq!(pool.committed_segments, limit);
        let mut gone: Vec<u32> = evicted(&events);
        gone.sort_unstable();
        assert_eq!(gone, [1, 2, 100]);
        assert!((3..=12).all(|page| page_resident(&pool, page)));
        assert!((101..106).all(|id| matches!(
            pool.records.get(&id),
            Some(RecordState::UnpinnedResident { .. })
        )));
    }

    /// A budget lowered under held state moves it below. Where the engine
    /// refuses the move, the refusal is told, the pool's table and the
    /// engine's stay one, and it is tried again, ever longer apart.
    #[test]
    fn a_refused_move_to_a_lower_budget_is_told_and_made_later() {
        let (mut pool, mut eng) = init_pool(10, 0, 0, false);
        pool.supports_pool = true;
        pool.facts.segments.growth = Growth::Bottom;
        (pool.segment_chunks, pool.committed_segments) = (1, 10);
        let mut events = Vec::new();
        for page in 1..=12 {
            pool.alloc_pages(&mut eng, PageKind::Kv, &[page], &mut events)
                .unwrap();
        }
        pool.free_pages(PageKind::Kv, &(1..=10).collect::<Vec<_>>())
            .unwrap();
        let stood = pool.table.clone();
        let slots =
            |pool: &VmPool| [11, 12].map(|page| pool.translate_kv_page(page).expect("it is held"));
        let lay = slots(&pool);
        let low = pool
            .budget_chunks
            .min(pool.reserved_chunks.len() as u32 + 4);
        eng.refuse_evacuations = true;
        let refused = pool.apply_effective_budget(&mut eng, low, 0.0, None, &mut events);
        assert!(matches!(refused, Err(Error::Device(_))), "{refused:?}");
        assert!(pool.table == stood && eng.table == stood, "one table");
        assert_eq!(slots(&pool), lay, "each page lies where it lay");
        let mut tries = 0;
        for _ in 0..1000 {
            if pool.reclaim_due.as_mut().is_some_and(Again::tick) {
                tries += 1;
                let refused = pool.apply_effective_budget(&mut eng, low, 0.0, None, &mut events);
                assert!(refused.is_err());
            }
        }
        assert!((6..=10).contains(&tries), "ever longer apart: {tries}");

        eng.refuse_evacuations = false;
        pool.apply_effective_budget(&mut eng, low, 0.0, None, &mut events)
            .unwrap();
        assert!(
            pool.table != stood && eng.table == pool.table,
            "moved in both"
        );
        assert!(pool.reclaim_due.is_none());
        slots(&pool);
    }

    /// State fills the pool page by page and past several chunks at once:
    /// every page the target states is placed, none refused, and no slot a
    /// page is given is still one the engine reads an atom from.
    #[test]
    fn state_takes_back_every_chunk_lent_to_atoms() {
        let (mut pool, mut eng) = streaming_pool();
        pool.boot_weights(&mut eng).unwrap();
        let target = pool.target_kv_capacity_pages();
        assert!(target > 60, "{target}");
        let mut events = Vec::new();
        let (mut next, mut ask) = (1u32, 1u32);
        while next <= target {
            let pages: Vec<u32> = (next..=target.min(next + ask - 1)).collect();
            pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
                .unwrap_or_else(|why| panic!("pages {pages:?} of {target}: {why}"));
            let named = chunks_named(eng.residencies.last().unwrap());
            for &page in &pages {
                let Some(PageState::Pinned { device_slot }) = pool.page_get(PageKind::Kv, page)
                else {
                    panic!("page {page} is not placed");
                };
                assert!(!named.contains(&(device_slot / 2)), "page {page}");
            }
            assert!(named.iter().all(|chunk| pool.lent.contains_key(chunk)));
            next += ask;
            ask = ask % 9 + 1;
        }
        // Freed, the chunks stay state's: nothing is lent again.
        let left = pool.lent.len();
        let pages: Vec<u32> = (1..=target).collect();
        pool.free_pages(PageKind::Kv, &pages).unwrap();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[1], &mut events)
            .unwrap();
        assert_eq!(pool.lent.len(), left);
    }

    /// Prompts that end leave their pages idle: past the share kept, those
    /// used longest ago move to the host for the next prompt's room, and
    /// the loan loses no more than that share. What may be dropped is, where
    /// there is no tier to move it to.
    #[test]
    fn idle_state_moves_down_before_the_loan_gives_way() {
        for tiers in [true, false] {
            let (mut pool, mut eng) = streaming_pool();
            if tiers {
                pool.supports_tiers = true;
                pool.host_tier = TierPool::new(MemoryDomain::HostPinned, 200);
            }
            pool.boot_weights(&mut eng).unwrap();
            let (lent, keep) = (pool.lent.len(), pool.loan_keeps() as usize);
            let mut events = Vec::new();
            for prompt in 0..60u32 {
                let pages: Vec<u32> = (1..=4).map(|k| prompt * 4 + k).collect();
                pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
                    .unwrap_or_else(|why| panic!("prompt {prompt}, tiers {tiers}: {why}"));
                pool.unpin_pages(
                    &mut eng,
                    PageKind::Kv,
                    &pages,
                    if tiers {
                        UnpinMode::Movable
                    } else {
                        UnpinMode::Droppable
                    },
                    &mut events,
                )
                .unwrap();
            }
            // Two chunks a prompt live at once, beside the idle share.
            assert!(
                pool.lent.len() + keep + 2 >= lent,
                "{} of {lent} chunks are left, tiers {tiers}",
                pool.lent.len()
            );
            if tiers {
                assert!(matches!(
                    pool.page_get(PageKind::Kv, 1),
                    Some(PageState::Swapped { .. })
                ));
            }
        }
    }

    /// A pool of 8 chunks of 2 pages (7 past the null chunk), `host` chunks
    /// below it, and prompts of 2 pages each allocated and left idle.
    fn pool_of_idle_prompts(
        host: u32,
        prompts: u32,
        mode: UnpinMode,
    ) -> (VmPool, MockPoolEngine, Vec<ShardEvent>) {
        let (mut pool, mut eng) = lending_pool_with(8, Vec::new());
        pool.supports_tiers = true;
        pool.host_tier = TierPool::new(MemoryDomain::HostPinned, host);
        let mut events = Vec::new();
        for prompt in 0..prompts {
            let pages = [prompt * 2 + 1, prompt * 2 + 2];
            pool.alloc_pages(&mut eng, PageKind::Kv, &pages, &mut events)
                .unwrap_or_else(|why| panic!("prompt {prompt}: {why}"));
            pool.unpin_pages(&mut eng, PageKind::Kv, &pages, mode, &mut events)
                .unwrap();
        }
        (pool, eng, events)
    }

    fn evicted(events: &[ShardEvent]) -> Vec<u32> {
        (events.iter())
            .flat_map(|event| match event {
                ShardEvent::EvictedDroppable { pages, .. } => pages.clone(),
                _ => Vec::new(),
            })
            .collect()
    }

    /// Idle cache its retention lets on the host starts to move there while
    /// two fires still find room, in one copy, and a pin brings it back; the
    /// same cache kept to the device is dropped once its room is wanted.
    #[test]
    fn movable_idle_pages_go_to_the_host_and_come_back() {
        let (_, eng, _) = pool_of_idle_prompts(8, 5, UnpinMode::Movable);
        assert!(eng.slot_copies.is_empty(), "two of seven chunks are free");
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(8, 6, UnpinMode::Movable);
        assert_eq!(eng.slot_copies.len(), 1, "one copy for the chunk");
        assert_eq!(eng.slot_copies[0].slots.len(), 2);
        assert!(evicted(&events).is_empty());
        for page in [1, 2] {
            assert!(matches!(
                pool.page_get(PageKind::Kv, page),
                Some(PageState::Swapped { .. })
            ));
        }
        pool.pin_pages(&mut eng, PageKind::Kv, &[1, 2], &mut events)
            .expect("the first prompt comes back");
        assert!(matches!(
            pool.page_get(PageKind::Kv, 1),
            Some(PageState::Pinned { .. })
        ));

        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(8, 7, UnpinMode::Droppable);
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut events)
            .unwrap();
        assert!(eng.slot_copies.is_empty());
        assert_eq!(evicted(&events), vec![1, 2]);
    }

    /// The slots a copy to the host still reads are no one's until it is
    /// told landed. Room wanted meanwhile comes from the oldest idle page
    /// left on the device, dropped, and no one waits for the copy.
    #[test]
    fn slots_on_their_way_to_the_host_are_given_once_the_copy_landed() {
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(8, 5, UnpinMode::Movable);
        eng.lands_later = true;
        let slot = |pool: &VmPool, page| match pool.page_get(PageKind::Kv, page) {
            Some(PageState::Pinned { device_slot }) => device_slot,
            state => panic!("page {page} is {state:?}"),
        };
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut events)
            .unwrap();
        let leaving: Vec<u32> = eng.slot_copies[0].slots.iter().map(|&(at, _)| at).collect();
        assert_eq!(leaving.len(), 2, "the oldest prompt is on its way");

        let settled = eng.kv_copies_settled;
        let live = [102, 103, 104, 105];
        pool.alloc_pages(&mut eng, PageKind::Kv, &live, &mut events)
            .unwrap();
        assert!((live.iter()).all(|&page| !leaving.contains(&slot(&pool, page))));
        assert_eq!(evicted(&events), vec![3, 4], "the oldest left goes");
        assert_eq!(eng.kv_copies_settled, settled, "no one waits");

        for token in std::mem::take(&mut eng.landing) {
            eng.sink.as_ref().unwrap()(token, engine::Landing::Landed);
        }
        pool.alloc_pages(&mut eng, PageKind::Kv, &[106, 107], &mut events)
            .unwrap();
        assert_eq!(evicted(&events), vec![3, 4], "its slots serve");
    }

    /// Behind a copy that is late no one waits: room comes from idle pages
    /// dropped, on a load that lends its room to experts too, and an idle
    /// page on the host is not brought up until the copy landed.
    #[test]
    fn no_one_waits_behind_a_late_copy() {
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(8, 6, UnpinMode::Movable);
        eng.lands_later = true;
        pool.named = streaming_pool().0.facts.weights.clone();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut events)
            .unwrap();
        let late = pool.landing.values_mut().next().expect("one on its way");
        late.since -= LATE * 2;
        let (settled, copies) = (eng.kv_copies_settled, eng.slot_copies.len());

        pool.alloc_pages(&mut eng, PageKind::Kv, &[102, 103, 104, 105], &mut events)
            .unwrap();
        assert!(!evicted(&events).is_empty());
        assert!(matches!(
            pool.pin_pages(&mut eng, PageKind::Kv, &[1, 2], &mut events),
            Err(Error::Exhausted { .. })
        ));
        let after = (eng.kv_copies_settled, eng.slot_copies.len());
        assert_eq!(after, (settled, copies), "nothing waited, nothing queued");

        for token in std::mem::take(&mut eng.landing) {
            eng.sink.as_ref().unwrap()(token, engine::Landing::Landed);
        }
        pool.pin_pages(&mut eng, PageKind::Kv, &[1, 2], &mut events)
            .expect("the first prompt comes back");
    }

    /// A copy that landed while nothing asked the pool is not late, however
    /// long ago it was asked for.
    #[test]
    fn a_copy_that_landed_unseen_is_not_late() {
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(8, 6, UnpinMode::Movable);
        eng.lands_later = true;
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut events)
            .unwrap();
        let copy = pool.landing.values_mut().next().expect("one on its way");
        copy.since -= LATE * 2;
        for token in std::mem::take(&mut eng.landing) {
            eng.sink.as_ref().unwrap()(token, engine::Landing::Landed);
        }
        assert!(!pool.copies_late(&mut events));
        assert!(pool.landing.is_empty(), "its slots went back");
    }

    /// A wider rung that wants the chunk above its limit is refused by its
    /// own name behind a copy that never lands, nothing moved or waited for;
    /// it is given once the copy landed.
    #[test]
    fn a_rung_does_not_wait_behind_a_late_copy() {
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(8, 6, UnpinMode::Movable);
        eng.lands_later = true;
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut events)
            .unwrap();
        let top = (pool.open_chunks.keys())
            .filter_map(|&at| pool.table.physical(at))
            .max()
            .unwrap();
        pool.facts.act_chunks = vec![(1024, 0), (2048, pool.facts.total_chunks - top)];
        pool.set_current_rung_idx(0);
        let late = pool.landing.values_mut().next().expect("one on its way");
        late.since -= LATE * 2;
        let count = |eng: &MockPoolEngine| (eng.kv_copies_settled, eng.slot_copies.len());
        let before = count(&eng);
        assert!(matches!(
            pool.ensure_fire_tokens(&mut eng, 2048, &mut events),
            Err(Error::Exhausted {
                resource: engine::error::FIRE_RUNG,
                ..
            })
        ));
        assert_eq!(count(&eng), before);
        assert_eq!(pool.max_fire_tokens(), 1024);

        for token in std::mem::take(&mut eng.landing) {
            eng.sink.as_ref().unwrap()(token, engine::Landing::Landed);
        }
        let tokens = pool.ensure_fire_tokens(&mut eng, 2048, &mut events);
        assert_eq!(tokens.unwrap(), 2048);
    }

    /// The chunks to open as [`VmPool::idle_chunks_to_open`] chooses them,
    /// each choice costed in full for every candidate.
    fn chunks_to_open_in_full(
        pool: &VmPool,
        limit: u32,
        below: u32,
        wanted: usize,
    ) -> Vec<(u32, Vec<ChunkReclaim>, bool)> {
        let below_it = |at: u32| pool.table.physical(at).is_some_and(|p| p < below);
        let mut idle = pool.chunk_reclaim_actions();
        let mut room: HashMap<ShapeId, usize> = HashMap::new();
        for (&at, chunk) in &pool.open_chunks {
            if below_it(at) {
                *room.entry(chunk.shape).or_default() += chunk.free_indices.len();
            }
        }
        let mut opens = Vec::new();
        while opens.len() < wanted {
            let mut best: Option<((ReclaimCost, usize, u32), BTreeSet<ChunkReclaim>)> = None;
            for (&at, held) in &idle {
                let chunk = &pool.open_chunks[&at];
                let phys = pool.table.physical(at).unwrap();
                let live = chunk.slots_per_chunk as usize - chunk.free_indices.len() - held.len();
                if (below..limit).contains(&phys) || live > 0 && phys >= limit {
                    continue;
                }
                let own = if below_it(at) {
                    chunk.free_indices.len()
                } else {
                    0
                };
                let free = room.get(&chunk.shape).copied().unwrap_or(0);
                let mut short = live.saturating_sub(free.saturating_sub(own));
                let mut others: Vec<(usize, u32)> = (idle.iter())
                    .filter(|&(&o, _)| {
                        o != at && below_it(o) && pool.open_chunks[&o].shape == chunk.shape
                    })
                    .map(|(&o, held)| (held.len(), o))
                    .collect();
                others.sort_unstable_by(|a, b| b.cmp(a));
                let mut actions: BTreeSet<ChunkReclaim> = held.iter().copied().collect();
                for (slots, other) in others {
                    if short == 0 {
                        break;
                    }
                    actions.extend(&idle[&other]);
                    short = short.saturating_sub(slots);
                }
                if short > 0 {
                    continue;
                }
                let Some(cost) = pool.chunk_reclaim_cost(&actions) else {
                    continue;
                };
                let key = (cost, live, at);
                if best.as_ref().is_none_or(|(old, _)| key < *old) {
                    best = Some((key, actions));
                }
            }
            let Some(((_, live, at), actions)) = best else {
                break;
            };
            idle.remove(&at);
            let shape = pool.open_chunks[&at].shape;
            if below_it(at) {
                let left = room.entry(shape).or_default();
                *left = left.saturating_sub(pool.open_chunks[&at].free_indices.len());
            }
            for (&other, held) in &mut idle {
                let before = held.len();
                held.retain(|action| !actions.contains(action));
                if below_it(other) {
                    *room.entry(pool.open_chunks[&other].shape).or_default() += before - held.len();
                }
            }
            let left = room.entry(shape).or_default();
            *left = left.saturating_sub(live);
            opens.push((at, actions.into_iter().collect(), live > 0));
        }
        opens
    }

    /// Over pools of pages and records pinned, set aside and idle in either
    /// way, the choice by running sums is the one costed in full.
    #[test]
    fn the_chunks_a_rung_opens_are_the_cheapest_of_all() {
        const MODES: [UnpinMode; 3] = [
            UnpinMode::Preserve,
            UnpinMode::Movable,
            UnpinMode::Droppable,
        ];
        let (mut chosen, mut moved, mut seen) = (0, 0, BTreeSet::new());
        for seed in 1..=300u64 {
            let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut draw = |n: u32| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 33) as u32 % n
            };
            let (mut pool, mut eng) = record_pool(3, 5, 12);
            pool.supports_tiers = true;
            pool.host_tier = TierPool::new(MemoryDomain::HostPinned, draw(6));
            let mut ev = Vec::new();
            let (mut pages, mut records) = (Vec::new(), Vec::new());
            for id in 1..=80 {
                if draw(4) == 0 {
                    if pool.alloc_record(&mut eng, id, &mut ev).is_ok() {
                        records.push(id);
                    }
                } else if pool
                    .alloc_pages(&mut eng, PageKind::Kv, &[id], &mut ev)
                    .is_ok()
                {
                    pages.push(id);
                }
            }
            for id in pages {
                match draw(6) {
                    0 => pool.free_pages(PageKind::Kv, &[id]).unwrap(),
                    k @ 1..=3 => pool
                        .unpin_pages(
                            &mut eng,
                            PageKind::Kv,
                            &[id],
                            MODES[k as usize - 1],
                            &mut ev,
                        )
                        .unwrap(),
                    _ => {}
                }
            }
            for id in records {
                match draw(6) {
                    0 => pool.free_records(&[id]).unwrap(),
                    k @ 1..=3 => pool
                        .unpin_records(&mut eng, &[id], MODES[k as usize - 1], &mut ev)
                        .unwrap(),
                    _ => {}
                }
            }
            let top = pool.committed_phys_limit();
            let limit = top - draw(4);
            let wanted = 1 + draw(4) as usize;
            let fast = pool.idle_chunks_to_open(limit, limit, wanted);
            let full = chunks_to_open_in_full(&pool, limit, limit, wanted);
            assert_eq!(fast, full, "seed {seed}");
            chosen += fast.len();
            moved += fast.iter().filter(|open| open.2).count();
            seen.extend(fast.iter().flat_map(|open| open.1.iter().map(|a| a.0)));
        }
        assert!(chosen > 200 && moved > 20, "{chosen} chosen, {moved} moved");
        assert_eq!(seen.len(), 3, "each way of going is chosen");
    }

    /// A full host drops what was used longest ago, and says so before
    /// anything can be read there: the page is gone from then on, and a pin
    /// of it is refused by name, never answered with another page's slot.
    #[test]
    fn a_full_host_drops_the_oldest_idle_pages_and_says_so() {
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(2, 12, UnpinMode::Movable);
        // Twelve prompts, five on the device beside the room kept free, two
        // below.
        assert_eq!(evicted(&events), (1..=10).collect::<Vec<u32>>());
        assert!(matches!(
            pool.pin_pages(&mut eng, PageKind::Kv, &[1], &mut events),
            Err(Error::NotResident { id: 1, .. })
        ));
        pool.pin_pages(&mut eng, PageKind::Kv, &[11, 12], &mut events)
            .expect("the oldest left on the host");
    }

    /// Work set aside takes the host's room from idle cache, whatever its
    /// age, and is refused only where work set aside fills the tier.
    #[test]
    fn work_set_aside_takes_the_hosts_room_from_idle_cache() {
        let (mut pool, mut eng, mut events) = pool_of_idle_prompts(2, 7, UnpinMode::Movable);
        assert!(evicted(&events).is_empty(), "two prompts fill the host");
        // Every prompt still on the device is set aside work.
        let aside: Vec<u32> = (5..=14).collect();
        pool.pin_pages(&mut eng, PageKind::Kv, &aside, &mut events)
            .unwrap();
        pool.unpin_pages(
            &mut eng,
            PageKind::Kv,
            &aside,
            UnpinMode::Preserve,
            &mut events,
        )
        .unwrap();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[98, 99], &mut events)
            .expect("the room kept free");
        pool.alloc_pages(&mut eng, PageKind::Kv, &[96, 97], &mut events)
            .expect("the room kept free");
        assert!(evicted(&events).is_empty());
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101, 102, 103], &mut events)
            .expect("two chunks of it go below");
        assert_eq!(evicted(&events), vec![1, 2, 3, 4], "for the idle there");
        assert!(matches!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[104, 105], &mut events),
            Err(Error::Exhausted { .. })
        ));
        assert_eq!(evicted(&events), vec![1, 2, 3, 4], "none set aside goes");
    }

    /// A run of adjacent chunks a guest binds takes the lent ones in its
    /// way, all in one residency told before the run is handed out.
    #[test]
    fn a_guests_run_takes_several_lent_chunks_at_once() {
        let (mut pool, mut eng) = streaming_pool();
        pool.instance_shape = pool.kv_shape;
        // Segments of 10 chunks: a run lies inside one.
        (pool.segment_chunks, pool.max_segments) = (10, 4);
        pool.run_chunks = 10;
        pool.committed_segments = 4;
        pool.boot_weights(&mut eng).unwrap();
        let (meta, before) = (pool.instance_shape.unwrap(), eng.residencies.len());
        let first = pool
            .alloc_contiguous_chunk_run(&mut eng, meta, 5, &mut Vec::new())
            .expect("the lent chunks give way");
        assert_eq!(eng.residencies.len(), before + 1, "one give-back");
        let start = pool.table.physical(first).unwrap();
        let named = chunks_named(eng.residencies.last().unwrap());
        for off in 0..5 {
            assert!(!named.contains(&pool.table.logical(start + off).unwrap()));
        }
    }

    /// A budget that ends inside a segment the card cannot back whole: the
    /// request that comes to it is no failure of the device's but a full
    /// pool, whose target says so from then on.
    #[test]
    fn a_segment_the_device_refuses_ends_the_pool_there() {
        let (mut pool, mut eng) = lending_pool_with(40, Vec::new());
        pool.supports_pool = true;
        pool.facts.segments.growth = Growth::Bottom;
        (pool.committed_segments, eng.backs) = (2, 15);
        let stated = pool.target_kv_capacity_pages();
        let mut events = Vec::new();
        // The null chunk and 29 of two pages each are backed.
        for page in 1..=58 {
            pool.alloc_pages(&mut eng, PageKind::Kv, &[page], &mut events)
                .unwrap_or_else(|why| panic!("page {page}: {why}"));
        }
        assert!(stated > 58, "{stated}");
        assert!(matches!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[59], &mut events),
            Err(Error::Exhausted { .. })
        ));
        assert_eq!(pool.committed_segments, 15);
        assert!(pool.target_kv_capacity_pages() <= 58);
        pool.free_pages(PageKind::Kv, &[7]).unwrap();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[59], &mut events)
            .expect("a page let go is room again");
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

    /// A pool whose records (3 pieces, 4 to a chunk) lie as parks leave
    /// them: records 1 to 4 taken one after another straddle chunks, then
    /// 2 and 4 are given up. Kv holds every other chunk, full. What is
    /// left: record 1 in chunk a (3 of 4), record 3 two pieces in chunk b
    /// (2 of 4) and one in chunk c (1 of 4): 6 slots, 2 chunks' worth, in 3.
    /// A pool of kv (2 pages a chunk) and records of `pieces` pieces,
    /// `per_chunk` to a chunk, `total` chunks.
    fn record_pool(pieces: u32, per_chunk: u32, total: u32) -> (VmPool, MockPoolEngine) {
        let mk = |id, kind, slot_bytes, slots_per_chunk| SlotShape {
            id: ShapeId(id),
            kind,
            slot_bytes,
            slots_per_chunk,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::State,
        };
        let shapes = vec![
            mk(
                0,
                SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                1024,
                2,
            ),
            mk(
                2,
                SlotKind::Fixed { pieces },
                2048 / u64::from(per_chunk),
                per_chunk,
            ),
            SlotShape {
                role: SlotRole::RsBuffer,
                ..mk(
                    3,
                    SlotKind::List {
                        tokens: 1,
                        rate: 1,
                        window: None,
                    },
                    1024,
                    2,
                )
            },
        ];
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
            ..ChunkFacts::default()
        };
        let (mut pool, eng) = (VmPool::new(), MockPoolEngine::new(total));
        pool.init(&facts, dev_domain(), Some(eng.table.clone()));
        (pool, eng)
    }

    /// A pool whose records (3 pieces, 4 to a chunk) lie as parks leave
    /// them: records 1 to 4 taken one after another straddle chunks, then
    /// 2 and 4 are given up. Kv holds every other chunk, full. What is
    /// left: record 1 in chunk a (3 of 4), record 3 two pieces in chunk b
    /// (2 of 4) and one in chunk c (1 of 4): 6 slots, 2 chunks' worth, in 3.
    fn pool_with_scattered_records() -> (VmPool, MockPoolEngine, [u32; 3]) {
        let (mut pool, mut eng) = record_pool(3, 4, 6);
        let mut ev = Vec::new();
        for id in 1..=4 {
            pool.alloc_record(&mut eng, id, &mut ev).unwrap();
        }
        // Kv takes what is left.
        for page in 0..64 {
            if pool
                .alloc_pages(&mut eng, PageKind::Kv, &[page], &mut ev)
                .is_err()
            {
                break;
            }
        }
        pool.free_records(&[2, 4]).unwrap();
        let mut chunks: Vec<u32> = record_slots(&pool, 1)
            .into_iter()
            .chain(record_slots(&pool, 3))
            .map(|slot| slot / 4)
            .collect();
        chunks.sort_unstable();
        chunks.dedup();
        let chunks: [u32; 3] = chunks.try_into().expect("records 1 and 3 lie in 3 chunks");
        assert!(pool.free_logical.is_empty(), "no chunk free");
        (pool, eng, chunks)
    }

    /// With experts in a lent chunk and records whose holes add up to a
    /// chunk, kv takes the chunk the records are packed out of; the loan
    /// stands.
    #[test]
    fn records_are_packed_before_the_loan_gives_way() {
        let (mut pool, mut eng, _) = pool_with_scattered_records();
        pool.named = streaming_pool().0.facts.weights.clone();
        // A chunk of kv is lent instead.
        let pages: Vec<u32> = (0..64)
            .filter(|&page| pool.page_get(PageKind::Kv, page).is_some())
            .collect();
        pool.free_pages(PageKind::Kv, &pages[..2]).unwrap();
        let chunk = pool.free_logical.pop_first().expect("two pages a chunk");
        pool.lent.insert(chunk, ShapeId(10));
        pool.named_places.insert(chunk, 0);

        pool.alloc_pages(&mut eng, PageKind::Kv, &[100], &mut Vec::new())
            .unwrap();
        assert_eq!(pool.record_chunks_relocated(), 1);
        assert!(pool.lent.contains_key(&chunk), "the loan stands");
    }

    fn record_slots(pool: &VmPool, id: u32) -> Vec<u32> {
        match pool.records.get(&id) {
            Some(RecordState::Pinned { pieces } | RecordState::UnpinnedResident { pieces, .. }) => {
                pieces
                    .iter()
                    .flat_map(|(_, slots)| slots.iter().copied())
                    .collect()
            }
            state => panic!("record {id} is {state:?}"),
        }
    }

    #[test]
    /// The runtime counts records as if packed, so kv it was granted room
    /// for finds the records' free slots scattered over their chunks (the
    /// slots parked records left) and no chunk free. The pool packs the
    /// records: the emptiest record chunk's pieces move into the others'
    /// holes, on the device, and kv takes the chunk. Each record keeps its
    /// id and its pin; no slot is shared; nothing moves into the chunk
    /// being emptied.
    fn kv_takes_a_chunk_the_records_are_packed_out_of_in_stream_order() {
        let (mut pool, mut eng, chunks) = pool_with_scattered_records();
        let before = [record_slots(&pool, 1), record_slots(&pool, 3)];
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100], &mut ev)
            .expect("the records' holes make kv's chunk");
        assert_eq!(pool.record_chunks_relocated(), 1);
        let after = [record_slots(&pool, 1), record_slots(&pool, 3)];
        assert_eq!(after[0], before[0], "record 1 filled no hole of its own");
        let moved: Vec<(u32, u32)> = before[1]
            .iter()
            .zip(&after[1])
            .filter(|(old, new)| old != new)
            .map(|(&old, &new)| (old, new))
            .collect();
        // The emptiest chunk held one piece of record 3: that one moved.
        assert_eq!(moved.len(), 1, "{before:?} -> {after:?}");
        let victim = moved[0].0 / 4;
        let emptiest = *chunks
            .iter()
            .min_by_key(|&&c| before.concat().iter().filter(|slot| *slot / 4 == c).count())
            .unwrap();
        assert_eq!(
            victim, emptiest,
            "the emptiest record chunk is the one emptied"
        );
        assert_ne!(moved[0].1 / 4, victim, "never into the chunk emptied");
        let mut all: Vec<u32> = after.concat();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), 6, "no two pieces share a slot");
        assert!(after.concat().iter().all(|slot| slot / 4 != victim));
        // The engine was asked to move exactly that record, from its old
        // pieces to its new, and settled before the chunk went to kv.
        assert_eq!(eng.record_moves.len(), 1);
        let (from, to) = &eng.record_moves[0];
        let flat =
            |p: &RecordPieces| -> Vec<u32> { p.iter().flat_map(|(_, s)| s.clone()).collect() };
        assert_eq!(
            (flat(from), flat(to)),
            (before[1].clone(), after[1].clone())
        );
        assert_eq!(eng.kv_copies_settled, eng.kv_copies.len());
        assert_eq!(
            pool.open_chunks.get(&victim).map(|chunk| chunk.shape),
            Some(ShapeId(0)),
            "kv took the chunk emptied"
        );
        assert!(matches!(
            pool.records.get(&3),
            Some(RecordState::Pinned { .. })
        ));
        // The chunk's other slot is kv's too; then the records are packed,
        // and the next page has no room, and says so.
        pool.alloc_pages(&mut eng, PageKind::Kv, &[101], &mut ev)
            .expect("the chunk won holds two kv pages");
        assert!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[102], &mut ev)
                .is_err()
        );
        assert!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[103], &mut ev)
                .is_err()
        );
        assert_eq!(pool.record_chunks_relocated(), 1, "nothing moved back");
    }

    /// Room records are packed out of is stated, records in use among them,
    /// and is there for a flush's pages and for a bind's run or part of a
    /// chunk: withheld, a chat it was enough for waited, alone on the device.
    /// Where the pool may not pack it is not stated.
    #[test]
    fn room_the_records_are_packed_out_of_is_stated_and_given() {
        for takes in ["pages", "a run", "slots of one chunk"] {
            let (mut pool, mut eng, _) = pool_with_scattered_records();
            let mut ev = Vec::new();
            if takes == "a run" {
                // Kv lets a chunk go: with the records' one, a run of two.
                let pages: Vec<u32> = (0..64)
                    .filter(|&page| pool.page_get(PageKind::Kv, page).is_some())
                    .collect();
                pool.free_pages(PageKind::Kv, &pages[..2]).unwrap();
            }
            let stated = pool.target_kv_capacity_pages();
            pool.note_device_geometry(InstanceId(1));
            assert_eq!(
                pool.target_kv_capacity_pages(),
                stated - 2,
                "a chunk of two"
            );
            pool.device_geometry.clear();
            let meta = pool.shapes_by_id[&ShapeId(3)];
            if takes == "slots of one chunk" {
                pool.alloc_contiguous_slots(&mut eng, meta, 2, &mut ev)
                    .expect("two slots side by side");
            } else if takes == "a run" {
                let mut need = GuestNeed::default();
                need.run(2, 1);
                pool.make_room_for(&mut eng, &need).unwrap();
                pool.alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
                    .expect("a run of two chunks");
            } else {
                pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut ev)
                    .expect("two pages");
                assert_eq!(pool.target_kv_capacity_pages(), stated);
            }
            assert_eq!(pool.record_chunks_relocated(), 1);
            assert!(record_slots(&pool, 1).len() == 3 && record_slots(&pool, 3).len() == 3);
        }
    }

    /// An idle record's slots are stated as room, and lie scattered like any
    /// record's. Given up it leaves no chunk free, but slots enough for a
    /// pack, and the same take gets the chunk: a page's, slots of one chunk,
    /// or a run. Of two idle records one is enough, and the newer one stays.
    #[test]
    fn a_take_packs_the_room_one_idle_record_leaves() {
        for mode in [
            UnpinMode::Droppable,
            UnpinMode::Movable,
            UnpinMode::Preserve,
        ] {
            for takes in ["a page", "slots of one chunk", "a run"] {
                // Five records of 3 slots in four chunks, one slot free. Kv
                // holds the one chunk left.
                let (mut pool, mut eng) = record_pool(3, 4, 6);
                let mut ev = Vec::new();
                // (what is set aside only moves to the host)
                let facts = ChunkFacts {
                    host_chunks: 4,
                    ..pool.facts.clone()
                };
                pool.init(&facts, dev_domain(), Some(eng.table.clone()));
                for id in 1..=5 {
                    pool.alloc_record(&mut eng, id, &mut ev).unwrap();
                }
                pool.alloc_pages(&mut eng, PageKind::Kv, &[0, 1], &mut ev)
                    .unwrap();
                assert!(pool.free_logical.is_empty(), "no chunk free");
                pool.unpin_records(&mut eng, &[2], mode, &mut ev).unwrap();
                pool.unpin_records(&mut eng, &[4], mode, &mut ev).unwrap();
                assert!(pool.record_chunks_to_pack(u32::MAX).is_empty());
                let meta = pool.shapes_by_id[&ShapeId(3)];
                if takes == "a page" {
                    pool.alloc_pages(&mut eng, PageKind::Kv, &[2], &mut ev)
                        .expect(takes);
                } else if takes == "slots of one chunk" {
                    pool.alloc_contiguous_slots(&mut eng, meta, 2, &mut ev)
                        .expect(takes);
                } else {
                    // Kv's chunk and the records' one.
                    pool.free_pages(PageKind::Kv, &[0, 1]).unwrap();
                    pool.alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
                        .expect(takes);
                }
                assert_eq!(pool.record_chunks_relocated(), 1);
                let there = |id: u32| {
                    matches!(
                        pool.records.get(&id),
                        Some(RecordState::UnpinnedResident { .. })
                    )
                };
                assert_eq!((there(2), there(4)), (false, true), "{mode:?}, {takes}");
            }
        }
    }

    /// A run that all the idle records gone would not make room for takes
    /// none of them: a program that waits asks again and again.
    #[test]
    fn a_run_no_idle_record_makes_room_for_leaves_them() {
        let (mut pool, mut eng) = record_pool(3, 4, 6);
        let mut ev = Vec::new();
        for id in 1..=5 {
            pool.alloc_record(&mut eng, id, &mut ev).unwrap();
        }
        let ids = [2, 4];
        pool.unpin_records(&mut eng, &ids, UnpinMode::Droppable, &mut ev)
            .unwrap();
        // One chunk is free, and the seven slots of 2 and 4 and between make
        // one more.
        let meta = pool.shapes_by_id[&ShapeId(3)];
        let run = pool.alloc_contiguous_chunk_run(&mut eng, meta, 3, &mut ev);
        assert!(matches!(run, Err(Error::Exhausted { .. })), "{run:?}");
        let idle = |id| matches!(pool.records[id], RecordState::UnpinnedResident { .. });
        assert!(ids.iter().all(idle));
        pool.alloc_contiguous_chunk_run(&mut eng, meta, 2, &mut ev)
            .expect("a run of two");
    }

    /// Free slots short of a chunk are neither stated nor withheld, and the
    /// buffered rows' are withheld as before, for no pack frees theirs.
    #[test]
    fn room_no_pack_frees_stays_withheld() {
        let (mut pool, mut eng, _) = pool_with_scattered_records();
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100, 101], &mut ev)
            .unwrap();
        let stated = pool.target_kv_capacity_pages();
        assert!(pool.record_chunks_to_pack(u32::MAX).is_empty());
        let refused = pool.alloc_pages(&mut eng, PageKind::Kv, &[102], &mut ev);
        assert!(matches!(refused, Err(Error::Exhausted { .. })));
        // Two chunks of rows, a page of each let go.
        pool.free_pages(PageKind::Kv, &[100, 101]).unwrap();
        let kv: Vec<u32> = (0..64)
            .filter(|&page| pool.page_get(PageKind::Kv, page).is_some())
            .collect();
        pool.free_pages(PageKind::Kv, &kv[..2]).unwrap();
        pool.alloc_pages(&mut eng, PageKind::RsBuffer, &[1, 2, 3, 4], &mut ev)
            .unwrap();
        assert_eq!(pool.target_kv_capacity_pages(), stated);
        pool.free_pages(PageKind::RsBuffer, &[1, 3]).unwrap();
        assert!(pool.packs_records());
        assert_eq!(pool.target_kv_capacity_pages(), stated - 2);
    }

    /// Records of two shapes in four chunks each, no chunk free. The first
    /// shape's chunks are the emptier (3 free slots of 16) and give no
    /// chunk; the second's (2 of 8) give one.
    fn pool_with_two_record_shapes() -> (VmPool, MockPoolEngine) {
        let (mut pool, eng) = record_pool(1, 16, 9);
        let other = ShapeMeta {
            id: ShapeId(4),
            slots_per_chunk: 8,
            slot_bytes: 256,
            pieces: 1,
        };
        pool.shapes_by_id.insert(other.id, other);
        pool.record_shapes.push(other);
        for id in 0..8 {
            let (shape, spc, live) = [(ShapeId(2), 16, 13), (other.id, 8, 6)][id as usize % 2];
            let logical = pool.free_logical.pop_first().expect("a free chunk");
            let mut chunk = OpenChunk::new(shape, spc);
            let slots = (0..live).map(|_| chunk.alloc_one(logical).unwrap());
            let pieces = vec![(shape, slots.collect())];
            pool.open_chunks.insert(logical, chunk);
            pool.non_full_chunks
                .entry(shape)
                .or_default()
                .insert(logical);
            pool.records.insert(id, RecordState::Pinned { pieces });
        }
        (pool, eng)
    }

    /// Of two record shapes the one with the emptier chunks has not a chunk's
    /// worth of free slots, the other has: it is stated, and packed.
    #[test]
    fn a_shape_that_gives_no_chunk_hides_none_that_does() {
        let (mut pool, mut eng) = pool_with_two_record_shapes();
        assert_eq!(pool.record_chunks_to_pack(u32::MAX), [(ShapeId(4), 1)]);
        assert!(
            pool.free_chunk_by_packing_records(&mut eng, u32::MAX)
                .unwrap()
        );
        assert!(pool.record_chunks_to_pack(u32::MAX).is_empty());
    }

    /// Records of two pieces: one in a chunk of its own, one of four to a
    /// chunk. 1 and 4 lie in one chunk of the second shape, 5 alone in
    /// another, 6 and 7 on the host, and kv holds what else there is: the
    /// second shape's five free slots would give a chunk.
    fn pool_with_a_record_alone_in_its_chunk() -> (VmPool, MockPoolEngine) {
        let (mut pool, mut eng) = record_pool(1, 1, 10);
        let facts = ChunkFacts {
            host_chunks: 8,
            ..pool.facts.clone()
        };
        pool.init(&facts, dev_domain(), Some(eng.table.clone()));
        let other = ShapeMeta {
            id: ShapeId(4),
            slots_per_chunk: 4,
            slot_bytes: 512,
            pieces: 1,
        };
        pool.shapes_by_id.insert(other.id, other);
        pool.record_shapes.push(other);
        let mut ev = Vec::new();
        for id in 1..=7 {
            pool.alloc_record(&mut eng, id, &mut ev).unwrap();
        }
        pool.unpin_records(&mut eng, &[6, 7], UnpinMode::Preserve, &mut ev)
            .unwrap();
        for id in [6, 7] {
            assert!(pool.swap_out_record(&mut eng, id, &mut ev).unwrap());
        }
        pool.free_records(&[2, 3]).unwrap();
        let mut page = 0;
        while !pool.free_logical.is_empty() {
            pool.alloc_pages(&mut eng, PageKind::Kv, &[page, page + 1], &mut ev)
                .unwrap();
            page += 2;
        }
        assert_eq!(pool.record_chunks_to_pack(u32::MAX), [(ShapeId(4), 1)]);
        (pool, eng)
    }

    fn record_pieces(pool: &VmPool, id: u32) -> RecordPieces {
        match &pool.records[&id] {
            RecordState::Pinned { pieces } | RecordState::UnpinnedResident { pieces, .. } => {
                pieces.clone()
            }
            RecordState::Swapped { .. } => panic!("record {id} lies on the device"),
        }
    }

    /// Every record on the device lies in slots that are its own.
    fn records_lie_apart(pool: &VmPool) {
        let mut seen = BTreeSet::new();
        for (&id, state) in &pool.records {
            if matches!(state, RecordState::Swapped { .. }) {
                continue;
            }
            for (shape, slots) in record_pieces(pool, id) {
                let spc = pool.shapes_by_id[&shape].slots_per_chunk;
                for slot in slots {
                    let chunk = pool.open_chunks.get(&(slot / spc));
                    assert!(
                        chunk.is_some_and(|chunk| chunk.shape == shape
                            && !chunk.free_indices.contains(&(slot % spc))),
                        "record {id} lies in slot {slot} of {shape:?}, which is no record's"
                    );
                    assert!(seen.insert((shape, slot)), "two records in slot {slot}");
                }
            }
        }
    }

    /// Records come back together, one idle on the device among them, and
    /// there is no room for all: that one is idle again, in its own slots.
    /// (A take for a record moves none: whoever takes for one may hold the
    /// places of others, as this return does.)
    #[test]
    fn a_return_refused_leaves_every_record_its_slots() {
        let (mut pool, mut eng) = pool_with_a_record_alone_in_its_chunk();
        let mut ev = Vec::new();
        pool.unpin_records(&mut eng, &[5], UnpinMode::Preserve, &mut ev)
            .unwrap();
        let back = pool.pin_records(&mut eng, &[5, 6, 7], &mut ev);
        assert!(matches!(back, Err(Error::Exhausted { .. })), "{back:?}");
        records_lie_apart(&pool);
        assert_eq!(pool.record_chunks_relocated(), 0);
    }

    /// Of a record of two shapes one part could need a chunk that only a pack
    /// of the other gives, and a record's take packs none: beside two shapes
    /// such room is not stated. With one a record takes the free slots as
    /// they lie, and the figure is the same while a frame is translated.
    #[test]
    fn room_a_record_could_not_be_given_is_withheld() {
        for (mut pool, stated) in [
            (pool_with_two_record_shapes().0, false),
            (pool_with_scattered_records().0, true),
        ] {
            assert_eq!(pool.record_chunks_to_pack(u32::MAX).len(), 1);
            let figure = pool.target_kv_capacity_pages();
            pool.growing_records = true;
            assert_eq!(pool.target_kv_capacity_pages(), figure);
            pool.growing_records = false;
            pool.note_device_geometry(InstanceId(1));
            let bare = pool.target_kv_capacity_pages();
            assert_eq!(figure, bare + if stated { 2 } else { 0 });
        }
    }

    /// Buffered rows take the chunk the records are packed out of, as the
    /// runtime counts on ([`VmPool::packs_records`]); not beside a program
    /// that lays its geometry out on the device.
    #[test]
    fn buffered_rows_take_a_chunk_the_records_are_packed_out_of() {
        let (mut pool, mut eng, _) = pool_with_scattered_records();
        assert!(pool.packs_records());
        pool.note_device_geometry(InstanceId(1));
        let rows = |pool: &mut VmPool, eng: &mut MockPoolEngine, pages: &[u32]| {
            pool.alloc_pages(eng, PageKind::RsBuffer, pages, &mut Vec::new())
        };
        assert!(rows(&mut pool, &mut eng, &[1, 2]).is_err());
        pool.device_geometry.clear();
        rows(&mut pool, &mut eng, &[1, 2]).expect("a chunk of two pages");
        assert_eq!(pool.record_chunks_relocated(), 1);
        assert!(rows(&mut pool, &mut eng, &[3]).is_err(), "none scattered");
    }

    #[test]
    /// A record moved leaves nothing under its old first piece: what the
    /// engine keeps by key goes with it, and the record that takes that
    /// slot next inherits none of it.
    fn a_record_moved_leaves_nothing_under_its_old_key() {
        let (mut pool, mut eng, _) = pool_with_scattered_records();
        let old = record_slots(&pool, 3);
        eng.keyed.insert(old[0], 33);
        eng.keyed.insert(record_slots(&pool, 1)[0], 11);
        let mut ev = Vec::new();
        pool.alloc_pages(&mut eng, PageKind::Kv, &[100], &mut ev)
            .unwrap();
        let new = record_slots(&pool, 3);
        if new[0] != old[0] {
            assert_eq!(eng.keyed.get(&old[0]), None, "its old key holds nothing");
        }
        assert_eq!(
            eng.keyed.get(&new[0]),
            Some(&33),
            "its kept state went with it"
        );
        // Every freed slot goes to the next record: none of them names what
        // record 3 or record 1 kept.
        pool.free_pages(PageKind::Kv, &[100]).unwrap();
        pool.alloc_record(&mut eng, 5, &mut ev).unwrap();
        let fresh = record_slots(&pool, 5);
        assert!(fresh.iter().all(|slot| !new.contains(slot)));
        assert_eq!(
            eng.keyed.get(&fresh[0]),
            None,
            "the new record inherits nothing"
        );
        assert_eq!(eng.keyed.get(&record_slots(&pool, 1)[0]), Some(&11));
    }

    /// A record whose ring has not grown to its shape's pieces is moved by
    /// the pieces a fire names it by, and keeps those it holds.
    #[test]
    fn a_record_of_a_short_ring_is_moved_whole() {
        let (mut pool, mut eng) = record_pool(3, 4, 4);
        pool.ring = Some((ShapeId(2), 16));
        let mut ev = Vec::new();
        for id in 1..=8 {
            pool.alloc_record(&mut eng, id, &mut ev).unwrap();
        }
        let old = record_slots(&pool, 1);
        assert_eq!(old.len(), 1, "a new ring holds one piece");
        pool.free_records(&[2, 3, 4, 6]).unwrap();
        let limit = pool.committed_phys_limit();
        assert!(
            pool.relocate_record_chunk(&mut eng, old[0] / 4, limit)
                .unwrap()
        );
        let new = record_slots(&pool, 1);
        let named = |slot| vec![(ShapeId(2), vec![slot; 3])];
        assert_eq!(eng.record_moves, [(named(old[0]), named(new[0]))]);
    }

    #[test]
    /// Where pieces may not move (another shard of the group names slots
    /// before its fire), the pool packs nothing and says no.
    fn records_stay_put_where_moves_are_barred() {
        let (mut pool, mut eng, _) = pool_with_scattered_records();
        pool.bar_kv_moves(true);
        let before = [record_slots(&pool, 1), record_slots(&pool, 3)];
        let mut ev = Vec::new();
        assert!(
            pool.alloc_pages(&mut eng, PageKind::Kv, &[100], &mut ev)
                .is_err()
        );
        assert_eq!(pool.record_chunks_relocated(), 0);
        assert!(eng.record_moves.is_empty());
        assert_eq!([record_slots(&pool, 1), record_slots(&pool, 3)], before);
    }

    #[test]
    /// Two records lie in the chunk being emptied, and the engine moves the
    /// first and fails the second: the first stays moved (the engine names
    /// it by its new pieces now), the second stays where it was, no slot is
    /// held twice or lost, and the chunk is not given back.
    fn a_move_that_fails_partway_keeps_what_moved() {
        // Records of 3 pieces, 5 to a chunk: 1 in c0, 2 across c0 and c1,
        // 3 in c1, 4 across c1 and c2, 5 in c2. Without 1 and 3, chunk c1
        // holds one piece of 2 and one of 4.
        let (mut pool, mut eng) = record_pool(3, 5, 4);
        let mut ev = Vec::new();
        for id in 1..=5 {
            pool.alloc_record(&mut eng, id, &mut ev).unwrap();
        }
        pool.free_records(&[1, 3]).unwrap();
        let victim = record_slots(&pool, 2)[2] / 5;
        assert!(
            record_slots(&pool, 4)[0] / 5 == victim,
            "4 starts in 2's last chunk"
        );
        let before = [record_slots(&pool, 2), record_slots(&pool, 4)];
        eng.fail_move = Some(1);
        let limit = pool.committed_phys_limit();
        assert!(pool.relocate_record_chunk(&mut eng, victim, limit).is_err());
        assert_eq!(eng.record_moves.len(), 1, "one record moved");
        let flat =
            |p: &RecordPieces| -> Vec<u32> { p.iter().flat_map(|(_, s)| s.clone()).collect() };
        let (moved_from, moved_to) = (&eng.record_moves[0].0, &eng.record_moves[0].1);
        let after = [record_slots(&pool, 2), record_slots(&pool, 4)];
        let (first, second) = if flat(moved_from) == before[0] {
            (0, 1)
        } else {
            (1, 0)
        };
        assert_eq!(
            after[first],
            flat(moved_to),
            "the record moved is named by its new pieces"
        );
        assert_eq!(after[second], before[second], "the record not moved stays");
        // Every slot the records hold is held once, and the pool counts as
        // used exactly the records' slots: nothing leaked, nothing freed
        // under a record.
        let mut all = after.concat();
        let held = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), held);
        let used: usize = pool
            .open_chunks
            .values()
            .filter(|chunk| chunk.shape == ShapeId(2))
            .map(|chunk| chunk.slots_per_chunk as usize - chunk.free_indices.len())
            .sum();
        assert_eq!(used, held + record_slots(&pool, 5).len());
        assert!(
            pool.open_chunks.contains_key(&victim),
            "the chunk is not given back"
        );
        assert_eq!(pool.record_chunks_relocated(), 0);
    }

    /// A flush places its pages and then asks a wider rung: 2,052 rows
    /// where 2,048 stand, the widest rung two chunks more than the pool
    /// has free. The rung is refused for room by its own name, the pages
    /// placed before it stand pinned, and the rung standing still serves
    /// every fire within it.
    #[test]
    fn a_rung_refused_for_room_says_so_and_what_its_flush_placed_stands() {
        let (mut pool, mut eng) = init_pool(8, 0, 0, false);
        pool.facts.act_chunks = vec![(1024, 0), (2048, 0), (2234, 2)];
        pool.set_current_rung_idx(1);
        let mut ev = Vec::new();
        let mut placed = Vec::new();
        for page in 1.. {
            if pool
                .alloc_pages(&mut eng, PageKind::Kv, &[page], &mut ev)
                .is_err()
            {
                break;
            }
            placed.push(page);
        }
        assert!(placed.len() > 4, "{placed:?}");
        let refused = pool.ensure_fire_tokens(&mut eng, 2052, &mut ev);
        assert!(
            matches!(
                refused,
                Err(Error::Exhausted {
                    resource: engine::error::FIRE_RUNG,
                    ..
                })
            ),
            "{refused:?}"
        );
        for &page in &placed {
            assert!(matches!(
                pool.page_get(PageKind::Kv, page),
                Some(PageState::Pinned { .. })
            ));
        }
        assert_eq!(pool.max_fire_tokens(), 2048);
        for rows in [1, 1024, 2048] {
            assert_eq!(
                pool.ensure_fire_tokens(&mut eng, rows, &mut ev).unwrap(),
                2048
            );
        }
        // From 1,024 standing, every lane of the batch still fits alone.
        pool.set_current_rung_idx(0);
        assert_eq!(
            pool.ensure_fire_tokens(&mut eng, 1024, &mut ev).unwrap(),
            1024
        );
    }

    /// Eight chunks of two slots, the first the instance's: kv pages 1 to
    /// 10 fill chunks 1 to 5, two to a chunk, records 100 and 101 (a chunk
    /// each) chunks 6 and 7, all pinned; then `pages` and `records` are
    /// suspended (unpinned, preserved), as an eviction leaves them.
    fn full_pool_with(pages: &[u32], records: &[u32]) -> (VmPool, MockPoolEngine) {
        let (mut pool, mut eng) = init_pool(8, 8, 0, true);
        let mut ev = Vec::new();
        let kv: Vec<u32> = (1..=10).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &kv, &mut ev)
            .unwrap();
        for id in [100, 101] {
            pool.alloc_record(&mut eng, id, &mut ev).unwrap();
        }
        assert_eq!(pool.free_chunks_below_limit(), 0);
        pool.unpin_pages(&mut eng, PageKind::Kv, pages, UnpinMode::Preserve, &mut ev)
            .unwrap();
        pool.unpin_records(&mut eng, records, UnpinMode::Preserve, &mut ev)
            .unwrap();
        (pool, eng)
    }

    fn record_swapped(pool: &VmPool, id: u32) -> bool {
        matches!(pool.records.get(&id), Some(RecordState::Swapped { .. }))
    }

    fn page_resident(pool: &VmPool, page: u32) -> bool {
        matches!(
            pool.page_get(PageKind::Kv, page),
            Some(PageState::Pinned { .. } | PageState::UnpinnedResident { .. })
        )
    }

    /// A recurrent state set aside leaves the device for the host, or for the
    /// disk where the host has no room, and its slots go to another state,
    /// which overwrites them. Back on the device it holds what it held. (Of the
    /// pool's two chunks one is the null chunk.)
    #[test]
    fn a_state_put_out_comes_back_as_it_was_after_its_slots_were_reused() {
        for (host, disk, tier) in [
            (1, 0, MemoryDomain::HostPinned),
            (0, 1, MemoryDomain::LocalDisk),
        ] {
            let (mut pool, mut eng) = init_pool(2, host, disk, true);
            let mut ev = Vec::new();
            let at = |slot: u32| (dev_domain(), ShapeId(2), slot);
            pool.alloc_record(&mut eng, 100, &mut ev).unwrap();
            let first = record_slots(&pool, 100);
            for (&slot, held) in first.iter().zip([7, 8]) {
                eng.contents.insert(at(slot), held);
            }
            pool.unpin_records(&mut eng, &[100], UnpinMode::Preserve, &mut ev)
                .unwrap();
            pool.alloc_record(&mut eng, 101, &mut ev).unwrap();
            assert!(
                matches!(pool.records.get(&100), Some(RecordState::Swapped { domain, .. }) if *domain == tier),
                "{tier:?}"
            );
            let mut reused = record_slots(&pool, 101);
            for &slot in &reused {
                eng.contents.insert(at(slot), 99);
            }
            reused.sort_unstable();
            assert_eq!(reused, first, "the other state took its slots");
            pool.free_records(&[101]).unwrap();
            pool.pin_records(&mut eng, &[100], &mut ev).unwrap();
            let back: Vec<u64> = (record_slots(&pool, 100).iter())
                .map(|&slot| eng.contents[&at(slot)])
                .collect();
            assert_eq!(back, [7, 8], "{tier:?}");
        }
    }

    /// Idle cache comes back up from a full host to a full device: what was set
    /// aside there makes the room, and wants the host's in turn, which is taken
    /// from the idle that waited longest: what is on its way up, were it not
    /// spared. It holds what it held, or it is refused; never what took its
    /// place. So does what went down for it.
    #[test]
    fn idle_cache_on_its_way_up_is_not_given_up_for_what_goes_down() {
        // (pages, or a record of two pieces; what is asked back at once)
        // (and whether something else idle there can go instead)
        for (kind, asked, another) in [
            (PageKind::Kv, &[1][..], true),
            (PageKind::Kv, &[1, 2], false),
            (PageKind::Record, &[1], false),
        ] {
            let record = kind == PageKind::Record;
            let (mut pool, mut eng) = init_pool(2, 1, 0, true);
            let mut ev = Vec::new();
            let shape = ShapeId(if record { 2 } else { 0 });
            let slots = |pool: &VmPool, id: u32| match (record, pool.page_get(kind, id)) {
                (true, _) => record_slots(pool, id),
                (_, Some(PageState::Pinned { device_slot })) => vec![device_slot],
                (_, other) => panic!("page {id} is {other:?}"),
            };
            let (idle, aside): (&[u32], &[u32]) = match record {
                true => (&[1], &[3]),
                false => (&[1, 2], &[3, 4]),
            };
            let hold = |id: u32, at: usize| u64::from(10 * id) + at as u64;
            for (ids, mode) in [(idle, UnpinMode::Movable), (aside, UnpinMode::Preserve)] {
                for &id in ids {
                    match record {
                        true => pool.alloc_record(&mut eng, id, &mut ev).unwrap(),
                        false => pool.alloc_pages(&mut eng, kind, &[id], &mut ev).unwrap(),
                    }
                    for (at, slot) in slots(&pool, id).into_iter().enumerate() {
                        (eng.contents).insert((dev_domain(), shape, slot), hold(id, at));
                    }
                }
                match record {
                    true => pool.unpin_records(&mut eng, ids, mode, &mut ev).unwrap(),
                    false => (pool.unpin_pages(&mut eng, kind, ids, mode, &mut ev)).unwrap(),
                }
                if mode == UnpinMode::Movable {
                    match record {
                        true => pool.move_or_drop_record(&mut eng, 1, &mut ev).unwrap(),
                        false => assert!(
                            pool.move_oldest_idle(&mut eng, None, None, &mut ev)
                                .unwrap()
                        ),
                    }
                }
            }
            let held = |pool: &VmPool, eng: &MockPoolEngine, id: u32| -> Vec<u64> {
                (slots(pool, id).into_iter())
                    .map(|slot| eng.contents[&(dev_domain(), shape, slot)])
                    .collect()
            };
            let meant = |id: u32| -> Vec<u64> {
                (0..1 + usize::from(record))
                    .map(|at| hold(id, at))
                    .collect()
            };
            let mut pin = |pool: &mut VmPool, eng: &mut MockPoolEngine, ids: &[u32]| match record {
                true => pool.pin_records(eng, ids, &mut ev),
                false => pool.pin_pages(eng, kind, ids, &mut ev),
            };
            let up = pin(&mut pool, &mut eng, asked);
            assert_eq!(up.is_ok(), another, "{kind:?} {asked:?}: {up:?}");
            if another {
                for &id in asked {
                    assert_eq!(held(&pool, &eng, id), meant(id), "{kind:?} {asked:?}: {id}");
                }
                match record {
                    true => pool.free_records(asked).unwrap(),
                    false => pool.free_pages(kind, asked).unwrap(),
                }
            } else {
                // Refused, it waits below as it did: idle, the oldest first.
                for &id in asked {
                    let mut gone = Vec::new();
                    assert!(pool.drop_oldest_below(u64::MAX, &mut gone));
                    assert!(matches!(
                        &gone[..],
                        [ShardEvent::EvictedDroppable { kind: of, pages }]
                            if (*of, &pages[..]) == (kind, &[id][..])
                    ));
                }
            }
            for &id in aside {
                pin(&mut pool, &mut eng, &[id]).expect("set aside, it comes back");
                assert_eq!(held(&pool, &eng, id), meant(id), "{kind:?} {asked:?}: {id}");
                match record {
                    true => pool.free_records(&[id]).unwrap(),
                    false => pool.free_pages(kind, &[id]).unwrap(),
                }
            }
        }
    }

    /// A wider fire's rung wants the chunk above its limit moved, and none
    /// below is free. A suspended set's pages lie one in each of four kv
    /// chunks, its record alone in a chunk: the record goes below the
    /// device, in this one call, and opens the chunk; no page goes, as
    /// none of them empties one. Nothing pinned moves off the device.
    #[test]
    fn a_rung_takes_the_suspended_record_that_opens_its_chunk_not_every_page() {
        let (mut pool, mut eng) = full_pool_with(&[1, 3, 5, 7], &[100]);
        let mut ev = Vec::new();
        pool.evacuate_above(&mut eng, 7, &mut ev)
            .expect("the suspended record opens the chunk the move lacks");
        assert!(record_swapped(&pool, 100));
        assert!(!record_swapped(&pool, 101), "a pinned record stays");
        for page in 1..=10 {
            assert!(page_resident(&pool, page), "page {page} was not needed");
        }
        assert_eq!(pool.host_swap_out_pages, 0);
        assert!(!pool.has_open_chunk_at_or_above(7));
    }

    /// Of the suspended state, only what opens a chunk goes: chunk 0's two
    /// pages, wholly idle, and not page 3, which shares chunk 1 with a live
    /// page.
    #[test]
    fn a_rung_moves_out_only_the_pages_of_the_chunk_it_opens() {
        let (mut pool, mut eng) = full_pool_with(&[1, 2, 3], &[]);
        let mut ev = Vec::new();
        pool.evacuate_above(&mut eng, 7, &mut ev)
            .expect("chunk 0's idle pages open it");
        assert!(!page_resident(&pool, 1) && !page_resident(&pool, 2));
        assert!(page_resident(&pool, 3), "page 3 opens no chunk");
        assert_eq!(pool.host_swap_out_pages, 2);
        assert!(!pool.has_open_chunk_at_or_above(7));
    }

    /// With nothing suspended the rung is refused at once, as before; and
    /// where what is suspended opens fewer chunks than the move lacks, it
    /// is refused at once too, nothing copied out for a move that cannot
    /// be made.
    #[test]
    fn a_rung_the_suspended_state_cannot_open_is_refused_with_nothing_moved() {
        let (mut pool, mut eng) = full_pool_with(&[], &[]);
        let mut ev = Vec::new();
        assert!(matches!(
            pool.evacuate_above(&mut eng, 7, &mut ev),
            Err(Error::Exhausted {
                resource: "chunks",
                wanted: 1,
                available: 0
            })
        ));
        // Page 1 alone idle: its chunk's live page has nowhere to go, and
        // the record opens one chunk of the two.
        let (mut pool, mut eng) = full_pool_with(&[1], &[100]);
        assert!(matches!(
            pool.evacuate_above(&mut eng, 6, &mut ev),
            Err(Error::Exhausted {
                resource: "chunks",
                wanted: 2,
                available: 1
            })
        ));
        assert!(!record_swapped(&pool, 100), "nothing went for a refusal");
        assert!(page_resident(&pool, 1));
        assert_eq!(pool.host_swap_out_pages, 0);
    }

    /// Idle pages one in each of two kv chunks open one of them: both go,
    /// and the live page left in the first moves into the slot the second's
    /// leaves. With the suspended record's chunk, the two chunks the move
    /// lacks open in one call.
    #[test]
    fn a_rung_counts_the_slots_idle_pages_leave_as_room() {
        let (mut pool, mut eng) = full_pool_with(&[1, 3], &[100]);
        let mut ev = Vec::new();
        pool.evacuate_above(&mut eng, 6, &mut ev)
            .expect("the record's chunk and a kv chunk packed after its idle pages");
        assert!(record_swapped(&pool, 100));
        assert!(!page_resident(&pool, 1) && !page_resident(&pool, 3));
        for page in [2, 4, 5, 6, 7, 8, 9, 10] {
            assert!(page_resident(&pool, page), "page {page} stays");
        }
        assert_eq!(pool.host_swap_out_pages, 2);
        assert!(!pool.has_open_chunk_at_or_above(6));
    }

    /// Chunks lent to the weight caches below the limit are taken back for
    /// the chunks a rung's move lacks, nothing suspended and nothing copied
    /// out: fifteen lent, kv in the four past them, two to move.
    #[test]
    fn a_rung_takes_back_lent_chunks_for_its_move() {
        let (mut pool, mut eng) = lending_pool();
        pool.boot_weights(&mut eng).unwrap();
        let mut ev = Vec::new();
        let kv: Vec<u32> = (1..=8).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &kv, &mut ev)
            .unwrap();
        assert_eq!((pool.lent.len(), pool.free_chunks_below_limit()), (15, 0));
        pool.evacuate_above(&mut eng, 18, &mut ev)
            .expect("two lent chunks taken back");
        assert_eq!(pool.lent.len(), 13);
        assert!(!pool.has_open_chunk_at_or_above(18));
        for page in kv {
            assert!(page_resident(&pool, page));
        }
        assert_eq!(pool.host_swap_out_pages, 0);
    }

    /// A loan and idle state past the pool's share both stand below: the
    /// idle state goes for the one chunk a rung's move lacks, and the loan
    /// stays whole (an atom given back costs every fire after it). Kv lies
    /// in the four chunks past the loan's 33, the first two idle.
    #[test]
    fn a_rung_takes_idle_state_before_the_loan() {
        let (mut pool, mut eng) = streaming_pool();
        pool.boot_weights(&mut eng).unwrap();
        let mut ev = Vec::new();
        let kv: Vec<u32> = (1..=8).collect();
        pool.alloc_pages(&mut eng, PageKind::Kv, &kv, &mut ev)
            .unwrap();
        let lent = pool.lent.len();
        assert_eq!((lent, pool.free_chunks_below_limit()), (33, 0));
        pool.unpin_pages(
            &mut eng,
            PageKind::Kv,
            &[1, 2, 3, 4],
            UnpinMode::Droppable,
            &mut ev,
        )
        .unwrap();
        pool.evacuate_above(&mut eng, 39, &mut ev)
            .expect("an idle chunk goes for the move");
        assert_eq!(pool.lent.len(), lent, "the loan stays whole");
        assert!(!pool.has_open_chunk_at_or_above(39));
        for page in 5..=8 {
            assert!(page_resident(&pool, page));
        }
    }
}
