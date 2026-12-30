//! The runtime on one shared chunk pool: what an engine that states real
//! (unpinned) [`ChunkFacts`] runs on.
//!
//! One [`SlotPool`] holds every slot shape the engine states, kv list, window
//! lists and fixed alike; a chunk holds slots of one shape while it is open,
//! and any shape opens any free chunk. The stores draw from it through
//! [`super::chunks::ShapePool::shared`]:
//!
//! - the kv store's pages are slot refs of the list shape;
//! - a list shape of its own window is refused: windowed layers are ring +
//!   buffer (CONTRACT-BC 19, 21), the rings in the record and the unfolded
//!   rows in the window buffer;
//! - the rs store's state slots are **records**: one working set's fixed
//!   state, a slot of every fixed shape of role [`SlotRole::State`] for each
//!   of its pieces;
//! - the rs store's buffer pages are slot refs of the **rs list** (a list
//!   shape of role [`SlotRole::RsBuffer`], CONTRACT-BC 18): taken as
//!   unfolded rows accumulate, refcounted by the store so forks share their
//!   common unfolded prefix, and given back as rows fold.
//!
//! An instance's tables, rings and adapter are no part of it: the shard's
//! pool lays them at the bind, and says how many chunks they take.
//!
//! A lane names its slots in [`::engine::fire::Lane::tables`] (kv list refs
//! in token order) and [`::engine::fire::Lane::fixed`] (one `[run, cow]`
//! a piece). `cow == run` writes the record in place; a lane whose record is
//! shared (a fork, or a snapshot restored, in that fire) writes a fresh
//! record the engine copies `run` onto first. The copy-on-write record is
//! part of that fire's demand, granted before it runs as any slot is: none
//! is kept back up front, and one held counts against the planner's state
//! seats (`ResidencyPlanner::state_seats`).

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use ::engine::chunk::{ChunkFacts, ShapeId as EngineShape, SlotKind, SlotRole};

use super::chunks::STORE;
use super::slots::{ShapeId, ShapeKind, Slot, SlotPool, SlotPoolFacts, SlotShape};

/// The pool behind an engine's stores, shared by every store and the
/// governor; each call takes the lock for itself, innermost of every store
/// lock.
pub type Shared = Arc<Mutex<SharedPool>>;

/// Each engine's room event: who waits for room looks again on it.
static ROOM: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<usize, &'static tokio::sync::Notify>>,
> = std::sync::LazyLock::new(|| std::sync::RwLock::new(std::collections::HashMap::new()));

fn room_event(engine: usize) -> &'static tokio::sync::Notify {
    if let Some(event) = ROOM.read().unwrap().get(&engine) {
        return event;
    }
    ROOM.write()
        .unwrap()
        .entry(engine)
        .or_insert_with(|| Box::leak(Box::default()))
}

/// Room of `engine`'s pool came free or moved.
pub fn room_changed(engine: usize) {
    room_event(engine).notify_waiters();
}

/// The next [`room_changed`] of `engine`.
pub fn room_watch(engine: usize) -> tokio::sync::futures::Notified<'static> {
    room_event(engine).notified()
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SharedError {
    #[error("chunk facts: {0}")]
    Facts(String),
    #[error("shape {0} is pinned; a shared pool takes unpinned shapes only")]
    Pinned(u32),
    #[error("the reserved chunks are not one run from chunk 0")]
    Reserved,
    #[error(
        "{kind} shapes {shapes:?}: the stores hold one kv list, one rs list, one window buffer, and no guest shape (the shard places guest state)"
    )]
    Shapes {
        kind: &'static str,
        shapes: Vec<u32>,
    },
}

/// Each activation rung's tokens and what its replay scratch holds,
/// ascending: stated once at load, shared by every fire that reads it.
pub type Replays = Arc<Vec<(u32, ::engine::RungReplay)>>;

/// A rung of `tokens` on a load that replays no buffered recurrent row (no
/// rs list: [`ChunkFacts::validate`] holds a load that does to stating its
/// rs scratch): its own and carried rows each at most its tokens, no rs
/// scratch to bind.
#[must_use]
pub fn rows_only(tokens: u32) -> ::engine::RungReplay {
    ::engine::RungReplay {
        own_max: Some(tokens),
        carried_max: Some(tokens),
        scratch: ::engine::ScratchBytes::default(),
    }
}

/// A shared pool's chunks as they divide for good ([`SharedPool::room`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolRoom {
    pub chunk_bytes: u64,
    pub total_chunks: u32,
    pub reserved_chunks: u32,
    /// What is left for kv and state below the span: no move frees more,
    /// and no rung takes it.
    pub state_chunks: u32,
    /// `state_chunks` as kv list slots (pages).
    pub list_slots: u32,
    /// Tokens a kv list slot holds.
    pub list_tokens: u32,
}

impl PoolRoom {
    /// Says how the pool divides, for an ask of `need` kv pages it can
    /// never meet.
    #[must_use]
    pub fn describe(&self, need: u32) -> String {
        const MIB: u64 = 1 << 20;
        let mib = |chunks: u32| u64::from(chunks) * self.chunk_bytes / MIB;
        let short = need.saturating_sub(self.list_slots);
        let per_chunk = u64::from(self.list_slots / self.state_chunks.max(1)).max(1);
        let short_mib = u64::from(short).div_ceil(per_chunk) * self.chunk_bytes / MIB;
        format!(
            "the device pool holds {} MiB ({} chunks of {} MiB): weights pinned on it take \
             {} MiB, activation {} MiB, reserved {} MiB, which leaves {} MiB ({} kv pages, \
             {} tokens) for kv and state; this ask needs {need} kv pages ({} tokens), so no \
             eviction can make room — give the device at least {short_mib} MiB more \
             (`[engine.memory] budget_device`, or what else holds it)",
            mib(self.total_chunks),
            self.total_chunks,
            self.chunk_bytes / MIB,
            0,
            0,
            mib(self.reserved_chunks),
            mib(self.state_chunks),
            self.list_slots,
            u64::from(self.list_slots) * u64::from(self.list_tokens),
            u64::from(need) * u64::from(self.list_tokens),
        )
    }
}

/// A per-token shape the stores take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenShape {
    pub id: EngineShape,
    pub pool: ShapeId,
    pub tokens: u32,
    pub slot_bytes: u64,
    pub slots_per_chunk: u32,
}

/// A fixed shape: `pieces` slots of it a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedShape {
    pub id: EngineShape,
    pub pool: ShapeId,
    pub pieces: u32,
    pub slot_bytes: u64,
}

/// See the module docs.
#[derive(Debug)]
pub struct SharedPool {
    pool: SlotPool,
    list: Option<TokenShape>,
    /// The rs buffer's list shape (CONTRACT-BC 18).
    rs_list: Option<TokenShape>,
    /// The window buffer's list shape, where the engine serves windowed
    /// layers as ring + buffer (CONTRACT-BC 19, 21): the rs store's buffer
    /// pages, each lane's slots of it named in its tables and its fold in
    /// `Lane::window`; the rings ride in the record's fixed shapes.
    window_buffer: Option<TokenShape>,
    /// The record holds recurrent state beside the windowed layers' rings
    /// (`ChunkFacts::record_bytes` past `ring_bytes`): the model has
    /// recurrent layers, whose rows replay.
    recurrent: bool,
    /// The fixed shapes of role [`SlotRole::State`]: a record's.
    fixed: Vec<FixedShape>,
    /// Record id -> its slots, each fixed shape's pieces in order.
    records: Vec<Option<Vec<Vec<Slot>>>>,
    free_records: BTreeSet<u32>,
    /// The records' slots are counts of room alone: a shard places the
    /// records, and packs those scattered ([`Self::pack_records`]).
    shard_packs: bool,
    /// The instances bound that lay their own geometry out on the device,
    /// by its slots: the shard moves nothing while one is.
    laid_on_device: BTreeSet<engine::InstanceId>,
    /// The rows a fixed readout store holds ([`Self::readouts_refused`]).
    readout_store: Option<u32>,
    /// The records the state chunks hold under the smallest rung: the most
    /// record ids there may be.
    records_most: u32,
    /// What each rung's replay scratch holds, by its tokens, ascending
    /// (`ChunkFacts::act_replay`, or each rung's floor).
    replay: Replays,
    /// The load's rs scratch lays only the carried rows a rung counts
    /// (`ChunkFacts::rs_compact`).
    rs_compact: bool,
    /// Its scratch compactness is a fire's (`ChunkFacts::rs_scratch_per_fire`).
    rs_scratch_per_fire: bool,
}

impl SharedPool {
    /// Whether `facts` state a shared pool: shapes, none of them pinned.
    #[must_use]
    pub fn states_shared(facts: &ChunkFacts) -> bool {
        !facts.shapes.is_empty() && facts.shapes.iter().all(|shape| shape.pinned.is_none())
    }

    /// What a shared pool's units take, in bytes, as the planner counts
    /// them: a kv page is a kv list slot, a state slot one record (a slot of
    /// each fixed shape a piece). `None` where the pool is not shared. The
    /// engine's own page and slot bytes are its pinned pools', which a
    /// shared pool's slots are not.
    #[must_use]
    pub fn scale_of(facts: &ChunkFacts) -> Option<crate::policy::pressure::Scale> {
        if !Self::states_shared(facts) {
            return None;
        }
        let kv_page_bytes = facts
            .shapes
            .iter()
            .find(|shape| {
                shape.role == SlotRole::State
                    && matches!(shape.kind, SlotKind::List { window: None, .. })
            })
            .map_or(0, |shape| shape.slot_bytes);
        let state_slot_bytes = facts
            .shapes
            .iter()
            .filter(|shape| shape.role.replayable())
            .filter_map(|shape| match shape.kind {
                SlotKind::Fixed { pieces } => Some(u64::from(pieces) * shape.slot_bytes),
                SlotKind::List { .. } => None,
            })
            .sum();
        Some(crate::policy::pressure::Scale {
            kv_page_bytes,
            state_slot_bytes,
        })
    }

    /// The pool `facts` state.
    pub fn new(facts: &ChunkFacts) -> Result<Self, SharedError> {
        facts
            .validate()
            .map_err(|error| SharedError::Facts(error.to_string()))?;
        if let Some(shape) = facts.shapes.iter().find(|shape| shape.pinned.is_some()) {
            return Err(SharedError::Pinned(shape.id.0));
        }
        let guest = facts.shapes.iter().filter(|shape| {
            matches!(
                shape.role,
                SlotRole::Instance | SlotRole::Channel | SlotRole::Adapter
            )
        });
        let guest: Vec<u32> = guest.map(|shape| shape.id.0).collect();
        if !guest.is_empty() {
            return Err(SharedError::Shapes {
                kind: "guest",
                shapes: guest,
            });
        }
        let mut reserved = 0u32;
        for run in &facts.reserved {
            if run.first != reserved {
                return Err(SharedError::Reserved);
            }
            reserved += run.chunks;
        }
        Self::build(facts, reserved)
    }

    fn build(facts: &ChunkFacts, reserved: u32) -> Result<Self, SharedError> {
        let mut shapes = Vec::with_capacity(facts.shapes.len() + facts.weights.len());
        let (mut lists, mut rs_lists, mut windows, mut fixed) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut window_buffers = Vec::new();
        for shape in &facts.shapes {
            let pool = ShapeId::try_from(shapes.len()).expect("shapes fit a shape id");
            let kind = match shape.kind {
                SlotKind::List { tokens, window, .. } => {
                    // A list of its own window: the stores take windowed
                    // layers as ring + buffer alone.
                    if window.is_some() {
                        windows.push(shape.id.0);
                    }
                    let found = match shape.role {
                        SlotRole::RsBuffer => &mut rs_lists,
                        SlotRole::WindowBuffer => &mut window_buffers,
                        _ => &mut lists,
                    };
                    found.push(TokenShape {
                        id: shape.id,
                        pool,
                        tokens,
                        slot_bytes: shape.slot_bytes,
                        slots_per_chunk: shape.slots_per_chunk,
                    });
                    ShapeKind::List
                }
                SlotKind::Fixed { pieces } => {
                    fixed.push(FixedShape {
                        id: shape.id,
                        pool,
                        pieces,
                        slot_bytes: shape.slot_bytes,
                    });
                    ShapeKind::Fixed
                }
            };
            shapes.push(SlotShape {
                kind,
                slot_bytes: shape.slot_bytes,
                slots_per_chunk: shape.slots_per_chunk,
            });
        }
        for (kind, found) in [
            ("kv list", &lists),
            ("rs list", &rs_lists),
            ("window buffer", &window_buffers),
        ] {
            if found.len() > 1 {
                return Err(SharedError::Shapes {
                    kind,
                    shapes: found.iter().map(|shape| shape.id.0).collect(),
                });
            }
        }
        if !windows.is_empty() {
            return Err(SharedError::Shapes {
                kind: "window list",
                shapes: windows,
            });
        }
        let pool = SlotPool::new(SlotPoolFacts {
            chunk_bytes: facts.chunk_bytes,
            total_chunks: facts.total_chunks,
            reserved_chunks: reserved,
            shapes,
        });
        let mut shared = Self {
            pool,
            list: lists.first().copied(),
            rs_list: rs_lists.first().copied(),
            window_buffer: window_buffers.first().copied(),
            recurrent: facts.record_bytes > facts.ring_bytes(),
            fixed,
            records: Vec::new(),
            free_records: BTreeSet::new(),
            shard_packs: false,
            laid_on_device: BTreeSet::new(),
            readout_store: None,
            records_most: 0,
            replay: Arc::new(
                facts
                    .act_chunks
                    .iter()
                    .enumerate()
                    .map(|(at, &(tokens, _))| {
                        (
                            tokens,
                            facts
                                .rung_replay(at)
                                .cloned()
                                .unwrap_or_else(|| rows_only(tokens)),
                        )
                    })
                    .collect(),
            ),
            rs_compact: facts.rs_compact,
            rs_scratch_per_fire: facts.rs_scratch_per_fire,
        };
        shared.records_most = shared.records_fitting(facts.total_chunks.saturating_sub(reserved));
        tracing::debug!(
            chunk_bytes = facts.chunk_bytes,
            total_chunks = facts.total_chunks,
            shapes = facts.shapes.len(),
            records = shared.records_most,
            rungs = ?facts.act_chunks,
            "a shared pool"
        );
        Ok(shared)
    }

    #[must_use]
    pub fn pool(&self) -> &SlotPool {
        &self.pool
    }

    pub fn pool_mut(&mut self) -> &mut SlotPool {
        &mut self.pool
    }

    #[must_use]
    pub fn list(&self) -> Option<TokenShape> {
        self.list
    }

    /// The rs buffer's list shape, where the model buffers rs rows.
    #[must_use]
    pub fn rs_list(&self) -> Option<TokenShape> {
        self.rs_list
    }

    /// The window buffer's list shape, where the engine serves windowed
    /// layers as ring + buffer (CONTRACT-BC 19, 21).
    #[must_use]
    pub fn window_buffer(&self) -> Option<TokenShape> {
        self.window_buffer
    }

    /// Whether the model has recurrent layers: the record holds state
    /// beside the windowed layers' rings. A load of windowed layers alone
    /// holds rings only, and its lanes replay nothing.
    #[must_use]
    pub fn recurrent(&self) -> bool {
        self.recurrent
    }

    /// The list the rs store's buffer pages are slots of: the rs list, or,
    /// on a load of windowed layers and no recurrent ones, the window
    /// buffer. A hybrid's window buffer is a pool of its own beside it
    /// ([`crate::store::rs::RsUnits::wbuf`]).
    #[must_use]
    pub fn buffer_list(&self) -> Option<TokenShape> {
        self.rs_list.or(self.window_buffer)
    }

    /// The fixed shapes of a record: role [`SlotRole::State`].
    #[must_use]
    pub fn fixed(&self) -> &[FixedShape] {
        &self.fixed
    }

    pub(super) fn wait_records(&mut self, records: u64) {
        for shape in &self.fixed {
            let waiter = u64::MAX - 1 - u64::from(shape.pool);
            if records == 0 {
                self.pool.unwait(waiter);
            } else {
                self.pool
                    .wait(waiter, shape.pool, records * u64::from(shape.pieces));
            }
        }
    }

    /// Whether the pool lays recurrent-state records: the model holds state.
    #[must_use]
    pub fn holds_records(&self) -> bool {
        !self.fixed.is_empty()
    }

    /// The kv list slots that, moved out whole, free `chunks` chunks: what
    /// a guest bind short of room is short, in pages
    /// (`planner::PoolPort::chunks_as_pages`).
    #[must_use]
    pub fn list_slots_for_chunks(&self, chunks: u32) -> u64 {
        self.list.map_or(0, |list| {
            u64::from(chunks) * u64::from(list.slots_per_chunk)
        })
    }

    /// The single slots of each state shape `rs` takes: the rs list's
    /// (`pages`), the window buffer's (`wbuf`) and whole records'
    /// (`slots`, each fixed shape's pieces), as a restore's serve takes
    /// them before its unpark ([`SlotPool::opens_for`] places them).
    #[must_use]
    pub fn state_takes(&self, rs: crate::store::rs::RsUnits) -> Vec<(ShapeId, u64)> {
        let mut takes = Vec::new();
        if let Some(rs_list) = self.buffer_list() {
            takes.push((rs_list.pool, u64::from(rs.pages.saturating_sub(rs.wbuf))));
            if let Some(window) = self.rs_list.and(self.window_buffer) {
                takes.push((window.pool, u64::from(rs.wbuf)));
            }
        }
        for shape in &self.fixed {
            takes.push((shape.pool, u64::from(rs.slots) * u64::from(shape.pieces)));
        }
        takes.retain(|&(_, slots)| slots > 0);
        takes
    }

    /// The kv list slots whose chunks, let go whole, hold `rs` of the state
    /// shapes: the rs list's slots (`pages`), the window buffer's (`wbuf`)
    /// and whole records (`slots`). Any
    /// chunk opens for any shape, so kv that parks makes the room state
    /// lacks; 0 without a kv list.
    #[must_use]
    pub fn list_slots_for(&self, rs: crate::store::rs::RsUnits) -> u64 {
        let Some(list) = self.list else {
            return 0;
        };
        self.chunks_for(rs) * u64::from(list.slots_per_chunk)
    }

    /// The chunks whole that hold `rs` of the state shapes: the rs list's
    /// slots (`pages`), the window buffer's (`wbuf`) and whole records
    /// (`slots`), each shape's in chunks of its own.
    #[must_use]
    pub fn chunks_for(&self, rs: crate::store::rs::RsUnits) -> u64 {
        let chunks = |shape: ShapeId, slots: u64| -> u64 {
            let spc = self
                .pool
                .shape(shape)
                .map_or(1, |shape| shape.slots_per_chunk.max(1));
            slots.div_ceil(u64::from(spc))
        };
        let mut wanted = 0u64;
        if let Some(rs_list) = self.buffer_list() {
            wanted += chunks(rs_list.pool, u64::from(rs.pages.saturating_sub(rs.wbuf)));
            if let Some(window) = self.rs_list.and(self.window_buffer) {
                wanted += chunks(window.pool, u64::from(rs.wbuf));
            }
        }
        for shape in &self.fixed {
            wanted += chunks(shape.pool, u64::from(rs.slots) * u64::from(shape.pieces));
        }
        wanted
    }

    /// The engine's id of pool shape `pool`, a state shape's.
    #[must_use]
    pub fn engine_shape(&self, pool: ShapeId) -> Option<EngineShape> {
        self.list
            .iter()
            .chain(&self.rs_list)
            .chain(&self.window_buffer)
            .find(|shape| shape.pool == pool)
            .map(|shape| shape.id)
            .or_else(|| {
                self.fixed
                    .iter()
                    .find(|shape| shape.pool == pool)
                    .map(|shape| shape.id)
            })
    }

    /// How the device's chunks divide: what the reserved chunks hold for good,
    /// and what is left for kv and state.
    #[must_use]
    pub fn room(&self) -> PoolRoom {
        let state_chunks = self.state_chunks_most();
        PoolRoom {
            chunk_bytes: self.pool.chunk_bytes(),
            total_chunks: self.pool.total_chunks(),
            reserved_chunks: self.pool.reserved_chunks(),
            state_chunks,
            list_slots: self.list.map_or(0, |list| {
                u32::try_from(u64::from(state_chunks) * u64::from(list.slots_per_chunk))
                    .unwrap_or(u32::MAX)
            }),
            list_tokens: self.list.map_or(0, |list| list.tokens),
        }
    }

    /// The chunks `n` records take from empty chunks.
    fn record_chunks(&self, n: u64) -> u64 {
        self.fixed
            .iter()
            .map(|shape| {
                let spc = u64::from(self.pool.shape(shape.pool).map_or(1, |s| s.slots_per_chunk));
                (n * u64::from(shape.pieces)).div_ceil(spc.max(1))
            })
            .sum()
    }

    /// The most records `chunks` empty chunks hold.
    #[must_use]
    pub fn records_fitting(&self, chunks: u32) -> u32 {
        if self.fixed.is_empty() {
            return 0;
        }
        let (mut low, mut high) = (0u64, u64::from(u32::MAX));
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if self.record_chunks(mid) <= u64::from(chunks) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        u32::try_from(low).unwrap_or(u32::MAX)
    }

    /// Converts a KV page count reported by `VmPool` (`target_capacity_pages` or
    /// `swap_kv_pages`) back into whole chunks using the KV list shape's `slots_per_chunk`.
    #[must_use]
    pub fn kv_chunks_for_pages(&self, kv_pages: u32) -> u32 {
        let spc = self
            .list
            .and_then(|l| self.pool.shape(l.pool))
            .map_or(1, |s| s.slots_per_chunk.max(1));
        kv_pages / spc
    }

    /// The most slots of `shape` that `chunks` empty chunks hold.
    #[must_use]
    pub fn shape_slots_fitting(&self, shape: ShapeId, chunks: u32) -> u32 {
        let spc = self.pool.shape(shape).map_or(0, |s| s.slots_per_chunk);
        chunks.saturating_mul(spc)
    }

    /// Binds the pool's room to the device budget `tracker` states, in kv
    /// pages counted by the list shape's chunks
    /// ([`crate::store::slots::SlotPool::set_budget`]); whether it took
    /// (a pool bound already keeps its budget).
    pub fn attach_budget(&mut self, tracker: std::sync::Arc<crate::store::vm::VmTracker>) -> bool {
        let per_chunk = self
            .list
            .and_then(|l| self.pool.shape(l.pool))
            .map_or(1, |s| s.slots_per_chunk.max(1));
        self.pool
            .set_budget(crate::store::slots::StateBudget { tracker, per_chunk })
    }

    /// Total state chunks currently open across ALL shapes (KV + RS records + RS/window buffers).
    #[must_use]
    pub fn used_state_chunks(&self) -> u32 {
        self.pool.state_chunks()
    }

    /// Chunks one working set takes at `context` tokens: its list slots, its
    /// record, and an rs list slot for the rows a fire leaves unfolded.
    fn working_set_chunks(&self, context: u32) -> u32 {
        let per_chunk = |slots: u64, spc: u32| slots.div_ceil(u64::from(spc.max(1)));
        let list = self.list.map_or(0, |list| {
            per_chunk(
                u64::from(context.div_ceil(list.tokens.max(1))),
                list.slots_per_chunk,
            )
        });
        // The rs list's or the window buffer's slot of rows a fire leaves
        // unfolded; a windowed layer's ring rides in the record.
        let rs = u64::from(self.rs_list.is_some()) + u64::from(self.window_buffer.is_some());
        u32::try_from(list + rs + self.record_chunks(1)).unwrap_or(u32::MAX)
    }

    // ---- slot refs of the list shapes ----

    /// The slot slot ref `slot_ref` of pool shape `shape` names.
    #[must_use]
    pub fn slot(&self, shape: ShapeId, slot_ref: u32) -> Slot {
        let spc = self
            .pool
            .shape(shape)
            .map_or(1, |s| s.slots_per_chunk.max(1));
        Slot {
            chunk: slot_ref / spc,
            index: slot_ref % spc,
        }
    }

    /// `n` fresh slots of `shape` for the store, as slot refs; none when
    /// they do not all fit.
    pub fn take_refs(&mut self, shape: ShapeId, n: u64) -> Option<Vec<u32>> {
        let slots = self.pool.acquire(STORE, shape, n).ok()?;
        Some(slots.iter().map(|&slot| self.pool.slot_ref(slot)).collect())
    }

    /// The chunks of `shape`'s single slots and the slots a chunk holds
    /// ([`SlotPool::single_chunks`]).
    #[must_use]
    pub fn single_chunks(&self, shape: ShapeId) -> (u32, Vec<super::slots::SingleChunk>) {
        let spc = self.pool.shape(shape).map_or(0, |s| s.slots_per_chunk);
        (spc, self.pool.single_chunks(shape))
    }

    /// The store lets `refs` of `shape` go; no fire reads them any more.
    pub fn give_refs(&mut self, shape: ShapeId, refs: &[u32]) {
        let slots: Vec<Slot> = refs.iter().map(|&r| self.slot(shape, r)).collect();
        self.pool.release(STORE, &slots, 0);
    }

    // ---- records ----

    /// Records the pool's state chunks hold under the current rung: a
    /// smaller rung's room counts once the rung is lowered, not before.
    #[must_use]
    pub fn records_capacity(&self) -> u32 {
        self.records_fitting(self.state_chunks_most())
            .min(self.records_most)
    }

    /// The most record ids there may be: what the state chunks hold.
    #[must_use]
    pub fn records_most(&self) -> u32 {
        self.records_most
    }

    /// The device's room for state: every chunk but the reserved. What a need
    /// past it can never be held in (the never-fits check), on every path.
    #[must_use]
    pub fn state_chunks_most(&self) -> u32 {
        self.pool
            .total_chunks()
            .saturating_sub(self.pool.reserved_chunks())
    }

    /// Slots of pool shape `shape` the state chunks hold under the current
    /// rung, were every one that shape's.
    #[must_use]
    pub fn shape_capacity(&self, shape: ShapeId) -> u32 {
        let spc = self.pool.shape(shape).map_or(0, |s| s.slots_per_chunk);
        u32::try_from(u64::from(self.state_chunks_most()) * u64::from(spc)).unwrap_or(u32::MAX)
    }

    /// Records that fit now, each fixed shape's pieces from its partly
    /// filled chunks first.
    #[must_use]
    pub fn records_available(&self) -> u32 {
        if self.fixed.is_empty() {
            return 0;
        }
        let fits = |n: u64| {
            let needs: Vec<(ShapeId, u64)> = self
                .fixed
                .iter()
                .map(|shape| (shape.pool, n * u64::from(shape.pieces)))
                .collect();
            self.pool.fits(&needs)
        };
        let capacity = self.records_capacity();
        let (mut low, mut high) = (0u64, u64::from(capacity));
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if fits(mid) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        let free = (capacity as usize).saturating_sub(self.live_records());
        (low as u32).min(free as u32)
    }

    fn live_records(&self) -> usize {
        self.records.len() - self.free_records.len()
    }

    /// `n` fresh records, ids lowest first; none when they do not all fit.
    pub fn take_records(&mut self, n: usize) -> Option<Vec<u32>> {
        if n == 0 {
            return Some(Vec::new());
        }
        if self.live_records() + n > self.records_capacity() as usize {
            return None;
        }
        let needs: Vec<(ShapeId, u64)> = self
            .fixed
            .iter()
            .map(|shape| (shape.pool, n as u64 * u64::from(shape.pieces)))
            .collect();
        if !self.pool.fits(&needs) {
            return None;
        }
        let mut taken: Vec<Vec<Slot>> = Vec::with_capacity(self.fixed.len());
        for &(shape, slots) in &needs {
            taken.push(
                self.pool
                    .acquire(STORE, shape, slots)
                    .expect("the records were checked to fit"),
            );
        }
        let mut ids = Vec::with_capacity(n);
        for at in 0..n {
            let record: Vec<Vec<Slot>> = self
                .fixed
                .iter()
                .zip(&taken)
                .map(|(shape, slots)| {
                    let pieces = shape.pieces as usize;
                    slots[at * pieces..(at + 1) * pieces].to_vec()
                })
                .collect();
            let id = match self.free_records.pop_first() {
                Some(id) => {
                    self.records[id as usize] = Some(record);
                    id
                }
                None => {
                    self.records.push(Some(record));
                    (self.records.len() - 1) as u32
                }
            };
            ids.push(id);
        }
        Some(ids)
    }

    /// The store lets records `ids` go; no fire reads them any more.
    pub fn give_records(&mut self, ids: &[u32]) {
        for &id in ids {
            let record = self
                .records
                .get_mut(id as usize)
                .and_then(Option::take)
                .unwrap_or_else(|| panic!("record {id} is not out"));
            for slots in &record {
                self.pool.release(STORE, slots, 0);
            }
            self.free_records.insert(id);
        }
        self.pack_records();
    }

    /// The shard that places the records packs them
    /// ([`engine::wire::ShardFacts::vm_packs_records`]).
    pub fn shard_packs_records(&mut self) {
        self.shard_packs = true;
    }

    /// The engine bound `instance`, which lays its geometry out on the
    /// device; [`Self::instance_closed`] takes it off.
    pub fn geometry_on_device(&mut self, instance: engine::InstanceId) {
        self.laid_on_device.insert(instance);
    }

    /// `instance` is closed: nothing of it lies on the device by slot.
    pub fn instance_closed(&mut self, instance: engine::InstanceId) {
        if self.laid_on_device.remove(&instance) {
            self.pack_records();
        }
    }

    /// Records that left lie open between those that stay, and no other shape
    /// takes a slot of their chunks: the emptiest chunks' slots move into the
    /// others' as soon as they free a whole chunk so. Where a shard places
    /// the records these are counts, no copy, and it packs its own.
    fn pack_records(&mut self) {
        for at in 0..self.fixed.len() {
            let Some((emptied, fresh)) = self.pack_plan(self.fixed[at].pool) else {
                continue;
            };
            let mut fresh = fresh.into_iter();
            let mut left = Vec::new();
            for slot in (self.records.iter_mut().flatten()).flat_map(|record| &mut record[at]) {
                if emptied.contains(&slot.chunk)
                    && let Some(to) = fresh.next()
                {
                    left.push(std::mem::replace(slot, to));
                }
            }
            left.extend(fresh);
            self.pool.release(STORE, &left, 0);
        }
    }

    /// The chunks of `shape` its other chunks' free slots take the slots of,
    /// emptiest first, and a slot there for each: whoever holds one in those
    /// chunks takes one of these for it and lets it go. `None` where no chunk
    /// comes free so, or no shard packs (or it may not now).
    pub fn pack_plan(&mut self, shape: ShapeId) -> Option<(BTreeSet<u32>, Vec<Slot>)> {
        if !self.shard_packs || !self.laid_on_device.is_empty() {
            return None;
        }
        let (spc, mut chunks) = self.single_chunks(shape);
        if self.pool.partial_free(shape) < u64::from(spc) {
            return None;
        }
        chunks.sort_unstable_by_key(|chunk| chunk.used);
        let mut room: u64 = chunks.iter().map(|chunk| u64::from(spc - chunk.used)).sum();
        let (mut moved, mut emptied) = (0, BTreeSet::new());
        for chunk in chunks {
            room -= u64::from(spc - chunk.used);
            if moved + u64::from(chunk.used) > room {
                break;
            }
            moved += u64::from(chunk.used);
            emptied.insert(chunk.logical);
        }
        if emptied.is_empty() {
            return None;
        }
        let fresh = (self.pool).acquire_outside(STORE, shape, moved, &emptied)?;
        Some((emptied, fresh))
    }

    /// Each fixed shape's slot refs record `id` holds, pieces in order.
    #[must_use]
    pub fn record_refs(&self, id: u32) -> Vec<(EngineShape, Vec<u32>)> {
        let Some(Some(record)) = self.records.get(id as usize) else {
            return Vec::new();
        };
        self.fixed
            .iter()
            .zip(record)
            .map(|(shape, slots)| {
                (
                    shape.id,
                    slots.iter().map(|&slot| self.pool.slot_ref(slot)).collect(),
                )
            })
            .collect()
    }

    /// The slots record `id` holds, every shape's.
    #[must_use]
    pub fn record_slots(&self, id: u32) -> Vec<Slot> {
        self.records
            .get(id as usize)
            .and_then(Option::as_ref)
            .map_or_else(Vec::new, |record| {
                record.iter().flatten().copied().collect()
            })
    }

    // ---- lane inputs ----

    /// A lane's [`::engine::fire::Lane::fixed`]: one `[run, cow]` a piece of
    /// each fixed shape. `cow == run` writes in place.
    #[must_use]
    pub fn lane_fixed(&self, run: u32, cow: u32) -> Vec<(EngineShape, Vec<[u32; 2]>)> {
        let cow_refs = self.record_refs(cow);
        self.record_refs(run)
            .into_iter()
            .zip(cow_refs)
            .map(|((shape, run), (_, cow))| {
                (
                    shape,
                    run.into_iter()
                        .zip(cow)
                        .map(|(run, cow)| [run, cow])
                        .collect(),
                )
            })
            .collect()
    }

    /// A lane's [`::engine::fire::Lane::tables`]: its list slot refs; none
    /// where the pool has no kv list or the lane reads none.
    #[must_use]
    pub fn lane_tables(&self, list: &[u32]) -> Vec<(EngineShape, Vec<u32>)> {
        self.list
            .filter(|_| !list.is_empty())
            .map(|shape| (shape.id, list.to_vec()))
            .into_iter()
            .collect()
    }

    /// The first of `tables`' slot refs (engine shape, refs) that names no
    /// slot handed out: a chunk not open for its shape, or a free slot in
    /// one; the null chunk's refs (a window's empty slot) pass.
    #[must_use]
    pub fn unassigned(&self, tables: &[(EngineShape, Vec<u32>)]) -> Option<(EngineShape, u32)> {
        let reserved = self.pool.reserved_chunks();
        for (engine, refs) in tables {
            let Some(shape) = self.pool_shape(*engine) else {
                continue;
            };
            for &slot_ref in refs {
                let slot = self.slot(shape, slot_ref);
                if slot.chunk >= reserved && !self.pool.is_held(shape, slot) {
                    return Some((*engine, slot_ref));
                }
            }
        }
        None
    }

    /// The pool shape of engine shape `engine`: the inverse of [`Self::engine_shape`].
    #[must_use]
    pub fn pool_shape(&self, engine: EngineShape) -> Option<ShapeId> {
        self.list
            .iter()
            .chain(&self.rs_list)
            .chain(&self.window_buffer)
            .find(|shape| shape.id == engine)
            .map(|shape| shape.pool)
            .or_else(|| {
                self.fixed
                    .iter()
                    .find(|shape| shape.id == engine)
                    .map(|shape| shape.pool)
            })
    }

    /// The smallest activation rung whose fires carry `rows`, the largest
    /// past every rung's; the smallest where `rows` is 0.
    #[must_use]
    pub fn rung_for(&self, rows: u32) -> u32 {
        let rungs = self.replay.iter().map(|&(tokens, _)| tokens);
        let last = rungs.clone().next_back().unwrap_or(u32::MAX);
        rungs.into_iter().find(|&rung| rung >= rows).unwrap_or(last)
    }

    /// What each activation rung's replay scratch holds, by its tokens,
    /// ascending (shared, stated once at load), and the widest a fire may
    /// take ([`Self::rung_for`]).
    #[must_use]
    pub fn rung_replays(&self) -> (Replays, u32) {
        (Arc::clone(&self.replay), self.rung_for(u32::MAX))
    }

    /// Its scratch compactness is a fire's.
    #[must_use]
    pub fn rs_scratch_per_fire(&self) -> bool {
        self.rs_scratch_per_fire
    }

    /// The load's rs scratch layout is compact
    /// (`::engine::fire::scratch_compact` decides each fire's).
    #[must_use]
    pub fn rs_compact(&self) -> bool {
        self.rs_compact
    }

    /// The rows the engine's fixed readout store holds a fire
    /// ([`::engine::ReadoutFacts::store_rows`]), where it states one.
    pub fn set_readout_store(&mut self, rows: Option<u32>) {
        self.readout_store = rows;
    }

    /// Why a program whose lanes read out `extents`' rows never fits the
    /// engine's readout store, where it does not.
    #[must_use]
    pub fn readouts_refused(
        &self,
        program: engine::ProgramId,
        extents: &engine::BindExtents,
    ) -> Option<String> {
        let rows = self.readout_store?.max(1);
        (extents.sampled_rows > rows).then(|| {
            format!(
                "program {program} at {extents:?}'s lanes read out {} rows each, more than the \
                 {rows} rows the engine's readout store holds for a fire",
                extents.sampled_rows
            )
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ::engine::chunk::{Growth, Reserved, ReservedRun, SegmentFacts, SlotShape};

    const CHUNK: u64 = 16 << 20;
    const TOTAL: u32 = 64;

    /// 64 chunks of 16 MiB, the first reserved, as a shard's pool states
    /// itself: a list of 16 slots a chunk, a record of three pieces four a
    /// chunk and one of 64 KiB.
    pub(crate) fn facts() -> ChunkFacts {
        let shape = |id, kind, slot_bytes| SlotShape {
            id: EngineShape(id),
            kind,
            slot_bytes,
            slots_per_chunk: u32::try_from(CHUNK / slot_bytes).unwrap(),
            sets_per_working_set: kind.sets_per_working_set(),
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::State,
        };
        let list = SlotKind::List {
            tokens: 16,
            rate: 1,
            window: None,
        };
        let facts = ChunkFacts {
            chunk_bytes: CHUNK,
            total_chunks: TOTAL,
            segment_chunks: TOTAL,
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
                shape(0, list, 1 << 20),
                shape(2, SlotKind::Fixed { pieces: 3 }, 4 << 20),
                shape(3, SlotKind::Fixed { pieces: 1 }, 64 << 10),
            ],
            act_chunks: vec![(16, 0), (256, 0), (2048, 0)],
            ..ChunkFacts::default()
        };
        facts.validate().unwrap();
        facts
    }
}
