//! One pool of device chunks for every kind of state, as the runtime counts
//! it: a shard's own pool places the bytes.
//!
//! A **slot** is what a holder takes and refcounts; a **chunk** holds slots of
//! one slot shape and is shared by every working set that has a slot in it.
//! Holders and lanes keep a slot's ids for as long as they hold it.
//!
//! Chunks are opened lowest first, and a shape fills its fullest partly
//! filled chunk first, so few chunks stay partly filled.
//!
//! A slot whose last holder lets go is not handed out again until the fire
//! that last touched it retires; a chunk whose slots are all back is free again.
//!
//! A chunk holds one class while it is open, set as it opens
//! ([`ChunkMeta::class`]): single slots ([`SlotPool::acquire`]) lie only in
//! single-slot chunks, and a chunk taken whole
//! ([`SlotPool::acquire_chunk_runs`]) holds nothing else.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use state::key::Hash256;

mod acquire;
mod census;
mod chunks;
mod holdings;
mod release;
mod sizes;

/// A slot shape's id: its index in [`SlotPoolFacts::shapes`].
pub type ShapeId = u16;

/// A piece of a parked guest state its restore retakes, as
/// [`SlotPool::chunk_runs_beside`] places it on its view: `pieces` runs of
/// `run` whole chunks, or one run of `slots` slots of `shape` in a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnPiece {
    Chunks {
        run: u32,
        pieces: u32,
    },
    /// `slots` single slots of `shape`, as [`SlotPool::acquire`] takes them:
    /// the shape's partly filled chunks first, then free chunks opened
    /// lowest first ([`SlotPool::opens_for`]).
    Take {
        shape: ShapeId,
        slots: u64,
    },
}

/// Who holds what [`SlotPool::place`] takes on its scratch copy.
const PLACING: Holder = Holder::WorkingSet(u64::MAX - 1);

/// Where [`SlotPool::place`] put a list of pieces, on a scratch copy of
/// the pool the takes themselves ran on.
#[derive(Clone, Debug)]
pub struct Placement {
    /// The free physical chunks the placed pieces opened.
    pub opened: std::collections::BTreeSet<u32>,
    /// The pieces placed, in order, before the first the takes refused.
    pub placed: usize,
    asked: usize,
    scratch: SlotPool,
}

impl Placement {
    /// Whether every piece was placed.
    #[must_use]
    pub fn stands(&self) -> bool {
        self.placed == self.asked
    }

    /// The free runs of `run` adjacent chunks the pool holds once the
    /// placed pieces are taken ([`SlotPool::free_chunk_runs`] on the copy).
    #[must_use]
    pub fn free_runs(&self, run: u32) -> u32 {
        self.scratch.free_chunk_runs(run)
    }
}

/// Fixed sets each working set holds: the one its fires read. Derived, not
/// configured.
pub const FIXED_SETS_PER_WORKING_SET: u32 = 1;

const NONE: u32 = u32::MAX;
const NO_SHAPE: ShapeId = ShapeId::MAX;
const WORD: u32 = u64::BITS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeKind {
    /// Whole-sequence state (recurrent, conv, rs buffer, snapshot ids).
    Fixed,
    /// Per-token state, in token order: the kv list, the rs list, the
    /// window buffer.
    List,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotShape {
    pub kind: ShapeKind,
    pub slot_bytes: u64,
    pub slots_per_chunk: u32,
}

#[derive(Clone, Debug)]
pub struct SlotPoolFacts {
    pub chunk_bytes: u64,
    pub total_chunks: u32,
    /// The lowest chunks, never handed out: the null chunk, a sink, chunks
    /// for lanes the runtime does not seat. Logical = physical for them.
    pub reserved_chunks: u32,
    pub shapes: Vec<SlotShape>,
}

/// One slot: a logical chunk and the slot's index in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Slot {
    pub chunk: u32,
    pub index: u32,
}

/// Who holds a reference on a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Holder {
    WorkingSet(u64),
    CacheEntry(Hash256),
    Snapshot(u64),
    /// The weight cache's slots of weight shape `shape` (see
    /// [`super::weights`]): `pinned`, its staging floor (and, not
    /// streaming, every atom), held whatever the pressure; else the
    /// resident atoms above the floor, which go first when the pool is
    /// short.
    Weights {
        shape: ShapeId,
        pinned: bool,
    },
}

impl Holder {
    /// Working sets, snapshots and the weights' staging floor keep their
    /// slots live; a cache entry's slots, and resident weights above the
    /// floor, are wanted but may go.
    pub fn is_live(&self) -> bool {
        match self {
            Holder::CacheEntry(_) => false,
            Holder::Weights { pinned, .. } => *pinned,
            Holder::WorkingSet(_) | Holder::Snapshot(_) => true,
        }
    }
}

/// Demand on the pool, counted slot by slot, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    /// Slots a working set or a snapshot holds.
    pub live: u64,
    /// Live, plus slots only cache entries hold, plus what waiters lack.
    pub wanted: u64,
}

/// One shape's demand, in slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShapeDemand {
    pub live: u64,
    pub cached: u64,
    pub waiting: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SlotError {
    #[error("no slot shape {0}")]
    UnknownShape(ShapeId),
    #[error("shape {shape} is short {slots} slots ({chunks} chunks)")]
    Short {
        shape: ShapeId,
        slots: u64,
        chunks: u32,
    },
    /// A run of adjacent chunks longer than a segment holds: chunks lie at
    /// adjacent addresses only inside one segment.
    #[error("a run of {run} adjacent chunks is past a segment's {segment}")]
    RunPastSegment { run: u32, segment: u32 },
    /// Fewer free runs of `run` adjacent chunks inside one segment than
    /// `pieces`: what was free, as runs of that length and as chunks.
    #[error(
        "{pieces} runs of {run} adjacent chunks inside one segment asked, and {free_runs} \
         such runs are free ({free_chunks} free chunks)"
    )]
    NoChunkRun {
        run: u32,
        pieces: u32,
        free_runs: u32,
        free_chunks: u32,
    },
}

/// A word bitmap with a count and a hint below which no bit is set.
#[derive(Clone, Debug)]
struct Bits {
    words: Vec<u64>,
    lowest: usize,
    count: u32,
}

impl Bits {
    fn new(len: u32, set: bool) -> Self {
        let mut words = vec![if set { u64::MAX } else { 0 }; len.div_ceil(WORD) as usize];
        if set
            && let Some(last) = words.last_mut()
            && !len.is_multiple_of(WORD)
        {
            *last = (1 << (len % WORD)) - 1;
        }
        Self {
            words,
            lowest: 0,
            count: if set { len } else { 0 },
        }
    }

    fn locate(at: u32) -> (usize, u64) {
        ((at / WORD) as usize, 1 << (at % WORD))
    }

    fn get(&self, at: u32) -> bool {
        let (word, bit) = Self::locate(at);
        self.words[word] & bit != 0
    }

    fn set(&mut self, at: u32) {
        let (word, bit) = Self::locate(at);
        if self.words[word] & bit == 0 {
            self.words[word] |= bit;
            self.count += 1;
            self.lowest = self.lowest.min(word);
        }
    }

    fn clear(&mut self, at: u32) {
        let (word, bit) = Self::locate(at);
        if self.words[word] & bit != 0 {
            self.words[word] &= !bit;
            self.count -= 1;
        }
    }

    /// The lowest set bit.
    fn first(&mut self) -> Option<u32> {
        if self.count == 0 {
            return None;
        }
        while self.words[self.lowest] == 0 {
            self.lowest += 1;
        }
        let word = self.lowest;
        Some(word as u32 * WORD + self.words[word].trailing_zeros())
    }

    /// The set bits in `from..to`, ascending.
    fn iter_in(&self, from: u32, to: u32) -> impl Iterator<Item = u32> + '_ {
        let mut at = from;
        std::iter::from_fn(move || {
            while at < to {
                let (word, _) = Self::locate(at);
                let rest = self.words[word] >> (at % WORD);
                if rest == 0 {
                    at = (word as u32 + 1) * WORD;
                    continue;
                }
                let found = at + rest.trailing_zeros();
                if found >= to {
                    return None;
                }
                at = found + 1;
                return Some(found);
            }
            None
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotRefs {
    live: u32,
    cache: u32,
    /// The last fire that touched the slot.
    touched: u64,
}

#[derive(Clone, Copy, Debug)]
struct ChunkMeta {
    shape: ShapeId,
    /// The chunk's frame in its shape's slot arena.
    frame: u32,
    /// Slots held or waiting on an epoch.
    used: u32,
    /// What the chunk holds while open ([`SINGLE`], a run length, or
    /// [`WHOLE`]): set as it opens, fixed until it is free again.
    class: u32,
}

/// A chunk of a shape's single slots, as [`SlotPool::single_chunks`] reads
/// it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SingleChunk {
    pub logical: u32,
    /// The slots it holds or keeps for an epoch.
    pub used: u32,
}

/// The class of a chunk of single slots ([`SlotPool::acquire`]): a run of
/// one is a single slot too.
pub const SINGLE: u32 = 1;

/// The class of a chunk taken whole ([`SlotPool::acquire_chunk_runs`]):
/// no single slot or run is placed in it.
pub const WHOLE: u32 = u32::MAX;

const FREE_CHUNK: ChunkMeta = ChunkMeta {
    shape: NO_SHAPE,
    frame: NONE,
    used: 0,
    class: SINGLE,
};

/// One shape's slot arena: each open chunk owns a frame of
/// `slots_per_chunk` slots, and frames are reused, so opening a chunk
/// allocates nothing once the arena has grown.
#[derive(Clone, Debug)]
struct ShapeState {
    shape: SlotShape,
    words: usize,
    /// Per frame: a set bit is a slot free to hand out.
    free: Vec<u64>,
    refs: Vec<SlotRefs>,
    spare: Vec<u32>,
    frames: u32,
    /// Partly filled chunks by class ([`ChunkMeta::class`]), each class's
    /// fullest first, then lowest physical address:
    /// `(Reverse(used), physical, logical)`.
    partial: BTreeMap<u32, BTreeSet<(Reverse<u32>, u32)>>,
    /// Free slots in single-slot chunks' `partial`: what a take of single
    /// slots finds without opening a chunk.
    partial_free: u64,
    /// Slots some working set or snapshot holds.
    live: u64,
    /// Slots only cache entries hold.
    cached: u64,
    waiting: u64,
}

impl ShapeState {
    fn new(shape: SlotShape) -> Self {
        assert!(shape.slots_per_chunk > 0, "a chunk holds at least one slot");
        Self {
            shape,
            words: shape.slots_per_chunk.div_ceil(WORD) as usize,
            free: Vec::new(),
            refs: Vec::new(),
            spare: Vec::new(),
            frames: 0,
            partial: BTreeMap::new(),
            partial_free: 0,
            live: 0,
            cached: 0,
            waiting: 0,
        }
    }

    fn spc(&self) -> u32 {
        self.shape.slots_per_chunk
    }

    fn open_frame(&mut self) -> u32 {
        let frame = self.spare.pop().unwrap_or_else(|| {
            let frame = self.frames;
            self.frames += 1;
            self.free.resize(self.free.len() + self.words, 0);
            self.refs
                .resize(self.refs.len() + self.spc() as usize, SlotRefs::default());
            frame
        });
        let spc = self.spc();
        let words = &mut self.free[frame as usize * self.words..][..self.words];
        words.fill(u64::MAX);
        if !spc.is_multiple_of(WORD) {
            words[self.words - 1] = (1 << (spc % WORD)) - 1;
        }
        frame
    }

    fn ref_at(&mut self, frame: u32, index: u32) -> &mut SlotRefs {
        let at = (frame * self.spc() + index) as usize;
        &mut self.refs[at]
    }

    /// Moves a chunk's place among its class's partly filled as its count
    /// goes from `was` to `now`.
    fn reposition(&mut self, chunk: u32, class: u32, was: u32, now: u32) {
        let spc = self.spc();
        if was > 0 && was < spc {
            let emptied = self.partial.get_mut(&class).is_some_and(|chunks| {
                chunks.remove(&(Reverse(was), chunk));
                chunks.is_empty()
            });
            if emptied {
                self.partial.remove(&class);
            }
            if class == SINGLE {
                self.partial_free -= u64::from(spc - was);
            }
        }
        if now > 0 && now < spc {
            self.partial
                .entry(class)
                .or_default()
                .insert((Reverse(now), chunk));
            if class == SINGLE {
                self.partial_free += u64::from(spc - now);
            }
        }
    }

    /// The fullest partly filled chunk of `class`, its logical id.
    fn fullest(&self, class: u32) -> Option<u32> {
        self.partial
            .get(&class)
            .and_then(|chunks| chunks.first())
            .map(|&(_, chunk)| chunk)
    }

    /// Counts a slot's move between live, cached-only and unheld.
    fn reclassify(&mut self, was: SlotRefs, now: SlotRefs) {
        let class = |refs: SlotRefs| (refs.live > 0, refs.live == 0 && refs.cache > 0);
        let (was_live, was_cached) = class(was);
        let (now_live, now_cached) = class(now);
        self.live = self.live + u64::from(now_live) - u64::from(was_live);
        self.cached = self.cached + u64::from(now_cached) - u64::from(was_cached);
    }
}

/// See the module docs.
#[derive(Clone, Debug)]
pub struct SlotPool {
    chunk_bytes: u64,
    total: u32,
    reserved: u32,
    shapes: Vec<ShapeState>,
    chunks: Vec<ChunkMeta>,
    /// Free physical chunks of committed segments below the activation, not
    /// fenced: what may be opened.
    open: Bits,
    /// Chunks opened for a shape.
    held: u32,
    pending: BTreeMap<u64, Vec<Slot>>,
    retired: u64,
    holders: HashMap<Holder, u64>,
    waiters: HashMap<u64, (ShapeId, u64)>,
    /// Told each time a chunk comes free for state ([`Self::room_watch`]).
    given: std::sync::Arc<RoomGiven>,
    /// Slots taken and given back since the pool was made: moved, the
    /// placement of what is held has changed ([`Self::room_changes`]).
    changes: u64,
    /// The device budget a flexible memory mode states
    /// ([`Self::set_budget`]): no more chunks are held for state than it
    /// covers. `None`: no budget, the committed segments alone bound.
    budget: Option<StateBudget>,
}

/// The device budget the shard states for state, read where it is kept
/// ([`crate::store::vm::VmTracker::stated`], in kv pages) and counted in
/// chunks of `per_chunk` pages: the one figure every take of the pool and
/// every read of its room ([`SlotPool::headroom`]) is bound by, so what the
/// planner reads as room is what the stores hand out.
///
/// The shard states it net of the guest state (`guest`, the shapes of
/// instances' tables, channels' rings and adapters) it held then: those
/// chunks are counted against it no more ([`Self::chunks`]).
#[derive(Clone, Debug)]
pub struct StateBudget {
    pub tracker: std::sync::Arc<crate::store::vm::VmTracker>,
    pub per_chunk: u32,
}

impl StateBudget {
    /// The chunks the budget covers now for a pool whose guest shapes hold
    /// `guest_held` chunks; `None` while none is stated. The guest the
    /// target is net of is added back, up to what the guest holds: a guest
    /// chunk opened since the statement counts against the target until
    /// the next one nets it out, and one closed since frees nothing for
    /// state until the next one states it.
    #[must_use]
    pub fn chunks(&self) -> Option<u32> {
        let (pages, _) = self.tracker.stated();
        (pages > 0).then(|| pages / self.per_chunk.max(1))
    }
}

/// Room given back: a chunk opened for state, by a slot's release, a fence
/// retired, a lower or a commit. A count of the gives, and their event.
#[derive(Debug, Default)]
pub struct RoomGiven {
    gives: std::sync::atomic::AtomicU64,
    /// Told each time slots come free, of any shape, in an open chunk or
    /// not (a release, a fire's epoch retiring), with the pool's counts
    /// after: the one place every return of room passes, so the waiter it
    /// can serve is woken whichever path gave it back
    /// ([`SlotPool::set_room_signal`]). Its tier, and the shape whose free
    /// slots it counts.
    signal: std::sync::OnceLock<(RoomSignal, RoomTier, Option<ShapeId>)>,
}

/// Which tier a [`RoomCount`] is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoomTier {
    Device,
    /// The host or the disk tier: where a victim's move goes.
    Swap,
    /// No slots: pages a reader held are idle cache again.
    Reader,
}

/// A pool's room as slots came free: its free chunks and the free slots of
/// the shape it counts (the kv list's), read under its own lock and handed
/// to the signal, which takes none.
#[derive(Clone, Copy, Debug)]
pub struct RoomCount {
    pub tier: RoomTier,
    pub chunks: u64,
    pub slots: u64,
}

/// What [`RoomGiven::signal`] calls: lock-free, for a release may run under
/// the pool's lock and its caller's.
#[derive(Clone)]
pub struct RoomSignal(pub std::sync::Arc<dyn Fn(RoomCount) + Send + Sync>);

impl std::fmt::Debug for RoomSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RoomSignal")
    }
}

impl RoomGiven {
    fn give(&self) {
        self.gives.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl SlotPool {
    pub fn new(facts: SlotPoolFacts) -> Self {
        let total = facts.total_chunks;
        assert!(facts.reserved_chunks <= total);
        assert!(facts.shapes.len() < NO_SHAPE as usize);
        let mut open = Bits::new(total, true);
        for chunk in 0..facts.reserved_chunks {
            open.clear(chunk);
        }
        Self {
            chunk_bytes: facts.chunk_bytes,
            total,
            reserved: facts.reserved_chunks,
            shapes: facts.shapes.into_iter().map(ShapeState::new).collect(),
            chunks: vec![FREE_CHUNK; total as usize],
            open,
            held: 0,
            pending: BTreeMap::new(),
            retired: 0,
            holders: HashMap::new(),
            waiters: HashMap::new(),
            given: std::sync::Arc::default(),
            changes: 0,
            budget: None,
        }
    }
}
