//! The state pool as chunks: what the engine tells the runtime about the
//! memory every kind of held state lives in, and the verbs that grow,
//! shrink and rearrange it.
//!
//! - A **slot** is what the runtime hands out and refcounts: one kv page of
//!   a list shape (the kv list, the rs list, the window buffer), one piece of
//!   a fixed record.
//! - A **chunk** holds the slots of one slot shape, `slots_per_chunk` of
//!   them; every shape's chunks come from one id space, kv and state alike.
//!   Slot `i` of chunk `c` is named by its slot ref `c * slots_per_chunk + i`
//!   (a `u32`, as page ids are today).
//! - A **segment** is what the backend commits and releases, `segment_chunks`
//!   chunks; a chunk never straddles one.
//!
//! The ids the runtime hands out are *logical* chunks. The engine places
//! each on a physical chunk through its [`ChunkTable`], so moving a chunk out
//! of a segment to release it ([`Evacuation`]) never renames a slot a holder
//! keeps.
//!

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::transfer::MemoryDomain;

mod weight;

pub use weight::{
    ResidentWeight, WeightAtom, WeightHeld, WeightKind, WeightResidency, WeightShape, WeightUses,
    holds_whole, routed_experts,
};

/// A slot shape, by its place in [`ChunkFacts::shapes`]' ids.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ShapeId(pub u32);

/// Test builds (`test-slot-fill`): byte ranges `(offset, len)` of the pool
/// the runtime gave back, a slot no holder keeps any more once the last fire
/// that touched it retired. An engine that takes the queue
/// ([`crate::Engine::poison_queue`]) fills each with a pattern every float
/// width reads as NaN before its next verb runs: ordered after the slot's
/// last owner and before anything its next owner writes or reads there, so
/// a fire that reads a cell no one wrote since gets NaN, not a stale value.
pub type PoisonQueue = std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>;

impl std::fmt::Display for ShapeId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The room a pool has for one pass of a guest's that reads a value another
/// of its passes made and answers its host one ([`ChunkFacts::pass_room`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PassRoom {
    pub chunk_bytes: u64,
    /// The most adjacent chunks one item lies in.
    pub run_chunks: u32,
    /// Every chunk guests may ever take.
    pub chunks: u32,
}

impl PassRoom {
    /// The chunks of `chunk` bytes such a pass holds, `read` bytes of a value
    /// read and `made` answered: the read value's ring, two cells, and a
    /// chunk of what small rings and tables stay open; and what its bind
    /// asks, each part in chunks of its own: the one cell the answer leaves
    /// by, a value of it in scratch, its tables, and its other rings.
    #[must_use]
    pub fn takes(chunk: u64, read: u64, made: u64) -> u64 {
        let chunk = chunk.max(1);
        read.saturating_mul(2).div_ceil(chunk) + 1 + 2 * made.div_ceil(chunk) + 2
    }

    /// Whether the pool ever holds it: what the pass reads and what it makes
    /// in one run each, and both beside the rest.
    #[must_use]
    pub fn holds(&self, read: u64, made: u64) -> bool {
        let run = Self::run(self.chunk_bytes, read, made);
        run <= u64::from(self.run_chunks.min(self.chunks))
            && Self::takes(self.chunk_bytes, read, made) <= u64::from(self.chunks)
    }

    /// The most adjacent chunks of `chunk` bytes one of its values takes: the
    /// read value's ring of two cells, or the one the answer leaves by.
    #[must_use]
    pub fn run(chunk: u64, read: u64, made: u64) -> u64 {
        (read.saturating_mul(2).max(made)).div_ceil(chunk.max(1))
    }
}

/// The device's state pool, counted in chunks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkFacts {
    /// What one chunk takes. A load-time constant the compiler chose for
    /// the model and device.
    pub chunk_bytes: u64,
    /// Every chunk id there is, reserved and activation chunks included:
    /// `state chunks + act_chunks(rung) <= total_chunks`.
    pub total_chunks: u32,
    pub segment_chunks: u32,
    /// The chunks a run of adjacent chunks may lie across: whole segments of
    /// one buffer the engine binds, chunk 0 the first's. 0: a segment's.
    #[serde(default)]
    pub run_chunks: u32,
    /// The room one guest pass has, where the engine lays what the pass
    /// answers its host in this pool. `None`: it lies elsewhere, and nothing
    /// here bounds it.
    #[serde(default)]
    pub pass_room: Option<PassRoom>,
    pub segments: SegmentFacts,
    /// Chunks the runtime never hands out, lowest ids first; chunk 0 is
    /// always [`Reserved::Null`].
    pub reserved: Vec<ReservedRun>,
    pub shapes: Vec<SlotShape>,
    /// `(rung tokens, activation chunks)` for each fire rung, ascending:
    /// the chunks a fire of up to that many tokens takes out of the pool.
    /// Empty where activation lives in a buffer of its own.
    #[serde(default)]
    pub act_chunks: Vec<(u32, u32)>,
    /// What each rung's replay scratch holds ([`crate::RungReplay`]), one
    /// a rung of [`ChunkFacts::act_chunks`] in its order, from the engine's
    /// own reserve formula: stated by every engine whose rungs replay
    /// buffered recurrent rows (a load with an rs list), no default
    /// ([`ChunkFacts::validate`] refuses such a load stating none).
    #[serde(default)]
    pub act_replay: Vec<crate::RungReplay>,
    /// The load's rs scratch layout is compact (every recurrent op on its
    /// paged forms, its rs page table staged): a fire on it lays only the
    /// carried rows a rung counts ([`crate::fire::lane_carried`]: a decode
    /// lane's none) where the fire is compact too
    /// ([`crate::fire::scratch_compact`], which alone decides it).
    #[serde(default)]
    pub rs_compact: bool,
    /// The load's scratch compactness is a fire's
    /// ([`crate::fire::scratch_compact`]'s `per_fire`): Metal's.
    #[serde(default)]
    pub rs_scratch_per_fire: bool,
    /// The engine's snapshot bound ([`crate::Capabilities::rs_snapshots`])
    /// is a lane's alone: a fire stages each lane's snapshots in a table of
    /// the lane's own (Metal's), so one step lands any number of them across
    /// its lanes. `false`: the bound is a whole fire's too, a body recorded
    /// with one fixed snapshot table (CUDA's), and a step lands no more.
    #[serde(default)]
    pub snapshots_per_lane: bool,
    /// The engine reads a record's ring by the pages its lanes' rows reach
    /// alone, ring page `n` of a lane's rows `[0, end)` at its record's
    /// piece `n` while they span no more than the ring: a record's ring may
    /// hold only the pieces its lanes' rows reach, the rest padding the
    /// engine never reads (CUDA's). `false`: every ring piece is mapped.
    #[serde(default)]
    pub ring_grows: bool,
    /// The rungs of [`ChunkFacts::act_chunks`] the engine states eager, by
    /// their tokens, ascending; every other rung stated is armed, its
    /// bodies captured before the load returned. Fixed at load: nothing
    /// arms and no rung turns eager once the engine is ready. An engine
    /// that cannot arm a rung within its allowance states it eager — the
    /// rung still fires, uncaptured ([`crate::live::Tally::Eager`] counts
    /// each such fire, which is no bug); a rung is left unstated only when
    /// it cannot be seated at all. Empty, the default: every rung armed.
    /// The runtime reads it for the model status only; it changes no cut.
    #[serde(default)]
    pub eager_rungs: Vec<u32>,
    /// Bytes of the chunks stated here that the engine holds back for its
    /// fires and bodies: the runtime's pool takes no more than the range
    /// less this. A load fact the runtime seeds the pool's hold-back from;
    /// an engine that arms at the weight residency the load starts with
    /// answers there what it holds from then on
    /// (`Engine::weight_residency`), before the load returns, and nothing
    /// moves it while serving. Zero, the default: the pool may take every
    /// chunk stated.
    #[serde(default)]
    pub held_bytes: u64,
    /// The chunks the rows of the widest fire the load states take, or one
    /// request's whole sequence where that is less: what a pool that holds
    /// its weights whole keeps beside them
    /// ([`holds_whole`]). Zero, the default, where the engine states none:
    /// one chunk is kept.
    #[serde(default)]
    pub fire_chunks: u32,
    /// Bytes the driver holds on the device beside the engine's span when
    /// the load returns (graph bodies instantiated, modules, library
    /// workspaces): read by the policy's ledger, taken out of no range.
    /// Fixed at load: every capture has ended by then. Zero, the default:
    /// nothing measured.
    #[serde(default)]
    pub outside_bytes: u64,
    /// The span under the largest rung's activation is backed on demand,
    /// not from the load: the engine backs its own activation carve before
    /// a fire, and the runtime backs a span segment
    /// ([`crate::Engine::commit_span`]) before it opens any chunk there for
    /// state (lent by a lowered rung), giving it back
    /// ([`crate::Engine::release_span`]) once no state chunk is open there
    /// and no rung lends it. Where a mapped heap is resident whether touched
    /// or not (Metal). `false`: the whole span is backed from the load.
    #[serde(default)]
    pub span_backed_on_demand: bool,
    /// The chunks from the range's end a rung's activation may take as the
    /// engine stands, the guest term of its fires included
    /// ([`crate::GuestTerm`]). `None`: nothing of the engine's own bounds
    /// it, and the activation may take every chunk state can move out of.
    /// The runtime sets aside no rung whose activation with the term is
    /// over it (fires are cut to the widest rung under it), and reads it
    /// where it fits a rung, keeping nothing derived from it: a later
    /// statement replaces it.
    #[serde(default)]
    pub act_span_chunks: Option<u32>,
    /// Host chunks state can be parked in, one id space beside the device's
    /// (CONTRACT-BC 22): chunks of `chunk_bytes`, ids from 0, none reserved,
    /// no table (a host ref names its place), any state shape taking any
    /// chunk. A slot lies at [`SlotShape::tier_offset`] of the host tier,
    /// laid out as the same slot on the device, so a slot moves whole.
    #[serde(default)]
    pub host_chunks: u32,
    /// Disk chunks below host memory, one id space beside the host's: the
    /// disk tier's byte budget covers every state shape, divided into
    /// chunks of `chunk_bytes` (each on the slot file's direct I/O
    /// boundary), ids from 0, none reserved, no table, any state shape
    /// taking any chunk. A disk ref of shape s is
    /// `chunk * s.slots_per_chunk + index`, laid out as the same slot on the device (and the host
    /// tier): [`SlotShape::tier_offset`] of the engine's slot file with its
    /// disk chunk's bytes. The engine states the division at load.
    #[serde(default)]
    pub disk_chunks: u32,
    /// One recurrent-state record's bytes as the model's state rows take
    /// them (not the slots or chunks a pool lays it in); 0 where the model
    /// holds no recurrent state. Where the engine serves windowed layers as
    /// ring + buffer ([`crate::Capabilities::windowed_state`]), the record
    /// holds each windowed layer's ring too, and this counts them
    /// ([`ChunkFacts::windowed`]).
    #[serde(default)]
    pub record_bytes: u64,
    /// The windowed (sliding-window attention) layers whose rings the
    /// lane's record holds (CONTRACT-BC 19, 21), by layer, ascending; empty
    /// where the model has none or the engine does not serve them as ring +
    /// buffer. The record carries each ring as opaque bytes: it copies,
    /// parks and restores with the record, and its layout is the engine's.
    #[serde(default)]
    pub windowed: Vec<WindowedLayer>,
    /// The streamable weights' slot shapes ([`WeightShape`]), ids apart
    /// from [`ChunkFacts::shapes`]'. Empty where nothing streams.
    #[serde(default)]
    pub weights: Vec<WeightShape>,
}

/// One windowed layer's ring in a lane's recurrent-state record
/// (CONTRACT-BC 19, 21): the layer's K and V of its last `window` folded
/// rows, row `r` at ring place `r mod window`. Record bytes: they copy,
/// park and restore with the record and are costed in the record's tier.
/// The contract states only their bytes; how the rows lie inside them (a
/// plane of their own or inside the state bytes, padded or not) is the
/// engine's, and `window` need not be a page multiple. Attention over rows
/// chosen by score (index-selected or compressed attention) is no window:
/// it stays kv. Attention sinks that are learned logits (DeepSeek's,
/// gpt-oss's: a weight in the softmax, no stored row) are untouched by the
/// ring; a model with stored sink rows gets its field when one arrives.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowedLayer {
    /// The model's layer.
    pub layer: u32,
    /// W: the rows the layer attends back over, its own row included; the
    /// rows the ring holds.
    pub window: u32,
    /// The ring's bytes in the record: at least `window` times the layer's
    /// K and V bytes of one row; an engine that pads them (to a page
    /// multiple, say) states the padded bytes.
    pub bytes: u64,
}

/// How the pool's segments stand and may move.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentFacts {
    /// Segments backed from the load on.
    pub committed: u32,
    /// Segments the pool's address range holds at most.
    pub max: u32,
    pub growth: Growth,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Growth {
    /// The pool is whole from its load: `committed == max`.
    #[default]
    Fixed,
    /// State grows from the bottom of the range; activation lives apart.
    Bottom,
    /// State grows from the bottom and activation from a fixed top of the
    /// same range; the boundary moves by evacuation.
    TwoEnded,
}

/// What a reserved chunk is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reserved {
    /// Chunk 0: what the null record ([`crate::LaneRecord::Null`]), an
    /// unset table entry, or a window list's slot trimmed behind its window,
    /// reads (ref 0).
    Null,
    /// State of lanes the runtime does not seat (`Lane::kv_less` lanes that
    /// carry state of their own), `lanes` of them.
    Runtimeless { lanes: u32 },
    /// The engine's own tables, sized at load from the shapes it states
    /// (REDESIGN 2.6): the weight cache's atom tables and use counters, and
    /// the tables an adapter's planes are read through. Model bytes, never
    /// state: no slot ref names them and nothing parks or drops them.
    Tables,
}

/// `chunks` chunks from `first`, reserved for `what`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservedRun {
    pub what: Reserved,
    pub first: u32,
    pub chunks: u32,
}

/// `chunks` chunk ids from `first`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRun {
    pub first: u32,
    pub chunks: u32,
}

impl ChunkRun {
    #[must_use]
    pub fn end(self) -> u64 {
        u64::from(self.first) + u64::from(self.chunks)
    }

    #[must_use]
    pub fn contains(self, chunk: u32) -> bool {
        chunk >= self.first && u64::from(chunk) < self.end()
    }

    fn overlaps(self, other: ChunkRun) -> bool {
        self.chunks > 0
            && other.chunks > 0
            && u64::from(self.first) < other.end()
            && u64::from(other.first) < self.end()
    }
}

/// How the slots of one shape hold a working set's state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotKind {
    /// A record a working set holds whole (recurrent and conv state, a
    /// frame cache, snapshots), cut into
    /// `pieces` equal slots where it is larger than a chunk.
    Fixed { pieces: u32 },
    /// Per-token state that grows with the sequence (full-attention kv,
    /// compressed pools): a slot holds `tokens` tokens, of which the model
    /// keeps one row every `rate` (`tokens // rate` rows a slot).
    ///
    /// `window`: `None` on every shape the runtime serves (windowed layers
    /// are ring + buffer: [`ChunkFacts::windowed`],
    /// [`SlotRole::WindowBuffer`]). With a `window`, a window list: the
    /// rows of the layers read through that sliding window, `tokens`
    /// (`T_w`) its own page size. A lane's table for it is in its own token
    /// order, entry `i` the slot of rows `[i * T_w, (i + 1) * T_w)`; a slot
    /// the runtime trimmed (its last row below `committed_end - window`) is
    /// ref 0, the null chunk.
    List {
        tokens: u32,
        rate: u32,
        #[serde(default)]
        window: Option<u32>,
    },
}

/// One slot shape: the unit of every chunk that holds its slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotShape {
    pub id: ShapeId,
    pub kind: SlotKind,
    pub slot_bytes: u64,
    pub slots_per_chunk: u32,
    /// The sets of a shape's slots one working set holds: 1 for every kind.
    /// A fixed shape's copy-on-write record is not the working set's: the
    /// runtime holds one a lane a fire runs.
    pub sets_per_working_set: u32,
    /// The trace's cache rows the slot lays out, in order (layer-major);
    /// empty where the engine does not say.
    #[serde(default)]
    pub rows: Vec<u32>,
    /// The chunks this shape is held to, where its slots cannot share the
    /// pool (a backend whose planes are sized per shape at load); `None`
    /// takes chunks from the shared pool.
    #[serde(default)]
    pub pinned: Option<Pinned>,
    /// What the shape holds, where its kind alone does not say: a list
    /// shape is the kv list or the rs list (CONTRACT-BC 18).
    #[serde(default)]
    pub role: SlotRole,
}

/// What a slot shape holds beside its kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlotRole {
    /// The state its kind names: kv for a list (a window's for a window
    /// list), a record for a fixed shape.
    #[default]
    State,
    /// The rs buffer (a list shape only): a slot holds `tokens` unfolded
    /// rows of every recurrent layer's rs planes; buffered row `s` lies in
    /// slot `(s - base) / tokens` of the lane's `RsVerb::Buffer::pages`, at
    /// row `(s - base) % tokens`.
    RsBuffer,
    /// The window buffer (a list shape of rate 1 and no `window` only;
    /// CONTRACT-BC 19, 21): a slot holds `tokens` unfolded rows of every
    /// windowed layer's K and V ([`ChunkFacts::windowed`]), layer-major as
    /// the engine lays them. A lane's table of it in [`crate::Lane::tables`]
    /// is in token order from [`crate::WindowFold::base`]: entry `i`
    /// holds rows `[base + i * tokens, base + (i + 1) * tokens)`. On a
    /// hybrid the rs rows keep the rs list; this list holds window K/V
    /// only.
    WindowBuffer,
    /// The windowed layers' ring region where it lies at chunk starts (a
    /// fixed shape of one slot a chunk; CONTRACT-BC 21): a piece of the
    /// lane's record beside its state shapes, stated before them, so the
    /// record names its ring pieces first. The record is one unit across
    /// every fixed shape it spans: it parks, restores and copies (its
    /// `[run, cow]`) whole. A kv-only windowed model states the ring shape
    /// and no state shape.
    Ring,
    /// One guest instance's bind-time launch tables (a fixed shape): an
    /// instance of `n` slots holds bytes `[k * slot_bytes, (k + 1) *
    /// slot_bytes)` of its tables in slot `k` of
    /// [`crate::program::InstanceBinding::instance_slots`].
    Instance,
    /// One channel's ring (a fixed shape): its cells and head / tail words,
    /// at the slots [`crate::program::RingFacts`] states, in the order of
    /// [`crate::program::RingSlots::slots`] or
    /// [`crate::channel::ChannelRegistration::slots`].
    Channel,
    /// One adapter's planes (a fixed shape), written once at the bind that
    /// lands it, in the slots of
    /// [`crate::program::InstanceBinding::adapter_slots`] as the engine's
    /// [`crate::program::ProgramFacts::adapter`] states.
    Adapter,
}

impl SlotRole {
    /// Whether the slot's bytes can be rebuilt from the tokens the runtime
    /// holds. A slot that is not may be parked on another tier (copied out
    /// and back to any slot) but never dropped: an instance's tables and a
    /// ring's unread cells exist nowhere else.
    #[must_use]
    pub fn replayable(self) -> bool {
        match self {
            SlotRole::State | SlotRole::RsBuffer | SlotRole::WindowBuffer | SlotRole::Ring => true,
            SlotRole::Instance | SlotRole::Channel | SlotRole::Adapter => false,
        }
    }
}

/// A shape's own chunks on each tier, and the id the engine numbers the
/// first device slot by today: slot ref `r` of the device run is the
/// engine's slot `ids_from + r - device.first * slots_per_chunk`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pinned {
    pub device: ChunkRun,
    #[serde(default)]
    pub host: ChunkRun,
    #[serde(default)]
    pub disk: ChunkRun,
    #[serde(default)]
    pub ids_from: u32,
}

impl SlotKind {
    /// One set a working set, of every kind: a fixed shape's copy-on-write
    /// reserve is a record a running lane, held by the runtime.
    #[must_use]
    pub const fn sets_per_working_set(self) -> u32 {
        1
    }

    #[must_use]
    pub const fn per_token(self) -> bool {
        !matches!(self, SlotKind::Fixed { .. })
    }

    /// The rows a window list retains; `None` for every other kind.
    #[must_use]
    pub const fn window(self) -> Option<u32> {
        match self {
            SlotKind::List { window, .. } => window,
            SlotKind::Fixed { .. } => None,
        }
    }
}

impl SlotShape {
    #[must_use]
    pub fn slot_ref(&self, chunk: u32, index: u32) -> u32 {
        chunk
            .saturating_mul(self.slots_per_chunk)
            .saturating_add(index)
    }

    /// The chunk a slot ref lies in.
    #[must_use]
    pub fn chunk_of(&self, slot: u32) -> u32 {
        slot / self.slots_per_chunk.max(1)
    }

    /// Where slot ref `slot` lies in a tier of chunks of `chunk_bytes`
    /// whose chunk ids are its places (the host tier, CONTRACT-BC 22):
    /// `chunk * chunk_bytes + index * slot_bytes`.
    #[must_use]
    pub fn tier_offset(&self, chunk_bytes: u64, slot: u32) -> u64 {
        let per_chunk = self.slots_per_chunk.max(1);
        u64::from(slot / per_chunk) * chunk_bytes + u64::from(slot % per_chunk) * self.slot_bytes
    }

    /// The slots this shape has on the device: its pinned run's, or every
    /// slot the shared pool's chunks hold.
    #[must_use]
    pub fn device_slots(&self, facts: &ChunkFacts) -> u64 {
        let chunks = self
            .pinned
            .map_or(facts.state_chunks(), |p| p.device.chunks);
        u64::from(chunks) * u64::from(self.slots_per_chunk)
    }
}

impl ChunkFacts {
    #[must_use]
    pub fn shape(&self, id: ShapeId) -> Option<&SlotShape> {
        self.shapes.iter().find(|shape| shape.id == id)
    }

    /// The kv list: the list shape of full (unwindowed) kv pages.
    #[must_use]
    pub fn kv_list(&self) -> Option<&SlotShape> {
        // `window: None`: a window list is no kv list.
        self.shapes.iter().find(|shape| {
            shape.role == SlotRole::State
                && matches!(shape.kind, SlotKind::List { window: None, .. })
        })
    }

    /// The tokens a kv page holds: the kv list's slot, else a window list's,
    /// else the rs buffer's; 0 where the load states no list.
    #[must_use]
    pub fn page_tokens(&self) -> u32 {
        let list = |shape: &SlotShape| match shape.kind {
            SlotKind::List { tokens, .. } => Some(tokens),
            SlotKind::Fixed { .. } => None,
        };
        self.kv_list()
            .and_then(list)
            .or_else(|| {
                self.shapes
                    .iter()
                    .filter(|shape| shape.role == SlotRole::State)
                    .find_map(list)
            })
            .or_else(|| self.shapes.iter().find_map(list))
            .unwrap_or(0)
    }

    /// The window buffer's shape ([`SlotRole::WindowBuffer`]), where the
    /// engine serves windowed layers as ring + buffer.
    #[must_use]
    pub fn window_buffer(&self) -> Option<&SlotShape> {
        self.shapes
            .iter()
            .find(|shape| shape.role == SlotRole::WindowBuffer)
    }

    /// The bytes of every windowed layer's ring a record holds.
    #[must_use]
    pub fn ring_bytes(&self) -> u64 {
        self.windowed
            .iter()
            .fold(0u64, |sum, layer| sum.saturating_add(layer.bytes))
    }

    /// The pages a piece of a record's ring holds, where the ring's pages do
    /// not divide evenly over its pieces: how they are cut is then a choice of
    /// the layout's no count or size of the record shows, and state laid by
    /// another cut reads as other rows. `None` where they do, or where no ring
    /// lies in pieces of its own.
    #[must_use]
    pub fn ring_cut(&self) -> Option<u32> {
        let page = self.window_buffer()?.slot_bytes.max(1);
        let ring = self.shapes.iter().find(|s| s.role == SlotRole::Ring)?;
        let SlotKind::Fixed { pieces } = ring.kind else {
            return None;
        };
        let pages = self.ring_bytes() / page;
        let cut = ring.slot_bytes / page;
        (pages.div_ceil(u64::from(pieces.max(1))) < cut && pieces > 1)
            .then(|| u32::try_from(cut).unwrap_or(u32::MAX))
    }

    /// The kv pages the device holds: the kv list's slots on its pinned run,
    /// or every state chunk as kv slots in a shared pool.
    #[must_use]
    pub fn kv_device_pages(&self) -> u64 {
        self.kv_list().map_or(0, |shape| shape.device_slots(self))
    }

    /// The kv pages the host tier holds.
    #[must_use]
    pub fn kv_host_pages(&self) -> u64 {
        self.kv_list().map_or(0, |shape| match shape.pinned {
            Some(pinned) => u64::from(pinned.host.chunks) * u64::from(shape.slots_per_chunk),
            None => u64::from(self.host_chunks) * u64::from(shape.slots_per_chunk),
        })
    }

    /// The kv pages the disk tier holds.
    #[must_use]
    pub fn kv_disk_pages(&self) -> u64 {
        self.kv_list().map_or(0, |shape| match shape.pinned {
            Some(pinned) => u64::from(pinned.disk.chunks) * u64::from(shape.slots_per_chunk),
            None => u64::from(self.disk_chunks) * u64::from(shape.slots_per_chunk),
        })
    }

    #[must_use]
    pub fn weight(&self, id: ShapeId) -> Option<&WeightShape> {
        self.weights.iter().find(|shape| shape.id == id)
    }

    #[must_use]
    pub fn reserved_chunks(&self) -> u32 {
        self.reserved
            .iter()
            .fold(0u32, |sum, run| sum.saturating_add(run.chunks))
    }

    #[must_use]
    pub fn is_reserved(&self, chunk: u32) -> bool {
        self.reserved.iter().any(|run| {
            ChunkRun {
                first: run.first,
                chunks: run.chunks,
            }
            .contains(chunk)
        })
    }

    /// What rung `at` of [`ChunkFacts::act_chunks`] holds of a fire's
    /// replay, as the engine states it.
    #[must_use]
    pub fn rung_replay(&self, at: usize) -> Option<&crate::RungReplay> {
        self.act_replay.get(at)
    }

    /// The rows `step` asks its activation rung for: its own, or, where the
    /// rung they pick does not hold what its lanes replay ahead of them
    /// ([`crate::fire::rung_holds`]: a decode lane's buffered rows take rs
    /// scratch on a load that is not compact), the tokens of the smallest
    /// rung that does.
    #[must_use]
    pub fn step_rows(&self, step: &crate::Step) -> u32 {
        let own = step.rows();
        if step.lanes.iter().all(|lane| lane.replay_stated.is_none()) {
            return own;
        }
        let stated = |lane: &crate::Lane| lane.replay_stated.unwrap_or_default();
        let compact = crate::fire::scratch_compact(
            self.rs_compact,
            self.rs_scratch_per_fire,
            step.lanes
                .iter()
                .all(|lane| lane.replay_stated.is_none_or(|stated| stated.one_run)),
            step.lanes.iter().any(|lane| !lane.rs_snapshots.is_empty()),
        );
        let rows = crate::ReplayRows::of_lanes(
            step.lanes
                .iter()
                .map(|lane| (lane.rows(), stated(lane).replayed)),
            compact,
        );
        let mut rungs = self
            .act_chunks
            .iter()
            .zip(&self.act_replay)
            .filter(|((tokens, _), _)| *tokens >= own);
        match rungs.clone().next() {
            Some((_, first)) if crate::fire::rung_holds(first, rows).is_err() => rungs
                .find(|(_, rung)| crate::fire::rung_holds(rung, rows).is_ok())
                .map_or(own, |(&(tokens, _), _)| tokens),
            _ => own,
        }
    }

    #[must_use]
    pub fn act_chunks_max(&self) -> u32 {
        self.act_chunks.last().map_or(0, |&(_, chunks)| chunks)
    }

    /// The guest state the device can hold live: its state chunks' bytes
    /// less what the engine holds back of them. The room a guest program's
    /// registration binds within, and so the most guest state any seats
    /// hold on the device, which a disk tier derived on its own gives a
    /// home when they are evicted.
    #[must_use]
    pub fn guest_room_bytes(&self) -> u64 {
        u64::from(self.state_chunks())
            .saturating_mul(self.chunk_bytes)
            .saturating_sub(self.held_bytes)
    }

    /// The chunks state may take beside the largest rung's activation.
    #[must_use]
    pub fn state_chunks(&self) -> u32 {
        self.total_chunks
            .saturating_sub(self.reserved_chunks())
            .saturating_sub(self.act_chunks_max())
    }

    /// Checks the facts hang together: chunk 0 null, reserved and pinned
    /// runs inside the pool and apart, shapes distinct and fitting a chunk,
    /// every slot ref a `u32`, rungs ascending, every eager rung a rung
    /// stated, no more held back than the pool, segments that cover the
    /// pool.
    pub fn validate(&self) -> Result<()> {
        let invalid = |what: String| Err(Error::Invalid(format!("chunk facts: {what}")));
        let replays = self
            .shapes
            .iter()
            .any(|shape| shape.role == SlotRole::RsBuffer);
        if replays && !self.act_chunks.is_empty() && self.act_replay.is_empty() {
            return invalid(
                "this engine states no rs scratch model for its rungs (act_replay), and its \
                 load replays buffered recurrent rows"
                    .into(),
            );
        }
        if !self.act_replay.is_empty() && self.act_replay.len() != self.act_chunks.len() {
            return invalid(format!(
                "{} rungs' replay bounds stated for {} rungs",
                self.act_replay.len(),
                self.act_chunks.len()
            ));
        }
        let total = u64::from(self.total_chunks);
        if !matches!(
            self.reserved.first(),
            Some(ReservedRun {
                what: Reserved::Null,
                first: 0,
                chunks: 1..,
            })
        ) {
            return invalid("chunk 0 is not the null chunk".into());
        }
        let mut runs: Vec<(String, ChunkRun)> = self
            .reserved
            .iter()
            .map(|run| {
                (
                    format!("{:?}", run.what),
                    ChunkRun {
                        first: run.first,
                        chunks: run.chunks,
                    },
                )
            })
            .collect();
        for (at, shape) in self.shapes.iter().enumerate() {
            if self.shapes[..at].iter().any(|s| s.id == shape.id) {
                return invalid(format!("shape {} is stated twice", shape.id));
            }
            if shape.slots_per_chunk == 0 {
                return invalid(format!("shape {} has no slots a chunk", shape.id));
            }
            let slots_bytes = shape
                .slot_bytes
                .saturating_mul(u64::from(shape.slots_per_chunk));
            if slots_bytes > self.chunk_bytes {
                return invalid(format!(
                    "shape {}'s {} slots of {} bytes are past a chunk's {}",
                    shape.id, shape.slots_per_chunk, shape.slot_bytes, self.chunk_bytes
                ));
            }
            if total.saturating_mul(u64::from(shape.slots_per_chunk)) > u64::from(u32::MAX) + 1 {
                return invalid(format!("shape {}'s slot refs pass a u32", shape.id));
            }
            if shape.sets_per_working_set != shape.kind.sets_per_working_set() {
                return invalid(format!(
                    "shape {} holds {} sets a working set, its kind {}",
                    shape.id,
                    shape.sets_per_working_set,
                    shape.kind.sets_per_working_set()
                ));
            }
            match shape.kind {
                SlotKind::Fixed { pieces: 0 }
                | SlotKind::List { tokens: 0, .. }
                | SlotKind::List { rate: 0, .. }
                | SlotKind::List {
                    window: Some(0), ..
                } => {
                    return invalid(format!(
                        "shape {}'s kind {:?} is empty",
                        shape.id, shape.kind
                    ));
                }
                _ => {}
            }
            if shape.role == SlotRole::RsBuffer
                && !matches!(shape.kind, SlotKind::List { window: None, .. })
            {
                return invalid(format!(
                    "shape {} buffers rs rows as {:?}; the rs buffer is a list shape of no window",
                    shape.id, shape.kind
                ));
            }
            if shape.role == SlotRole::WindowBuffer {
                if !matches!(
                    shape.kind,
                    SlotKind::List {
                        rate: 1,
                        window: None,
                        ..
                    }
                ) {
                    return invalid(format!(
                        "shape {} buffers window rows as {:?}; the window buffer is a list \
                         shape of rate 1 and no window",
                        shape.id, shape.kind
                    ));
                }
                if let Some(other) = self.shapes[..at]
                    .iter()
                    .find(|s| s.role == SlotRole::WindowBuffer)
                {
                    return invalid(format!(
                        "shapes {} and {} are both the window buffer",
                        other.id, shape.id
                    ));
                }
            }
            if shape.role == SlotRole::Ring {
                if !matches!(shape.kind, SlotKind::Fixed { .. }) || shape.slots_per_chunk != 1 {
                    return invalid(format!(
                        "shape {} lays the ring as {:?}, {} a chunk; the ring shape is a fixed \
                         shape of one slot a chunk",
                        shape.id, shape.kind, shape.slots_per_chunk
                    ));
                }
                if let Some(other) = self.shapes[..at].iter().find(|s| {
                    s.role == SlotRole::Ring
                        || (s.role == SlotRole::State && matches!(s.kind, SlotKind::Fixed { .. }))
                }) {
                    return invalid(format!(
                        "shape {} is the ring shape after shape {}: one ring shape, stated before \
                         the record's state shapes",
                        shape.id, other.id
                    ));
                }
            }
            if let Some(window) = shape.kind.window()
                && let Some(other) = self.shapes[..at]
                    .iter()
                    .find(|s| s.kind.window() == Some(window))
            {
                return invalid(format!(
                    "shapes {} and {} are both the window list of {window} rows",
                    other.id, shape.id
                ));
            }
            if let Some(pinned) = shape.pinned {
                if pinned.host.end() > u64::from(self.host_chunks)
                    || pinned.disk.end() > u64::from(self.disk_chunks)
                {
                    return invalid(format!("shape {}'s pinned tiers pass the pool", shape.id));
                }
                runs.push((format!("shape {}", shape.id), pinned.device));
            }
        }
        for (at, weight) in self.weights.iter().enumerate() {
            if self.shapes.iter().any(|s| s.id == weight.id)
                || self.weights[..at].iter().any(|w| w.id == weight.id)
            {
                return invalid(format!("weight shape {} is stated twice", weight.id));
            }
            if weight.slots_per_chunk == 0 || weight.slot_bytes == 0 || weight.count == 0 {
                return invalid(format!("weight shape {} is empty", weight.id));
            }
            if weight
                .slot_bytes
                .saturating_mul(u64::from(weight.slots_per_chunk))
                > self.chunk_bytes
            {
                return invalid(format!(
                    "weight shape {}'s {} slots of {} bytes are past a chunk's {}",
                    weight.id, weight.slots_per_chunk, weight.slot_bytes, self.chunk_bytes
                ));
            }
            if weight.floor_slots > weight.count {
                return invalid(format!(
                    "weight shape {} stages {} slots of {} atoms",
                    weight.id, weight.floor_slots, weight.count
                ));
            }
        }
        for (at, (name, run)) in runs.iter().enumerate() {
            if run.end() > total {
                return invalid(format!("{name}'s chunks pass the {total} there are"));
            }
            if let Some((other, _)) = runs[..at].iter().find(|(_, o)| o.overlaps(*run)) {
                return invalid(format!("{name}'s chunks overlap {other}'s"));
            }
        }
        if self
            .act_chunks
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0 || pair[0].1 > pair[1].1)
        {
            return invalid("activation rungs are not ascending".into());
        }
        if self.eager_rungs.windows(2).any(|pair| pair[0] >= pair[1]) {
            return invalid("eager rungs are not ascending".into());
        }
        if let Some(rung) = self
            .eager_rungs
            .iter()
            .find(|rung| !self.act_chunks.iter().any(|(tokens, _)| tokens == *rung))
        {
            return invalid(format!("eager rung {rung} is not a rung stated"));
        }
        if self.held_bytes > total.saturating_mul(self.chunk_bytes) {
            return invalid(format!(
                "{} bytes held back are past the pool's {total} chunks",
                self.held_bytes
            ));
        }
        self.validate_windowed()?;
        if u64::from(self.reserved_chunks()) + u64::from(self.act_chunks_max()) > total {
            return invalid("reserved and activation chunks pass the pool".into());
        }
        let segments = &self.segments;
        if self.segment_chunks == 0
            || segments.committed > segments.max
            || u64::from(segments.max) * u64::from(self.segment_chunks) < total
            || (segments.growth == Growth::Fixed && segments.committed != segments.max)
        {
            return invalid(format!(
                "segments {segments:?} of {} chunks do not cover the {total} chunks",
                self.segment_chunks
            ));
        }
        Ok(())
    }
}

impl ChunkFacts {
    /// Windowed layers as ring + buffer (CONTRACT-BC 21): layers ascending
    /// and distinct, each ring of some rows and bytes, the record holding
    /// every ring, a window buffer stated exactly where a ring is, and no
    /// window list beside them (one load serves windowed layers one way).
    fn validate_windowed(&self) -> Result<()> {
        let invalid = |what: String| Err(Error::Invalid(format!("chunk facts: {what}")));
        if self
            .windowed
            .windows(2)
            .any(|pair| pair[0].layer >= pair[1].layer)
        {
            return invalid("windowed layers are not ascending and distinct".into());
        }
        if let Some(layer) = self
            .windowed
            .iter()
            .find(|layer| layer.window == 0 || layer.bytes == 0)
        {
            return invalid(format!(
                "windowed layer {}'s ring of {} rows in {} bytes is empty",
                layer.layer, layer.window, layer.bytes
            ));
        }
        if self.ring_bytes() > self.record_bytes {
            return invalid(format!(
                "the windowed layers' rings take {} bytes, past the record's {}",
                self.ring_bytes(),
                self.record_bytes
            ));
        }
        // Rings in pieces of their own: what the record holds past them lies
        // in a state shape, and is a recurrent state's.
        let fixed = |role| {
            let of = |s: &&SlotShape| s.role == role && matches!(s.kind, SlotKind::Fixed { .. });
            self.shapes.iter().find(of)
        };
        if self.record_bytes > self.ring_bytes()
            && fixed(SlotRole::State).is_none()
            && let Some(ring) = fixed(SlotRole::Ring)
        {
            return invalid(format!(
                "the record's {} bytes run past its rings' {} in shape {}, and no state shape \
                 holds the rest: what a ring's pieces leave empty is no state",
                self.record_bytes,
                self.ring_bytes(),
                ring.id
            ));
        }
        if self.windowed.is_empty()
            && let Some(ring) = self.shapes.iter().find(|s| s.role == SlotRole::Ring)
        {
            return invalid(format!(
                "shape {} is the ring shape of a load that states no windowed layer",
                ring.id
            ));
        }
        match (self.windowed.is_empty(), self.window_buffer()) {
            (true, Some(shape)) => {
                return invalid(format!(
                    "shape {} is the window buffer of a load that states no windowed layer",
                    shape.id
                ));
            }
            (false, None) => {
                return invalid("windowed layers are stated with no window buffer".into());
            }
            _ => {}
        }
        if !self.windowed.is_empty()
            && let Some(list) = self.shapes.iter().find(|s| s.kind.window().is_some())
        {
            return invalid(format!(
                "shape {} is a window list beside windowed layers served as ring + buffer",
                list.id
            ));
        }
        Ok(())
    }
}

/// Where the engine keeps each logical chunk: the runtime names logical
/// chunks (in slot refs), the kernels address physical ones. Owned by the
/// engine, starting as the identity; only [`ChunkTable::apply`] changes it,
/// stream-ordered before the next fire. Logical and physical ids are a
/// permutation of `0..total_chunks`, so a free logical chunk always has a
/// physical chunk to be moved onto.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkTable {
    physical: Vec<u32>,
    logical: Vec<u32>,
}

impl ChunkTable {
    #[must_use]
    pub fn identity(chunks: u32) -> ChunkTable {
        let ids: Vec<u32> = (0..chunks).collect();
        ChunkTable {
            physical: ids.clone(),
            logical: ids,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.physical.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.physical.is_empty()
    }

    #[must_use]
    pub fn physical(&self, logical: u32) -> Option<u32> {
        self.physical.get(logical as usize).copied()
    }

    #[must_use]
    pub fn logical(&self, physical: u32) -> Option<u32> {
        self.logical.get(physical as usize).copied()
    }

    /// The table by logical chunk, what a kernel reads.
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.physical
    }

    /// Moves each `(logical, physical)` of `evacuation` onto its physical
    /// chunk; the logical chunk that was there (free, by the runtime's word)
    /// takes the moved one's old place. The engine copies the bytes before
    /// it applies the table, on the same stream. All or nothing.
    pub fn apply(&mut self, evacuation: &Evacuation) -> Result<()> {
        let len = self.physical.len();
        if let Some(&(logical, physical)) = evacuation
            .moves
            .iter()
            .find(|&&(l, p)| l as usize >= len || p as usize >= len)
        {
            return Err(Error::Invalid(format!(
                "evacuation moves chunk {logical} to {physical} of {len}"
            )));
        }
        let mut moved = vec![false; len];
        for &(logical, _) in &evacuation.moves {
            if std::mem::replace(&mut moved[logical as usize], true) {
                return Err(Error::Invalid(format!(
                    "evacuation moves chunk {logical} twice"
                )));
            }
        }
        for &(logical, physical) in &evacuation.moves {
            let from = self.physical[logical as usize];
            let displaced = self.logical[physical as usize];
            self.physical.swap(logical as usize, displaced as usize);
            self.logical[physical as usize] = logical;
            self.logical[from as usize] = displaced;
        }
        Ok(())
    }
}

/// Logical chunks moved onto new physical chunks, `(logical, physical)`:
/// the bytes copied and the [`ChunkTable`] updated on the engine's stream
/// before the next fire, so a segment empties without a held slot changing
/// its ref.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evacuation {
    pub moves: Vec<(u32, u32)>,
}

/// Slots of one shape copied between tiers or within one: whole slots
/// `(src, dst)`, and for list shapes token runs inside slots.
///
/// Tiers (CONTRACT-BC 22): `src`/`dst` each the engine's device domain,
/// [`MemoryDomain::HostPinned`] (refs of [`ChunkFacts::host_chunks`]) or
/// [`MemoryDomain::LocalDisk`] (refs of any state shape in
/// [`ChunkFacts::disk_chunks`]). Device refs are logical, through the
/// [`ChunkTable`]; host and disk refs name their place. Token runs are
/// device to device only. The copy is ordered on the engine's stream after
/// every fire submitted before it and before every fire after it, and
/// copies among themselves in submission order, so the runtime may name a
/// destination slot again as soon as the call returns; it gives a source
/// slot back only once the copy has read it
/// ([`crate::Engine::copy_slots_landing`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotCopy {
    pub shape: ShapeId,
    pub src: MemoryDomain,
    pub dst: MemoryDomain,
    pub slots: Vec<(u32, u32)>,
    #[serde(default)]
    pub runs: Vec<SlotRun>,
}

/// `tokens` tokens from token `src_token` of slot `src` to `dst_token` of
/// slot `dst`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotRun {
    pub src: u32,
    pub src_token: u32,
    pub dst: u32,
    pub dst_token: u32,
    pub tokens: u32,
}

/// Why a pool could not be fitted: the room against the least it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitShort {
    pub room: u64,
    pub least: u64,
}

impl std::fmt::Display for FitShort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the device has {} MiB for the state pool under its allowance (`[engine.memory] \
             budget_device`, or the whole device), and one working set at the declared context \
             beside the largest fire's activation takes {} MiB; state a shorter `[engine] \
             max_context`, a larger budget, or serve a quantized deployment of the model",
            self.room >> 20,
            self.least >> 20,
        )
    }
}

/// The chunks a pool of `room` bytes holds, chunks of `chunk_bytes`: every
/// whole chunk, capped at the `u32` id space, provided it seats
/// `least_chunks` of state (one working set at the declared context) beside
/// the largest rung's `act_chunks`.
pub fn fit(
    room: u64,
    chunk_bytes: u64,
    act_chunks: u32,
    least_chunks: u32,
) -> std::result::Result<u32, FitShort> {
    let least = u64::from(least_chunks) + u64::from(act_chunks);
    let chunks = room
        .checked_div(chunk_bytes)
        .unwrap_or(0)
        .min(u64::from(u32::MAX));
    if chunk_bytes == 0 || chunks < least {
        return Err(FitShort {
            room,
            least: least.saturating_mul(chunk_bytes),
        });
    }
    Ok(u32::try_from(chunks).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::{
        ChunkFacts, Growth, PassRoom, Reserved, ReservedRun, SegmentFacts, ShapeId, SlotKind,
        SlotRole, SlotShape, WindowedLayer,
    };

    /// What a pass reads lies in one run as what it makes does, its ring of two
    /// cells: a pool of runs of 65 chunks holds no clip whose noise takes 33,
    /// though the pool has the room and its pixels lie in a run.
    #[test]
    fn a_pass_s_read_ring_lies_in_one_run() {
        let room = |run_chunks| PassRoom {
            chunk_bytes: 4096,
            run_chunks,
            chunks: 427,
        };
        let (noise, pixels) = (33 * 4096, 31 * 4096);
        assert!(!room(65).holds(noise, pixels));
        assert!(room(66).holds(noise, pixels));
        assert!(room(65).holds(noise - 2048, pixels));
        assert!(room(65).holds(0, 65 * 4096) && !room(65).holds(0, 66 * 4096));
        // and past the pool's own room it is refused whatever a run is
        assert!(!room(427).holds(200 * 4096, pixels));
    }

    /// A pool of 11 chunks of 4 KiB in one segment: chunk 0 null, a kv
    /// list of 16 tokens a slot.
    fn facts() -> ChunkFacts {
        let mut facts = ChunkFacts {
            chunk_bytes: 4096,
            total_chunks: 11,
            segment_chunks: 11,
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
            shapes: vec![SlotShape {
                id: ShapeId(0),
                kind: SlotKind::List {
                    tokens: 16,
                    rate: 1,
                    window: None,
                },
                slot_bytes: 4096,
                slots_per_chunk: 1,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::State,
            }],
            ..ChunkFacts::default()
        };
        facts.act_chunks = vec![(64, 1), (256, 2)];
        facts
    }

    /// `facts()` with a window buffer of 16 rows and two windowed layers
    /// whose rings fill the record.
    fn windowed() -> ChunkFacts {
        let mut facts = facts();
        facts.shapes.push(SlotShape {
            id: ShapeId(9),
            kind: SlotKind::List {
                tokens: 16,
                rate: 1,
                window: None,
            },
            slot_bytes: 2048,
            slots_per_chunk: 2,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::WindowBuffer,
        });
        facts.windowed = vec![
            WindowedLayer {
                layer: 0,
                window: 100,
                bytes: 100 * 64,
            },
            WindowedLayer {
                layer: 3,
                window: 128,
                bytes: 128 * 64,
            },
        ];
        facts.record_bytes = facts.ring_bytes();
        facts
    }

    #[test]
    fn windowed_layers_are_rings_in_the_record_beside_one_window_buffer() {
        let ok = windowed();
        assert!(ok.validate().is_ok(), "{:?}", ok.validate());
        assert_eq!(ok.window_buffer().map(|s| s.id), Some(ShapeId(9)));
        let refused = |facts: ChunkFacts, why: &str| {
            let said = facts.validate().unwrap_err().to_string();
            assert!(said.contains(why), "{said}");
        };
        let mut small = windowed();
        small.record_bytes -= 1;
        refused(small, "past the record's");
        let mut no_buffer = windowed();
        no_buffer.shapes.pop();
        refused(no_buffer, "with no window buffer");
        let mut no_layer = windowed();
        no_layer.windowed.clear();
        refused(no_layer, "states no windowed layer");
    }

    #[test]
    fn what_a_ring_s_pieces_leave_empty_is_no_state() {
        let mut facts = windowed();
        facts.shapes.push(SlotShape {
            id: ShapeId(10),
            kind: SlotKind::Fixed { pieces: 4 },
            slot_bytes: 4096,
            slots_per_chunk: 1,
            sets_per_working_set: 1,
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::Ring,
        });
        assert!(facts.validate().is_ok(), "{:?}", facts.validate());
        facts.record_bytes = 4 * 4096;
        let said = facts.validate().unwrap_err().to_string();
        assert!(said.contains("no state shape holds the rest"), "{said}");
    }

    #[test]
    fn a_ring_s_cut_is_stated_where_its_pages_leave_a_choice() {
        // Pages of 2 KiB, `chunk` of them a piece.
        let cut = |pages: u64, chunk: u64, pieces: u32| {
            let mut facts = windowed();
            facts.shapes.push(SlotShape {
                id: ShapeId(10),
                kind: SlotKind::Fixed { pieces },
                slot_bytes: chunk * 2048,
                slots_per_chunk: 1,
                sets_per_working_set: 1,
                rows: Vec::new(),
                pinned: None,
                role: SlotRole::Ring,
            });
            facts.windowed.truncate(1);
            facts.windowed[0].bytes = pages * 2048;
            facts.ring_cut()
        };
        assert_eq!(cut(17, 15, 2), Some(15));
        assert_eq!(cut(33, 15, 3), Some(15));
        assert_eq!(cut(33, 11, 3), None, "even");
        assert_eq!(cut(17, 18, 1), None, "one piece");
        assert_eq!(windowed().ring_cut(), None, "no pieces of its own");
    }
}
