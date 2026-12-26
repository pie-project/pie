use crate::kernels_metal::attn::mla::MlaPlan;
use crate::kernels_metal::linear::moe::RoutedScratch;
use crate::kernels_metal::{
    Bank, Ctx, DecodePlan, KvPool, PrefillPlan, RaggedTensor, RecurrentPool, Tensor,
};
use engine::chunk::ShapeId;
use poem_exec::fire::At;
use poem_ir::{Def, Dim, GeomKind, Node, RuntimeInput, StructKind, Ty, ValueDecl, ValueId};
use poem_ir::{NormAxis, NormWeight};

use crate::device::Handles;
use crate::dispatch::copy::CopyPlan;
use crate::scratch::Scratch;
use crate::window::{Window, Windows};

/// What a run's accessor answers: a value it cannot resolve refuses the
/// fire by name (`crate::kernels_metal::Error::Backend`), never panics.
pub(crate) type Ran<T> = std::result::Result<T, crate::kernels_metal::Error>;

/// A refusal of the fire from the run's accessors. A predicate that only
/// chooses a fused path reads values with `.ok()?`: one that does not
/// resolve declines the fusion, and the plain path refuses it by name.
pub(crate) fn run_fault(detail: String) -> crate::kernels_metal::Error {
    crate::kernels_metal::Error::Backend { op: "run", detail }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightRow {
    Dense(Tensor),

    Planes(Bank),
}

/// Each param's binding, the address table each weight the weight
/// cache streams is read through (`None`: read whole, as bound), and the
/// per-bank adapter address tables (`Def::Bank(b)` -> `PlaneAt*` handle
/// carrying logical `[rows, cols]` + `dtype`).
#[derive(Clone, Debug, Default)]
pub struct WeightTable(
    pub Vec<Option<WeightRow>>,
    pub Vec<Option<crate::store::streamed::Streamed>>,
    pub Vec<Option<Tensor>>,
);

#[derive(Clone, Debug, Default)]
pub struct SlotTable(pub Vec<Option<Tensor>>);

#[derive(Clone, Copy, Debug)]
pub enum CachePool {
    Kv(KvPool),
    Recurrent(RecurrentPool),
}

#[derive(Clone, Debug, Default)]
pub struct CacheTable {
    /// One pool per cache row, in row order.
    pub pools: Vec<CachePool>,
    /// The compressor state beside each kv row a pool gather reads.
    pub compressed: Vec<(u32, PoolSlabs)>,
    /// Each cache row's lane table of record piece ids (its band's), for
    /// the committed scans that index a state by lane.
    pub lane_slots: Vec<Option<Tensor>>,
    /// Each cache row's band, for the snapshot table it reads.
    pub band_of: Vec<Option<usize>>,
    /// Each kv cache row's page table (its list's) among the fire's.
    pub tables: Vec<Option<usize>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheGeometry {
    pub indptr: Option<Tensor>,

    pub indices: Option<Tensor>,

    pub seq_lens: Option<Tensor>,

    pub last_page_len: Option<Tensor>,

    pub kv_len: Option<Tensor>,

    pub row_valid: Option<Tensor>,

    pub request_of_token: Option<Tensor>,

    pub write_page: Option<Tensor>,

    pub write_offset: Option<Tensor>,
}

#[derive(Clone, Copy, Debug)]
pub struct FireTables {
    pub request_of_token: Tensor,

    /// Each readout row's position, lane and mask flag (`inputs::Handles`).
    pub readout_positions: Tensor,

    pub readout_request_of_token: Tensor,

    pub readout_mask_enabled: Tensor,

    pub mask: Tensor,

    pub mask_enabled: Tensor,

    pub mask_stride: u32,
}

/// A compressor's state beside the kv row its gather keys by.
pub type PoolSlabs = crate::kernels_metal::attn::pool::PoolState;

#[derive(Clone, Debug)]
pub struct FireBindings {
    pub tokens: Tensor,

    /// Each row's cache row: the causal bound its attention reads, by row
    /// order whatever position the lane states.
    pub positions: Tensor,

    /// Each row's stated position: what its rotation reads
    /// (`RuntimeInput::Positions`).
    pub rotations: Tensor,

    pub adapter_routes: Option<Tensor>,

    pub readout_rows: Tensor,

    pub readout_indptr: Vec<u32>,

    pub nan_flags: Option<Tensor>,

    pub patches: Option<Tensor>,

    pub patch_segments: Option<Tensor>,

    pub patch_routes: Option<Tensor>,

    pub patch_positions: Option<Tensor>,

    pub patch_grids: Option<Tensor>,

    pub patch_places: Option<Tensor>,

    pub run_segments: Option<Tensor>,

    pub mrope_positions: Option<Tensor>,
    /// Each token row's last key, `[rows]` i32, where the trace reads it.
    pub picture_ends: Option<Tensor>,
    /// Each token row's image mark, `[rows]` i32, where the trace reads it.
    pub image_marks: Option<Tensor>,

    pub group_of_lane: Option<Tensor>,
    pub packings: Vec<(poem_exec::fire::PackingKey, crate::inputs::PackingHandles)>,
    pub group_masks: Vec<crate::inputs::GroupMaskHandles>,

    pub inputs: Vec<(u32, Tensor)>,

    pub voxels: Option<crate::inputs::VoxelHandles>,

    /// One a page table: the kv list's first, the All axis's.
    pub geometry: Vec<CacheGeometry>,
    /// The page table of `geometry` each window list's write descriptors
    /// read, by the window (rows retained) the list keeps.
    pub window_tables: Vec<(u32, usize)>,

    pub tables: FireTables,

    pub rs: Option<std::sync::Arc<crate::rs::Seat>>,

    /// The fire's recurrent snapshot table, when a lane snapshots
    /// (`crate::kernels_metal::ssm::Snapshots`).
    pub rs_snaps: Option<Tensor>,
    /// Each band's snapshot table (`crate::store::Pools::bands`), when a lane
    /// of the fire snapshots.
    pub rs_snap_bands: Vec<Tensor>,
    /// Where the fire's capturing lanes add their scores, when a lane of it
    /// captures.
    pub capture: Option<CaptureSeat>,
}

impl FireBindings {
    /// A fire of one row a lane that stages nothing: each input `trace`
    /// reads seated at its width and element, and what a load reserves by
    /// its shape (page tables, records, clip slots) left out.
    pub(crate) fn unstaged(trace: &poem_ir::Trace) -> FireBindings {
        use crate::device::handles::NIL;
        let ints = |rows: u32| Tensor::new(NIL, rows, 1, poem_ir::Dtype::I32);
        let boxes = Tensor::new(NIL, 1, 4, poem_ir::Dtype::I32);
        let packed = crate::inputs::PackingHandles {
            group_indptr: ints(2),
            lane_indptr: ints(2),
            lane_bounds: Tensor::new(NIL, 1, 2, poem_ir::Dtype::I32),
            permutation: ints(1),
        };
        let (mut inputs, mut payloads, mut packings) = (Vec::new(), Vec::new(), Vec::new());
        let mut patches = None;
        for decl in &trace.values {
            let Def::Input(input) = &decl.def else {
                continue;
            };
            match input {
                RuntimeInput::Guest {
                    id,
                    axis,
                    width,
                    dtype,
                } => {
                    let fed = (*id, Tensor::new(NIL, 1, *width, *dtype));
                    match axis {
                        poem_ir::InputAxis::Voxel => payloads.push(fed),
                        poem_ir::InputAxis::Row | poem_ir::InputAxis::Lane => inputs.push(fed),
                    }
                }
                RuntimeInput::RowPermutation { select }
                | RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptr { select } | GeomKind::LaneIndptr { select },
                } => packings.push((poem_exec::fire::PackingKey::of(*select), packed)),
                RuntimeInput::Geometry {
                    kind: GeomKind::GroupIndptrAt { select, down },
                } => {
                    let key = poem_exec::fire::PackingKey {
                        select: *select,
                        down: Some(*down),
                    };
                    packings.push((key, packed));
                }
                RuntimeInput::Patches => {
                    if let (Some((_, width)), Ty::Tensor { dtype, .. }) =
                        (decl.ty.row_shape(), &decl.ty)
                    {
                        let width = u32::try_from(width).unwrap_or(u32::MAX);
                        patches = Some(Tensor::new(NIL, 1, width, *dtype));
                    }
                }
                _ => {}
            }
        }
        FireBindings {
            tokens: ints(1),
            positions: ints(1),
            rotations: ints(1),
            adapter_routes: Some(ints(1)),
            readout_rows: ints(1),
            readout_indptr: vec![0, 1],
            nan_flags: None,
            patches,
            patch_segments: Some(ints(2)),
            patch_routes: Some(ints(1)),
            patch_positions: Some(ints(1)),
            patch_grids: Some(ints(1)),
            patch_places: Some(ints(1)),
            run_segments: Some(ints(2)),
            mrope_positions: Some(ints(1)),
            picture_ends: Some(ints(1)),
            image_marks: Some(ints(1)),
            group_of_lane: Some(ints(1)),
            packings,
            group_masks: Vec::new(),
            inputs,
            voxels: Some(crate::inputs::VoxelHandles {
                payloads,
                grid: boxes,
                token_grid: Some(boxes),
                slots: Vec::new(),
            }),
            geometry: Vec::new(),
            window_tables: Vec::new(),
            tables: FireTables {
                request_of_token: ints(1),
                readout_positions: ints(1),
                readout_request_of_token: ints(1),
                readout_mask_enabled: ints(1),
                mask: ints(1),
                mask_enabled: ints(1),
                mask_stride: 0,
            },
            rs: None,
            rs_snaps: None,
            rs_snap_bands: Vec::new(),
            capture: None,
        }
    }
}

/// A fire's capturing lanes' rows, as its score kernels read them: each
/// fire lane's key row and page row, f32 at its GPU address (its reader
/// instance's rows, wherever they lie this fire; 0 for a lane that captures
/// nothing). A row is `keys` keys, or `pages` pages of `page_size`.
#[derive(Clone, Copy, Debug)]
pub struct CaptureSeat {
    pub keys_at: Tensor,
    pub pages_at: Tensor,
    pub keys: u32,
    pub pages: u32,
    pub page_size: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum StructSlot {
    Decode(DecodePlan),

    Prefill(PrefillPlan),

    Mla(MlaPlan),
}

/// Per value of a trace, the nodes that read it, in trace order, and per node
/// whether a cover holds it: facts of the trace alone, made once for every
/// fire that walks it.
pub struct Readers {
    of: Vec<Vec<u32>>,
    covered: Vec<bool>,
    /// Per value, the first node whose launch may land it before its own node
    /// runs (`poem_compiler::ahead`), as the arena holds its slot for it.
    ahead: Vec<Option<u32>>,
}

impl Readers {
    #[must_use]
    pub fn new(trace: &poem_ir::Trace) -> Self {
        use poem_ir::Operands as _;
        let mut readers = vec![Vec::new(); trace.values.len()];
        let mut inputs = Vec::new();
        for (at, node) in trace.nodes.iter().enumerate() {
            inputs.clear();
            node.op.inputs(&mut inputs);
            inputs.sort_unstable_by_key(|v| v.0);
            inputs.dedup();
            for input in &inputs {
                if let Some(list) = readers.get_mut(input.0 as usize) {
                    list.push(at as u32);
                }
            }
        }
        let covers = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
        let mut ahead: Vec<Option<u32>> = vec![None; trace.values.len()];
        for (value, at) in poem_compiler::ahead::lands_ahead(trace) {
            let first = &mut ahead[value.0 as usize];
            *first = Some(first.map_or(at, |held| held.min(at)));
        }
        Self {
            ahead,
            of: readers,
            covered: covers.iter().map(Option::is_some).collect(),
        }
    }

    fn of(&self, value: ValueId) -> &[u32] {
        self.of.get(value.0 as usize).map_or(&[], Vec::as_slice)
    }
}

/// The shell's shared staging for host-bridged collectives (see
/// [`Run::host_staged`]).
#[derive(Clone, Copy)]
pub(crate) struct HostStaging<'c> {
    pub device: &'c crate::device::Context,
    pub slot: &'c std::cell::RefCell<Option<crate::device::Buffer>>,
    /// The held fills' ids ([`Run::fill_staged`]), apart from the
    /// collectives': the GPU may run past a fill the host has yet to read.
    pub fills: &'c std::cell::RefCell<Option<crate::device::Buffer>>,
    /// Host-bridged collectives this walk ran.
    pub ran: &'c std::cell::Cell<u64>,
}

/// What seats a routed bank's experts by a fire's routes before its select
/// reads them, where the pool does not seat every expert of the bank: no
/// GPU read on Metal reaches a window over the serving file past memory, so
/// a layer whose experts are not all seated is filled from the file first
/// (CUDA's staged experts, on the weight cache's floor ring).
pub(crate) trait ExpertFill {
    /// The experts of routed bank `param`, where its select must have the
    /// experts its routes name seated first; `None` where every expert is
    /// seated, or no cache streams it.
    fn experts(&self, param: usize) -> Option<u32>;
    /// Seats `experts` (ascending, each once) of bank `param` and points its
    /// table at them: every earlier part of this fire has landed.
    fn fill(&self, param: usize, experts: &[i32]) -> std::result::Result<(), String>;
    /// The first of `experts` (bank `param`'s, just filled) a piece of
    /// which no slot holds: the host's record of the seats, so a select
    /// never reads past every slot.
    fn unseated(&self, param: usize, experts: &[i32]) -> Option<i32>;
    /// The address bank `param`'s table names for a piece no slot holds:
    /// a select whose routes name none finds every expert seated and need
    /// not wait on the fill.
    fn vacant(&self, param: usize) -> Option<u64>;
    /// The row count and cache of ring-filled table `param`, or `None`.
    fn rows(&self, param: usize) -> Option<(u64, ShapeId)>;
    /// Seats the blocks of table `param` the rows `ids` name, refusing by
    /// name where any is left without a slot.
    fn fill_rows(&self, param: usize, ids: &[i32]) -> std::result::Result<(), String>;
}

/// Seats `experts` of routed bank `param` through `fill` and refuses, naming
/// the expert, where any is left without a slot: a select reads a fire's
/// routed experts from slots only, never a window over the serving file.
pub(crate) fn seat_routed(
    fill: &dyn ExpertFill,
    param: usize,
    experts: &[i32],
) -> std::result::Result<(), String> {
    fill.fill(param, experts)?;
    match fill.unseated(param, experts) {
        None => Ok(()),
        Some(expert) => Err(format!(
            "the select of routed bank param {param} reads expert {expert}, which no slot holds \
             after its fill: a fire's routed experts are read from slots only, never a window \
             over the serving file"
        )),
    }
}

#[cfg(test)]
mod seat_tests {
    use super::{At, ExpertFill, LastFill, ShapeId, ValueId, seat_routed};

    /// A fill that seats every expert but `drops`.
    struct Fill {
        drops: Option<i32>,
    }

    impl ExpertFill for Fill {
        fn experts(&self, _: usize) -> Option<u32> {
            Some(8)
        }
        fn fill(&self, _: usize, _: &[i32]) -> std::result::Result<(), String> {
            Ok(())
        }
        fn unseated(&self, _: usize, experts: &[i32]) -> Option<i32> {
            experts.iter().copied().find(|e| Some(*e) == self.drops)
        }
        fn vacant(&self, _: usize) -> Option<u64> {
            None
        }
        fn rows(&self, _: usize) -> Option<(u64, ShapeId)> {
            None
        }
        fn fill_rows(&self, _: usize, _: &[i32]) -> std::result::Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn a_routed_expert_left_without_a_slot_is_refused_by_name() {
        assert!(seat_routed(&Fill { drops: None }, 7, &[1, 3, 6]).is_ok());
        let refused = seat_routed(&Fill { drops: Some(3) }, 7, &[1, 3, 6]).unwrap_err();
        assert!(
            refused.contains("param 7") && refused.contains("expert 3"),
            "{refused}"
        );
        // An expert the fire does not route to is not asked after.
        assert!(seat_routed(&Fill { drops: Some(4) }, 7, &[1, 3, 6]).is_ok());

        let last = LastFill::default();
        let place = At::new();
        let ids = ValueId(3);
        for cache in [ShapeId(7), ShapeId(8)] {
            assert!(!last.seen(&place, ids, Some(cache)));
            assert!(last.seen(&place, ids, Some(cache)));
        }
    }
}

type FillKey = (ValueId, Option<ShapeId>, u32, u32, bool);

#[derive(Default)]
struct LastFill(std::cell::Cell<Option<FillKey>>);

impl LastFill {
    fn seen(&self, place: &At, ids: ValueId, cache: Option<ShapeId>) -> bool {
        let key = (
            ids,
            cache,
            place.region.get(),
            place.run.get(),
            place.tail.get(),
        );
        self.0.replace(Some(key)) == Some(key)
    }
}

pub struct Run<'c> {
    ctx: &'c Ctx<'c>,

    handles: &'c Handles,

    values: &'c [ValueDecl],

    nodes: &'c [Node],

    weights: &'c WeightTable,

    arena: &'c SlotTable,

    caches: &'c CacheTable,

    structs: Vec<Option<StructSlot>>,
    values_wide: usize,

    fire: FireBindings,

    windows: &'c Windows,

    place: &'c At,

    copy: CopyPlan,

    scratch: &'c Scratch,

    /// The Neural Engine's share of this load, when a live encode may hand
    /// it work.
    ane: Option<&'c crate::ane::Ane>,
    /// The encode's frame is dropped: its splits hand nothing over.
    dry: bool,
    /// True when host-bridged `comm` handles `Collective::Send`/`Recv` outside
    /// the compute command buffer (pre-blit before forward, post-blit after).
    host_comm: Option<std::sync::Arc<comm::HostBridge>>,
    /// The shell's shared (host-visible) staging a host-bridged collective
    /// blits a private operand through: the device that mints it and the
    /// buffer it keeps across fires.
    host_staging: Option<HostStaging<'c>>,
    /// What seats a routed bank's experts by this fire's routes
    /// ([`ExpertFill`]); `None` where the pool seats every expert.
    expert_fill: Option<&'c dyn ExpertFill>,
    /// The last ids seated at a walk position, keyed by the cache for tables.
    /// A routed slot holds every expert bank of its layer.
    last_fill: LastFill,
    /// The tensor-parallel group this walk's collectives exchange through.
    #[cfg(target_vendor = "apple")]
    tp: Option<&'c crate::tp::TpGroup>,
    /// This shard's rank in its tensor-parallel group (0 alone): where its
    /// band of a vocab-split table starts.
    tp_rank: u32,

    /// The chip profile and model facts this load's kernels run under.
    tuning: &'c crate::kernels_metal::Tuning,

    /// A routed MLP whose rows stay sorted from gate-up to the fold.
    chain: std::cell::Cell<Option<Chain>>,

    /// A routed MLP on the register expert tiles, from gate-up to the fold
    /// (or to the gated add, where its shared expert rides along).
    tiles: std::cell::Cell<Option<Tiled>>,

    /// Per value, the nodes that read it.
    readers: &'c Readers,

    /// Per value: a selection's packing table, or made of them alone
    /// ([`poem_ir::packing_rowed`]); a window leaves these whole.
    packing_rowed: &'c [bool],

    /// The register tile's input table the precast room holds, if one does.
    table: std::cell::Cell<Option<Laid>>,

    /// The outputs a segment launch landed ahead of the nodes that write them.
    landed: std::cell::Cell<Option<Landed>>,

    /// A room a kernel's callback asked for and that did not mint
    /// ([`Run::precast_for`], [`Run::partials_for`]): the callback answers an
    /// `Option`, so the fault waits here and refuses the node once the kernel
    /// returns ([`Run::settled`]).
    deferred: std::cell::Cell<Option<crate::kernels_metal::Error>>,

    /// The compiled regions the walk's place indexes, when the encode names
    /// them: a segment launch takes only nodes of the region it runs in.
    regions: Option<&'c [poem_compiler::Region]>,

    /// Routed fills the GPU holds at an await for, oldest first
    /// ([`Run::drain_fills`]).
    pending_fills: std::cell::RefCell<std::collections::VecDeque<PendingFill>>,
}

/// A ring-filled read's fill whose ids the GPU publishes past a fence and
/// whose atoms it awaits: this walk's thread seats them once the fence is
/// reached and lands the await, the walk encoding on meanwhile.
pub(crate) struct PendingFill {
    /// The fence word and the value the routes' fence publishes to it.
    pub fence: (std::ptr::NonNull<u32>, u32),
    /// The landed word and the value the await spins for.
    pub landed: (std::ptr::NonNull<u32>, u32),
    /// The ids' staging and its byte length.
    pub routes: (crate::device::host_service::HostPtr, usize),
    /// Where the ids' staging ends: the next held fill's starts there.
    pub staged_end: u64,
    /// The ring-filled param the ids read.
    pub param: usize,
    /// What the ids name of it.
    pub held: Held,
    /// Whether the buffer the fence was encoded in faulted (it runs no
    /// further, so its await need not land).
    pub ended: Box<dyn Fn() -> bool + Send>,
    /// What the reads of the fill's slots wait on, at the head of the
    /// buffer after its await: released once the fill's host writes are
    /// done, with its landing.
    pub release: Option<crate::device::ctx::HostRelease>,
}

/// What a held fill's ids name of its param.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Held {
    /// A routed bank's experts: the routes of its select.
    Routed,
    /// A table's rows: ids of its gather, read past its band's `first` row.
    Rows { first: i32, cache: ShapeId },
}

/// The values a segment launch landed at `rows` of region `region` ahead of
/// the nodes that write them (a later matmul's output, a split's left half):
/// each of those nodes, reached at the same place, has nothing left to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Landed {
    ys: [Option<ValueId>; 3],
    region: u32,
    rows: Rows,
}

/// A register-tile input table standing in the precast room: `act`'s rows as
/// the tile's lanes take them, laid over the window `rows` names, with
/// `counters` arrival counters zeroed. Another matmul of `act` over the same
/// window reads it rather than laying it again, in this region or a later one
/// (a layer's MoE norm and its shared expert sit in different regions);
/// anything else that takes a scratch room the precast room overlaps knocks
/// it down, and `act` is written once, so it cannot change under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Laid {
    act: ValueId,
    rows: Rows,
    contraction: u32,
    counters: u32,
}

/// The rows of a value a walk's place reads: its window's spans (rows,
/// patches, voxels), pass and tail; or, where the window is gathered into the
/// copy room or cut into passes the encoder may skip, the region, run and
/// tail themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rows {
    Span([poem_exec::fire::MaskSpan; 3], bool),
    Region(u32, u32, bool),
}

/// Where a routed MLP that keeps its rows sorted, as Splash's does, has got
/// to: its gate-up left its rows in the routed stack's output, the swiglu
/// moved them to its input, the down left its rows in the output for the
/// fold. Each step runs only on the values the chain named when it began.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Chain {
    step: ChainStep,
    routes: ValueId,
    packed: ValueId,
    hidden: ValueId,
    routed: ValueId,
    padded: u32,
    /// The row tile the down's MPP kernel reads its input sums at, when it takes it.
    sums_tile: Option<u32>,
    /// The activation landed the down's input sums at `sums_tile`.
    sums: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainStep {
    GateUp,
    Swiglu,
    Down,
}

/// Where a routed MLP on the register expert tiles has got to: its gate-up
/// grouped the routes into expert tiles and landed its SwiGLU as the down's
/// input tables (the swiglu node then runs nothing), the down left each tile's
/// rows in the register rooms for the fold. Where the shared expert rides
/// along as tile 0, the fold, the shared expert and its gate's matmul run
/// nothing, and the gated add lands the whole sum from the rooms.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tiled {
    step: TiledStep,
    routes: ValueId,
    packed: ValueId,
    hidden: ValueId,
    routed: ValueId,
    /// The tiles a fire of these tokens may fill.
    tiles: u32,
    shared: Option<SharedTile>,
    /// The region and run the gate-up ran in.
    region: (u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TiledStep {
    GateUp,
    Swiglu,
    Down,
    /// The fold, the shared expert and its gate, in walk order, ran nothing.
    Folded,
    Shared,
    Gated,
}

/// The shared expert riding along as tile 0: its fused MLP's banks and
/// output, its gate's bank and output, and the gated add's output, which the
/// tiles' combine lands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedTile {
    gate_up: crate::kernels_metal::Bank,
    down: crate::kernels_metal::Bank,
    y: ValueId,
    gate: ValueId,
    gate_bank: crate::kernels_metal::Bank,
    out: ValueId,
}

/// What the fold of a register chain's rows does.
pub(crate) enum TiledFold {
    /// The gated add lands the sum: the fold runs nothing.
    Deferred,
    /// The sorted fold of the tiles' rows, the route-to-row map and the fan-out.
    Sorted(Tensor, Tensor, u32),
}

/// A walk that failed past a held fill (an error between its hold and the
/// frame's drain) lands it all the same, unseated: the fire is refused, and
/// the GPU must not be left spinning on an await only this walk lands. As
/// the drain does, each lands once the GPU reached its fence, past every
/// earlier await, so no await of a frame still in flight passes early.
impl Drop for Run<'_> {
    fn drop(&mut self) {
        if self.pending_fills.get_mut().is_empty() {
            return;
        }
        // A fence still in the open buffer reaches the GPU only once it is
        // committed.
        let _ = self.ctx().commit_ahead();
        let _ = self.land_fills(true, false);
    }
}

impl<'c> Run<'c> {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &'c Ctx<'c>,
        handles: &'c Handles,
        values: &'c [ValueDecl],
        nodes: &'c [Node],
        readers: &'c Readers,
        weights: &'c WeightTable,
        arena: &'c SlotTable,
        caches: &'c CacheTable,
        fire: FireBindings,
        windows: &'c Windows,
        place: &'c At,
        scratch: &'c Scratch,
        tuning: &'c crate::kernels_metal::Tuning,
    ) -> Self {
        Self {
            ctx,
            handles,
            values,
            nodes,
            weights,
            arena,
            caches,
            structs: vec![None; values.len() * windows.max_runs() as usize],
            values_wide: values.len(),
            fire,
            windows,
            place,
            copy: CopyPlan::default(),
            scratch,
            ane: None,
            dry: false,
            host_comm: None,
            host_staging: None,
            expert_fill: None,
            last_fill: LastFill::default(),
            #[cfg(target_vendor = "apple")]
            tp: None,
            tp_rank: 0,
            tuning,
            chain: std::cell::Cell::new(None),
            tiles: std::cell::Cell::new(None),
            readers,
            packing_rowed: &[],
            table: std::cell::Cell::new(None),
            landed: std::cell::Cell::new(None),
            deferred: std::cell::Cell::new(None),
            regions: None,
            pending_fills: std::cell::RefCell::new(std::collections::VecDeque::new()),
        }
    }

    /// Whether this walk encodes a dry frame (load-time pipeline warmup).
    #[must_use]
    pub(crate) fn is_dry(&self) -> bool {
        self.dry
    }

    /// Attaches the host-bridged `comm` handle servicing collectives around this walk.
    #[must_use]
    pub(crate) fn with_host_comm(mut self, hc: Option<std::sync::Arc<comm::HostBridge>>) -> Self {
        self.host_comm = hc;
        self
    }

    /// Attaches the tensor-parallel group this walk's collectives exchange
    /// through (a live walk's; a dry one's builds their kernels only).
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub(crate) fn with_tp(mut self, tp: Option<&'c crate::tp::TpGroup>) -> Self {
        self.tp = tp;
        self
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn tp(&self) -> Option<&'c crate::tp::TpGroup> {
        self.tp
    }

    /// This shard's tensor-parallel rank (see `tp_rank`).
    #[must_use]
    pub(crate) fn with_tp_rank(mut self, rank: u32) -> Self {
        self.tp_rank = rank;
        self
    }

    pub(crate) fn tp_rank(&self) -> u32 {
        self.tp_rank
    }

    /// Attaches the shell's shared staging for host-bridged collectives.
    #[must_use]
    pub(crate) fn with_host_staging(mut self, staging: Option<HostStaging<'c>>) -> Self {
        self.host_staging = staging;
        self
    }

    /// Attaches what seats a routed bank's experts by this fire's routes
    /// before its select reads them ([`ExpertFill`]).
    #[must_use]
    pub(crate) fn with_expert_fill(mut self, fill: Option<&'c dyn ExpertFill>) -> Self {
        self.expert_fill = fill;
        self
    }

    pub(crate) fn expert_fill(&self) -> Option<&'c dyn ExpertFill> {
        self.expert_fill
    }

    /// Marks `ids` seated here, answering whether they already were.
    pub(crate) fn seat_once(&self, ids: ValueId, cache: Option<ShapeId>) -> bool {
        self.last_fill.seen(self.place, ids, cache)
    }

    /// A shared (host-visible) buffer of at least `bytes`, bound: the handle
    /// a host-bridged collective stages a private operand through.
    pub(crate) fn host_staged(&self, bytes: u64) -> Ran<u32> {
        let staging = self.host_staging.as_ref().ok_or_else(|| {
            run_fault(
                "a host-bridged collective's operand is private and this walk has no shared \
                 staging"
                    .to_string(),
            )
        })?;
        if staging
            .slot
            .borrow()
            .as_ref()
            .is_some_and(|buf| buf.bytes() < bytes)
        {
            // A host collective's job may still read the staging it grows
            // out of (`host_staged_regions`): the queue drains first.
            self.drain_fills(true)?;
            self.ctx().sync_for_host().map_err(|e| {
                run_fault(format!(
                    "draining before host collective staging grows: {e}"
                ))
            })?;
        }
        let mut slot = staging.slot.borrow_mut();
        if slot.as_ref().is_none_or(|buf| buf.bytes() < bytes) {
            *slot = Some(
                crate::device::Buffer::zeroed(staging.device, bytes.max(64))
                    .map_err(|fault| run_fault(format!("host collective staging: {fault}")))?,
            );
        }
        let buf = slot.as_ref().expect("staging seated above");
        // Handle rows are minted a fire at a time: bound for this one.
        self.handles
            .bind(buf, 0, buf.bytes())
            .map_err(|fault| run_fault(format!("host collective staging: {fault}")))
    }

    /// Regions of the shell's shared staging of at least each of `sizes`
    /// bytes, bound, with their host addresses: a host-bridged collective's
    /// operand, result and the result's coherent copy. Every collective's
    /// regions start at the same place: the GPU runs one's landing before
    /// the next one's staging, and the service runs them in that order.
    /// Staging that must grow is replaced only once the queue has drained
    /// (no job or frame in flight reads the old one).
    pub(crate) fn host_staged_regions(
        &self,
        sizes: &[u64],
    ) -> Ran<Vec<(u32, crate::device::host_service::HostPtr)>> {
        const ALIGN: u64 = 256;
        let staging = self.host_staging.as_ref().ok_or_else(|| {
            run_fault("a host-bridged collective has no shared staging".to_string())
        })?;
        let at: Vec<u64> = sizes
            .iter()
            .scan(0u64, |end, &len| {
                let start = *end;
                *end = start + len.div_ceil(ALIGN).max(1) * ALIGN;
                Some(start)
            })
            .collect();
        let total = at.last().copied().unwrap_or(0)
            + sizes.last().copied().unwrap_or(0).div_ceil(ALIGN).max(1) * ALIGN;
        if staging
            .slot
            .borrow()
            .as_ref()
            .is_none_or(|buf| buf.bytes() < total)
        {
            if staging.slot.borrow().is_some() {
                self.drain_fills(true)?;
                self.ctx().sync_for_host().map_err(|e| {
                    run_fault(format!(
                        "draining before host collective staging grows: {e}"
                    ))
                })?;
            }
            *staging.slot.borrow_mut() = Some(
                crate::device::Buffer::zeroed(staging.device, total.max(1 << 20))
                    .map_err(|fault| run_fault(format!("host collective staging: {fault}")))?,
            );
        }
        let slot = staging.slot.borrow();
        let buf = slot.as_ref().expect("staging seated above");
        at.iter()
            .zip(sizes)
            .map(|(&start, &len)| {
                let len = len.div_ceil(ALIGN).max(1) * ALIGN;
                let handle = self
                    .handles
                    .bind(buf, start, len)
                    .map_err(|fault| run_fault(format!("host collective staging: {fault}")))?;
                let host = buf
                    .host_span(start, len)
                    .map_err(|fault| run_fault(format!("host collective staging: {fault}")))?;
                Ok((handle, crate::device::host_service::HostPtr(host)))
            })
            .collect()
    }

    /// A held fill's own staging of `bytes` for its ids, bound, with its host
    /// address and its end, past every fill still held: an await whose atoms
    /// are all seated does not wait for its landing, so the GPU may stage the
    /// next fill's ids before the host has read this one's.
    pub(crate) fn fill_staged(
        &self,
        bytes: u64,
    ) -> Ran<(u32, crate::device::host_service::HostPtr, u64)> {
        const ALIGN: u64 = 256;
        let staging = self
            .host_staging
            .as_ref()
            .ok_or_else(|| run_fault("a held fill has no shared staging".to_string()))?;
        let fault = |e: crate::error::Fault| run_fault(format!("held fill staging: {e}"));
        let len = bytes.div_ceil(ALIGN).max(1) * ALIGN;
        let held = self.pending_fills.borrow().back().map(|f| f.staged_end);
        let room = staging.fills.borrow().as_ref().map_or(0, |b| b.bytes());
        let mut start = held.unwrap_or(0);
        if start + len > room {
            self.drain_fills(true)?;
            start = 0;
        }
        if len > room {
            // The staging it grows out of may still be written.
            if room > 0 {
                self.ctx().sync_for_host()?;
            }
            *staging.fills.borrow_mut() = Some(
                crate::device::Buffer::zeroed(staging.device, len.max(1 << 20)).map_err(fault)?,
            );
        }
        let slot = staging.fills.borrow();
        let buf = slot.as_ref().expect("staging seated above");
        let handle = self.handles.bind(buf, start, len).map_err(fault)?;
        let host = buf.host_span(start, len).map_err(fault)?;
        Ok((
            handle,
            crate::device::host_service::HostPtr(host),
            start + len,
        ))
    }

    /// Whether a routed fill may be held on the GPU ([`PendingFill`]): the
    /// walk stages host reads. Its await shares the landed word with the
    /// walk's host-bridged collectives, and stays in order with them: each
    /// lands only once the GPU reaches its fence, which it reaches only
    /// past every earlier await.
    pub(crate) fn fills_ahead(&self) -> bool {
        !self.dry && self.holds_fills()
    }

    /// [`Run::fills_ahead`] of the live walks a dry one builds for.
    pub(crate) fn holds_fills(&self) -> bool {
        self.host_staging.is_some()
    }

    /// Holds `fill` for [`Run::drain_fills`].
    pub(crate) fn hold_fill(&self, fill: PendingFill) {
        self.pending_fills.borrow_mut().push_back(fill);
    }

    /// Seats the experts of every held fill whose fence the GPU has reached,
    /// in order, landing each one's await; with `wait`, every held fill,
    /// waiting on each fence. A fill that fails lands all the same (the GPU
    /// is never left spinning) and refuses the fire.
    pub(crate) fn drain_fills(&self, wait: bool) -> Ran<()> {
        self.land_fills(wait, true)
    }

    /// [`Run::drain_fills`], seating each fill's experts with `seat`.
    #[allow(unsafe_code)]
    fn land_fills(&self, wait: bool, seat: bool) -> Ran<()> {
        let mut fault = None;
        #[cfg(feature = "fault-injection")]
        if crate::device::late_fills(wait) {
            return Ok(());
        }
        loop {
            let Some(front) = self.pending_fills.borrow_mut().pop_front() else {
                break;
            };
            let reached = || {
                // SAFETY: the context's live fence word, written by the GPU
                // only through a system-coherent store.
                let seen = unsafe { std::ptr::read_volatile(front.fence.0.as_ptr()) };
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                seen.wrapping_sub(front.fence.1) as i32 >= 0
            };
            if !reached() {
                if !wait {
                    self.pending_fills.borrow_mut().push_front(front);
                    break;
                }
                let since = std::time::Instant::now();
                let mut spins = 0u32;
                while !reached() && !(front.ended)() {
                    spins += 1;
                    if since.elapsed() < std::time::Duration::from_micros(200) {
                        std::hint::spin_loop();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(
                            if spins.is_multiple_of(64) { 200 } else { 20 },
                        ));
                    }
                }
            }
            if seat && fault.is_none() && reached() {
                fault = self.seat_held(&front).err();
            }
            if let Some(release) = &front.release {
                release.release();
            }
            crate::device::host_service::land_word(front.landed.0, front.landed.1);
        }
        fault.map_or(Ok(()), Err)
    }

    #[allow(unsafe_code)]
    fn seat_held(&self, held: &PendingFill) -> Ran<()> {
        let op = match held.held {
            Held::Routed => "linear.indexed_matmul",
            Held::Rows { .. } => "gather.embed",
        };
        let fault = |detail: String| crate::kernels_metal::Error::Backend { op, detail };
        let fill = self
            .expert_fill
            .ok_or_else(|| fault("a held fill with no expert fill".to_string()))?;
        // SAFETY: the ids' staging, written by the GPU before its fence and
        // not again while this fill is held (`Run::fill_staged`).
        let bytes = unsafe { std::slice::from_raw_parts(held.routes.0.0.as_ptr(), held.routes.1) };
        let picked: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect();
        if let Held::Rows { first, .. } = held.held {
            let picked: Vec<i32> = picked.iter().map(|id| id.saturating_sub(first)).collect();
            return fill.fill_rows(held.param, &picked).map_err(fault);
        }
        let experts = fill
            .experts(held.param)
            .ok_or_else(|| fault(format!("param {} streams no routed bank", held.param)))?;
        let named = engine::chunk::routed_experts(&picked, experts);
        if named.is_empty() {
            return Ok(());
        }
        seat_routed(fill, held.param, &named).map_err(fault)
    }

    /// The device whose fence word a host read waits on, where this walk
    /// stages host collectives.
    pub(crate) fn host_staging_device(&self) -> Option<&'c crate::device::Context> {
        self.host_staging.as_ref().map(|staging| staging.device)
    }

    /// One more host-bridged collective run by this walk (a host round trip).
    pub(crate) fn note_host_bridged(&self) {
        if let Some(staging) = self.host_staging.as_ref() {
            staging.ran.set(staging.ran.get() + 1);
        }
    }

    /// Whether host-bridged `comm` services collectives around this walk.
    #[must_use]
    pub(crate) fn host_comm_active(&self) -> bool {
        self.host_comm.is_some()
    }

    /// The attached host-bridged `comm` handle, shared, for an exchange run
    /// off this thread.
    #[must_use]
    pub(crate) fn host_comm_shared(&self) -> Option<std::sync::Arc<comm::HostBridge>> {
        self.host_comm.clone()
    }

    /// Returns the attached host-bridged `comm` handle, if any.
    #[must_use]
    pub(crate) fn host_comm(&self) -> Option<&comm::HostBridge> {
        self.host_comm.as_deref()
    }

    /// The single node that reads `value`, if exactly one does.
    pub(crate) fn sole_reader(&self, value: ValueId) -> Option<&'c Node> {
        match self.readers_of(value) {
            &[only] => self.nodes.get(only as usize),
            _ => None,
        }
    }

    /// The nodes that read `value`, in trace order.
    pub(crate) fn readers_of(&self, value: ValueId) -> &'c [u32] {
        self.readers.of(value)
    }

    /// Whether a cover holds node `at`: one launch may then run it with its
    /// neighbours, reading what it reads and landing what the last of them
    /// lands, so nothing may be landed in its place.
    pub(crate) fn covered(&self, at: u32) -> bool {
        (self.readers.covered.get(at as usize)).is_some_and(|&covered| covered)
    }

    /// Whether the launch at node `at` may land each of `values` before its
    /// own node runs: the arena keeps their slots theirs from there on.
    pub(crate) fn lands_ahead(&self, at: u32, values: &[ValueId]) -> bool {
        values.iter().all(|value| {
            let first = self.readers.ahead.get(value.0 as usize).copied().flatten();
            first.is_some_and(|first| first <= at)
        })
    }

    /// When a projection of `value` may run on the register tile (a 4-bit,
    /// 64-group bank over at most eight rows, a whole number of the tile's
    /// 64 columns), the arrival counters the widest split one takes: the
    /// producer of `value` then lays the tile's input table with that many
    /// zeroed, and the projections read it. A fused MLP's gate-up is one.
    pub(crate) fn register_readers(&self, value: ValueId) -> Option<u32> {
        use poem_ir::{Linear, Operation};
        self.readers_of(value)
            .iter()
            .filter_map(|&at| match &self.nodes.get(at as usize)?.op {
                Operation::Linear(
                    Linear::Matmul {
                        act,
                        w,
                        y,
                        quant: None,
                        logits: false,
                        ..
                    }
                    | Linear::Matmul {
                        act,
                        w,
                        y,
                        quant: None,
                        logits: true,
                        ..
                    },
                ) if *act == value => {
                    self.register_counters(value, *w, self.tensor(*y).ok()?.width)
                }
                _ => None,
            })
            .reduce(|a, b| a + b)
    }

    /// The per-head norm the trace places right after the one of `x` into `y`,
    /// in the region the walk is in, over the same head width and epsilon and
    /// bf16 rows of its own (a layer's key heads after its query heads): its
    /// input, weight and output, when its rows stand apart from the first's,
    /// so one launch lands both.
    pub(crate) fn norm_pair(
        &self,
        x: ValueId,
        y: ValueId,
        head_dim: u32,
        eps: f32,
    ) -> Option<(ValueId, ValueId, ValueId)> {
        let (nodes, _) = self.region_nodes()?;
        let bf16 = |w: ValueId| {
            self.tensor(w)
                .is_ok_and(|t| t.dtype == poem_ir::Dtype::Bf16)
        };
        let (at, len1) = self.readers_of(x).iter().copied().find_map(|at| {
            let (len, m) = poem_ir::decode_rmsnorm_ops_prefix(self.nodes.get(at as usize..)?)?;
            (m.x == x
                && m.y == y
                && matches!(m.weight, NormWeight::PlusOne(w) if bf16(w))
                && matches!(m.axis, NormAxis::Head(_)))
            .then_some((at, len))
        })?;
        let at2 = at + len1 as u32;
        let (
            _,
            poem_ir::RmsnormMatch {
                x: x2,
                weight: NormWeight::PlusOne(w2),
                axis: NormAxis::Head(d2),
                eps: e2,
                y: y2,
            },
        ) = poem_ir::decode_rmsnorm_ops_prefix(self.nodes.get(at2 as usize..)?)?
        else {
            return None;
        };
        if !nodes.contains(&at)
            || !nodes.contains(&at2)
            || !self.lands_ahead(at, &[y2])
            || d2 != head_dim
            || e2 != eps
            || x2 == y
            || !bf16(w2)
        {
            return None;
        }
        let span = |v: ValueId| {
            let t = self.tensor(v).ok()?;
            (t.dtype == poem_ir::Dtype::Bf16)
                .then(|| self.address(t.buf))
                .flatten()
                .map(|(slab, at)| (slab, at, at + u64::from(t.rows) * u64::from(t.width) * 2))
        };
        let spans = [span(x)?, span(y)?, span(x2)?, span(y2)?];
        let apart = |a: (u64, u64, u64), b: (u64, u64, u64)| a.0 != b.0 || a.2 <= b.1 || b.2 <= a.1;
        // The second's rows land apart from everything the first reads and writes, and the
        // first's apart from what the second reads.
        (apart(spans[3], spans[0]) && apart(spans[3], spans[1]) && apart(spans[1], spans[2]))
            .then_some((x2, w2, y2))
    }

    /// The merge of the arms `value` is one of, when the merge's rows here are
    /// the very bytes `value` lands in: the merge's readers then read what the
    /// arm writes, in place.
    pub(crate) fn merged_into(&self, value: ValueId) -> Option<ValueId> {
        let at = self.values.iter().position(|decl| {
            matches!(&decl.def, poem_ir::Def::Merge(arms) if arms.iter().any(|(v, _)| *v == value))
        })?;
        let merged = ValueId(u32::try_from(at).ok()?);
        let (arm, whole) = (self.tensor(value).ok()?, self.tensor(merged).ok()?);
        (arm.rows == whole.rows
            && arm.width == whole.width
            && arm.dtype == whole.dtype
            && self.address(arm.buf) == self.address(whole.buf))
        .then_some(merged)
    }

    /// When the projection of `act` by bank `w` into `columns` columns runs on
    /// the register tile, the arrival counters its split takes.
    pub(crate) fn register_counters(&self, act: ValueId, w: ValueId, columns: u32) -> Option<u32> {
        let x = self.tensor(act).ok()?;
        if !self.tuning.qmm_register()
            || x.dtype != poem_ir::Dtype::Bf16
            || x.rows == 0
            || x.rows > 8
            || !x.width.is_multiple_of(256)
            || !columns.is_multiple_of(64)
        {
            return None;
        }
        let bank = self.banked(w).ok().flatten()?;
        if bank.bits != 4 || bank.group != 64 || bank.biases.is_none() {
            return None;
        }
        // Only where the profile runs the register tile first (not one row's
        // decode, which runs the qmv): a table nothing reads is work for none.
        let at = self
            .tuning
            .qmm_at(x.rows, columns, x.width, bank.bits, bank.group);
        if self.tuning.qmm(&at).first() != Some(&crate::kernels_metal::tuning::Qmm::Register) {
            return None;
        }
        let (cols, k) = (i32::try_from(columns).ok()?, i32::try_from(x.width).ok()?);
        let split =
            crate::kernels_metal::linear::qmm::sg::register_split(cols, k, self.tuning.cores());
        Some(if split > 1 { columns / 64 } else { 0 })
    }

    pub(crate) fn chain_clear(&self) {
        self.chain.set(None);
    }

    /// How a batched routed matmul of `x` over `routes` into `y` stands in a
    /// sorted chain: a gate-up whose output only a gated activation reads, whose output
    /// only a down over the same routes reads, whose output only a fold
    /// reads, starts one; that down continues it. Anything else runs as it
    /// always has.
    pub(crate) fn chain_select(
        &self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Ran<crate::kernels_metal::linear::moe::Sorted> {
        use crate::kernels_metal::linear::moe::Sorted;
        use poem_ir::{Linear, Operation};
        if let Some(chain) = self.chain.get()
            && chain.step == ChainStep::Swiglu
            && chain.hidden == x
            && chain.routes == routes
            && chain.routed == y
        {
            self.chain.set(Some(Chain {
                step: ChainStep::Down,
                ..chain
            }));
            return Ok(Sorted {
                input: true,
                output: true,
                sums: chain.sums,
            });
        }
        self.chain.set(None);
        let &[glu_at] = self.readers_of(y) else {
            return Ok(Sorted::default());
        };
        let (packed, hidden) =
            match poem_ir::decode_glu_prefix(&self.nodes[glu_at as usize..], self.values) {
                Some((
                    _,
                    poem_ir::GluMatch {
                        packed: Some(packed),
                        y: hidden,
                        gate: None,
                        weights: None,
                        limit: None,
                        act: poem_ir::GluAct::Swiglu | poem_ir::GluAct::GegluTanh,
                        ..
                    }
                    | poem_ir::GluMatch {
                        packed: Some(packed),
                        y: hidden,
                        gate: None,
                        weights: None,
                        limit: Some(_),
                        act: poem_ir::GluAct::SwigluAlpha { .. },
                        ..
                    }
                    | poem_ir::GluMatch {
                        packed: Some(packed),
                        y: hidden,
                        gate: None,
                        weights: None,
                        limit: None,
                        act: poem_ir::GluAct::Situ { .. },
                        ..
                    },
                )) => (packed, hidden),
                _ => return Ok(Sorted::default()),
            };
        let Some(Operation::Linear(Linear::IndexedMatmul {
            x: down_x,
            bank: down_bank,
            routes: down_routes,
            y: routed,
            bias: None,
            quantized: true,
            quant: None,
            ..
        })) = self.sole_reader(hidden).map(|n| &n.op)
        else {
            return Ok(Sorted::default());
        };
        let Some(Operation::Linear(Linear::WeightedSum {
            routed: folded,
            weights: Some(_),
            shared: None,
            ..
        })) = self.sole_reader(*routed).map(|n| &n.op)
        else {
            return Ok(Sorted::default());
        };
        if packed != y || *down_x != hidden || *down_routes != routes || folded != routed {
            return Ok(Sorted::default());
        }
        let stack = |x: ValueId, bank: ValueId, y: ValueId| -> Ran<Option<(u32, u32)>> {
            Ok(crate::kernels_metal::linear::moe::sorted_stack(
                self.tensor(x)?,
                self.planes(bank)?,
                self.tensor(y)?,
                self.experts(routes),
                self.tuning,
            ))
        };
        // The down reads the gate-up's sorted rows, so both passes sort alike.
        let Some((padded, tile)) = stack(x, bank, y)? else {
            return Ok(Sorted::default());
        };
        if stack(hidden, *down_bank, *routed)? != Some((padded, tile)) {
            return Ok(Sorted::default());
        }
        let sums_tile = match self.routed_scratch()? {
            Some(scratch) => crate::kernels_metal::linear::moe::mpp_sums_tile(
                self.tensor(hidden)?,
                self.planes(*down_bank)?,
                self.tensor(*routed)?,
                self.experts(routes),
                scratch.sums,
                self.tuning,
            ),
            None => None,
        };
        self.chain.set(Some(Chain {
            step: ChainStep::GateUp,
            routes,
            packed: y,
            hidden,
            routed: *routed,
            padded,
            sums_tile,
            sums: false,
        }));
        Ok(Sorted {
            input: false,
            output: true,
            sums: false,
        })
    }

    /// Whether the activation of `packed` into `hidden` is a routed chain's
    /// step, which only [`Run::chain_swiglu`] or [`Run::tiles_swiglu`] runs: a
    /// sorted chain's gate-up left `packed` unwritten (its rows lie sorted in
    /// the routed scratch), a register chain's gate-up landed `hidden` already.
    pub(crate) fn glu_in_chain(&self, packed: ValueId, hidden: ValueId) -> bool {
        self.chain.get().is_some_and(|chain| {
            chain.step == ChainStep::GateUp && chain.packed == packed && chain.hidden == hidden
        }) || self.tiles.get().is_some_and(|tiled| {
            tiled.step == TiledStep::GateUp && tiled.packed == packed && tiled.hidden == hidden
        })
    }

    /// The sorted gate-up rows, where their swiglu lands and which rows are
    /// padding, when `packed` is the chain's gate-up output.
    pub(crate) fn chain_swiglu(
        &self,
        packed: ValueId,
        hidden: ValueId,
    ) -> Ran<Option<(Tensor, Tensor, Tensor)>> {
        let Some(chain) = self.chain.get() else {
            return Ok(None);
        };
        if chain.step != ChainStep::GateUp || chain.packed != packed || chain.hidden != hidden {
            self.chain.set(None);
            return Ok(None);
        }
        let Some(scratch) = self.routed_scratch()? else {
            return Ok(None);
        };
        let (up, inter) = (self.tensor(packed)?.width, self.tensor(hidden)?.width);
        self.chain.set(Some(Chain {
            step: ChainStep::Swiglu,
            ..chain
        }));
        Ok(Some((
            Tensor::new(scratch.y.buf, chain.padded, up, poem_ir::Dtype::Bf16),
            Tensor::new(scratch.x.buf, chain.padded, inter, poem_ir::Dtype::Bf16),
            scratch.perm,
        )))
    }

    /// Where the chain's activation lands the down's input sums and at which
    /// row tile, when the down's MPP kernel reads them; the down then skips its
    /// sums pass. Only an activation that writes them asks.
    pub(crate) fn chain_sums(&self) -> Ran<Option<(Tensor, u32)>> {
        let Some(chain) = self.chain.get() else {
            return Ok(None);
        };
        let (ChainStep::Swiglu, Some(tile)) = (chain.step, chain.sums_tile) else {
            return Ok(None);
        };
        let Some(scratch) = self.routed_scratch()? else {
            return Ok(None);
        };
        self.chain.set(Some(Chain {
            sums: true,
            ..chain
        }));
        Ok(Some((scratch.sums, tile)))
    }

    /// The sorted down rows, the route-to-row map and the fan-out, when
    /// `routed` is the chain's down output; the chain ends here.
    pub(crate) fn chain_combine(&self, routed: ValueId) -> Ran<Option<(Tensor, Tensor, u32)>> {
        let Some(chain) = self.chain.take() else {
            return Ok(None);
        };
        if chain.step != ChainStep::Down || chain.routed != routed {
            return Ok(None);
        }
        let Some(scratch) = self.routed_scratch()? else {
            return Ok(None);
        };
        let routes = self.tensor(chain.routes)?;
        let width = self.tensor(routed)?.width;
        Ok(Some((
            Tensor::new(scratch.y.buf, chain.padded, width, poem_ir::Dtype::Bf16),
            scratch.inv,
            routes.width,
        )))
    }

    /// The register expert tiles' rooms, which overlap the precast room.
    pub(crate) fn register_rooms(
        &self,
    ) -> Ran<Option<crate::kernels_metal::linear::moe::RegisterRooms>> {
        self.table.set(None);
        self.scratch
            .register(self.handles)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the register expert rooms this load reserved do not mint: {fault}"
                ))
            })
    }

    /// Whether the routed gate-up of `x` by `bank` over `routes` into `y`
    /// starts a routed MLP on the register expert tiles: 2 to 8 tokens (the
    /// rows of one tile an expert), a gate-up whose output only a SwiGLU
    /// reads, whose output only a down over the same routes reads, whose
    /// output only a fold reads, each bank one the tile takes. Where the fold,
    /// the shared expert of `x` (a fused MLP), its gate's matmul and their
    /// gated add follow in turn in this region, that expert rides along. The
    /// chain then runs at each of its nodes; the gate-up's runs here.
    pub(crate) fn tiles_start(
        &self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<bool, crate::kernels_metal::Error> {
        use crate::kernels_metal::linear::moe;
        use poem_ir::{Linear, Operation};
        self.tiles.set(None);
        if !self.tuning.moe_register() {
            return Ok(false);
        }
        let (xt, rt) = (self.tensor(x)?, self.tensor(routes)?);
        if rt.rows < 2
            || rt.rows > moe::REGISTER_TOKENS
            || rt.width > moe::REGISTER_FAN_OUT
            || xt.rows != rt.rows
            || self.windows.runs(self.place.region.get()) > 1
        {
            return Ok(false);
        }
        let &[glu_at] = self.readers_of(y) else {
            return Ok(false);
        };
        let Some((
            _,
            poem_ir::GluMatch {
                packed: Some(packed),
                intermediate,
                y: hidden,
                gate: None,
                weights: None,
                limit: None,
                act: poem_ir::GluAct::Swiglu,
                ..
            },
        )) = poem_ir::decode_glu_prefix(&self.nodes[glu_at as usize..], self.values)
        else {
            return Ok(false);
        };
        let Some(Operation::Linear(Linear::IndexedMatmul {
            x: down_x,
            bank: down_bank,
            routes: down_routes,
            y: routed,
            bias: None,
            quantized: true,
            quant: None,
            ..
        })) = self.sole_reader(hidden).map(|n| &n.op)
        else {
            return Ok(false);
        };
        let &[fold_at] = self.readers_of(*routed) else {
            return Ok(false);
        };
        let Some(fold) = self.nodes.get(fold_at as usize) else {
            return Ok(false);
        };
        let Operation::Linear(Linear::WeightedSum {
            routed: summed,
            weights: Some(weights),
            y: folded,
            shared: None,
        }) = &fold.op
        else {
            return Ok(false);
        };
        if packed != y || *down_x != hidden || *down_routes != routes || summed != routed {
            return Ok(false);
        }
        let inter = intermediate;
        let (gate_up, down) = (self.planes(bank)?, self.planes(*down_bank)?);
        let columns = self.tensor(*routed)?.width;
        if self.tensor(y)?.width != 2 * inter
            || !moe::register_cuts(inter, columns, moe::REGISTER_CUT)
            || !moe::register_bank(gate_up, xt.width, 2 * inter)
            || !moe::register_bank(down, inter, columns)
        {
            return Ok(false);
        }
        let experts = self.experts(routes);
        if experts == 0 || experts > moe::REGISTER_EXPERTS {
            return Ok(false);
        }
        // The grouping weighs the shared expert's gate beside the fold's
        // weights, here: a fold whose weights are not yet made runs apart.
        let shared = (self.made_before(*weights, y))
            .then(|| self.shared_tile(x, fold_at, fold, *folded, inter, columns))
            .flatten();
        let tiles = moe::register_tiles(rt.rows, rt.width, experts, shared.is_some());
        let Some(rooms) = self.register_rooms()? else {
            return Ok(false);
        };
        if rooms.tiles.width <= tiles
            || u64::from(rooms.table.width) < u64::from(tiles) * moe::register_table_width(xt.width)
            || u64::from(rooms.hidden.width) < u64::from(tiles) * moe::register_table_width(inter)
            || u64::from(rooms.y.rows) < 8 * u64::from(tiles)
            || rooms.y.width < columns
            || rooms.inv.width < rt.rows * rt.width
        {
            return Ok(false);
        }
        let gate = shared
            .map(|s| -> Ran<moe::RegisterGate> {
                Ok(moe::RegisterGate {
                    weights: self.tensor(*weights)?,
                    gate: s.gate_bank,
                })
            })
            .transpose()?;
        moe::register_group(
            self.ctx(),
            xt,
            rt,
            experts,
            shared.is_some(),
            gate,
            moe::REGISTER_CUT.groups(inter, columns),
            rooms,
        )?;
        let gate_up_table = self.bank_table(bank);
        self.count_bank(gate_up_table, rt)?;
        // The register kernels read the weight cache's slots through plain
        // pointers: a ring fill held for them lands first.
        if gate_up_table.is_some() {
            self.ctx().await_host_fills()?;
        }
        moe::register_glu(
            self.ctx(),
            gate_up,
            gate_up_table,
            shared.map(|s| s.gate_up),
            xt.width,
            inter,
            tiles,
            experts,
            rooms,
            moe::REGISTER_CUT,
        )?;
        self.tiles.set(Some(Tiled {
            step: TiledStep::GateUp,
            routes,
            packed: y,
            hidden,
            routed: *routed,
            tiles,
            shared,
            region: (self.place.region.get(), self.place.run.get()),
        }));
        Ok(true)
    }

    /// Whether `value` stands made where the node writing `at` runs.
    fn made_before(&self, value: ValueId, at: ValueId) -> bool {
        use poem_ir::Def;
        let def = |v: ValueId| self.values.get(v.0 as usize).map(|decl| &decl.def);
        let Some(&Def::Op(here)) = def(at) else {
            return false;
        };
        match def(value) {
            Some(Def::Op(node)) => *node < here,
            Some(Def::Merge(arms)) => arms.iter().all(|(arm, _)| self.made_before(*arm, at)),
            Some(_) => true,
            None => false,
        }
    }

    /// The shared expert of `x` that rides along as tile 0: the nodes after
    /// the fold (`fold_at`, landing `folded`) are, in turn, the shared expert
    /// (a fused MLP of `x`), its gate's matmul of `x` (a bank of one column)
    /// and their sigmoid-gated add, which alone reads the fold, the expert and
    /// the gate; the walk runs them in turn with nothing between
    /// ([`Run::walks_in_turn`]).
    fn shared_tile(
        &self,
        x: ValueId,
        fold_at: u32,
        fold: &Node,
        folded: ValueId,
        inter: u32,
        columns: u32,
    ) -> Option<SharedTile> {
        use crate::kernels_metal::linear::moe;
        use poem_ir::{Linear, Operation};
        if !self.walks_in_turn(fold_at, fold_at + 3) {
            return None;
        }
        let at = |n: u32| {
            self.nodes
                .get((fold_at + n) as usize)
                .filter(|node| node.guard == fold.guard)
        };
        let (act, gate_up, down, intermediate, y, next) = match &at(1)?.op {
            Operation::Linear(Linear::Matmul {
                act,
                w: gate_up,
                y: packed,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
            }) => {
                let glu_start = (fold_at + 2) as usize;
                let (
                    glu_len,
                    poem_ir::GluMatch {
                        packed: Some(p),
                        intermediate,
                        act: poem_ir::GluAct::Swiglu,
                        y: h,
                        ..
                    },
                ) = poem_ir::decode_glu_prefix(self.nodes.get(glu_start..)?, self.values)?
                else {
                    return None;
                };
                if !self.nodes[glu_start..glu_start + glu_len]
                    .iter()
                    .all(|n| n.guard == fold.guard)
                {
                    return None;
                }
                let down_off = 2 + u32::try_from(glu_len).ok()?;
                let Operation::Linear(Linear::Matmul {
                    act: da,
                    w: down,
                    y,
                    input_scales: None,
                    scales: None,
                    quant: None,
                    logits: false,
                }) = &at(down_off)?.op
                else {
                    return None;
                };
                let next = down_off + 1;
                if p != *packed || *da != h || !self.walks_in_turn(fold_at, fold_at + next + 1) {
                    return None;
                }
                (*act, *gate_up, *down, intermediate, *y, next)
            }
            _ => return None,
        };
        let Operation::Linear(Linear::Matmul {
            act: gate_act,
            w: gate_w,
            y: gate,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
        }) = &at(next)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Cast { x: routed, y: rf }) = &at(next + 1)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Cast { x: shared, y: sf }) = &at(next + 2)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Cast { x: gated, y: gf }) = &at(next + 3)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Unary {
            x: sig_in,
            op: poem_ir::UnaryOp::Sigmoid,
            y: sig,
        }) = &at(next + 4)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Binary {
            x: m0,
            y: m1,
            op: poem_ir::BinaryOp::Mul,
            z: gs,
        }) = &at(next + 5)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Binary {
            x: a0,
            y: a1,
            op: poem_ir::BinaryOp::Add,
            z: sum,
        }) = &at(next + 6)?.op
        else {
            return None;
        };
        let Operation::Elemwise(poem_ir::Elemwise::Cast { x: c_in, y: out }) = &at(next + 7)?.op
        else {
            return None;
        };
        if sig_in != gf || m0 != sig || m1 != sf || a0 != rf || a1 != gs || c_in != sum {
            return None;
        }
        let add0 = fold_at + next + 1;
        let add1 = fold_at + next + 2;
        let add2 = fold_at + next + 3;
        if act != x
            || *gate_act != x
            || intermediate != inter
            || *routed != folded
            || *shared != y
            || gated != gate
            || self.readers_of(folded) != [add0]
            || self.readers_of(y) != [add1]
            || self.readers_of(*gate) != [add2]
        {
            return None;
        }
        let bank = |w: ValueId| self.banked(w).ok().flatten();
        let (gate_up, down, gate_bank) = (bank(gate_up)?, bank(down)?, bank(*gate_w)?);
        let width = self.tensor(x).ok()?.width;
        let rows = self.tensor(*out).ok()?;
        (self.tensor(y).ok()?.width == columns
            && rows.width == columns
            && rows.rows == self.tensor(x).ok()?.rows
            && moe::register_bank(gate_up, width, 2 * inter)
            && moe::register_bank(down, inter, columns)
            && moe::register_gate_bank(gate_bank, width))
        .then_some(SharedTile {
            gate_up,
            down,
            y,
            gate: *gate,
            gate_bank,
            out: *out,
        })
    }

    /// Whether the walk runs the nodes `first..=last` in turn, each once over
    /// the same rows, with nothing between: their regions (a layer's fold
    /// sits in the region of its routed passes, its shared expert in the
    /// next) are no arms of a switch (the walk's sink runs an `If` region's
    /// nodes as any other), each in one run over one window of the same rows,
    /// in one pass.
    fn walks_in_turn(&self, first: u32, last: u32) -> bool {
        let Some(regions) = self.regions else {
            return false;
        };
        let Some(from) = regions.iter().position(|r| r.nodes.contains(&first)) else {
            return false;
        };
        let mut rows = None;
        for (at, region) in regions.iter().enumerate().skip(from) {
            let Ok(index) = u32::try_from(at) else {
                return false;
            };
            if matches!(region.lowering, poem_compiler::Lowering::Switch { .. })
                || region.phase != regions[from].phase
                || self.windows.runs(index) != 1
            {
                return false;
            }
            let Some(window) = self.windows.at(index, 0) else {
                return false;
            };
            if window.gathered.is_some()
                || window.span.rows == 0
                || *rows.get_or_insert(window.span.rows) != window.span.rows
            {
                return false;
            }
            if region.nodes.contains(&last) {
                return true;
            }
        }
        false
    }

    /// Whether the SwiGLU of `packed` into `hidden` is the register chain's,
    /// which its gate-up already landed: it then runs nothing.
    pub(crate) fn tiles_swiglu(&self, packed: ValueId, hidden: ValueId) -> bool {
        let here = self.tiles_at(TiledStep::GateUp, |t| {
            t.packed == packed && t.hidden == hidden
        });
        if here {
            self.tiles_step(TiledStep::Swiglu);
        }
        here
    }

    /// Runs the routed down of `x` over `routes` into `y` on the register
    /// tiles, when it is the register chain's: true where it ran.
    pub(crate) fn tiles_down(
        &self,
        x: ValueId,
        bank: ValueId,
        routes: ValueId,
        y: ValueId,
    ) -> Result<bool, crate::kernels_metal::Error> {
        if !self.tiles_at(TiledStep::Swiglu, |t| {
            t.hidden == x && t.routes == routes && t.routed == y
        }) {
            return Ok(false);
        }
        let tiled = self
            .tiles
            .get()
            .ok_or_else(|| run_fault("the register chain is not at its down".into()))?;
        let rooms = self.register_rooms()?.ok_or_else(|| {
            run_fault("the register chain began over no rooms the load reserved".into())
        })?;
        let table = self.bank_table(bank);
        self.count_bank(table, self.tensor(routes)?)?;
        if table.is_some() {
            self.ctx().await_host_fills()?;
        }
        crate::kernels_metal::linear::moe::register_down(
            self.ctx(),
            self.planes(bank)?,
            table,
            tiled.shared.map(|s| s.down),
            self.tensor(x)?.width,
            self.tensor(y)?.width,
            tiled.tiles,
            self.experts(routes),
            rooms,
            crate::kernels_metal::linear::moe::REGISTER_CUT,
        )?;
        self.tiles_step(TiledStep::Down);
        Ok(true)
    }

    /// The fold of `routed`, when it is the register chain's down's output:
    /// deferred to the gated add where the shared expert rides along, else
    /// the sorted fold of the tiles' rows (eight a tile), which ends the chain.
    pub(crate) fn tiles_fold(&self, routed: ValueId) -> Ran<Option<TiledFold>> {
        if !self.tiles_at(TiledStep::Down, |t| t.routed == routed) {
            return Ok(None);
        }
        let Some(tiled) = self.tiles.get() else {
            return Ok(None);
        };
        if tiled.shared.is_some() {
            self.tiles_step(TiledStep::Folded);
            return Ok(Some(TiledFold::Deferred));
        }
        self.tiles.set(None);
        let rooms = self.register_rooms()?.ok_or_else(|| {
            run_fault("the register chain began over no rooms the load reserved".into())
        })?;
        Ok(Some(TiledFold::Sorted(
            Tensor::new(
                rooms.y.buf,
                tiled.tiles * 8,
                self.tensor(routed)?.width,
                poem_ir::Dtype::Bf16,
            ),
            rooms.inv,
            self.tensor(tiled.routes)?.width,
        )))
    }

    /// Whether the fused MLP landing `y` is the shared expert that rides
    /// along: it then runs nothing, its rows tile 0 of the chain's down.
    pub(crate) fn tiles_shared(&self, y: ValueId) -> bool {
        let here = self.tiles_at(TiledStep::Folded, |t| t.shared.is_some_and(|s| s.y == y));
        if here {
            self.tiles_step(TiledStep::Shared);
        }
        here
    }

    /// Whether the matmul landing `y` is the riding shared expert's gate,
    /// which the grouping landed: it then runs nothing.
    pub(crate) fn tiles_gate(&self, y: ValueId) -> bool {
        let here = self.tiles_at(TiledStep::Shared, |t| t.shared.is_some_and(|s| s.gate == y));
        if here {
            self.tiles_step(TiledStep::Gated);
        }
        here
    }

    pub(crate) fn tiles_is_gated(&self, y: ValueId) -> bool {
        self.tiles
            .get()
            .is_some_and(|t| t.step == TiledStep::Gated && t.shared.is_some_and(|s| s.out == y))
    }

    /// Lands the gated add's `y` from the register chain's rooms, when it is
    /// the chain's: true where it ran, which ends the chain.
    pub(crate) fn tiles_gate_add(&self, y: ValueId) -> Result<bool, crate::kernels_metal::Error> {
        if !self.tiles_at(TiledStep::Gated, |t| t.shared.is_some_and(|s| s.out == y)) {
            return Ok(false);
        }
        let tiled = self
            .tiles
            .get()
            .ok_or_else(|| run_fault("the register chain is not at its gated add".into()))?;
        self.tiles.set(None);
        let rooms = self.register_rooms()?.ok_or_else(|| {
            run_fault("the register chain began over no rooms the load reserved".into())
        })?;
        crate::kernels_metal::linear::moe::register_combine(
            self.ctx(),
            rooms,
            tiled.tiles,
            self.tensor(tiled.routes)?.width,
            self.tensor(y)?,
        )?;
        Ok(true)
    }

    /// Whether the register chain stands at `step` and `here` names its next
    /// node. A chain that deferred its fold must reach its gated add with
    /// nothing between: its start checked that the walk runs them in turn.
    fn tiles_at(&self, step: TiledStep, here: impl Fn(&Tiled) -> bool) -> bool {
        let Some(tiled) = self.tiles.get() else {
            return false;
        };
        let at = tiled.step == step && here(&tiled);
        assert!(
            at || !matches!(
                tiled.step,
                TiledStep::Folded | TiledStep::Shared | TiledStep::Gated
            ),
            "a routed MLP whose shared expert rides on the register tiles walks its fold, \
             shared expert, gate and gated add in turn"
        );
        assert!(
            !at || self.tiles_reach(&tiled),
            "a routed MLP on the register tiles walks its nodes over the rows its gate-up laid"
        );
        at
    }

    fn tiles_step(&self, step: TiledStep) {
        if let Some(tiled) = self.tiles.get() {
            self.tiles.set(Some(Tiled { step, ..tiled }));
        }
    }

    /// Whether a node of the register chain walked here reads the rows its
    /// gate-up laid: in the region and run the gate-up ran in, or in a region
    /// of one run after a gate-up whose region was too, each over every row.
    fn tiles_reach(&self, tiled: &Tiled) -> bool {
        let here = (self.place.region.get(), self.place.run.get());
        let whole = |region: u32| self.windows.runs(region) <= 1;
        tiled.region == here || (whole(tiled.region.0) && whole(here.0))
    }

    pub(crate) fn tuning(&self) -> &'c crate::kernels_metal::Tuning {
        self.tuning
    }

    #[must_use]
    pub(crate) fn with_ane(mut self, ane: Option<&'c crate::ane::Ane>, dry: bool) -> Self {
        self.ane = ane;
        self.dry = dry;
        self
    }

    /// The packing tables of the trace, and what is made of them alone
    /// ([`poem_ir::packing_rowed`]).
    #[must_use]
    pub(crate) fn with_packing_rowed(mut self, rowed: &'c [bool]) -> Self {
        self.packing_rowed = rowed;
        self
    }

    /// The compiled regions the walk's place indexes.
    #[must_use]
    pub(crate) fn with_regions(mut self, regions: &'c [poem_compiler::Region]) -> Self {
        self.regions = Some(regions);
        self
    }

    /// The nodes of the region the walk is in, and whether its rows run in one
    /// pass over one window (no gathered copy, no tail cut), so every node of
    /// it reads the same rows: `None` where the encode names no regions.
    pub(crate) fn region_nodes(&self) -> Option<(std::ops::Range<u32>, bool)> {
        let region = self.regions?.get(self.place.region.get() as usize)?;
        let window = self.window().ok()?;
        Some((region.nodes.clone(), window.gathered.is_none()))
    }

    pub(crate) fn ane(&self) -> Option<&'c crate::ane::Ane> {
        self.ane
    }

    pub(crate) fn dry(&self) -> bool {
        self.dry
    }

    pub(crate) fn window(&self) -> Ran<&'c Window> {
        let (region, run) = (self.place.region.get(), self.place.run.get());
        self.windows.at(region, run).ok_or_else(|| {
            run_fault(format!(
                "region {region} has no run {run}; this fire cut it into {} over a template of {}",
                self.windows.runs(region),
                self.windows.regions()
            ))
        })
    }

    fn struct_at(&self, id: ValueId) -> usize {
        self.place.run.get() as usize * self.values_wide + id.0 as usize
    }

    pub(crate) fn qo_indptr(&self) -> Ran<Tensor> {
        Ok(self.window()?.indptr)
    }

    pub(crate) fn qo_indptr_host(&self) -> Ran<&'c [i32]> {
        Ok(&self.window()?.indptr_host)
    }

    /// Whether every lane in the active window carries exactly 1 token
    /// (single-token decode step regime vs. multi-token / ragged chunked regime).
    pub(crate) fn is_step_window(&self) -> bool {
        let Ok(window) = self.window() else {
            return false;
        };
        if window.indptr_host.len() >= 2 {
            window.indptr_host.windows(2).all(|w| w[1] - w[0] == 1)
        } else {
            window.span.rows == window.span.lanes
        }
    }

    pub(crate) fn cut_rows(&self, handle: Tensor) -> Ran<Tensor> {
        if let Some(gathered) = &self.window()?.gathered {
            if handle.buf == self.fire.positions.buf {
                return Ok(gathered.positions);
            }
            if handle.buf == self.fire.rotations.buf {
                return Ok(gathered.rotations);
            }
            if handle.buf == self.fire.tables.request_of_token.buf {
                return Ok(gathered.request_of_token);
            }
            // The fire's mask rows, gathered by the copy as words
            // (`dispatch::copy`): read as the fire's tables are typed.
            if handle.buf == self.fire.tables.mask.buf
                || handle.buf == self.fire.tables.mask_enabled.buf
            {
                let tight = self
                    .address(handle.buf)
                    .and_then(|key| self.copy.tight(key))
                    .ok_or_else(|| {
                        run_fault(
                            "a copied window reads the fire's masks and its copy carries none; \
                             `dispatch::copy` gathers them wherever the fire stages any"
                                .to_string(),
                        )
                    })?;
                return Ok(Tensor::new(
                    tight.buf,
                    tight.rows,
                    handle.width,
                    handle.dtype,
                ));
            }
        }
        let span = self.window()?.span;
        self.slice(handle, span.row_offset, span.rows)
    }

    pub(crate) fn at_region(&self) -> u32 {
        self.place.region.get()
    }

    pub(crate) fn nodes(&self) -> &'c [Node] {
        self.nodes
    }

    pub(crate) fn values(&self) -> &'c [ValueDecl] {
        self.values
    }

    pub(crate) fn run_index(&self) -> u32 {
        self.place.run.get()
    }

    /// Whether `id`'s rows are a clip's voxels, or as many scaled.
    pub(crate) fn voxel_shaped(&self, id: ValueId) -> bool {
        matches!(
            &self.values[id.0 as usize].ty,
            Ty::Tensor { shape, .. }
                if matches!(shape.first(), Some(Dim::Voxels | Dim::VoxelsScaled(..)))
        )
    }

    fn voxel_seat(&self, at: usize) -> Ran<&crate::inputs::VoxelHandles> {
        self.fire.voxels.as_ref().ok_or_else(|| {
            run_fault(format!(
                "value {at} reads the voxel axis, and no lane of this fire submitted a clip"
            ))
        })
    }

    fn guest(&self, at: usize, id: u32) -> Ran<Tensor> {
        self.fire
            .inputs
            .iter()
            .find(|(have, _)| *have == id)
            .map(|(_, plane)| *plane)
            .ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads guest input {id}, which this load carved no rectangle for"
                ))
            })
    }

    /// Each seat's packed rows (`poem_exec::fire::Packed::lane_bounds`) of the
    /// selection whose packed segments `csr` bounds; `None` where `csr` is no
    /// selection's lane bounds.
    pub(crate) fn lane_bounds(&self, csr: ValueId) -> Ran<Option<Tensor>> {
        let at = csr.0 as usize;
        match &self.values[at].def {
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::LaneIndptr { select },
                ..
            }) => Ok(Some(
                self.packing(at, poem_exec::fire::PackingKey::of(*select))?
                    .lane_bounds,
            )),
            _ => Ok(None),
        }
    }

    fn packing(
        &self,
        at: usize,
        key: poem_exec::fire::PackingKey,
    ) -> Ran<crate::inputs::PackingHandles> {
        self.fire
            .packings
            .iter()
            .find(|(have, _)| *have == key)
            .map(|(_, tables)| *tables)
            .ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads a packing table keyed by {key:?}, and this load \
                     carved {} selection(s)",
                    self.fire.packings.len()
                ))
            })
    }

    pub(crate) fn uncut(&self, id: ValueId) -> Ran<Tensor> {
        self.whole(id)
    }

    pub(crate) fn group_mask(
        &self,
        q_indptr: ValueId,
        kv_indptr: ValueId,
    ) -> Option<crate::inputs::GroupMaskHandles> {
        let packing = |id: ValueId| match self.values.get(id.0 as usize).map(|decl| &decl.def) {
            Some(Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select },
                ..
            })) => Some(*select),
            _ => None,
        };
        let (q, kv) = (packing(q_indptr)?, packing(kv_indptr)?);
        self.fire
            .group_masks
            .iter()
            .find(|mask| mask.q == q && mask.kv == kv)
            .copied()
    }

    pub(crate) fn address(&self, handle: u32) -> Option<(u64, u64)> {
        let row = self.handles.get(handle)?;
        Some((crate::device::alloc::slab_id(row.slab()), row.offset()))
    }

    /// Whether `a` and `b` are the same rows: one handle, or two the carve
    /// bound over one arena rectangle (a value written in place of another).
    pub(crate) fn same_rows(&self, a: Tensor, b: Tensor) -> bool {
        a.buf == b.buf
            || (a.rows, a.width, a.dtype) == (b.rows, b.width, b.dtype)
                && self
                    .address(a.buf)
                    .is_some_and(|at| self.address(b.buf) == Some(at))
    }

    pub(crate) fn set_copy(&mut self, plan: CopyPlan) {
        self.copy = plan;
    }

    pub(crate) fn fire_tables(&self) -> &FireTables {
        &self.fire.tables
    }

    pub(crate) fn staged_copy(&self) -> &CopyPlan {
        &self.copy
    }

    pub(crate) fn copy_room(&self, offset: u64, bytes: u64) -> Ran<Option<u32>> {
        self.table.set(None);
        self.scratch
            .copy(self.handles, offset, bytes)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the copy rectangle this load reserved does not mint: {fault}"
                ))
            })
    }

    pub(crate) fn handles(&self) -> &'c Handles {
        self.handles
    }

    pub(crate) fn rs_seat(&self) -> Option<std::sync::Arc<crate::rs::Seat>> {
        self.fire.rs.clone()
    }

    /// The band whose piece ids state row `id` is read through.
    fn band_of(&self, id: ValueId) -> Option<usize> {
        match &self.values[id.0 as usize].def {
            Def::Cache(row) => self.caches.band_of.get(*row as usize).copied().flatten(),
            _ => None,
        }
    }

    /// Where this window's prompt scans land the state as of rows inside a
    /// lane, when a lane of the fire snapshots.
    /// The snapshot table of the state `state` reads: its band's, each
    /// snapshot naming the record's pieces that band holds.
    pub(crate) fn rs_snapshots(
        &self,
        state: ValueId,
    ) -> Ran<Option<crate::kernels_metal::ssm::Snapshots>> {
        let lane0 = self.window()?.span.lane_offset;
        Ok(self
            .fire
            .rs_snap_bands
            .get(self.band_of(state).unwrap_or(0))
            .copied()
            .or(self.fire.rs_snaps)
            .map(|table| crate::kernels_metal::ssm::Snapshots { table, lane0 }))
    }

    pub(crate) fn ctx(&self) -> &'c Ctx<'c> {
        self.ctx
    }

    pub(crate) fn bindings(&self) -> &FireBindings {
        &self.fire
    }

    pub(crate) fn slice(&self, handle: Tensor, skip: u32, keep: u32) -> Ran<Tensor> {
        if skip == 0 && keep >= handle.rows {
            return Ok(handle);
        }
        let stride = u64::from(handle.width)
            * poem_compiler::arena::elem_bytes(handle.dtype).ok_or_else(|| {
                run_fault(format!(
                    "a {:?} rectangle has no element size and so no row to step by",
                    handle.dtype
                ))
            })?;
        let rows = keep.min(handle.rows.saturating_sub(skip));
        let cut = self
            .handles
            .cut(
                handle.buf,
                u64::from(skip) * stride,
                u64::from(rows) * stride,
            )
            .map_err(|fault| {
                run_fault(format!(
                    "the window's cut of handle {} at row {skip} for {rows} rows does \
                     not land: {fault}",
                    handle.buf
                ))
            })?;
        Ok(Tensor::new(cut, rows, handle.width, handle.dtype))
    }

    fn cut(&self, id: ValueId, handle: Tensor) -> Ran<Tensor> {
        let at = id.0 as usize;
        if self.window()?.gathered.is_some() {
            return self.compacted(id, handle);
        }
        // A selection's packing tables are indexed by group, or by the
        // selection's own lanes in packing order, never by the fire's lanes:
        // a window's lane offset slices neither them nor what is made of
        // them alone (a group's bounds scaled to a coarser grid).
        if matches!(self.values[at].def, Def::Input(RuntimeInput::Mask))
            || self.packing_rowed.get(at).copied().unwrap_or(false)
        {
            return Ok(handle);
        }
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return Ok(handle);
        };
        let seated = self.window()?;
        let window = seated.span;
        let tokens = seated.tokens;
        let patch = seated.patch;
        let (skip, keep) = match shape.first() {
            Some(Dim::Tokens) => (tokens.row_offset, tokens.rows),
            Some(Dim::TokensTimes(k)) => (tokens.row_offset * k, tokens.rows * k),
            Some(Dim::Lanes) => (window.lane_offset, window.lanes),
            Some(Dim::LanesPlus(k)) => (window.lane_offset, window.lanes + k),
            Some(Dim::Readouts) => {
                readout_span(&self.fire.readout_indptr, window.lane_offset, window.lanes)
            }
            Some(Dim::Const(_)) | None => return Ok(handle),
            // A capturing lane's row lies in its program's guest region, never cut here.
            Some(Dim::Capturing | Dim::ContextTimes(_) | Dim::ContextPages) => return Ok(handle),
            Some(Dim::Patches) => (patch.row_offset, patch.rows),
            Some(Dim::Images) => (patch.lane_offset, patch.lanes),
            Some(Dim::ImagesPlus(k)) => (patch.lane_offset, patch.lanes + k),
            Some(Dim::Voxels) => (seated.voxel.row_offset, seated.voxel.rows),
            Some(&Dim::VoxelsScaled(n, d)) => {
                poem_ir::value::scaled_span(n, d, seated.voxel.row_offset, seated.voxel.rows)
            }
            Some(Dim::Clips) => (seated.voxel.lane_offset, seated.voxel.lanes),
            Some(Dim::ClipsPlus(k)) => (seated.voxel.lane_offset, seated.voxel.lanes + k),
            Some(&Dim::Ragged { num, den, .. }) => {
                poem_ir::value::scaled_span(num, den, window.row_offset, window.rows)
            }
        };
        self.slice(handle, skip, keep)
    }

    fn compacted(&self, id: ValueId, handle: Tensor) -> Ran<Tensor> {
        let at = id.0 as usize;
        let gathered =
            self.window()?.gathered.as_ref().ok_or_else(|| {
                run_fault("`compacted` was reached outside a gathered window".into())
            })?;
        if let Def::Input(RuntimeInput::Geometry { kind }) = &self.values[at].def {
            let Some(table) = gathered.page_tables.get(self.table_of(*kind)) else {
                return Ok(handle);
            };
            return Ok(match kind {
                GeomKind::Indptr => table.page_indptr,
                GeomKind::Indices => table.page_indices,
                GeomKind::LastPageLen => table.last_page_lens,
                GeomKind::KvLen => table.kv_len,
                _ => handle,
            });
        }
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return Ok(handle);
        };
        Ok(match shape.first() {
            Some(Dim::Tokens) => {
                assert_eq!(
                    self.copy.region,
                    self.place.region.get(),
                    "value {at} is being resolved inside a copied region whose gather \
                     has not run; `poem_exec::fire::walk` brackets a copied region's \
                     nodes and this is what says the bracket was lost",
                );
                let Some(key) = self.address(handle.buf) else {
                    return Err(run_fault(format!(
                        "value {at} is row-shaped and its handle {} resolves to no \
                         binding; every operand of a copied region was minted by this \
                         same fire",
                        handle.buf
                    )));
                };
                self.copy.tight(key).ok_or_else(|| {
                    run_fault(format!(
                        "value {at} is row-shaped and its column was not compacted; the \
                         copy plan is built from the same region's operands the walk is \
                         dispatching, so a miss is a plan and a template built apart"
                    ))
                })?
            }
            _ => handle,
        })
    }

    pub(crate) fn resolvable(&self, id: ValueId) -> bool {
        matches!(
            self.values.get(id.0 as usize).map(|decl| &decl.def),
            Some(Def::Op(_) | Def::Merge(_))
        ) && self.arena.0.get(id.0 as usize).copied().flatten().is_some()
    }

    /// The piece ids of state row `id` that each clip's lane carries, cut to
    /// this window's clips, indexed as its grids index lanes.
    pub(crate) fn clip_slots(&self, id: ValueId) -> Ran<Option<Tensor>> {
        let (Some(voxels), Some(band)) = (&self.fire.voxels, self.band_of(id)) else {
            return Ok(None);
        };
        let Some(&slots) = voxels.slots.get(band) else {
            return Ok(None);
        };
        let seated = self.window()?;
        if seated.gathered.is_some() {
            return Ok(Some(slots));
        }
        Ok(Some(self.slice(
            slots,
            seated.voxel.lane_offset,
            seated.voxel.lanes,
        )?))
    }

    /// `mask`'s bits, else the fire's for a non-causal prefill (its classes stage every key).
    pub(crate) fn mask_bits(&self, mask: Option<ValueId>) -> Ran<Tensor> {
        mask.map_or(Ok(self.fire.tables.mask), |mask| self.tensor(mask))
    }

    /// Axis `axis` of `id`'s stated shape where it is a constant: the
    /// experts a rank's band of a bank holds, read off its declaration.
    pub(crate) fn const_dim(&self, id: ValueId, axis: usize) -> Option<u32> {
        let Ty::Tensor { shape, .. } = &self.values[id.0 as usize].ty else {
            return None;
        };
        match shape.get(axis) {
            Some(poem_ir::Dim::Const(n)) => u32::try_from(*n).ok(),
            _ => None,
        }
    }

    pub(crate) fn tensor(&self, id: ValueId) -> Ran<Tensor> {
        self.cut(id, self.whole(id)?)
    }

    /// The row `segments` counts `rows`' row 0 at: a fire's table (the
    /// patch rows' segments or runs, a selection's lane or group bounds)
    /// counts the fire's rows, so the window's first row of `rows`; an op's,
    /// its own rows from 0. A runtime input holding no row bounds is
    /// refused, and so is a gathered window, whose rows its compacted copy no
    /// longer stands at.
    pub(crate) fn segments_base(&self, segments: ValueId, rows: ValueId) -> Ran<u32> {
        const OP: &str = "attn.dense";
        let Def::Input(input) = &self.values[segments.0 as usize].def else {
            return Ok(0);
        };
        let fire_rows = match input {
            RuntimeInput::PatchSegments | RuntimeInput::RunSegments => true,
            RuntimeInput::Geometry { kind } => match kind {
                GeomKind::GroupIndptr { .. }
                | GeomKind::GroupIndptrAt { .. }
                | GeomKind::LaneIndptr { .. } => true,
                GeomKind::Indptr
                | GeomKind::Indices
                | GeomKind::SeqLens
                | GeomKind::LastPageLen
                | GeomKind::KvLen
                | GeomKind::RowValid
                | GeomKind::RequestOfToken
                | GeomKind::WritePage { .. }
                | GeomKind::WriteOffset { .. }
                | GeomKind::GroupOfLane => false,
            },
            _ => false,
        };
        let refused = |detail: String| crate::kernels_metal::Error::Backend { op: OP, detail };
        if !fire_rows {
            return Err(refused(format!("the fire's {input:?} holds no row bounds")));
        }
        let seated = self.window()?;
        if seated.gathered.is_some() {
            return Err(refused(
                "a gathered window's rows stand where the fire's bounds do not count".into(),
            ));
        }
        let Ty::Tensor { shape, .. } = &self.values[rows.0 as usize].ty else {
            return Ok(0);
        };
        Ok(match shape.first() {
            Some(Dim::Tokens) => seated.tokens.row_offset,
            Some(Dim::Patches) => seated.patch.row_offset,
            Some(Dim::Voxels) => seated.voxel.row_offset,
            Some(&Dim::VoxelsScaled(n, d)) => {
                poem_ir::value::scaled_span(n, d, seated.voxel.row_offset, seated.voxel.rows).0
            }
            _ => 0,
        })
    }

    /// The row `grid` addresses `rows`' row 0 at: the fire's grids hold fire-wide rows, so the
    /// window's first row; a grid an op derived counts from the window's first clip, so 0.
    pub(crate) fn grid_base(&self, grid: ValueId, rows: ValueId) -> Ran<u32> {
        let seated = self.window()?;
        if seated.gathered.is_some()
            || !matches!(
                self.values[grid.0 as usize].def,
                Def::Input(RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
            )
        {
            return Ok(0);
        }
        let Ty::Tensor { shape, .. } = &self.values[rows.0 as usize].ty else {
            return Ok(0);
        };
        Ok(match shape.first() {
            Some(Dim::Tokens) => seated.tokens.row_offset,
            Some(Dim::Voxels) => seated.voxel.row_offset,
            _ => 0,
        })
    }

    /// Whether `id`, a value the trace computes, holds an arena slot: one
    /// the compiler cut (a split's half nothing reads) does not.
    pub(crate) fn slotted(&self, id: ValueId) -> bool {
        let at = id.0 as usize;
        matches!(
            self.values.get(at).map(|v| &v.def),
            Some(Def::Op(_) | Def::Merge(_))
        ) && self.arena.0.get(at).copied().flatten().is_some()
    }

    fn whole(&self, id: ValueId) -> Ran<Tensor> {
        let at = id.0 as usize;
        Ok(match &self.values[at].def {
            Def::Input(RuntimeInput::Tokens) => self.fire.tokens,
            Def::Input(RuntimeInput::ReadoutRows) => self.fire.readout_rows,
            Def::Input(RuntimeInput::Positions) => self.fire.rotations,
            Def::Input(RuntimeInput::PictureEnds) => self.fire.picture_ends.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads this fire's picture ends, which it staged none of"
                ))
            })?,
            Def::Input(RuntimeInput::Mask) => self.fire.tables.mask,
            Def::Input(RuntimeInput::AdapterRoutes) => {
                self.fire.adapter_routes.ok_or_else(|| {
                    run_fault(format!(
                        "value {at} reads this fire's adapter ids, which no lane of it \
                         carried"
                    ))
                })?
            }
            Def::Input(RuntimeInput::Patches) => self.fire.patches.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads this fire's patch rows, which no lane of it submitted"
                ))
            })?,
            Def::Input(RuntimeInput::PatchSegments) => {
                self.fire.patch_segments.ok_or_else(|| {
                    run_fault(format!(
                        "value {at} reads this fire's image boundaries, which no lane of \
                         it submitted"
                    ))
                })?
            }
            Def::Input(RuntimeInput::ImageMarks) => self.fire.image_marks.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads this fire's image marks, which it staged none of"
                ))
            })?,
            Def::Input(RuntimeInput::PatchRoutes) => self.fire.patch_routes.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads where this fire's tower rows land, which no lane \
                     of it submitted"
                ))
            })?,
            Def::Input(RuntimeInput::PatchPositions) => {
                self.fire.patch_positions.ok_or_else(|| {
                    run_fault(format!(
                        "value {at} reads this fire's patch grid positions, which no lane \
                         of it submitted"
                    ))
                })?
            }
            Def::Input(RuntimeInput::ImageGrids) => self.fire.patch_grids.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads this fire's image grids, which no lane of it submitted"
                ))
            })?,
            Def::Input(RuntimeInput::PatchPlaces) => self.fire.patch_places.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads this fire's patch places, which no lane of it submitted"
                ))
            })?,
            Def::Input(RuntimeInput::RunSegments) => self.fire.run_segments.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads this fire's run segments, which no lane of it submitted"
                ))
            })?,
            Def::Input(RuntimeInput::MropePositions) => {
                self.fire.mrope_positions.ok_or_else(|| {
                    run_fault(format!(
                        "value {at} reads the fire's (t, h, w) token positions, and this \
                         load reserved no triple — the plan declares no multimodal rotation"
                    ))
                })?
            }
            Def::Input(RuntimeInput::RowPermutation { select }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))?
                    .permutation
            }
            Def::Input(RuntimeInput::Grid) => self.voxel_seat(at)?.grid,
            Def::Input(RuntimeInput::TokenGrid { .. }) => {
                self.voxel_seat(at)?.token_grid.ok_or_else(|| {
                    run_fault(format!(
                        "value {at} reads the token side of the patchify pair, which this \
                         load carved none of"
                    ))
                })?
            }
            // Each voxel input its own rectangle, read at its own width and
            // element.
            Def::Input(RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Voxel,
                width,
                dtype,
            }) => {
                let rows = (self.voxel_seat(at)?.payloads.iter())
                    .find(|(fed, _)| fed == id)
                    .map(|(_, rows)| *rows)
                    .ok_or_else(|| {
                        run_fault(format!(
                            "value {at} reads voxel input {id}, which this fire seats none of"
                        ))
                    })?;
                Tensor {
                    width: *width,
                    dtype: *dtype,
                    ..rows
                }
            }
            Def::Input(RuntimeInput::Guest { id, .. }) => self.guest(at, *id)?,
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupOfLane,
                ..
            }) => self.fire.group_of_lane.ok_or_else(|| {
                run_fault(format!(
                    "value {at} reads the group-of-lane table, which this load carved none of"
                ))
            })?,
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select },
                ..
            }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))?
                    .group_indptr
            }
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptrAt { select, down },
                ..
            }) => {
                let key = poem_exec::fire::PackingKey {
                    select: *select,
                    down: Some(*down),
                };
                self.packing(at, key)?.group_indptr
            }
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::LaneIndptr { select },
                ..
            }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))?
                    .lane_indptr
            }
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::RequestOfToken,
                ..
            }) => self.fire.tables.request_of_token,
            Def::Input(RuntimeInput::Geometry { kind }) => {
                self.geometry_of(at, *kind, self.table_of(*kind))?
            }
            Def::Weight(w) => {
                let row = *w as usize;
                match self.weights.0.get(row).copied().flatten() {
                    Some(WeightRow::Dense(handle)) => handle,
                    Some(WeightRow::Planes(_)) => {
                        return Err(run_fault(format!(
                            "value {at} is weight {row}, a split-plane bank; it resolves \
                         through `Run::planes`, never as one dense handle"
                        )));
                    }
                    None => {
                        return Err(run_fault(format!(
                            "value {at} is weight {row}, which the shell has not bound"
                        )));
                    }
                }
            }
            Def::Bank(b) => {
                let idx = *b as usize;
                self.weights.2.get(idx).copied().flatten().ok_or_else(|| {
                    run_fault(format!(
                        "value {at} is adapter bank {idx}, which the shell has not bound"
                    ))
                })?
            }
            Def::Op(_) | Def::Merge(_) => {
                self.arena.0.get(at).copied().flatten().ok_or_else(|| {
                    run_fault(format!(
                        "value {at} has no arena slot, which the compiler should have cut"
                    ))
                })?
            }
            Def::Cache(_) => {
                return Err(run_fault(format!(
                    "value {at} is a cache row; it resolves to a pool through `Run::pool`, \
                 never to a tensor"
                )));
            }
        })
    }

    pub(crate) fn is_adapter_bank(&self, id: ValueId) -> bool {
        matches!(
            self.values.get(id.0 as usize).map(|v| &v.def),
            Some(Def::Bank(_))
        )
    }

    pub(crate) fn ragged(&self, id: ValueId) -> Ran<RaggedTensor> {
        Ok(RaggedTensor {
            data: self.tensor(id)?,
            indptr: self.qo_indptr()?,
        })
    }

    pub(crate) fn planes(&self, id: ValueId) -> Ran<Bank> {
        self.banked(id)?
            .ok_or_else(|| crate::kernels_metal::Error::Unstamped {
                op: "run",
                detail: "it reads a split-plane bank, and its weight is one dense plane".into(),
            })
    }

    /// The address table weight `id` is read through, where the weight
    /// cache streams it (by its rows, or an expert at a time).
    pub(crate) fn row_table(&self, id: ValueId) -> Option<crate::kernels_metal::gather::RowTable> {
        match self.streamed(id)? {
            crate::store::streamed::Streamed::Rows(table) => Some(table),
            _ => None,
        }
    }

    /// The expert table routed bank `id` is read through, where the weight
    /// cache streams it an expert at a time.
    pub(crate) fn expert_table(
        &self,
        id: ValueId,
    ) -> Option<crate::kernels_metal::linear::moe::ExpertTable> {
        match self.streamed(id)? {
            crate::store::streamed::Streamed::Experts(table) => Some(table),
            _ => None,
        }
    }

    /// The tables a quantized table `id` is read through, where the weight
    /// cache streams it by its rows.
    pub(crate) fn bank_rows(&self, id: ValueId) -> Option<crate::kernels_metal::gather::BankRows> {
        match self.streamed(id)? {
            crate::store::streamed::Streamed::BankRows(table) => Some(table),
            _ => None,
        }
    }

    /// The tables a quantized routed bank `id` is read through, where the
    /// weight cache streams it an expert at a time.
    pub(crate) fn bank_table(
        &self,
        id: ValueId,
    ) -> Option<crate::kernels_metal::linear::moe::BankTable> {
        match self.streamed(id)? {
            crate::store::streamed::Streamed::Bank(table) => Some(table),
            _ => None,
        }
    }

    /// Counts each route of `routes` against its expert, where `table` keeps
    /// its bank's use record (the weight cache's hit counters).
    pub(crate) fn count_bank(
        &self,
        table: Option<crate::kernels_metal::linear::moe::BankTable>,
        routes: crate::kernels_metal::Tensor,
    ) -> Result<(), crate::kernels_metal::Error> {
        match table.and_then(|table| table.hits) {
            Some(hits) => crate::kernels_metal::linear::moe::count_routes(self.ctx(), routes, hits),
            None => Ok(()),
        }
    }

    fn streamed(&self, id: ValueId) -> Option<crate::store::streamed::Streamed> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        self.weights.1.get(*w as usize).copied().flatten()
    }

    pub(crate) fn banked(&self, id: ValueId) -> Ran<Option<Bank>> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            return Err(run_fault(format!(
                "value {at} is not a weight, and split-plane banks live in the weight table"
            )));
        };
        let row = *w as usize;
        match self.weights.0.get(row).copied().flatten() {
            Some(WeightRow::Planes(bank)) => Ok(Some(bank)),
            Some(WeightRow::Dense(_)) => Ok(None),
            None => Err(run_fault(format!(
                "value {at} is weight {row}, which the shell has not bound"
            ))),
        }
    }

    pub(crate) fn experts(&self, routes: ValueId) -> u32 {
        self.scratch.experts(routes)
    }

    pub(crate) fn routed_scratch(&self) -> Ran<Option<RoutedScratch>> {
        self.table.set(None);
        self.routed_rooms()
    }

    /// The routed scratch, for a pass that may yet decline it: one that runs
    /// over it knocks the register table down itself ([`Run::knock_table`]).
    pub(crate) fn routed_rooms(&self) -> Ran<Option<RoutedScratch>> {
        self.scratch
            .routed(self.handles)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the routed scratch this load reserved does not mint: {fault}"
                ))
            })
    }

    /// Forgets the register table: a pass wrote a scratch room the precast
    /// room overlaps.
    pub(crate) fn knock_table(&self) {
        self.table.set(None);
    }

    pub(crate) fn index_scores(&self, score: poem_ir::IndexScore, ratio: u32) -> Ran<Tensor> {
        self.table.set(None);
        self.scratch
            .index_scores(self.handles, score, ratio)
            .transpose()
            .map_err(|fault| run_fault(format!("binding index scores failed: {fault}")))?
            .ok_or_else(|| run_fault("this load reserved no room for index scores".into()))
    }

    /// The page table of the fire's that geometry input `kind` reads: the
    /// All axis's (the first), or a write descriptor's row's list's.
    fn table_of(&self, kind: GeomKind) -> usize {
        match poem_exec::store::kv::geometry_window(kind) {
            Some(window) => self
                .fire
                .window_tables
                .iter()
                .find(|(rows, _)| *rows == window)
                .or(self.fire.window_tables.first())
                .map_or(0, |(_, table)| *table),
            None => 0,
        }
    }

    /// Geometry input `at` (of `kind`) as page table `table` states it.
    fn geometry_of(&self, at: usize, kind: GeomKind, table: usize) -> Ran<Tensor> {
        let seat = self.fire.geometry.get(table).ok_or_else(|| {
            run_fault(format!(
                "value {at} reads page table {table}, and this fire binds {} \
                 page tables",
                self.fire.geometry.len()
            ))
        })?;
        let bound = match kind {
            GeomKind::Indptr => seat.indptr,
            GeomKind::Indices => seat.indices,
            GeomKind::SeqLens => seat.seq_lens,
            GeomKind::LastPageLen => seat.last_page_len,
            GeomKind::KvLen => seat.kv_len,
            GeomKind::RowValid => seat.row_valid,
            GeomKind::WritePage { .. } => seat.write_page,
            GeomKind::WriteOffset { .. } => seat.write_offset,
            GeomKind::RequestOfToken
            | GeomKind::GroupOfLane
            | GeomKind::GroupIndptr { .. }
            | GeomKind::GroupIndptrAt { .. }
            | GeomKind::LaneIndptr { .. } => None,
        };
        bound.ok_or_else(|| {
            run_fault(format!(
                "value {at} reads {kind:?} of page table {table}, which this \
                 fire left unbound"
            ))
        })
    }

    /// Prefill plan `plan` as cache row `cache` reads it: its last-page
    /// lengths are the ones `cache`'s own page table states. A plan reads
    /// the All axis's table (the kv list's), and a window list whose slot is
    /// smaller than the kv page counts another last page.
    pub(crate) fn prefill_plan_over(&self, plan: ValueId, cache: ValueId) -> Ran<PrefillPlan> {
        let built = *self.prefill_plan(plan)?;
        let Some(Def::Cache(row)) = self.values.get(cache.0 as usize).map(|v| &v.def) else {
            return Ok(built);
        };
        let Some(table) = self.caches.tables.get(*row as usize).copied().flatten() else {
            return Ok(built);
        };
        if table == 0 {
            return Ok(built);
        }
        let last_page_len = match &self.window()?.gathered {
            Some(gathered) => gathered
                .page_tables
                .get(table)
                .map_or(built.last_page_len, |seat| seat.last_page_lens),
            None => {
                let lens = self.geometry_of(cache.0 as usize, GeomKind::LastPageLen, table)?;
                let span = self.window()?.span;
                self.slice(lens, span.lane_offset, span.lanes)?
            }
        };
        Ok(PrefillPlan {
            last_page_len,
            ..built
        })
    }

    /// Each lane's keys on its last page of cache row `cache`, as the cache's
    /// own page table states them (the window's lanes).
    pub(crate) fn last_page_lens(&self, cache: ValueId) -> Ran<Tensor> {
        let table = match self.values.get(cache.0 as usize).map(|v| &v.def) {
            Some(Def::Cache(row)) => self
                .caches
                .tables
                .get(*row as usize)
                .copied()
                .flatten()
                .unwrap_or(0),
            _ => {
                return Err(run_fault(format!(
                    "value {} is not a cache row; its lanes' last pages are a cache's",
                    cache.0
                )));
            }
        };
        match &self.window()?.gathered {
            Some(gathered) => gathered
                .page_tables
                .get(table)
                .map(|seat| seat.last_page_lens)
                .ok_or_else(|| {
                    run_fault(format!("the gathered window binds no page table {table}"))
                }),
            None => {
                let lens = self.geometry_of(cache.0 as usize, GeomKind::LastPageLen, table)?;
                let span = self.window()?.span;
                self.slice(lens, span.lane_offset, span.lanes)
            }
        }
    }

    pub(crate) fn pool_state(&self, pages: ValueId) -> Ran<PoolSlabs> {
        let at = pages.0 as usize;
        let Some(Def::Cache(row)) = self.values.get(at).map(|v| &v.def) else {
            return Err(run_fault(format!(
                "value {at} is not a cache row; the pooled state is keyed by one"
            )));
        };
        (self.caches.compressed.iter())
            .find(|(held, _)| *held == *row)
            .map(|&(_, slabs)| slabs)
            .ok_or_else(|| {
                run_fault(format!(
                    "this load holds no pooled state for cache row {row}"
                ))
            })
    }

    pub(crate) fn ple_hash(&self, mults: &[u64], primes: &[u64], offsets: &[u64]) -> Ran<Tensor> {
        self.scratch
            .ple_hash(self.handles, mults, primes, offsets)
            .ok_or_else(|| run_fault("this load wrote no such PLE hash plane".into()))?
            .map_err(|fault| {
                run_fault(format!(
                    "the PLE hash plane this load wrote does not mint: {fault}"
                ))
            })
    }

    pub(crate) fn capacity(&self, id: ValueId) -> u32 {
        self.scratch.capacity(id)
    }

    pub(crate) fn precast(&self, rows: u32, contraction: u32) -> Ran<Option<Tensor>> {
        self.table.set(None);
        self.scratch
            .precast(self.handles, rows, contraction)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the precast plane this load reserved does not mint: {fault}"
                ))
            })
    }

    pub(crate) fn carried_frames(&self, rows: u32, width: u32) -> Ran<Option<Tensor>> {
        self.table.set(None);
        self.scratch
            .frames(self.handles, rows, width)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the carried frames this load reserved do not mint: {fault}"
                ))
            })
    }

    pub(crate) fn channel_weights(&self, rows: u32, width: u32) -> Ran<Option<Tensor>> {
        self.table.set(None);
        self.scratch
            .channels(self.handles, rows, width)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the channel weights this load reserved do not mint: {fault}"
                ))
            })
    }

    pub(crate) fn distances(&self, rows: u32, width: u32) -> Ran<Option<[Tensor; 2]>> {
        self.table.set(None);
        self.scratch
            .distances(self.handles, rows, width)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the distance tables this load reserved do not mint: {fault}"
                ))
            })
    }

    pub(crate) fn spatial_moments(&self, clips: u32, groups: u32) -> Ran<Option<(Tensor, Tensor)>> {
        self.table.set(None);
        self.scratch
            .spatial_moments(self.handles, clips, groups)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the moment planes this load reserved do not mint: {fault}"
                ))
            })
    }

    pub(crate) fn ephemeral_scratch(&self, offset: u64, bytes: u64) -> Ran<Option<u32>> {
        self.table.set(None);
        self.scratch
            .ephemeral(self.handles, offset, bytes)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the ephemeral scratch plane this load reserved does not mint: {fault}"
                ))
            })
    }

    /// The register tile's input table for `act` in the precast room, and
    /// whether it already stands there, laid by another matmul or the
    /// producer of `act` over the same window with at least `counters` arrival counters
    /// zeroed (each split matmul's last partition puts its counters back to
    /// zero, so the next reader finds them so). A table laid now is
    /// remembered as standing: the caller lays it before anything else runs.
    pub(crate) fn register_table(
        &self,
        act: ValueId,
        rows: u32,
        contraction: u32,
        counters: u32,
    ) -> Ran<Option<(Tensor, bool)>> {
        let Some(room) = self.scratch.precast(self.handles, rows, contraction) else {
            return Ok(None);
        };
        let room = room.map_err(|fault| {
            run_fault(format!(
                "the precast plane this load reserved does not mint: {fault}"
            ))
        })?;
        let rows = self.rows_here()?;
        let standing = self.table.get().is_some_and(|laid| {
            laid.act == act
                && laid.rows == rows
                && laid.contraction == contraction
                && laid.counters >= counters
        });
        if !standing {
            self.table.set(Some(Laid {
                act,
                rows,
                contraction,
                counters,
            }));
        }
        Ok(Some((room, standing)))
    }

    /// The rows of a value the walk's place reads ([`Rows`]).
    /// [`Run::precast`] for a kernel's callback: a room that does not mint
    /// answers `None` and is kept for [`Run::settled`].
    pub(crate) fn precast_for(&self, rows: u32, contraction: u32) -> Option<Tensor> {
        self.noted(self.precast(rows, contraction))
    }

    /// [`Run::partials`] for a kernel's callback, as [`Run::precast_for`].
    pub(crate) fn partials_for(&self, rows: u32, width: u32) -> Option<Tensor> {
        self.noted(self.partials(rows, width))
    }

    /// A callback's answer: a fault is kept for [`Run::settled`], `None` given.
    pub(crate) fn noted<T>(&self, ran: Ran<Option<T>>) -> Option<T> {
        ran.unwrap_or_else(|fault| {
            let first = self.deferred.take().unwrap_or(fault);
            self.deferred.set(Some(first));
            None
        })
    }

    /// A node's outcome with the first room its kernel's callbacks could not
    /// mint: that refusal, else `ran`.
    pub(crate) fn settled(&self, ran: Ran<()>) -> Ran<()> {
        match self.deferred.take() {
            Some(fault) => Err(fault),
            None => ran,
        }
    }

    fn rows_here(&self) -> Ran<Rows> {
        let window = self.window()?;
        Ok(if window.gathered.is_some() {
            Rows::Region(
                self.place.region.get(),
                self.place.run.get(),
                self.place.tail.get(),
            )
        } else {
            Rows::Span(
                [window.span, window.patch, window.voxel],
                self.place.tail.get(),
            )
        })
    }

    /// Records that a segment launch here landed `ys` ahead of the nodes that
    /// write them.
    pub(crate) fn land_ahead(&self, ys: [Option<ValueId>; 3]) -> Ran<()> {
        self.landed.set(Some(Landed {
            ys,
            region: self.place.region.get(),
            rows: self.rows_here()?,
        }));
        Ok(())
    }

    /// Whether a segment launch at this place already landed `y`; it is then
    /// struck off, and the node writing it has nothing to do. Anywhere else
    /// a matmul runs again, which lands the same values.
    pub(crate) fn landed_ahead(&self, y: ValueId) -> bool {
        let Some(mut landed) = self.landed.get() else {
            return false;
        };
        if landed.region != self.place.region.get() || self.rows_here().ok() != Some(landed.rows) {
            self.landed.set(None);
            return false;
        }
        let Some(at) = landed.ys.iter().position(|&v| v == Some(y)) else {
            return false;
        };
        landed.ys[at] = None;
        self.landed
            .set(landed.ys.iter().any(Option::is_some).then_some(landed));
        true
    }

    /// The register tile's input table room for `value`, laid by the op that
    /// writes `value` (with the counters its widest register projection may
    /// take zeroed), when a projection of it runs on the register tile:
    /// recorded as standing, so the projections read it.
    pub(crate) fn producer_table(&self, value: ValueId) -> Ran<Option<(Tensor, u32)>> {
        let Some(counters) = self.register_readers(value) else {
            return Ok(None);
        };
        self.laid_table(value, counters)
    }

    /// [`Run::producer_table`] for a producer that knows its projection's
    /// counters (a fused MLP's swiglu, whose down the same node runs).
    pub(crate) fn laid_table(&self, value: ValueId, counters: u32) -> Ran<Option<(Tensor, u32)>> {
        let width = self.tensor(value)?.width;
        // The swiglu, gate and convolution producers stage at most 8192 of a row's inputs.
        if width > 8192 {
            return Ok(None);
        }
        let rows = (17 * width + 4 * counters).div_ceil(2 * width);
        let Some((table, _)) = self.register_table(value, rows, width, counters)? else {
            return Ok(None);
        };
        Ok(Some((table, counters)))
    }

    pub(crate) fn partials(&self, rows: u32, width: u32) -> Ran<Option<Tensor>> {
        if !self.scratch.partials_clear_of_precast() {
            self.table.set(None);
        }
        self.scratch
            .partials(self.handles, rows, width)
            .transpose()
            .map_err(|fault| {
                run_fault(format!(
                    "the partials plane this load reserved does not mint: {fault}"
                ))
            })
    }

    pub(crate) fn declared(&self, id: ValueId) -> Ran<StructKind> {
        Ok(match &self.values[id.0 as usize].ty {
            Ty::Struct(kind) => *kind,
            Ty::Tensor { .. } => {
                return Err(run_fault(format!(
                    "value {} declares a tensor, and a plan op defines a struct",
                    id.0
                )));
            }
        })
    }

    pub(crate) fn pool(&self, id: ValueId) -> Ran<&KvPool> {
        Ok(match self.cache(id)? {
            CachePool::Kv(pool) => pool,
            CachePool::Recurrent(_) => {
                return Err(run_fault(format!(
                    "value {} is a recurrent state row, and this op walks a paged kv pool",
                    id.0
                )));
            }
        })
    }

    /// The lane table of record piece ids cache row `id`'s state reads.
    pub(crate) fn lane_slots(&self, id: ValueId) -> Option<Tensor> {
        match &self.values[id.0 as usize].def {
            Def::Cache(row) => self.caches.lane_slots.get(*row as usize).copied().flatten(),
            _ => None,
        }
    }

    pub(crate) fn recurrent(&self, id: ValueId) -> Ran<RecurrentPool> {
        Ok(match self.cache(id)? {
            CachePool::Recurrent(pool) => RecurrentPool {
                slots: self.cut_rows(pool.slots)?,
                ..*pool
            },
            CachePool::Kv(_) => {
                return Err(run_fault(format!(
                    "value {} is a paged kv row, and this op scans a recurrent state pool",
                    id.0
                )));
            }
        })
    }

    fn cache(&self, id: ValueId) -> Ran<&CachePool> {
        let at = id.0 as usize;
        Ok(match &self.values[at].def {
            Def::Cache(c) => {
                let row = *c as usize;
                self.caches.pools.get(row).ok_or_else(|| {
                    run_fault(format!(
                        "value {at} is cache row {row}, and the shell binds {} pools",
                        self.caches.pools.len()
                    ))
                })?
            }
            _ => {
                return Err(run_fault(format!(
                    "value {at} is not a cache row; tensors resolve through `Run::tensor`"
                )));
            }
        })
    }

    pub(crate) fn put(&mut self, id: ValueId, built: StructSlot) {
        let at = self.struct_at(id);
        self.structs[at] = Some(built);
    }

    pub(crate) fn slot(&self, id: ValueId) -> Option<&StructSlot> {
        self.structs[self.struct_at(id)].as_ref()
    }

    pub(crate) fn is_decode_plan(&self, id: ValueId) -> bool {
        matches!(self.slot(id), Some(StructSlot::Decode(_)))
    }

    pub(crate) fn plan_needs_prefill(&self, plan: ValueId) -> bool {
        self.nodes.iter().any(|node| match &node.op {
            poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { plan: p, .. }) => *p == plan,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                plan: p,
                causal,
                floor,
                ..
            }) if *p == plan => !*causal || floor.is_some(),
            _ => false,
        })
    }

    /// Whether every `attn.paged` reading `plan` queries `Dim::Readouts` rows
    /// with at most one readout row a lane (e.g. Gemma 4's shared-KV readout
    /// tail). Such a plan always builds a decode slot so multi-token prefills
    /// still route through [`Self::readout_plan`] rather than token-0 prefill
    /// positions; a multi-row readout (e.g. an MTP draft window) attends
    /// causally as a prefill.
    pub(crate) fn plan_is_readout(&self, plan: ValueId) -> bool {
        let mut any = false;
        for node in self.nodes {
            match &node.op {
                poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { plan: p, .. })
                    if *p == plan =>
                {
                    return false;
                }
                poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                    q,
                    plan: p,
                    causal,
                    floor,
                    ..
                }) if *p == plan => {
                    if !*causal
                        || floor.is_some()
                        || !self.reads_out(*q)
                        || !self.attends_a_row_a_lane(*q)
                    {
                        return false;
                    }
                    any = true;
                }
                _ => {}
            }
        }
        any
    }

    pub(crate) fn decode_plan(&self, id: ValueId) -> Ran<&DecodePlan> {
        Ok(match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Decode(plan)) => plan,
            Some(_) => {
                return Err(run_fault(format!(
                    "value {} holds another plan kind, and this op consumes a decode plan",
                    id.0
                )));
            }
            None => {
                return Err(run_fault(format!(
                    "value {} holds no plan payload; its plan op has not fired, and the \
                 prepare phase runs first",
                    id.0
                )));
            }
        })
    }

    /// The decode plan `id` as a query of readout rows reads it: each row
    /// attends as the token it reads out, its position, lane and mask flag
    /// those of that token, over this window's readouts.
    pub(crate) fn readout_plan(&self, id: ValueId) -> Ran<DecodePlan> {
        let (mask, mask_stride) = match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Decode(plan)) => (plan.mask, plan.mask_stride),
            Some(StructSlot::Prefill(plan)) => (plan.mask, plan.mask_stride),
            Some(_) => {
                return Err(run_fault(format!(
                    "value {} holds another plan kind, and this op consumes an attention plan",
                    id.0
                )));
            }
            None => {
                return Err(run_fault(format!(
                    "value {} holds no plan payload; its plan op has not fired, and the \
                 prepare phase runs first",
                    id.0
                )));
            }
        };
        let window = self.window()?;
        assert!(
            window.gathered.is_none(),
            "a decode over readout rows runs in a window of whole lanes, and this one \
             was gathered"
        );
        let (skip, keep) = readout_span(
            &self.fire.readout_indptr,
            window.span.lane_offset,
            window.span.lanes,
        );
        let t = &self.fire.tables;
        Ok(DecodePlan {
            positions: self.slice(t.readout_positions, skip, keep)?,
            request_of_token: self.slice(t.readout_request_of_token, skip, keep)?,
            mask,
            mask_enabled: self.slice(t.readout_mask_enabled, skip, keep)?,
            mask_stride,
        })
    }

    /// Whether `id`'s rows are the fire's readouts rather than its tokens.
    pub(crate) fn reads_out(&self, id: ValueId) -> bool {
        matches!(
            &self.values[id.0 as usize].ty,
            Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Readouts)
        )
    }

    /// Whether attention over query `id` attends one row a lane, as a decode
    /// does: a `Dim::Lanes` query, or a `Dim::Readouts` one in a fire that
    /// reads out at most one row a lane (Gemma 4's shared-KV tail). A lane
    /// reading out several rows (an MTP head over its draft window) has a
    /// query row a token, which attends causally as a prefill.
    pub(crate) fn attends_a_row_a_lane(&self, id: ValueId) -> bool {
        match &self.values[id.0 as usize].ty {
            Ty::Tensor { shape, .. } => match shape.first() {
                Some(Dim::Lanes) => true,
                Some(Dim::Readouts) => self
                    .fire
                    .readout_indptr
                    .windows(2)
                    .all(|w| w[1].saturating_sub(w[0]) <= 1),
                _ => false,
            },
            _ => false,
        }
    }

    pub(crate) fn prefill_plan(&self, id: ValueId) -> Ran<&PrefillPlan> {
        Ok(match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Prefill(plan)) => plan,
            Some(_) => {
                return Err(run_fault(format!(
                    "value {} holds another plan kind, and this op consumes a prefill plan",
                    id.0
                )));
            }
            None => {
                return Err(run_fault(format!(
                    "value {} holds no plan payload; its plan op has not fired, and the \
                 prepare phase runs first",
                    id.0
                )));
            }
        })
    }
}

fn readout_span(indptr: &[u32], lane_offset: u32, lanes: u32) -> (u32, u32) {
    let first = indptr[lane_offset as usize];
    let end = indptr[(lane_offset + lanes) as usize];
    (first, end - first)
}

#[cfg(test)]
mod readout_tests {
    use super::readout_span;
    #[test]
    fn lane_windows_preserve_readout_order_and_duplicates() {
        let rows = [0, 512, 1, 1, 520, 515];
        let indptr = [0, 4, 6];
        let select = |lane, count| {
            let (first, rows_count) = readout_span(&indptr, lane, count);
            &rows[first as usize..(first + rows_count) as usize]
        };
        assert_eq!(select(0, 1), &[0, 512, 1, 1]);
        assert_eq!(select(1, 1), &[520, 515]);
        assert_eq!(select(0, 2), &rows);
        assert!(select(2, 0).is_empty());
    }
}
