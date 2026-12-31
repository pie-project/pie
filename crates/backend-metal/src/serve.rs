use std::collections::{BTreeMap, VecDeque};
use std::marker::PhantomData;
use std::path::Path;

use checkpoint::contract::ModelContract;
use poem_compiler::{
    Budget, Budgets, CompiledModel, DeviceProfile, FireRows, PatchLadder, compile_axes,
};
use poem_exec::fire::rings;
use poem_exec::fire::rows::{Cell, Memory, Reads, RowPlan, Stated, Writes, indices, ints};
use poem_exec::fire::{
    At, Composition, Cursor, Filter, FireDescriptor, Lane as FireLane, compose_axes, fallback, walk,
};
use poem_ir::{Dtype, Gather, Operation, RuntimeInput, Trace, Ty, ValueId};

use crate::arena::Arena;
use crate::device::ctx::Frame;
use crate::device::{Buffer, Context, Handles, Pending, Pipelines};
use crate::encode::Sink;
use crate::error::{Fault, Result};
use crate::experts::Plan;
use crate::inputs::Inputs;
use crate::run::{CacheGeometry, CacheTable, FireBindings, FireTables, Run, SlotTable};
use crate::scratch::Scratch;
use crate::settle::{Airborne, Arms, Done};
use crate::store::Pools;
use crate::store::kv::{self, Paging, Seat};
use crate::store::layout::Layout;
use crate::weights::Weights;
use crate::window::Windows;

use engine::fire::Masking;
use engine::frame::{Demand, Enqueued as EnqueuedPhase, Prepared as PreparedPhase};
use engine::runahead::Runahead;
use eta_ir::registry::Stage;

mod expert_fill;
mod harvest;
mod pipelines;
mod programs;
mod residency;
mod stage;

pub struct Boot<'a> {
    pub trace: Trace,
    pub contract: &'a ModelContract,
    pub checkpoint: &'a Path,
    pub budget: Budget,
    pub patches: Option<PatchLadder>,
    pub voxels: Option<poem_compiler::VoxelLadder>,
    pub profile: Option<DeviceProfile>,
    pub page_size: u32,
    pub context: u32,
    /// `context` is the model's declared one, shortened at the pool's lay
    /// to what the room holds (`engine::load::ContextRule::Fits`).
    pub context_fits: bool,
    pub slots: u32,
    /// The bytes the kv pool and the state slots beside it take, as a test
    /// states them (`Residency::device_kv_budget`); `None` fills what the
    /// measured capacity leaves.
    pub kv_budget: Option<u64>,
    /// `[engine.memory] budget_device`: a cap on the measured capacity.
    /// Nothing else of it is read here: Metal measures.
    pub allowance: engine::Allowance,
    pub runahead: Runahead,
    pub residency: Plan,
    /// `<cache_dir>/profiles`, where a user's device profiles live; `None`
    /// reads only the checked-in ones.
    pub profiles: Option<std::path::PathBuf>,
    /// How the top rung is chosen.
    pub top: Top,
    /// Whether the load times what no stored or committed profile states
    /// under a matching key (`[engine] measure`, `pie-server --no-measure`):
    /// skipped, each rate and dense curve is served by the estimate and the
    /// profile's own ladder, named.
    pub measure: engine::rates::Measuring,
}

/// How a load chooses the top rung of its fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Top {
    /// The ruling (`engine::load::top_rung`) over the estimate from the
    /// device's measured rates: every served load.
    #[default]
    Ruled,
    /// Every rung one buffer holds, up to the requested fire size: what a
    /// caller timing each rung lays.
    EveryRung,
}

const PATCH_ROUTE_DROP: i32 = -1;

/// Whether a lane can be read back on the host through `out`.
fn read_back(out: &poem_exec::feeds::ClassOutput) -> bool {
    out.decl.axis != poem_ir::InputAxis::Lane && matches!(out.decl.dtype, Dtype::Bf16 | Dtype::F32)
}

fn declared_width(trace: &Trace, want: RuntimeInput) -> u64 {
    trace
        .values
        .iter()
        .find_map(|decl| {
            let (poem_ir::Def::Input(input), Ty::Tensor { shape, .. }) = (&decl.def, &decl.ty)
            else {
                return None;
            };
            if *input != want {
                return None;
            }
            Some(
                shape
                    .iter()
                    .skip(1)
                    .map(|dim| match dim {
                        poem_ir::Dim::Const(n) => *n,
                        _ => 1,
                    })
                    .product(),
            )
        })
        .unwrap_or(0)
}

fn patch_fold(trace: &Trace) -> u32 {
    trace.patch_fold()
}

fn adapter_fact(classes: &poem_ir::ClassTable, corrected: &poem_ir::ClassSet) -> Option<u32> {
    classes.adapter_fact(corrected)
}

fn place_routes(
    dest: &mut [i32],
    patch_offset: u32,
    patches: u32,
    row_offset: u32,
    fold: u32,
    routes: &[i32],
) {
    let fold = fold.max(1) as usize;
    let landed = patch_offset as usize / fold;
    let live = patches as usize / fold;
    for (j, &route) in routes.iter().take(live).enumerate() {
        let Some(slot) = dest.get_mut(landed + j) else {
            return;
        };
        *slot = if route < 0 {
            route
        } else {
            route + row_offset as i32
        };
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Media<'a> {
    pub lane: u32,
    pub rows: &'a [u32],
    pub patches: &'a [u8],
    pub routes: &'a [i32],
    pub positions: &'a [i32],
    pub grids: &'a [i32],
    pub token_positions: &'a [i32],
    /// Each row of a picture's run and the run's last row.
    pub ends: &'a [[i32; 2]],
    /// Each token row of the lane, its image mark; none where every row's
    /// is 0.
    pub marks: &'a [i32],
    /// Each span, its run of the lane; empty, each its own.
    pub runs: &'a [u32],
    /// Each payload row, its still's place; empty where none is placed.
    pub places: &'a [i32],
}

#[derive(Debug, Clone, Copy)]
pub struct Lane<'a> {
    pub slot: u32,
    pub word: u64,
    pub tokens: &'a [u32],
}

#[derive(Debug, Clone, Copy)]
pub struct Seated<'a> {
    pub lane: Lane<'a>,
    /// The lane's replay as the runtime stated it (`Lane::replay_stated`):
    /// what the submit check's debug cross-check compares with
    /// (`engine::fire::replay_agrees`).
    pub replay_stated: Option<engine::fire::LaneReplay>,
    pub group: Option<u32>,
    pub inputs: &'a [engine::fire::InputFeed],
    pub pages: &'a [u32],
    pub held: Option<u32>,
    /// The set's committed boundary (`KvDelta::folded`): the lane's mask
    /// speaks of the keys from it on.
    pub folded: u32,
    /// The set's written end the runtime states, and the set
    /// (`KvDelta::readable`, `KvDelta::set`): what its rows may read.
    pub readable: u32,
    pub set: u64,
    pub mask: Option<&'a Masking>,
    /// A lane with no KV of its own: its mask is over its attention group.
    pub kv_less: bool,
    /// It names no record: it reads no recurrent state and no window.
    pub recordless: bool,
    /// It names no page: it reads no row of the kv list
    /// (`engine::Lane::pageless`).
    pub pageless: bool,
    pub adapter: Option<u32>,
    pub positions: &'a [u32],
    pub readout: Option<&'a [u32]>,
    pub rs: &'a engine::fire::RsVerb,
    pub rs_reset: engine::fire::RsReset,
    /// Rows inside the lane whose recurrent state also lands in a slot of
    /// its own (`Lane::rs_snapshots`).
    pub rs_snapshots: &'a [engine::fire::RsSnapshot],
    pub translation: &'a [u32],
    /// The lane's pages, state slots and buffer pages are the runtime's
    /// slot refs; else (a caller firing directly) they are seat-addressed:
    /// seat `lane.slot`'s own runs of the pool.
    pub refs: bool,
    /// The record the fire reads and writes, a slot ref a piece
    /// (`Lane::fixed`'s cow side); `None`: the seat's.
    pub record: Option<&'a [u32]>,
    /// The record's run side where it differs from `record` (a group's
    /// copy-on-write): a lane that folds nothing reads its state there.
    pub record_run: Option<&'a [u32]>,
    /// The lane's window-list slot refs, one table a window list (the
    /// load's order), each one a `T_w` slot in token order (0 a slot
    /// trimmed behind the window), for the windowed rows; a missing or empty
    /// seat-addresses them.
    pub windows: &'a [Vec<u32>],
    /// A windowed load's lane: its record's ring pieces (`layout::RING`
    /// slot refs, `[run, cow]`) and how this fire folds its window
    /// (`engine::fire::Lane::window`).
    pub ring: Option<&'a [[u32; 2]]>,
    pub window: Option<engine::fire::WindowFold>,
    /// The runtime's report tag for this lane (`engine::fire` lane
    /// `reports`); 0: no report asked.
    pub reports: u64,
}

impl<'a> Seated<'a> {
    #[must_use]
    pub fn of(lane: Lane<'a>) -> Seated<'a> {
        const FOLD: engine::fire::RsVerb = engine::fire::RsVerb::Fold;
        Seated {
            replay_stated: None,
            lane,
            group: None,
            inputs: &[],
            pages: &[],
            held: None,
            folded: 0,
            readable: 0,
            set: 0,
            mask: None,
            kv_less: false,
            recordless: false,
            pageless: false,
            adapter: None,
            positions: &[],
            readout: None,
            translation: &[],
            rs: &FOLD,
            rs_reset: engine::fire::RsReset::Inferred,
            rs_snapshots: &[],
            refs: false,
            record: None,
            record_run: None,
            windows: &[],
            ring: None,
            window: None,
            reports: 0,
        }
    }

    #[must_use]
    pub fn adapted(lane: Lane<'a>, id: u32) -> Seated<'a> {
        Seated {
            replay_stated: None,
            adapter: Some(id),
            ..Seated::of(lane)
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct MergeLand {
    merge: ValueId,
    seat: crate::inputs::Seat,
    first: u32,
    rows: u32,
    fed: bool,
}

#[derive(Debug, Clone, Copy)]
struct InputFeedPlan {
    id: u32,
    voxel: bool,
    at: u64,
    bytes: u64,
    channel: engine::ChannelId,
    dtype: Dtype,
    instance: engine::InstanceId,
    lane: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attached {
    /// The first of the pass's lanes, `lanes` of them in a row.
    pub lane: u32,
    pub lanes: u32,
    pub instance: engine::InstanceId,
    /// Carries the pass's adapter alone and runs none of its stages.
    pub adapter_only: bool,
}

/// A lane's read-back rows: its output's name, row count, row width and the
/// rows' values, flattened.
pub type LaneRows = (String, u32, u32, Vec<f32>);
/// A lane's read-back seat: output name, first readout slot, row count, row
/// width and element bytes.
type Readback = (String, u32, u32, u32, u64);
/// Where a lane's read-back rows sit in the arena: output name, plane offset,
/// row indices, row width and element bytes.
type ReadbackRows = (String, u64, Vec<u32>, u32, u64);

pub struct Shell {
    /// How this load's lanes name their slots ([`Addressing`]).
    addressing: Addressing,
    /// The context every table and fire of this load is sized for: its
    /// paging's, unless the lay shortened a fitted one past it.
    sized_for: u32,
    /// What the load weighed its rungs by, where its profile states rates:
    /// the rungs, the estimate and the live range (`--check-estimate`).
    weighed: Option<crate::top::Weighed>,
    /// What the load timed, each by name (`engine::Engine::measured_at_load`):
    /// the device's rates and the model's kernel.dense curves where it
    /// measured them; nothing where a stored or committed entry served each.
    measured_at_load: Vec<String>,
    /// The load's pipeline walk is running ([`Shell::warm_pipelines`]): a
    /// seat-addressed fire backs only what the walk backed for it.
    warming: bool,
    /// Per record (its first fixed slot ref), the slot its last fold froze it
    /// through where the runtime's stated `folded` may not know it yet: a
    /// device-counted fold is learned at settle, and a fire staged before
    /// that states the length before it. A fire replays from the larger;
    /// an entry goes once the stated length reaches it.
    frozen_ahead: std::collections::HashMap<u32, u32>,
    tuning: crate::kernels_metal::Tuning,
    device: Context,
    /// What the device held for this process before the load: the ledger's
    /// `outside`.
    outside: u64,
    /// `[engine.memory] budget_device`, where stated: the ledger's capacity
    /// is the working set capped by it.
    budget: Option<u64>,
    keepalive: Option<crate::keepalive::KeepAlive>,
    pipelines: Pipelines,
    handles: Handles,
    /// The rows of the trace's widest token table
    /// ([`engine::ports::token_rows`]): a program's `embed_tokens` port
    /// stating an id past it is refused by name (`Fault::Untabled`).
    vocab: Option<u32>,
    trace: Trace,
    /// Per value of `trace`, the nodes that read it.
    readers: crate::run::Readers,
    /// How `trace`'s values lie by row.
    laid: poem_exec::fire::reach::Rows,
    compiled: CompiledModel,
    budgets: Budgets,
    /// The Neural Engine's share of the dense MLPs, when this load has one.
    ane: Option<crate::ane::Ane>,
    weights: Weights,
    arena: Arena,
    /// The activation rung the runtime last set (`Engine::set_rung`): its
    /// carve and the live guests' terms are what the span backs.
    rung: u32,
    pools: Pools,
    rs_layout: Option<std::sync::Arc<crate::rs::Layout>>,
    rs_buffers: Option<crate::rs::Buffers>,
    /// Each rung's kernel scratch plane ([`Arena::scratch_at_of`]).
    scratch: Vec<Scratch>,
    /// The plane laid for a fire's own rows, by its rows and lanes rounded
    /// up ([`scratch_bucket`]): what the fire maps of its rung's plane.
    scratch_shadows: std::collections::HashMap<(u32, u32), Scratch>,
    /// The paging the planes are laid under.
    scratch_paging: Paging,
    /// Each rung's staged inputs, a frame in flight each, laid in the
    /// span under the kernel scratch plane; frames stage in the current
    /// rung's ([`Arena::current`]).
    inputs: Vec<Vec<Inputs>>,
    /// Each rung's readout rows, laid as the inputs are.
    readout: Vec<Vec<crate::inputs::Region>>,
    /// The widest row a lane reads back, in bytes.
    readout_row_bytes: u64,
    outputs: Vec<poem_exec::feeds::ClassOutput>,
    /// What a fire's clips are laid in windows by.
    tilings: Vec<crate::voxels::Tiled>,
    /// Where a capturing lane's score rows lie ([`CaptureLayout`]), when the
    /// trace reads scores out.
    capture: Option<CaptureLayout>,
    /// The last staged fire's capturing lanes' rows ([`Shell::score_rows`]).
    last_capture: CaptureRows,
    arms: Arms,
    airborne: Airborne,
    inflight: VecDeque<Flight>,
    unsettled: residency::Copies,
    /// The windowed folds this fire's lanes make, `(window table, copies)`
    /// ([`Pools::fold_window_rows`]): planned as the fire is prepared,
    /// encoded after its forward in its own frame.
    #[allow(clippy::type_complexity)]
    window_folds: Vec<(usize, Vec<(u64, u64, u32, u32)>)>,
    /// Interior ring copies, encoded after the forward and before live folds.
    #[allow(clippy::type_complexity)]
    window_snapshots: Vec<(usize, Vec<(u64, u64, u32, u32)>)>,
    /// The boundary pages' fills from their ring pages, `(window table,
    /// (from, to) bytes, first row, rows)`: encoded before this fire's
    /// forward.
    #[allow(clippy::type_complexity)]
    window_fills: Vec<(usize, Vec<(u64, u64, u32, u32)>)>,
    /// The fire's windowed lanes so far, by the record each writes: a debug
    /// build's, held to one ring a record.
    window_lanes: Vec<(u64, rings::Composed, u32)>,
    /// Own-row pages this fire's lanes took of `Shell::own_top`.
    own_used: u32,
    /// The own-row chunks this fire's pages lie in, from the first: what
    /// it maps of `Shell::own_top`.
    own_reach: u32,
    /// The first ring piece (cow side) of each ring two lanes of this fire
    /// share.
    ring_shared: std::collections::HashSet<u32>,
    /// The own-row pages' chunks at the range's top, `(first, count)`: a
    /// windowed lane's rows past what its ring keeps for its queries, read
    /// as pages of the window slot each fire from these chunks.
    own_top: (u32, u32),
    landed: BTreeMap<u64, Vec<LaneRows>>,
    /// Steps let go before they landed ([`Shell::forget`]): their rows are
    /// dropped as they land rather than held.
    forgotten: std::collections::BTreeSet<u64>,
    host_rows: bool,
    rows_wanted: bool,
    nan_flags: Option<Buffer>,
    page_tables: usize,

    patch_seat: Option<crate::inputs::PatchSeat>,
    voxel_seat: Option<crate::inputs::VoxelSeat>,
    /// Each voxel input, by id.
    voxel_inputs: Vec<poem_exec::feeds::Seat>,
    /// The classes that read each of `voxel_inputs`.
    voxel_readers: Vec<poem_ir::ClassSet>,
    /// The token patch each class cuts its clips by, where it reads one.
    token_patches: Vec<Option<[u32; 3]>>,
    /// The classes whose passes read either grid of a clip.
    gridded: poem_ir::ClassSet,
    /// The classes whose passes read or fold a state row.
    stateful: poem_ir::ClassSet,
    patch_fold: u32,
    drops_patch_rows: bool,
    states_mrope: bool,
    /// Whether the trace reads each token row's last key.
    states_ends: bool,
    /// Whether the trace reads each token row's image mark.
    states_marks: bool,
    feeds: crate::feeds::Feeds,

    copies: bool,
    masked: poem_ir::ClassSet,
    wide: poem_ir::ClassSet,
    corrected: poem_ir::ClassSet,
    adapter_fact: Option<u32>,
    /// The adapters instances landed in `Adapter` slots, keyed by monotonic id
    /// so freed reloadable slots can never alias another adapter.
    landings: BTreeMap<u64, Landing>,
    active_landings: BTreeMap<u32, u64>,
    held_landing: BTreeMap<engine::InstanceId, u64>,
    next_landing: u64,
    held: Vec<u32>,
    programs: crate::program::Plane,
    /// Each set's written end as far as the fires admitted carried it,
    /// ahead of what the runtime states until they settle
    /// (`engine::extent`).
    written: engine::extent::Written,
    /// Optional host-bridged `comm` channel for cross-process / heterogeneous PP.
    host_comm: Option<std::sync::Arc<comm::HostBridge>>,
    /// Global rank of the `ControlPlan::Overlay` root (last PP stage's tp_rank 0).
    overlay_root: u32,
    /// Monotonic `MTLSharedEvent` ordering collective staging blits against compute.
    comm_event: Option<crate::device::ctx::CommSharedEvent>,
    /// Reusable shared staging buffer for `Collective::Recv` blits into the arena
    /// (`None` on `P=1` loads so zero extra bytes are allocated).
    comm_recv_staging: std::cell::RefCell<Option<Buffer>>,
    /// Reusable shared staging buffer for `Collective::Send` blits out of the arena
    /// (`None` on `P=1` loads so zero extra bytes are allocated).
    comm_send_staging: std::cell::RefCell<Option<Buffer>>,
    /// Shared staging a host-bridged collective (cross-host TP over `comm`)
    /// blits a private arena operand through.
    comm_coll_staging: std::cell::RefCell<Option<Buffer>>,
    /// The shared staging held fills' ids go through (`Run::fill_staged`).
    fill_staging: std::cell::RefCell<Option<Buffer>>,
    /// Host-bridged collectives run since last taken (each a host round
    /// trip: the device drained, the operand reduced over `comm`), and the
    /// fires that ran one, for the live tallies.
    host_bridged: std::cell::Cell<(u64, u64)>,
    /// Weight bytes fires read from the serving file into ring slots since
    /// last taken, for the live tallies.
    weights_read: std::cell::Cell<u64>,
    /// True when `resolve_step_control` already ran guest prologues for the next
    /// submitted step so `FrameShell::prepare` does not fire them twice.
    pre_resolved_prologues: bool,
    /// The prologues a step refused other lanes after they ran holds back
    /// for its retry ([`poem_exec::prologue::Held`]).
    prologues: poem_exec::prologue::Held,
    /// The tensor-parallel group this rank's collectives exchange through.
    #[cfg(target_vendor = "apple")]
    tp: Option<crate::tp::TpGroup>,
    /// This shard's tensor-parallel rank: where its band of a vocab-split
    /// table starts.
    tp_rank: u32,
}

/// The longest a load waits for the Neural Engine's programs.
const ANE_COMPILE_LIMIT: std::time::Duration = std::time::Duration::from_secs(20 * 60);

/// The weight shape kinds whose atoms a commit seats in its ring before it
/// reads them ([`Pools::ring_seat`]): a ring-filled load of any other kind is
/// refused at load.
const RING_SEATED: &[engine::chunk::WeightKind] = &[
    engine::chunk::WeightKind::Expert,
    engine::chunk::WeightKind::Rows,
];

impl Shell {
    /// Waits until every Neural Engine program this load would split work
    /// with has compiled, and refuses the load if the compiler refused one
    /// (after its retries): the Neural Engine's int8 share lands other bits
    /// than the GPU alone, so a load that served without a refused program
    /// would answer differently from one where it compiled. Every load that
    /// serves therefore serves the split the device profile states, for
    /// its whole life; a load the compiler will not take fails, to be
    /// retried or loaded with the work kept on the GPU (`kernel.ane.mlp =
    /// gpu`, `kernel.ane.projections = gpu` in the device profile).
    fn settle_ane(&self) -> Result<()> {
        let Some(ane) = &self.ane else {
            return Ok(());
        };
        let began = std::time::Instant::now();
        loop {
            match ane.compiled() {
                Some(Ok(())) => return Ok(()),
                Some(Err(why)) => {
                    return Err(Fault::Device {
                        call: "the Neural Engine compile",
                        why: format!(
                            "{why}, on every try: this load would serve the work that program \
                             takes on the GPU alone, which lands other bits than the split the \
                             device profile states, so it is refused rather than served \
                             differently. Load again, or keep the work on the GPU \
                             (`kernel.ane.mlp = gpu`, `kernel.ane.projections = gpu`)"
                        ),
                    });
                }
                None if began.elapsed() > ANE_COMPILE_LIMIT => {
                    return Err(Fault::Device {
                        call: "the Neural Engine compile",
                        why: format!(
                            "no answer in {} s: the load is refused rather than served with \
                             the split undecided",
                            ANE_COMPILE_LIMIT.as_secs()
                        ),
                    });
                }
                None => std::thread::sleep(std::time::Duration::from_millis(20)),
            }
        }
    }

    /// The weight cache (`store::streamed`): one cache a weight shape the
    /// recipe gives weights this engine streams, every atom read from its
    /// weight in place
    /// until the runtime names slots. None on a device whose queue keeps no
    /// residency set (the weights are then read whole, as before).
    fn weight_caches(
        device: &Context,
        handles: &Handles,
        weights: &mut Weights,
        trace: &Trace,
        recipe: &poem_compiler::chunk::ChunkRecipe,
    ) -> Result<Vec<crate::store::streamed::Cache>> {
        let shapes = crate::store::streamed::Shape::of(trace, recipe);
        if shapes.is_empty() || !device.hold_resident(std::iter::empty(), true)? {
            return Ok(Vec::new());
        }
        let mut caches = Vec::with_capacity(shapes.len());
        for mut shape in shapes {
            // A tensor-parallel rank's share of a plane the serving file
            // stores whole, in no one run of it, is filled an entry's runs at
            // a time into the cache's slots alone.
            for plane in &mut shape.planes {
                plane.share = weights.share(plane.param).cloned();
            }
            // A token-id table goes through the weight cache in every load,
            // as routed banks do: the decision, named.
            if shape.kind == engine::chunk::WeightKind::Rows {
                tracing::info!(
                    "table {} row-streamed, floor {} bytes ({} of {} blocks of {} rows)",
                    shape.name,
                    u64::from(shape.floor) * shape.slot_bytes,
                    shape.floor,
                    shape.count,
                    shape.planes.first().map_or(0, |plane| plane.piece_rows),
                );
            }
            let cache = crate::store::streamed::Cache::open(
                device,
                handles,
                shape,
                |param| match weights.table().0.get(param).copied().flatten() {
                    Some(crate::run::WeightRow::Dense(plane)) => Some(plane.buf),
                    Some(crate::run::WeightRow::Planes(bank)) => Some(bank.codes.buf),
                    None => None,
                },
                |param| weights.filed(param),
            )?;
            // The weights' own copies join the residency set only where a
            // miss reads them in place (`Shell::hold_weight_hosts`, once the
            // load has or has not seated them): a weight read out of the
            // serving file gets its window then.
            for (param, table) in cache.tables() {
                weights.read_through(param, table);
            }
            caches.push(cache);
        }
        Shell::bank_tables(weights, trace, &caches)?;
        Ok(caches)
    }

    /// Each quantized routed bank the caches stream reads its planes (codes,
    /// scales, zero points, its select's expert bias) through one
    /// `BankTable`, at its codes param.
    fn bank_tables(
        weights: &mut Weights,
        trace: &Trace,
        caches: &[crate::store::streamed::Cache],
    ) -> Result<()> {
        use crate::store::streamed::Streamed;
        let mut planes = BTreeMap::new();
        let mut rows = BTreeMap::new();
        for cache in caches {
            for (param, table) in cache.tables() {
                match table {
                    Streamed::Experts(table) => {
                        planes.insert(param, table);
                    }
                    Streamed::Rows(table) => {
                        rows.insert(param, table);
                    }
                    Streamed::Bank(_) | Streamed::BankRows(_) => {}
                }
            }
        }
        let named = |name: String| trace.params.iter().position(|p| p.name == name);
        // A quantized table's planes, a block of rows at a time.
        for (&codes, &table) in &rows {
            let Some(crate::run::WeightRow::Planes(_)) =
                weights.table().0.get(codes).copied().flatten()
            else {
                continue;
            };
            let name = &trace.params[codes].name;
            let plane = |suffix: &str| {
                named(format!("{name}{suffix}"))
                    .and_then(|p| rows.get(&p).copied())
                    .ok_or_else(|| Fault::Unbound {
                        what: format!(
                            "the `{suffix}` plane of streamed table `{name}`, which no cache streams"
                        ),
                    })
            };
            let (scales, biases) = (plane(poem_ir::SCALES)?, plane(poem_ir::BIASES)?);
            weights.read_through(
                codes,
                Streamed::BankRows(crate::kernels_metal::gather::BankRows {
                    codes: table.at,
                    scales: scales.at,
                    biases: biases.at,
                    block_rows: table.block_rows,
                    hits: table.hits.or(scales.hits).or(biases.hits),
                }),
            );
        }
        let weight_of = |id: ValueId| match trace.values.get(id.0 as usize).map(|d| &d.def) {
            Some(poem_ir::Def::Weight(w)) => Some(*w as usize),
            _ => None,
        };
        for (&codes, &table) in &planes {
            let Some(crate::run::WeightRow::Planes(_)) =
                weights.table().0.get(codes).copied().flatten()
            else {
                continue;
            };
            let name = &trace.params[codes].name;
            let missing = |what: &str| Fault::Unbound {
                what: format!(
                    "the {what} of streamed routed bank `{name}`, which no cache streams"
                ),
            };
            let at = |param: Option<usize>,
                      what: &str|
             -> Result<Option<crate::kernels_metal::Tensor>> {
                param
                    .map(|p| planes.get(&p).map(|t| t.at).ok_or_else(|| missing(what)))
                    .transpose()
            };
            let scales = at(
                Some(named(format!("{name}{}", poem_ir::SCALES)).ok_or_else(|| missing("scales"))?),
                "scales",
            )?
            .ok_or_else(|| missing("scales"))?;
            let biases = at(named(format!("{name}{}", poem_ir::BIASES)), "zero points")?;
            let bias = trace.nodes.iter().find_map(|node| match &node.op {
                Operation::Linear(poem_ir::Linear::IndexedMatmul {
                    bank,
                    bias: Some(bias),
                    ..
                }) if weight_of(*bank) == Some(codes) => weight_of(*bias),
                _ => None,
            });
            let bias = at(bias, "expert bias")?;
            let hits = [
                Some(codes),
                named(format!("{name}{}", poem_ir::SCALES)),
                named(format!("{name}{}", poem_ir::BIASES)),
            ]
            .into_iter()
            .flatten()
            .find_map(|p| planes.get(&p).and_then(|t| t.hits));
            weights.read_through(
                codes,
                Streamed::Bank(crate::kernels_metal::linear::moe::BankTable {
                    codes: table.at,
                    scales,
                    biases,
                    bias,
                    pieces: table.pieces,
                    piece_rows: table.piece_rows,
                    hits,
                }),
            );
        }
        Ok(())
    }

    pub fn load(boot: Boot<'_>) -> Result<Shell> {
        Self::prepare(boot)?.load()
    }

    /// The part of a load that places no memory: the device bound, the chip
    /// measured, the trace fused for it and its axes compiled. Apart so the
    /// residency check can price the arena scratch the compile reserves before
    /// it chooses which weights stay resident.
    pub fn prepare(boot: Boot<'_>) -> Result<PreparedLoad<'_>> {
        let boot = Boot {
            trace: poem_exec::a16(boot.trace),
            ..boot
        };
        crate::dispatch::admit(&boot.trace)?;
        // Diffusion and conditioning activations leave the fp16 range.
        let wide_range = boot
            .trace
            .values
            .iter()
            .any(|decl| matches!(&decl.def, poem_ir::Def::Input(RuntimeInput::Guest { .. })));
        let device = Context::bind()?;
        let load_memory = device.load_memory();
        let perf_cores = crate::chip::perf_cores();
        let measured = crate::chip::measured(&device, perf_cores);
        let (chip, chip_report) =
            crate::chip::resolve_keyed(device.name(), &measured, boot.profiles.as_deref());
        crate::chip::tell_untuned(device.name(), &chip_report);
        // A device whose profile lacks the roofline's constants measures
        // them here, before ready, and keeps them in the user's profile.
        let chip = crate::rates::at_load(
            &device,
            chip,
            &measured,
            boot.profiles.as_deref(),
            None,
            boot.measure,
        )
        .map_err(|why| Fault::Device {
            call: "rates at load",
            why,
        })?;
        // The device measures `kernel.dense` here over the model's shapes,
        // once: kept under the profiles and read back by later loads of the
        // same shapes on the same kernels, over the profile's own ladder.
        let mut chip = crate::tune::dense::at_load(
            &device,
            chip,
            boot.profiles.as_deref(),
            boot.contract,
            boot.measure,
        )
        .map_err(|why| Fault::Device {
            call: "kernel.dense at load",
            why,
        })?;
        if chip
            .ladder::<crate::kernels_metal::tuning::Qmm>()
            .values()
            .any(|q| !q.runs_on(device.family()))
        {
            return Err(Fault::Param {
                name: "kernel.qmm".to_string(),
                why: "names the staged tile, which answers right only on an Apple10 GPU",
            });
        }
        // A profile that picks a prompt's gated-delta scan by measurement
        // reads each of the model's head shapes' two scans here, as the
        // dense curves: stored, committed, or timed now, before anything is
        // placed (their buffers are gone by the time the load's own are
        // laid), and kept under the profiles.
        let gdn_costs = crate::tune::gdn::at_load(
            &device,
            &mut chip,
            boot.profiles.as_deref(),
            &gdn_shapes(&boot.trace),
            boot.measure,
        );
        let tuning = crate::kernels_metal::Tuning::new(chip.clone(), wide_range, device.cores())
            .with_family(device.family());
        for (shape, costs) in gdn_costs {
            tuning.set_gdn_costs(shape, costs);
        }
        let catalog = kernels(&chip);
        let boot = Boot {
            trace: fused(boot.trace, &catalog),
            ..boot
        };
        // A weight the deployment stores interleaved for its gated unit is
        // read in that order only by the unit: a profile that turns the unit
        // off would read its rows misplaced.
        if let Some((name, at)) = poem_compiler::interleave::misread(&boot.trace, &catalog) {
            return Err(Fault::Param {
                name: format!("{name} (node {at})"),
                why: "is stored with its gate and up rows interleaved for `fused.matmul_glu`, \
                      and this load's catalog leaves it to another kernel: keep \
                      `fuse.matmul_glu` on in the device profile",
            });
        }
        // What the device holds for this process before the load places
        // anything: the context, queues and libraries (`outside`).
        let outside = device.allocated();
        let keepalive = if crate::keepalive::KeepAlive::wanted()
            && *chip.get::<crate::chip::KeepAliveSpin>() == crate::chip::KeepAliveSpin::Spin
        {
            Some(crate::keepalive::KeepAlive::start(&device)?)
        } else {
            None
        };

        let profile = boot.profile.clone().unwrap_or_else(|| {
            DeviceProfile::of(
                &chip,
                crate::chip::pricing_cores(&chip, device.cores()),
                &[],
                &[],
            )
        });
        let budgets = {
            let base = match boot.patches.clone() {
                None => Budgets::of(boot.budget.clone()),
                Some(ladder) => Budgets::of(boot.budget.clone()).with_patches(ladder),
            };
            match boot.voxels.clone() {
                None => base,
                Some(ladder) => base.with_voxels(ladder),
            }
        };
        let compiled = compile_axes(&boot.trace, &budgets, &profile)?;
        Ok(PreparedLoad {
            boot,
            device,
            chip,
            tuning,
            outside,
            load_memory,
            keepalive,
            budgets: budgets.clone(),
            compiled,
            profile,
            placed: None,
            ruled: None,
            ane_cache: None,
            addressing: Addressing::Seats,
            prepared: budgets,
        })
    }
}

/// The fused kernels a load under `chip` runs.
pub(crate) fn kernels(chip: &profile::Profile) -> poem_compiler::fuse::select::CompiledCatalog {
    if poem_compiler::kernels::reference_floor_enabled() {
        poem_compiler::kernels::empty_catalog()
    } else {
        poem_compiler::fuse::flags::on(chip, &crate::catalog())
    }
}

/// `trace` with what `catalog` fuses of it fused.
pub(crate) fn fused(
    trace: poem_ir::Trace,
    catalog: &poem_compiler::fuse::select::CompiledCatalog,
) -> poem_ir::Trace {
    poem_compiler::fuse::select::annotate_specs(trace, catalog, &std::collections::BTreeMap::new())
}

/// Sets each cache's floor to the one `recipe` states for its shape: the
/// rows one fire of the load's ruled top reads. A shape `recipe` lays out
/// otherwise (its slot or atoms moved) keeps the floor it was placed with.
fn refloor_caches(
    caches: &mut [crate::store::streamed::Cache],
    trace: &Trace,
    recipe: &poem_compiler::chunk::ChunkRecipe,
) {
    let shapes = crate::store::streamed::Shape::of(trace, recipe);
    for cache in caches {
        let Some(now) = shapes.iter().find(|shape| shape.id == cache.shape.id) else {
            continue;
        };
        if now.kind == cache.shape.kind
            && now.slot_bytes == cache.shape.slot_bytes
            && now.count == cache.shape.count
            && now.floor != cache.shape.floor
        {
            tracing::info!(
                "{}: floor {} slots at the ruled top, {} as asked",
                cache.shape.name,
                now.floor,
                cache.shape.floor
            );
            cache.shape.floor = now.floor;
        }
    }
}

/// What a load placed before its top rung is ruled, which a load narrowed
/// to the ruled top keeps: the weights do not depend on the fire's size.
struct Placed {
    handles: Handles,
    weights: Weights,
    ane: Option<crate::ane::Ane>,
    recipe: poem_compiler::chunk::ChunkRecipe,
    weight_caches: Vec<crate::store::streamed::Cache>,
}

/// How a load's lanes name their pool slots. Set by the constructor that
/// places the load, never by its configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Addressing {
    /// The runtime's slot refs, and nothing else: the pool lays no seat runs
    /// (every chunk past the null chunk and the tables is the runtime's to
    /// name), and a seat-addressed lane is refused by name. A served load.
    Refs,
    /// The direct-firing harness ([`PreparedLoad::load`], [`Shell::load`]):
    /// a caller with no runtime fires seat-addressed lanes, seat `s` taking
    /// its own runs of list and fixed slots laid in the lowest chunks.
    Seats,
}

/// A load compiled and not yet placed; [`PreparedLoad::load`] places it for
/// the direct-firing harness, [`PreparedLoad::load_for_runtime`] for a
/// runtime naming slot refs.
pub struct PreparedLoad<'a> {
    boot: Boot<'a>,
    device: Context,
    chip: profile::Profile,
    tuning: crate::kernels_metal::Tuning,
    /// What the device held for this process before the load.
    outside: u64,
    /// What the load may take of the GPU, read once as it began.
    load_memory: crate::device::ctx::LoadMemory,
    keepalive: Option<crate::keepalive::KeepAlive>,
    budgets: Budgets,
    compiled: CompiledModel,
    /// What the axes are compiled under, so a load narrowed to its ruled
    /// top compiles them again.
    profile: DeviceProfile,
    placed: Option<Placed>,
    /// The top rung the ruling picked, once this load is laid at it.
    ruled: Option<engine::load::TopRung>,
    /// Where the Neural Engine keeps its compiled programs
    /// ([`DeviceBoot::cache`](crate::DeviceBoot::cache)).
    ane_cache: Option<std::path::PathBuf>,
    addressing: Addressing,
    /// The budgets as prepared, before a ruled top narrowed them: what a
    /// load laid again at a shortened context starts from.
    prepared: Budgets,
}

/// The classes a load's compiled regions run masked, wide (a prompt that
/// attends both ways) and LoRA-corrected.
struct Classes {
    masked: poem_ir::ClassSet,
    wide: poem_ir::ClassSet,
    corrected: poem_ir::ClassSet,
}

impl Classes {
    fn of(trace: &Trace, compiled: &CompiledModel) -> Result<Classes> {
        // An arm applies the fire's masks where its attention reads them and
        // its kernels read each row's word: the paged prefill, and the paged
        // decode (its plain, split, mma and q8 kernels read the word once a
        // row, and a key's bit only past the lane's boundary). A selection's
        // or a bias's arm reads none.
        let masked = classes_running(trace, compiled, |op| {
            matches!(
                op,
                Operation::Attn(poem_ir::Attn::Paged {
                    mask: Some(_),
                    selection: None,
                    bias: None,
                    selected: None,
                    rel: None,
                    ..
                })
            )
        });
        let wide = classes_running(trace, compiled, |op| {
            matches!(
                op,
                Operation::Attn(poem_ir::Attn::Paged { causal: false, .. })
            )
        });
        // Mask bits are staged per lane with causality baked in, unclipped
        // for a wide class: a causal masked prefill there would see future
        // keys.
        let causal_masked = classes_running(trace, compiled, |op| {
            matches!(
                op,
                Operation::Attn(poem_ir::Attn::Paged {
                    mask: Some(_),
                    causal: true,
                    ..
                })
            )
        });
        if let Some(class) = wide.iter().find(|&class| causal_masked.contains(class)) {
            return Err(Fault::Recipe(format!(
                "class {class} attends both ways under one mask"
            )));
        }
        let corrected = classes_running(trace, compiled, |op| {
            use poem_ir::{BankKind, Def, Operands, RuntimeInput};
            let mut ins = Vec::new();
            op.inputs(&mut ins);
            ins.iter()
                .any(|v| match trace.values.get(v.0 as usize).map(|d| &d.def) {
                    Some(Def::Input(RuntimeInput::AdapterRoutes)) => true,
                    Some(Def::Bank(b)) => trace
                        .banks
                        .get(*b as usize)
                        .is_some_and(|bank| bank.kind == BankKind::Adapter),
                    _ => false,
                })
        });
        Ok(Classes {
            masked,
            wide,
            corrected,
        })
    }
}

/// The classes of every compiled region one of whose nodes `runs`.
fn classes_running(
    trace: &Trace,
    compiled: &CompiledModel,
    runs: impl Fn(&Operation) -> bool,
) -> poem_ir::ClassSet {
    let mut classes = poem_ir::ClassSet::default();
    for region in compiled.template() {
        let any = region.nodes.clone().any(|node| {
            trace
                .nodes
                .get(node as usize)
                .is_some_and(|node| runs(&node.op))
        });
        if any {
            for class in region.mask.iter() {
                classes.insert(class);
            }
        }
    }
    classes
}

/// The widest plane of an adapter a program brings to `boot`'s load: 0 where
/// none comes. (Those the load serves lie in a buffer of their own.)
fn brought_plane(boot: &Boot<'_>) -> u64 {
    match boot.residency.brings_adapters() {
        true => crate::chunks::widest_adapter_plane(&boot.trace),
        false => 0,
    }
}

/// The on-device Metal recipe `boot`'s load lays its pool by.
fn recipe_of(boot: &Boot<'_>, budgets: &Budgets) -> Result<poem_compiler::chunk::ChunkRecipe> {
    crate::chunks::recipe_near(
        &boot.trace,
        budgets,
        boot.residency.chunk_bytes(),
        brought_plane(boot),
    )
}

/// The weights a load places once, whatever rung it lays: read, repacked
/// for this chip, the Neural Engine's programs, the chunk recipe and the
/// row caches of the weights streamed.
fn place_weights(
    device: &Context,
    chip: &profile::Profile,
    boot: &Boot<'_>,
    budgets: &Budgets,
    ane_cache: Option<&Path>,
) -> Result<Placed> {
    let handles = Handles::new();
    let mut weights = Weights::resident(
        device,
        &handles,
        &boot.trace,
        boot.contract,
        boot.checkpoint,
        &boot.residency,
    )?;
    weights.decode_absorbed(device, &handles, &boot.trace)?;
    weights.relabel_conv_weights(device, &handles, &boot.trace)?;
    weights.repack_mpp(
        device,
        &handles,
        &boot.trace,
        *chip.get::<crate::chip::WeightsLayout>(),
    )?;
    let ane = crate::ane::load(device, &handles, &boot.trace, &weights, chip, ane_cache)
        .unwrap_or_else(|why| {
            tracing::info!("the Neural Engine stays out of this load: {why}");
            None
        });
    // The compiler's on-device Metal recipe is the one layout source: the
    // chunk, the list slot (its tokens are the kv page size), where
    // every fixed row's pieces lie in a record, and the weight slots.
    let recipe = recipe_of(boot, budgets)?;
    let weight_caches = if boot.residency.whole_weights() || boot.residency.unclaimed_weights() {
        Vec::new()
    } else {
        Shell::weight_caches(device, &handles, &mut weights, &boot.trace, &recipe)?
    };
    // A weight kept apart that no cache takes is read whole, in place.
    let claimed: std::collections::BTreeSet<usize> = weight_caches
        .iter()
        .flat_map(|cache| cache.shape.planes.iter().map(|plane| plane.param))
        .collect();
    weights.open_unclaimed(device, &handles, &boot.trace, &claimed, false)?;
    // The banks' tables are laid with the pool; their handles are minted
    // here, among the ones every fire keeps.
    weights.mint_banks(device, &handles)?;
    weights.serve_adapters(device, boot.residency.adapters())?;
    handles.seal();
    Ok(Placed {
        handles,
        weights,
        ane,
        recipe,
        weight_caches,
    })
}

/// Each rung's rs scratch: a fire of the rung's tokens and lanes replays its
/// own rows and the rows its lanes carry in, which the contract holds to the
/// rung's tokens summed over the lanes ([`engine::fire::rung_holds`]): its
/// own rows and as many again. None without recurrent state.
fn rs_rooms(
    rungs: &[(u32, poem_compiler::ArenaMap)],
    rs_layout: Option<&crate::rs::Layout>,
    rows: &crate::store::Rows,
    budget: &Budget,
) -> Vec<u64> {
    rungs
        .iter()
        .map(|(tokens, _)| match (rs_layout, &rows.rs) {
            (Some(layout), Some(_)) => {
                let lanes = (*tokens).min(budget.max_lanes).max(1);
                let own = (*tokens).min(budget.max_tokens);
                // Its own rows and, counted toward the rung, as many
                // carried in: what every fire of it is checked against.
                crate::rs::Seat::scratch_bytes(layout, crate::rs::scratch_rows(own, *tokens), lanes)
            }
            _ => 0,
        })
        .collect()
}

/// A windowed load's own-row pages (`rings::compose`): a fire's own rows
/// past what its ring keeps for its queries lie in window-slot pages at the
/// range's very top, whole chunks every rung's carve holds, so the page grid
/// runs from each chunk's start. As many as the chosen rung's rows take, two
/// boundary pages per lane that takes any; and a chunk past them for the
/// scratch page a fold-less lane names. On a load that can snapshot, even a
/// fire of short lanes can stage pages for every lane. None on a load
/// without a ring.
///
/// One fire's worth, however many frames are in flight: only the GPU
/// touches an own page (the fire's boundary fills, its kv writes and reads,
/// its fold), each in its fire's frame, and the frames run in queue order
/// over the pool they share, so a fire's fills land after the fold of the
/// fire before it has read the pages, as a ring's fold lands before the
/// next fire reads the ring. Staging the next fire writes none of them.
pub(crate) fn own_row_chunks(
    rows: &crate::store::Rows,
    tokens: u32,
    max_lanes: u32,
    snapshots: bool,
) -> u32 {
    match (&rows.ring, rows.windows.first()) {
        (Some(_), Some(window)) if window.bytes > 0 => {
            let page = window.tokens.max(1);
            let per_chunk = (rows.chunk_bytes / window.bytes).max(1);
            let tokens = u64::from(tokens);
            let ring = crate::chunks::MetalRing::rows(window.rows, page);
            let past = if snapshots {
                1
            } else {
                u64::from(ring.saturating_sub(window.rows)) + 2
            };
            let lanes = (tokens / past).min(u64::from(max_lanes));
            let pages = tokens.div_ceil(u64::from(page)) + 2 * lanes;
            u32::try_from(pages.div_ceil(per_chunk) + 1).unwrap_or(u32::MAX)
        }
        _ => 0,
    }
}

/// Whether a held load reads its token-id tables in place rather than
/// seating them in its pool: where the pool, `seated` chunks with them, spans
/// more than one buffer of `per_buffer` chunks and, `in_place` chunks
/// without them, spans one. A pool whose kv alone spans several buffers is
/// multi-part either way, and seats them; so does one that cannot be laid
/// without them (`None`).
#[must_use]
pub(crate) fn tables_in_place(seated: u32, in_place: Option<u32>, per_buffer: u32) -> bool {
    let parts = |chunks: u32| chunks.div_ceil(per_buffer.max(1));
    parts(seated) > 1 && in_place.is_some_and(|chunks| parts(chunks) <= 1)
}

/// What sizes a load's chunk pool: the room it fills, the activation span
/// and the engine's tables beside its state, and how many chunks one buffer
/// of the device binds.
struct PoolRoom<'r> {
    rows: &'r crate::store::Rows,
    /// Each rung's tokens and its activation chunks.
    act: &'r [(u32, u32)],
    page_size: u32,
    context: u32,
    /// Whether `context` is the model's declared one, shortened to the
    /// longest whose one working set the room holds (`ContextRule::Fits`).
    fits: bool,
    slots: u32,
    /// The bytes the pool may fill: the stated kv budget, else what the
    /// accounting leaves. The row-streamed tables' blocks come out of this
    /// room as the runtime names them; their own copies are counted in the
    /// weights until a held set gives them back.
    room: u64,
    span: u32,
    tables_chunks: u32,
    part_chunks: u32,
    part_cap: u64,
    parts_bound: usize,
    addressing: Addressing,
    can_ring: bool,
    adapter_plane: u64,
}

impl PoolRoom<'_> {
    fn paging(&self, context: u32, pages: u64) -> Result<Paging> {
        Ok(Paging::of(self.page_size, context, self.slots, pages)?)
    }

    /// [`PoolRoom::lay_at`] at the context; a fitted one, where the room
    /// does not hold one working set at it, at the longest in whole pages
    /// whose working set it holds.
    fn lay(&self) -> Result<(Paging, u64, Layout)> {
        let short = |fault: &Fault| matches!(fault, Fault::FitShort(_) | Fault::DoesNotFit { .. });
        match self.lay_at(self.context) {
            Err(fault) if self.fits && short(&fault) => {
                let page = self.page_size.max(1);
                // `lo` pages lay (0: none known to), `hi` do not.
                let (mut lo, mut hi, mut laid) = (0u32, self.context.div_ceil(page), None);
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    match self.lay_at(mid * page) {
                        Ok(at) => (lo, laid) = (mid, Some(at)),
                        Err(fault) if short(&fault) => hi = mid,
                        Err(other) => return Err(other),
                    }
                }
                laid.ok_or(fault)
            }
            laid => laid,
        }
    }

    /// One chunk pool holds every kv page and every record (the rs buffer's
    /// rows inside it), in what the room holds of whole chunks, and the
    /// activation span above them: its paging, the state's bytes and its
    /// layout.
    fn lay_at(&self, context: u32) -> Result<(Paging, u64, Layout)> {
        let (span, tables_chunks) = (self.span, self.tables_chunks);
        let seated = self.paging(context, 1)?;
        let bytes = [self.rows.list_bytes, self.rows.fixed_bytes];
        let chunk = self.rows.chunk_bytes;
        // Direct callers seat window slots for the context, at least enough
        // for the ring (`Pools::window_seat_ring`). Refs have no seat runs.
        let window_pages: Vec<u32> = self
            .rows
            .windows
            .iter()
            .map(|w| match self.addressing {
                Addressing::Refs => 0,
                Addressing::Seats => Layout::window_seat_pages(
                    seated.context(),
                    w.rows,
                    w.tokens,
                    self.rows.ring.is_some(),
                ),
            })
            .collect();
        let least = match self.addressing {
            Addressing::Refs => self.rows.sequence_chunks(seated),
            Addressing::Seats => self.rows.least_chunks(seated.pages_per_slot, &window_pages),
        };
        let total = engine::chunk::fit(self.room, chunk, 0, least)
            .map_err(Fault::FitShort)?
            .saturating_add(span)
            .saturating_add(tables_chunks);
        // The range spans as many buffers as it takes, each as many
        // whole segments as one buffer binds; the span lies in the last.
        let per = self.part_chunks;
        if per < span {
            return Err(Fault::Residency(format!(
                "one fire's activation takes {span} chunks of {chunk} bytes, and one \
                 buffer of this device binds {per} ({} MiB): the activation lies in one",
                self.part_cap >> 20
            )));
        }
        let mut total = total;
        // Each buffer maps whole tiles of its own length, past its share
        // of the range where its chunks do not end on a tile: the room
        // the range fills holds that too, so the range gives up as many
        // chunks as it takes (fewer chunks map no more).
        let slack = crate::store::pool::mapped_bytes(chunk, total, per)
            .saturating_sub(chunk * u64::from(total));
        total =
            total.saturating_sub(u32::try_from(slack.div_ceil(chunk.max(1))).unwrap_or(u32::MAX));
        let seg = crate::store::pool::segment_chunks(chunk);
        // The last buffer holds the span: a leftover too small for it
        // goes, at most one span and segment of state.
        let left = total % per;
        if total > per && left != 0 && left < span.saturating_add(seg) {
            total -= left;
        }
        // State lies under the span's first segment ([`pool::top_first`]):
        // the bottom the pool commits and admits ends there, not at the
        // span's first chunk.
        let bottom = crate::store::pool::top_first(total, seg, span);
        if bottom < least.saturating_add(tables_chunks) {
            let needed = least.saturating_add(span).saturating_add(tables_chunks);
            return Err(Fault::DoesNotFit {
                needed: chunk.saturating_mul(u64::from(needed)),
                room: chunk.saturating_mul(u64::from(total)),
                why: format!(
                    "one working set takes {least} chunks of {chunk} bytes beside the \
                     tables' {tables_chunks}, and the room holds {bottom} under the \
                     activation's {span} (whole segments of {seg}) once the buffers' whole \
                     tiles ({slack} bytes past the range) are counted"
                ),
            });
        }
        if total.div_ceil(per) as usize > self.parts_bound {
            return Err(Fault::Residency(format!(
                "the pool's {total} chunks of {chunk} bytes take {} buffers, and the \
                 tables run was sized for {}",
                self.parts_bound,
                total.div_ceil(per)
            )));
        }
        let seats = match self.addressing {
            Addressing::Refs => 0,
            Addressing::Seats => self.slots,
        };
        let mut layout = Layout::new(
            chunk,
            total,
            crate::store::pool::segment_chunks(chunk),
            self.page_size,
            bytes,
            self.rows.pieces,
            seats,
            seated.pages_per_slot,
        )?
        // A load windowed in every kv row pages its lanes by a kv list of
        // no bytes beside the rings.
        .paged_beside_rings(poem_compiler::chunk::BesideRings::of(
            self.rows.beside_rings,
            u64::from(self.slots) * u64::from(seated.pages_per_slot),
            total,
            seats.saturating_mul(seated.pages_per_slot),
        ))
        .with_tables(tables_chunks)
        .with_adapter(self.adapter_plane)?;
        for (window, pages) in self.rows.windows.iter().zip(&window_pages) {
            layout = layout.with_window(window.bytes, window.rows, window.tokens, *pages)?;
        }
        if let Some(ring) = &self.rows.ring {
            layout = layout.with_ring(ring.pieces);
        }
        let mut layout = layout
            .with_rs(
                self.rows.rs.as_ref().map_or(0, |rs| rs.bytes),
                self.rows.rs.as_ref().map_or(0, |rs| rs.tokens),
                seated.pages_per_slot,
            )?
            .with_act(self.act)?;
        if self.addressing == Addressing::Refs && self.can_ring {
            layout.state_floor = least;
        }
        let pages = u64::from(layout.list.map_or(0, |list| list.per_chunk)) * u64::from(total);
        // The state's bytes: the span above them is the fire's, which
        // the accounting already counts.
        // Each buffer maps whole tiles of its own length: what the
        // buffers map past the range's bytes is state memory the load
        // admits as well.
        let tiles = crate::store::pool::mapped_bytes(chunk, total, per)
            .saturating_sub(chunk * u64::from(total));
        Ok((
            self.paging(context, pages)?,
            chunk * u64::from(total - span - tables_chunks) + tiles,
            layout,
        ))
    }
}

impl PreparedLoad<'_> {
    /// The scratch the compiled axes reserve, which the load wires beside the
    /// weights and the kv pool.
    #[must_use]
    pub fn arena_bytes(&self) -> u64 {
        self.compiled.arena.bytes
    }

    /// The weight residency this load places, once priced with the scratch.
    pub fn set_residency(&mut self, residency: Plan) {
        self.boot.residency = residency;
    }

    /// Where the Neural Engine keeps its compiled programs: pie's engine
    /// cache ([`DeviceBoot::cache`](crate::DeviceBoot::cache)).
    pub fn set_ane_cache(&mut self, cache: Option<std::path::PathBuf>) {
        self.ane_cache = cache;
    }

    /// Places the load for a runtime that names every slot by ref: no seat
    /// runs, and a seat-addressed lane refused ([`Addressing::Refs`]).
    pub fn load_for_runtime(mut self) -> Result<Shell> {
        self.addressing = Addressing::Refs;
        self.load()
    }

    /// Places the load for the direct-firing harness ([`Addressing::Seats`]),
    /// or as [`Self::load_for_runtime`] set it.
    pub fn load(self) -> Result<Shell> {
        let PreparedLoad {
            boot,
            device,
            chip,
            tuning,
            outside,
            load_memory,
            keepalive,
            mut budgets,
            compiled,
            profile,
            placed,
            ruled,
            ane_cache,
            addressing,
            prepared,
        } = self;
        let mut boot = boot;

        let facts = kv::probe(&boot.trace)?;
        crate::window::no_schedule_straddles_its_readers(&boot.trace, &compiled)?;
        let token_patches = poem_exec::feeds::token_patches(&boot.trace, &compiled.classes);
        let gridded = pipelines::gridded(&boot.trace, &compiled.classes);
        let stateful = poem_exec::feeds::classes_reading(&boot.trace, &compiled, |def| {
            matches!(def, poem_ir::Def::Cache(row) if matches!(
                boot.trace.caches.get(*row as usize),
                Some(poem_ir::CacheRow::State { .. })
            ))
        });

        let Classes {
            masked,
            wide,
            corrected,
        } = Classes::of(&boot.trace, &compiled)?;

        let Placed {
            handles,
            mut weights,
            ane,
            recipe,
            mut weight_caches,
        } = match placed {
            Some(placed) => placed,
            None => place_weights(&device, &chip, &boot, &budgets, ane_cache.as_deref())?,
        };
        // Narrowed to the ruled top, the weights stay where they were placed,
        // but a cache's floor is the rows one fire reads: the fire the load
        // now serves, not the one it asked before the top was ruled. A token
        // table's floor (and ring, and its share of the pool's loan) grows
        // with the fire's tokens.
        if ruled.is_some() {
            let narrowed = recipe_of(&boot, &budgets)?;
            refloor_caches(&mut weight_caches, &boot.trace, &narrowed);
        }

        // The kv pool and the recurrent-state buffers beside it: both are
        // wired for the life of the load, in what the device's measured
        // capacity leaves once the model's bytes and one fire's are placed.
        // A stated `kv_budget` is its bytes; none takes all of the room.
        // Its work area holds the lanes that fill the device in the kernels
        // reading it: the device's full-rate workgroups, its cores times the
        // workgroups a core holds at once as its profile measures them
        // (`engine::roofline::Constants::full_rate_workgroups`).
        let full_rate = chip
            .rates()
            .workgroups_per_core
            .zip(device.cores())
            .map(|(per, cores)| per * f64::from(cores.max(1)));
        let rs_layout = crate::rs::Layout::read(&boot.trace)?
            .map(|layout| layout.with_work_lanes(full_rate))
            .map(std::sync::Arc::new);
        if let Some(layout) = rs_layout.as_deref()
            && let Some(lanes) = layout.work_lanes
        {
            tracing::info!(
                lanes,
                full_rate,
                groups_a_lane = layout.work_lane_groups,
                "metal: the recurrent work area holds a lane group"
            );
        }
        let rows = crate::store::Rows::plan(&boot.trace, &recipe, &facts, rs_layout.as_deref())?;
        let page_size = rows.page_size(boot.page_size);
        let paging_at = |pages: u64, slots: u32| Paging::of(page_size, boot.context, slots, pages);
        // A profile that asks for the MPP prompt kernel where this load's
        // pages can never take it says so once, with the form that runs: a
        // silent fall-through had the M5's prompts read as tensor-op ones.
        if tuning.sdpa_mpp() {
            let widths: std::collections::BTreeSet<u32> = facts
                .rows
                .iter()
                .flatten()
                .map(|row| row.head_dim)
                .collect();
            for head_dim in widths {
                let form = crate::kernels_metal::attn::arbiter::prefill_form(
                    head_dim,
                    i32::try_from(page_size).unwrap_or(i32::MAX),
                    &tuning,
                );
                if form != crate::kernels_metal::attn::arbiter::PrefillForm::Mpp {
                    tracing::info!(
                        head_dim,
                        page_size,
                        runs = ?form,
                        "the profile asks sdpa.prefill = mpp; this load's kv pages are \
                         {page_size} tokens and mpp serves pages of {:?} tokens and heads \
                         of 64, 128 and 256: {head_dim}-wide prompt attention runs {form:?}",
                        crate::kernels_metal::attn::arbiter::MPP_PAGE_SIZES
                    );
                }
            }
        }
        // The fire's buffers a load places beside the weights, reserved
        // before the pool so the pool is sized by what they leave: they read
        // a seat's pages, never the pool's whole count.
        let seated_paging = paging_at(1, boot.slots)?;
        let bands: Vec<u32> = if rows.bands.is_empty() {
            vec![1]
        } else {
            rows.bands
                .iter()
                .map(|band| u32::try_from(band.len()).unwrap_or(u32::MAX))
                .collect()
        };
        // A table names a lane's pages of the context, or, of a set that
        // outlives it, those its window and a fire reach, the pages of either
        // list left out before them in the widest's steps.
        let step = (rows.windows.iter()).fold(page_size, |step, w| step.max(w.tokens));
        let outlived = (crate::store::kv::sliding(&boot.trace).filter(|window| window.outlives))
            .map_or(0, |window| {
                window.tokens + boot.budget.max_tokens + 2 * step
            });
        let window_pages_per_slot = (rows.windows.iter())
            .map(|w| {
                seated_paging
                    .context()
                    .max(outlived)
                    .div_ceil(w.tokens.max(1))
            })
            .chain([outlived.div_ceil(page_size.max(1))])
            .max()
            .unwrap_or(0);
        let page_tables = rows.tables.len();
        let arms = boot.runahead.frames().max(1);
        let gathers = fallback::gathers(&boot.trace, &compiled, crate::window::CARRIES);
        let patch_seat = boot.patches.as_ref().and_then(|ladder| {
            boot.trace.values.iter().find_map(|decl| {
                let (poem_ir::Def::Input(RuntimeInput::Patches), Ty::Tensor { shape, dtype }) =
                    (&decl.def, &decl.ty)
                else {
                    return None;
                };
                let width: u64 = shape
                    .iter()
                    .skip(1)
                    .map(|dim| match dim {
                        poem_ir::Dim::Const(n) => *n,
                        _ => 1,
                    })
                    .product();
                let element = poem_compiler::arena::elem_bytes(*dtype).unwrap_or(0);
                Some(crate::inputs::PatchSeat {
                    rows: u64::from(ladder.max_patches),
                    row_bytes: width * element,
                    images: u64::from(ladder.max_images),
                    dtype: *dtype,
                })
            })
        });
        let states_mrope = declared_width(&boot.trace, RuntimeInput::MropePositions) > 0;
        let states_ends = (boot.trace.values.iter())
            .any(|decl| matches!(decl.def, poem_ir::Def::Input(RuntimeInput::PictureEnds)));
        let states_marks = (boot.trace.values.iter())
            .any(|decl| matches!(decl.def, poem_ir::Def::Input(RuntimeInput::ImageMarks)));

        let patch_fold = patch_fold(&boot.trace);
        let drops_patch_rows = boot
            .trace
            .nodes
            .iter()
            .any(|node| matches!(node.op, Operation::Gather(Gather::ScatterLiveRows { .. })));
        let feeds = crate::feeds::Feeds::of(&boot.trace, &compiled);
        if let Some(unlanded) = feeds.unlanded.first() {
            return Err(Fault::Program {
                at: "serve::load",
                why: format!(
                    "value {} merges an arm this shell cannot land — not a lane or row guest \
                     input, or a guard that is not a conjunction of facts — and the merged column would \
                     carry the last fire's bytes for that arm's lanes",
                    unlanded.0
                ),
            });
        }
        let seats = feeds.seats();
        // Each voxel input, by id: staged at its own width and element.
        let voxel_inputs = poem_exec::feeds::voxel_inputs(&boot.trace);
        let voxel_readers = (voxel_inputs.iter())
            .map(|input| {
                poem_exec::feeds::classes_reading(&boot.trace, &compiled, |def| {
                    matches!(def, poem_ir::Def::Input(RuntimeInput::Guest { id, .. }) if *id == input.id)
                })
            })
            .collect();
        let voxel_seat = boot.voxels.as_ref().map(|ladder| crate::inputs::VoxelSeat {
            rows: u64::from(ladder.max_voxels),
            clips: u64::from(ladder.max_clips),
            token_patch: boot.trace.values.iter().find_map(|decl| match decl.def {
                poem_ir::Def::Input(RuntimeInput::TokenGrid { p }) => Some(p),
                _ => None,
            }),
        });
        let clip_rows = crate::voxels::clip_rows(&boot.trace, &compiled);
        let seated = crate::voxels::seats(&boot.trace, &compiled);
        for told in poem_exec::feeds::state_seats(&mut boot.trace.inputs, &seated) {
            tracing::info!("{told}");
        }
        let selections = feeds.selections.len();
        // The activation span: the range's top, the kernel
        // scratch plane, under it each rung's staged regions (a frame in
        // flight each) and under them its carve, every power of two of
        // tokens from 1, the last the whole arena.
        let rungs = activation_rungs(&boot.trace, &budgets, &compiled)?;
        // A rung of `tokens` carries fires of at most so many tokens, and
        // so lanes.
        let rung_budget = |tokens: u32| Budget {
            max_tokens: tokens.min(boot.budget.max_tokens),
            max_lanes: tokens.min(boot.budget.max_lanes),
            ..boot.budget.clone()
        };
        // Each rung's kernel scratch plane, laid for its rows: a fire maps
        // the plane of the rung it stages in, so a narrow rung's fires hold
        // a narrow plane, and the widest's only fires as wide.
        let mut scratch = rungs
            .iter()
            .map(|(tokens, _)| {
                Scratch::reserve(
                    &device,
                    &boot.trace,
                    weights.table(),
                    &compiled,
                    &Budgets {
                        tokens: rung_budget(*tokens),
                        ..budgets.clone()
                    },
                    seated_paging,
                    &tuning,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let mut inputs = rungs
            .iter()
            .map(|(tokens, _)| {
                (0..arms)
                    .map(|_| {
                        Inputs::reserve(
                            &device,
                            &rung_budget(*tokens),
                            seated_paging,
                            page_tables,
                            compiled.classes.classes.len(),
                            gathers,
                            patch_seat,
                            voxel_seat,
                            &clip_rows,
                            states_mrope,
                            states_ends,
                            states_marks,
                            &seats,
                            selections,
                            &bands,
                            window_pages_per_slot,
                            feeds.ragged.len(),
                            crate::rs::page_ints(
                                boot.context,
                                rows.rs.as_ref().map_or(0, |rs| rs.tokens),
                            ),
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;

        let grid_chain = |mut at: ValueId| -> Option<Vec<poem_ir::GridRule>> {
            let mut rules = Vec::new();
            loop {
                if matches!(
                    boot.trace.values.get(at.0 as usize).map(|decl| &decl.def),
                    Some(poem_ir::Def::Input(RuntimeInput::Grid))
                ) {
                    rules.reverse();
                    return Some(rules);
                }
                let step = boot.trace.nodes.iter().find_map(|node| match &node.op {
                    poem_ir::Operation::Conv(poem_ir::Conv::Grid { grid, rule, y }) if *y == at => {
                        Some((*grid, *rule))
                    }
                    _ => None,
                })?;
                if rules.len() > boot.trace.nodes.len() {
                    return None;
                }
                rules.push(step.1);
                at = step.0;
            }
        };

        let outputs =
            poem_exec::feeds::class_outputs(&boot.trace, &compiled, boot.context, page_size)
                .map_err(Fault::Recipe)?;
        let tilings = crate::voxels::tilings(&boot.trace, &compiled, &grid_chain);
        // A pipeline stage ahead of the last reads nothing out: its fire's
        // product is the hidden state its `Collective::Send` hands on.
        let has_pp_send = boot.trace.nodes.iter().any(|n| {
            matches!(
                n.op,
                poem_ir::Operation::Collective(poem_ir::Collective::Send { .. })
            )
        });
        if outputs.is_empty() && !has_pp_send {
            return Err(Fault::Unbound {
                what: "no output, so a fire would compute nothing a reader can take".to_string(),
            });
        }
        let readout_row_bytes = outputs
            .iter()
            .filter(|out| read_back(out) && out.grid.is_none())
            .map(|out| {
                u64::from(out.decl.width)
                    * poem_compiler::arena::elem_bytes(out.decl.dtype).unwrap_or(0)
            })
            .max()
            .unwrap_or(0);

        let mut readout = rungs
            .iter()
            .map(|(tokens, _)| {
                let bytes = u64::from(rung_budget(*tokens).max_lanes) * readout_row_bytes;
                (0..arms)
                    .map(|_| {
                        Ok(crate::inputs::Region::unplaced(
                            bytes,
                            Buffer::zeroed(&device, 0)?,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        // One frame's staged regions at each rung.
        let io: Vec<(u64, u64)> = inputs
            .iter()
            .zip(&readout)
            .map(|(inputs, readout)| {
                (
                    inputs.first().map_or(0, Inputs::bytes),
                    readout.first().map_or(0, crate::inputs::Region::bytes),
                )
            })
            .collect();

        let adapter_fact = adapter_fact(&compiled.classes, &corrected);

        // What the load places beside the pool, by class: the model's
        // weights and constants, and the activation span at its widest
        // (the arena, every frame's staged inputs and readout, the kernel
        // scratch), the Neural Engine's surfaces split between the two.
        let (ane_model, ane_fire, ane_staging) =
            ane.as_ref().map_or((0, 0, 0), crate::ane::Ane::bytes);
        let ane_fire = ane_fire + ane_staging;
        // The engine's own tables (`Reserved::Tables`): a run of whole
        // chunks right after the null chunk, model bytes in the pool: the
        // registered adapter banks, the weight caches' atom tables and use
        // counters, the state maps and the buffers' delta table. The maps
        // and the table take a word a buffer, sized for the most buffers the
        // device's working set (or the stated kv budget) can take.
        let part_cap = crate::store::pool::part_cap(&device);
        let part_chunks = crate::store::pool::part_chunks(
            part_cap,
            rows.chunk_bytes,
            crate::store::pool::segment_chunks(rows.chunk_bytes),
        );
        let crate::device::ctx::LoadMemory {
            working_set, used, ..
        } = load_memory;
        let parts_bound = usize::try_from(
            working_set
                .max(boot.kv_budget.unwrap_or(0))
                .div_ceil(u64::from(part_chunks.max(1)) * rows.chunk_bytes.max(1))
                + 1,
        )
        .unwrap_or(usize::MAX);
        let tables_chunks = u32::try_from(
            (weights.bank_bytes()
                + crate::arena::room(scratch.first().map_or(0, Scratch::constant_bytes))
                + weight_caches
                    .iter()
                    .map(|cache| crate::store::streamed::Cache::table_bytes_for(&cache.shape))
                    .sum::<u64>()
                + Pools::map_bytes(rows.state_rows(), parts_bound))
            .div_ceil(rows.chunk_bytes.max(1)),
        )
        .unwrap_or(u32::MAX);
        // A ring-filled load's rings join the tables run once the pool is
        // laid (below): the weights' bytes count them then.
        let row_host: u64 = weight_caches
            .iter()
            .map(|c| c.shape.row_index_bytes())
            .sum();
        let model_bytes = std::cell::Cell::new(
            weights.bytes() + ane_model + u64::from(tables_chunks) * rows.chunk_bytes + row_host,
        );
        let rs_room = rs_rooms(&rungs, rs_layout.as_deref(), &rows, &boot.budget);
        let snapshots = crate::rs::snapshots(&boot.trace) > 0;
        let own = |tokens| own_row_chunks(&rows, tokens, boot.budget.max_lanes, snapshots);
        let planes: Vec<u64> = scratch.iter().map(Scratch::bytes).collect();
        let carves = crate::arena::act_chunks(
            &rungs,
            &planes,
            &io,
            &rs_room,
            arms as u64,
            rows.chunk_bytes,
        );
        // The loaded rungs share the chosen top's own-row region above the
        // arena. When ruling the top, price each candidate's region instead.
        let fire_width = carves.last().map_or(0, |&(tokens, _)| tokens);
        let own_chunks = own(fire_width);
        let act: Vec<_> = carves
            .iter()
            .map(|&(tokens, chunks)| (tokens, chunks.saturating_add(own_chunks)))
            .collect();
        let span = act.last().map_or(0, |&(_, chunks)| chunks);
        let fire_bytes = u64::from(span) * rows.chunk_bytes + ane_fire;
        let accounting = |pool: u64| {
            crate::store::accounting::Accounting::of(
                working_set,
                used,
                boot.allowance.budget,
                model_bytes.get(),
                fire_bytes,
                pool,
            )
            .with_streamable(weights.filed_bytes())
        };
        if crate::diag::on().tier_trace && own_chunks > 0 {
            eprintln!("residency: windowed own-row pages take the range's top {own_chunks} chunks");
        }
        // The per-load budget counts the buffers: a held load whose pool,
        // seating its token-id tables, would span more than one buffer
        // where its kv alone spans one reads them in place instead, so its
        // paged kernels build single-part; one whose tables seat within a
        // buffer, or whose kv alone spans several, seats them as before.
        // Read in place, a table is an unclaimed weight read through a window
        // of the serving file that is not copied (a fire reads a few of its
        // rows), and the load is laid again over the same placed weights.
        if boot.residency.weights_held() && !boot.residency.tables_in_place() {
            let tables: Vec<&crate::store::streamed::Cache> = weight_caches
                .iter()
                .filter(|cache| cache.shape.kind == engine::chunk::WeightKind::Rows)
                .collect();
            if !tables.is_empty() {
                let laid = |room: u64| {
                    PoolRoom {
                        rows: &rows,
                        act: &act,
                        page_size,
                        context: boot.context,
                        fits: boot.context_fits,
                        slots: boot.slots,
                        room,
                        span,
                        tables_chunks,
                        part_chunks,
                        part_cap,
                        parts_bound,
                        addressing,
                        can_ring: false,
                        adapter_plane: brought_plane(&boot),
                    }
                    .lay()
                    .ok()
                    .map(|(_, _, layout)| layout.total_chunks)
                };
                // Read in place, a table's atoms past the floor the weights
                // count leave the pool's room for its window.
                let room = boot.kv_budget.unwrap_or_else(|| accounting(0).pool);
                let atoms: u64 = tables
                    .iter()
                    .map(|cache| {
                        u64::from(cache.shape.count.saturating_sub(cache.shape.floor))
                            * cache.shape.slot_bytes
                    })
                    .sum();
                let seated = laid(room);
                let in_place = match boot.kv_budget {
                    Some(_) => seated,
                    None => laid(room.saturating_sub(atoms)),
                };
                let planes: usize = tables.iter().map(|cache| cache.shape.planes.len()).sum();
                match seated {
                    Some(seated) if tables_in_place(seated, in_place, part_chunks) => {
                        tracing::info!(
                            "{planes} token-id table planes read in place: seated, their \
                             {atoms} bytes take the pool to {seated} chunks, past the \
                             {part_chunks} one buffer binds, where read in place it takes {} \
                             (one buffer)",
                            in_place.unwrap_or(0)
                        );
                        boot.residency = boot.residency.clone().with_tables_in_place();
                        drop(scratch);
                        let (dropped, weight_caches): (Vec<_>, Vec<_>) = weight_caches
                            .into_iter()
                            .partition(|cache| cache.shape.kind == engine::chunk::WeightKind::Rows);
                        for plane in dropped.iter().flat_map(|cache| cache.shape.planes.iter()) {
                            weights.read_whole(plane.param);
                        }
                        drop(dropped);
                        let claimed: std::collections::BTreeSet<usize> = weight_caches
                            .iter()
                            .flat_map(|cache| cache.shape.planes.iter().map(|plane| plane.param))
                            .collect();
                        weights.open_unclaimed(&device, &handles, &boot.trace, &claimed, true)?;
                        return PreparedLoad {
                            boot,
                            device,
                            chip,
                            tuning,
                            outside,
                            load_memory,
                            keepalive,
                            budgets,
                            compiled,
                            profile,
                            placed: Some(Placed {
                                handles,
                                weights,
                                ane,
                                recipe,
                                weight_caches,
                            }),
                            ruled,
                            ane_cache,
                            addressing,
                            prepared,
                        }
                        .load();
                    }
                    _ => tracing::info!(
                        "{planes} token-id table planes seated in the pool: {} chunks \
                         seated, {} read in place, {part_chunks} a buffer",
                        seated.unwrap_or(0),
                        in_place.unwrap_or(0)
                    ),
                }
            }
        }
        // The top rung (`crate::top`): of the rungs the requested fire size
        // offers, the one the ruling picks by the estimate from the device's
        // rates, over the live range kv and activation share at load. A
        // rung whose span passes what one buffer binds is no rung of this
        // device: the span lies in the pool's last buffer. Picked narrower
        // than asked, the axes are compiled again at it and the load laid
        // again under them (the rung's own carve, scratch and staged rows),
        // the weights kept: they do not depend on the fire's size.
        // What the rungs weigh, the load's own top still to choose: under
        // `Top::EveryRung` too, for `pie-tune --check-estimate`, which times
        // every rung against it.
        let weighed = if ruled.is_none() {
            let counts = match boot.top {
                Top::Ruled => Some(crate::top::counts(&boot.trace)?),
                Top::EveryRung => crate::top::counts(&boot.trace).ok(),
            };
            counts.map(|counts| {
                let room = accounting(0).capacity.saturating_sub(model_bytes.get());
                let live = boot.kv_budget.map_or(room, |budget| budget.min(room));
                // A recording dispatches each node of the plan's launching
                // regions once, whatever the rung (the rungs share one plan).
                let launches = u32::try_from(
                    compiled
                        .template()
                        .iter()
                        .filter(|region| region.launches())
                        .map(|region| region.nodes.len())
                        .sum::<usize>(),
                )
                .unwrap_or(u32::MAX);
                // Every rung of the lattice the load lays is weighed, each as
                // its check fire shapes it (`RungFacts`); the ruling over them
                // to the load's context is both the served top and the
                // model's fire top (`engine::load::fire_top`), so the check's
                // pick and the served bound are one choice.
                let candidates: Vec<crate::top::Candidate> = carves
                    .iter()
                    .map(|&(tokens, chunks)| crate::top::Candidate {
                        tokens,
                        chunks: chunks.saturating_add(own(tokens)),
                        launches,
                        padded_rows: crate::kernels_metal::linear::gemm::rows_computed(
                            &tuning,
                            tokens,
                            counts.width,
                            counts.width,
                        ),
                    })
                    .collect();
                let rungs = crate::top::rung_facts(
                    &candidates,
                    rows.chunk_bytes,
                    budgets.tokens.max_lanes,
                    part_chunks,
                );
                // The model's fire top, for the check: the same ruling over
                // the rungs to the context. A device without the rates has no
                // estimate; its top is the widest rung laid, and a served load
                // is refused by name below.
                let fire_top = engine::load::estimate(&counts, &chip.tuned().rates)
                    .ok()
                    .and_then(|estimate| {
                        engine::load::fire_top(&rungs, live, &estimate, boot.context).ok()
                    })
                    .map_or_else(
                        || rungs.iter().map(|r| r.tokens).max().unwrap_or(1),
                        |top| top.tokens,
                    );
                (counts, rungs, live, fire_top)
            })
        } else {
            None
        };
        // A load that skips measuring (`[engine] measure = false`) with no
        // roofline stated serves by the estimate's static half: no rate
        // weighs the rungs, so the fire top is the widest one that leaves a
        // working set (`engine::load::widest`); said by name.
        let unweighed = boot.measure == engine::rates::Measuring::Skip
            && !chip.rates().complete(&crate::rates::KEYS);
        let mut picked = ruled;
        if let Some((counts, rungs, live, _)) = weighed.as_ref().filter(|_| boot.top == Top::Ruled)
        {
            let (live, rungs) = (*live, rungs.clone());
            if unweighed {
                tracing::info!(
                    missing = ?chip.rates().missing(&crate::rates::KEYS),
                    "skipped: the roofline `[rates]` (`[engine] measure = false`, no layer states \
                     them), served by the estimate: the fire top is the widest rung that leaves one \
                     working set (no rate weighs the rungs)"
                );
            }
            let pick = if unweighed && boot.voxels.is_none() {
                let seated = Paging::of(page_size, boot.context, boot.slots, 1)?;
                let least = match addressing {
                    Addressing::Refs => rows.sequence_chunks(seated),
                    Addressing::Seats => rows.least_chunks(seated.pages_per_slot, &[]),
                };
                let kept = (boot.kv_budget).unwrap_or(u64::from(least) * rows.chunk_bytes);
                let room = accounting(0).capacity.saturating_sub(model_bytes.get());
                engine::load::widest(&rungs, room, kept)
                    .map_err(|refused| Fault::Residency(refused.to_string()))?
            } else if boot.voxels.is_some() {
                crate::top::widest(&rungs, u64::from(part_chunks) * rows.chunk_bytes)?
            } else {
                crate::top::choose(
                    &rungs,
                    live,
                    boot.context,
                    &chip.tuned().rates,
                    device.name(),
                    counts,
                )?
            };
            let pick =
                engine::load::holding_top(&rungs, pick, &boot.trace.facts).map_err(|why| {
                    Fault::Device {
                        call: "the fire top",
                        why,
                    }
                })?;
            let asked = budgets.tokens.max_tokens;
            tracing::info!(
                "{}: {}",
                device.name(),
                engine::load::line_of(&pick, pick.tokens, pick.span_bytes, live, chip.tuned())
            );
            tracing::debug!(act = ?act, ?pick, live, ?counts, "the rungs the top is chosen of");
            picked = Some(pick);
            if pick.tokens < asked {
                budgets.tokens = crate::top::bounded(&budgets.tokens, pick.tokens);
                boot.budget = budgets.tokens.clone();
                let compiled = compile_axes(&boot.trace, &budgets, &profile)?;
                drop(scratch);
                return PreparedLoad {
                    boot,
                    device,
                    chip,
                    tuning,
                    outside,
                    load_memory,
                    keepalive,
                    budgets,
                    compiled,
                    profile,
                    placed: Some(Placed {
                        handles,
                        weights,
                        ane,
                        recipe,
                        weight_caches,
                    }),
                    ruled: Some(pick),
                    ane_cache,
                    addressing,
                    prepared,
                }
                .load();
            }
        }
        let room = |tables_chunks: u32| PoolRoom {
            rows: &rows,
            act: &act,
            page_size,
            context: boot.context,
            fits: boot.context_fits,
            slots: boot.slots,
            room: boot.kv_budget.unwrap_or_else(|| accounting(0).pool),
            span,
            tables_chunks,
            part_chunks,
            part_cap,
            parts_bound,
            addressing,
            can_ring: weight_caches.iter().all(|cache| cache.fileless().is_none()),
            adapter_plane: brought_plane(&boot),
        };
        // What no file fills lies in the pool whole: a pool short of its
        // state is short of that too, told at once.
        let whole_bytes: u64 = weight_caches
            .iter()
            .filter(|cache| cache.fileless().is_some())
            .map(|cache| u64::from(cache.shape.count) * cache.shape.slot_bytes)
            .sum();
        let past = boot.kv_budget.map_or_else(|| accounting(0).past(), |_| 0);
        let (mut paging, mut pool_bytes, mut layout) =
            room(tables_chunks).lay().map_err(|fault| match fault {
                // The weights and the fire alone are past the device: the
                // state lacks what they take of it too.
                Fault::FitShort(short) if past > 0 => Fault::FitShort(engine::chunk::FitShort {
                    least: short.least + whole_bytes + past,
                    ..short
                }),
                Fault::FitShort(short) if whole_bytes > 0 => Fault::DoesNotFit {
                    needed: short.least + whole_bytes,
                    room: short.room,
                    why: format!(
                        "{short}; the tables this load computes rather than reads take \
                         {whole_bytes} bytes more"
                    ),
                },
                fault => fault,
            })?;
        // A fitted context the lay shortened, laid again at that context
        // over the weights already placed, keeping the ruled top when it
        // still fits. The load stages its inputs at that context. Not where the
        // prepared load read the room the context leaves (a voxel ladder,
        // fitted frame slots) or tables were taken out of the pool at the
        // longer context: those are prepared again whole.
        if boot.context_fits
            && paging.context() < boot.context
            && boot.voxels.is_none()
            && poem_compiler::state_slots(0, &boot.trace, 1) != 0
            && !boot.residency.tables_in_place()
            && !boot.residency.experts_in_place()
        {
            boot.context = paging.context();
            let ruled = picked.filter(|pick| pick.tokens <= boot.context);
            let budgets = if ruled.is_some() {
                budgets
            } else {
                prepared.clone()
            };
            boot.budget = budgets.tokens.clone();
            let compiled = compile_axes(&boot.trace, &budgets, &profile)?;
            drop(scratch);
            return PreparedLoad {
                boot,
                device,
                chip,
                tuning,
                outside,
                load_memory,
                keepalive,
                budgets,
                compiled,
                profile,
                placed: Some(Placed {
                    handles,
                    weights,
                    ane,
                    recipe,
                    weight_caches,
                }),
                ruled,
                ane_cache,
                addressing,
                prepared,
            }
            .load();
        }
        // Each shape the pool cannot seat whole beside the seats (and the
        // shapes seated whole before it) is ring-filled: its atoms are
        // filled from the serving file, at each commit, into a ring of the
        // engine's own slots in the tables run (the shape's floor), and no
        // weight is read in place (a window over the file the GPU reads is
        // wired, past what memory holds). The shapes that fit are seated
        // whole, the smallest first, so a table that fits stays held while a
        // routed bank past memory rings.
        // A shape holding a tensor-parallel rank's share of a plane the
        // serving file stores whole, in no one run of it, is ring-filled
        // whatever the pool seats: no window reads it in place
        // (`Cache::rings_only`). Only a load whose weights the runtime holds
        // rings; any other is refused by name.
        let mut ring: Vec<bool> = weight_caches
            .iter()
            .map(|cache| crate::store::streamed::Cache::rings_only(&cache.shape))
            .collect();
        // A held load reads a routed bank it computed where it computed it
        // (below): the pool is asked no second seat for one.
        let stay: Vec<bool> = weight_caches
            .iter()
            .map(|cache| {
                boot.residency.weights_held()
                    && !boot.residency.experts_in_place()
                    && cache.shape.kind == engine::chunk::WeightKind::Expert
                    && cache.fileless().is_some()
            })
            .collect();
        if let Some(cache) = weight_caches
            .iter()
            .find(|cache| crate::store::streamed::Cache::rings_only(&cache.shape))
            && !boot.residency.weights_held()
        {
            return Err(Fault::Residency(format!(
                "{}: a tensor-parallel rank's share of a plane the serving file stores whole, \
                 in no one run of it, is read only from slots the engine fills from the file \
                 (a ring), and this load's weights are not held, so the runtime would name \
                 slots and leave the rest read in place: hold the weights, or serve an \
                 artifact imported for this tensor-parallel width",
                cache.shape.name
            )));
        }
        if boot.residency.weights_held() && !weight_caches.is_empty() {
            let chunks = |cache: &crate::store::streamed::Cache| {
                cache.shape.count.div_ceil(cache.shape.per_chunk.max(1))
            };
            // Rows fitted to the room leave the state its working set beside
            // what no file fills.
            let fitted = (boot.voxels.as_ref()).is_some_and(|ladder| !ladder.class_rows.is_empty());
            let whole_bytes: u64 = weight_caches
                .iter()
                .zip(&stay)
                .filter(|(cache, stay)| !**stay && cache.fileless().is_some())
                .map(|(cache, _)| u64::from(cache.shape.count) * cache.shape.slot_bytes)
                .sum();
            let stands = |paging, layout: &crate::store::layout::Layout| {
                let held = u32::try_from(whole_bytes.div_ceil(rows.chunk_bytes.max(1)));
                let held = held
                    .unwrap_or(u32::MAX)
                    .saturating_add(rows.sequence_chunks(paging));
                !fitted
                    || whole_bytes == 0
                    || held <= layout.bottom_chunks().saturating_sub(layout.tables)
            };
            let whole = |ring: &[bool], layout: &crate::store::layout::Layout| {
                let kept: Vec<(u32, u32)> = weight_caches
                    .iter()
                    .zip(ring.iter().zip(&stay))
                    .filter(|(_, (ringed, stay))| !**ringed && !**stay)
                    .map(|(cache, _)| (cache.shape.count, cache.shape.per_chunk))
                    .collect();
                Pools::seats_every_atom(layout, &kept)
            };
            let mut by_size: Vec<_> = (0..ring.len())
                .filter(|&at| !ring[at] && !stay[at])
                .collect();
            by_size.sort_by_key(|&at| {
                let cache = &weight_caches[at];
                let cheaper_whole = cache.shape.preferred_ring_bytes(rows.chunk_bytes).is_none();
                (cheaper_whole, std::cmp::Reverse(chunks(cache)))
            });
            // Try cheaper disk-backed shapes first, largest first.
            // Their slots take pool chunks, so check the rest after each lay.
            // The rings lie in the tables run, which the pool's bytes leave
            // out: they are counted with the model's bytes, before each lay,
            // so the pool laid around them shrinks by them.
            let model_base = model_bytes.get();
            let mut next = by_size.into_iter();
            // The shapes ringed whatever the pool seats are laid first.
            let mut forced = ring.iter().any(|ringed| *ringed);
            while forced || !whole(&ring, &layout) || !stands(paging, &layout) {
                if !forced {
                    let Some(at) = next.next() else { break };
                    let cache = &weight_caches[at];
                    // No file fills its slots: it is seated whole or the
                    // load is short, by what the pool lacks of it beside
                    // one working set.
                    if cache.fileless().is_some() {
                        let held = chunks(cache).saturating_add(rows.sequence_chunks(paging));
                        let bottom = layout.bottom_chunks().saturating_sub(layout.tables);
                        return Err(Fault::DoesNotFit {
                            needed: u64::from(held) * rows.chunk_bytes,
                            room: u64::from(bottom) * rows.chunk_bytes,
                            why: format!(
                                "{} and one working set take {held} chunks of {} bytes, and the \
                                 pool holds {bottom}; a serving artifact, read rather than \
                                 computed at load, needs a part of the table alone",
                                cache.shape.name, rows.chunk_bytes
                            ),
                        });
                    }
                    ring[at] = true;
                }
                forced = false;
                let (ring_bytes, ring_host) = weight_caches
                    .iter()
                    .zip(&ring)
                    .filter(|(_, ringed)| **ringed)
                    .fold((0, 0), |(bytes, host), (cache, _)| {
                        let shape = &cache.shape;
                        let ring_bytes = crate::store::streamed::Cache::ring_bytes_for(shape);
                        (bytes + ring_bytes, host + shape.row_ring_host_bytes())
                    });
                let ring_chunks =
                    u32::try_from(ring_bytes.div_ceil(rows.chunk_bytes.max(1))).unwrap_or(u32::MAX);
                model_bytes.set(model_base + u64::from(ring_chunks) * rows.chunk_bytes + ring_host);
                (paging, pool_bytes, layout) =
                    room(tables_chunks.saturating_add(ring_chunks)).lay()?;
            }
        }
        // A held load's routed banks the pool seats whole are never
        // evicted: the runtime refuses to stream a held set
        // (`Pools::weight_residency`), so no slot of theirs ever changes
        // hands. Each such bank is read whole, in place, out of its own
        // window, as before the weight cache: the routed kernels then read
        // it with no slot table between them and its bytes and keep no
        // use record. Its window counts with the model's bytes, which the
        // seats it leaves the pool make room for; the load is laid again
        // over the same placed weights. A bank the pool cannot seat whole
        // rings, read through its slots.
        if boot.residency.weights_held() && !boot.residency.experts_in_place() {
            let whole: Vec<bool> = weight_caches
                .iter()
                .zip(&ring)
                .map(|(cache, ringed)| {
                    !*ringed && cache.shape.kind == engine::chunk::WeightKind::Expert
                })
                .collect();
            if whole.iter().any(|whole| *whole) {
                let banks: usize = weight_caches
                    .iter()
                    .zip(&whole)
                    .filter(|(_, whole)| **whole)
                    .map(|(cache, _)| cache.shape.planes.len())
                    .sum();
                tracing::info!(
                    "{banks} routed bank planes the pool seats whole are read in place: no \
                     slot of theirs is ever evicted"
                );
                boot.residency = boot.residency.clone().with_experts_in_place();
                drop(scratch);
                let mut kept = Vec::with_capacity(weight_caches.len());
                for (cache, whole) in weight_caches.into_iter().zip(whole) {
                    if whole {
                        for plane in &cache.shape.planes {
                            weights.read_whole(plane.param);
                        }
                    } else {
                        kept.push(cache);
                    }
                }
                let weight_caches = kept;
                let claimed: std::collections::BTreeSet<usize> = weight_caches
                    .iter()
                    .flat_map(|cache| cache.shape.planes.iter().map(|plane| plane.param))
                    .collect();
                weights.open_unclaimed(&device, &handles, &boot.trace, &claimed, false)?;
                return PreparedLoad {
                    boot,
                    device,
                    chip,
                    tuning,
                    outside,
                    load_memory,
                    keepalive,
                    budgets,
                    compiled,
                    profile,
                    placed: Some(Placed {
                        handles,
                        weights,
                        ane,
                        recipe,
                        weight_caches,
                    }),
                    ruled,
                    ane_cache,
                    addressing,
                    prepared,
                }
                .load();
            }
        }
        let ringed = ring.iter().any(|r| *r);
        if ringed {
            // Until a commit seats the atoms it reads, a ring slot no atom
            // fills reads the zero slot: such a load is refused by name,
            // never served.
            if let Some(cache) = weight_caches
                .iter()
                .zip(&ring)
                .filter(|(_, ringed)| **ringed)
                .map(|(cache, _)| cache)
                .find(|cache| !RING_SEATED.contains(&cache.shape.kind))
            {
                return Err(Fault::Residency(format!(
                    "{}: the pool cannot seat its {} atoms beside the seats, and no commit of \
                     this engine seats a {:?} shape's atoms from the serving file yet: cut the \
                     stages so its weights seat in the pool",
                    cache.shape.name, cache.shape.count, cache.shape.kind
                )));
            }
            for (cache, _) in weight_caches.iter().zip(&ring).filter(|(_, r)| **r) {
                tracing::info!(
                    "{}: ring-filled, a ring of {} slots of {} bytes: the pool cannot seat its {} \
                     atoms beside the seats, so each commit's atoms are filled from the serving \
                     file into the engine's own slots before it reads them",
                    cache.shape.name,
                    crate::store::streamed::Cache::ring_slots(&cache.shape),
                    cache.shape.slot_bytes,
                    cache.shape.count,
                );
            }
        }

        {
            let acct = accounting(pool_bytes);
            tracing::info!(
                working_set,
                gpu_in_use = used,
                floor = crate::store::accounting::DRIVER_FLOOR,
                capacity = acct.capacity,
                "metal: capacity = the working set, less the GPU memory in use at load (every \
                 process's where the registry says), less the floor"
            );
            acct.admit()?;
            if crate::diag::on().tier_trace {
                eprintln!(
                    "residency: model {} fire {} kv {} of capacity {} (working set {}, outside {})",
                    acct.weights,
                    acct.fire,
                    acct.minimum,
                    acct.capacity,
                    acct.working_set,
                    acct.outside
                );
            }
        }
        let rs_at = rows.rs.clone();
        let mut pools = Pools::reserve(&device, rows, layout, paging)?;
        // Kernels reach the pool's buffers past the first through addresses
        // in it: every compute pass declares them.
        if pools.parts() > 1 {
            device.reach_indirectly(pools.part_slabs());
            if crate::diag::on().tier_trace {
                eprintln!(
                    "residency: the range spans {} buffers, at GPU addresses {:x?}",
                    pools.parts(),
                    pools.addresses()
                );
            }
        }
        let (span_view, span_at, span_bytes) = pools.span_view();
        // The arena ends below the own-row pages at the range's top.
        let own_bytes = u64::from(own_chunks) * pools.chunk_bytes();
        let own_top = (
            pools.layout().total_chunks.saturating_sub(own_chunks),
            own_chunks,
        );
        let mut arena = Arena::over(
            span_view.clone(),
            (span_at, span_bytes.saturating_sub(own_bytes)),
            planes,
            rungs,
            io,
            rs_room,
            arms as u64,
        )
        .beyond(own_bytes)
        .clips(clip_carves(&boot.trace, &budgets, &compiled)?);
        // The runtime holds, from the start, the widest rung whose activation
        // the smallest rung's chunks hold (`SlotPool::rung` over this `act`),
        // and sends no notice for it: frames stage in that rung's regions
        // from the load, or its first fires, cut to it, find the floor's
        // (the M1 stress: "this fire wants 2 token rows ... the load
        // reserved 1" at rung 2, until the first raise).
        if let Some(boot) = act.first().map(|&(_, floor)| floor).and_then(|floor| {
            act.iter()
                .filter(|&&(_, chunks)| chunks <= floor)
                .map(|&(tokens, _)| tokens)
                .max()
        }) {
            arena.set_current(boot);
        }
        if crate::diag::on().tier_trace {
            let layout = pools.layout();
            eprintln!(
                "residency: range {} chunks of {} bytes, the activation span the top {} \
                 (rung tokens, chunks) {:?}",
                layout.total_chunks,
                layout.chunk_bytes,
                layout.act_span(),
                layout.act(),
            );
        }
        // The span is mapped untouched; the kernel scratch plane is the one
        // part a kernel reads before it writes.
        // The rung the load starts at is backed from the load (the smallest
        // rung's chunks, which it shares), so a raise the system refuses
        // always has a rung in hand to cut back to.
        pools.cover(
            arena
                .floor_reach()
                .max(arena.rung_reach(arena.current_tokens())),
        )?;
        // Every rung's staged regions laid in the span; the floor's hosted,
        // where frames stage until the runtime raises.
        for (index, (inputs, readout)) in inputs.iter_mut().zip(&mut readout).enumerate() {
            for (arm, (inputs, readout)) in inputs.iter_mut().zip(readout.iter_mut()).enumerate() {
                let ((inputs_at, _), (readout_at, _)) = arena.regions(index, arm as u64);
                inputs.store_mut().place(arena.store().clone(), inputs_at);
                readout.place(arena.store().clone(), readout_at);
            }
        }
        host_rung(
            &pools,
            &mut inputs,
            &mut readout,
            arena.current(),
            true,
            true,
        )?;
        // Each rung's kernel scratch plane in the pool's buffer: the arena
        // counts in the span's view, and ends below a windowed load's
        // own-row pages. A fire maps its rung's plane afresh, zeroed.
        for (index, plane) in scratch.iter_mut().enumerate() {
            plane.seat(arena.store().clone(), arena.scratch_at_of(index));
        }
        pools.seat_weights(&device, &handles, weight_caches, &ring)?;
        weights.lay_banks(&handles, |bytes| pools.run_table(&device, bytes))?;
        let constants = scratch.first().map_or(0, Scratch::constant_bytes);
        if constants > 0 {
            // One copy of the model's constants, every rung's plane reading it.
            let region = pools.run_table(&device, constants)?;
            for plane in &mut scratch {
                plane.lay_constants(region.clone())?;
            }
        }
        // The null chunk and the floor stand from the load on.
        pools.commit_segments(1)?;
        // A load whose weights the runtime holds seats every atom in pool
        // slots itself, from the serving file where it reads them there,
        // and states where (`WeightShape::seated`); the runtime adopts it.
        let held =
            boot.residency.weights_held() && pools.weight_caches().iter().any(|c| !c.ringed());
        let preseat = held.then(|| pools.preseat_plan()).flatten();
        let streamed: std::collections::BTreeSet<usize> = (pools.weight_caches().iter())
            .filter(|cache| cache.ringed() || preseat.is_none())
            .flat_map(|cache| cache.shape.planes.iter().map(|plane| plane.param))
            .collect();
        let first_reads = weights.check_filed(&streamed)?;
        if held {
            match preseat {
                Some(plan) => {
                    let started = std::time::Instant::now();
                    let mut frame = device.frame()?;
                    pools.preseat_weights(&mut frame, &plan)?;
                    frame.commit()?;
                    pools.restage_weights()?;
                    tracing::info!(
                        atoms = plan.resident.len(),
                        shapes = pools.weight_caches().len(),
                        ms = started.elapsed().as_millis() as u64,
                        "the held weights are seated in the pool at load"
                    );
                }
                None => tracing::info!(
                    "the pool cannot hold every weight atom beside the seats: the held \
                     weights are read in place until the runtime names their slots"
                ),
            }
        }
        // What was seated above is checked whole; every later fill checks the
        // blocks it is the first to read.
        pools.check_fills(first_reads);
        Shell::hold_weight_hosts(&device, &handles, &mut weights, &mut pools)?;
        let rs_buffers = rs_at.zip(layout.rs).map(|(at, slots)| {
            crate::rs::Buffers::in_pool(
                at.plane_at,
                at.tokens,
                pools.part_views(),
                slots,
                pools.page_ids(),
            )
        });
        let nan_flags = match crate::diag::on().nan_check {
            true => Some(Buffer::zeroed(
                &device,
                (boot.trace.values.len() as u64 + 1) * 4,
            )?),
            false => None,
        };
        let capture = CaptureLayout::of(&outputs, boot.context, page_size);
        let capture_bytes = capture.as_ref().map_or(0, CaptureLayout::member_bytes);
        let beam_widest = beam_max_lanes(&device)?;
        let weighed = weighed.and_then(|(counts, rungs, live, fire_top)| {
            engine::load::estimate(&counts, &chip.tuned().rates)
                .ok()
                .map(|estimate| crate::top::Weighed {
                    rungs,
                    estimate,
                    live,
                    counts,
                    fire_top,
                })
        });
        // A load carving no plane at the readouts ceiling reads out as many
        // rows as a fire holds.
        let readout_span = match poem_compiler::arena::plane_readouts(&boot.trace, &boot.budget) {
            0 => boot.budget.max_tokens,
            rows => u32::try_from(rows).unwrap_or(u32::MAX),
        };
        let shell = Shell {
            sized_for: boot.context,
            addressing,
            weighed,
            measured_at_load: chip.tuned().timed.clone(),
            tuning,
            device,
            outside,
            budget: boot.allowance.budget,
            keepalive,
            pipelines: {
                let pipelines = Pipelines::new();
                pipelines.set_pool(pools.part_reach(), pools.page_ids());
                pipelines
            },
            handles,
            readers: crate::run::Readers::new(&boot.trace),
            laid: poem_exec::fire::reach::Rows::of(&boot.trace, &compiled.classes),
            vocab: engine::ports::token_rows(&boot.trace),
            trace: boot.trace,
            compiled,
            budgets,
            ane,
            weights,
            rung: arena.current_tokens(),
            warming: false,
            frozen_ahead: std::collections::HashMap::new(),
            arena,
            pools,
            rs_layout,
            rs_buffers,
            scratch,
            scratch_shadows: std::collections::HashMap::new(),
            scratch_paging: seated_paging,
            inputs,
            readout,
            readout_row_bytes,
            capture,
            last_capture: CaptureRows::default(),
            outputs,
            tilings,
            arms: Arms::of(arms),
            airborne: Airborne::new(),
            inflight: VecDeque::new(),
            unsettled: residency::Copies::default(),
            window_folds: Vec::new(),
            window_snapshots: Vec::new(),
            window_fills: Vec::new(),
            window_lanes: Vec::new(),
            own_used: 0,
            own_reach: 0,
            ring_shared: std::collections::HashSet::new(),
            own_top,
            landed: BTreeMap::new(),
            forgotten: std::collections::BTreeSet::new(),
            host_rows: crate::diag::on().host_rows,
            rows_wanted: false,
            nan_flags,
            patch_seat,
            voxel_seat,
            voxel_inputs,
            voxel_readers,
            token_patches,
            gridded,
            stateful,
            patch_fold,
            drops_patch_rows,
            states_mrope,
            states_ends,
            states_marks,
            feeds,
            page_tables,
            copies: false,
            masked,
            wide,
            adapter_fact,
            landings: BTreeMap::new(),
            active_landings: BTreeMap::new(),
            held_landing: BTreeMap::new(),
            next_landing: 1,
            corrected,
            held: vec![0; paging.slots as usize],
            programs: {
                let mut plane = crate::program::Plane::new();
                plane.set_flight(boot.budget.max_lanes, arms, boot.budget.readouts_per_lane);
                plane.set_readout_span(readout_span);
                plane.set_fire_rows(
                    (boot.voxels.as_ref())
                        .map_or(0, |ladder| ladder.max_voxels)
                        .max(boot.budget.max_tokens),
                );
                plane.set_capture(capture_bytes);
                // A beam group's lists span at most a sequence's pages, and
                // a page it frees waits out the frames in flight.
                plane.set_beam_bounds(
                    paging.pages_per_slot,
                    u32::try_from(arms).unwrap_or(u32::MAX),
                );
                plane.set_beam_max_lanes(beam_widest);
                // A decode envelope's positions ride the device where its
                // rows rotate by them alone (no host-built mrope table): a
                // pass whose epilogue advances them (a beam group's) stages
                // ahead like any decode.
                plane.set_device_positions(!states_mrope);
                plane
            },
            written: engine::extent::Written::default(),
            host_comm: None,
            overlay_root: 0,
            comm_event: None,
            comm_recv_staging: std::cell::RefCell::new(None),
            comm_send_staging: std::cell::RefCell::new(None),
            comm_coll_staging: std::cell::RefCell::new(None),
            fill_staging: std::cell::RefCell::new(None),
            host_bridged: std::cell::Cell::new((0, 0)),
            weights_read: std::cell::Cell::new(0),
            pre_resolved_prologues: false,
            prologues: poem_exec::prologue::Held::default(),
            #[cfg(target_vendor = "apple")]
            tp: None,
            tp_rank: 0,
        };
        shell.settle_ane()?;
        if let Some(&(tokens, bytes)) = shell.arena.rs_rooms().last() {
            tracing::info!(
                tokens,
                mib = bytes >> 20,
                "metal: the widest rung's recurrent scratch"
            );
        }
        Ok(shell)
    }
}

impl Shell {
    /// Sets whether the next step, prepared and enqueued, copies readout rows back to host memory.
    pub fn set_rows_wanted(&mut self, wanted: bool) {
        self.rows_wanted = wanted;
    }

    /// Opens this rank's tensor-parallel group from `spec`; its slots, where
    /// `spec` leaves them zero, are [`crate::tp::SLOT_BYTES`] on every rank
    /// (a wider operand goes in row chunks), so no rank's own sizing parts
    /// it from its peers.
    #[cfg(target_vendor = "apple")]
    pub fn attach_tp(&mut self, mut spec: crate::tp::GroupSpec) -> Result<()> {
        if spec.slot_bytes == 0 {
            spec.slot_bytes = crate::tp::SLOT_BYTES;
        }
        self.tp = Some(crate::tp::TpGroup::open(&self.device, &spec)?);
        Ok(())
    }

    /// This shard's tensor-parallel rank (see `tp_rank`).
    pub fn set_tp_rank(&mut self, rank: u32) {
        self.tp_rank = rank;
    }

    /// Attaches a host-bridged `comm` channel for cross-process / heterogeneous PP.
    pub fn set_host_comm(&mut self, host_comm: Option<std::sync::Arc<comm::HostBridge>>) {
        if host_comm.is_some() && self.comm_event.is_none() {
            self.comm_event = self.device.new_comm_shared_event();
        }
        self.host_comm = host_comm;
    }

    /// Sets the `ControlPlan::Overlay` root rank (last PP stage's `tp_rank == 0`).
    pub fn set_overlay_root(&mut self, root: u32) {
        self.overlay_root = root;
    }

    /// True when this shell has a live host-bridged `comm` channel attached.
    #[must_use]
    pub fn has_host_comm(&self) -> bool {
        self.host_comm.is_some()
    }

    /// Resolves guest-driven tokens for `StepControl` broadcast across PP stages
    /// (Stage `P-1` runs guest prologues once and reads the resolved token cells
    /// from unified shared memory before forwarding `StepControl` to Stages `0..P-2`).
    /// The next tokens `attachments`' instances read once the step that
    /// wrote them has settled, as [`Shell::resolve_step_control`] reads them
    /// for their next step: a lane's token cell, else its envelope's
    /// `embed_tokens`, else nothing (its step's own tokens stand). An
    /// instance whose prologue runs writes them only at its next step, so
    /// it is left out.
    pub fn settled_tokens(&mut self, attachments: &[Attached]) -> Vec<engine::SettledTokens> {
        let mut out = Vec::new();
        for attached in attachments {
            if attached.adapter_only || self.programs.prologue_runs(attached.instance) {
                continue;
            }
            let count = attached.lanes.max(1) as usize;
            let (Ok(token_cell), Ok(envelope)) = (
                self.programs.token_cell(attached.instance),
                self.programs.envelope(attached.instance),
            ) else {
                continue;
            };
            let first_only = token_cell.is_some();
            let mut lanes = Vec::with_capacity(count);
            for local in 0..count {
                let lane_idx = attached.lane as usize + local;
                let tokens = if let Some((buf, cell)) = token_cell.as_ref() {
                    let mut raw = [0u8; 4];
                    if buf.read(*cell + 4 * local as u64, &mut raw).is_err() {
                        break;
                    }
                    vec![u32::from_le_bytes(raw)]
                } else if let Some(env) = envelope.as_ref() {
                    match env
                        .lane(local, lane_idx)
                        .and_then(|ports| ports.tokens().map(<[u32]>::to_vec))
                    {
                        Ok(tokens) => tokens,
                        Err(_) => break,
                    }
                } else {
                    Vec::new()
                };
                lanes.push(tokens);
            }
            if lanes.len() == count {
                out.push(engine::SettledTokens {
                    instance: attached.instance,
                    lanes,
                    first_only,
                });
            }
        }
        out
    }

    /// The engine refused `lanes` of a step before the shell was asked of
    /// it: where its prologues ran ahead (`resolve_step_control`), the
    /// passes beside the lanes, submitted again, run theirs once, and the
    /// next step runs its own.
    pub fn refused_lanes(&mut self, lanes: &[u32]) {
        if std::mem::take(&mut self.pre_resolved_prologues) {
            self.prologues.refused(lanes);
        }
    }

    /// `passes`: what each attached pass is
    /// ([`poem_exec::prologue::attached`]).
    pub fn resolve_step_control(
        &mut self,
        attachments: &[Attached],
        passes: &[u64],
        mut control: engine::wire::StepControl,
    ) -> Result<engine::wire::StepControl> {
        if attachments.is_empty() {
            return Ok(control);
        }
        self.drain()?;
        self.fire_prologues(attachments, passes)?;
        self.pre_resolved_prologues = true;
        for attached in attachments {
            if attached.adapter_only {
                continue;
            }
            let first = attached.lane as usize;
            let count = attached.lanes.max(1) as usize;
            let token_cell = self.programs.token_cell(attached.instance)?;
            let envelope = self.programs.envelope(attached.instance)?;
            for local in 0..count {
                let lane_idx = first + local;
                if lane_idx + 1 >= control.qo_indptr.len() {
                    break;
                }
                let start = control.qo_indptr[lane_idx] as usize;
                let end = (control.qo_indptr[lane_idx + 1] as usize).min(control.tokens.len());
                if start >= end {
                    continue;
                }
                if let Some((buf, cell)) = token_cell.as_ref() {
                    let mut raw = [0u8; 4];
                    buf.read(*cell + 4 * local as u64, &mut raw)?;
                    control.tokens[start] = u32::from_le_bytes(raw);
                } else if let Some(env) = envelope.as_ref()
                    && let Ok(ports) = env.lane(local, lane_idx)
                    && let Ok(toks) = ports.tokens_for(end - start)
                {
                    for (dst, &tok) in control.tokens[start..end].iter_mut().zip(toks) {
                        *dst = tok;
                    }
                }
            }
        }
        Ok(control)
    }

    /// The null record's refs (ref 0 a piece), where the load holds state:
    /// what a lane that carries no state reads and writes.
    #[must_use]
    pub fn null_record(&self) -> Option<Vec<u32>> {
        self.pools
            .has_state()
            .then(|| vec![0; self.pools.layout().pieces as usize])
    }

    /// The physical pieces of the record a lane's state sits in: the one
    /// its slot refs name, else its seat's.
    fn record_of(&self, seated: &Seated<'_>) -> Result<Vec<u32>> {
        self.pools.record(seated.record, seated.lane.slot)
    }

    /// What this load timed, each by name; empty where it measured nothing.
    #[must_use]
    pub fn measured_at_load(&self) -> &[String] {
        &self.measured_at_load
    }

    /// Tests only (`test-limits`): each weight read out of the serving file
    /// in place, by name, with its bytes and the windows it is read through.
    #[cfg(feature = "test-limits")]
    #[must_use]
    pub fn read_in_place(&self) -> Vec<(String, u64, usize)> {
        self.weights
            .read_in_place()
            .into_iter()
            .map(|(param, bytes, windows)| (self.trace.params[param].name.clone(), bytes, windows))
            .collect()
    }

    /// The chunk pool as the runtime counts it.
    #[must_use]
    pub fn pool_chunk_facts(&self) -> engine::chunk::ChunkFacts {
        let mut facts = self.pools.chunk_facts();
        // A load whose recurrent ops all run on the paged forms over an rs
        // page table replays only the carried rows a rung counts
        // (`engine::fire::lane_carried`); its fires' scratch counts so too.
        facts.rs_compact = self.rs_layout.as_ref().is_some_and(|layout| layout.compact)
            && self.rs_buffers.is_some();
        // Each rung's rs scratch, from its reserve (`rs_room` at load): a
        // rung of T tokens lays `Seat::scratch_bytes(layout, own + T,
        // min(T, max_lanes))`, each scratch slot's rows rounded to 256 bytes
        // and the lanes' work term too; a fire takes the same of its own
        // scratch rows and lanes, its own rows and carried rows each at
        // most the rung's tokens. Its compactness is a fire's (its rs page
        // table read per fire).
        if self.rs_layout.is_some() {
            facts.act_replay = facts
                .act_chunks
                .iter()
                .filter_map(|&(tokens, _)| self.rung_replay(tokens))
                .collect();
            facts.rs_scratch_per_fire = true;
        }
        facts
    }

    /// What the rung of `tokens` tokens holds of a fire's replay
    /// ([`engine::RungReplay`]): own T, carried T, and its rs scratch's
    /// bytes model (the room `rs_room` laid for it at load). `None` on a
    /// load without an rs layout. The facts the runtime reads and this
    /// engine's own check at submit state the same.
    fn rung_replay(&self, tokens: u32) -> Option<engine::RungReplay> {
        let layout = self.rs_layout.as_ref()?;
        Some(engine::RungReplay {
            own_max: Some(tokens),
            carried_max: Some(tokens),
            scratch: engine::ScratchBytes {
                slot_bytes: layout.slots.clone(),
                lane_bytes: layout.work_elems.saturating_mul(4),
                lane_cap: layout.work_lanes,
                room_bytes: self
                    .arena
                    .rs_rooms()
                    .iter()
                    .find(|&&(at, _)| at == tokens)
                    .map_or(0, |&(_, bytes)| bytes),
                pad: 256,
            },
        })
    }

    /// Backs every seat's run, its pages and its record: what a caller
    /// firing seat-addressed lanes directly asks before it opens a seat,
    /// with no runtime committing ahead of it.
    pub fn back_seats(&mut self) -> Result<()> {
        self.pools.commit_seats(0, 0)
    }

    /// The chunk pool's layout.
    #[must_use]
    pub fn pool_layout(&self) -> Layout {
        *self.pools.layout()
    }

    /// Each ring-filled weight cache's ring: its floor's slots and the
    /// slots of pool chunks lent to it now.
    #[must_use]
    pub fn weight_rings(&self) -> Vec<(u32, u32)> {
        self.pools
            .weight_caches()
            .iter()
            .filter_map(crate::store::streamed::Cache::ring_size)
            .collect()
    }

    /// The page ids kernels address kv list slot refs `refs` by.
    pub fn kv_page_ids(&self, refs: &[u32]) -> Result<Vec<u32>> {
        self.pools.kv_pages(refs, None)
    }

    /// How the pool's page ids name their slots, and the buffers it spans.
    #[must_use]
    pub fn page_ids(&self) -> (crate::store::pool::PageIds, usize) {
        (self.pools.page_ids(), self.pools.parts())
    }

    /// See `Engine::commit_segments`.
    pub fn commit_segments(&mut self, segments: u32) -> Result<()> {
        self.pools.commit_segments(segments)
    }

    /// See `WeightCache::set_residency`: every frame drains, blocks newly
    /// named a slot land in it, and every address table is rewritten
    /// before the next fire. A held set naming every atom gives back the
    /// tables' own copies (`store::streamed`).
    pub fn weight_residency(&mut self, residency: &engine::chunk::WeightResidency) -> Result<()> {
        if self.pools.weight_caches().is_empty() && residency.resident.is_empty() {
            return Ok(());
        }
        // A change of the rings' loan alone (the shard pool taking lent
        // chunks back for kv, or lending more): the slots it changes, no
        // table rewritten whole, the queue drained only where a slot given
        // back holds an atom a commit in flight may read.
        if self.pools.lends_only(residency) {
            if self.pools.ring_returns_held(residency) {
                self.drain()?;
            }
            return self.pools.ring_relend(residency);
        }
        self.drain()?;
        let mut frame = self.device.frame()?;
        self.pools.weight_residency(&mut frame, residency)?;
        frame.commit()?;
        self.pools.restage_weights()?;
        // The rings' slots seated ahead, the queue drained above: the
        // first fires read them, not the file.
        let warmed = self.pools.ring_warm()?;
        if warmed > 0 {
            tracing::info!(
                atoms = warmed,
                "the rings' empty slots seated from the serving file"
            );
        }
        Shell::hold_weight_hosts(
            &self.device,
            &self.handles,
            &mut self.weights,
            &mut self.pools,
        )?;
        let resident: Vec<bool> = self
            .pools
            .weight_caches()
            .iter()
            .map(crate::store::streamed::Cache::hosts_resident)
            .collect();
        let released = self.pools.release_weight_hosts();
        if !released.is_empty() {
            let empty = Buffer::zeroed(&self.device, 0)?;
            if resident.iter().any(|r| *r) {
                self.device
                    .hold_resident(released.iter().map(|(_, _, slab)| slab), false)?;
            }
            let mut freed = 0;
            for (param, handle, _) in &released {
                self.handles.rebind(*handle, &empty)?;
                freed += usize::from(self.weights.release_hosted(*param));
            }
            tracing::info!(
                tables = released
                    .iter()
                    .map(|(param, _, _)| param)
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                own_allocations = freed,
                "the held weight set names every block: the row-streamed tables' own copies \
                 are given back"
            );
        }
        Ok(())
    }

    pub(crate) fn private_weight_bytes(&self) -> u64 {
        self.weights.private_bytes() + self.pools.private_weight_bytes()
    }

    /// Puts the weights' own copies in the queue's residency set wherever a
    /// fire may read one in place: a cache whose atoms are not all in slots
    /// under a held set, and the load did not seat them all. A cache a held
    /// set seats whole reads none in place, whatever the caches beside it.
    fn hold_weight_hosts(
        device: &Context,
        handles: &Handles,
        weights: &mut Weights,
        pools: &mut Pools,
    ) -> Result<()> {
        let whole = pools.weights_whole()
            || pools
                .weight_caches()
                .iter()
                .all(crate::store::streamed::Cache::preseated);
        if whole {
            return Ok(());
        }
        let held = pools.weights_held();
        let mut opened = false;
        for cache in pools.weight_caches_mut() {
            // A ring-filled cache reads no weight in place: no window; nor
            // does one a held set seats whole (its copy is given back).
            if !cache.hosts_resident()
                && !cache.released()
                && !cache.ringed()
                && !(held && cache.whole())
            {
                // A weight the load reads out of the serving file gets a
                // window of its own now that a miss reads it in place.
                cache.open_files(|param, handle, grain| {
                    opened = true;
                    weights.open_filed(device, handles, param, handle, Some(grain), false)
                })?;
                device.hold_resident(cache.host_slabs(), true)?;
                cache.set_hosts_resident(true);
            }
        }
        if opened {
            pools.restage_weights()?;
        }
        Ok(())
    }

    /// See `WeightCache::uses`: each atom's reads since the last call.
    pub fn weight_uses(&mut self) -> Result<engine::chunk::WeightUses> {
        // No drain: the counters only grow, and a read takes what landed so
        // far (a fire still in flight counts toward the next read). The
        // runtime asks every governor tick; draining here stalled the frame
        // pipeline four times a second.
        self.pools.weight_uses()
    }

    /// Whether every streamed weight's own copy was given back (a held set
    /// naming every atom).
    #[must_use]
    pub fn weights_given_back(&self) -> bool {
        let caches = self.pools.weight_caches();
        !caches.is_empty() && caches.iter().all(crate::store::streamed::Cache::released)
    }

    /// The streamed weights' atoms named a slot, and all of them.
    #[must_use]
    pub fn weight_atoms(&self) -> (u64, u64) {
        self.pools
            .weight_caches()
            .iter()
            .map(crate::store::streamed::Cache::atoms)
            .fold((0, 0), |(a, b), (c, d)| (a + c, b + d))
    }

    /// See `Engine::commit_span`: the top `segments` span segments are
    /// backed before the runtime opens state in them.
    pub fn commit_span(&mut self, segments: u32) -> Result<()> {
        self.pools.commit_span(segments)
    }

    /// Each rung's tokens and the bytes of its rs scratch in the span.
    #[must_use]
    pub fn rs_rooms(&self) -> Vec<(u32, u64)> {
        self.arena.rs_rooms()
    }

    pub fn open(&mut self, slot: u32) -> Result<()> {
        if self.pools.has_state() {
            self.drain()?;
        }
        let record = self.pools.record(None, slot)?;
        self.pools.clear(&record)?;
        let seats = self.held.len() as u64;
        let held = self.held.get_mut(slot as usize).ok_or(Fault::Ceiling {
            what: "slots",
            need: u64::from(slot) + 1,
            have: seats,
        })?;
        *held = 0;
        Ok(())
    }

    pub fn copy_kv(&mut self, moves: &[engine::transfer::KvRun]) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut frame = self.device.frame()?;
        self.pools.copy_kv(&mut frame, moves)?;
        self.unsettled.submitted(frame.commit_async(None)?);
        Ok(())
    }

    /// Unstated `budget`: `seats` sequences' state and kv at `context`,
    /// within the free space less the platform's reserve
    /// ([`engine::disk::derived_need`], [`engine::disk::room`]).
    pub fn seat_disk_kv(
        &mut self,
        budget: Option<u64>,
        dir: Option<&std::path::Path>,
        seats: u32,
        context: u32,
    ) -> Result<u32> {
        // A stated 0 is no disk tier; unstated is derived below.
        let (Some(dir), false) = (dir, budget == Some(0)) else {
            return Ok(0);
        };
        let paging = self.pools.paging();
        let buffered = self
            .rs_buffers
            .as_ref()
            .map_or(0, crate::rs::Buffers::page_bytes);
        let budget = match budget {
            Some(bytes) => bytes,
            None => {
                let state_bytes = self.pools.state_slot_bytes() + buffered;
                let state_rows = if state_bytes > 0 { u64::from(seats) } else { 0 };
                let pages = u64::from(seats)
                    * u64::from(context).div_ceil(u64::from(paging.page_size.max(1)));
                let page_bytes = self.pools.page_bytes()?;
                let room = engine::disk::room(dir);
                // The guest state the device can hold live (the room a
                // guest program binds within): evicted, it has a home.
                let guest = self.pools.chunk_facts().guest_room_bytes();
                let need =
                    engine::disk::derived_need(state_rows, state_bytes, pages, page_bytes, guest);
                let bytes = need.min(room.for_us());
                // Its inputs, stated at load: what the field rules on.
                tracing::info!(
                    "backend-metal: the unstated disk tier: {bytes} bytes of a derived need of \
                     {need} bytes ({seats} seats x (state {state_bytes} B + {context} tokens of \
                     kv in {} pages of {page_bytes} B) + {guest} B of guest state the device \
                     holds live), within {} under {}: {room}",
                    context.div_ceil(paging.page_size.max(1)),
                    room.for_us(),
                    dir.display(),
                );
                bytes
            }
        };
        self.pools.seat_disk(dir, budget)
    }

    /// No rs buffer pages: the buffer's rows live in the records.
    #[must_use]
    pub fn buffer_pages(&self) -> u32 {
        0
    }

    pub fn copy_state(&mut self, moves: &[(u32, u32)]) -> Result<()> {
        self.copy_records(moves, &[])
    }

    /// A fire's record forks before it (`cow != run`): the state pieces'
    /// slots and, on a windowed load, the rings' (`layout::RING`), copied
    /// whole run onto cow in one frame (copy on first fold:
    /// the fire then reads and writes the cow side).
    pub fn copy_records(&mut self, state: &[(u32, u32)], rings: &[(u32, u32)]) -> Result<()> {
        let state = if self.pools.has_state() { state } else { &[] };
        if state.is_empty() && rings.is_empty() {
            return Ok(());
        }
        let mut frame = self.device.frame()?;
        if !rings.is_empty() {
            // A ring piece is one chunk's run of window slots (the slot refs
            // `windowed_pages` reads it by): copied slot by slot, of the
            // load's one window table (the buffer's).
            for k in 0..1usize {
                let per = self.pools.window_slots_a_chunk(k)?;
                let mut copies = Vec::with_capacity(rings.len() * per as usize);
                for &(run, cow) in rings {
                    for j in 0..per {
                        copies.push((
                            self.pools.window_slot_offset(k, run * per + j)?,
                            self.pools.window_slot_offset(k, cow * per + j)?,
                        ));
                    }
                }
                self.pools.copy_window_slots(&mut frame, k, &copies)?;
            }
            if !self.pools.has_state() {
                residency::carry_folds(&mut self.frozen_ahead, rings);
            }
        }
        self.copy_fixed_slots(&mut frame, state)?;
        self.unsettled.of_fire(frame.commit_async(None)?);
        Ok(())
    }

    #[must_use]
    pub fn held(&self, slot: u32) -> u32 {
        self.held.get(slot as usize).copied().unwrap_or(0)
    }

    /// The Neural Engine's share of this load, if it has one.
    #[must_use]
    pub fn neural_engine(&self) -> Option<&crate::ane::Ane> {
        self.ane.as_ref()
    }

    #[must_use]
    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    #[must_use]
    pub fn inputs(&self) -> Vec<poem_ir::InputDecl> {
        self.feeds.decls(&self.trace, &self.compiled)
    }

    #[must_use]
    pub fn classes(&self) -> poem_ir::LaneClasses {
        let (trace, compiled) = (&self.trace, &self.compiled);
        let mut classes = poem_exec::feeds::lane_classes(trace, compiled, &self.outputs);
        // (the recipe lays every windowed row in a window's list, whatever the
        // context)
        let ringed = |paged: &_| matches!(paged, crate::store::TablePaging::Window(_));
        let listed = !self.pools.tables().iter().any(ringed);
        poem_exec::feeds::pageless(&mut classes, trace, compiled, listed);
        classes
    }

    #[must_use]
    pub fn compiled_model(&self) -> &CompiledModel {
        &self.compiled
    }

    #[must_use]
    pub fn budget(&self) -> &Budget {
        &self.budgets.tokens
    }

    #[must_use]
    pub fn budgets(&self) -> &Budgets {
        &self.budgets
    }

    #[must_use]
    pub fn patch_element(&self) -> Option<Dtype> {
        self.patch_seat.map(|seat| seat.dtype)
    }

    #[must_use]
    pub fn patch_limits(&self) -> (u32, u32) {
        self.patch_seat.map_or((0, 0), |seat| {
            (
                u32::try_from(seat.images).unwrap_or(u32::MAX),
                u32::try_from(seat.rows).unwrap_or(u32::MAX),
            )
        })
    }

    /// The voxel inputs the load reads, by id.
    #[must_use]
    pub fn voxel_inputs(&self) -> &[poem_exec::feeds::Seat] {
        &self.voxel_inputs
    }

    /// Whether the load seats a voxel axis.
    #[must_use]
    pub fn seats_voxels(&self) -> bool {
        self.voxel_seat.is_some()
    }

    #[must_use]
    pub fn voxel_limits(&self) -> (u32, u32) {
        self.voxel_seat.map_or((0, 0), |seat| {
            (
                u32::try_from(seat.clips).unwrap_or(u32::MAX),
                u32::try_from(seat.rows).unwrap_or(u32::MAX),
            )
        })
    }

    #[must_use]
    pub fn weighed(&self) -> Option<&crate::top::Weighed> {
        self.weighed.as_ref()
    }

    #[must_use]
    pub fn paging(&self) -> Paging {
        self.pools.paging()
    }

    /// The context this load's tables and fires are sized for; past its
    /// paging's where the lay shortened a fitted context it could not lay
    /// again at (`PreparedLoad::load`), and the load is prepared again.
    #[must_use]
    pub fn sized_for(&self) -> u32 {
        self.sized_for
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    #[must_use]
    pub fn cores(&self) -> Option<u32> {
        self.device.cores()
    }

    #[must_use]
    pub fn tuning(&self) -> &crate::kernels_metal::Tuning {
        &self.tuning
    }

    #[must_use]
    pub fn max_buffer(&self) -> u64 {
        self.device.max_buffer()
    }

    #[must_use]
    pub fn working_set(&self) -> u64 {
        self.device.working_set()
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn own_memory_in_use(&self) -> Option<u64> {
        Some(self.device.allocated())
    }

    /// The device's memory as one ledger, read off the owners that hold it
    /// now: nothing is counted on the side, so it cannot drift from them.
    /// `outside` is what the device held before the load; what the driver
    /// takes since is what an [`Shell::audit`] finds beside the entries.
    #[must_use]
    pub fn ledger(&self) -> engine::memory::Ledger {
        use engine::memory::Class::{Fire, Model, Outside, State};
        let mut ledger = engine::memory::Ledger::new(
            self.pools.layout().chunk_bytes,
            self.budget
                .map_or(self.working_set(), |budget| budget.min(self.working_set())),
        );
        let (ane_model, ane_fire, ane_staging) =
            self.ane.as_ref().map_or((0, 0, 0), crate::ane::Ane::bytes);
        let entries = [
            (Outside, "before the load", self.outside),
            (
                Outside,
                "pipelines and libraries built (measured)",
                self.pipelines.built_bytes(),
            ),
            (
                Model,
                "engine tables run (adapter banks, weight-cache tables, state maps, n-gram constants), reserved",
                self.pools.tables_run_bytes(),
            ),
            (
                Model,
                "ane surfaces (IOSurfaces the Neural Engine maps itself: outside the pool by the OS)",
                ane_model,
            ),
            (
                State,
                "pool",
                self.pools.held_bytes()
                    - self.pools.span_held_bytes()
                    - self.pools.tables_run_bytes(),
            ),
            (
                Fire,
                "activation span (arena, staged inputs, readout, rs scratch, kernel scratch, guest scratch and batch tables), reserved",
                self.pools.span_reserved_bytes(),
            ),
            (
                Fire,
                "ane fire surfaces (IOSurfaces outside the pool by the OS)",
                ane_fire,
            ),
            (
                Fire,
                "ane staging (fixed buffers of the opt-in Neural Engine path, for the load's life)",
                ane_staging,
            ),
            (
                Fire,
                "nan flags",
                self.nan_flags.as_ref().map_or(0, Buffer::bytes),
            ),
        ];
        for (owner, bytes) in self.weights.lines() {
            ledger.enter(Model, owner, bytes);
        }
        for (class, owner, bytes) in entries {
            ledger.enter(class, owner, bytes);
        }
        ledger
    }

    /// The ledger against what the device holds for this process now.
    #[must_use]
    pub fn audit(&self) -> engine::memory::Audit {
        // The span is entered whole, backed or not: the bytes it has not
        // backed yet are the device's too, as far as the ledger counts. The
        // heaps kept spare for it back it as much as its mapped ones (the
        // device holds both); counted unbacked too, they were counted twice.
        let unbacked = self
            .pools
            .span_reserved_bytes()
            .saturating_sub(self.pools.span_held_bytes() + self.pools.span_spare_bytes());
        self.ledger().audit(self.device.allocated() + unbacked)
    }

    pub fn bind_thread(&self) -> Result<()> {
        self.device.bind_thread()
    }

    #[must_use]
    pub fn compiled(&self) -> u64 {
        self.pipelines.compiled()
    }

    /// Where `value`'s rectangle lies in the arena: its offset, width and dtype.
    fn plane_row(&self, prepared: &Prepared<'_>, value: ValueId) -> Result<(u64, u32, Dtype)> {
        let rect = prepared.slots.0[value.0 as usize].ok_or_else(|| Fault::Unbound {
            what: format!(
                "value {}, an output, which the carve gave no rectangle",
                value.0
            ),
        })?;
        let row = self.handles.get(rect.buf).ok_or_else(|| Fault::Unbound {
            what: format!(
                "handle {}, an output's, which this fire minted no row for",
                rect.buf
            ),
        })?;
        if crate::device::alloc::slab_id(row.slab())
            != crate::device::alloc::slab_id(self.arena.store().slab())
        {
            return Err(Fault::Unbound {
                what: format!(
                    "value {}, an output this carve did not put in the arena, which an \
                     epilogue is bound against",
                    value.0
                ),
            });
        }
        Ok((row.offset(), rect.width, rect.dtype))
    }

    /// What a lane of `class` is read back through on the host: the last
    /// float row or voxel output its class writes.
    pub(crate) fn readback(&self, class: usize) -> Option<&poem_exec::feeds::ClassOutput> {
        self.outputs
            .iter()
            .rfind(|out| out.classes.contains(class) && read_back(out))
    }

    /// The row a lane is read back at, in the arena, with its output's name,
    /// width and element bytes; `None` for a lane read back through a grid.
    fn readback_row(
        &self,
        p: &Prepared<'_>,
        row: &poem_exec::fire::LaneRow,
    ) -> Result<Option<ReadbackRows>> {
        let Some(out) = self.readback(row.class as usize) else {
            return Ok(None);
        };
        if out.grid.is_some() {
            return Ok(None);
        }
        let (offset, width, dtype) = self.plane_row(p, out.values[0])?;
        let element = poem_compiler::arena::elem_bytes(dtype).unwrap_or(0);
        // An output gathered at the readout rows holds the lane's requested rows
        // contiguously starting at `readout_first[source]`; one written over every
        // token row holds either the lane's stated `readout` offsets or its last row.
        let source = row.source as usize;
        let rows: Vec<u32> = if out.decl.readout {
            let first = p.readout_first.get(source).copied().unwrap_or(0);
            let count = p.readout_count.get(source).copied().unwrap_or(1);
            (first..first.saturating_add(count)).collect()
        } else if let Some(stated) = p.lanes.get(source).and_then(|l| l.readout)
            && !stated.is_empty()
        {
            stated.iter().map(|&r| row.row_offset + r).collect()
        } else {
            vec![row.row_offset + row.rows - 1]
        };
        Ok(Some((out.decl.name.clone(), offset, rows, width, element)))
    }

    /// Every lane the fire reads back, by its place in the step, and the
    /// bytes their rows take.
    fn readbacks(&self, p: &Prepared<'_>) -> Result<(Vec<(usize, ReadbackRows)>, u64)> {
        let mut planned = Vec::new();
        for row in p.composition.lanes() {
            if let Some(read) = self.readback_row(p, row)? {
                planned.push((row.source as usize, read));
            }
        }
        let slots: u64 = planned.iter().map(|(_, read)| read.2.len() as u64).sum();
        Ok((planned, slots.saturating_mul(self.readout_row_bytes)))
    }

    /// The buffer a fire that reads back more rows than its arm's seat holds
    /// lands them in, asked for before the fire holds anything. Where the
    /// device gives none, the lane that reads the most is refused.
    fn readout_room(&self, p: &Prepared<'_>) -> Result<Option<Buffer>> {
        if !(self.host_rows || self.rows_wanted) {
            return Ok(None);
        }
        let (planned, needed) = self.readbacks(p)?;
        if needed <= self.readout[self.arena.current()][p.arm].bytes() {
            return Ok(None);
        }
        let most = (planned.iter())
            .map(|(lane, read)| (read.2.len(), *lane))
            .max_by_key(|&(rows, lane)| (rows, std::cmp::Reverse(lane)));
        match (Buffer::zeroed(&self.device, needed), most) {
            (Err(why), Some((rows, lane))) => Err(Fault::ReadoutRoom {
                lane: lane as u32,
                rows: rows as u64,
                why: why.to_string(),
            }),
            (made, _) => made.map(Some),
        }
    }

    #[must_use]
    pub fn frames_in_flight(&self) -> usize {
        self.arms.depth()
    }

    #[must_use]
    pub fn airborne_steps(&self) -> usize {
        self.inflight.len()
    }

    /// Whether a step stages now without waiting on the device: an arm is
    /// free, or the oldest step in flight has landed and its harvest frees
    /// one.
    #[must_use]
    pub fn stages_without_waiting(&self) -> bool {
        self.inflight.len() < self.arms.depth()
            || self
                .inflight
                .front()
                .is_some_and(|flight| flight.pending.landed())
    }

    /// Whether a step attaching `instances` stages now without waiting on
    /// the device: an arm is free ([`Self::stages_without_waiting`]), and
    /// no frame its fence waits out (its instances' own past what each may
    /// keep in flight, and those of the instances sharing their rings) is
    /// still to land.
    #[must_use]
    pub fn step_stages_without_waiting(&self, instances: &[engine::InstanceId]) -> bool {
        self.stages_without_waiting() && !self.fence_waits(instances, true)
    }

    /// Whether this shard serves its frames alone: no tensor-parallel peer
    /// and no pipeline stage beside it whose frames step with its own.
    #[must_use]
    pub fn serves_alone(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        if self.tp.is_some() {
            return false;
        }
        self.host_comm.is_none()
    }

    #[must_use]
    pub fn weights_warm(&self) -> bool {
        self.weights.warm()
    }

    /// The kv pool's bytes with memory behind them now, and the most that
    /// ever had at once. Both equal the pool for a fixed pool.
    #[must_use]
    pub fn pool_residency(&self) -> (u64, u64) {
        (self.pools.committed_bytes(), self.pools.high_water_bytes())
    }

    #[must_use]
    pub fn footprint(&self) -> (u64, u64, u64, u64) {
        (
            self.weights.bytes(),
            self.arena.bytes(),
            self.pools.bytes(),
            self.arena.io_bytes(),
        )
    }

    pub fn reload_weights(
        &mut self,
        contract: &checkpoint::contract::ModelContract,
        path: &std::path::Path,
        torn: &mut bool,
    ) -> Result<(u32, u64)> {
        if self.ane.is_some() {
            return Err(Fault::Load(checkpoint::error::Error::Unsupported(
                "this load runs part of the model on the Neural Engine, which holds its own \
                 copy of those weights; restart the server on the new checkpoint instead"
                    .into(),
            )));
        }
        self.drain()?;
        self.weights.reload(&self.trace, contract, path, torn)
    }

    pub fn fire(&mut self, lanes: &[Lane<'_>]) -> Result<Vec<Vec<f32>>> {
        let seated: Vec<Seated<'_>> = lanes.iter().copied().map(Seated::of).collect();
        self.fire_seated(&seated)
    }

    pub fn fire_seated(&mut self, lanes: &[Seated<'_>]) -> Result<Vec<Vec<f32>>> {
        self.fire_attached(lanes, &[])
    }

    pub fn fire_attached(
        &mut self,
        lanes: &[Seated<'_>],
        attachments: &[Attached],
    ) -> Result<Vec<Vec<f32>>> {
        use engine::frame::Shell as FrameShell;
        let asked = std::mem::replace(&mut self.rows_wanted, true);
        let answer = (|| {
            let prepared = FrameShell::prepare(
                self,
                StepView {
                    lanes,
                    attachments,
                    media: &[],
                    clips: &[],
                    done: None,
                },
                None,
            )?;
            let enqueued = FrameShell::enqueue(self, prepared)?;
            let landed = FrameShell::settle(self, enqueued)?;
            Ok(self
                .rows_of(&landed)?
                .into_iter()
                .map(|(_, _, _, row)| row)
                .collect())
        })();
        self.rows_wanted = asked;
        answer
    }

    /// Beam `beam`'s page list of instance `id`'s beam group, as its last
    /// fire left it (`Engine::beam_list`): every fire in flight lands first.
    pub fn beam_list(&mut self, id: engine::InstanceId, beam: u32) -> Result<Vec<u32>> {
        self.drain()?;
        self.programs.beam_list(id, beam)
    }

    pub fn drain(&mut self) -> Result<()> {
        while !self.inflight.is_empty() {
            self.harvest_one()?;
        }
        // (their verdict is for who settles them, and the fires behind them)
        self.unsettled.wait();
        Ok(())
    }

    #[must_use]
    pub fn pool_ring(&self) -> Option<&crate::store::RingRows> {
        self.pools.ring()
    }

    #[must_use]
    pub fn state_slot_bytes(&self) -> u64 {
        self.pools.state_slot_bytes()
    }

    #[must_use]
    pub fn serves_rs_verbs(&self) -> bool {
        self.rs_layout.is_some()
    }

    /// An rs-list slot's bytes; none where nothing buffers.
    #[must_use]
    pub fn buffer_bytes(&self) -> u64 {
        self.pools.layout().rs.map_or(0, |rs| rs.slot_bytes)
    }

    /// Seat `slot`'s state rows, one after another.
    /// The planes [`Shell::state_bytes`] lays end to end: each state row's
    /// trace cache index, bytes and dtype.
    #[must_use]
    pub fn state_planes(&self) -> Vec<(u32, u64, Dtype)> {
        self.pools.state_planes()
    }

    pub fn state_bytes(&mut self, slot: u32) -> Result<Vec<u8>> {
        self.drain()?;
        let record = self.pools.record(None, slot)?;
        self.pools.read_record(&record)
    }

    /// Each lane's read-back rows: `(output_name, row_count, width, flattened_f32s)`.
    pub fn rows_of(&mut self, landed: &Landed) -> Result<Vec<LaneRows>> {
        self.harvest_through(landed.seq)?;
        self.landed
            .remove(&landed.seq)
            .ok_or_else(|| Fault::Unbound {
                what: format!(
                    "step {}'s rows, which have already been taken, or were let go when \
                     the frame after its own was submitted",
                    landed.seq
                ),
            })
    }
}

struct Walked {
    frame: Frame,
    launches: u32,
}

pub struct StepView<'a> {
    pub lanes: &'a [Seated<'a>],
    pub attachments: &'a [Attached],
    pub media: &'a [Media<'a>],
    pub clips: &'a [Clips<'a>],
    pub done: Option<Done>,
}

#[derive(Debug, Clone, Copy)]
pub struct Clips<'a> {
    pub lane: u32,
    pub boxes: &'a [[u32; 3]],
    pub payload: &'a [u8],
    /// The voxel input a host `payload` feeds.
    pub input: u32,
}

/// A load's capturing lanes' score rows ([`poem_ir::Dim::Capturing`]):
/// each one's key row (`keys` f32s, the load's context) and page row
/// (`pages` f32s), laid together as state of its reader instance, in its
/// `Instance` slots after its tables ([`crate::program::Plane::facts`]). `classes` are the classes that
/// compute them: a lane of one captures. The two tables of a fire's lanes'
/// row starts the kernels read, one u64 a lane, lie in its arm's staged
/// inputs ([`crate::inputs::Inputs::stage_captures`]).
pub struct CaptureLayout {
    keys: u32,
    pages: u32,
    page_size: u32,
    classes: poem_ir::ClassSet,
}

/// What a capturing lane's rows take of its reader's state: its key row and
/// its page row, each at a binding's alignment.
fn capture_row_bytes(keys: u32, pages: u32) -> (u64, u64) {
    let at = |floats: u32| (u64::from(floats) * 4).next_multiple_of(256);
    (at(keys), at(pages))
}

impl CaptureLayout {
    fn of(
        outputs: &[poem_exec::feeds::ClassOutput],
        context: u32,
        page_size: u32,
    ) -> Option<CaptureLayout> {
        let mut classes = poem_ir::ClassSet::default();
        for out in outputs
            .iter()
            .filter(|out| matches!(out.decl.name.as_str(), "attn.scores" | "attn.scores.pages"))
        {
            for class in out.classes.iter() {
                classes.insert(class);
            }
        }
        if classes.is_empty() {
            return None;
        }
        Some(CaptureLayout {
            keys: context,
            pages: context.div_ceil(page_size.max(1)),
            page_size: page_size.max(1),
            classes,
        })
    }

    /// What a capturing lane's rows take of a guest region, together.
    #[must_use]
    pub fn member_bytes(&self) -> u64 {
        let (keys, pages) = capture_row_bytes(self.keys, self.pages);
        keys + pages
    }
}

/// A fire's capturing lanes' rows: each source lane and the reader
/// instance holding its key row and page row.
#[derive(Clone, Debug, Default)]
pub struct CaptureRows(Vec<(u32, engine::InstanceId)>);

pub struct Prepared<'a> {
    /// The fire's beam groups' head step, staged in its arm's inputs
    /// (`crate::beam`); `None` where it has none.
    beam: Option<crate::inputs::BeamStaged>,
    /// Its fault words' reader and, a word each, the lane and instance it
    /// faults.
    beam_check: Option<(crate::inputs::WordReader, Vec<(usize, engine::InstanceId)>)>,
    /// Where this fire's capturing lanes' score rows lie.
    capture_rows: CaptureRows,
    /// The fresh state records its lanes begin, zeroed at the head of its
    /// command buffer.
    zeroed: Vec<Vec<u32>>,
    /// The record key for each state generated at a snapshot row.
    snapshot_records: Vec<u32>,
    /// What the fire reports where it settles: each port-placed reporting
    /// lane's written end.
    ends: Vec<engine::KvWrites>,
    lanes: &'a [Seated<'a>],
    input_feeds: Vec<InputFeedPlan>,
    /// Token rows a pass in flight puts: the row, and its cell
    /// ([`Shell::feed_tokens`]).
    token_feeds: Vec<TokenFeed>,
    /// Rotation rows copied from a positions cell before the forward.
    position_feeds: Vec<(u32, crate::device::Buffer, u64)>,
    merge_lands: Vec<MergeLand>,
    attachments: &'a [Attached],
    done: Option<Done>,
    arm: usize,
    composition: Composition,
    readout_first: Vec<u32>,
    readout_count: Vec<u32>,
    descriptor: FireDescriptor,
    seats: Vec<Seat>,
    tables: Vec<std::borrow::Cow<'a, [u32]>>,
    windows: Windows,
    slots: SlotTable,
    caches: CacheTable,
    bindings: FireBindings,
    demand: Demand,
    /// What the fire touches on the device, in the span's view: mapped as
    /// it is enqueued ([`Pools::touch`]), so a dry fire maps none.
    touched: Vec<(u64, u64)>,
    /// Where its read-back rows land, past what its arm's seat holds.
    readout_overflow: Option<Buffer>,
}

impl PreparedPhase for Prepared<'_> {
    fn demand(&self) -> Demand {
        self.demand
    }
}

pub struct Enqueued<'a> {
    pending: Pending,
    seq: u64,
    arm: usize,
    lanes: usize,
    launches: u32,
    /// Each attached instance and the step's lanes it is attached at.
    attached: Vec<(engine::InstanceId, std::ops::Range<u32>)>,
    /// Each lane's read-back rows: `(output_name, slot_start, row_count, width, element_bytes)`.
    readbacks: Vec<Option<Readback>>,
    /// On-demand readback buffer used only when multi-row `Readout::Rows(_)` exceeds
    /// the pooled `max_lanes` readout region.
    readout_overflow: Option<Buffer>,
    /// What the harvest tells the completion sink, where the engine settles
    /// inside submit.
    told: Option<Told>,
    /// The beam fault words the harvest reads, where it tells the sink.
    beam_check: Option<(crate::inputs::WordReader, Vec<(usize, engine::InstanceId)>)>,
    step: PhantomData<&'a ()>,
}

impl EnqueuedPhase for Enqueued<'_> {
    fn launches(&self) -> u32 {
        self.launches
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Landed {
    pub seq: u64,
    pub lanes: usize,
    pub launches: u32,
}

/// Launches a live encode commits ahead of the rest of its fire. Encoding
/// a launch costs the host a fraction of a microsecond and running one costs
/// the device tens, so a head this long keeps the device busy while the host
/// encodes the tail: a 64-layer verify fire is some 1700 launches and 0.6 ms
/// of encoding the device otherwise sat out.
#[cfg(target_vendor = "apple")]
const HEAD_LAUNCHES: u32 = 64;

fn fire_trace(line: impl FnOnce() -> String) {
    use std::sync::OnceLock;
    use std::time::Instant;
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    if !crate::diag::on().fire_trace {
        return;
    }
    let began = BEGAN.get_or_init(Instant::now);
    println!("[fire t_us={} {}]", began.elapsed().as_micros(), line());
}

struct Flight {
    seq: u64,
    arm: usize,
    lanes: usize,
    pending: Pending,
    /// Each attached instance and the step's lanes it is attached at.
    attached: Vec<(engine::InstanceId, std::ops::Range<u32>)>,
    readbacks: Vec<Option<Readback>>,
    readout_overflow: Option<Buffer>,
    told: Option<Told>,
    beam_check: Option<(crate::inputs::WordReader, Vec<(usize, engine::InstanceId)>)>,
}

/// A token row copied from a cell on the device before the forward: the
/// pass of `instance` in flight puts it, so the host never read it.
pub(crate) struct TokenFeed {
    row: u32,
    buffer: crate::device::Buffer,
    cell: u64,
    instance: engine::InstanceId,
}

/// The attachments whose device-fed id, now embedded, names no row of the
/// token table's `vocab`: each faults its own lanes alone. The kernel lands
/// row 0 for such an id, so nothing else would say so.
fn fed_faulted(
    fed: &[(
        std::ops::Range<u32>,
        engine::InstanceId,
        crate::inputs::WordReader,
    )],
    vocab: u32,
) -> Vec<Faulted> {
    fed.iter()
        .filter_map(|(lanes, instance, id)| {
            let id = id.read().into_iter().find(|&id| id >= vocab)?;
            let why = format!(
                "instance {instance}: token {id} is out of range for a vocabulary of {vocab}"
            );
            Some((lanes.clone(), *instance, why))
        })
        .collect()
}

/// The lanes a fire's beam fault words fault.
fn beam_faulted(
    check: &(crate::inputs::WordReader, Vec<(usize, engine::InstanceId)>),
) -> Vec<Faulted> {
    let (reader, lanes) = check;
    reader
        .read()
        .into_iter()
        .zip(lanes)
        .filter(|(word, _)| *word != 0)
        .map(|(word, &(lane, instance))| {
            let at = u32::try_from(lane).unwrap_or(u32::MAX);
            (
                at..at + 1,
                instance,
                engine::beam::fault_reason(word, lane, "backend-metal"),
            )
        })
        .collect()
}

/// A fire's word to its completion sink, given why its buffer failed, or
/// the attached instances whose epilogues faulted: their lanes, the
/// instance and why.
/// What a harvest tells the completion sink: why the step was lost, the
/// lanes that faulted, and the next tokens it left its instances.
type Told = Box<
    dyn Fn(
            Option<String>,
            &[Faulted],
            Vec<engine::SettledTokens>,
            Vec<(engine::InstanceId, u32, Vec<u8>)>,
        ) + Send,
>;

/// An attached instance whose epilogue did not commit: the step's lanes it
/// is attached at, the instance, and why.
type Faulted = (std::ops::Range<u32>, engine::InstanceId, String);

impl engine::frame::Shell for Shell {
    type Step<'a> = StepView<'a>;
    type Prepared<'a> = Prepared<'a>;
    type Enqueued<'a> = Enqueued<'a>;
    type Settled = Landed;
    type Error = Fault;

    fn prepare<'a>(
        &mut self,
        step: StepView<'a>,
        prev: Option<&Prepared<'a>>,
    ) -> Result<Prepared<'a>>
    where
        Self: 'a,
    {
        let _ = prev;
        // Taken first: a step refused before its prologues takes the ones
        // run ahead for it with it, and the next step runs its own.
        let resolved = std::mem::take(&mut self.pre_resolved_prologues);
        self.pools.weights_ready()?;
        self.admit_attachments(step.lanes, step.attachments)?;
        if resolved {
            // Prologues were already run in `resolve_step_control` for this step.
        } else {
            let lanes = step.lanes;
            let passes: Vec<u64> = (step.attachments.iter())
                .map(|attached| {
                    let span = attached.lane..attached.lane + attached.lanes.max(1);
                    poem_exec::prologue::pass(span.filter_map(|lane| {
                        let seated = lanes.get(lane as usize)?;
                        Some((seated.lane.slot, seated.lane.tokens, seated.positions))
                    }))
                })
                .collect();
            self.fire_prologues(step.attachments, &passes)?;
        }
        // A step refused here carries no set's written end.
        let written = self.written.clone();
        let staged = self.stage(step).and_then(|mut prepared| {
            prepared.readout_overflow = self.readout_room(&prepared)?;
            Ok(prepared)
        });
        if let Err(fault) = &staged {
            self.written = written;
            // A lane refused after the prologues ran: the passes beside it,
            // submitted again, run theirs once.
            if let Some(lane) = fault.lane() {
                self.prologues.refused(&[lane]);
            }
        }
        staged
    }

    fn enqueue<'a>(&mut self, mut prepared: Prepared<'a>) -> Result<Enqueued<'a>>
    where
        Self: 'a,
    {
        if let Some(keepalive) = &self.keepalive {
            keepalive.touch();
            keepalive.begin();
        }
        fire_trace(|| {
            let lanes: Vec<String> = prepared
                .lanes
                .iter()
                .map(|lane| format!("{}+{}", lane.held.unwrap_or(0), lane.lane.tokens.len()))
                .collect();
            format!(
                "encode-begin rows={} lanes=[{}]",
                prepared.descriptor.rows,
                lanes.join(" ")
            )
        });
        // The profile printed below is this fire's alone: what the device
        // ran since the last fire (the load's tuning and warm runs before
        // the first, behind-serving slices between fires) is let go.
        crate::encode::reset_kernel_profile();
        // What the fire touches of the carve is mapped before it runs.
        self.pools.touch(&prepared.touched)?;
        // A fire that commits its work in parts as it is encoded (the host
        // reads or fills between them, or each kernel is timed) can't map
        // its rs scratch after: all of it is mapped here.
        let parts = self.pools.rings() || self.host_comm.is_some();
        #[cfg(target_vendor = "apple")]
        let parts = parts || self.tp.is_some() || crate::encode::profiling();
        if let Some(seat) = prepared.bindings.rs.as_ref().filter(|_| parts) {
            self.pools.touch(&seat.laid())?;
        }
        let walked = self.walk_once(&prepared)?;
        // What its kernels were handed of the rs scratch, mapped before the
        // frame is committed: the slots the fire's path binds, at its rows.
        if let Some(seat) = prepared.bindings.rs.as_ref() {
            self.pools.touch(&seat.touched())?;
        }
        fire_trace(|| "forward-encoded".to_string());
        let profile = crate::encode::kernel_profile();
        if !profile.is_empty() {
            let total: u64 = profile.iter().map(|(_, ns, _)| ns).sum();
            eprintln!(
                "kernels: fire of {} row(s), {:.1} ms on the device:",
                prepared.descriptor.rows,
                total as f64 / 1e6
            );
            for (name, ns, launches) in profile.iter().take(crate::diag::on().kernel_profile.rows())
            {
                eprintln!(
                    "  {:>9.3} ms  {:>5} launch(es)  {name}",
                    *ns as f64 / 1e6,
                    launches
                );
            }
            crate::encode::reset_kernel_profile();
        }
        let mut frame = walked.frame;

        let mut readbacks = vec![None; prepared.lanes.len()];
        let readout_overflow = prepared.readout_overflow.take();
        if self.host_rows || self.rows_wanted {
            let (planned, needed) = self.readbacks(&prepared)?;
            let index = self.arena.current();
            if needed > 0 && readout_overflow.is_none() {
                // The rows the fire reads back, mapped and hosted before
                // its copies land in them.
                let at = self.readout[index][prepared.arm].at(0);
                self.pools.touch(&[(at, needed)])?;
                let region = &mut self.readout[index][prepared.arm];
                let (local, bytes) = region.extent();
                region.host_at(span_host(&self.pools, local, bytes)?);
            }
            let seat = &self.readout[index][prepared.arm];
            let mut next_slot = 0u32;
            for (source, (name, base_offset, indices, width, element)) in planned {
                let row_bytes = u64::from(width) * element;
                let slot_start = next_slot;
                let count = u32::try_from(indices.len()).unwrap_or(u32::MAX);
                for (k, at) in indices.into_iter().enumerate() {
                    let dst_off = u64::from(slot_start + k as u32) * self.readout_row_bytes;
                    if let Some(overflow) = readout_overflow.as_ref() {
                        frame.copy(
                            self.arena.store().slab(),
                            base_offset + u64::from(at) * row_bytes,
                            overflow.slab(),
                            dst_off,
                            row_bytes,
                        )?;
                    } else {
                        frame.copy(
                            self.arena.store().slab(),
                            base_offset + u64::from(at) * row_bytes,
                            seat.view().slab(),
                            seat.at(dst_off),
                            row_bytes,
                        )?;
                    }
                }
                next_slot = next_slot.saturating_add(count);
                readbacks[source] = Some((name, slot_start, count, width, element));
            }
        }

        let attached: Vec<(engine::InstanceId, std::ops::Range<u32>)> = self
            .encode_epilogues(&mut frame, &prepared)?
            .into_iter()
            .map(|instance| {
                let lanes = prepared
                    .attachments
                    .iter()
                    .find(|a| a.instance == instance && !a.adapter_only)
                    .map_or(0..0, |a| a.lane..a.lane + a.lanes.max(1));
                (instance, lanes)
            })
            .collect();
        fire_trace(|| "epilogues-encoded".to_string());

        self.advance(&prepared);

        let seq = self.airborne.enter();
        let counts = self.airborne.clone();
        let done = prepared.done.take();
        let ends = std::mem::take(&mut prepared.ends);
        let verdict = self.ane.as_ref().and_then(crate::ane::Ane::verdict);
        let lanes = u32::try_from(prepared.lanes.len()).unwrap_or(u32::MAX);
        // What the fire tells its completion sink once its buffer completed:
        // its folds and ends, or why it failed.
        // Each beam group's common slot word (the group fold), read once the buffer
        // completed: what the runtime folds the group's set to.
        let common_words: Vec<(engine::InstanceId, crate::program::held::HostWord)> = {
            let mut words: Vec<(engine::InstanceId, crate::program::held::HostWord)> = Vec::new();
            if let Some((_, lanes)) = prepared.beam_check.as_ref() {
                for &(_, instance) in lanes {
                    if words.iter().any(|&(at, _)| at == instance) {
                        continue;
                    }
                    if let Some(word) = self.programs.beam_common_word(instance) {
                        words.push((instance, word));
                    }
                }
            }
            words
        };
        let tell: Told = Box::new(
            move |refused: Option<String>, faulted: &[Faulted], next_tokens, outbound_cells| {
                let refused = refused.or_else(|| verdict.as_ref().and_then(|verdict| verdict()));
                if let Some(done) = done.as_ref() {
                    let outcome = match &refused {
                        None => {
                            let mut outcome = engine::StepOutcome::wrote(ends.clone());
                            for (lanes, instance, why) in faulted {
                                outcome.fault_lanes(lanes.clone(), Some(*instance), why);
                            }
                            outcome.beam_common = common_words
                                .iter()
                                .map(|&(instance, word)| (instance, word.read()))
                                .collect();
                            outcome.next_tokens = next_tokens;
                            outcome.outbound_cells = outbound_cells;
                            outcome
                        }
                        Some(why) => engine::StepOutcome::lost(
                            lanes,
                            engine::LostBy::Device,
                            format!(
                                "metal command buffer for frame {} step {}: {why}",
                                done.at.frame, done.at.step
                            ),
                        ),
                    };
                    (done.sink)(done.at, outcome);
                }
            },
        );
        // One frame in flight: the engine settles inside submit, and the sink
        // has each step's reports before submit returns, told from the
        // harvest on this thread once the buffer completed. More: the
        // completion handler tells it, so a landing never waits on the
        // lane's next activity. An attached instance's epilogue is read
        // there from its status words and the commit its harvest will make
        // (one pass airborne an instance, so nothing commits between); the
        // harvest commits it on this thread when the runtime publishes the
        // landed step (`Engine::publish_landed`).
        let beam_check = prepared.beam_check.take();
        let (in_handler, at_harvest, beam_at_harvest, beam_in_handler) = if self.arms.depth() == 1 {
            (None, Some(tell), beam_check, None)
        } else {
            let checks: Vec<(std::ops::Range<u32>, engine::InstanceId, Option<_>)> = attached
                .iter()
                .map(|(instance, lanes)| {
                    (
                        lanes.clone(),
                        *instance,
                        self.programs.epilogue_check(*instance),
                    )
                })
                .collect();
            (Some((tell, checks)), None, None, beam_check)
        };
        // The ids the device fed this fire, read where it lands: the host
        // had none to check before. With one frame in flight it feeds none.
        let fed = match self.vocab {
            Some(vocab) if in_handler.is_some() => {
                let inputs = &self.inputs[self.arena.current()][prepared.arm];
                let mut fed = Vec::with_capacity(prepared.token_feeds.len());
                for feed in &prepared.token_feeds {
                    let of = (prepared.attachments.iter())
                        .find(|a| a.instance == feed.instance && !a.adapter_only);
                    if let Some(a) = of {
                        let lanes = a.lane..a.lane + a.lanes.max(1);
                        fed.push((lanes, feed.instance, inputs.token_reader(feed.row)?));
                    }
                }
                Some((fed, vocab))
            }
            _ => None,
        };
        // A pipeline's last stage tells the next tokens each attached
        // instance's epilogue put with the step, from the completion handler:
        // the cell its next pass reads them from, named now that this pass
        // is staged ([`Programs::token_cell`] past the passes in flight), so
        // the group fills the next step's control without asking this
        // stage's lane thread, busy with another cohort's step.
        let token_reads: Vec<(engine::InstanceId, u32, crate::program::held::Held, u64)> =
            if in_handler.is_some() && self.host_comm.is_some() {
                let mut reads: Vec<_> = attached
                    .iter()
                    .filter(|(instance, _)| !self.programs.prologue_runs(*instance))
                    .filter_map(|(instance, lanes)| {
                        let (buf, cell) =
                            self.programs.token_cell_held(*instance).ok().flatten()?;
                        Some((
                            *instance,
                            lanes.end.saturating_sub(lanes.start).max(1),
                            buf,
                            cell,
                        ))
                    })
                    .collect();
                // And those of the instances this step's passes feed, one
                // token each: the step after it in the frame reads them.
                let feeding: Vec<engine::InstanceId> = attached.iter().map(|(i, _)| *i).collect();
                for (instance, held, at) in self.programs.fed_token_cells(&feeding) {
                    if !self.programs.prologue_runs(instance) {
                        reads.push((instance, 1, held, at));
                    }
                }
                reads
            } else {
                Vec::new()
            };
        // And the cells each attached instance's pass puts for the host to
        // read, so the host's takes do not wait on that thread either.
        let outbound_reads: Vec<(
            engine::InstanceId,
            u32,
            crate::program::held::Held,
            u64,
            usize,
        )> = if in_handler.is_some() && self.host_comm.is_some() {
            let mut reads = Vec::new();
            for (instance, _) in &attached {
                for (channel, buf, offset, bytes) in self.programs.host_read_puts(*instance)? {
                    reads.push((*instance, channel, buf, offset, bytes));
                }
            }
            reads
        } else {
            Vec::new()
        };
        // Capture the interior rings while the forward's source pages
        // still hold those rows, then fold the live rings for the next fire.
        let snapshots = std::mem::take(&mut self.window_snapshots);
        for (k, copies) in &snapshots {
            self.pools.fold_window_rows(&mut frame, *k, copies)?;
        }
        #[cfg(target_vendor = "apple")]
        if !snapshots.is_empty() {
            frame.next_pass()?;
        }
        // The windowed lanes' folds, after the forward that read their rows:
        // queue order lands them before any later fire reads the rings.
        let folds = std::mem::take(&mut self.window_folds);
        for (k, copies) in &folds {
            self.pools.fold_window_rows(&mut frame, *k, copies)?;
        }
        #[cfg(target_vendor = "apple")]
        if !folds.is_empty() {
            frame.next_pass()?;
        }
        let post_sends = self.encode_host_comm_post(&mut frame, &prepared)?;
        self.unsettled.ahead_of(&mut frame);
        #[cfg(target_vendor = "apple")]
        let tp_probe = self.tp.as_ref().map(crate::tp::TpGroup::probe);
        let host_probe = self.device.host_probe();
        let pending = frame.commit_async(Some(Box::new(move |refused: Option<String>| {
            counts.leave();
            // A step that ran past a poisoned TP group read slots no peer
            // wrote: refused, with why.
            #[cfg(target_vendor = "apple")]
            let refused =
                refused.or_else(|| tp_probe.as_ref().and_then(crate::tp::PoisonProbe::poisoned));
            // A step that awaited a host half that failed or never landed
            // read staging no exchange wrote: refused, as its harvest is.
            let refused = refused.or_else(|| host_probe.as_ref().and_then(|p| p.fault()));
            if let Some((tell, checks)) = in_handler.as_ref() {
                // Each pass's verdict, told where a pass staged after it reads
                // it (a failed frame commits none of them).
                let mut faulted: Vec<Faulted> = Vec::new();
                for (lanes, instance, check) in checks {
                    let Some(check) = check.as_ref() else {
                        continue;
                    };
                    let fault = match &refused {
                        Some(why) => Some(why.clone()),
                        None => check.fault(),
                    };
                    check.tell(fault.clone());
                    if refused.is_none()
                        && let Some(why) = fault
                    {
                        faulted.push((lanes.clone(), *instance, why));
                    }
                }
                if refused.is_none()
                    && let Some(check) = beam_in_handler.as_ref()
                {
                    faulted.extend(beam_faulted(check));
                }
                if refused.is_none()
                    && let Some((fed, vocab)) = fed.as_ref()
                {
                    faulted.extend(fed_faulted(fed, *vocab));
                }
                let next_tokens = if refused.is_none() {
                    token_reads
                        .iter()
                        .filter(|(instance, ..)| !faulted.iter().any(|(_, f, _)| f == instance))
                        .filter_map(|(instance, count, buf, cell)| {
                            let lanes = (0..u64::from(*count))
                                .map(|local| {
                                    let mut raw = [0u8; 4];
                                    buf.read(*cell + 4 * local, &mut raw).ok()?;
                                    Some(vec![u32::from_le_bytes(raw)])
                                })
                                .collect::<Option<Vec<_>>>()?;
                            Some(engine::SettledTokens {
                                instance: *instance,
                                lanes,
                                first_only: true,
                            })
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                // A pass that did not commit put nothing: none of its
                // instance's cells, and the host's takes ask the engine.
                let outbound_cells = if refused.is_none() {
                    outbound_reads
                        .iter()
                        .filter(|(instance, ..)| !faulted.iter().any(|(_, f, _)| f == instance))
                        .filter_map(|(instance, channel, buf, offset, bytes)| {
                            let mut cell = vec![0u8; *bytes];
                            buf.read(*offset, &mut cell).ok()?;
                            Some((*instance, *channel, cell))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                tell(refused, &faulted, next_tokens, outbound_cells);
            }
        })));
        let pending = match pending {
            Ok(pending) => pending,
            Err(fault) => {
                self.airborne.abandon();
                self.handles.rewind();
                return Err(fault);
            }
        };
        if !post_sends.is_empty()
            && let Err(fault) = pending
                .wait()
                .and_then(|()| self.flush_host_comm_post(&post_sends))
        {
            self.handles.rewind();
            return Err(fault);
        }

        // The runtime already knows each snapshot's boundary. Its kernels
        // generate state at that row, so no earlier occupant's fold follows it.
        for key in prepared.snapshot_records {
            self.frozen_ahead.remove(&key);
        }
        self.handles.rewind();

        Ok(Enqueued {
            pending,
            seq,
            arm: prepared.arm,
            lanes: prepared.lanes.len(),
            launches: walked.launches,
            attached,
            readbacks,
            readout_overflow,
            told: at_harvest,
            beam_check: beam_at_harvest,
            step: PhantomData,
        })
    }

    fn settle<'a>(&mut self, enqueued: Enqueued<'a>) -> Result<Landed>
    where
        Self: 'a,
    {
        let Enqueued {
            pending,
            seq,
            arm,
            lanes,
            launches,
            attached,
            readbacks,
            readout_overflow,
            told,
            beam_check,
            step: _,
        } = enqueued;
        self.arms.take(arm);
        fire_trace(|| format!("enqueue seq={seq} rows={lanes}"));
        self.inflight.push_back(Flight {
            seq,
            arm,
            lanes,
            pending,
            attached,
            readbacks,
            readout_overflow,
            told,
            beam_check,
        });
        Ok(Landed {
            seq,
            lanes,
            launches,
        })
    }
}

fn widen(raw: &[u8], stride: usize) -> Vec<f32> {
    match stride {
        4 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect(),
        _ => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| bf16(u16::from_le_bytes([pair[0], pair[1]])))
            .collect(),
    }
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn refused(fired: &crate::Fired, instance: engine::InstanceId) -> Fault {
    match fired {
        crate::Fired::Committed => Fault::program(
            "serve::epilogue",
            format!("instance {instance} committed, and nothing refused it"),
        ),
        crate::Fired::Blocked(channel) => Fault::program(
            "serve::epilogue",
            format!(
                "instance {instance}'s epilogue blocked on channel {channel} after the \
                 forward had run: the gate asked this before anything launched, so the \
                 ring moved underneath the fire"
            ),
        ),
        crate::Fired::Declined => Fault::program(
            "serve::epilogue",
            format!(
                "instance {instance}'s epilogue declined from inside its own kernel: a \
                 readiness guard the emitted code observed for itself refused the fire, \
                 and the cursors are where they were"
            ),
        ),
        crate::Fired::Faulted(why) => Fault::program(
            "serve::epilogue",
            format!("instance {instance}'s epilogue faulted and the instance is unusable: {why}"),
        ),
    }
}

fn narrow(n: u64) -> i32 {
    i32::try_from(n).unwrap_or(i32::MAX)
}

fn token_cell(grid: &mut Vec<i32>, boxed: [u32; 3], p: [u32; 3], row: u32) -> Option<u32> {
    if p.contains(&0) || (0..3).any(|k| !boxed[k].is_multiple_of(p[k])) {
        return None;
    }
    let [t, h, w] = [boxed[0] / p[0], boxed[1] / p[1], boxed[2] / p[2]];
    grid.extend([t, h, w, row].map(|n| narrow(u64::from(n))));
    row.checked_add(t.checked_mul(h)?.checked_mul(w)?)
}

fn token_refusal(lane: u32) -> Fault {
    Fault::Program {
        at: "serve::prepare",
        why: format!(
            "lane {lane} submits clips whose boxes do not divide by the plan's token patch \
             into its token rows"
        ),
    }
}

impl Shell {
    fn group_masks_of(
        &self,
        lanes: &[Seated<'_>],
        composition: &poem_exec::fire::Composition,
        group_of_lane: &[i32],
        packings: &[poem_exec::fire::Packed],
        clips_of: &[Option<&Clips<'_>>],
    ) -> Result<
        Vec<(
            poem_ir::Selection,
            poem_ir::Selection,
            poem_exec::fire::GroupMask,
        )>,
    > {
        let stated: Vec<Option<poem_exec::fire::LaneMask>> = lanes
            .iter()
            .map(|seated| {
                seated
                    .mask
                    .filter(|_| seated.kv_less)
                    .map(|masking| poem_exec::fire::LaneMask {
                        rows: masking
                            .masks()
                            .iter()
                            .map(|mask| mask.admitted(0..mask.total).collect())
                            .collect(),
                    })
            })
            .collect();
        if stated.iter().all(Option::is_none) {
            return Ok(Vec::new());
        }
        let refused = |why: String| Fault::Program {
            at: "serve::mask",
            why,
        };
        (self.feeds)
            .check_group_masks(composition.lanes(), |lane| stated[lane as usize].is_some())
            .map_err(poem_exec::Error::Fire)?;
        let fire = |fault| Fault::from(poem_exec::Error::Fire(fault));
        let mut guests = vec![poem_exec::fire::GuestRows::default(); lanes.len()];
        for row in composition.lanes() {
            let patch = self.token_patches[row.class as usize];
            let clips = clips_of
                .get(row.source as usize)
                .copied()
                .flatten()
                .filter(|_| patch.is_some())
                .map(|clips| clips.boxes);
            guests[row.source as usize] =
                poem_exec::fire::guest_rows(row, clips, patch).map_err(fire)?;
        }
        let masks: Vec<Option<&poem_exec::fire::LaneMask>> =
            stated.iter().map(Option::as_ref).collect();
        let packed = |select: poem_ir::Selection| {
            packings
                .iter()
                .find(|packed| packed.key == poem_exec::fire::PackingKey::of(select))
                .ok_or_else(|| {
                    refused(format!(
                        "no packing of selection {select:?} was staged for this fire"
                    ))
                })
        };
        let mut staged = Vec::new();
        for &(q, kv) in &self.feeds.ragged {
            if let Some(mask) = poem_exec::fire::group_mask(
                composition.lanes(),
                group_of_lane,
                packed(q)?,
                packed(kv)?,
                &masks,
                &guests,
            )
            .map_err(fire)?
            {
                staged.push((q, kv, mask));
            }
        }
        Ok(staged)
    }
}

/// Whether every row count of `fire` fits under `ceiling`.
/// Each activation rung's carve, `(tokens, map)` ascending: every power of
/// two of tokens from 1 under the widest fire whose carve is smaller than
/// the whole arena, then the whole arena for every fire.
/// Hosts rung `index`'s staged regions, zeroed (`on`), or drops their
/// host runs once frames leave the rung, so nothing writes the heaps
/// another rung lays there.
/// The host runs of `bytes` at `at` of the span's buffer: the range counts
/// the span from its own start.
/// The rows and lanes a fire's scratch is laid for ([`Shell::scratch_shadows`]):
/// its rows rounded up to a power of two to 256 and to a whole 256 past
/// it, its lanes to a power of two, neither past the rung's (`tokens`,
/// `lanes`). Few shapes, each laid once, none short of the fire.
fn scratch_bucket(rows: u64, lanes: u64, tokens: u32, max_lanes: u32) -> (u32, u32) {
    let rows = u32::try_from(rows).unwrap_or(u32::MAX).max(1);
    let rows = if rows <= 256 {
        rows.next_power_of_two()
    } else {
        rows.next_multiple_of(256)
    }
    .min(tokens.max(1));
    let lanes = u32::try_from(lanes)
        .unwrap_or(u32::MAX)
        .max(1)
        .next_power_of_two()
        .min(max_lanes.max(1))
        .min(rows);
    (rows, lanes)
}

fn span_host(pools: &Pools, at: u64, bytes: u64) -> Result<Vec<(u64, u64, std::ptr::NonNull<u8>)>> {
    let (_, span_at, _) = pools.span_view();
    pools.mapped_runs(pools.span().0 + (at - span_at), bytes)
}

/// An adapter landed in `Adapter` slots: its id, its slot refs, its clean host
/// planes copy (for reloadable re-upload on unpark), and the instances holding it.
#[derive(Debug, Clone)]
struct Landing {
    id: u32,
    refs: Vec<u32>,
    planes: Vec<(String, Vec<u8>)>,
    holders: std::collections::BTreeSet<engine::InstanceId>,
    active_holders: std::collections::BTreeSet<engine::InstanceId>,
}

fn host_rung(
    pools: &Pools,
    inputs: &mut [Vec<Inputs>],
    readout: &mut [Vec<crate::inputs::Region>],
    index: usize,
    on: bool,
    zeroed: bool,
) -> Result<()> {
    for region in inputs[index]
        .iter_mut()
        .map(Inputs::store_mut)
        .chain(readout[index].iter_mut())
    {
        let (at, bytes) = region.extent();
        let host = if on && bytes > 0 {
            span_host(pools, at, bytes)?
        } else {
            Vec::new()
        };
        if zeroed {
            region.rehost(host)?;
        } else {
            region.host_at(host);
        }
    }
    Ok(())
}

fn activation_rungs(
    trace: &poem_ir::Trace,
    budgets: &Budgets,
    compiled: &poem_compiler::CompiledModel,
) -> Result<Vec<(u32, poem_compiler::ArenaMap)>> {
    let max = budgets.tokens.max_tokens;
    let mut rungs = Vec::new();
    // The lattice's points below the load's top, then the top: the rows a
    // Metal load fires (`crate::rates::lattice_rows`).
    for tokens in crate::rates::lattice_rows() {
        if tokens >= max {
            break;
        }
        let map = poem_compiler::arena_rung(trace, budgets, compiled, tokens).map_err(|why| {
            Fault::Residency(format!("the carve of a {tokens}-token rung: {why}"))
        })?;
        if map.bytes < compiled.arena.bytes {
            rungs.push((tokens, map));
        }
    }
    rungs.push((max, compiled.arena.clone()));
    Ok(crate::arena::ascending(rungs))
}

/// The carves of fires of fewer voxel rows than the load seats, `(rows, map)`
/// ascending: a quarter of the rows each, as long as each is half the carve
/// before it or less (what is left is the tokens').
fn clip_carves(
    trace: &poem_ir::Trace,
    budgets: &Budgets,
    compiled: &poem_compiler::CompiledModel,
) -> Result<Vec<(u64, poem_compiler::ArenaMap)>> {
    let Some(ladder) = &budgets.voxels else {
        return Ok(Vec::new());
    };
    let mut carves = Vec::new();
    let mut wider = compiled.arena.bytes;
    let mut rows = ladder.max_voxels / 4;
    while rows > 0 {
        let map = poem_compiler::arena_clips(trace, budgets, compiled, rows)
            .map_err(|why| Fault::Residency(format!("the carve of {rows} voxel rows: {why}")))?;
        if map.bytes > wider / 2 {
            break;
        }
        wider = map.bytes;
        carves.push((u64::from(rows), map));
        rows /= 4;
    }
    carves.reverse();
    Ok(carves)
}

/// `f` under an autorelease pool of its own on Apple: what it autoreleases
/// (a dropped frame's command buffer) goes back when it returns.
#[cfg(target_vendor = "apple")]
fn pooled<T>(f: impl FnOnce() -> T) -> T {
    objc2::rc::autoreleasepool(|_| f())
}

#[cfg(not(target_vendor = "apple"))]
fn pooled<T>(f: impl FnOnce() -> T) -> T {
    f()
}

/// The head shapes of `trace`'s gated-delta layers, each once.
fn gdn_shapes(trace: &poem_ir::Trace) -> Vec<crate::kernels_metal::tuning::GdnShape> {
    let mut shapes = Vec::new();
    for node in &trace.nodes {
        if let poem_ir::Operation::Ssm(poem_ir::ops::Ssm::GatedDelta {
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            ..
        }) = &node.op
        {
            let shape = (*k_heads, *v_heads, *k_dim, *v_dim);
            if !shapes.contains(&shape) {
                shapes.push(shape);
            }
        }
    }
    shapes
}

/// The widest beam group the head step runs on `device`: the largest whose
/// threadgroup block fits the device's threadgroup memory beside what
/// `beam_step` declares itself (`crate::kernels_metal::runtime::beam::max_lanes`).
#[cfg(target_vendor = "apple")]
fn beam_max_lanes(device: &Context) -> Result<u32> {
    use objc2_metal::{MTLComputePipelineState as _, MTLDevice as _};
    let pipeline = Pipelines::new().at(
        device.device(),
        crate::kernels_metal::Fire::at("runtime/beam.metal", "beam_step"),
    )?;
    Ok(crate::kernels_metal::runtime::beam::max_lanes(
        device.device().maxThreadgroupMemoryLength() as u64,
        pipeline.staticThreadgroupMemoryLength() as u64,
    ))
}

/// A deviceless build serves no beam group.
#[cfg(not(target_vendor = "apple"))]
fn beam_max_lanes(_device: &Context) -> Result<u32> {
    Ok(0)
}

#[cfg(feature = "fault-injection")]
thread_local! {
    static FAIL_NEXT_REPOINT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The next evacuation on this thread is refused past its copies and its
/// rebind, as a holder whose refs the moved table cannot resolve refuses
/// it: what `Shell::evacuate` must take back whole. A test seam only,
/// compiled under the `fault-injection` feature, as
/// [`crate::device::ctx::fail_next_frame`].
#[cfg(feature = "fault-injection")]
pub fn fail_next_repoint() {
    FAIL_NEXT_REPOINT.with(|next| next.set(true));
}

impl Shell {
    /// Where to say that the system takes no more of this process's work
    /// ([`Context::on_loss`]).
    pub fn on_device_loss(&self, sink: engine::DeviceFaultSink) {
        self.device.on_loss(sink);
    }

    /// [`Context::ask`].
    pub fn ask_device(&self, told: engine::DeviceAnswer) -> Result<()> {
        self.device.ask(told)
    }

    /// Whether the engine holds work in flight ([`crate::keepalive::KeepAlive::hold`]).
    pub fn hold_warm(&self, held: bool) {
        if let Some(keepalive) = &self.keepalive {
            keepalive.hold(held);
        }
    }
}

#[cfg(test)]
mod tables {
    use crate::store::{Pools, layout::Layout};

    use super::tables_in_place;

    #[test]
    fn a_held_table_leaves_room_for_a_sequence() {
        let chunk = 1 << 20;
        let mut layout = Layout::new(chunk, 27, 1, 128, [chunk, 0], 1, 0, 16)
            .expect("a ref-addressed sequence")
            .with_tables(2);
        layout.state_floor = Layout::least_chunks(chunk, [chunk, 0, 0], 2, 16, []);
        // Null, two table chunks and sixteen KV pages leave eight chunks for weights.
        assert!(Pools::seats_every_atom(&layout, &[(8, 1)]));
        assert!(!Pools::seats_every_atom(&layout, &[(9, 1)]));
    }

    /// The per-load decision for a held load's token-id tables, a buffer
    /// of 100 chunks: read in place only where seating them is what takes
    /// the pool past one buffer.
    #[test]
    fn a_table_is_read_in_place_only_where_seating_it_makes_the_pool_multi_part() {
        // Seated within one buffer: seated.
        assert!(!tables_in_place(100, Some(80), 100));
        assert!(!tables_in_place(60, Some(40), 100));
        // Seating takes the pool to two buffers, kv alone to one: in place
        // (gemma-4-E2B on an M1 Max: 9,914 chunks seated, part 0 9,180).
        assert!(tables_in_place(101, Some(100), 100));
        assert!(tables_in_place(9_914, Some(7_800), 9_180));
        // Kv alone already spans several: multi-part either way, seated.
        assert!(!tables_in_place(250, Some(180), 100));
        assert!(!tables_in_place(250, Some(101), 100));
        // A pool that cannot be laid without them: seated.
        assert!(!tables_in_place(150, None, 100));
    }
}
