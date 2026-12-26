//! The shell a load serves through: its device, its stores and its step
//! pipeline (stage, enqueue, settle, harvest), generic over a [`Serve`]
//! backend that opens the device, encodes kernels and submits and lands a
//! step.

use std::collections::{BTreeMap, VecDeque};
use std::marker::PhantomData;
use std::path::Path;

use checkpoint::contract::ModelContract;
use poem_compiler::{
    Budget, Budgets, CompiledModel, DeviceProfile, FireRows, PatchLadder, compile_axes,
};
use poem_exec::fire::rows::{
    CacheIndex, Cell, Memory, PageTable, Reads, RowPlan, Stated, Writes, ints,
};
use poem_exec::fire::{
    At, Composition, Cursor, Filter, FireDescriptor, Lane as FireLane, LaneRow, compose_axes,
    fallback, walk,
};
use poem_ir::{Dtype, Gather, Operation, RuntimeInput, Trace, Ty, ValueId};

use crate::arena::Span;
use crate::backend::{Buffer as _, Context as _, Frame as _, GpuApi, Pending as _, Tactics as _};
use crate::error::{Fault, Result};
use crate::handles::Handles;
use crate::inputs::Inputs;
use crate::named::Named;
use crate::run::{CacheGeometry, CacheTable, FireBindings, FireTables, Run, Scored, SlotTable};
use crate::settle::{Airborne, Arms, Done};
use crate::store::Pools;
use crate::store::frozen::{DeviceFold, LaneFold, counted_on_device, merged};
use crate::store::kv::{self, Paging, Seat};

#[cfg(not(target_arch = "wasm32"))]
struct HostP2pSlot {
    comm: poem_ir::CommId,
    tag: u32,
    buf: u32,
    nbytes: usize,
    width: u32,
    dtype: Dtype,
}
use crate::weights::Weights;
use crate::window::Windows;

use engine::fire::Masking;
use engine::frame::{Demand, Enqueued as EnqueuedPhase, Prepared as PreparedPhase};
use engine::runahead::Runahead;

/// What a backend crate supplies beside its [`GpuApi`] to serve a load:
/// how it opens its device, encodes kernels over a frame, and submits and
/// lands a step. Its hooks run over the shell's fields, which are public
/// for them.
pub trait Serve: GpuApi {
    /// What a load hands the device: its pick, its profiles, its chunk size.
    type DeviceBoot;

    /// A device the host opened and hands over to adopt.
    type Handed;

    /// The device's compiled pipelines.
    type Pipelines: Default;

    /// The kernel sink over one frame.
    type Sink<'f>: crate::kernels_slang::Encode
    where
        Self: 'f;

    /// The guest programs a step's landing runs over its rows, where the
    /// backend runs them there.
    type Guests;

    /// What the backend keeps on the shell.
    type Shelf;

    /// What a step in flight keeps until it is harvested.
    type Flight;

    /// The key a walked step is kept under to replay.
    type Keep;

    /// The submit bound's probe as the backend holds it between fires
    /// ([`crate::submit::Probe`]): recorded at load where the backend keeps
    /// recordings, so no serving fire of it is unrecorded.
    type Probed;

    /// The timestamps a timed step writes ([`Serve::walk_frame`]): laid at
    /// load, one an arm (the most steps in flight), where a bound is
    /// stated, and written by the one step in flight on the arm, so no
    /// serving step lays any.
    type Stamps;

    /// The fusions the backend implements.
    fn kernel_target() -> &'static str {
        "gpu"
    }

    /// Whether a step's frames are recorded to replay: a recorded fire binds
    /// buffers that stand across fires, so the rows a gather of its token ids
    /// reads are prestaged in the arm's ring rather than handed from the host.
    const RECORDS: bool;

    /// Whether a guest channel keeps cells on the device between passes
    /// (the pool then states a `Channel` shape for them); else every cell
    /// of a ring lies on the host.
    const CHANNEL_CELLS: bool;

    /// Whether a program reading a fire's outputs on the device runs before
    /// any later fire on the queue, so it may read them where the fire left
    /// them in its span (a span no later fire has carved over yet). Else it
    /// runs once the step landed, after later fires may have been submitted,
    /// and reads them from the arm's readout seat, a gather of its own.
    const READS_SPAN: bool;

    /// Whether the backend's fires are walks that fire nothing, a naming
    /// load's (`named::Named`): a fire of a capturing class then lays its
    /// score rows nowhere a kernel runs, and asks no pair's room for them.
    const NAMES: bool = false;

    /// The target the backend's kernels are instantiated for.
    const TARGET: crate::kernels_slang::Target;

    /// Where the device's largest reservation (`Context::max_buffer`, the
    /// most one fire binds whole) is stated: the limits the backend reads.
    const MAX_BUFFER_SOURCE: &'static str;

    /// The bytes a guest's launch table is aligned to in its `Instance`
    /// slot: 16 at least, and whatever the device asks of a buffer
    /// binding's offset.
    fn table_align(device: &Self::Context) -> u64;

    /// Opens the device (adopting `handed` where the host handed one), of
    /// which the load takes no more than `allowance` caps, and its tuning.
    fn open(
        boot: &Self::DeviceBoot,
        allowance: engine::Allowance,
        handed: Option<Self::Handed>,
    ) -> Result<(Self::Context, Self::Tuning)>;

    /// Each of `kernels` timed at `rows` of one `n x k` plane on `device`
    /// (`crate::rates::time_kernels`), its frames timed by the backend's
    /// device spans: every fire's time, ns, a kernel.
    #[allow(clippy::too_many_arguments)]
    fn time_kernels(
        device: &Self::Context,
        tuning: &Self::Tuning,
        tier: crate::kernels_slang::Tier,
        max_submit: Option<std::time::Duration>,
        launch: f64,
        kernels: &[crate::kernels_slang::linear::gemm::Tactic],
        pieces: &[u32],
        plane: (u32, u32),
        rows: u32,
    ) -> Result<Vec<Vec<f64>>>;

    /// What a stated submit bound's estimate reads, timed on `device` at
    /// `at` by single fires each under `max_submit`
    /// (`crate::rates::for_bound`): where a load skips measuring and no
    /// layer states the roofline. Nothing is stored.
    fn time_for_bound(
        device: &Self::Context,
        tuning: &Self::Tuning,
        tier: crate::kernels_slang::Tier,
        max_submit: std::time::Duration,
        at: &crate::rates::ForBound,
    ) -> Result<crate::rates::BoundTimes>;

    /// `rates` saved into the user's profile under `boot`, beside the rates
    /// a load measured there: what a later load reads back.
    fn save_rates(
        device: &Self::Context,
        boot: &Self::DeviceBoot,
        rates: &profile::rates::Rates,
    ) -> Result<()>;

    /// `tuning` with each dense kernel's rate curve at each of the model's
    /// dense plane shapes (`shapes`, `(n, k)`) to `top_rows`, the most rows a
    /// fire of the load may bring (`profile::rates::Rates::kernel_curves`):
    /// those its profile lacks measured now, on `device`, and saved with the
    /// device's rates (`crate::rates::measure_shapes`); what the dense
    /// matmul's kernel at each rung is chosen by (`crate::dense`).
    fn rate_shapes(
        device: &Self::Context,
        boot: &Self::DeviceBoot,
        tuning: Self::Tuning,
        shapes: &[(u32, u32)],
        model_bytes: u64,
        top_rows: u32,
    ) -> Result<Self::Tuning>;

    /// The chunk size the pool's recipe aims at in place of the profile's.
    fn chunk_bytes(boot: &Self::DeviceBoot) -> Option<u64>;

    /// The host covers committed for this backend's devices (each a
    /// `<device>.covers.json`'s text, `engine::Engine::committed_covers`):
    /// none where the backend carries none.
    fn committed_covers() -> &'static [&'static str] {
        &[]
    }

    /// Whether a load of `boot` times what no stored or committed profile
    /// states under a matching key, or skips it (`[engine] measure`): each
    /// skipped rate, curve and settle is served by the estimate, named.
    fn measuring(boot: &Self::DeviceBoot) -> engine::rates::Measuring;

    /// The bound on one GPU submission a load of `boot` holds every serving
    /// step to: the platform's (`crate::rates::stated_submit_bound`), or
    /// the one a test's boot states in its place (`test-limits`); none
    /// where neither states one.
    fn submit_bound(boot: &Self::DeviceBoot) -> Option<std::time::Duration>;

    /// Whether a load of `boot` lays its fires to the rows its budgets state
    /// ([`CheckRungs::To`] at `max_tokens`) in place of the fire-top rule's
    /// top: a test's load whose harness states what the test fires, which
    /// a runtime fitting its steps to the load's caps never needs
    /// (`test-limits`). No config or profile reaches it.
    fn fires_stated(_boot: &Self::DeviceBoot) -> bool {
        false
    }

    /// The highest tier the device runs.
    fn tier(device: &Self::Context) -> crate::kernels_slang::Tier;

    /// Holds the kernels the backend can name from `trace` before any
    /// fire to what `device` binds, before the load reserves anything: one
    /// the device cannot bind refuses the load by name here, not at the
    /// fire that first builds it, and what `tuning` picks between two
    /// forms of a fire is settled by what binds. A device that binds every
    /// kernel its build carries holds nothing.
    fn admit(
        _device: &Self::Context,
        _tuning: &mut Self::Tuning,
        _tier: crate::kernels_slang::Tier,
        _trace: &Trace,
    ) -> Result<()> {
        Ok(())
    }

    /// The pipelines compiled so far.
    fn compiled(pipelines: &Self::Pipelines) -> u64;

    /// The kernels whose pipelines were built after the first `from`, in
    /// the order built.
    fn built_since(pipelines: &Self::Pipelines, from: u64) -> Vec<&'static str>;

    /// Holds instantiation `key` of `unit` to what `device` binds a shader
    /// stage, before it is built and before the load reserves anything: one
    /// the device cannot bind is refused by its name, its count and the
    /// limit, never as a pipeline that failed to build.
    fn hold(device: &Self::Context, unit: &'static str, key: &'static str) -> Result<()>;

    /// Builds instantiation `key` of `unit` into `pipelines`.
    fn build(
        device: &Self::Context,
        pipelines: &Self::Pipelines,
        unit: &'static str,
        key: &'static str,
    ) -> Result<()>;

    fn sink<'f>(
        device: &'f Self::Context,
        frame: &'f Self::Frame,
        pipelines: &'f Self::Pipelines,
        handles: &'f Handles<Self>,
    ) -> Self::Sink<'f>;

    /// A frame a step walks into; `keep` where it is kept to replay;
    /// `timed` (its arm's timestamps) where its device time is read once it
    /// lands, as [`Serve::fire_timing`] states (under a stated submit
    /// bound).
    fn walk_frame(
        device: &Self::Context,
        keep: bool,
        timed: Option<&Self::Stamps>,
    ) -> Result<Self::Frame>;

    /// One arm's timestamps ([`Serve::Stamps`]), laid at load: enough for
    /// `pieces` timed frames whose times are still being read (the most
    /// submissions one step splits into), where the backend reads a time
    /// after the arm is free again; one where it reads it before.
    fn lay_stamps(device: &Self::Context, pieces: u32) -> Result<Self::Stamps>;

    /// Where a serving fire's device time is read from under a stated
    /// submit bound (`crate::submit::Measured`), stated at load; a device
    /// whose backend reads it nowhere is refused by name.
    fn fire_timing(device: &Self::Context) -> Result<crate::submit::FireTiming>;

    /// The probe's work (`record`, its dispatches into a frame) laid for
    /// [`Serve::replay_probe`]: recorded once into a spanned frame kept to
    /// replay, where the backend keeps recordings.
    fn record_probe(
        device: &Self::Context,
        record: &dyn Fn(&Self::Frame) -> Result<()>,
    ) -> Result<Self::Probed>;

    /// The probe fired and waited for: the device's time across its work,
    /// ns (`None` where the device writes no timestamps). A backend that
    /// keeps recordings replays what [`Serve::record_probe`] recorded; one
    /// that keeps none (eager by design) records `record` into a spanned
    /// frame now.
    fn replay_probe(
        device: &Self::Context,
        probed: &Self::Probed,
        record: &dyn Fn(&Self::Frame) -> Result<()>,
    ) -> Result<Option<u64>>;

    /// Whether the backend builds what a dispatch binds for each set of
    /// views it binds and keeps it (wgpu's bind groups): its load then
    /// walks every fire shape it serves on the device, bind-only
    /// ([`Shell::walk_binds`]), so none is built in a fire. A fact of the
    /// backend: one that keeps nothing per set of views states false.
    const BINDS_AT_LOAD: bool;

    /// The frame a bind walk walks into: its sink builds and keeps what each
    /// dispatch binds and encodes nothing, and the frame is never submitted.
    /// Called only where [`Self::BINDS_AT_LOAD`] holds.
    fn bind_frame(device: &Self::Context) -> Result<Self::Frame>;

    /// The frame a fill walk walks into ([`Plan::Fill`]): what the walk lays
    /// for the device to read (its fire block) and what its commands would
    /// carry, hashed, with no command recorded; it is never submitted, and
    /// [`Serve::fill`] takes what it laid. Asked only of a backend whose
    /// plan answers [`Plan::Fill`].
    fn fill_frame(_device: &Self::Context, _arm: usize) -> Result<Self::Frame> {
        Err(Fault::Unbound {
            what: "a fill walk's frame, on a backend that fills no armed body".to_string(),
        })
    }

    /// Takes what the fill walk of `prepared` laid in `frame` (its readout
    /// `layout` and `launches` beside): where an armed body's commands are
    /// the walk's, its fill for the fire's shape, which the next
    /// [`Serve::plan`] replays. Whether one was: a fire whose walk matches
    /// no armed body is one the load neither armed nor stated eager.
    fn fill(
        _shell: &mut Shell<Self>,
        _frame: Self::Frame,
        _prepared: &mut Prepared<'_, Self>,
        _layout: &[ReadSpan],
        _launches: u32,
        _cuts: Vec<crate::store::experts::Cut<Self>>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// The frame a lay-only pass walks into ([`Shell::lay_once`]): one that
    /// lays the fire's block (its dispatches' scalars and group counts) and
    /// names the kernels it runs, and binds, hashes and records nothing.
    /// `None` where the backend lays none.
    fn lay_frame(_device: &Self::Context, _arm: usize) -> Result<Option<Self::Frame>> {
        Ok(None)
    }

    /// Takes what a lay-only pass of `prepared` laid in `frame`: where the
    /// kernels it names are an armed family's, the fire's fill of it, which
    /// the next [`Serve::plan`] replays. Whether one was.
    fn lay_fill(
        _shell: &mut Shell<Self>,
        _frame: Self::Frame,
        _prepared: &mut Prepared<'_, Self>,
        _layout: &[ReadSpan],
        _launches: u32,
    ) -> Result<bool> {
        Ok(false)
    }

    /// What a dispatch binds the backend has built and kept so far (its bind
    /// groups): read at ready and after, those built since are a fire's
    /// ([`engine::live::Tally::BoundInFire`]). 0 where it keeps none.
    fn bound(pipelines: &Self::Pipelines) -> u64;

    /// The backend's state of a fresh load over its `readout` seats, with
    /// whatever device memory it keeps for every fire, at most `fires`
    /// asks, and its guest plane takes (`guest`), made before the pool is
    /// sized, so the pool is sized past it.
    fn shelf(
        device: &Self::Context,
        pipelines: &Self::Pipelines,
        readout: &[Self::Buffer],
        weights_stream: bool,
        fires: FireBound,
        guest: GuestRoom,
    ) -> Result<Self::Shelf>;

    /// What a kept step binds moved: a layer's stage.
    fn forget(shelf: &mut Self::Shelf);

    /// Every recording dropped and none made again, `why`: each fire from
    /// here walks eagerly, as its plan states (a backend that records).
    fn refuse_recording(shelf: &mut Self::Shelf, why: &'static str) {
        let _ = why;
        Self::forget(shelf);
    }

    /// Why this load records no fire at all, where it records none (its
    /// weights stream): every fire runs eager, stated at load.
    fn records_none(shell: &Shell<Self>) -> Option<&'static str> {
        let _ = shell;
        None
    }

    /// The pool's segments were backed or given back: a backend whose kept
    /// steps bind them by place rebinds each to what stands there now; one
    /// whose kept steps hold the segments' buffers forgets them. Called with
    /// every frame landed.
    fn rebind(shell: &mut Shell<Self>) -> Result<()> {
        Self::forget(&mut shell.shelf);
        Ok(())
    }

    /// Arm `arm`'s readout seat grew to `bytes`.
    fn grown(shell: &mut Shell<Self>, arm: usize, bytes: u64) -> Result<()>;

    /// The load is done and serving starts: what the backend lays for the
    /// frames serving holds, and makes no more of after.
    fn serving(_shell: &mut Shell<Self>) -> Result<()> {
        Ok(())
    }

    /// How a fed check reads arm `arm`'s token seat rows once its fire
    /// landed ([`crate::settle::FedCheck`]): from the seat itself, where the
    /// host reads it without waiting on the work queued behind the fire.
    fn token_row_reader(shell: &Shell<Self>, arm: usize) -> crate::settle::ReadRow {
        shell.token_row_reader(arm)
    }

    /// Replays `prepared` where a kept step answers it, else how it walks.
    fn plan(shell: &mut Shell<Self>, prepared: &mut Prepared<'_, Self>) -> Result<Plan<Self>>;

    /// What the backend holds for its recordings now (command buffers,
    /// frames, descriptor sets and pools), for the arm walk's progress line.
    fn held() -> String {
        String::new()
    }

    /// Whether the driver ran out of what a recording takes (memory, pool
    /// room, command buffers) since the last call, whatever error that
    /// became on its way up.
    fn spent() -> bool {
        false
    }

    /// Lays what the arm walk's fill frame of `prepared` binds, as a serving
    /// fill's plan does before it fills.
    fn ready_fill(_shell: &mut Shell<Self>, _prepared: &Prepared<'_, Self>) {}

    /// The arm walk's fill of `prepared` on an arm past the first, laid
    /// from the first arm's fill of the same composition
    /// ([`Shell::walk_at`]) into the family the arm recorded for it, with
    /// no walk: whether it was. A backend that derives none walks.
    fn derive_fill(_shell: &mut Shell<Self>, _prepared: &Prepared<'_, Self>) -> bool {
        false
    }

    /// The most memory maps the device's host lets a process hold, where
    /// its profile states it (a host that hides vm.max_map_count).
    fn max_maps(_shell: &Shell<Self>) -> Option<u64> {
        None
    }

    /// The command buffers the backend holds live now, and the most its
    /// device holds (stated in its profile; `None` where none is stated).
    fn command_buffers(_shell: &Shell<Self>) -> (u64, Option<u64>) {
        (0, None)
    }

    /// Submits the walked `frame`.
    fn submit(
        shell: &mut Shell<Self>,
        frame: Self::Frame,
        prepared: &mut Prepared<'_, Self>,
        launch: Launch<'_, Self>,
    ) -> Result<Self::Pending>;

    /// What a settled step keeps in flight.
    fn fly(pending: Self::Pending, fed: Option<Self::Pending>) -> Self::Flight;

    /// Harvests the steps in flight that have landed, waiting on none.
    fn reap(shell: &mut Shell<Self>) -> Result<()>;

    /// Harvests the oldest step in flight, waiting for it.
    fn harvest_one(shell: &mut Shell<Self>) -> Result<()>;
}

/// The most one fire of a load asks of a backend's per-fire memory: its
/// dispatches (every class mixed, the readout copies among them) and the
/// rows it reads out, every layer of every plane at the top rung.
#[derive(Debug, Clone, Copy, Default)]
pub struct FireBound {
    pub dispatches: u32,
    pub readout_rows: u64,
    /// The run tables the widest fire's recurrent copies lay
    /// ([`crate::rs::run_tables`]), and the bytes of the largest.
    pub run_tables: u64,
    pub run_table_bytes: u64,
}

/// How a step goes to the device ([`Serve::plan`]).
pub enum Plan<B: Serve> {
    /// A kept step replayed.
    Replayed {
        pending: B::Pending,
        seq: u64,
        rows: Vec<ReadSpan>,
        launches: u32,
        pixels: Vec<PixelSpans>,
    },

    /// The step walks; `keep` keeps it under its key, `split` submits it a
    /// layer at a time.
    Walk { keep: Option<B::Keep>, split: bool },

    /// An armed body serves the step's kind but holds no fill for its shape:
    /// the step is walked into a fill frame, recording nothing, and
    /// [`Serve::fill`] fills the body from it ([`Serve::fill_frame`]); then
    /// it replays. A walk that matches no armed body is a fire the load
    /// neither armed nor stated eager.
    Fill,
}

/// A walked step as [`Serve::submit`] takes it.
pub struct Launch<'l, B: Serve> {
    pub seq: u64,

    pub layout: &'l [ReadSpan],

    pub launches: u32,

    /// The host step of each segment the walk's expert stages cut.
    pub cuts: Vec<crate::store::experts::Cut<B>>,

    pub pixels: &'l [PixelSpans],

    pub keep: Option<B::Keep>,

    /// The step's count of airborne steps, left once it lands.
    pub counts: Airborne,

    pub done: Option<Done>,

    /// The step's device-fed token ids: read back once the forward
    /// landed ([`crate::settle::FedCheck::landed`]), before its count is
    /// left.
    pub fed_check: Option<crate::settle::FedCheck>,
}

/// A guest input's cell: wire bytes on the host, or a cell the device keeps.
#[derive(Debug, Clone)]
pub enum InputCell<B: GpuApi> {
    Host {
        bytes: Vec<u8>,
        dtype: eta_ir::types::Dtype,
    },
    Device {
        cell: DeviceCell<B>,
        dtype: eta_ir::types::Dtype,
    },
    /// The lane's guest refused its cell: its lanes fault, and its seat
    /// holds zeros, which nothing reads.
    Refused,
    /// A stand-in fire's cell (the dense settle's): the seat holds zeros of
    /// its declared shape.
    Zeros,
}

/// An output a lane read out: its seat, offset, element count, dtype and
/// name.
pub type ReadSeat<'a, B> = (&'a <B as GpuApi>::Buffer, u64, u32, eta_ir::Dtype, &'a str);

/// A cell a guest channel keeps on the device: `bytes` at `at` of `buffer`
/// (a pool segment, where the channel's `Channel` slots lie).
#[derive(Debug, Clone)]
pub struct DeviceCell<B: GpuApi> {
    pub buffer: B::Buffer,
    pub at: u64,
    pub bytes: u64,
}

/// What a readout plane holds: the lane's readout rows, a row or voxel
/// output's rows, or a lane output's row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Readout,
    Rows,
    Lane,
}

pub struct Boot<'a, B: Serve> {
    pub trace: Trace,

    pub contract: &'a ModelContract,

    pub checkpoint: &'a Path,

    pub budget: Budget,

    pub patches: Option<PatchLadder>,
    pub voxels: Option<poem_compiler::VoxelLadder>,

    pub profile: Option<DeviceProfile>,

    pub page_size: u32,

    pub context: u32,

    pub slots: u32,

    pub runahead: Runahead,

    pub device: &'a B::DeviceBoot,

    pub residency: engine::load::Residency,

    pub handed: Option<B::Handed>,

    /// A load for the check of the estimate (`engine::load::check`): its
    /// rungs laid as [`CheckRungs`] says, the widest one binding holds the
    /// fire bound, and what the estimate weighed them by kept
    /// ([`Shell::weighed`]).
    pub check: Option<CheckRungs>,
    /// A served load, whose programs the engine places once the shell is
    /// raised (`Programs::load`): it fires nothing until it is told they
    /// are ([`Shell::programs_placed`]). A suite's or a check's load places
    /// none and fires from the start.
    pub places_programs: bool,
}

/// How far a check's load lays its rungs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckRungs {
    /// Past the fire top, to `engine::load::check::laid_top` of it: the
    /// served-shape load whose rungs and estimate the check weighs.
    PastTop,
    /// To the lattice's rung at these rows: a load sized for one kind of
    /// the check's fires, or for the fires a test's harness states
    /// ([`Serve::fires_stated`]).
    To(u32),
}

/// A load fitted to its device: the device, its tuning and tier, and the
/// budgets and profile the fit left. One fit serves the naming load and the
/// real one, each of which compiles from it at the top its device binds
/// ([`Shell::raise`]), so neither can pick a rung the other does not.
struct Fitted<B: Serve> {
    device: B::Context,
    tuning: B::Tuning,
    tier: crate::kernels_slang::Tier,
    budgets: Budgets,
    /// What each voxel class states it reads, where the ceiling was fitted
    /// to memory, and whether every class is held to it already
    /// ([`crate::inputs::own_rows`]).
    voxel_classes: Vec<crate::inputs::StatedClass>,
    voxel_pressed: bool,
    profile: DeviceProfile,
    /// Every pipeline a fire of the load asks for, built.
    pipelines: B::Pipelines,
    /// What they were named from.
    asks: Asks,
}

const PATCH_ROUTE_DROP: i32 = -1;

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

    /// Each of the lane's rows that reads on past its own key, and the row it
    /// reads to (`RuntimeInput::PictureEnds`).
    pub ends: &'a [[i32; 2]],

    /// Each of the lane's rows, its image mark; empty where none is marked.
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

/// What the dense settle did over a range of rows ([`Shell::settle_dense`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Settled {
    pub bottom: u32,
    pub top: u32,
    /// Under a stated submit bound, the estimate each option it fired was
    /// admitted at, ns; empty where none is stated or nothing fired.
    pub estimates: Vec<f64>,
    /// The bound stated on one submission, ns.
    pub bound_ns: Option<f64>,
    /// Whether the range was checked on the served step (else its kernel
    /// is the curves').
    pub checked: bool,
    /// Whether the check replaced the range's kernel.
    pub replaced: bool,
    /// The kernel it took over the range where it replaced it.
    pub kernel: Option<crate::kernels_slang::linear::gemm::Tactic>,
    /// Whether the kernel taken (kept or replacing) ran apart from every
    /// other option: what a later load takes again without firing.
    pub decided: bool,
}

/// The version of the dense settle's method ([`Shell::settle_dense`]: how
/// it weighs each range in whole served steps, or on its widest plane
/// alone), its stored settle's key beside what it weighed and the kernels'
/// code (`profile::curves::DenseSettled`): bumped only when how it weighs
/// changes.
pub const SETTLE_METHOD: u32 = 1;

/// Why a voxel ceiling fitted to memory, searched down to `rows` voxel
/// rows from `fitted`, laid no rung: its least rung's widest reservation
/// past the `binding` one binding holds (`source`, the device's words for
/// it) where it is, else that rung's own refusal (`refused`), its span and
/// one working set past the pool the room leaves.
fn no_voxel_ceiling(
    (fitted, rows): (u32, u32),
    least: &crate::store::pool::Rung,
    refused: Option<&str>,
    binding: u64,
    source: &str,
) -> String {
    match refused {
        Some(why) if least.widest <= binding => format!(
            "no voxel ceiling lays a fire on this device: fitted to memory at {fitted} voxel \
             rows, and still at {rows} row, its least rung of {} tokens is refused: {why}",
            least.tokens
        ),
        _ => format!(
            "no voxel ceiling lays a fire within one binding of this device: fitted to memory \
             at {fitted} voxel rows, and still at {rows} row, its least rung's widest \
             reservation is {} MiB, past the {} MiB one binding holds ({source})",
            least.widest >> 20,
            binding >> 20,
        ),
    }
}

/// `tier` as the number a stored settle names it by.
fn tier_number(tier: crate::kernels_slang::Tier) -> u32 {
    match tier {
        crate::kernels_slang::Tier::Baseline => 0,
        crate::kernels_slang::Tier::Subgroup => 1,
        crate::kernels_slang::Tier::Fp16 => 2,
        crate::kernels_slang::Tier::Coopmat => 3,
    }
}

/// The tier a stored settle's number names ([`tier_number`]).
fn tier_of(number: u32) -> crate::kernels_slang::Tier {
    match number {
        1 => crate::kernels_slang::Tier::Subgroup,
        2 => crate::kernels_slang::Tier::Fp16,
        3 => crate::kernels_slang::Tier::Coopmat,
        _ => crate::kernels_slang::Tier::Baseline,
    }
}

/// A row of a stored settle (`profile::curves::DenseSettled::ranges`) as the
/// kernel it takes over its range where it replaced the curves' one.
fn row_tactic(row: [u32; 6]) -> Option<crate::kernels_slang::linear::gemm::Tactic> {
    let [_, _, replaced, vector, wide, tier] = row;
    (replaced == ROW_REPLACED || replaced == ROW_KEPT).then(|| {
        crate::kernels_slang::linear::gemm::Tactic {
            tier: tier_of(tier),
            vector,
            wide: wide != 0,
        }
    })
}

/// The tuning a lone lane's one-row decode frames run by, what the host
/// cover is timed over (two warm rounds' difference, which cancels the
/// prompt): the profile's `decisions`, the kernel a one-row fire takes at
/// each plane as resolved, whichever layer decided it, the tier, and the
/// cores and workgroups a guest step strides over. Not the load's rows or
/// lanes, nor the kernels its wider fires take: they follow the memory a
/// load finds and no such frame reads them.
fn cover_tuning(
    decisions: &str,
    dense: &crate::dense::Dense,
    tier: crate::kernels_slang::Tier,
    cores: u32,
    resident: Option<u32>,
) -> u32 {
    profile::rates::fingerprint(
        format!(
            "{decisions}|{}|{tier:?}|cores {cores} resident {resident:?}",
            dense.one_row()
        )
        .as_bytes(),
    )
}

/// The settles of `all` (stored before committed) nearest a load keyed `of`
/// whose planes are `mine`, nearest first: those of its key, then each other
/// that shares a plane with it, the most shared first and the stored first
/// on a tie; with how many it shares (`None` for its own key's).
fn nearest<'a>(
    of: u32,
    mine: &[(u32, u32)],
    all: &[(&'static str, &'a profile::curves::DenseSettled)],
) -> Vec<(
    &'static str,
    &'a profile::curves::DenseSettled,
    Option<usize>,
)> {
    let mut near: Vec<_> = all
        .iter()
        .filter(|(_, s)| s.of == of)
        .map(|&(whence, s)| (whence, s, None))
        .collect();
    let mut others: Vec<_> = all
        .iter()
        .filter(|(_, s)| s.of != of)
        .map(|&(whence, s)| {
            let shared = s.planes.iter().filter(|p| mine.contains(p)).count();
            (whence, s, Some(shared))
        })
        .filter(|(.., shared)| *shared > Some(0))
        .collect();
    others.sort_by_key(|&(.., shared)| std::cmp::Reverse(shared));
    near.extend(others);
    near
}

/// The kernel each range of `left` is served by from `layers` (stored rows a
/// settle, nearest first) and which layer: the first that states the range
/// decides it, whatever the layers under it say. A range its row names no
/// kernel of, or one not `built`, keeps the curves' pick.
fn layered(
    left: &std::collections::VecDeque<(u32, u32)>,
    layers: &[&[[u32; 6]]],
    built: impl Fn(crate::kernels_slang::linear::gemm::Tactic) -> bool,
) -> Vec<(
    (u32, u32),
    crate::kernels_slang::linear::gemm::Tactic,
    usize,
)> {
    left.iter()
        .filter_map(|&range| {
            let (from, row) = layers.iter().enumerate().find_map(|(at, rows)| {
                let row = rows.iter().find(|row| (row[0], row[1]) == range)?;
                Some((at, *row))
            })?;
            let tactic = row_tactic(row).filter(|&tactic| built(tactic))?;
            Some((range, tactic, from))
        })
        .collect()
}

/// A stored settle row's third field: the range kept the curves' kernel,
/// not named (a row written before the kept kernel was recorded, or a range
/// whose planes took different kernels): the curves' pick serves it.
const ROW_KEPT_UNNAMED: u32 = 0;
/// The range replaced the curves' kernel with the one the row names.
const ROW_REPLACED: u32 = 1;
/// The range kept the curves' kernel, which the row names (every plane
/// took the same one): what a load whose curves moved serves it by.
const ROW_KEPT: u32 = 2;

/// The row of a range `bottom..=top` that kept `standing`'s kernel: named
/// where every plane takes one kernel over the range, else unnamed.
fn kept_row(standing: &crate::dense::Dense, bottom: u32, top: u32) -> [u32; 6] {
    let mut kernels: Vec<crate::kernels_slang::linear::gemm::Tactic> = Vec::new();
    for t in (bottom..=top).flat_map(|r| standing.tactics_at(r)) {
        if !kernels.contains(&t) {
            kernels.push(t);
        }
    }
    match kernels.as_slice() {
        [t] => [
            bottom,
            top,
            ROW_KEPT,
            t.vector,
            u32::from(t.wide),
            tier_number(t.tier),
        ],
        _ => [bottom, top, ROW_KEPT_UNNAMED, 0, 0, 0],
    }
}

/// The dense settle left to weigh behind serving ([`Shell::measure_behind`]):
/// what a boot found no stored or committed settle of its key deciding.
/// Nothing of it changes what this load serves; each range it decides is
/// stored for the next load of the same key.
struct Behind {
    lanes: u32,
    of: u32,
    code: u32,
    /// The rows stored under this key before, and every range weighed
    /// since whose clock held: what the next load takes.
    rows: Vec<[u32; 6]>,
    /// The choice the options stand on: this load's, each range weighed so
    /// far taking its pick.
    standing: crate::dense::Dense,
    /// The ranges left, fewest rows first: decode's rows, which serving
    /// fires most, settle before the large prompt rows, so a settle cut
    /// short still stores what helps most.
    left: std::collections::VecDeque<(u32, u32)>,
    /// The range being weighed.
    trial: Option<Trial>,
    /// The ranges left at the boot.
    pending: usize,
    /// The ranges weighed and stored since.
    stored: usize,
    /// The points discarded and fired again, by cause ([`Discard`]).
    discarded: [u64; 4],
    /// The slices run, and the longest one: what an arrival can wait
    /// behind.
    slices: u64,
    longest: std::time::Duration,
    /// One decode step at one lane on this load as the settle met it: its
    /// 1-row point, ns. No point behind serving runs longer than the
    /// larger of it and the lane's served step.
    decode_ns: Option<f64>,
    /// The longest fire the last range closed saw, and its top rows: what
    /// the next range's first point is expected from (scaled by its rows).
    last_range: Option<(u32, f64)>,
}

/// Why a point behind serving was discarded, as its count is kept.
#[derive(Clone, Copy, Debug)]
enum Discard {
    /// The device had other work as it started.
    Busy = 0,
    /// Another lane submitted while it ran.
    Overlap = 1,
    /// The device's clock moved under it.
    Clock = 2,
    /// A request arrived: the slice gave the device back before it.
    Yielded = 3,
}

/// One range's weighing behind serving: its options, fired one a slice in
/// interleaved rounds, the first round untimed.
struct Trial {
    bottom: u32,
    top: u32,
    options: Vec<crate::dense::Dense>,
    taking: Vec<Option<crate::kernels_slang::linear::gemm::Tactic>>,
    estimates: Vec<f64>,
    samples: Vec<Vec<f64>>,
    fire_lanes: u32,
    per_lane: u32,
    round: usize,
    limit: usize,
    last_spread: f64,
    next: usize,
    /// The GPU's clock at the range's first fire, where the platform reads
    /// it.
    clock: Option<u64>,
    /// Whether a fire was timed by the host's clock (the device stated no
    /// span of it).
    host_clock: bool,
    built_before: u64,
    idle_before: bool,
    /// The longest fire of the range so far, ns (the warm round's too).
    seen_ns: Option<f64>,
    /// One decode step of the load timed, nothing weighed: what bounds the
    /// other points where the 1-row range was decided by an earlier load.
    reference: bool,
}

/// What a range's weighing found to open ([`Shell::open_trial`]).
enum Opened {
    /// Weighed in whole served steps, a fire a slice.
    Steps(Trial),
    /// Not weighed: the curves' kernel kept, said by name; its row (the
    /// kernel as served) stored where it is the choice's decision.
    Kept(Option<[u32; 6]>),
}

#[derive(Debug, Clone, Copy)]
pub struct Seated<'a, B: Serve> {
    pub lane: Lane<'a>,

    pub pages: &'a [u32],

    pub held: Option<u32>,
    /// The set's committed boundary (`KvDelta::folded`): the lane's mask
    /// speaks of the keys from it on.
    pub folded: u32,
    pub kv_less: bool,

    pub mask: Option<&'a Masking>,

    pub adapter: Option<u32>,

    pub positions: &'a [u32],

    /// A refused lane whose program places its rows: it fires to keep the
    /// composition, its tables the null chunk (unit 0, which no table
    /// names), so it writes nothing a working set holds.
    pub sunk: bool,

    /// The slot of its working set each row lands at, where its program
    /// places a one-row lane off the run `held..held + rows` (device
    /// geometry): `pages` names the slots' pages. `None` appends the run.
    pub slots: Option<&'a [u32]>,

    pub readout: Option<&'a [u32]>,

    /// Whether the host reads back what the lane reads out (its readout
    /// rows, and the outputs its program reads): a lane whose readout is
    /// `None` hosts nothing. Its rows are laid for the fire all the same,
    /// for a program that reads them on the device.
    pub hosts: bool,

    /// The outputs the lane's program reads.
    pub reads: &'a [String],

    /// The score room of the pair whose program reads the lane's scores
    /// (`guest::state`): where a fire carrying the lane may lay its
    /// capturing lanes' rows. `None` where no program it runs reads them.
    pub scores: Option<&'a DeviceCell<B>>,

    pub rs: &'a engine::fire::RsVerb,

    pub rs_reset: engine::fire::RsReset,

    /// Rows inside the lane whose state the fire lands in records of their
    /// own (CONTRACT-BC 16; `Lane::rs_snapshots`).
    pub rs_snapshots: &'a [engine::fire::RsSnapshot],

    /// Whether `pages`, `record` and the rs verb's pages are slot refs the
    /// runtime names; otherwise the lane is seat-addressed (a direct fire):
    /// its seat's runs in the pool.
    pub refs: bool,

    /// The lane's tables (`Lane::tables`): the window buffer's, its slot
    /// refs from its window fold's base (CONTRACT-BC 19, 21). Read where
    /// `refs` holds.
    pub windows: &'a [(engine::chunk::ShapeId, Vec<u32>)],

    /// How the lane's windowed layers fold this fire (`Lane::window`);
    /// `None` on a seat-addressed lane, which folds every row it brings.
    pub window: Option<engine::fire::WindowFold>,

    /// The lane's record, one fixed slot ref a piece, the side it writes
    /// (the copy-on-write side where the runtime names two).
    pub record: Option<&'a [u32]>,

    /// The record's run side where it differs from `record` (a group's
    /// copy-on-write): a lane that folds nothing reads its state there
    /// (CONTRACT-BC 15).
    pub record_run: Option<&'a [u32]>,

    /// A device cell holding the lane's one token, written by a pass still
    /// on the queue; the fire copies it in behind that pass.
    pub feed: Option<&'a DeviceCell<B>>,

    pub group: Option<u32>,
    pub inputs: &'a [(engine::fire::InputFeed, InputCell<B>)],

    /// A lane that pads a decode to its bucket ([`Shell::pad_bucket`]): it
    /// reads as the lane it copies and writes nothing, its kv rows' write
    /// entries -1.
    pub pad: bool,
}

impl<'a, B: Serve> Seated<'a, B> {
    #[must_use]
    pub fn of(lane: Lane<'a>) -> Seated<'a, B> {
        const FOLD: engine::fire::RsVerb = engine::fire::RsVerb::Fold;
        Seated {
            lane,
            pages: &[],
            held: None,
            folded: 0,
            kv_less: false,
            mask: None,
            adapter: None,
            positions: &[],
            sunk: false,
            slots: None,
            readout: None,
            hosts: true,
            reads: &[],
            scores: None,
            rs: &FOLD,
            rs_reset: engine::fire::RsReset::Inferred,
            rs_snapshots: &[],
            refs: false,
            windows: &[],
            window: None,
            record: None,
            record_run: None,
            feed: None,
            group: None,
            inputs: &[],
            pad: false,
        }
    }

    #[must_use]
    pub fn adapted(lane: Lane<'a>, id: u32) -> Seated<'a, B> {
        Seated {
            adapter: Some(id),
            ..Seated::of(lane)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attached {
    pub lane: u32,

    pub instance: engine::InstanceId,

    /// Carries the pass's adapter alone and runs none of its stages.
    pub adapter_only: bool,
}

fn adapter_fact(classes: &poem_ir::ClassTable, corrected: &poem_ir::ClassSet) -> Option<u32> {
    classes.adapter_fact(corrected)
}

struct PixelPlane {
    plane: ValueId,
    output: String,
    width: u32,
    /// The element it lands as: bf16 or f32.
    dtype: Dtype,
    classes: poem_ir::ClassSet,
    /// Its first byte in an arm's seat ([`pixel_seats`]).
    at: u64,
}

struct ReadoutPlane {
    /// The output's value, one a layer.
    values: Vec<ValueId>,
    output: String,
    seam: Kind,
    classes: poem_ir::ClassSet,
    width: u32,
    dtype: Dtype,
    voxels: bool,
    /// Which of a capturing lane's score rows it reads, where it is one: a
    /// row for each of a fire's capturing lanes (the page rows, each of
    /// those that read pages) and none for the others ([`Scored`]).
    captured: Option<crate::arena::Grain>,
}

impl ReadoutPlane {
    /// The one run of a lane's `owned` rows, `named` or every one, that is
    /// read where it lies: a row plane's, not a readout plane's, whose rows
    /// go through the table.
    fn run(&self, named: Option<&[u32]>, owned: u32) -> Option<(u32, u32)> {
        let run = match named {
            None | Some([]) => Some((0, owned)),
            Some(list) => {
                let next = |pair: &[u32]| pair[1] == pair[0].wrapping_add(1);
                (list.windows(2).all(next)).then_some((list[0], list.len() as u32))
            }
        };
        run.filter(|_| self.seam == Kind::Rows)
    }
}

impl ReadoutPlane {
    /// Whether the host can read a lane back through it.
    fn hosts(&self) -> bool {
        self.seam != Kind::Lane && matches!(self.dtype, Dtype::Bf16 | Dtype::F32)
    }
}

/// A lane's read of `plane`: `rows` table entries from `first`, or with
/// `direct` the plane's rows from `first`, each of its `layers` after the
/// last at byte `at` of the seat. A lane's `own` span (one a lane, at its
/// index) is its readout rows; the others are outputs its program reads.
/// A `seated` span's rows are copied into the arm's readout seat; the host
/// reads back the `hosted` ones, and a span neither seated nor read by a
/// program on the device is laid for the fire alone (its rows computed,
/// nothing copied).
#[derive(Clone, Copy, Debug)]
pub struct ReadSpan {
    pub lane: u32,
    pub first: u32,
    pub rows: u32,
    pub plane: u32,
    pub at: u64,
    pub width: u32,
    pub layers: u32,
    pub dtype: Dtype,
    pub direct: bool,
    pub own: bool,
    pub hosted: bool,
    pub seated: bool,
    /// Read by a program on the device where its rows lie, one run of
    /// them, in the fire's span ([`Serve::READS_SPAN`]): `at` is then the
    /// run's byte in the span's buffer, laid by the walk (and kept in the
    /// layout a recording replays), and nothing is copied.
    pub spanned: bool,
}

impl ReadSpan {
    fn empty(lane: usize) -> ReadSpan {
        ReadSpan {
            lane: u32::try_from(lane).unwrap_or(u32::MAX),
            first: 0,
            rows: 0,
            plane: 0,
            at: 0,
            width: 0,
            layers: 1,
            dtype: Dtype::Bf16,
            direct: false,
            own: true,
            hosted: false,
            seated: false,
            spanned: false,
        }
    }

    #[must_use]
    pub fn values(&self) -> u32 {
        self.rows
            .saturating_mul(self.width)
            .saturating_mul(self.layers)
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        u64::from(self.values()) * elem(self.dtype)
    }

    /// The bytes of the seat it takes: whole words, and where its rows are
    /// not, room to start mid-word as its first row does in the plane
    /// ([`worded`]).
    fn seat_bytes(&self) -> u64 {
        let row = u64::from(self.width) * elem(self.dtype);
        let lead = if row.is_multiple_of(4) { 0 } else { 2 };
        (self.bytes() + lead).next_multiple_of(4)
    }
}

/// A pixel plane a fire writes (by index), its element count, and each
/// lane's (byte, element count) span of the arm's seat, where the plane lies
/// ([`PixelPlane::at`]).
#[derive(Clone, Debug, Default)]
pub struct PixelSpans {
    pub plane: usize,
    pub values: u32,
    pub spans: Vec<(u64, u32)>,
}

/// A pixel plane a fire wrote, read back ([`Shell::fire_planes`]).
#[derive(Clone, Debug)]
pub struct PlaneRead {
    pub output: String,
    /// The plane's values, as f32 (widened where it lands bf16).
    pub values: Vec<f32>,
    /// Each lane's values of it, by the lane's place in the fire's lanes:
    /// none where its class writes no row of the plane.
    pub lanes: Vec<std::ops::Range<usize>>,
}

/// An evacuation staged and not committed ([`Shell::stage_evacuation`]):
/// its copies in a frame not yet submitted, the chunk table it replaced,
/// and the weight caches' entries under the new one.
pub struct StagedEvacuation<B: GpuApi> {
    frame: B::Frame,
    was: engine::chunk::ChunkTable,
    rows: Vec<Vec<u8>>,
    experts: Vec<Vec<u8>>,
}

pub struct Shell<B: Serve> {
    /// Each hybrid beam group's set's rs entries its state holds (§11.1),
    /// by instance: the buffer's base slot they count from and how many, as
    /// the fires planned so far appended them (`beam::Group::appended`).
    beam_appended: std::sync::Mutex<std::collections::HashMap<engine::InstanceId, (u32, Vec<u32>)>>,
    /// Where a load told its weights are held seated each weight shape's
    /// atoms itself (`WeightShape::seated`: its first slot ref), until the
    /// runtime's first residency names its own.
    preseated: Vec<(engine::chunk::ShapeId, u32)>,
    pub tuning: B::Tuning,
    pub device: B::Context,

    /// The highest tier the device runs.
    tier: crate::kernels_slang::Tier,

    /// The dense matmul's tactic at each rung ([`crate::dense`]).
    dense: crate::dense::Dense,
    /// A served load whose programs are not placed yet: a fire is refused.
    unplaced: bool,
    /// The dense planes and the rates the dense kernel was chosen by: what
    /// the settle prices an option's step by under a stated submit bound.
    dense_planes: Vec<(u32, u32, u32, f64)>,
    dense_rates: profile::rates::Rates,
    /// The dense settle a committed measured profile states, taken where
    /// the user's stored one's key does not match and its own does
    /// (`profile::rates::Tuned::committed_settle`).
    committed_settle: Vec<profile::curves::DenseSettled>,
    /// The key the settle looked its stored entries up by, once it ran:
    /// `(of, code)` ([`Shell::settle_key`]).
    settle_keyed: Option<(u32, u32)>,
    /// What the shell timed at load beside its profile's
    /// (`profile::rates::Tuned::timed`): the bound probe, the settle.
    timed: Vec<String>,
    /// Whether the load times what no stored or committed profile states
    /// (`[engine] measure`): skipped, the settle fires nothing.
    measuring: engine::rates::Measuring,
    /// What the dense settle did at each range ([`Shell::settled`]).
    settled: Vec<Settled>,
    /// The settle this load ran, for the engine to keep in the profile.
    to_store: Option<profile::curves::DenseSettled>,
    /// The dense settle left to weigh behind serving, where no stored or
    /// committed settle of the load's key decided every range.
    behind: Option<Behind>,
    /// The reference kernel the work behind serving reads the device's
    /// clock by, laid at load where any is left (nothing is laid or
    /// compiled after ready).
    behind_probe: Option<crate::submit::Probe<B>>,
    /// The arms' timestamps the settle behind serving times its fires by,
    /// laid at load where the load lays none of its own.
    behind_stamps: Vec<B::Stamps>,
    /// One served step as the runtime last told it ([`Shell::set_served_step`]).
    served_step_ns: Option<f64>,

    pipelines: B::Pipelines,

    /// What the load named of its fires before it built or reserved.
    asks: Asks,

    /// The pipelines built as of the last count ([`Shell::built_serving`]).
    built: u64,
    /// Kernels built outside a bind walk that none has counted yet
    /// ([`Self::built_serving`]).
    built_owed: Vec<&'static str>,

    /// The steps walked to be kept since the last count
    /// ([`Shell::recorded_serving`]).
    recorded: u64,
    /// The steps walked and not kept since the last count: each ran its
    /// regions eagerly, with no recording to replay.
    unkept: u64,
    /// Fires of at least these rows run eager where no body holds them, as
    /// the load stated: the least the arm walk left out, its shapes unstated.
    eager_rows: Option<u32>,
    /// The stated step shapes the load runs eager, by index: those the arm
    /// walk lays no composition of, and those it left one out of.
    eager_steps: std::collections::BTreeSet<usize>,
    /// The request classes stated eager at load, by class (interim: those
    /// whose lanes carry an attachment).
    eager_classes: Vec<bool>,
    /// The stated step compositions ([`Shell::record_bodies`]).
    pub steps: Option<engine::StepShapes>,
    /// The composition of the step being fired, where its caller states it
    /// (the engine's fires): what a stated eager shape is told by.
    pub step: Option<engine::StepComposition>,
    /// The load records its bodies: a kept walk is recorded and not run.
    pub arming: bool,
    /// The arm walk's composition in hand, by its place in the walk.
    pub walk_at: Option<usize>,
    /// The arm walk's fire filled a family the load already holds
    /// ([`Shell::fill_once`] before its plan): its walk lays into a frame
    /// that records nothing, and nothing runs.
    pub arm_filled: bool,
    /// Serving fires that walked for their fill, since the last count.
    filled_in_fire: u64,
    /// Serving fires whose fill a lay-only pass laid, since the last count,
    /// and the host time those passes took, all told.
    laid_at_first_fire: u64,
    pub lay_ns: u64,
    /// The fire's lay-only pass found no family whose views lie where its
    /// own windows do ([`Serve::lay_fill`]): the fire walks live, never
    /// recorded, where no body can answer its windows' rows.
    pub windows_unlaid: bool,
    /// Serving fires walked so, since the last count.
    walked_for_window: u64,
    /// Whether a fire walked so was named, once a load.
    walked_for_window_named: bool,
    /// The step the plan just walked is one so.
    window_walk: bool,
    /// The arm walk's compositions a lay-only pass laid, not walked, and
    /// the host time its passes took.
    pub laid_walk: u64,
    pub lay_walk_ns: u64,
    /// The fires since the last count that ran eager as stated.
    eager: u64,
    /// The load armed its bodies ([`Shell::record_bodies`]): a fire of an
    /// armed kind fills a body, never records one.
    pub armed: bool,
    /// The load is done and serving: a fire the load neither armed nor
    /// stated eager is a bug from here ([`Shell::unarmed`]).
    pub serving: bool,
    /// The step the backend's plan just walked eagerly is one the load
    /// stated eager by its kind (no recording can hold it): counted so.
    pub eager_next: bool,
    /// Serving fires whose walk matched no armed body, by what they were:
    /// each named once ([`Plan::Fill`]).
    unarmed_named: std::collections::BTreeSet<String>,
    /// The tier moves through the host since the last count that found
    /// frames in flight and waited for them ([`Shell::drained_serving`]).
    drained: u64,

    /// The most dispatches a walked fire's frame encoded, and the most
    /// launches a walked fire made of its regions, since the last count
    /// ([`Shell::walked_serving`]).
    walked: (u64, u32),

    /// Every fire walked eagerly, none recorded or replayed: a check's
    /// walked load ([`Shell::walk_every_fire`]).
    walk_only: bool,
    /// Optional host-bridged `comm` client table (TCP PP P2P / UDS+SHM TP).
    #[cfg(not(target_arch = "wasm32"))]
    host_comm: Option<std::sync::Arc<comm::HostBridge>>,
    #[cfg(not(target_arch = "wasm32"))]
    overlay_root: u32,
    /// The rows the host has had read back for it, and the bytes copied
    /// into readout seats, by every fire so far ([`Shell::readout_tally`]).
    readout_tally: (u64, u64),
    /// The rungs the load laid and the estimate it weighed them by, where
    /// the profile states every `[rates]` key.
    weighed: Option<engine::load::check::Weighed>,
    /// The platform's bound on one submission and what holds a serving step
    /// to it (`crate::submit`); none where it states none.
    submit_bound: Option<crate::submit::SubmitBound>,
    /// Under a stated submit bound, the probe a frame that follows an idle
    /// device re-times its clock by, and the clock it last read
    /// ([`Shell::retime`]).
    probe: Option<(crate::submit::Probe<B>, crate::submit::Clock)>,
    /// The probes fired since the last count ([`Shell::probed_serving`]).
    probed: u64,
    /// The next step walks a layer at a time: its estimate is past the
    /// bound whole (`crate::submit::Admitted::Layers`).
    split_next: bool,
    /// The consecutive layers each submission of a split walk takes
    /// (`crate::submit::pack_layers`), 1 where the backend splits it.
    split_layers: u32,
    /// Under a stated submit bound, the next step's estimate at a ratio of
    /// 1 (`crate::submit::SubmitBound::raw_ns`), which its flight carries
    /// to its landing.
    estimate_next: Option<crate::submit::Estimated>,
    /// The landed fires whose device time is not yet read, each with its
    /// estimate ([`Shell::timed`]).
    timing: Vec<(crate::submit::Estimated, crate::submit::DeviceTime)>,
    /// While the dense settle times its fires: the device time of each step
    /// that landed, read from its arm's timestamps ([`Shell::timed`]).
    spans: Option<Vec<crate::submit::DeviceTime>>,
    /// The device time, ns, of the last fire whose time was read
    /// ([`Shell::track`]).
    last_landed: Option<u64>,
    /// The kernels the last walked step picked, by class.
    last_picks: Vec<String>,
    /// Under a stated submit bound, each arm's timestamps, laid at load
    /// ([`Serve::Stamps`]): the step in flight on an arm writes its own.
    stamps: Vec<B::Stamps>,

    pub handles: Handles<B>,
    trace: Trace,
    /// How `trace`'s values lie by row.
    laid: poem_exec::fire::reach::Rows,
    compiled: CompiledModel,

    budgets: Budgets,
    pub weights: Weights<B>,
    /// A fire's arena and kernel scratch, at the top of the pool.
    span: Span<B>,
    pools: Pools<B>,
    /// The weight cache's row tables (PLE), streamed through pool slots.
    pub row_caches: crate::store::rows::RowCaches<B>,
    /// The weight cache's routed experts, streamed through pool slots.
    pub expert_caches: crate::store::experts::ExpertCaches<B>,

    inputs: Vec<Inputs<B>>,

    pub readout: Vec<B::Buffer>,

    out_width: u32,

    pub arms: Arms,

    pub airborne: Airborne,

    pub inflight: VecDeque<Flight<B>>,

    grafted: Option<B::Pending>,

    /// The rows of the steps that landed and that a ticket can still ask
    /// for, until they are taken ([`Shell::rows_of`]) or the next frame
    /// opens ([`Shell::open_frame`]).
    landed: BTreeMap<u64, Vec<Vec<f32>>>,

    /// The first step of the open frame: a step before it lands for nobody.
    kept_from: u64,

    /// The backend's own state.
    pub shelf: B::Shelf,

    page_tables: usize,

    patch_seat: Option<crate::inputs::PatchSeat>,

    patch_fold: u32,

    drops_patch_rows: bool,

    states_mrope: bool,
    /// The trace reads each row's last key.
    states_ends: bool,

    /// The trace reads each row's image mark.
    states_marks: bool,

    /// The token patch each class cuts its clips by, where it reads one.
    token_patches: Vec<Option<[u32; 3]>>,

    /// Each class's first read of a clip's own grid or rows, where it reads
    /// one: a fire of the class that carries no clip has none to give it.
    clip_reads: Vec<Option<u32>>,

    gathers_readout: bool,

    copies: bool,

    masked: poem_ir::ClassSet,
    /// The classes an attention that is not causal runs in: their rows read
    /// their lane's keys to its last.
    wide: poem_ir::ClassSet,
    /// The classes that read a recurrent state.
    stateful: poem_ir::ClassSet,

    corrected: poem_ir::ClassSet,

    /// The classes whose decode steps carry a lane's buffered rows in their
    /// own kernels (`dispatch::ssm`, `crate::kernels_slang::ssm::Carry`): every
    /// recurrence their windows run is a gated delta's decode step or a
    /// conv's. A lane of one replays no row through the extended run; a
    /// class running a decode step with no carried form (KDA's, the n-gram
    /// id window's) replays its lanes' rows extended.
    carrying: poem_ir::ClassSet,

    adapter_fact: Option<u32>,

    adapters: crate::adapter::Slots,

    held: Vec<u32>,

    /// What a dispatch binds the backend had built at the last count
    /// ([`Shell::bound_serving`]).
    bound: u64,

    rs_layout: Option<std::sync::Arc<crate::rs::Layout>>,
    /// The snapshot table a fire whose lanes snapshot binds (CONTRACT-BC 16).
    snaps: Option<B::Buffer>,
    /// The last staged fire's capturing lanes' rows ([`Shell::score_rows`]):
    /// the segment buffer of the score room they lie in, and each one's
    /// source lane and the bytes its key row, and its page row where it has
    /// one, start at there.
    #[allow(clippy::type_complexity)]
    last_capture: Option<(B::Buffer, Vec<(u32, u64, Option<u64>)>)>,

    rs_buffers: Option<crate::rs::Buffers>,

    rs_held: Option<crate::rs::Reservation<B>>,

    out: Option<ValueId>,
    readouts: Vec<ReadoutPlane>,
    /// The classes that walk a drafted block's rows by the fire's lanes: a
    /// lane of one reads out every row it brings.
    block_walks: poem_ir::ClassSet,
    feeds: poem_exec::feeds::Feeds,
    voxel_seat: Option<crate::inputs::VoxelSeat>,
    /// Each voxel input, by id.
    voxel_inputs: Vec<poem_exec::feeds::Seat>,
    pixels: Vec<PixelPlane>,
    pub pixel_out: Vec<B::Buffer>,
}

/// What a trace may ask of this backend beyond the ops every backend runs: no
/// stage fills a fire's image marks.
const SERVES: &[poem_exec::Feature] = &[
    poem_exec::Feature::RelPosAttn,
    poem_exec::Feature::ChannelAttn,
    poem_exec::Feature::SegmentPool,
    poem_exec::Feature::PatchPlaces,
    poem_exec::Feature::ImageMarks,
];

impl<B: Serve> Shell<B> {
    pub fn load(boot: Boot<'_, B>) -> Result<Shell<B>> {
        poem_exec::admit(&boot.trace, SERVES)?;
        // Each phase's time, said once the load stands: what a boot that
        // measures nothing still spends, by name.
        let started = crate::Instant::now();
        let (boot, mut fitted) = Shell::fit(boot)?;
        let opened = started.elapsed();
        let mut asks = Shell::name(&boot, &fitted, None)?;
        let named = started.elapsed();
        // Each dense kernel's curve at the model's own planes, to the widest
        // fire the load lays (the top the naming raise picked, with the
        // profile path's kernels where no curve was timed yet): rows past it
        // are never served. Timed, the load is named again with the
        // kernels the curves pick.
        let top = asks.rungs.iter().copied().max().unwrap_or(1);
        if Shell::rate_shapes(&boot, &mut fitted, top)? {
            let started = crate::Instant::now();
            asks = Shell::name(&boot, &fitted, None)?;
            tracing::info!(
                top,
                kernels = asks.kernels.len(),
                ms = started.elapsed().as_millis() as u64,
                "the dense kernels' curves timed to the load's top: the load named again with \
                 the kernels they pick"
            );
        }
        let curved = started.elapsed();
        let device = &fitted.device;

        // Each is held to what the device binds a stage, by name, and then
        // built, before the load reserves anything: what the device has
        // left is then past every pipeline a fire of this load asks for.
        for kernel in &asks.kernels {
            B::hold(device, kernel.unit, kernel.key)?;
        }
        let pipelines = B::Pipelines::default();
        let held = device.outside();
        for kernel in &asks.kernels {
            B::build(device, &pipelines, kernel.unit, kernel.key)?;
        }
        tracing::info!(
            kernels = asks.kernels.len(),
            named = ?asks.kernels.iter().map(|kernel| kernel.key).collect::<Vec<_>>(),
            dispatches = asks.dispatches,
            driver = device.outside().saturating_sub(held),
            "every pipeline a fire of this load asks for is named by a walk that fires \
             nothing, and built before the load reserves"
        );
        fitted.pipelines = pipelines;
        fitted.asks = asks;
        let built = started.elapsed();
        let shell = Shell::raise(boot, fitted)?;
        let ms = |d: std::time::Duration| d.as_millis() as u64;
        tracing::info!(
            open_ms = ms(opened),
            name_ms = ms(named - opened),
            curves_ms = ms(curved - named),
            pipelines_ms = ms(built - curved),
            raise_ms = ms(started.elapsed() - built),
            total_ms = ms(started.elapsed()),
            "load phases: the device opened and its rates resolved (or timed), the fires named, \
             the dense curves resolved (or timed), every named pipeline built, the shell raised \
             (weights laid, guest pipelines built, the settle, the bound's probe)"
        );
        Ok(shell)
    }

    /// What a load of `boot` names from its fires at `rung` alone, or where
    /// [`Shell::load`] names them where `None`: a fire of
    /// each class and of every mix that cuts a region, staged and walked
    /// into a sink that fires nothing. Nothing is reserved.
    pub fn named_at(boot: Boot<'_, B>, rung: Option<u32>) -> Result<Asks> {
        let (boot, fitted) = Shell::fit(boot)?;
        Shell::name(&boot, &fitted, rung)
    }

    /// Each dense kernel's curve at the model's own planes timed to `top`
    /// rows where the profile lacks it (`crate::rates::shapes_at_load`),
    /// into `fitted`'s tuning; whether any was timed.
    fn rate_shapes(boot: &Boot<'_, B>, fitted: &mut Fitted<B>, top: u32) -> Result<bool> {
        if !fitted
            .tuning
            .profile()
            .rates()
            .complete(&crate::rates::KEYS)
        {
            return Ok(false);
        }
        let multiplied = crate::dense::multiplied(&boot.trace);
        let counts = crate::top::counts(&boot.trace)?;
        let shapes: Vec<(u32, u32)> = crate::dense::planes(&counts, Some(&multiplied))
            .into_iter()
            .map(|(n, k, ..)| (n, k))
            .collect();
        let before = fitted.tuning.profile().rates().kernel_curves;
        fitted.tuning = B::rate_shapes(
            &fitted.device,
            boot.device,
            fitted.tuning.clone(),
            &shapes,
            counts.weight_bytes,
            top.max(1),
        )?;
        Ok(fitted.tuning.profile().rates().kernel_curves != before)
    }

    /// Opens the device `boot` names and fits the load to it: the trace
    /// fused for the device, admitted, its budgets and slots fitted. Nothing
    /// is compiled, built or reserved: each raise compiles at the top its
    /// device binds.
    fn fit(boot: Boot<'_, B>) -> Result<(Boot<'_, B>, Fitted<B>)> {
        let mut boot = boot;
        let (device, mut tuning) = B::open(boot.device, boot.residency.device, boot.handed.take())?;
        let tier = B::tier(&device);
        let catalog = if poem_compiler::kernels::reference_floor_enabled() {
            poem_compiler::kernels::empty_catalog()
        } else {
            poem_compiler::fuse::flags::on(
                tuning.profile(),
                &poem_compiler::kernels::load_catalog(B::kernel_target()),
            )
        };
        let mut boot = Boot {
            trace: poem_compiler::fuse::select::annotate_specs(
                boot.trace,
                &catalog,
                &std::collections::BTreeMap::new(),
            ),
            ..boot
        };
        B::admit(&device, &mut tuning, tier, &boot.trace)?;
        let profile = boot
            .profile
            .take()
            .unwrap_or_else(|| DeviceProfile::of(tuning.profile(), device.cores(), &[], &[]));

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
        let weights: u64 = crate::weights::plane_reservations(&boot.trace)?
            .iter()
            .sum();
        let room = device.left().saturating_sub(weights) / 2;
        let stated = budgets
            .voxels
            .as_ref()
            .map_or(0, |ladder| ladder.max_voxels);
        let mut budgets = poem_compiler::fit_voxels(&boot.trace, budgets, &profile, room);
        let mut voxel_classes = Vec::new();
        let mut voxel_pressed = false;
        // One fitted to memory stops at what the program's inputs state.
        if stated == 0
            && let Some(ladder) = budgets.voxels.clone()
        {
            let plan = poem_compiler::compile_axes(&boot.trace, &budgets, &profile)?;
            let tokens = boot.budget.max_tokens;
            voxel_classes = crate::inputs::stated_classes(&boot.trace, &plan, tokens);
            let most = crate::inputs::stated_voxels(&boot.trace, &plan, tokens);
            if let Some(most) = most.filter(|&most| most < ladder.max_voxels) {
                tracing::info!(
                    fitted = ladder.max_voxels,
                    rows = most,
                    "the voxel ceiling is what the program's inputs state, less than memory holds"
                );
                budgets.voxels = Some(ladder.clone().at(most));
            }
            // Each class at its own rows where they are fewer; where the
            // room holds some class fewer than it states with the others
            // carved as wide, what it holds with each at its own.
            let held = budgets.voxels.clone().unwrap_or(ladder);
            let widest = (voxel_classes.iter())
                .filter_map(|class| {
                    let (n, d) = class.growth;
                    let rows = class.reads?.saturating_mul(u64::from(n));
                    Some(rows.div_ceil(u64::from(d.max(1))))
                })
                .max()
                .and_then(|rows| u32::try_from(rows).ok())
                .unwrap_or(u32::MAX);
            let mut own = crate::inputs::own_rows(&held, &voxel_classes, false);
            if held.max_voxels < widest {
                let at = |rows: u32| {
                    crate::inputs::own_rows(&held.clone().at(rows), &voxel_classes, true)
                };
                let rows = poem_compiler::voxels_within(room, held.max_voxels, |rows| {
                    let budgets = Budgets {
                        voxels: Some(at(rows.min(widest))),
                        ..budgets.clone()
                    };
                    poem_compiler::compile_axes(&boot.trace, &budgets, &profile)
                        .map_or(u64::MAX, |plan| plan.arena.bytes)
                });
                if rows > held.max_voxels {
                    own = at(rows.min(widest));
                    voxel_pressed = true;
                }
            }
            if own != held {
                tracing::info!(
                    ceiling = own.max_voxels,
                    rows = ?own.class_rows,
                    pressed = voxel_pressed,
                    "each voxel class is carved at the rows its program states, where fewer"
                );
            }
            budgets.voxels = Some(own);
        }
        if boot.slots == 0 {
            boot.slots = poem_compiler::fit_frame_slots(
                &boot.trace,
                budgets.voxels.as_mut(),
                room,
                engine::fit::least_state_slots(1),
                boot.runahead.frames_in_flight,
            );
        }
        Ok((
            boot,
            Fitted {
                device,
                tuning,
                tier,
                budgets,
                voxel_classes,
                voxel_pressed,
                profile,
                pipelines: B::Pipelines::default(),
                asks: Asks::default(),
            },
        ))
    }

    /// The load's own code against a backend that reserves nothing: the
    /// shell it raises is walked for every kernel a fire of this load can
    /// ask for, at `rung` or where a load names them, before the device
    /// holds a byte of the model.
    fn name(boot: &Boot<'_, B>, fitted: &Fitted<B>, rung: Option<u32>) -> Result<Asks> {
        let Fitted {
            device,
            tuning,
            tier,
            budgets,
            voxel_classes,
            voxel_pressed,
            profile,
            ..
        } = fitted;
        let named = Shell::<Named<B>>::raise(
            Boot {
                trace: boot.trace.clone(),
                contract: boot.contract,
                checkpoint: boot.checkpoint,
                budget: boot.budget.clone(),
                patches: boot.patches.clone(),
                voxels: boot.voxels.clone(),
                profile: None,
                page_size: boot.page_size,
                context: boot.context,
                slots: boot.slots,
                runahead: boot.runahead,
                device: boot.device,
                residency: boot.residency.clone(),
                handed: None,
                check: boot.check,
                places_programs: boot.places_programs,
            },
            Fitted {
                device: crate::named::Facts::of::<B>(device),
                tuning: tuning.clone(),
                tier: *tier,
                budgets: budgets.clone(),
                voxel_classes: voxel_classes.clone(),
                voxel_pressed: *voxel_pressed,
                profile: profile.clone(),
                pipelines: Default::default(),
                asks: Asks::default(),
            },
        )?;
        named.asks(rung)
    }

    /// Raises the shell of a load fitted to its device: every reservation
    /// the model serves from, in the one order, on whatever backend `B` is.
    /// A naming load ([`Named`]) runs this same code and reserves nothing.
    fn raise(boot: Boot<'_, B>, fitted: Fitted<B>) -> Result<Shell<B>> {
        let unplaced = boot.places_programs;
        let Fitted {
            device,
            tuning,
            tier,
            mut budgets,
            voxel_classes,
            mut voxel_pressed,
            profile,
            pipelines,
            asks,
        } = fitted;
        let mut boot = boot;
        let weights_held = boot.residency.weights_held;
        let pinned_experts = boot.residency.pinned_experts;
        let kv_budget = boot.residency.device_kv_budget;
        // On a device whose memory is the host's no host tier is seated:
        // suspended kv goes to the disk, and a stated one is refused here,
        // by the naming load, before the device holds a byte of the model.
        let host_kv_budget = match device
            .memory()
            .host_tier(boot.residency.host_kv_budget)
            .map_err(Fault::Residency)?
        {
            engine::HostTier::Absent => None,
            engine::HostTier::Seated(stated) => stated,
        };

        let facts = kv::probe(&boot.trace)?;

        let handles = Handles::new();

        // One chunk pool holds every kv page, every record and the rs list
        // (SPEC 11): the compiler's GPU recipe is its one layout source,
        // the chunk, the list slot (its tokens are the kv page size) and
        // where every row lies in its slot.
        let rs_layout = crate::rs::Layout::read(&boot.trace)?.map(std::sync::Arc::new);
        let recipe = crate::chunks::recipe(
            &boot.trace,
            &budgets,
            boot.page_size,
            boot.context,
            device.max_buffer(),
            B::chunk_bytes(boot.device),
        )?;
        let rows = crate::store::Rows::plan(&boot.trace, &recipe, &facts, rs_layout.as_deref())?;
        let beside_rings = poem_compiler::chunk::windowed_throughout(&boot.trace);
        // The tables a plain token-id gather alone reads stream by their
        // rows through weight slots of the pool; they stay on the host.
        let row_shapes = crate::store::rows::RowsShape::of(
            &boot.trace,
            &recipe,
            &crate::store::rows::streamed(&boot.trace),
        )?;
        // Every routed bank streams an expert at a time through weight
        // slots of the pool; the banks stay on the host.
        let expert_shapes = crate::store::experts::ExpertShape::of(
            &boot.trace,
            &recipe,
            &crate::store::experts::streamed(&boot.trace),
            crate::store::rows::WEIGHTS + u32::try_from(row_shapes.len()).unwrap_or(u32::MAX),
            boot.budget.max_tokens,
            device.max_buffer(),
        )?;
        let streamed: Vec<usize> = row_shapes
            .iter()
            .flat_map(|shape| shape.tables.iter().map(|table| table.param))
            .chain(expert_shapes.iter().flat_map(|shape| shape.params()))
            .collect();
        let page_size = if rows.tokens > 0 {
            rows.tokens
        } else {
            boot.page_size
        };
        let asked = Paging::of(page_size, boot.context, boot.slots, 1)?;
        let chunk = rows.chunk_bytes;
        let rs_bytes = rows.rs.as_ref().map_or(0, |rs| rs.bytes);
        let rs_tokens = rows.rs.as_ref().map_or(0, |rs| rs.tokens);
        // One working set, as the runtime counts it: its pages, its record
        // and one written copy-on-write, and a chunk of the rs list, beside
        // the null chunk. No recurrent row is laid for the context, whatever
        // the model: the rows a lane leaves unfolded, or may take back, are
        // slots its fires take of the pool as they stand and give back as
        // they fold.
        let least_chunks = crate::store::layout::Layout::least_chunks(
            chunk,
            [rows.list_bytes, rows.fixed_bytes],
            rows.pieces,
            asked.pages_per_slot,
        ) + u32::from(rows.rs.is_some())
            + rows.buffer.map_or(0, |b| {
                let per = u32::try_from(chunk / b.bytes.max(1)).unwrap_or(1).max(1);
                asked.context().div_ceil(b.tokens.max(1)).div_ceil(per)
            });
        // The most pages a lane's table takes: its context's, of the kv
        // page or the window buffer's (as many rows a slot), and as many
        // fire slots past them.
        let table_pages = asked.pages_per_slot + 2 * u32::from(rows.buffer.is_some());
        let least = Paging {
            pages: u64::from(asked.pages_per_slot),
            ..asked
        };

        // A fire's arena and kernel scratch, laid at every rung's width
        // (every power of two of tokens from 1, then the top fire's, each
        // by the same static sizing); they take the pool's top chunks once
        // it is reserved, each rung's carve anchored at the span's end, so
        // a rung below the top lends the span under its carve to state and
        // a raise evacuates it (`Engine::evacuate`). A rung is a function of
        // the fire's rows: a recorded frame binds one rung's place only.
        //
        // A rung whose span cannot lie in one binding is no rung of this
        // device: the span lies in the pool's last segment, and no segment
        // is past a binding. The top is the widest rung that can; a fire
        // wider than it has no carve, so the load's fires are cut to it and
        // the model compiled again at it (its own carve is laid again, as
        // it may differ from the rung's laid under the wider top).
        // What an arm's inputs store seats beside a fire's rows.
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

        // Each voxel input, by id: staged at its own width and element.
        let voxel_inputs = poem_exec::feeds::voxel_inputs(&boot.trace);
        let voxel_row_bytes = (voxel_inputs.iter())
            .map(poem_exec::feeds::Seat::row_bytes)
            .max()
            .unwrap_or(0)
            .max(1);
        let voxel_token_grid = (boot.trace.values.iter()).any(|decl| {
            matches!(
                decl.def,
                poem_ir::Def::Input(RuntimeInput::TokenGrid { .. })
            )
        });
        let seat_of = move |ladder: Option<&poem_compiler::VoxelLadder>| {
            ladder.map(|ladder| crate::inputs::VoxelSeat {
                rows: u64::from(ladder.max_voxels),
                clips: u64::from(ladder.max_clips),
                row_bytes: voxel_row_bytes,
                token_grid: voxel_token_grid,
            })
        };
        let mut voxel_seat = seat_of(budgets.voxels.as_ref());
        // A ceiling the load states, or one fitted to memory, which the
        // inputs store may cut where a fire's store would lie past one
        // binding or its 32-bit words.
        let fitted_to_memory = boot
            .voxels
            .as_ref()
            .is_some_and(|ladder| ladder.max_voxels == 0);
        // An arm's inputs store for fires of a budget: where each input lies,
        // and its bytes.
        let binding = device.max_buffer();
        let segs = device.pool_segments();
        let lay_inputs = |budget: &poem_compiler::Budget,
                          compiled: &CompiledModel,
                          feeds: &poem_exec::feeds::Feeds,
                          capture: bool,
                          voxel_seat: Option<crate::inputs::VoxelSeat>,
                          voxel_rows: &[poem_exec::feeds::VoxelRows]| {
            crate::inputs::Laid::lay(
                budget,
                asked,
                rows.tables.len(),
                table_pages,
                compiled.classes.classes.len(),
                fallback::gathers(&boot.trace, compiled, crate::window::CARRIES),
                patch_seat,
                states_mrope,
                &feeds.seats(),
                feeds.selections.len(),
                voxel_seat,
                voxel_rows,
                rows.pieces,
                capture,
                rows.rs.as_ref().map(|rs| rs.tokens),
                rows.buffer
                    .is_some()
                    .then(|| u32::try_from(rows.rings()).unwrap_or(u32::MAX)),
                binding,
                // Every load lays a fire's beam groups (`crate::beam`): the
                // kv planes a page holds (each kv row's keys and values) and
                // the rs planes an rs page holds.
                Some(crate::inputs::BeamFacts {
                    planes: u32::try_from(2 * rows.kv_rows.len()).unwrap_or(u32::MAX),
                    rs_planes: rows
                        .rs
                        .as_ref()
                        .map_or(0, |rs| u32::try_from(rs.plane_at.len()).unwrap_or(u32::MAX)),
                    frames: u32::try_from(boot.runahead.frames().max(1)).unwrap_or(u32::MAX),
                }),
            )
        };
        let arms = u32::try_from(boot.runahead.frames().max(1)).unwrap_or(u32::MAX);
        // What the device leaves a pool once the weights it holds are laid:
        // every plane but those the token tables stream, and every plane the
        // load derives from them past sizing (`weights::derived_bytes`).
        let pool_left = {
            let planes = crate::weights::plane_reservations(&boot.trace)?;
            let held: u64 = planes
                .iter()
                .enumerate()
                .filter(|(at, _)| !streamed.contains(at))
                .map(|(_, bytes)| *bytes)
                .sum();
            device
                .left()
                .saturating_sub(held)
                .saturating_sub(crate::weights::derived_bytes(&boot.trace))
        };
        // The roofline the device's rates state (`engine::roofline`): where
        // the profile states them all, the top rung is the estimate's pick
        // (`engine::load::choose_tiled`, each plane's rows padded to the row
        // tile of the kernel this backend picks at its shape), among the
        // feasible rungs to the estimate's fire top (its argmax over the
        // lattice to the context, `FireEstimate::fire_top`); a fire never
        // runs past the pick.
        let rated = tuning.profile().rates().complete(&crate::rates::KEYS);
        let counts = if rated {
            Some(crate::top::counts(&boot.trace)?)
        } else {
            None
        };
        // A load that skips measuring (`[engine] measure = false`) with no
        // roofline stated serves by the estimate's static half: the dense
        // matmul takes the profile path's kernel a rung, and the fire top is
        // a decode fire of the load's lanes; each said by name.
        let skipping = B::measuring(boot.device) == engine::rates::Measuring::Skip;
        let unweighed = skipping && !rated;
        if unweighed {
            tracing::info!(
                "skipped: the roofline `[rates]` {:?} (`[engine] measure = false`, no layer states \
                 them), served by the estimate: the dense matmul weighs the stated kernel curves, \
                 else each rung's work shape (`dense matmul` lines), and the fire top is a decode \
                 fire of the load's lanes (no rate weighs the rungs)",
                tuning.profile().rates().missing(&crate::rates::KEYS)
            );
        }
        let plane_counts = match (&counts, unweighed) {
            (Some(counts), _) => Some(counts.clone()),
            (None, true) => Some(crate::top::counts(&boot.trace)?),
            (None, false) => None,
        };
        let device_profile = tuning.profile().clone();
        // The live range the fire-top rule weighs a span against: the pool the room
        // leaves past one working set at the declared context, bound in the
        // segments the kernels bind.
        let live = {
            let state = pool_left.saturating_sub(u64::from(least_chunks) * chunk);
            kv_budget
                .map_or(state, |budget| budget.min(state))
                .min(binding.saturating_mul(u64::from(segs)))
        };
        // The dense tactic to the asked top (rungs: every power of two of
        // rows, then the top): the vector or the tiled kernels, whichever the
        // estimate weighs faster, one a rung where fires are recorded a rung
        // (`crate::dense`), else at each fire's rows.
        let counts_of_rates = plane_counts.as_ref().ok_or_else(|| {
            Fault::Residency(format!(
                "the profile states no `[rates]` {:?}, which the dense matmul's kernel at each \
                 rung is chosen by",
                device_profile.rates().missing(&crate::rates::KEYS)
            ))
        })?;
        let dense_planes = crate::dense::planes(
            counts_of_rates,
            Some(&crate::dense::multiplied(&boot.trace)),
        );
        // The rungs to `chunk`, the most rows a fire takes and the rows the
        // chunker cuts a prompt by (every full chunk lands at its rung's top,
        // which is picked there, `crate::dense::choose`).
        let choose_dense = |chunk: u32| {
            let top = chunk.max(1);
            let mut rungs = engine::memory::rungs(1, top);
            if rungs.last() != Some(&top) {
                rungs.push(top);
            }
            let rates = device_profile.rates();
            // Where the load skips measuring with no roofline stated, the
            // curves stated (a committed profile's, the user's) weigh the
            // kernels as a measured load's do.
            let weighed = if unweighed {
                crate::dense::choose_unrated(
                    B::TARGET,
                    &rungs,
                    |rows| tuning.gemm(tier, rows),
                    &rates,
                    &dense_planes,
                    B::RECORDS,
                    Some(top),
                )
            } else {
                crate::dense::choose(
                    B::TARGET,
                    &rungs,
                    |rows| tuning.gemm(tier, rows),
                    &rates,
                    &dense_planes,
                    B::RECORDS,
                    Some(top),
                )
            };
            let said = |weighed: Vec<crate::dense::Weighed>| -> Vec<String> {
                weighed
                    .iter()
                    .map(|w| {
                        if B::RECORDS {
                            w.to_string()
                        } else {
                            format!("{w}; eager, each fire at its own rows")
                        }
                    })
                    .collect()
            };
            match weighed {
                // No curve stated where the load skips measuring: each
                // rung's kernel estimated from the work's shape, by the
                // roofline where one is stated (`crate::dense::by_shape`).
                Err(crate::dense::UNREACHED) if skipping => {
                    let roofline = engine::roofline::Constants::of(&rates).ok();
                    let (dense, lines) = crate::dense::by_shape(
                        B::TARGET,
                        &rungs,
                        |rows| tuning.gemm(tier, rows),
                        roofline.as_ref(),
                        &dense_planes,
                        B::RECORDS,
                        Some(top),
                    );
                    let lines = lines
                        .into_iter()
                        .map(|line| {
                            format!(
                                "{line} (skipped: no kernel's curve is stated, \
                                 `[engine] measure = false`; served by the estimate)"
                            )
                        })
                        .collect();
                    Ok((dense, lines))
                }
                // No curve timed yet (the naming raise, before the load
                // times them to its top): the profile path's kernel a rung.
                Err(crate::dense::UNREACHED) => Ok((
                    crate::dense::Dense::path(&rungs, |rows| tuning.gemm(tier, rows)),
                    Vec::new(),
                )),
                Err(key) => Err(Fault::Residency(format!(
                    "the profile states no `[rates] {key}`, which the dense matmul's kernel at \
                     each rung is chosen by"
                ))),
                Ok((dense, weighed)) => {
                    let mut lines = said(weighed);
                    if unweighed && rates.launch_ns.is_none() {
                        lines.push(
                            "the stated curves weigh the kernels with no launch a plane \
                             (skipped: `[rates] launch_ns`, no layer states it; a plane's \
                             launch is the same whichever kernel runs it)"
                                .to_string(),
                        );
                    }
                    Ok((dense, lines))
                }
            }
        };
        let asked_chunk = budgets.tokens.max_tokens.max(1);
        let (dense, mut weighed_dense) = choose_dense(asked_chunk)?;
        let mut dense = std::sync::Arc::new(dense);
        let row_tile: engine::roofline::RowTile = {
            let dense = std::sync::Arc::clone(&dense);
            std::sync::Arc::new(move |m, n, k| {
                crate::kernels_slang::linear::gemm::tile_for(B::TARGET, dense.at(m, n, k), n, k)
                    .row_tile()
            })
        };
        let mut chosen: Option<engine::load::TopRung> = None;
        // The widest rung the load lays once the pick is made: the pick's,
        // or a check's past it.
        let mut laid: Option<u32> = None;
        // No rate weighs the rungs where the load skips measuring with no
        // roofline stated: the fire top is the narrowest rung a full decode
        // fire of the load's lanes takes (one row a lane), a prompt chunked
        // to it, or one that holds the fire no guest cuts
        // (`engine::load::holding`), never wider than the rungs the room
        // holds.
        if unweighed {
            let lanes = budgets.tokens.max_lanes.max(1);
            let facts = &boot.trace.facts;
            let whole = facts.picture_rows.max(facts.fire_rows).unwrap_or(0);
            let asked = budgets.tokens.max_tokens;
            let narrowest = (engine::memory::rungs(1, asked).into_iter())
                .find(|&tokens| tokens >= lanes.max(whole))
                .unwrap_or(asked);
            if narrowest < asked {
                tracing::info!(
                    lanes,
                    tokens = narrowest,
                    asked,
                    "skipped: the fire top's weighing (no roofline), served by the estimate: the \
                     narrowest rung a decode fire of the load's {lanes} lanes takes, a prompt \
                     chunked to it"
                );
                laid = Some(narrowest);
            }
        }
        let mut weighed: Option<engine::load::check::Weighed> = None;
        // The estimate the pick weighed the rungs by: what a serving step is
        // held to a stated submit bound by (`crate::submit`).
        let mut fire_estimate: Option<engine::load::FireEstimate> = None;
        // The rungs this device cannot lay, and why, said once.
        let mut said = false;
        // A voxel ceiling fitted to memory with no rung of it feasible,
        // searched down ([`crate::inputs::VoxelSearch`]).
        let mut voxel_search = crate::inputs::VoxelSearch::default();
        let mut voxel_said = false;
        let mut voxel_fitted: Option<Option<poem_compiler::VoxelLadder>> = None;
        let (compiled, mut span, out, out_width, pixels, readouts) = loop {
            let compiled = compile_axes(&boot.trace, &budgets, &profile)?;
            let top = budgets.tokens.max_tokens;
            let mut rung_tokens = engine::memory::rungs(1, top);
            if rung_tokens.last() != Some(&top) {
                rung_tokens.push(top);
            }
            if let Some(laid) = laid {
                rung_tokens.retain(|&tokens| tokens <= laid);
            }
            let span = Span::plan(
                &boot.trace,
                &compiled,
                &budgets,
                &rung_tokens,
                least,
                &tuning,
                device.max_buffer(),
            )?;
            // A fire's own windowed rows lie in slots of its activation
            // span, laid as the window buffer's (CONTRACT-BC 19).
            let mut span = span;
            if let Some(buffer) = rows.buffer {
                span.with_fire_slots(
                    buffer.tokens,
                    budgets.tokens.max_lanes,
                    buffer.bytes,
                    crate::store::layout::gcd(rows.chunk_bytes, buffer.bytes),
                    device.pool_segments() == 1,
                );
                tracing::info!(
                    slot_bytes = buffer.bytes,
                    rungs = ?span.fire_bytes(buffer.bytes),
                    "each rung's activation holds its fires' own windowed rows: (tokens, bytes)"
                );
            }
            // A capturing lane's row is as wide as the load's context, in its
            // pages: the widths the span lays its rows at.
            let class_outputs = poem_exec::feeds::class_outputs(
                &boot.trace,
                &compiled,
                asked.context(),
                asked.page_size,
            )
            .map_err(|why| Fault::Unbound { what: why })?;
            let has_pp_send = boot.trace.nodes.iter().any(|n| {
                matches!(
                    n.op,
                    poem_ir::Operation::Collective(poem_ir::Collective::Send { .. })
                )
            });
            if class_outputs.is_empty() && !has_pp_send {
                return Err(Fault::Unbound {
                    what: "no output, so a fire would compute nothing a reader can take"
                        .to_string(),
                });
            }
            let float = |out: &&poem_exec::feeds::ClassOutput| {
                out.decl.axis != poem_ir::InputAxis::Lane
                    && out.grid.is_none()
                    && matches!(out.decl.dtype, Dtype::Bf16 | Dtype::F32)
            };
            // The host reads back the readout rows most classes write, else the last row output.
            let out = class_outputs
                .iter()
                .filter(float)
                .filter(|out| out.decl.readout)
                .max_by_key(|out| out.classes.iter().count())
                .or_else(|| class_outputs.iter().rfind(float))
                .map(|out| out.values[0]);

            let (out_width, pixels, readouts) = {
                let ceiling = FireRows {
                    tokens: u64::from(boot.budget.max_tokens),
                    lanes: u64::from(boot.budget.max_lanes),
                    patches: u64::from(budgets.max_patches()),
                    images: u64::from(budgets.max_images()),
                    voxels: u64::from(budgets.max_voxels()),
                    clips: u64::from(budgets.max_clips()),
                    readouts: poem_compiler::arena::readouts_ceiling(&boot.budget),
                };
                let rect_of = |value: ValueId, name: &str| {
                    poem_exec::store::arena::rect(&compiled.arena, value, ceiling).ok_or_else(
                        || Fault::Unbound {
                            what: format!(
                                "value {}, of output `{name}`, which the carve gave no rectangle",
                                value.0
                            ),
                        },
                    )
                };
                let mut readouts = Vec::new();
                let mut pixels = Vec::new();
                for output in &class_outputs {
                    let name = &output.decl.name;
                    // A capturing lane's row lies in a pair's score room, no
                    // arena slot: as wide as the load states it.
                    if let Some(grain) = crate::arena::grain(&compiled.arena, output.values[0]) {
                        readouts.push(ReadoutPlane {
                            values: output.values.clone(),
                            output: name.clone(),
                            seam: Kind::Lane,
                            classes: output.classes.clone(),
                            width: output.decl.width,
                            dtype: output.decl.dtype,
                            voxels: false,
                            captured: Some(grain),
                        });
                        continue;
                    }
                    let rect = rect_of(output.values[0], name)?;
                    if output.grid.is_some() {
                        if !matches!(rect.dtype, Dtype::Bf16 | Dtype::F32) {
                            return Err(Fault::Unbound {
                                what: format!(
                                    "output `{name}`, a voxel output with a grid of its own, landed \
                                     as {:?}, neither bf16 nor f32",
                                    rect.dtype
                                ),
                            });
                        }
                        pixels.push((
                            output.values[0],
                            name.clone(),
                            rect.width,
                            output.classes.clone(),
                            (u64::from(rect.rows) * u64::from(rect.width) * elem(rect.dtype))
                                .next_multiple_of(4),
                            rect.dtype,
                        ));
                        continue;
                    }
                    if !matches!(rect.dtype, Dtype::Bf16 | Dtype::F32 | Dtype::I32) {
                        return Err(Fault::Unbound {
                            what: format!(
                                "output `{name}` landed as {:?}, which this shell cannot read back",
                                rect.dtype
                            ),
                        });
                    }
                    readouts.push(ReadoutPlane {
                        values: output.values.clone(),
                        output: name.clone(),
                        seam: if output.decl.readout {
                            Kind::Readout
                        } else if output.decl.axis == poem_ir::InputAxis::Lane {
                            Kind::Lane
                        } else {
                            Kind::Rows
                        },
                        classes: output.classes.clone(),
                        width: rect.width,
                        dtype: rect.dtype,
                        voxels: output.decl.axis == poem_ir::InputAxis::Voxel,
                        captured: None,
                    });
                }
                let out_width = match out {
                    Some(out) => rect_of(out, "readout")?.width,
                    None => 0,
                };
                (out_width, pixels, readouts)
            };
            // Every reservation a rung's fires need in one binding: its span,
            // and each arm's readout seat, pixel plane and inputs store for
            // the fires cut to it. Those arms' reservations and the weights
            // come out of what the device leaves the pool.
            let pixel_bytes = pixel_seats(pixels.iter().map(|plane| plane.4)).1;
            let feeds = poem_exec::feeds::Feeds::of(&boot.trace, &compiled);
            // Each voxel input at the rows of the classes reading it.
            let voxel_rows = poem_exec::feeds::voxel_rows(&boot.trace, &compiled, &feeds);
            // A fire's voxel inputs are staged in its inputs store, which one
            // binding holds and 32-bit words address: a ceiling stated past
            // them is refused by name (one fitted to memory stops where the
            // store does).
            if !fitted_to_memory
                && let Some(refused) = crate::inputs::voxel_ceiling_refusal(
                    budgets.max_voxels(),
                    &voxel_rows,
                    device.max_buffer(),
                )
            {
                return Err(refused);
            }
            let reserved = |tokens: u32| {
                let cut = crate::arena::bounded_budget(&budgets.tokens, tokens);
                let seat = readout_seat(&readouts, &cut, budgets.max_voxels(), span.capture());
                // (a store past its 32-bit words lies in no binding: the
                // rung is refused with the rest past one)
                let store = lay_inputs(
                    &cut,
                    &compiled,
                    &feeds,
                    span.capture().is_some(),
                    voxel_seat,
                    &voxel_rows,
                )
                .map_or(u64::MAX, |laid| laid.bytes());
                (seat, store)
            };
            let spans: Vec<(u32, u64)> = span
                .rungs()
                .iter()
                .map(|rung| {
                    let (seat, store) = reserved(rung.tokens);
                    (
                        rung.tokens,
                        rung.bytes().max(seat).max(pixel_bytes).max(store),
                    )
                })
                .collect();
            // Each rung as the pool weighs it: the span's chunks, the room
            // the device leaves a load cut to it (what the weights and the
            // arms' readout seats, pixel planes and inputs stores leave), and
            // its widest reservation of one binding. A rung is feasible
            // whose every reservation lies in one binding and whose span and
            // one working set at the context lie in that room's pool, cut
            // into segments with the span whole in the last
            // (`store::pool::infeasible`).
            // The seats, pixel planes and stores lie in host memory: they
            // take of the device's room only where the device's memory is
            // the host's (`DeviceMemory::unified`), and on a card of its own
            // are held to one binding alone.
            let unified = device.memory().unified();
            let rooms: Vec<crate::store::pool::Rung> = span
                .act_chunks(chunk)
                .into_iter()
                .zip(&spans)
                .map(|((tokens, act), &(_, widest))| {
                    let (seat, store) = reserved(tokens);
                    // (a store that cannot be laid is `u64::MAX`)
                    let arms_bytes = if unified {
                        u64::from(arms)
                            .saturating_mul(seat.saturating_add(pixel_bytes).saturating_add(store))
                    } else {
                        0
                    };
                    crate::store::pool::Rung {
                        tokens,
                        act,
                        left: pool_left.saturating_sub(arms_bytes),
                        widest,
                    }
                })
                .collect();
            let why = |tokens: u32| {
                rooms
                    .iter()
                    .find(|rung| rung.tokens == tokens)
                    .and_then(|rung| {
                        crate::store::pool::infeasible(
                            rung,
                            kv_budget,
                            chunk,
                            least_chunks,
                            binding,
                            segs,
                        )
                    })
            };
            if !said {
                said = true;
                let cannot: Vec<(u32, &str)> = rooms
                    .iter()
                    .filter_map(|rung| why(rung.tokens).map(|why| (rung.tokens, why)))
                    .collect();
                if !cannot.is_empty() {
                    tracing::info!(
                        rungs = ?cannot,
                        binding_mib = binding >> 20,
                        binding_source = B::MAX_BUFFER_SOURCE,
                        room_mib = pool_left >> 20,
                        working_set_chunks = least_chunks,
                        chunk,
                        "rungs this device cannot lay"
                    );
                }
            }
            // A ceiling fitted to memory that no rung of it can lay: the
            // model compiled once at one voxel row (nothing feasible there:
            // refused at once), then at rows stepped toward the largest that
            // serve (the widest rung's, so no token rung is lost, or any
            // rung's where the widest is not feasible at one row;
            // `crate::inputs::VoxelSearch`). Only such a load is searched: a
            // fit with a feasible rung stays as it is.
            let none = rooms.iter().all(|rung| why(rung.tokens).is_some());
            if fitted_to_memory && let Some(seat) = voxel_seat {
                // First each class at the rows it states, at the same ceiling:
                // the class past the binding may be one that never reads them.
                if none
                    && !std::mem::replace(&mut voxel_pressed, true)
                    && let Some(ladder) = budgets.voxels.as_ref()
                {
                    let own = crate::inputs::own_rows(ladder, &voxel_classes, true);
                    if own != *ladder {
                        tracing::info!(
                            ceiling = own.max_voxels,
                            rows = ?own.class_rows,
                            "no rung lies in one binding at one voxel ceiling: each class is \
                             carved at the rows its program states"
                        );
                        budgets.voxels = Some(own);
                        voxel_seat = seat_of(budgets.voxels.as_ref());
                        continue;
                    }
                }
                let rows = u32::try_from(seat.rows).unwrap_or(u32::MAX);
                let widest_ok = rooms.last().is_some_and(|rung| why(rung.tokens).is_none());
                let at = crate::inputs::VoxelMeasure {
                    rows,
                    widest: rooms.last().map_or(u64::MAX, |rung| rung.widest),
                    least: rooms.first().map_or(u64::MAX, |rung| rung.widest),
                };
                if let Some(rows) = voxel_search.step(at, widest_ok, !none, binding) {
                    let fitted = voxel_fitted.get_or_insert_with(|| budgets.voxels.clone());
                    budgets.voxels = crate::inputs::voxel_try(fitted.as_ref(), rows)
                        .map(|at| crate::inputs::own_rows(&at, &voxel_classes, true));
                    voxel_seat = seat_of(budgets.voxels.as_ref());
                    continue;
                }
                if let Some((fitted, aim, served, compiles)) =
                    voxel_search.ended().filter(|_| !voxel_said)
                {
                    voxel_said = true;
                    if served == 0 {
                        let least = rooms.first().ok_or_else(|| {
                            Fault::Residency(format!(
                                "no voxel ceiling lays a fire on this device: fitted to memory \
                                 at {fitted} voxel rows, and still at {rows} row, its span has \
                                 no rung"
                            ))
                        })?;
                        return Err(Fault::Residency(no_voxel_ceiling(
                            (fitted, rows),
                            least,
                            why(least.tokens),
                            binding,
                            B::MAX_BUFFER_SOURCE,
                        )));
                    }
                    tracing::info!(
                        fitted,
                        rows = served,
                        aim = ?aim,
                        compiles,
                        binding_mib = binding >> 20,
                        "the voxel ceiling fitted to memory laid no rung within one binding; it \
                         stops within 1/32 of the largest that lays one"
                    );
                }
            }
            // No rung feasible: the load is refused, each rung named with
            // its span and why, and the least rung's pool in `sized`'s words.
            if none {
                let no = engine::load::NoRung {
                    refused: rooms
                        .iter()
                        .map(|rung| (rung.tokens, rung.widest, why(rung.tokens).unwrap_or("")))
                        .collect(),
                };
                let least = rooms.first().map(|rung| {
                    crate::store::pool::sized(
                        rung.left,
                        kv_budget,
                        chunk,
                        rung.act,
                        least_chunks,
                        binding,
                        segs,
                    )
                });
                return Err(Fault::Residency(match least {
                    Some(Err(short)) => format!(
                        "{no}; one reservation of this device binds no more than {} MiB ({}); \
                         the least rung's pool: {short}",
                        binding >> 20,
                        B::MAX_BUFFER_SOURCE
                    ),
                    _ => format!(
                        "{no}; one reservation of this device binds no more than {} MiB ({})",
                        binding >> 20,
                        B::MAX_BUFFER_SOURCE
                    ),
                }));
            }
            // The pick, once: the fire top (`engine::load::fire_top`), the
            // ruling over every feasible rung of the lattice a prompt of the
            // context holds, each weighed as its check fire. No fire runs
            // past it; a check's load lays on past it.
            if let (Some(counts), None) = (counts.as_ref(), chosen.as_ref()) {
                let launches = u32::try_from(compiled.template().len()).unwrap_or(u32::MAX);
                // The most any plane's tactic pads a fire of the rows to.
                let padded = |rows: u32| {
                    dense
                        .tactics_at(rows)
                        .into_iter()
                        .map(|tactic| {
                            crate::kernels_slang::linear::gemm::padded_rows(
                                B::TARGET,
                                tactic,
                                rows,
                                counts.width,
                            )
                        })
                        .max()
                        .unwrap_or(rows)
                };
                // Each rung's span, the live range's share it takes; its
                // other reservations bind it only through `why`.
                let span_bytes: Vec<(u32, u64)> = span
                    .rungs()
                    .iter()
                    .map(|rung| (rung.tokens, rung.bytes()))
                    .collect();
                let rungs = crate::top::rung_facts(
                    &span_bytes,
                    budgets.tokens.max_lanes,
                    &why,
                    launches,
                    &padded,
                );
                let (pick, estimate) = crate::top::choose(
                    &rungs,
                    live,
                    boot.context,
                    &device_profile,
                    row_tile.clone(),
                    device.name(),
                    counts,
                    binding,
                )?;
                let pick =
                    engine::load::holding_top(&rungs, pick, &boot.trace.facts).map_err(|why| {
                        Fault::Device {
                            call: "the fire top",
                            why,
                        }
                    })?;
                tracing::info!(
                    "{}; one reservation binds at most {} MiB ({})",
                    crate::top::line_of(
                        &pick,
                        pick.tokens,
                        pick.span_bytes,
                        live,
                        device_profile.tuned()
                    ),
                    binding >> 20,
                    B::MAX_BUFFER_SOURCE
                );
                let lays = match boot.check {
                    None => pick.tokens,
                    Some(CheckRungs::PastTop) => {
                        engine::load::check::laid_top(&rung_tokens, pick.tokens)
                    }
                    Some(CheckRungs::To(rows)) => rung_tokens
                        .iter()
                        .copied()
                        .find(|&tokens| tokens >= rows)
                        .or(rung_tokens.last().copied())
                        .unwrap_or(rows),
                };
                fire_estimate = Some(estimate.clone());
                chosen = Some(pick);
                laid = Some(lays);
                if boot.check.is_some() {
                    weighed = Some(engine::load::check::Weighed {
                        model: engine::load::model_class(&boot.trace).to_owned(),
                        rungs,
                        estimate,
                        live,
                        fire_top: pick.tokens,
                        laid: lays,
                    });
                }
            }
            // The fire bound is the widest feasible rung laid (the pick's, a
            // check's past it), else the widest feasible.
            let held: Vec<crate::store::pool::Rung> = rooms
                .iter()
                .copied()
                .filter(|rung| laid.is_none_or(|laid| rung.tokens <= laid))
                .collect();
            let widest = crate::store::pool::widest_rung(
                &held,
                kv_budget,
                chunk,
                least_chunks,
                binding,
                segs,
            );
            match widest {
                Some(widest) if widest < top => {
                    budgets.tokens = crate::arena::bounded_budget(&budgets.tokens, widest);
                    boot.budget = budgets.tokens.clone();
                }
                Some(_) => break (compiled, span, out, out_width, pixels, readouts),
                // A check's laid rungs, every one infeasible: the device
                // cannot lay what the check asks.
                None => {
                    return Err(Fault::Residency(format!(
                        "no rung to {} tokens, which this load's check lays, is feasible on this \
                         device",
                        laid.unwrap_or(top)
                    )));
                }
            }
        };
        // A ceiling fitted to memory that ends under a count a lane always
        // brings serves no request of that class: said here, not by the first
        // one. The load is refused where that leaves nothing to serve; a
        // program of a text side serves its text.
        if fitted_to_memory && let Some(past) = poem_exec::feeds::exact_past(&boot.trace, &compiled)
        {
            let why = format!(
                "the voxel ceiling fitted to memory holds {} voxel rows of input `{}` a fire, and \
                 the program reads exactly {} a lane: no request of it could ever fit on this \
                 device (one binding holds {} MiB; {} MiB are left past the weights)",
                past.holds,
                past.input,
                past.needs,
                binding >> 20,
                pool_left >> 20,
            );
            if !poem_exec::feeds::serves_text(&boot.trace, &compiled) {
                return Err(Fault::Residency(why));
            }
            tracing::warn!("{why}; the load serves its text alone");
        }
        // A chunk the binding bounded below the one asked lands at its own
        // rung's top: the dense kernel chosen again for it.
        if budgets.tokens.max_tokens.max(1) != asked_chunk {
            let (again, weighed_again) = choose_dense(budgets.tokens.max_tokens)?;
            dense = std::sync::Arc::new(again);
            weighed_dense = weighed_again;
        }
        // Said once, by the load that serves: its naming walk weighs the same.
        if !B::NAMES {
            for plane in dense.runs() {
                tracing::info!("dense matmul plane {plane}");
            }
            for w in &weighed_dense {
                tracing::info!("dense matmul {w}");
            }
        }
        // The widest rung a check's load laid: its top once bounded.
        if let Some(weighed) = weighed.as_mut() {
            weighed.laid = budgets.tokens.max_tokens;
        }
        // A load that skips measuring with no roofline stated, on a device
        // whose platform states a bound on one submission, has no cost to
        // hold a serving step to it by: a step past it loses the device. A
        // guard of correctness, not a profile: it times what the bound's
        // estimate reads at the widest rung it serves (`crate::rates::
        // for_bound`, single fires, milliseconds), said by name, kept in the
        // bound alone (no other choice reads it) and stored nowhere.
        #[allow(clippy::type_complexity)]
        let mut bound_prefixed: Option<Vec<(u32, Vec<(u32, f64)>)>> = None;
        let mut bound_timed = false;
        if unweighed
            && B::LANDS
            && let Some(bound) = B::submit_bound(boot.device)
        {
            let rows = budgets.tokens.max_tokens.max(1);
            let plane = counts_of_rates
                .gemm_shapes
                .iter()
                .filter(|s| !s.routed && s.planes > 0)
                .max_by_key(|s| u64::from(s.n) * u64::from(s.k))
                .map_or((counts_of_rates.width, counts_of_rates.width), |s| {
                    (s.n, s.k)
                });
            let at = crate::rates::ForBound {
                rows,
                keys: boot.context.max(rows),
                plane,
                wide: dense.at(rows, plane.0, plane.1),
                narrow: dense.at(1, plane.0, plane.1),
                width: counts_of_rates.width,
                head_dim: (counts_of_rates.attn_flops_per_row_key > 0)
                    .then_some(counts_of_rates.attn_head_dim),
                recurrent: counts_of_rates.state_elements_per_row > 0,
            };
            let started = crate::Instant::now();
            let times = B::time_for_bound(&device, &tuning, tier, bound, &at)?;
            // What a layer states stands; the timed fill the rest.
            let rates = device_profile.rates().over(times.rates(&at));
            let mut estimate = engine::load::estimate(counts_of_rates, &rates).map_err(|key| {
                Fault::Residency(format!(
                    "the platform states a bound of {} ms on one GPU submission and the times \
                     taken for it leave `[rates] {key}` unstated, so nothing holds a serving \
                     step to it",
                    bound.as_millis()
                ))
            })?;
            estimate.rates = estimate.rates.with_row_tile(row_tile.clone());
            tracing::info!(
                ms = started.elapsed().as_millis() as u64,
                rows,
                keys = at.keys,
                plane = ?at.plane,
                launch_ns = times.launch_ns,
                read_gbps = times.read_bytes_per_ns,
                matmul_tflops = times.matmul_flops_per_ns / 1e3,
                attention_tflops = times.attention_flops_per_ns.map(|t| t / 1e3),
                scan_gelems = times.scan_elements_per_ns,
                "submit bound: timed for the submit bound despite measure = false (the platform \
                 states {} ms on one GPU submission and no layer states the roofline): a launch \
                 chain, a one-row matmul over the {}x{} plane (the weight read, the per-row ops' \
                 bandwidth with it), the same at the {rows}-row widest rung, the attention of \
                 those rows against {} keys{}; single fires, each time holding its launch; kept \
                 in the bound alone, stored nowhere",
                bound.as_millis(),
                at.plane.0,
                at.plane.1,
                at.keys,
                if at.recurrent { ", the scan" } else { "" }
            );
            fire_estimate = Some(estimate);
            bound_prefixed = rates.attn_tflops_by_rows_keys;
            bound_timed = true;
        }
        // Where the platform states a bound on one submission, every serving
        // step is held to it by the estimate (`crate::submit`), which must
        // then be stated: refused by its key otherwise.
        let mut submit_bound = match B::submit_bound(boot.device) {
            None => None,
            // A naming load skipping measuring with no roofline stated fires
            // nothing, so it times nothing for the bound and holds nothing.
            Some(_) if unweighed && !B::LANDS => None,
            Some(bound) => {
                let Some(estimate) = fire_estimate else {
                    return Err(Fault::Residency(format!(
                        "the platform states a bound of {} ms on one GPU submission and device \
                         {}'s profile leaves `[rates]` {:?} unstated, so nothing holds a serving \
                         step to it; `pie-tune <backend> --rates` measures them",
                        bound.as_millis(),
                        device.name(),
                        device_profile.rates().missing(&crate::rates::KEYS)
                    )));
                };
                // The margin the rates step measured beside the rates, saved
                // with them: refused by its key where unstated.
                let worst = match device_profile.rates().submit_worst_ratio {
                    Some(worst) => Some(worst),
                    // Skipped: the estimate as it stands, at a ratio of 1;
                    // each served step's measured ratio raises it as it
                    // lands (`crate::submit::Measured`).
                    None if skipping => {
                        tracing::info!(
                            "skipped: `[rates] {}`, served by the estimate: a step is held at \
                             the ratio 1 of its estimate until a served step's measured ratio \
                             passes it",
                            profile::rates::SUBMIT_WORST_RATIO
                        );
                        Some(1.0)
                    }
                    None => None,
                };
                let Some(worst) = worst else {
                    return Err(Fault::Residency(format!(
                        "the platform states a bound of {} ms on one GPU submission and device \
                         {}'s profile leaves `[rates] {}` unstated, so nothing holds a serving \
                         step's estimate to it at a measured margin; `pie-tune <backend> --rates` \
                         measures it",
                        bound.as_millis(),
                        device.name(),
                        profile::rates::SUBMIT_WORST_RATIO
                    )));
                };
                // A prompt step's attention against a longer prefix,
                // measured with them: refused by its key where unstated.
                let prefixed = match device_profile
                    .rates()
                    .attn_tflops_by_rows_keys
                    .or(bound_prefixed)
                {
                    Some(prefixed) => Some(prefixed),
                    // Skipped: a prompt step's attention against a longer
                    // prefix is read off the square curve
                    // (`crate::submit::SubmitBound::raw_ns`).
                    None if skipping => {
                        tracing::info!(
                            "skipped: `[rates] {}`, served by the estimate: a prompt step's \
                             attention against a longer prefix is read off the square attention \
                             curve",
                            profile::rates::ATTN_BY_ROWS_KEYS
                        );
                        Some(Vec::new())
                    }
                    None => None,
                };
                let Some(prefixed) = prefixed else {
                    return Err(Fault::Residency(format!(
                        "the platform states a bound of {} ms on one GPU submission and device \
                         {}'s profile leaves `[rates] {}` unstated, so nothing estimates a prompt \
                         step's attention against a longer prefix; `pie-tune <backend> --rates` \
                         measures it",
                        bound.as_millis(),
                        device.name(),
                        profile::rates::ATTN_BY_ROWS_KEYS
                    )));
                };
                let held = crate::submit::SubmitBound {
                    prefixed: prefixed
                        .into_iter()
                        .map(|(rows, curve)| {
                            (
                                rows,
                                curve.into_iter().map(|(keys, t)| (keys, t * 1e3)).collect(),
                            )
                        })
                        .collect(),
                    bound_ns: bound.as_nanos() as f64,
                    worst: worst.max(1.0),
                    estimate,
                    launches: u32::try_from(compiled.template().len()).unwrap_or(u32::MAX),
                    layers: crate::submit::layers(&boot.trace),
                    fire_lanes: budgets.tokens.max_lanes,
                    rungs: span.rungs().iter().map(|rung| rung.tokens).collect(),
                    scale: 1.0,
                    measured: crate::submit::Measured::default(),
                    clock: None,
                };
                // Each serving fire's device time, read once it lands, moves
                // the scale its successors are read at
                // (`crate::submit::Measured`): where it is read from is
                // stated here, and a device it is read nowhere on is
                // refused by name. A load that runs nothing on a device
                // reads none.
                let timing = if B::LANDS {
                    Some(B::fire_timing(&device)?)
                } else {
                    None
                };
                // The GPU's clock table, where the platform states it: every
                // estimate is read at its floor (`crate::clock`), read once,
                // here. Where none is readable that is said, and the
                // measured ratios alone hold a step.
                let mut held = held;
                match crate::clock::ClockRange::read() {
                    Ok(range) => {
                        let now = match &range.cur {
                            Some((path, _)) => format!(
                                "each fire's measured ratio read back to full clock at the \
                                 clock {} states as it lands",
                                path.display()
                            ),
                            None => "no current-clock node is readable: each fire's measured \
                                     ratio is read as measured"
                                .to_string(),
                        };
                        tracing::info!(
                            "submit bound {} ms; GPU clock table {range} -> floor factor {:.2}; \
                             {now}",
                            bound.as_millis(),
                            range.floor_factor()
                        );
                        held.clock = Some(range);
                    }
                    Err(why) => tracing::info!(
                        "submit bound {} ms; {why}: no floor factor, each step held at the \
                         measured ratios alone",
                        bound.as_millis()
                    ),
                }
                tracing::info!(
                    bound_ms = bound.as_millis() as u64,
                    fire_timing = timing.map(|t| t.to_string()),
                    clock = held.clock.as_ref().map(ToString::to_string),
                    floor_factor = held.floor_factor(),
                    worst = held.worst,
                    worst_measured_this_load = device_profile.tuned().measured_this_load,
                    layers = held.layers,
                    rungs = ?held.rungs,
                    prefill_rows = ?held.prefill_rows(boot.context),
                    context = boot.context,
                    "submit bound: each serving step held to the platform's bound on one submission"
                );
                Some(held)
            }
        };

        // The probe a frame after an idle device re-times its clock by
        // (`crate::submit::Probe`), laid and fired once here, before the
        // load is ready: its pipeline built, its clock read. Its curve time
        // is the estimate's own matmul curve at its shape, plus a launch. A
        // load that runs nothing on a device (a naming load, which lands no
        // bytes: `GpuApi::LANDS`) submits nothing to re-time.
        let probe = match submit_bound.as_mut() {
            Some(held) if B::LANDS => {
                let (m, n, k) = crate::submit::PROBE;
                let rates = &held.estimate.rates;
                let mut clock =
                    crate::submit::Clock::new(rates.gemm_compute_ns(m, n, k) + rates.launch_ns);
                let probe = crate::submit::Probe::<B>::new(&device, tuning.gemm(tier, m))?;
                clock.probed(probe.fire(&device)?);
                held.probed(clock.ratio, held.clock_now());
                tracing::info!(
                    curve_us = clock.curve_ns / 1e3,
                    ratio = clock.ratio,
                    "submit bound: the probe re-times the device's clock after it idles"
                );
                Some((probe, clock))
            }
            _ => None,
        };

        crate::window::no_schedule_straddles_its_readers(&boot.trace, &compiled)?;

        let token_patches = poem_exec::feeds::token_patches(&boot.trace, &compiled.classes);
        let clip_reads = poem_exec::feeds::clip_reads(&boot.trace, &compiled.classes);

        let states_ends = (boot.trace.values.iter())
            .any(|decl| matches!(decl.def, poem_ir::Def::Input(RuntimeInput::PictureEnds)));
        let mut masked = poem_ir::ClassSet::default();
        let mut wide = poem_ir::ClassSet::default();
        for region in compiled.template() {
            let runs_wide = region.nodes.clone().any(|node| {
                matches!(
                    boot.trace.nodes.get(node as usize).map(|node| &node.op),
                    Some(poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                        causal: false,
                        ..
                    }))
                )
            });
            if runs_wide {
                for class in region.mask.iter() {
                    wide.insert(class);
                }
            }
            // The attentions that read the fire's masks, each row its own
            // entry: a decode or a prefill stating them, whole or over a
            // selection's blocks (`dispatch::attn`). A lane stating no mask
            // runs them too, reading every key its bounds give.
            let runs_masked = region.nodes.clone().any(|node| {
                matches!(
                    boot.trace.nodes.get(node as usize).map(|node| &node.op),
                    Some(poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                        mask: Some(_),
                        bias: None,
                        selected: None
                            | Some(poem_ir::Blocks {
                                per_head: false,
                                ..
                            }),
                        ..
                    }))
                )
            });
            if runs_masked {
                for class in region.mask.iter() {
                    masked.insert(class);
                }
            }
        }

        let carrying = {
            let mut steps = poem_ir::ClassSet::default();
            for region in compiled.template() {
                let runs_step = region.nodes.clone().any(|at| {
                    boot.trace.nodes.get(at as usize).is_some_and(|node| {
                        matches!(
                            node.op,
                            poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta { .. })
                        ) && poem_compiler::regime::is_step_arm(&boot.trace, node)
                    })
                });
                if runs_step {
                    for class in region.mask.iter() {
                        steps.insert(class);
                    }
                }
            }
            let uncarried = poem_exec::feeds::classes_running(&boot.trace, &compiled, |op| {
                matches!(
                    op,
                    poem_ir::Operation::Ssm(
                        poem_ir::Ssm::Kda { .. }
                            | poem_ir::Ssm::GatedDelta {
                                householder: 2..,
                                ..
                            }
                    ) | poem_ir::Operation::Gather(poem_ir::Gather::NgramIds { .. })
                )
            });
            let mut carrying = poem_ir::ClassSet::default();
            for class in steps.iter().filter(|&class| !uncarried.contains(class)) {
                carrying.insert(class);
            }
            carrying
        };

        let mut stateful = poem_ir::ClassSet::default();
        let classes = poem_exec::feeds::lane_classes(&boot.trace, &compiled, &[]).classes;
        for (class, _) in (classes.iter().enumerate()).filter(|(_, class)| class.reads_state) {
            stateful.insert(class);
        }

        let mut block_walks = poem_ir::ClassSet::default();
        for region in compiled.template() {
            use poem_ir::Sampling;
            let walks = region.nodes.clone().any(|node| {
                let op = boot.trace.nodes.get(node as usize).map(|n| &n.op);
                matches!(op, Some(Operation::Sampling(Sampling::SelectorWalk { .. })))
            });
            if walks {
                for class in region.mask.iter() {
                    block_walks.insert(class);
                }
            }
        }

        let mut corrected = poem_ir::ClassSet::default();
        for region in compiled.template() {
            let runs_correction = region.nodes.clone().any(|node| {
                use poem_ir::{BankKind, Def, Operands, RuntimeInput};
                let Some(op) = boot.trace.nodes.get(node as usize).map(|n| &n.op) else {
                    return false;
                };
                let mut ins = Vec::new();
                op.inputs(&mut ins);
                ins.iter().any(
                    |v| match boot.trace.values.get(v.0 as usize).map(|d| &d.def) {
                        Some(Def::Input(RuntimeInput::AdapterRoutes)) => true,
                        Some(Def::Bank(b)) => boot
                            .trace
                            .banks
                            .get(*b as usize)
                            .is_some_and(|bank| bank.kind == BankKind::Adapter),
                        _ => false,
                    },
                )
            });
            if runs_correction {
                for class in region.mask.iter() {
                    corrected.insert(class);
                }
            }
        }
        let device_cap = device
            .left()
            .saturating_sub(u64::from(least_chunks) * chunk)
            .saturating_sub(span.bytes());
        let mut weights = Weights::resident(
            &device,
            &handles,
            &boot.trace,
            boot.contract,
            boot.checkpoint,
            device_cap,
            boot.budget.max_tokens,
            &streamed,
        )?;

        weights.decode_absorbed(&device, &handles, &boot.trace)?;
        weights.relabel_conv_weights(&device, &handles, &boot.trace)?;

        handles.seal();

        // A page table a list the kv rows lie in: the kv list's first (the
        // All axis's), then each window list's (CONTRACT-BC 21).
        let page_tables = rows.tables.len();

        let arms = boot.runahead.frames().max(1);
        // Under a stated submit bound, each arm's timestamps, laid here
        // (`Serve::Stamps`): a timed step writes its arm's, so serving lays
        // none. A load that runs nothing on a device times nothing.
        let stamps = if let Some(held) = submit_bound.as_ref().filter(|_| B::LANDS) {
            (0..arms)
                .map(|_| B::lay_stamps(&device, held.layers.max(1)))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };

        let gathers_readout = boot
            .trace
            .values
            .iter()
            .any(|decl| matches!(&decl.def, poem_ir::Def::Input(RuntimeInput::ReadoutRows)));

        let states_marks = (boot.trace.values.iter())
            .any(|decl| matches!(decl.def, poem_ir::Def::Input(RuntimeInput::ImageMarks)));

        let patch_fold = patch_fold(&boot.trace);

        let drops_patch_rows = boot
            .trace
            .nodes
            .iter()
            .any(|node| matches!(node.op, Operation::Gather(Gather::ScatterLiveRows { .. })));
        let feeds = poem_exec::feeds::Feeds::of(&boot.trace, &compiled);
        if let Some(value) = feeds.unlanded.first() {
            return Err(Fault::Program {
                at: "serve::load",
                why: format!(
                    "value {} merges guest inputs under a guard this shell cannot select by",
                    value.0
                ),
            });
        }
        let laid = lay_inputs(
            &boot.budget,
            &compiled,
            &feeds,
            span.capture().is_some(),
            voxel_seat,
            &poem_exec::feeds::voxel_rows(&boot.trace, &compiled, &feeds),
        )?;
        let inputs = (0..arms)
            .map(|_| Inputs::reserve(&device, laid.clone()))
            .collect::<Result<Vec<_>>>()?;

        // A fire lays its capturing lanes' rows in a reading pair's score
        // room, which the pair's reads state (`Shell::score_room`): a class
        // writes a capturing row only under the switch such a read sets.
        for plane in readouts.iter().filter(|plane| plane.captured.is_some()) {
            for class in plane.classes.iter() {
                let switched = compiled.classes.classes.get(class).is_some_and(|class| {
                    class
                        .words
                        .iter()
                        .all(|&word| boot.trace.facts.holds(word, poem_ir::Builtin::Scores))
                });
                if !switched {
                    return Err(Fault::Program {
                        at: "Shell::load",
                        why: format!(
                            "class {class} writes the score rows of output `{}` in a word \
                             that does not hold the scores switch, so no read states the \
                             rows its lanes take",
                            plane.output
                        ),
                    });
                }
            }
        }
        let (pixel_at, pixel_bytes) = pixel_seats(pixels.iter().map(|plane| plane.4));
        let pixel_out = match pixels.is_empty() {
            false => (0..arms)
                .map(|_| B::Buffer::host(&device, pixel_bytes, crate::books::owners::READOUT))
                .collect::<Result<Vec<_>>>()?,
            true => Vec::new(),
        };

        // Sized for what a fire reads out (`readout_seat`); a fire reading
        // more grows its arm's.
        let readout_bytes = readout_seat(
            &readouts,
            &boot.budget,
            budgets.max_voxels(),
            span.capture(),
        );
        let readout = (0..arms)
            .map(|_| B::Buffer::host(&device, readout_bytes, crate::books::owners::READOUT))
            .collect::<Result<Vec<_>>>()?;
        // The recurrent planes, for the top rung's rows, and the work plane,
        // for the lanes one committed dispatch fills the device with (its
        // workgroups are lanes times the scan's heads): reservations of their
        // own beside the span ([`crate::rs::Reservation`]); a fire of more
        // lanes takes as many dispatches.
        let rs_held = match rs_layout.as_deref() {
            Some(layout) => {
                let top = span.rungs().last().map_or(1, |rung| rung.tokens);
                let fills = tuning
                    .sdpa_split_groups()
                    .div_ceil(layout.work_heads.max(1))
                    .clamp(1, top.min(boot.budget.max_lanes).max(1));
                Some(crate::rs::Reservation::lay(
                    &device,
                    layout,
                    top.saturating_mul(2),
                    fills,
                    device.max_buffer(),
                )?)
            }
            None => None,
        };
        // The snapshot table, where a prompt's lane lands its state as of
        // rows inside it: an entry a lane of a fire (its rows, then a
        // record a snapshot), for the most lanes a fire seats.
        let snaps = if rows.buffer.is_none() && crate::rs::snapshots(&boot.trace) > 0 {
            let lanes = span
                .rungs()
                .last()
                .map_or(1, |rung| rung.tokens)
                .min(boot.budget.max_lanes)
                .max(1);
            let entry =
                u64::from(crate::kernels_slang::ssm::RS_SNAPSHOTS) * (1 + u64::from(rows.pieces));
            let bytes = u64::from(lanes) * entry * 4;
            tracing::info!(
                lanes,
                pieces = rows.pieces,
                bytes,
                "the snapshot table: an entry of every lane a fire seats, laid at load"
            );
            Some(B::Buffer::host(
                &device,
                bytes,
                crate::books::owners::SNAPSHOTS,
            )?)
        } else {
            None
        };

        // Every reservation the load makes beside the pool is made before
        // the pool is sized, so the pool is sized past them: the weight row
        // and expert caches, and the backend's own state of the load (its
        // frame rings, where it keeps them).
        let row_caches = crate::store::rows::RowCaches::new(
            &device,
            &boot.trace,
            row_shapes,
            boot.budget.max_tokens,
            chunk,
            arms,
        )?;
        let expert_caches =
            crate::store::experts::ExpertCaches::new(&device, expert_shapes, chunk)?;
        let weights_stream = weights.streams() || weights.gathered().is_some();
        let (run_tables, run_table_bytes) = rs_layout.as_deref().map_or((0, 0), |layout| {
            crate::rs::run_tables(
                layout.in_of.len() + layout.out_of.len(),
                span.rungs().last().map_or(1, |rung| rung.tokens),
                boot.budget.max_lanes,
            )
        });
        let fires = FireBound {
            run_tables,
            run_table_bytes,
            dispatches: asks.dispatches + readouts.len() as u32,
            readout_rows: span.rungs().last().map_or(0, |rung| u64::from(rung.tokens))
                * readouts
                    .iter()
                    .map(|plane| plane.values.len() as u64)
                    .sum::<u64>(),
        };
        let shelf = B::shelf(
            &device,
            &pipelines,
            &readout,
            weights_stream,
            fires,
            GuestRoom {
                chunk_bytes: chunk,
                seats: readout.len() + pixel_out.len(),
                max_lanes: boot.budget.max_lanes,
                planes: u32::try_from(readouts.len() + pixels.len()).unwrap_or(u32::MAX),
                max_tokens: boot.budget.max_tokens,
                whole: crate::guest::ring::guest_whole(lane_planes(
                    &boot.trace,
                    pixels.iter().map(|plane| (plane.4, plane.5)),
                    budgets.max_voxels(),
                )),
            },
        )?;

        // The ledger's capacity is what the device has, measured once the
        // context, the weights and every load-time reservation beside the
        // pool are up; what the driver holds by then is its own entry.
        device.books().outside("driver", device.outside());
        device.books().settle(chunk, device.capacity());

        // The pool takes the bytes `[model] device_kv_budget` states, or all
        // the weights and the working set leave of the share, in whole
        // chunks; the kernels bind it in at most four segments, none past
        // the device's binding limit.
        // Every pipeline a fire asks for is built by now: what is left is
        // past what the driver took for them. The ledger holds each class in
        // whole chunks, so what is left is what it leaves: a pool of the
        // bytes the device leaves would hold up to a chunk a class past what
        // the device has.
        let left = device.left().min(device.books().ledger().room());
        if let Some(budget) = kv_budget
            && budget > left
        {
            return Err(Fault::Residency(
                engine::fit::Short::Budget { budget, room: left }.to_string(),
            ));
        }
        // The activation span takes the pool's top chunks beside what the
        // budget states for state.
        let act_chunks = span.act_chunks(chunk);
        let act = act_chunks.last().map_or(0, |&(_, chunks)| chunks);
        let crate::store::pool::Sized {
            room,
            total,
            segment_chunks,
            words,
        } = crate::store::pool::sized(
            left,
            kv_budget,
            chunk,
            act,
            least_chunks,
            device.max_buffer(),
            device.pool_segments(),
        )?;
        // No rung lends a chunk past the kernels' index to state.
        let unindexed = total.saturating_sub(words);
        // Rungs taking as many chunks are one: each class is stated once,
        // at its widest, so the runtime walks only where a rung lends (and
        // a span wholly past the index states a single rung, as no rungs).
        let mut act_chunks: Vec<(u32, u32)> = act_chunks
            .into_iter()
            .map(|(tokens, chunks)| (tokens, chunks.max(unindexed)))
            .collect();
        act_chunks.reverse();
        act_chunks.dedup_by_key(|&mut (_, chunks)| chunks);
        act_chunks.reverse();
        span.widen(&act_chunks, chunk);
        // The load lays each seat it is asked for a run of every shape: the
        // chunks its seat-addressed fires name (its own naming walk's lanes,
        // a direct caller's). Every seat's runs lie below the activation
        // span, so the widest such fire names no chunk past the state the
        // pool holds; a pool that cannot hold them refuses the load by name.
        let laid = |seats: u32| -> Result<crate::store::layout::Layout> {
            let layout = crate::store::layout::Layout::new(
                chunk,
                total,
                segment_chunks,
                page_size,
                [rows.list_bytes, rows.fixed_bytes],
                rows.pieces,
                seats,
                asked.pages_per_slot,
            )?
            // A load windowed in every kv row pages its lanes by a kv list of
            // no bytes beside the rings.
            .paged_beside_rings(poem_compiler::chunk::BesideRings::of(
                beside_rings,
                u64::from(seats) * u64::from(asked.pages_per_slot),
                total,
                seats.saturating_mul(asked.pages_per_slot),
            ))
            .with_rs(rs_bytes, rs_tokens, asked.pages_per_slot)?
            .with_guests(B::CHANNEL_CELLS)?;
            match rows.buffer {
                // No seat-addressed lane names a window-buffer slot (it folds
                // every row it brings): the shape keeps no seat run.
                Some(buffer) => layout.with_buffer(buffer.bytes, 0),
                None => Ok(layout),
            }
        };
        // A served load's own fires alone address seats, and nobody reads
        // their state: it lays the seats its state holds, and those past them
        // share. A pool of 8 GiB would else bound the context by three seats'.
        let state = total.saturating_sub(act_chunks.last().map_or(0, |&(_, c)| c));
        let mut layout = laid(boot.slots)?;
        if unplaced {
            for seats in (1..boot.slots).rev() {
                if layout.seats_within(state).is_ok() {
                    break;
                }
                layout = laid(seats)?.share_seats();
            }
        }
        layout.seats_within(state)?;
        let pages =
            u64::from(layout.list.map_or(0, |list| list.per_chunk)) * u64::from(total - unindexed);
        let slots = boot.slots;
        tracing::info!(
            chunk,
            total,
            segment_chunks,
            kv_budget,
            room,
            rungs = ?act_chunks,
            "the chunk pool is sized to its budget or what the weights and the working set leave; \
             a fire's activation takes its top chunks"
        );
        if device.pool_segments() == 1 {
            tracing::info!(
                pool_bytes = u64::from(total) * chunk,
                cap_bytes = device.max_buffer(),
                "the chunk pool is one segment, capped at one binding: {}, so the kernels take \
                 their one-segment forms",
                if cfg!(target_arch = "wasm32") {
                    "in the tab the pool is always one segment (its WebGPU refuses two bindings \
                     of a buffer that overlap)"
                } else {
                    "this device binds a shader stage too few storage buffers for four \
                     segments beside a kernel's own"
                }
            );
        }
        let paging = Paging {
            pages: pages.max(1),
            slots,
            ..asked
        };
        let host_chunks =
            host_kv_budget.map_or(0, |bytes| u32::try_from(bytes / chunk).unwrap_or(u32::MAX));
        let rs_at = rows.rs.clone();
        let mut pools = Pools::reserve(&device, rows, layout, paging, host_chunks, act_chunks)?;
        if B::RESIZES_POOL && !device.resizes_pool() {
            tracing::warn!(
                device = device.name(),
                "this device lays its pool whole: no storage-buffer update-after-bind, so a \
                 recording cannot be rebound as segments come and go; yield gives nothing back"
            );
            pools.lay_whole();
        }
        // The null chunk's segment and the span's stand from the load on;
        // a pool laid whole stands whole.
        let segments = pools.load_segments();
        pools.commit_segments(&device, segments)?;
        {
            let (buffer, end): (&B::Buffer, u64) =
                pools.span_place().ok_or_else(|| Fault::Unbound {
                    what: "the pool's last segment, which its first commit backs".to_string(),
                })?;
            span.place(buffer.clone(), end)?;
        }
        let rs_buffers =
            rs_at.map(|at| crate::rs::Buffers::in_pool(at.plane_at, at.tokens, pools.rs_stride()));

        let adapter_fact = adapter_fact(&compiled.classes, &corrected);
        let adapter_slots = crate::adapter::Slots::new(weights.adapter_seats());

        let mut shell = Shell {
            preseated: Vec::new(),
            tuning,
            device,
            tier,
            dense: std::sync::Arc::unwrap_or_clone(dense),
            dense_planes: dense_planes.clone(),
            dense_rates: device_profile.rates(),
            committed_settle: device_profile.tuned().committed_settle.clone(),
            settle_keyed: None,
            timed: if bound_timed {
                vec!["bound probe".to_string()]
            } else {
                Vec::new()
            },
            measuring: B::measuring(boot.device),
            settled: Vec::new(),
            to_store: None,
            behind: None,
            behind_probe: None,
            behind_stamps: Vec::new(),
            served_step_ns: None,
            built: B::compiled(&pipelines),
            built_owed: Vec::new(),
            recorded: 0,
            unkept: 0,
            eager_rows: None,
            eager_steps: std::collections::BTreeSet::new(),
            eager_classes: Vec::new(),
            steps: None,
            step: None,
            arming: false,
            walk_at: None,
            arm_filled: false,
            filled_in_fire: 0,
            laid_at_first_fire: 0,
            windows_unlaid: false,
            walked_for_window: 0,
            walked_for_window_named: false,
            window_walk: false,
            lay_ns: 0,
            laid_walk: 0,
            lay_walk_ns: 0,
            eager: 0,
            eager_next: false,
            armed: false,
            serving: false,
            unarmed_named: std::collections::BTreeSet::new(),
            drained: 0,
            walked: (0, 0),
            walk_only: false,
            #[cfg(not(target_arch = "wasm32"))]
            host_comm: None,
            #[cfg(not(target_arch = "wasm32"))]
            overlay_root: 0,
            unplaced,
            readout_tally: (0, 0),
            weighed,
            submit_bound,
            probe,
            probed: 0,
            split_next: false,
            split_layers: 1,
            estimate_next: None,
            timing: Vec::new(),
            spans: None,
            last_landed: None,
            last_picks: Vec::new(),
            stamps,
            pipelines,
            asks,
            handles,
            laid: poem_exec::fire::reach::Rows::of(&boot.trace, &compiled.classes),
            trace: boot.trace,
            compiled,
            budgets,
            weights,
            span,
            pools,
            row_caches,
            expert_caches,
            inputs,
            readout,
            out_width,
            arms: Arms::of(arms),
            airborne: Airborne::new(),
            inflight: VecDeque::new(),
            grafted: None,
            landed: BTreeMap::new(),
            kept_from: 0,
            shelf,
            patch_seat,
            patch_fold,
            drops_patch_rows,
            states_mrope,
            states_marks,
            token_patches,
            clip_reads,
            gathers_readout,
            page_tables,

            copies: false,
            masked,
            wide,
            states_ends,
            stateful,
            corrected,
            carrying,
            adapter_fact,
            adapters: adapter_slots,

            beam_appended: std::sync::Mutex::new(std::collections::HashMap::new()),
            held: vec![0; slots as usize],
            bound: 0,
            rs_layout,
            snaps,
            last_capture: None,
            rs_buffers,
            rs_held,
            out,
            readouts,
            block_walks,
            feeds,
            voxel_seat,
            voxel_inputs,
            pixels: pixels
                .into_iter()
                .zip(pixel_at)
                .map(
                    |((plane, output, width, classes, _, dtype), at)| PixelPlane {
                        plane,
                        output,
                        width,
                        dtype,
                        classes,
                        at,
                    },
                )
                .collect(),
            pixel_out,
        };
        // A held load seats its weights in the pool itself: they are read
        // from slots from the first fire on, and the runtime adopts where.
        if weights_held {
            // A chunk is left for the ledger, which holds each class whole.
            shell.spread_past_the_pool(
                left.saturating_sub((u64::from(total) + 1) * chunk),
                pinned_experts,
            )?;
            shell.preseat_weights()?;
        } else {
            for shape in shell.row_caches.shapes() {
                tracing::info!(
                    "table {} row-streamed: the load's weights are not held, so the runtime \
                     seats its blocks (floor {} of {}) and a miss is staged from the checkpoint",
                    shape.name,
                    shape.floor,
                    shape.blocks,
                );
            }
        }
        Ok(shell)
    }

    /// The dense matmul's kernel at each rung checked on the served step
    /// itself: a kernel timed alone at a plane (the shape step's curves, which
    /// only name the candidates) need not be the faster one in the step,
    /// among the other work around each matmul. Over each power of two of
    /// rows to the load's chunk (a recording backend's rungs; an eager one's
    /// row counts, taken by the same ranges), a fire of those rows (as many
    /// decode lanes where the load's lanes reach, else one lane's prompt of
    /// them) is fired under the choice as it stands and under each kernel
    /// the choice takes there or a vector kernel it takes anywhere, taken by
    /// every plane over the range. Rounds are interleaved, each fire on
    /// fresh seats and timed to its landing, walked so no option replays
    /// another's recording; an option replaces the choice over a range only
    /// where its median beats the choice's by more than their spreads.
    ///
    /// A load never weighs before ready. A stored or committed settle whose
    /// key matches is taken; where none does, the nearest one's picks serve
    /// ([`Shell::nearest_settles`]), else the curves'. Every range no
    /// matching settle decided is left to weigh behind serving
    /// ([`Shell::measure_behind`]): this load serves its picks as they stand,
    /// and each range weighed is stored for the next load of the key.
    pub fn settle_dense(&mut self) -> Result<()> {
        let lanes = self
            .budgets
            .tokens
            .max_lanes
            .min(u32::try_from(self.held.len()).unwrap_or(u32::MAX));
        if lanes == 0 {
            return Ok(());
        }
        self.settled.clear();
        self.behind = None;
        // The ranges a settle stored as decided under the same key (its
        // method, what it weighed, the code of the kernels its steps fire;
        // the device is the user's file's, `crate::stored`) are taken again
        // without firing; the rest are weighed behind serving.
        let (of, code) = self.settle_key(lanes)?;
        self.settle_keyed = Some((of, code));
        // The user's stored settle first, then a committed profile's: the
        // first whose key matches is taken, each other said and why.
        let why_not = |stored: &profile::curves::DenseSettled| {
            if stored.method != SETTLE_METHOD {
                Some(format!(
                    "its method is version {SETTLE_METHOD} now, {} when stored",
                    stored.method
                ))
            } else if stored.code != code {
                Some(format!(
                    "what its ranges were weighed against changed (the code of the kernels its \
                     steps fire, or the kernel the curves pick at a range: {:#010x} stored, \
                     {code:#010x} now); weighed again behind serving, its entry replaced",
                    stored.code
                ))
            } else {
                None
            }
        };
        let mut taken: Vec<(&str, profile::curves::DenseSettled)> = Vec::new();
        for (whence, settled) in [
            ("stored", self.dense_rates.dense_settled.clone()),
            ("committed", self.committed_settle.clone()),
        ] {
            // One entry a key (a model's planes, curves and rungs): this
            // load's is the one whose key matches, the others another
            // model's, kept beside it.
            let others = settled.len();
            let Some(settled) = settled.into_iter().find(|s| s.of == of) else {
                tracing::info!(
                    method = SETTLE_METHOD,
                    of = format_args!("{of:#010x}"),
                    code = format_args!("{code:#010x}"),
                    "dense settle: none {whence} under this key ({others} {whence} under others)"
                );
                continue;
            };
            match why_not(&settled) {
                None => {
                    tracing::info!(
                        method = SETTLE_METHOD,
                        of = format_args!("{of:#010x}"),
                        code = format_args!("{code:#010x}"),
                        "dense settle: {whence}, its key matches; its {} decided ranges taken",
                        settled.ranges.len()
                    );
                    taken.push((whence, settled));
                }
                Some(why) => tracing::info!(
                    method = SETTLE_METHOD,
                    of = format_args!("{of:#010x}"),
                    code = format_args!("{code:#010x}"),
                    "dense settle: the {whence} settle is not taken: {why}"
                ),
            }
        }
        let whence = taken.first().map_or("none", |(whence, _)| whence);
        // Range by range: the user's stored, then a committed profile's. Its
        // own alone are stored again (`Behind::rows`).
        let mut own: Vec<[u32; 6]> = Vec::new();
        let mut stored: Vec<[u32; 6]> = Vec::new();
        for (from, settled) in &taken {
            for &row in &settled.ranges {
                if stored
                    .iter()
                    .all(|have| (have[0], have[1]) != (row[0], row[1]))
                {
                    stored.push(row);
                    if *from == "stored" {
                        own.push(row);
                    }
                }
            }
        }
        for &row in &stored {
            if let Some(tactic) = row_tactic(row) {
                self.dense = self.dense.with_rows(row[0], row[1], tactic);
            }
        }
        let replaced = stored.iter().filter(|r| r[2] == ROW_REPLACED).count();
        // Skipped: nothing fires, now or behind serving; each range the
        // settle would weigh keeps the kernel the curves (or the profile
        // path) chose, said by name.
        if self.measuring == engine::rates::Measuring::Skip {
            tracing::info!(
                "skipped: the dense settle (`[engine] measure = false`){}, served by the estimate: \
                 each range it would weigh on the served step keeps the kernel the curves (or the \
                 profile path) chose; nothing stored",
                if stored.is_empty() {
                    String::new()
                } else {
                    format!(
                        " past the {} ranges the {whence} settle decided",
                        stored.len()
                    )
                }
            );
            self.say_served("settle skipped", replaced);
            return Ok(());
        }
        let decided: Vec<(u32, u32)> = stored.iter().map(|r| (r[0], r[1])).collect();
        let ranges = self.settle_ranges();
        for &(bottom, top) in ranges.iter().filter(|range| decided.contains(range)) {
            self.settled.push(Settled {
                bottom,
                top,
                estimates: Vec::new(),
                bound_ns: self.submit_bound.as_ref().map(|held| held.bound_ns),
                checked: false,
                replaced: false,
                kernel: None,
                decided: false,
            });
        }
        let left: std::collections::VecDeque<(u32, u32)> = ranges
            .into_iter()
            .filter(|range| !decided.contains(range))
            .collect();
        // The ranges no settle of this key decided: the nearest ones' picks
        // serve meanwhile, range by range, each where its kernel is built for
        // every plane of this load (a pick is served only by a kernel built
        // before ready).
        let mut served_by = if stored.is_empty() {
            "the curves' picks".to_string()
        } else {
            format!("the {whence} settle's picks")
        };
        let near = self.nearest_settles(of);
        if !left.is_empty() && !near.is_empty() {
            let layers: Vec<&[[u32; 6]]> = near
                .iter()
                .map(|(_, settled, _)| settled.ranges.as_slice())
                .collect();
            let picks = layered(&left, &layers, |tactic| self.tactic_built(tactic));
            for &((bottom, top), tactic, _) in &picks {
                self.dense = self.dense.with_rows(bottom, top, tactic);
            }
            let took = |at: usize| picks.iter().filter(|&&(_, _, from)| from == at).count();
            let from: Vec<String> = near
                .iter()
                .enumerate()
                .map(|(at, (whence, settled, how))| {
                    format!(
                        "the nearest {whence} settle's picks ({how}, of {:#010x}: {} of its \
                         ranges taken)",
                        settled.of,
                        took(at)
                    )
                })
                .collect();
            let own = if stored.is_empty() {
                String::new()
            } else {
                format!("{served_by}, then ")
            };
            served_by = format!("{own}{}, else the curves'", from.join(", then "));
        }
        if left.is_empty() {
            self.say_served(
                if stored.is_empty() {
                    "no range to weigh"
                } else {
                    "stored settle, nothing to weigh"
                },
                replaced,
            );
            return Ok(());
        }
        // A settle point fires a whole model step: on a load whose weights
        // stream, it would route experts and stage them from the host, so
        // it is never fired; the dense kernels stand as the curves weighed
        // them, each timed alone on its plane (`crate::rates::measure_shapes`).
        if self.weights_stream() {
            tracing::info!(
                pending = left.len(),
                "dense settle: not weighed (a settle point fires a whole model step, which on a \
                 load whose weights stream would stage experts from the host); this load serves \
                 {served_by}, the dense kernels as the curves weighed them alone"
            );
            self.say_served("settle not weighed: the weights stream", replaced);
            return Ok(());
        }
        tracing::info!(
            pending = left.len(),
            ranges = %left.iter().map(|(b, t)| format!("{b}-{t}")).collect::<Vec<_>>().join(", "),
            "dense settle: {} ranges left to weigh behind serving, fewest rows first (none \
             before ready); this load serves {served_by}, and what is weighed is stored for the \
             next load of this key",
            left.len()
        );
        self.say_unnamed(&left);
        self.behind = Some(Behind {
            lanes,
            of,
            code,
            rows: own,
            standing: self.dense.clone(),
            pending: left.len(),
            left,
            trial: None,
            stored: 0,
            discarded: [0; 4],
            slices: 0,
            longest: std::time::Duration::ZERO,
            decode_ns: None,
            last_range: None,
        });
        self.say_served("settle pending behind serving", replaced);
        Ok(())
    }

    /// The settles nearest this load's key `of`, nearest first: a stored
    /// settle of the same model (its method or code changed, or short of
    /// ranges), a committed one, then each of another key that shares a plane
    /// with this one, the most shared first ([`nearest`]). `(whence, settle,
    /// how near)` each; a range is served by the first that states it.
    fn nearest_settles(
        &self,
        of: u32,
    ) -> Vec<(&'static str, profile::curves::DenseSettled, String)> {
        let all: Vec<(&'static str, &profile::curves::DenseSettled)> = self
            .dense_rates
            .dense_settled
            .iter()
            .map(|s| ("stored", s))
            .chain(self.committed_settle.iter().map(|s| ("committed", s)))
            .collect();
        let mine: Vec<(u32, u32)> = self.dense_planes.iter().map(|&(n, k, ..)| (n, k)).collect();
        nearest(of, &mine, &all)
            .into_iter()
            .map(|(whence, settle, shared)| {
                let how = shared.map_or_else(
                    || "the same model's".to_string(),
                    |shared| format!("{shared} of this model's {} planes shared", mine.len()),
                );
                (whence, settle.clone(), how)
            })
            .collect()
    }

    /// The ranges a settle weighs: each power of two of rows to the load's
    /// chunk where a rung of the load lies, fewest rows first.
    fn settle_ranges(&self) -> Vec<(u32, u32)> {
        let chunk = self.budgets.tokens.max_tokens.max(1);
        let entries = self.dense.entries();
        let mut out = Vec::new();
        let (mut bottom, mut rows) = (1u32, 1u32);
        while bottom <= chunk {
            let top = rows.min(chunk);
            if entries.iter().any(|&at| (bottom..=top).contains(&at)) {
                out.push((bottom, top));
            } else {
                tracing::info!(
                    "dense matmul in the served step, {bottom}-{top} rows: unchecked (no rung of \
                     the load lies in these rows)"
                );
            }
            bottom = top + 1;
            rows = rows.saturating_mul(2);
        }
        out
    }

    /// Every kernel the settle weighs over `bottom..=top` on `standing`:
    /// each vector kernel and the path's tiles at the range (the one a load
    /// picked a whole step by before planes picked their own among them),
    /// and every kernel the choice takes there or a vector one it takes
    /// anywhere. Every kernel the plane supports is offered at every range:
    /// what a neighbouring range took removes none. Each is built at load.
    fn range_kernels(
        &self,
        standing: &crate::dense::Dense,
        bottom: u32,
        top: u32,
    ) -> Vec<crate::kernels_slang::linear::gemm::Tactic> {
        use crate::backend::Tactics as _;
        use crate::kernels_slang::linear::gemm::Tactic;
        let base = self.tuning.gemm(self.tier, top);
        let paths = crate::dense::tiled_kernels(B::TARGET, base);
        let weighed = crate::kernels_slang::linear::gemm::VECTOR_ROWS
            .iter()
            .map(|&vector| Tactic { vector, ..base })
            .chain(paths.iter().copied());
        let mut kernels: Vec<Tactic> = Vec::new();
        for t in (bottom..=top)
            .flat_map(|r| standing.tactics_at(r))
            .chain(standing.vector_kernels())
            .chain(weighed)
        {
            if !kernels.contains(&t) {
                kernels.push(t);
            }
        }
        kernels
    }

    /// Says each kernel the settle weighs behind serving at a tier the
    /// naming walk did not reach: it is not built at load, so weighing it
    /// would build it.
    fn say_unnamed(&self, left: &std::collections::VecDeque<(u32, u32)>) {
        use crate::backend::Tactics as _;
        let widest = self.span.rungs().iter().map(|rung| rung.tokens).max();
        let named = self.tuning.gemm_tactics(self.tier, widest.unwrap_or(1));
        for &(bottom, top) in left {
            for tactic in self.range_kernels(&self.dense, bottom, top) {
                if !named.iter().any(|t| t.tier == tactic.tier) {
                    tracing::warn!(
                        "dense settle: {bottom}-{top} rows weighs {} at {:?}, a tier no rung of \
                         this load names: it is not built at load",
                        crate::dense::name(&tactic),
                        tactic.tier
                    );
                }
            }
        }
    }

    /// The settle left behind serving ends here: its next point runs longer
    /// than one decode step, which behind serving never runs. What it
    /// decided stays stored; its other ranges serve the fallback picks
    /// until the export round or `pie-tune` weighs them.
    pub fn end_behind_settle(&mut self) {
        if let Some(behind) = self.behind.take() {
            tracing::info!(
                pending = behind.pending,
                stored = behind.stored,
                "dense settle behind serving: ends with {} of {} ranges weighed; the rest's points \
                 run longer than one decode step of this load, which behind serving never runs, \
                 and serve the fallback picks until the export round or `pie-tune` weighs them",
                behind.stored,
                behind.pending
            );
        }
    }

    /// Lays the reference the work behind serving reads the device's clock
    /// by, and the timestamps its fires are timed by, where a settle is
    /// left: at load, before ready (nothing is laid or compiled after).
    pub fn lay_behind_probe(&mut self) -> Result<()> {
        use crate::backend::Tactics as _;
        if self.behind_probe.is_none() && self.behind.is_some() {
            let reference = self.tuning.gemm(self.tier, crate::submit::PROBE.0);
            self.behind_probe = Some(crate::submit::Probe::<B>::new(&self.device, reference)?);
            if self.stamps.is_empty() {
                self.behind_stamps = (0..self.inputs.len())
                    .map(|_| B::lay_stamps(&self.device, 1))
                    .collect::<Result<Vec<_>>>()?;
            }
        }
        Ok(())
    }

    /// The reference laid for the work behind serving
    /// ([`Shell::lay_behind_probe`]).
    #[must_use]
    pub fn behind_probe(&self) -> Option<&crate::submit::Probe<B>> {
        self.behind_probe.as_ref()
    }

    /// One decode step of this load, ns: the settle's first point (at its
    /// fewest rows) where it ran, else the device time of the last served
    /// step read back (under a platform's bound, every step's is). `None`
    /// where neither is known yet.
    #[must_use]
    pub fn decode_step_ns(&self) -> Option<f64> {
        // The larger of the lane's served step and the settle's own 1-row
        // point (one decode step at one lane on this load: never longer
        // than what a lone request already costs).
        let own = self.behind.as_ref().and_then(|b| b.decode_ns);
        match (self.served_step_ns, own) {
            (Some(served), Some(own)) => Some(served.max(own)),
            (served, own) => served.or(own).or(self.last_landed.map(|ns| ns as f64)),
        }
    }

    /// One served step as the runtime saw it lately
    /// (`engine::BehindServing::step`): what no fire behind serving may
    /// outlast.
    pub fn set_served_step(&mut self, step: Option<std::time::Duration>) {
        self.served_step_ns = step.map(|s| s.as_nanos() as f64);
    }

    /// Whether `tactic` has an entry at every dense plane of this load: a
    /// pick the load may serve. One not built yet is built by the load's
    /// second bind walk, before ready (`Gpu::load`, `walk_binds`).
    fn tactic_built(&self, tactic: crate::kernels_slang::linear::gemm::Tactic) -> bool {
        self.dense_planes.iter().all(|&(n, k, ..)| {
            crate::kernels_slang::linear::gemm::entry(B::TARGET, tactic, n, k).is_ok()
        })
    }

    /// The dense matmul's tactic at each rung.
    #[must_use]
    pub fn dense_picks(&self) -> &crate::dense::Dense {
        &self.dense
    }

    /// Whether a dense settle is left to weigh behind serving
    /// ([`Shell::measure_behind`]).
    #[must_use]
    pub fn measures_behind(&self) -> bool {
        self.behind.is_some()
    }

    /// One slice of the dense settle left behind serving: one point of
    /// one option of the range being weighed, or a range opened. The caller
    /// runs it only where no serving fire waits. Its fire names the slots
    /// the runtime took for it (`seats`, one a lane, [`Shell::behind_need`])
    /// by ref, as a serving lane does; with no runtime (`None`), the
    /// engine's own seats. Nothing it does changes what this load serves,
    /// records or builds (every kernel weighed was built at load; a slice
    /// that built one stops the settle, said). Whether it fired: `false`
    /// where nothing is left, or (on the engine's seats) their segments
    /// are not backed now (backing them would drop the recorded bodies).
    pub fn measure_behind(
        &mut self,
        others: &dyn Fn() -> u64,
        arrived: &dyn Fn() -> bool,
        seats: Option<&[engine::BehindSeat]>,
    ) -> Result<bool> {
        let Some(mut behind) = self.behind.take() else {
            return Ok(false);
        };
        // On the engine's own seats (no runtime), only where their segments
        // are backed: backing them would drop the recorded bodies.
        if seats.is_none()
            && self.pools.has_state()
            && self.pools.seat_segments() > self.pools.chunk_facts().segments.committed
        {
            self.behind = Some(behind);
            return Ok(false);
        }
        let began = crate::Instant::now();
        // What serving counts of its fires is serving's alone.
        let counts = (
            self.recorded,
            self.unkept,
            self.walked,
            self.drained,
            self.probed,
        );
        let bound_before = B::bound(&self.pipelines);
        let built_before = B::compiled(&self.pipelines);
        let serving = self.dense.clone();
        let split = (self.split_next, self.split_layers);
        let walk_only = std::mem::replace(&mut self.walk_only, true);
        // Each fire timed by the arms' timestamps: the load's own where a
        // bound laid them, else those laid at load for the work behind
        // serving (nothing is laid after ready).
        let laid = self.stamps.is_empty();
        if laid {
            std::mem::swap(&mut self.stamps, &mut self.behind_stamps);
        }
        let slice = self.behind_slice(&mut behind, others, arrived, seats);
        if laid {
            std::mem::swap(&mut self.stamps, &mut self.behind_stamps);
        }
        self.spans = None;
        self.walk_only = walk_only;
        (self.split_next, self.split_layers) = split;
        self.dense = serving;
        (
            self.recorded,
            self.unkept,
            self.walked,
            self.drained,
            self.probed,
        ) = counts;
        self.bound += B::bound(&self.pipelines) - bound_before;
        behind.slices += 1;
        behind.longest = behind.longest.max(began.elapsed());
        let built = B::compiled(&self.pipelines).saturating_sub(built_before);
        debug_assert_eq!(built, 0, "a settle slice behind serving built pipelines");
        let more = match slice {
            Ok(more) => more,
            // A settle fire the shell refuses as a program's (a class
            // needing what no settle lane carries, a voxel clip say) is no
            // fault of the device: the settle stops, said; what it stored
            // stands.
            Err(why @ Fault::Program { .. }) => {
                tracing::warn!(
                    %why,
                    "dense settle behind serving: a fire refused; the ranges left keep this \
                     load's picks and are weighed again by the next load"
                );
                false
            }
            Err(why) => return Err(why),
        };
        if built > 0 {
            tracing::warn!(
                built,
                "dense settle behind serving: a slice built pipelines (every kernel it weighs \
                 should be built at load); the settle stops here"
            );
            return Ok(true);
        }
        if more {
            self.behind = Some(behind);
        } else {
            let [busy, overlap, clock, yielded] = behind.discarded;
            tracing::info!(
                pending = behind.pending,
                stored = behind.stored,
                busy,
                overlap,
                clock,
                yielded,
                slices = behind.slices,
                longest_ms = behind.longest.as_secs_f64() * 1e3,
                "dense settle behind serving done: {} of {} ranges stored for the next load \
                 (points fired again: {busy} busy, {overlap} overlapped, {clock} clock, {yielded} \
                 yielded); the longest \
                 slice, what an arrival waited behind at most, {:.1} ms",
                behind.stored,
                behind.pending,
                behind.longest.as_secs_f64() * 1e3
            );
        }
        Ok(true)
    }

    /// What the settle behind serving stands at, for a status line:
    /// `(ranges pending at the boot, stored since, points discarded)`;
    /// `None` where none is left.
    #[must_use]
    pub fn behind_status(&self) -> Option<(usize, usize, u64)> {
        self.behind
            .as_ref()
            .map(|b| (b.pending, b.stored, b.discarded.iter().sum()))
    }

    /// What the next slice behind serving fires on the pool: the trial's
    /// next point's lanes and rows (`engine::Engine::behind_need`); `None`
    /// where the next slice opens a range, or nothing is left.
    #[must_use]
    pub fn behind_need(&self) -> Option<engine::BehindNeed> {
        let behind = self.behind.as_ref()?;
        let trial = behind.trial.as_ref()?;
        // Its expected time: the longest fire its range has seen, else the
        // last range's scaled by the rows; longer than one decode step of
        // the load (the settle's first point, at its fewest rows) is long.
        let expected = trial.seen_ns.or_else(|| {
            behind
                .last_range
                .map(|(top, ns)| ns * f64::from(trial.top) / f64::from(top.max(1)))
        });
        // The settle's own 1-row point is the reference itself, never long.
        let long = trial.top > 1
            && matches!(
                (expected, self.decode_step_ns()),
                (Some(expected), Some(decode)) if expected > decode
            );
        Some(engine::BehindNeed {
            lanes: trial.fire_lanes,
            tokens: trial.per_lane,
            long,
        })
    }

    fn behind_slice(
        &mut self,
        behind: &mut Behind,
        others: &dyn Fn() -> u64,
        arrived: &dyn Fn() -> bool,
        seats: Option<&[engine::BehindSeat]>,
    ) -> Result<bool> {
        let Some(mut trial) = behind.trial.take() else {
            // No point past one row fires before one decode step of this
            // load is known: where the 1-row range needs no weighing (an
            // earlier load decided it), that step is timed alone.
            if behind.decode_ns.is_none() && behind.left.front().is_some_and(|&(_, top)| top > 1) {
                behind.trial = Some(self.reference_trial(&behind.standing));
                return Ok(true);
            }
            let Some((bottom, top)) = behind.left.pop_front() else {
                return Ok(false);
            };
            match self.open_trial(&behind.standing, bottom, top, behind.lanes)? {
                Opened::Steps(trial) => behind.trial = Some(trial),
                Opened::Kept(row) => {
                    if let Some(row) = row {
                        behind.rows.push(row);
                        behind.stored += 1;
                        self.to_store = Some(self.behind_entry(behind));
                    }
                }
            }
            return Ok(behind.trial.is_some() || !behind.left.is_empty());
        };
        if let Some((cause, why)) = self.trial_fire(&mut trial, others, arrived, seats)? {
            behind.discarded[cause as usize] += 1;
            tracing::debug!(
                bottom = trial.bottom,
                top = trial.top,
                discarded = ?behind.discarded,
                "dense settle behind serving: a point discarded ({why}); fired again later"
            );
        }
        if trial.reference
            && let Some(&ns) = trial.samples[0].last()
        {
            behind.decode_ns = Some(ns);
            behind.last_range = Some((1, ns));
            return Ok(!behind.left.is_empty());
        }
        if trial.round <= trial.limit {
            behind.trial = Some(trial);
            return Ok(true);
        }
        if let Some(seen) = trial.seen_ns {
            if trial.top == 1 {
                behind.decode_ns.get_or_insert(seen);
            }
            behind.last_range = Some((trial.top, seen));
        }
        let (row, taken) = self.close_trial(trial);
        if let Some(tactic) = taken {
            behind.standing = behind.standing.with_rows(row[0], row[1], tactic);
        }
        behind.rows.push(row);
        behind.stored += 1;
        self.to_store = Some(self.behind_entry(behind));
        let [busy, overlap, clock, yielded] = behind.discarded;
        tracing::info!(
            pending = behind.pending,
            stored = behind.stored,
            busy,
            overlap,
            clock,
            yielded,
            "dense settle behind serving: {} of {} ranges weighed and stored (points fired \
             again: {busy} the device busy as they started, {overlap} overlapped by another \
             lane, {clock} under a clock that moved, {yielded} yielded to an arrival)",
            behind.stored,
            behind.pending,
        );
        Ok(!behind.left.is_empty())
    }

    /// The settle entry for the profile as `behind` stands: the rows stored
    /// before and every range weighed since whose clock held.
    fn behind_entry(&self, behind: &Behind) -> profile::curves::DenseSettled {
        let mut planes: Vec<(u32, u32)> =
            self.dense_planes.iter().map(|&(n, k, ..)| (n, k)).collect();
        planes.sort_unstable();
        planes.dedup();
        profile::curves::DenseSettled {
            method: SETTLE_METHOD,
            of: behind.of,
            code: behind.code,
            ranges: behind.rows.clone(),
            planes,
        }
    }

    /// The options of range `bottom..=top` on `standing`, under a stated
    /// submit bound each only where serving submits its step whole and the
    /// option's step (the standing's estimate, lengthened by the option's
    /// matmul over the standing's by the curves) fits the bound too.
    fn open_trial(
        &mut self,
        standing: &crate::dense::Dense,
        bottom: u32,
        top: u32,
        lanes: u32,
    ) -> Result<Opened> {
        let candidates = self.range_kernels(standing, bottom, top);
        let mut options = vec![standing.clone()];
        let mut taking: Vec<Option<crate::kernels_slang::linear::gemm::Tactic>> = vec![None];
        for &t in &candidates {
            let option = standing.with_rows(bottom, top, t);
            if !options.contains(&option) {
                options.push(option);
                taking.push(Some(t));
            }
        }
        // As many decode lanes, else one lane's prompt.
        let (fire_lanes, per_lane) = if top <= lanes { (top, 1) } else { (1, top) };
        let bound_ns = self.submit_bound.as_ref().map(|held| held.bound_ns);
        let mut estimates: Vec<f64> = Vec::new();
        let offered = options.len();
        if self.submit_bound.is_some() && options.len() > 1 {
            self.retime(engine::FrameId(0))?;
            self.track();
        }
        let mut said = false;
        if let Some(held) = self.submit_bound.clone().filter(|_| options.len() > 1) {
            let step = crate::submit::StepRows {
                rows: fire_lanes * per_lane,
                lanes: fire_lanes,
                keys: per_lane,
                prompt: per_lane > 1,
            };
            match held.admit(step) {
                crate::submit::Admitted::Whole { ns } => {
                    let mut kept = Vec::new();
                    let mut kept_taking = Vec::new();
                    for (i, option) in options.into_iter().enumerate() {
                        let lengthened = if i == 0 {
                            Some(1.0)
                        } else {
                            crate::dense::slower_by(
                                B::TARGET,
                                &self.dense_rates,
                                &self.dense_planes,
                                standing,
                                &option,
                                top,
                            )
                        };
                        match lengthened.map(|by| ns * by.max(1.0)) {
                            Some(estimate) if estimate <= held.bound_ns => {
                                estimates.push(estimate);
                                kept.push(option);
                                kept_taking.push(taking[i]);
                            }
                            _ => {}
                        }
                    }
                    options = kept;
                    taking = kept_taking;
                }
                admitted => {
                    tracing::info!(
                        "dense matmul in the served step, {bottom}-{top} rows: from the curves, \
                         unchecked (served {} under the submit bound of {:.0} ms)",
                        if admitted.split() {
                            "split by layers"
                        } else {
                            "cut by rows"
                        },
                        held.bound_ns / 1e6
                    );
                    said = true;
                    options.truncate(1);
                }
            }
        }
        if options.len() <= 1 {
            if !said {
                tracing::info!(
                    "dense matmul in the served step, {bottom}-{top} rows: from the curves, \
                     unchecked ({})",
                    if offered > 1 {
                        "no other kernel's step fits the submit bound"
                    } else {
                        "no other kernel to weigh"
                    }
                );
            }
            self.settled.push(Settled {
                bottom,
                top,
                estimates: Vec::new(),
                bound_ns,
                checked: false,
                replaced: false,
                kernel: None,
                decided: false,
            });
            // A range no whole served step weighs keeps the curves' kernel,
            // stored so the next load does not open it again.
            return Ok(Opened::Kept(Some(kept_row(standing, bottom, top))));
        }
        Ok(Opened::Steps(Trial {
            bottom,
            top,
            samples: vec![Vec::new(); options.len()],
            options,
            taking,
            estimates,
            fire_lanes,
            per_lane,
            round: 0,
            limit: crate::rates::REPEATS,
            last_spread: f64::INFINITY,
            next: 0,
            clock: None,
            host_clock: false,
            built_before: B::compiled(&self.pipelines),
            idle_before: crate::backend::Context::idle(&self.device),
            seen_ns: None,
            reference: false,
        }))
    }

    /// One decode step of the load as it serves, timed once
    /// ([`Trial::reference`]).
    fn reference_trial(&self, standing: &crate::dense::Dense) -> Trial {
        Trial {
            bottom: 1,
            top: 1,
            samples: vec![Vec::new()],
            options: vec![standing.clone()],
            taking: vec![None],
            estimates: Vec::new(),
            fire_lanes: 1,
            per_lane: 1,
            round: 0,
            limit: crate::rates::REPEATS,
            last_spread: f64::INFINITY,
            next: 0,
            clock: None,
            host_clock: false,
            built_before: B::compiled(&self.pipelines),
            idle_before: crate::backend::Context::idle(&self.device),
            seen_ns: None,
            reference: true,
        }
    }

    /// One fire of `trial`'s next option, on fresh seats and timed to its
    /// landing (the first round warms each option, untimed); the round
    /// closes after its last option, rounds going on, as many again at
    /// most twice, while no option's times separate from every other's by
    /// their spreads and each further set still narrows the widest spread
    /// (`crate::dense::settle_pick`). A timed point is taken only where it
    /// had the device alone at a steady clock: the device idle as it
    /// starts, no other lane submitting while it runs (`others`, the
    /// runtime's count of every lane's submissions), and the device's
    /// clock, read warmed before it and again after, not moved either way
    /// by more than the reads' spread (`crate::rates::clock_moved`: a boost
    /// ending, a ramp, a sag). Else it is discarded and fired again in
    /// a later slice, so contention or a DVFS step is never stored as a
    /// kernel's figure: `Some(why)`.
    fn trial_fire(
        &mut self,
        trial: &mut Trial,
        others: &dyn Fn() -> u64,
        arrived: &dyn Fn() -> bool,
        seats: Option<&[engine::BehindSeat]>,
    ) -> Result<Option<(Discard, String)>> {
        let timed = trial.round > 0;
        if timed && !crate::backend::Context::idle(&self.device) {
            return Ok(Some((
                Discard::Busy,
                "the device had other work as it started".to_string(),
            )));
        }
        let decode = self.trace.facts.word(&poem_ir::Request::new(1, false));
        let word = if trial.per_lane == 1 {
            decode
        } else {
            self.trace
                .facts
                .word(&poem_ir::Request::new(trial.per_lane, false))
        };
        let tokens: Vec<u32> = (0..trial.per_lane)
            .map(|i| 100 + (i * 7919) % 5000)
            .collect();
        // Zeros for every guest input a class reads: a settle lane feeds no
        // channel, and a class reading one serves the same kernels whatever
        // the input holds.
        let zeros: Vec<(engine::fire::InputFeed, InputCell<B>)> = self
            .feeds
            .inputs
            .iter()
            .filter(|(seat, _)| !seat.voxel())
            .map(|(seat, _)| {
                let feed = engine::fire::InputFeed {
                    id: seat.id,
                    channel: engine::channel::ChannelId(0),
                };
                (feed, InputCell::Zeros)
            })
            .collect();
        // Each fire in one submission, as a step admitted whole goes out.
        self.split_next(None);
        self.dense = trial.options[trial.next].clone();
        let fire_lanes = trial.fire_lanes;
        // Behind a runtime, each lane names the slots it took for the
        // point by ref, as a serving lane does (a fresh record, its kv
        // pages); with no runtime, the engine's own seats, opened fresh.
        if let Some(seats) = seats
            && seats.len() < fire_lanes as usize
        {
            return Err(Fault::Device {
                call: "settle behind serving",
                why: format!(
                    "the runtime took {} lanes' slots for a point of {fire_lanes} lanes",
                    seats.len()
                ),
            });
        }
        let records: Vec<Option<&[u32]>> = (0..fire_lanes as usize)
            .map(|at| {
                seats.and_then(|seats| {
                    seats[at]
                        .record
                        .iter()
                        .find(|(shape, _)| *shape == crate::store::layout::FIXED)
                        .map(|(_, refs)| refs.as_slice())
                })
            })
            .collect();
        let fresh_seats = |shell: &mut Self| -> Result<()> {
            if seats.is_none() {
                for slot in 0..fire_lanes {
                    shell.open(slot)?;
                }
            }
            Ok(())
        };
        fresh_seats(self)?;
        let seated: Vec<Seated<'_, B>> = (0..fire_lanes)
            .map(|slot| {
                let lane = Seated {
                    hosts: false,
                    inputs: &zeros,
                    ..Seated::of(Lane {
                        slot,
                        word,
                        tokens: &tokens,
                    })
                };
                match seats {
                    Some(seats) => Seated {
                        refs: true,
                        pages: &seats[slot as usize].pages,
                        held: Some(0),
                        record: records[slot as usize],
                        rs_reset: engine::fire::RsReset::Fresh,
                        ..lane
                    },
                    None => lane,
                }
            })
            .collect();
        // A slice follows an idle gap, its clock fallen: the point's own
        // fire first, untimed (the clock raised by the load it times, not
        // by the small reference alone), then the reference read until the
        // clock settles ([`crate::rates::warmed`]).
        // Each fire of the slice reads whether a request arrived first: one
        // that did stops it, the point fired again on a later idle turn, so
        // an arrival waits at most the fire in flight.
        let yielded = || {
            Ok(Some((
                Discard::Yielded,
                "a request arrived; the slice gave the device back".to_string(),
            )))
        };
        let clock_before = if timed {
            if arrived() {
                return yielded();
            }
            self.drain()?;
            self.fire_seated(&seated)?;
            self.drain()?;
            fresh_seats(self)?;
            let Some(probe) = self.behind_probe.as_ref() else {
                return Err(Fault::Unbound {
                    what: "the clock's reference behind serving, laid at load".into(),
                });
            };
            match crate::rates::clock_warmed_on::<B>(&self.device, probe, arrived)? {
                Some(read) => Some(read),
                None => return yielded(),
            }
        } else {
            None
        };
        if arrived() {
            return yielded();
        }
        let submitted = others();
        self.drain()?;
        self.spans = Some(Vec::new());
        let began = crate::Instant::now();
        self.fire_seated(&seated)?;
        let host = began.elapsed().as_secs_f64() * 1e9;
        let spans = self.spans.take().unwrap_or_default();
        // The device's times, filled once its steps landed (a backend may
        // fill one a moment after it saw the landing).
        let read = crate::Instant::now();
        while spans.iter().any(|time| time.get().is_none())
            && read.elapsed() < std::time::Duration::from_secs(1)
        {
            self.reap()?;
            std::thread::yield_now();
        }
        let device: Option<u64> = (!spans.is_empty())
            .then(|| {
                spans
                    .iter()
                    .map(|time| time.get().flatten())
                    .sum::<Option<u64>>()
            })
            .flatten();
        // The seats as the runtime finds them: opened fresh.
        fresh_seats(self)?;
        if others() != submitted {
            return Ok(Some((
                Discard::Overlap,
                "another lane submitted while it ran".to_string(),
            )));
        }
        if let Some(before) = clock_before {
            let probe = self.behind_probe.as_ref().expect("read before the point");
            let Some(after) = crate::rates::read_clock_until::<B>(&self.device, probe, &|| false)?
            else {
                unreachable!("never stopped");
            };
            if let Some(ratio) = crate::rates::clock_moved(before, after) {
                return Ok(Some((
                    Discard::Clock,
                    format!(
                        "the device's clock moved under it: its reference {ratio:.2}x the time \
                         after it that it took before"
                    ),
                )));
            }
        }
        // The device's span of the fire's frames: a walk's host encode is
        // not the served step's, which replays its recording. The host's
        // clock only where the device times nothing.
        let ns = device.map_or_else(
            || {
                trial.host_clock = true;
                host
            },
            |ns| ns as f64,
        );
        // At the clock the GPU ran at the range's first fire, where the
        // platform reads it: a clock that fell between fires slows every
        // later one alike, not the option it fell on.
        let ns = match self.submit_bound.as_ref().and_then(|held| held.clock_now()) {
            Some(hz) => {
                let first = *trial.clock.get_or_insert(hz);
                ns * hz as f64 / first as f64
            }
            None => ns,
        };
        trial.seen_ns = Some(trial.seen_ns.map_or(ns, |seen| seen.max(ns)));
        if timed {
            trial.samples[trial.next].push(ns);
        }
        trial.next += 1;
        if trial.next == trial.options.len() {
            trial.next = 0;
            trial.round += 1;
            // Tied: rounds go on while each further set of them still
            // narrows the widest spread (the noise is averaging out),
            // stopping once one does not.
            if trial.round > trial.limit && crate::dense::settle_pick(&trial.samples).is_none() {
                let spread = trial
                    .samples
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| crate::rates::median_spread(s).1)
                    .fold(0.0, f64::max);
                if spread < trial.last_spread {
                    trial.last_spread = spread;
                    trial.limit += crate::rates::REPEATS;
                }
            }
        }
        Ok(None)
    }

    /// What `trial` decided: the option whose times, widened by their
    /// spread, lie under every other's widened by theirs replaces the
    /// choice; where none separates (a tie inside the spreads, after the
    /// further rounds) the choice stands, recorded as tied. Its stored row
    /// (an undecided range with the kernel as served), and the kernel it
    /// took where it replaced the standing one.
    fn close_trial(
        &mut self,
        trial: Trial,
    ) -> ([u32; 6], Option<crate::kernels_slang::linear::gemm::Tactic>) {
        let Trial {
            bottom,
            top,
            options,
            taking,
            estimates,
            samples,
            round,
            host_clock,
            built_before,
            idle_before,
            ..
        } = trial;
        let pick = crate::dense::settle_pick(&samples);
        let taken = pick.unwrap_or(0);
        let weighed: Vec<String> = options
            .iter()
            .zip(&samples)
            .map(|(o, s)| {
                let (ns, spread) = crate::rates::median_spread(s);
                format!(
                    "{} {:.1} µs ({:.0}%)",
                    o.runs_at(top).join(" / "),
                    ns / 1e3,
                    spread * 100.0
                )
            })
            .collect();
        tracing::info!(
            rounds = round.saturating_sub(1),
            built_during = B::compiled(&self.pipelines).saturating_sub(built_before),
            idle_at_start = idle_before,
            "dense matmul in the served step, {bottom}-{top} rows (weighed behind serving): {} \
             ({}; timed by the {})",
            match pick {
                None => "tied inside the spreads, kept",
                Some(0) => "kept",
                Some(_) => "replaced",
            },
            weighed.join(" vs "),
            if host_clock {
                "host's clock (the device stated no span)"
            } else {
                "device's spans"
            }
        );
        // Decided where the choice stands (no option ran apart from it, so
        // the options tie with it or lose), or where the kernel taken ran
        // apart from every other option too; undecided where it beat the
        // choice but ties another.
        let kernel = taking.get(taken).copied().flatten();
        self.settled.push(Settled {
            bottom,
            top,
            estimates,
            bound_ns: self.submit_bound.as_ref().map(|held| held.bound_ns),
            checked: true,
            replaced: taken != 0,
            kernel,
            decided: pick.is_some(),
        });
        let row = match kernel.filter(|_| taken != 0) {
            Some(t) => [
                bottom,
                top,
                ROW_REPLACED,
                t.vector,
                u32::from(t.wide),
                tier_number(t.tier),
            ],
            None => kept_row(&options[0], bottom, top),
        };
        (row, kernel)
    }
    /// The settle's key beside its method ([`SETTLE_METHOD`]): `of`, which
    /// model's settle it is (`crate::dense::settle_of`: its planes, the
    /// load's lanes and rows, the backend), one entry a model; and `code`,
    /// what its ranges were weighed against (`crate::dense::settle_code`:
    /// the code of every kernel the load's fires can ask for, and the
    /// kernel the curves picked at each range). Nothing of the build but its
    /// kernels keys it.
    fn settle_key(&self, lanes: u32) -> Result<(u32, u32)> {
        let of = crate::dense::settle_of(
            &self.dense_planes,
            lanes,
            self.budgets.tokens.max_tokens,
            B::TARGET,
        );
        let kernels: std::collections::BTreeSet<crate::naming::Kernel> =
            self.asks.kernels.iter().copied().collect();
        let all = crate::stored::code_of_all(B::TARGET, &kernels)?;
        let code = crate::dense::settle_code(all, &self.dense);
        tracing::debug!(
            of = format_args!("{of:#010x}"),
            code = format_args!("{code:#010x}"),
            kernels_code = format_args!("{all:#010x}"),
            kernels = ?kernels.iter().map(|k| k.key).collect::<Vec<_>>(),
            picks = %self.dense.canonical(),
            "dense settle: what its key reads"
        );
        Ok((of, code))
    }

    /// What the runtime's host cover depends on here
    /// (`engine::Engine::cover_fingerprint`), by the rule every stored
    /// measurement is keyed by (`crate::stored`): the device `on` names
    /// (vendor, device id, driver), the code of every kernel the load's
    /// fires can ask for, the guest emitter's and planner's versions, and
    /// the tuning its fires run by ([`cover_tuning`]). Nothing of the build
    /// but these: a version bump reuses the cover.
    pub fn cover_fingerprint(&self, on: &str) -> Result<String> {
        use crate::backend::Tactics as _;
        let kernels: std::collections::BTreeSet<crate::naming::Kernel> =
            self.asks.kernels.iter().copied().collect();
        let code = crate::stored::code_of_all(B::TARGET, &kernels)?;
        let decisions: Vec<(&str, &[profile::Rung])> = self
            .tuning
            .profile()
            .entries()
            .map(|(spec, rungs, _)| (spec.id, rungs))
            .collect();
        let tuning = cover_tuning(
            &format!("{decisions:?}"),
            &self.dense,
            self.tier,
            crate::backend::Context::cores(&self.device),
            crate::backend::Context::resident(&self.device),
        );
        Ok(format!(
            "{:?}|{on}|kernels {} {code:#010x}|emitter wgsl {} compiler {} plan {} lanes {}|tuning \
             {tuning:#010x}",
            B::TARGET,
            kernels.len(),
            eta_compiler::codegen::wgsl::WGSL_STEP_EMITTER_VERSION,
            eta_compiler::plan::COMPILER_VERSION,
            eta_compiler::plan::REGION_PLAN_VERSION,
            eta_compiler::plan::lane_table::LANE_TABLE_ABI_VERSION,
        ))
    }

    /// The kernel each plane serves at each row range now, said once the
    /// settle is done (`whence`: stored or settled this load, `replaced` of
    /// its ranges replaced).
    fn say_served(&self, whence: &str, replaced: usize) {
        for plane in self.dense.runs() {
            tracing::info!(
                "dense matmul served, plane {plane} ({whence}; {replaced} ranges replaced)"
            );
        }
    }

    /// The dense kernel each plane takes at `rows`, as the load serves it
    /// (after the settle, stored, committed or weighed now).
    #[must_use]
    pub fn dense_tactics_at(&self, rows: u32) -> Vec<crate::kernels_slang::linear::gemm::Tactic> {
        self.dense.tactics_at(rows)
    }

    /// The entry points the dense matmul fires at `rows` over each of the
    /// model's planes: what the load must have built before ready.
    pub fn dense_entries_at(&self, rows: u32) -> Result<Vec<&'static str>> {
        self.dense_planes
            .iter()
            .map(|&(n, k, ..)| {
                crate::kernels_slang::linear::gemm::entry(
                    B::TARGET,
                    self.dense.at(rows, n, k),
                    n,
                    k,
                )
                .map(|fire| fire.entrypoint)
                .map_err(|why| Fault::Device {
                    call: "dense entry",
                    why: why.to_string(),
                })
            })
            .collect()
    }

    /// What this load timed, each by name: its profile's (`rates`, the
    /// dense curves, `resident_workgroups`) and the shell's (the bound
    /// probe). Empty: it measured nothing.
    #[must_use]
    pub fn measured_at_load(&self) -> Vec<String> {
        use crate::backend::Tactics as _;
        let mut all = self.tuning.profile().tuned().timed.clone();
        all.extend(self.timed.iter().cloned());
        // The dense settle never weighs at load: what it leaves is weighed
        // behind serving ([`Shell::measure_behind`]).
        all
    }

    /// The key the dense settle looked its stored entries up by, `(of,
    /// code)`, once it ran.
    #[must_use]
    pub fn settle_keyed(&self) -> Option<(u32, u32)> {
        self.settle_keyed
    }

    /// Every kernel a fire of this load can ask for, by key, sorted: what
    /// the settle's code is keyed by.
    #[must_use]
    pub fn asked_kernels(&self) -> Vec<&'static str> {
        let mut keys: Vec<&'static str> = self.asks.kernels.iter().map(|k| k.key).collect();
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Every kernel whose pipeline is built, in the order built.
    #[must_use]
    pub fn built_kernels(&self) -> Vec<&'static str> {
        B::built_since(&self.pipelines, 0)
    }

    /// The stored settle's row of a range `bottom..=top` that replaced the
    /// curves' kernel with `tactic` (`profile::curves::DenseSettled::ranges`).
    #[must_use]
    pub fn settled_row(
        bottom: u32,
        top: u32,
        tactic: crate::kernels_slang::linear::gemm::Tactic,
    ) -> [u32; 6] {
        [
            bottom,
            top,
            1,
            tactic.vector,
            u32::from(tactic.wide),
            tier_number(tactic.tier),
        ]
    }

    /// The settle the load ran and the profile should keep, taken once.
    pub fn take_settled(&mut self) -> Option<profile::curves::DenseSettled> {
        self.to_store.take()
    }

    /// Whether the dense settle reads the device time of each step that
    /// lands ([`Shell::timed`]): a backend reads it then, a bound stated or
    /// not.
    #[must_use]
    pub fn spans_wanted(&self) -> bool {
        self.spans.is_some()
    }

    /// What the dense settle did at each range, in order.
    #[must_use]
    pub fn settled(&self) -> &[Settled] {
        &self.settled
    }

    /// The engine placed the load's programs: the shell fires from here.
    pub fn programs_placed(&mut self) {
        self.unplaced = false;
    }

    /// Opens seat `slot` for a direct fire: its record zeroed on the queue,
    /// nothing held.
    pub fn open(&mut self, slot: u32) -> Result<()> {
        if self.pools.has_state() {
            let seats = self.pools.seat_segments();
            self.commit_segments(seats)?;
            let units = self.pools.record(None, slot)?;
            let mut frame = self.device.frame()?;
            self.pools.clear(&mut frame, &units)?;
            self.grafted = Some(frame.commit_async(None)?);
        }
        let seats = self.held.len() as u64;
        let held = self.held.get_mut(slot as usize).ok_or(Fault::Ceiling {
            what: "slots",
            need: u64::from(slot) + 1,
            have: seats,
        })?;
        *held = 0;
        Ok(())
    }

    /// Copies token runs between kv pages (slot refs of the kv list).
    pub fn copy_kv(&mut self, moves: &[engine::transfer::KvRun]) -> Result<()> {
        if moves.is_empty() {
            return Ok(());
        }
        let mut frame = self.device.frame()?;
        self.pools.copy_kv(&mut frame, moves)?;
        self.grafted = Some(frame.commit_async(None)?);
        Ok(())
    }

    /// The disk tier: a slot file of `budget` bytes in disk chunks, any
    /// state shape's slots in any chunk, as [`Pools::disk_chunk_bytes`] and
    /// [`Pools::disk_division`] lay them; stated at load. Unstated
    /// `budget`: the disk chunks `seats` sequences' kv pages at `context`
    /// and their state take, within the free disk less the platform's
    /// reserve ([`engine::disk::derived_need`], [`engine::disk::room`]). One that cannot be seated is
    /// refused by name, stated or not. The disk chunks it holds.
    pub fn seat_disk_kv(
        &mut self,
        budget: Option<u64>,
        dir: Option<&Path>,
        seats: u32,
        context: u32,
    ) -> Result<u32> {
        // A stated 0 is no disk tier; unstated is derived below.
        let (Some(dir), false) = (dir, budget == Some(0)) else {
            return Ok(0);
        };
        let paging = self.pools.paging();
        let layout = *self.pools.layout();
        let chunk = self.pools.disk_chunk_bytes();
        let budget = budget.unwrap_or_else(|| {
            let pages =
                u64::from(seats) * u64::from(context).div_ceil(u64::from(paging.page_size.max(1)));
            let per_list = layout
                .list
                .map_or(1, |list| u64::from(list.per_chunk.max(1)));
            let state = (u64::from(seats) * self.state_slot_bytes()).div_ceil(chunk.max(1));
            // The guest state the device can hold live (the room a guest
            // program binds within): evicted, it has a home.
            let guest = self.pool_chunk_facts().guest_room_bytes();
            let room = engine::disk::room(dir);
            let need =
                engine::disk::derived_need(0, 0, pages.div_ceil(per_list) + state, chunk, guest);
            let bytes = need.min(room.for_us());
            // Its inputs, stated at load: what the field rules on.
            tracing::info!(
                bytes,
                need,
                seats,
                context,
                kv_pages = pages,
                page_chunks = pages.div_ceil(per_list),
                state_chunks = state,
                seat_state_bytes = self.state_slot_bytes(),
                guest_bytes = guest,
                chunk_bytes = chunk,
                for_us = room.for_us(),
                dir = %dir.display(),
                %room,
                "backend-gpu: the unstated disk tier"
            );
            bytes
        });
        self.pools.seat_disk(&self.device, dir, budget)?;
        let chunks = self.pools.disk_chunks();
        if chunks > 0 {
            let division = self
                .pools
                .disk_division()
                .iter()
                .map(|(id, per, bytes)| format!("shape {id}: {per} slots of {bytes} bytes"))
                .collect::<Vec<_>>()
                .join("; ");
            tracing::info!(
                budget,
                chunks,
                chunk_bytes = chunk,
                %division,
                "the disk tier's slot file: disk chunks of a pool chunk each, laid out \
                 as the device's, any state shape's slots in any chunk"
            );
        }
        Ok(chunks)
    }

    /// Copies whole fixed slots (slot refs) `(src, dst)`: a record written
    /// copy-on-write.
    pub fn copy_state(&mut self, moves: &[(u32, u32)]) -> Result<()> {
        if moves.is_empty() || !self.pools.has_state() {
            return Ok(());
        }
        let mut frame = self.device.frame()?;
        self.pools
            .copy_shape(&mut frame, crate::store::layout::FIXED, moves)?;
        self.grafted = Some(frame.commit_async(None)?);
        Ok(())
    }

    /// A fire's stated whole-slot copies (CONTRACT-BC 20), each shape's
    /// `[src, dst]` pairs, on the queue before the fire.
    pub fn copy_slot_pairs(
        &mut self,
        copies: &[(engine::chunk::ShapeId, Vec<[u32; 2]>)],
    ) -> Result<()> {
        if copies.iter().all(|(_, pairs)| pairs.is_empty()) {
            return Ok(());
        }
        let mut frame = self.device.frame()?;
        for (shape, pairs) in copies {
            let moves: Vec<(u32, u32)> = pairs.iter().map(|&[src, dst]| (src, dst)).collect();
            self.pools.copy_shape(&mut frame, *shape, &moves)?;
        }
        self.grafted = Some(frame.commit_async(None)?);
        Ok(())
    }

    /// See `Tiers::copy`: landed when this returns. A move off the
    /// device, which rides the queue past `copy_slots_landing`, is waited
    /// out here.
    pub fn copy_slots(&mut self, copy: &engine::chunk::SlotCopy) -> Result<()> {
        if !self.copy_slots_landing(copy, Some(Box::new(|| ())))? {
            self.drain_for_host()?;
        }
        Ok(())
    }

    /// See `Tiers::copy_landing`: whether the copy's sources may go
    /// back when this returns.
    /// - Within the device, and between the device and mapped host chunks:
    ///   in queue order, behind every frame submitted before, with no
    ///   drain. A move off the device answers `false`, and `landed` runs
    ///   once its frame's fence lands: its device slots, once back, may be
    ///   written by anything; without a `landed` it is refused before
    ///   anything is encoded. The rest answer
    ///   `true`: a later write reaching a device source is a fire, a copy or
    ///   a record's clear on the same queue, or a host write that first
    ///   settles the queue (`Frame::update`); one reaching a host source is
    ///   a move onto it on the queue, or a tier write, which drains.
    /// - A heap host tier and the slot file: every frame lands first and the
    ///   copy is waited out (or read on the host) in the call: `true`.
    pub fn copy_slots_landing(
        &mut self,
        copy: &engine::chunk::SlotCopy,
        landed: Option<Box<dyn FnOnce() + Send + 'static>>,
    ) -> Result<bool> {
        if copy.slots.is_empty() && copy.runs.is_empty() {
            return Ok(true);
        }
        let (src, dst) = (B::is_device(copy.src), B::is_device(copy.dst));
        let host = |domain| matches!(domain, engine::transfer::MemoryDomain::HostPinned);
        let queued = (src && dst)
            || (self.pools.host_mapped() && ((src && host(copy.dst)) || (host(copy.src) && dst)));
        let parks = src && !dst;
        let landed = match landed {
            Some(landed) => Some(landed),
            None if queued && parks => {
                return Err(Fault::Unbound {
                    what: "a copy on the device with no landing sink installed \
                           (Tiers::on_landed comes before any copy_landing)"
                        .to_string(),
                });
            }
            None => None,
        };
        if !queued {
            self.drain_for_host()?;
        }
        let mut frame = self.device.frame()?;
        self.pools.copy_slots(&self.device, &mut frame, copy)?;
        if !queued {
            frame.commit()?;
            return Ok(true);
        }
        match landed.filter(|_| parks) {
            Some(landed) => {
                // Told landed whether or not the submission faulted: the
                // fault reaches the next wait on it (`drain`).
                let on_done: crate::backend::OnDone = Box::new(move |_refused| landed());
                self.grafted = Some(frame.commit_async(Some(on_done))?);
                Ok(false)
            }
            None => {
                self.grafted = Some(frame.commit_async(None)?);
                Ok(true)
            }
        }
    }

    /// See `Tiers::settle`: every frame and copy in flight lands,
    /// a slot file read's copy onto the device too.
    pub fn settle_copies(&mut self) -> Result<()> {
        self.drain()?;
        self.pools.settle_spill()
    }

    /// See `Tiers::read`: every frame and copy lands first.
    pub fn read_tier_slots(
        &mut self,
        slots: &[(engine::chunk::ShapeId, Vec<u32>)],
    ) -> Result<Vec<u8>> {
        self.drain_for_host()?;
        self.pools.read_tier_slots(slots)
    }

    /// See `Tiers::write`: every frame and copy lands first.
    pub fn write_tier_slots(
        &mut self,
        slots: &[(engine::chunk::ShapeId, Vec<u32>)],
        bytes: &[u8],
    ) -> Result<()> {
        self.drain_for_host()?;
        self.pools.write_tier_slots(slots, bytes)
    }

    /// The pool as the runtime counts it.
    #[must_use]
    pub fn pool_chunk_facts(&self) -> engine::chunk::ChunkFacts {
        engine::chunk::ChunkFacts {
            weights: self
                .row_caches
                .facts()
                .into_iter()
                .chain(self.expert_caches.facts())
                .map(|shape| engine::chunk::WeightShape {
                    seated: self
                        .preseated
                        .iter()
                        .find(|(id, _)| *id == shape.id)
                        .map(|&(_, first)| first),
                    ..shape
                })
                .collect(),
            ..self.pools.chunk_facts()
        }
    }

    /// Where the pool cannot hold every weight, lays routed experts in the
    /// `beside` bytes of the device it does not reach, and behind the rest a
    /// copy the device reads, where the device has memory of its own and
    /// reads what the host maps ([`Self::spread_experts`]): at most `pinned`
    /// bytes, or half of what the host has free.
    fn spread_past_the_pool(&mut self, beside: u64, pinned: Option<u64>) -> Result<()> {
        if !B::LANDS || self.held_seats().fits {
            return Ok(());
        }
        let copies = if B::MAPS_HOST && self.device.memory() == engine::DeviceMemory::Own {
            // What the host has free for this process, its cgroup's limit
            // counted; past the pool's own tier, which fills as state is
            // set aside.
            let free = crate::host_memory::room_reader()().unwrap_or(0);
            let free = u64::try_from(free).unwrap_or(0);
            let most = pinned.unwrap_or(free / 2);
            most.min(free.saturating_sub(self.pools.host_tier_bytes()))
        } else {
            0
        };
        self.spread_experts(beside, copies)
    }

    /// Lays routed experts outside the pool, before any fire
    /// ([`crate::store::experts::ExpertCaches::spread`]).
    pub fn spread_experts(&mut self, device_room: u64, host_room: u64) -> Result<()> {
        let Some(host) = self
            .weights
            .host()
            .filter(|_| !self.expert_caches.is_empty())
        else {
            return Ok(());
        };
        let planes = self
            .weights
            .cached_planes(|at| self.expert_caches.streams(at));
        let from = crate::Instant::now();
        let [(device_layers, device_bytes), (host_layers, host_bytes)] =
            self.expert_caches.spread(
                &self.device,
                host,
                &planes,
                device_room,
                host_room,
                B::RECORDS,
            )?;
        self.expert_caches.restage(&self.pools)?;
        tracing::info!(
            device_layers,
            device_mib = device_bytes >> 20,
            host_layers,
            pinned_host_mib = host_bytes >> 20,
            ms = u64::try_from(from.elapsed().as_millis()).unwrap_or(u64::MAX),
            "the pool does not hold every routed expert: whole layers lie on the device beside \
             it; of the rest, an expert no slot holds is {}",
            if host_bytes > 0 {
                "read by the device in the pinned host copy"
            } else {
                "copied from the model's file as a fire asks ([engine.memory] pinned_experts)"
            }
        );
        Ok(())
    }

    /// Where the load would seat its weight shapes' atoms for life.
    fn held_seats(&self) -> HeldSeats {
        let shapes: Vec<engine::chunk::WeightShape> = (self.row_caches.facts().into_iter())
            .chain(self.expert_caches.facts())
            .collect();
        let layout = self.pools.layout();
        held_seats(
            &shapes,
            1 + layout.seat_chunks(),
            layout.total_chunks - self.pools.span_chunks(),
        )
    }

    /// Seats every atom of every weight shape in slots of the load's own
    /// choosing, each shape's in chunks of its own past the seats' runs,
    /// filled from the serving file's mapping (whose pages are then let
    /// go): a load told its weights are held reads them from the pool from
    /// the first fire on and keeps no host copy resident. Left to the
    /// runtime where the pool cannot hold them all.
    fn preseat_weights(&mut self) -> Result<()> {
        let shapes: Vec<engine::chunk::WeightShape> = self
            .row_caches
            .facts()
            .into_iter()
            .chain(self.expert_caches.facts())
            .collect();
        // Experts left to the pool beside those past it are lent its idle
        // chunks by the runtime, never seated for life.
        if shapes.is_empty() || shapes.iter().any(|shape| shape.reclaimable) {
            return Ok(());
        }
        let layout = *self.pools.layout();
        let room = layout.total_chunks - self.pools.span_chunks();
        let HeldSeats {
            seated,
            resident,
            end: first,
            fits,
        } = self.held_seats();
        // Where each token-id table went, and why: the budget decides.
        for shape in self.row_caches.shapes() {
            let bytes = u64::from(shape.blocks) * shape.slot_bytes;
            if fits {
                tracing::info!(
                    "table {} seated in the pool: {} blocks of {} rows, {bytes} bytes, filled \
                     from the checkpoint at load (the weight shapes take {first} chunks of the \
                     {room} the pool has past its activation span)",
                    shape.name,
                    shape.blocks,
                    shape.block_rows,
                );
            } else {
                tracing::info!(
                    "table {} row-streamed: the weight shapes take {first} chunks and the pool \
                     has {room} past its activation span, so the runtime seats its blocks \
                     (floor {} of {}) and a miss is staged from the checkpoint",
                    shape.name,
                    shape.floor,
                    shape.blocks,
                );
            }
        }
        if !fits {
            tracing::warn!(
                chunks = first,
                total = layout.total_chunks,
                "a held load's weights do not fit its pool: the runtime places them"
            );
            return Ok(());
        }
        let segment = layout.segment_chunks.max(1);
        self.commit_segments(first.div_ceil(segment))?;
        self.apply_residency(&engine::chunk::WeightResidency {
            staging: Vec::new(),
            resident,
            held: false,
        })?;
        self.preseated = seated;
        Ok(())
    }

    /// See `WeightCache::set_residency`: every slot newly named filled from
    /// the host before the next fire, every block's entry rewritten. The
    /// first after a load that seated its weights says how many atoms it
    /// names elsewhere (each filled again there).
    pub fn weight_residency(&mut self, residency: &engine::chunk::WeightResidency) -> Result<()> {
        if !self.preseated.is_empty() {
            let facts = self.pool_chunk_facts();
            let moved = residency
                .resident
                .iter()
                .filter(|r| {
                    facts
                        .weights
                        .iter()
                        .find(|shape| shape.id == r.atom.shape)
                        .and_then(|shape| shape.seated)
                        .is_none_or(|first| first + r.atom.atom != r.slot)
                })
                .count();
            if moved > 0 {
                tracing::warn!(
                    moved,
                    named = residency.resident.len(),
                    "the first weight residency names atoms other slots than the load seated \
                     them in (`WeightShape::seated`); each is filled again from the serving file"
                );
            }
            self.preseated.clear();
        }
        self.apply_residency(residency)
    }

    /// Takes `residency` as the whole set.
    fn apply_residency(&mut self, residency: &engine::chunk::WeightResidency) -> Result<()> {
        self.drain()?;
        if self.row_caches.is_empty() && self.expert_caches.is_empty() {
            return Ok(());
        }
        let host = self.weights.host().ok_or_else(|| Fault::Unbound {
            what: "the host copy of the weight cache's tables and banks".to_string(),
        })?;
        let stated: Vec<engine::chunk::ShapeId> = self
            .row_caches
            .facts()
            .iter()
            .chain(&self.expert_caches.facts())
            .map(|shape| shape.id)
            .collect();
        if let Some(stray) = residency
            .resident
            .iter()
            .find(|r| !stated.contains(&r.atom.shape))
        {
            return Err(Fault::Unbound {
                what: format!(
                    "weight shape {}, which this load does not state",
                    stray.atom.shape
                ),
            });
        }
        let planes = self
            .weights
            .cached_planes(|at| self.row_caches.streams(at) || self.expert_caches.streams(at));
        let staged = self.expert_caches.staged_layers();
        let filled =
            self.row_caches
                .residency(&self.device, &self.pools, host, &planes, residency)?
                + self.expert_caches.residency(
                    &self.device,
                    &self.pools,
                    host,
                    &planes,
                    residency,
                )?;
        // The fills have landed: the pages they read are let go.
        if filled > 0 {
            host.map().release();
        }
        // Recordings stand across a residency: a slot moved is an entry
        // rewritten in a table they bind, not a binding. A row table's misses
        // are staged by the host before a fire of its token ids, in the arm's
        // stage; a routed expert's between a recording's segments, one cut a
        // layer with an expert in no slot, so a recording stands only while
        // those layers do (and the stage they bind with them).
        // Only the load's arm walk records: once armed, recordings dropped
        // are made again by none, so every fire from here runs eager, stated
        // here by name.
        if self.expert_caches.staged_layers() != staged {
            if self.armed && B::RECORDS {
                const WHY: &str = "a weight residency change staged a routed expert layer";
                tracing::warn!(
                    "{WHY}: every recording is dropped and every fire from here runs eager \
                     (counted eager)"
                );
                B::refuse_recording(&mut self.shelf, WHY);
            } else {
                B::forget(&mut self.shelf);
            }
        }
        Ok(())
    }

    /// See `WeightCache::uses`.
    pub fn weight_uses(&mut self) -> Result<engine::chunk::WeightUses> {
        self.drain()?;
        let (mut uses, mut held) = self.row_caches.uses()?;
        let (more, also) = self.expert_caches.uses()?;
        uses.extend(more);
        held.extend(also);
        Ok(engine::chunk::WeightUses { uses, held })
    }

    #[must_use]
    pub fn pool_layout(&self) -> crate::store::layout::Layout {
        *self.pools.layout()
    }

    /// Backs the pool's first `segments` segments; never on a fire's path.
    pub fn commit_segments(&mut self, segments: u32) -> Result<()> {
        if segments <= self.pools.chunk_facts().segments.committed {
            return Ok(());
        }
        // The frames kept to replay bind the segments by place: each is
        // rebound to the segment backed now ([`Serve::rebind`]).
        self.drain()?;
        self.handles.rewind();
        self.pools.commit_segments(&self.device, segments)?;
        B::rebind(self)
    }

    /// Gives back every segment at and past `segments`, once every frame
    /// that might read them has landed: the frames kept to replay are
    /// rebound to the segments' stand-ins before their buffers go.
    pub fn release_segments(&mut self, segments: u32) -> Result<()> {
        self.drain()?;
        self.handles.rewind();
        let gone = self.pools.release_segments(segments);
        let rebound = B::rebind(self);
        drop(gone);
        rebound
    }

    /// Each pool segment below the span's: its buffer where it is backed,
    /// beside its stand-in ([`Serve::rebind`]).
    #[must_use]
    pub fn placed_segments(&self) -> Vec<(Option<&B::Buffer>, &B::Buffer)> {
        self.pools.placed_segments()
    }

    /// Copies each evacuated chunk onto its new physical chunk, on the queue
    /// before the next fire, and takes the moves into the chunk table:
    /// [`Self::stage_evacuation`] and [`Self::commit_evacuation`] with
    /// nothing between, for a caller holding nothing in the pool.
    pub fn evacuate(&mut self, evacuation: &engine::chunk::Evacuation) -> Result<()> {
        match self.stage_evacuation(evacuation)? {
            Some(staged) => self.commit_evacuation(staged),
            None => Ok(()),
        }
    }

    /// The first half of an evacuation, nothing committed: each moved
    /// chunk's copy recorded in a frame not yet submitted, the moves taken
    /// into the chunk table, and the weight caches' entries resolved
    /// against it. The caller resolves what else the moves repoint against
    /// [`Self::pools`] as they now stand, then commits
    /// ([`Self::commit_evacuation`]) or takes it back
    /// ([`Self::abort_evacuation`]). Refused with nothing changed; `None`
    /// where nothing moves.
    pub fn stage_evacuation(
        &mut self,
        evacuation: &engine::chunk::Evacuation,
    ) -> Result<Option<StagedEvacuation<B>>> {
        if evacuation.moves.is_empty() {
            return Ok(None);
        }
        let mut frame = self.device.frame()?;
        let was = self.pools.evacuate(&mut frame, evacuation)?;
        let entries = self
            .row_caches
            .entries(&self.pools)
            .and_then(|rows| Ok((rows, self.expert_caches.entries(&self.pools)?)));
        match entries {
            Ok((rows, experts)) => Ok(Some(StagedEvacuation {
                frame,
                was,
                rows,
                experts,
            })),
            Err(refused) => {
                self.pools.restore_table(was);
                Err(refused)
            }
        }
    }

    /// Takes a staged evacuation back: the chunk table as it stood, its
    /// copies dropped unsubmitted.
    pub fn abort_evacuation(&mut self, staged: StagedEvacuation<B>) {
        self.pools.restore_table(staged.was);
    }

    /// Commits a staged evacuation: its copies go on the queue before the
    /// next fire, and the weight caches' entries in moved chunks are
    /// rewritten once every fire reading them has landed. Everything was
    /// resolved at the stage: a failure here is the device's fault.
    pub fn commit_evacuation(&mut self, staged: StagedEvacuation<B>) -> Result<()> {
        let StagedEvacuation {
            mut frame,
            rows,
            experts,
            ..
        } = staged;
        if !self.row_caches.is_empty() || !self.expert_caches.is_empty() {
            frame.commit()?;
            self.drain()?;
            self.row_caches.write_entries(&rows)?;
            self.expert_caches.write_entries(&experts)?;
            frame = self.device.frame()?;
        }
        self.grafted = Some(frame.commit_async(None)?);
        Ok(())
    }

    #[must_use]
    pub fn held(&self, slot: u32) -> u32 {
        self.held.get(slot as usize).copied().unwrap_or(0)
    }

    #[must_use]
    pub fn trace(&self) -> &Trace {
        &self.trace
    }

    /// The set's rs entries instance `instance`'s beam group's state holds
    /// (`beam::Group::appended`): none before its first fire.
    #[must_use]
    pub fn beam_appended(&self, instance: engine::InstanceId) -> (u32, Vec<u32>) {
        self.beam_appended
            .lock()
            .expect("beam appends lock poisoned")
            .get(&instance)
            .cloned()
            .unwrap_or((u32::MAX, Vec::new()))
    }

    /// Instance `instance`'s beam group's state is laid afresh (a bind) or
    /// gone: it holds none of its set's entries.
    pub fn beam_forget(&self, instance: engine::InstanceId) {
        self.beam_appended
            .lock()
            .expect("beam appends lock poisoned")
            .remove(&instance);
    }

    #[must_use]
    pub fn inputs(&self) -> Vec<poem_ir::InputDecl> {
        self.feeds.decls(&self.trace, &self.compiled)
    }

    #[must_use]
    pub fn classes(&self) -> poem_ir::LaneClasses {
        let outputs = poem_exec::feeds::class_outputs(
            &self.trace,
            &self.compiled,
            self.paging().context(),
            self.paging().page_size,
        )
        .unwrap_or_default();
        poem_exec::feeds::lane_classes(&self.trace, &self.compiled, &outputs)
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
    pub fn paging(&self) -> Paging {
        self.pools.paging()
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        self.device.name()
    }

    #[must_use]
    pub fn tuning(&self) -> &B::Tuning {
        &self.tuning
    }

    #[must_use]
    pub fn cores(&self) -> u32 {
        self.device.cores()
    }

    #[must_use]
    pub fn max_buffer(&self) -> u64 {
        self.device.max_buffer()
    }

    /// What the device has for this load, measured now.
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.device.capacity()
    }

    pub fn bind_thread(&self) -> Result<()> {
        self.device.bind_thread()
    }

    #[must_use]
    pub fn compiled(&self) -> u64 {
        B::compiled(&self.pipelines)
    }

    /// What the load named of its fires: the kernels its pipelines were
    /// built from, and the most dispatches one fire makes.
    #[must_use]
    pub fn named(&self) -> &Asks {
        &self.asks
    }

    /// The kernels whose pipelines were built since the last count. The
    /// load built every one its walks named, so each of these is one a
    /// fire asked for that no walk named: a bug, counted and named by
    /// whoever serves the shell.
    pub fn built_serving(&mut self) -> Vec<&'static str> {
        let now = B::compiled(&self.pipelines);
        let from = std::mem::replace(&mut self.built, now);
        let mut built = std::mem::take(&mut self.built_owed);
        if now != from {
            built.extend(B::built_since(&self.pipelines, from));
        }
        built
    }

    /// What a dispatch binds built since the last count
    /// ([`Serve::bound`]): after the load's own walk, each one a fire built.
    pub fn bound_serving(&mut self) -> u64 {
        let now = B::bound(&self.pipelines);
        now - std::mem::replace(&mut self.bound, now)
    }

    /// The decode buckets a recording backend keeps a body for: every count
    /// of lanes up to the widest row tile of the vector GEMM (the kernel
    /// table's last `VECTOR_ROWS`), whose bodies carry the live lanes as M
    /// and so pay no padding compute, then each rung past it up to the
    /// lane cap, where a decode pads to the narrowest that holds it (the
    /// matmul's cost steps there anyway). Ascending.
    #[must_use]
    pub fn decode_buckets(&self) -> Vec<usize> {
        let tile = *crate::kernels_slang::linear::gemm::VECTOR_ROWS
            .last()
            .expect("the vector GEMM states its row tiles") as usize;
        let cap = (self.budgets.tokens.max_lanes.max(1) as usize).max(1);
        let mut buckets: Vec<usize> = (1..=tile.min(cap)).collect();
        buckets.extend(
            (self.span.rungs().iter())
                .map(|rung| rung.tokens as usize)
                .filter(|&tokens| tokens > tile && tokens <= cap),
        );
        buckets.dedup();
        buckets
    }

    /// The lanes a decode of `lanes` one-row lanes pads to on a backend
    /// that keeps recordings: the narrowest decode bucket that holds them
    /// ([`Shell::decode_buckets`]), where that is wider. A padded decode is
    /// its bucket, so every decode of a bucket replays one body. `None`
    /// where it fires as it is: a count of lanes that is a bucket. A
    /// padding lane of a load with recurrent state holds no record (its slot
    /// entries -1), so its recurrent layers fold nothing.
    #[must_use]
    pub fn pad_bucket(&self, lanes: usize) -> Option<usize> {
        if !B::RECORDS || lanes == 0 {
            return None;
        }
        let bucket = self
            .decode_buckets()
            .into_iter()
            .find(|&bucket| bucket >= lanes)?;
        (bucket > lanes).then_some(bucket)
    }

    /// The steps walked to be kept since the last count: each is a shape a
    /// fire waited on, recorded at its first fire and replayed after.
    pub fn recorded_serving(&mut self) -> u64 {
        std::mem::take(&mut self.recorded)
    }

    /// The serving fires since the last count that walked for their fill
    /// ([`engine::live::Tally::FilledInFire`]).
    pub fn filled_serving(&mut self) -> u64 {
        std::mem::take(&mut self.filled_in_fire)
    }

    /// The serving fires since the last count that walked live as their
    /// windows lie where no body was recorded
    /// ([`engine::live::Tally::WalkedForWindow`]).
    pub fn walked_for_window_serving(&mut self) -> u64 {
        std::mem::take(&mut self.walked_for_window)
    }

    /// The serving fires since the last count whose fill a lay-only pass
    /// laid ([`engine::live::Tally::LaidAtFirstFire`]).
    pub fn laid_serving(&mut self) -> u64 {
        std::mem::take(&mut self.laid_at_first_fire)
    }

    /// A step walked to be kept made no recording: its commands were a held
    /// recording's, which it filled (the backend keeps what a fire changes
    /// apart from its commands).
    pub fn kept_none(&mut self) {
        self.recorded = self.recorded.saturating_sub(1);
    }

    /// The steps walked and not kept since the last count: each a fire
    /// served with no recording, which no later fire replays either.
    pub fn unkept_serving(&mut self) -> u64 {
        std::mem::take(&mut self.unkept)
    }

    /// Whether a fire of `rows` token rows is of a shape the load stated
    /// eager: one the arm walk left a composition of.
    #[must_use]
    pub fn eager_by_rows(&self, rows: u32) -> bool {
        if let (Some(steps), Some(step)) = (&self.steps, &self.step) {
            return (steps.shape_of(step)).is_some_and(|at| self.eager_steps.contains(&at));
        }
        self.eager_rows.is_some_and(|eager| rows >= eager)
    }

    /// Whether every fire binds a clip's handles, one that carries no clip
    /// too: where token rows read their cells off the token grid, it binds
    /// one clip of no rows.
    #[must_use]
    pub fn always_binds_clips(&self) -> bool {
        self.voxel_seat.is_some_and(|seat| seat.token_grid)
    }

    /// A fire of a kind the load stated eager (interim): a lane of an
    /// attachment class, a float lane.
    fn eager_kind(&self, prepared: &Prepared<'_, B>) -> bool {
        prepared.descriptor.classes.present_in_order().any(|class| {
            self.eager_classes
                .get(class as usize)
                .copied()
                .unwrap_or(false)
        }) || prepared.lanes.iter().any(|lane| lane.kv_less)
    }

    /// The stated step shapes the load runs eager, by index, ascending: a
    /// fire of one still replays where its composition was armed.
    #[must_use]
    pub fn eager_shapes(&self) -> Vec<u32> {
        let len = self.steps.as_ref().map_or(0, engine::StepShapes::len);
        (self.eager_steps.range(..len))
            .map(|&at| u32::try_from(at).unwrap_or(u32::MAX))
            .collect()
    }

    /// The fires since the last count that ran eager, as the load stated.
    pub fn eager_serving(&mut self) -> u64 {
        std::mem::take(&mut self.eager)
    }

    /// The submit-bound probes fired since the last count
    /// ([`engine::live::Tally::Probed`]): apart from every model fire.
    pub fn probed_serving(&mut self) -> u64 {
        std::mem::take(&mut self.probed)
    }

    /// The tier moves through the host since the last count that waited
    /// for frames in flight ([`engine::live::Tally::Drained`]).
    pub fn drained_serving(&mut self) -> u64 {
        std::mem::take(&mut self.drained)
    }

    /// [`Shell::drain`] before a tier move through the host, counted where
    /// a frame or a copy was still in flight.
    fn drain_for_host(&mut self) -> Result<()> {
        if !self.inflight.is_empty() || self.grafted.is_some() {
            self.drained += 1;
        }
        self.drain()
    }

    /// The most dispatches one walked fire's frame encoded, and the most
    /// launches one walked fire made of its regions, since the last count.
    /// The load named a fire's dispatches at most ([`Asks::dispatches`]),
    /// which the first holds within.
    pub fn walked_serving(&mut self) -> (u64, u32) {
        std::mem::take(&mut self.walked)
    }

    /// Walks every later fire eagerly, recording none and replaying none:
    /// what a check's dissection times node by node.
    pub fn walk_every_fire(&mut self) {
        self.walk_only = true;
    }

    /// Installs the host-bridged `comm` client table (TCP PP P2P / UDS+SHM TP).
    ///
    /// Recorded bodies remain enabled for boundary PP `Send`/`Recv` (`B::RECORDS`).
    /// If the trace contains mid-graph collectives (`AllReduce`/`AllGather`/
    /// `ReduceScatter`) routed over `HostBridge`, recorded replay cannot run them
    /// in-band so `walk_only` is enabled to prevent silent drops.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_host_comm(&mut self, host_comm: Option<std::sync::Arc<comm::HostBridge>>) {
        if let Some(hc) = host_comm.as_deref() {
            let needs_inband_walk = self.trace.nodes.iter().any(|n| match &n.op {
                poem_ir::Operation::Collective(
                    poem_ir::Collective::AllReduce { comm, .. }
                    | poem_ir::Collective::AllGather { comm, .. }
                    | poem_ir::Collective::ReduceScatter { comm, .. },
                ) => hc.has_channel(*comm),
                _ => false,
            });
            if needs_inband_walk {
                self.walk_only = true;
            }
        }
        self.host_comm = host_comm;
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_overlay_root(&mut self, root: u32) {
        self.overlay_root = root;
    }

    /// True if this shell has a host-bridged `comm` table and the trace emits
    /// any outgoing `Collective::Send` that must run after a replayed frame lands.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn has_host_comm_post(&self) -> bool {
        self.host_comm.is_some()
            && !self.arming
            && self.trace.nodes.iter().any(|n| {
                matches!(
                    n.op,
                    poem_ir::Operation::Collective(poem_ir::Collective::Send { .. })
                )
            })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn collect_host_p2p(&self, p: &Prepared<'_, B>, want_recv: bool) -> Result<Vec<HostP2pSlot>> {
        let op_name = if want_recv {
            "Collective::Recv"
        } else {
            "Collective::Send"
        };
        let live_rows: u32 = p
            .lanes
            .iter()
            .filter(|seated| !seated.pad)
            .map(|seated| u32::try_from(seated.lane.tokens.len()).unwrap_or(u32::MAX))
            .sum();
        let mut out = Vec::new();
        for (node_idx, node) in self.trace.nodes.iter().enumerate() {
            let (val_id, comm, tag) = match &node.op {
                poem_ir::Operation::Collective(poem_ir::Collective::Recv {
                    y, comm, tag, ..
                }) if want_recv => (*y, *comm, *tag),
                poem_ir::Operation::Collective(poem_ir::Collective::Send {
                    x, comm, tag, ..
                }) if !want_recv => (*x, *comm, *tag),
                _ => continue,
            };
            let is_capturing = matches!(
                self.trace.values.get(val_id.0 as usize).map(|d| &d.ty),
                Some(poem_ir::Ty::Tensor { shape, .. })
                    if shape.first() == Some(&poem_ir::Dim::Capturing)
            );
            if is_capturing && p.slots.1.rows() == 0 {
                continue;
            }
            let active = self
                .compiled
                .classes
                .node_mask
                .get(node_idx)
                .is_none_or(|mask| {
                    p.descriptor
                        .classes
                        .present_in_order()
                        .any(|c| mask.contains(c as usize))
                });
            if !active {
                continue;
            }
            let Some(slot) = p.slots.0.get(val_id.0 as usize).copied().flatten() else {
                return Err(Fault::Unbound {
                    what: format!("value {} for {op_name} has no arena slot", val_id.0),
                });
            };
            let elem_bytes =
                poem_compiler::arena::elem_bytes(slot.dtype).ok_or_else(|| Fault::Unbound {
                    what: format!("unsupported dtype {:?} for {op_name}", slot.dtype),
                })? as usize;
            let transfer_rows = if is_capturing {
                p.slots.1.rows()
            } else {
                live_rows
            };
            let nbytes = (transfer_rows as usize)
                .saturating_mul(slot.width as usize)
                .saturating_mul(elem_bytes);
            out.push(HostP2pSlot {
                comm,
                tag,
                buf: slot.buf,
                nbytes,
                width: slot.width,
                dtype: slot.dtype,
            });
        }
        Ok(out)
    }

    /// Executes incoming host-bridged `Collective::Recv` transfers into the
    /// fire's arena buffer bindings ahead of replaying a recorded body.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_host_comm_pre(&self, p: &Prepared<'_, B>) -> Result<()> {
        let Some(hc) = self.host_comm.as_deref() else {
            return Ok(());
        };
        if self.arming {
            return Ok(());
        }
        // If an OverlayFeedback channel is configured, synchronize the step's
        // token seat from the Eta-owning overlay root before the body executes.
        if let Some(ov) = hc.channel_of_kind(comm::CommGroupKind::OverlayFeedback) {
            let (store, tokens_off) = self.inputs[p.arm].token_seat();
            let live_rows: usize = p
                .lanes
                .iter()
                .filter(|seated| !seated.pad)
                .map(|seated| seated.lane.tokens.len())
                .sum();
            let nbytes = live_rows.saturating_mul(4);
            if nbytes > 0 {
                let mut raw = vec![0u8; nbytes];
                if ov.local_rank == self.overlay_root {
                    store.read(tokens_off, &mut raw)?;
                }
                hc.broadcast_bytes(ov.id, self.overlay_root, &mut raw)
                    .map_err(|e| Fault::Device {
                        call: "overlay.broadcast",
                        why: e.to_string(),
                    })?;
                if ov.local_rank != self.overlay_root {
                    store.write_shared(tokens_off, &raw)?;
                }
            }
        }
        for s in self.collect_host_p2p(p, true)? {
            let raw = hc.recv_bytes(s.comm, s.tag).map_err(|e| Fault::Device {
                call: "collective.recv",
                why: e.to_string(),
            })?;
            if raw.len() != s.nbytes {
                return Err(Fault::Device {
                    call: "collective.recv",
                    why: format!(
                        "P2P recv byte size mismatch on {:?}: expected {} (width={} {:?}), got {}",
                        s.comm,
                        s.nbytes,
                        s.width,
                        s.dtype,
                        raw.len()
                    ),
                });
            }
            let binding = self.handles.get(s.buf).ok_or_else(|| Fault::Unbound {
                what: format!("unbound tensor handle {} for Collective::Recv", s.buf),
            })?;
            binding.buffer().write_shared(binding.offset(), &raw)?;
        }
        Ok(())
    }

    /// Executes outgoing host-bridged `Collective::Send` transfers from the
    /// fire's arena buffer bindings after a replayed body has landed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_host_comm_post(&self, p: &Prepared<'_, B>) -> Result<()> {
        let Some(hc) = self.host_comm.as_deref() else {
            return Ok(());
        };
        if self.arming {
            return Ok(());
        }
        for s in self.collect_host_p2p(p, false)? {
            let binding = self.handles.get(s.buf).ok_or_else(|| Fault::Unbound {
                what: format!("unbound tensor handle {} for Collective::Send", s.buf),
            })?;
            let mut raw = vec![0u8; s.nbytes];
            binding.buffer().read(binding.offset(), &mut raw)?;
            hc.send_bytes(s.comm, s.tag, &raw)
                .map_err(|e| Fault::Device {
                    call: "collective.send",
                    why: e.to_string(),
                })?;
        }
        Ok(())
    }

    /// The rungs a check's load laid and the estimate it weighed them by
    /// ([`Boot::check`]); `None` where the profile leaves a `[rates]` key
    /// unstated.
    #[must_use]
    pub fn weighed(&self) -> Option<&engine::load::check::Weighed> {
        self.weighed.as_ref()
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

    /// Whether lanes of `class` capture: the class writes a score row.
    fn captures(&self, class: usize) -> bool {
        self.readouts
            .iter()
            .any(|plane| plane.captured.is_some() && plane.classes.contains(class))
    }

    /// The bytes of score rows a pair of a program reading `reads`
    /// (`(output, lane)` each) keeps as its state (`guest::state`): where a
    /// read of it switches score capture on, a key row and a page row of
    /// the load's context for every lane a fire carries at most, the room
    /// a fire lays all its capturing lanes' rows in; none where no read
    /// does. The switch is the runtime's rule: a read sets it where every
    /// class writing the output holds it in every word.
    #[must_use]
    pub fn score_room<'a>(&self, reads: impl IntoIterator<Item = (&'a str, u32)>) -> u64 {
        let Some(rows) = self.span.capture() else {
            return 0;
        };
        let classes = self.classes();
        let switches = |name: &str| {
            let mut writers = classes
                .classes
                .iter()
                .filter(|class| class.outputs.iter().any(|decl| decl.name == name))
                .peekable();
            writers.peek().is_some()
                && writers.all(|class| {
                    class
                        .words
                        .iter()
                        .all(|&word| self.trace.facts.holds(word, poem_ir::Builtin::Scores))
                })
        };
        if !reads.into_iter().any(|(name, _)| switches(name)) {
            return 0;
        }
        let lanes = self.budgets.tokens.max_lanes;
        rows.region(lanes, lanes).1
    }

    /// Whether a load's walk may name a fire of `lanes`: the rows its table
    /// of readouts holds within the readouts ceiling, as a fire's are
    /// counted (a lane of a row plane or a voxel plane, read where it lies,
    /// none; any other lane its last row).
    /// A fire past it is no fire a deployment asks for: the runtime holds a
    /// request's readouts to the ceiling it is told
    /// (`FireLimits::max_readouts`, `max_plane_readouts`).
    fn readouts_fit(&self, lanes: &[(usize, u32)]) -> bool {
        // (a lane whose plane is read where it lies, a row plane's or a
        // voxel plane's, none; any other lane a row at least)
        let read = lanes
            .iter()
            .filter(|&&(class, _)| {
                self.readout_for(class).is_none_or(|plane| {
                    let plane = &self.readouts[plane];
                    plane.seam != Kind::Rows && !plane.voxels
                })
            })
            .count() as u64;
        let ceiling = poem_compiler::arena::readouts_ceiling(&self.budgets.tokens);
        read <= ceiling
    }

    /// Its class's readout rows, else its last float row output, else the `out` output's.
    fn readout_for(&self, class: usize) -> Option<usize> {
        let mine = |want: Kind| {
            self.readouts.iter().rposition(|plane| {
                plane.seam == want && plane.hosts() && plane.classes.contains(class)
            })
        };
        mine(Kind::Readout)
            .or_else(|| mine(Kind::Rows))
            .or_else(|| {
                self.readouts
                    .iter()
                    .position(|plane| Some(plane.values[0]) == self.out)
            })
    }

    /// The bytes each arm's readout seat was laid at.
    #[must_use]
    pub fn readout_bytes(&self) -> u64 {
        self.readout.first().map_or(0, B::Buffer::bytes)
    }

    /// The rows one fire reads out at most: the runtime's per-fire ceiling.
    #[must_use]
    pub fn readouts_ceiling(&self) -> u64 {
        poem_compiler::arena::readouts_ceiling(&self.budgets.tokens)
    }

    /// The bytes the activation span takes: its widest rung's.
    #[must_use]
    pub fn span_bytes(&self) -> u64 {
        self.span.bytes()
    }

    pub fn out_width(&self) -> Result<u64> {
        Ok(u64::from(self.out_width))
    }

    #[must_use]
    pub fn frames_in_flight(&self) -> usize {
        self.arms.depth()
    }

    #[must_use]
    pub fn airborne_steps(&self) -> usize {
        self.inflight.len()
    }

    #[must_use]
    pub fn watermark(&self) -> Demand {
        self.pools.watermark()
    }

    #[must_use]
    pub fn weights_stream(&self) -> bool {
        self.weights.streams()
    }

    #[must_use]
    pub fn footprint(&self) -> (u64, u64, u64, u64) {
        (
            self.weights.bytes(),
            self.span.bytes(),
            self.pools.bytes(),
            self.inputs.iter().map(Inputs::bytes).sum::<u64>()
                + self.readout.iter().map(B::Buffer::bytes).sum::<u64>(),
        )
    }

    #[must_use]
    pub fn copies(&self) -> bool {
        self.copies
    }

    pub fn fire(&mut self, lanes: &[Lane<'_>]) -> Result<Vec<Vec<f32>>> {
        let seated: Vec<Seated<'_, B>> = lanes.iter().copied().map(Seated::of).collect();
        self.fire_seated(&seated)
    }

    /// What a fire reads out: its readout layout, and each source buffer's
    /// copy into the arm's seat, the regions and the most rows that copy
    /// moves (a row of each layer read from it for every readout the fire's
    /// rung holds). A host function of the fire's makeup: a recorded body's
    /// fill writes them as the walk would.
    #[allow(clippy::type_complexity)]
    pub fn readout_copies(
        &self,
        prepared: &Prepared<'_, B>,
    ) -> Result<(Vec<ReadSpan>, Vec<(B::Buffer, Vec<(u64, u64, u64)>, usize)>)> {
        // Each read plane's buffer (the span's, or a score room's) and every
        // layer's base in it: every plane the carve lays, read in this fire
        // or not.
        let mut bases: Vec<Option<(B::Buffer, Vec<u64>)>> = vec![None; self.readouts.len()];
        for (at, plane) in self.readouts.iter().enumerate() {
            let mut layers = Vec::with_capacity(plane.values.len());
            let mut buffer = None;
            for value in &plane.values {
                let Some(rect) = prepared.slots.0[value.0 as usize] else {
                    buffer = None;
                    break;
                };
                if rect.width != plane.width {
                    return Err(Fault::Ceiling {
                        what: "elements in one readout row",
                        need: u64::from(rect.width),
                        have: u64::from(plane.width),
                    });
                }
                let row = self.handles.get(rect.buf).ok_or_else(|| Fault::Unbound {
                    what: format!(
                        "handle {}, output `{}`'s, which this load minted no row for",
                        rect.buf, plane.output
                    ),
                })?;
                layers.push(row.offset());
                buffer.get_or_insert_with(|| row.buffer().clone());
            }
            bases[at] = buffer.map(|buffer| (buffer, layers));
        }

        // Every read lands in the arm's seat by one copy of all its regions
        // a source buffer: a pair of barriers each, not one a lane.
        let mut layout = prepared.readout_layout.clone();
        // Its regions, and the layers of the planes read from it. Every
        // plane's buffer takes its copy whether or not a lane reads it in
        // this fire, so a fire's commands are its shape's whatever its lanes
        // read (the regions are the copy's data).
        let mut regions: Vec<(B::Buffer, Vec<(u64, u64, u64)>, usize)> = Vec::new();
        for (from, layers) in bases.iter().flatten() {
            match (regions.iter_mut()).find(|(buffer, ..)| buffer.slab_id() == from.slab_id()) {
                Some((_, _, planes)) => *planes += layers.len(),
                None => regions.push((from.clone(), Vec::new(), layers.len())),
            }
        }
        for span in
            (layout.iter_mut()).filter(|span| span.rows > 0 && (span.seated || span.spanned))
        {
            let plane = &self.readouts[span.plane as usize];
            let (from, layers) =
                bases[span.plane as usize]
                    .as_ref()
                    .ok_or_else(|| Fault::Unbound {
                        what: format!("output `{}`, a read plane of no value", plane.output),
                    })?;
            let row_bytes = u64::from(plane.width) * elem(plane.dtype);
            let gathered = self.gathers_readout && plane.seam == Kind::Readout;
            let (first, direct) = (span.first, span.direct);
            // A direct span's rows run from `first` (as `span_copies` lays
            // them); a gathered plane's rows are the table's, in order.
            let source_row = |k: u32| {
                let cursor = u64::from(first + k);
                if gathered || direct {
                    cursor
                } else {
                    u64::try_from(prepared.readout_rows[cursor as usize]).unwrap_or(0)
                }
            };
            if span.spanned {
                // One run, one layer: its first row's byte in the span, the
                // buffer a reader of it is offered (`Shell::span_buffer`).
                if from.slab_id() != self.span.buffer()?.slab_id() {
                    return Err(Fault::Unbound {
                        what: format!(
                            "output `{}`, read on the device where it lies, and it lies \
                             outside the fire's span",
                            plane.output
                        ),
                    });
                }
                span.at = layers[0] + source_row(0) * row_bytes;
                continue;
            }
            let copies = worded(span, span_copies(span, layers, row_bytes, source_row))
                .into_iter()
                .map(|copy| (copy.from, copy.to, copy.bytes));
            if let Some((_, list, _)) =
                (regions.iter_mut()).find(|(buffer, ..)| buffer.slab_id() == from.slab_id())
            {
                list.extend(copies);
            }
        }
        // One copy of all its regions a source buffer, at most a row of each
        // layer read from it for every readout the fire's rung holds.
        let readouts = self
            .span
            .rungs()
            .get(prepared.rung)
            .map_or(0, |rung| rung.tokens as usize);
        Ok((
            layout,
            regions
                .into_iter()
                .map(|(from, list, layers)| (from, list, readouts * layers))
                .collect(),
        ))
    }

    pub fn fire_seated(&mut self, lanes: &[Seated<'_, B>]) -> Result<Vec<Vec<f32>>> {
        self.fire_folded(lanes, &[])
    }

    /// [`Shell::fire_seated`] where lanes fold by a count their programs
    /// make on the device (`FoldLen::Device`): `folds[i]` lane `i`'s, as the
    /// engine reads it at the fire.
    pub fn fire_folded(
        &mut self,
        lanes: &[Seated<'_, B>],
        folds: &[crate::store::frozen::DeviceFold],
    ) -> Result<Vec<Vec<f32>>> {
        use engine::frame::Shell as FrameShell;
        // A direct fire states no step composition of its own.
        self.step = None;
        // A served load fired before the engine placed its programs hangs
        // the device on what placing them sets up: refused, by name.
        if self.unplaced {
            return Err(Fault::Unbound {
                what: "the load's programs, which the engine places once the shell is raised \
                       (`Programs::load`): a served load fires nothing before"
                    .to_string(),
            });
        }
        // A direct fire's seat-addressed lanes read the seats' runs: back
        // their segments first, off the fire's path.
        if lanes.iter().any(|lane| !lane.refs) {
            let seats = self.pools.seat_segments();
            self.commit_segments(seats)?;
        }
        let prepared = FrameShell::prepare(
            self,
            StepView {
                lanes,
                attachments: &[],

                media: &[],
                clips: &[],
                folds,
                done: None,
                guests: None,
                beams: &[],
            },
            None,
        )?;
        let enqueued = FrameShell::enqueue(self, prepared)?;
        let landed = FrameShell::settle(self, enqueued)?;
        self.rows_of(&landed)
    }

    /// Fires `lanes` and reads back every output their programs read, the
    /// host's rows and those a reader on the device takes alike: each read's
    /// lane, output name and values (widened to f32), in the step's order.
    pub fn fire_outputs(
        &mut self,
        lanes: &[Seated<'_, B>],
    ) -> Result<Vec<(u32, String, Vec<f32>)>> {
        use engine::frame::Shell as FrameShell;
        if lanes.iter().any(|lane| !lane.refs) {
            let seats = self.pools.seat_segments();
            self.commit_segments(seats)?;
        }
        let prepared = FrameShell::prepare(
            self,
            StepView {
                lanes,
                attachments: &[],
                media: &[],
                clips: &[],
                folds: &[],
                done: None,
                guests: None,
                beams: &[],
            },
            None,
        )?;
        let (arm, layout) = (prepared.arm, prepared.readout_layout.clone());
        let enqueued = FrameShell::enqueue(self, prepared)?;
        let landed = FrameShell::settle(self, enqueued)?;
        self.harvest_through(landed.seq)?;
        let _ = self.landed.remove(&landed.seq);
        // Nothing fired since: the arm's seat holds this step's reads.
        let read: Vec<&ReadSpan> = (layout.iter())
            .filter(|span| span.rows > 0 && span.seated)
            .collect();
        let end = read
            .iter()
            .map(|span| span.at + span.bytes())
            .max()
            .unwrap_or(0);
        let mut raw = vec![0u8; usize::try_from(end).unwrap_or(usize::MAX)];
        self.readout[arm].read(0, &mut raw)?;
        Ok(read
            .into_iter()
            .map(|span| {
                let row = &raw[span.at as usize..(span.at + span.bytes()) as usize];
                let values = if span.dtype == Dtype::F32 {
                    row.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|w| f32::from_le_bytes(*w))
                        .collect()
                } else {
                    row.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|pair| bf16(u16::from_le_bytes([pair[0], pair[1]])))
                        .collect()
                };
                (span.lane, self.output_name(span.plane).to_string(), values)
            })
            .collect())
    }

    /// Fires `lanes` over their VAE `clips` and reads back the first pixel
    /// plane the fire wrote, as f32 (widened where it lands bf16): the fire's
    /// output voxel rows, each [`Shell::pixels_width`] wide, in clip order.
    /// Empty where it wrote none.
    pub fn fire_voxels(
        &mut self,
        lanes: &[Seated<'_, B>],
        clips: &[Clips<'_>],
    ) -> Result<Vec<f32>> {
        let planes = self.fire_planes(lanes, clips)?;
        Ok((planes.into_iter().next()).map_or_else(Vec::new, |plane| plane.values))
    }

    /// [`Shell::fire_voxels`], every pixel plane the fire wrote, each with
    /// its lanes' rows: a fire of several classes' lanes writes several.
    pub fn fire_planes(
        &mut self,
        lanes: &[Seated<'_, B>],
        clips: &[Clips<'_>],
    ) -> Result<Vec<PlaneRead>> {
        use engine::frame::Shell as FrameShell;
        let prepared = FrameShell::prepare(
            self,
            StepView {
                lanes,
                attachments: &[],
                media: &[],
                clips,
                folds: &[],
                done: None,
                guests: None,
                beams: &[],
            },
            None,
        )?;
        let enqueued = FrameShell::enqueue(self, prepared)?;
        let landed = FrameShell::settle(self, enqueued)?;
        let planes: Vec<_> = (self.inflight.iter())
            .find(|f| f.seq == landed.seq)
            .map(|flight| {
                (flight.pixels.iter())
                    .map(|wrote| {
                        let plane = &self.pixels[wrote.plane];
                        let lanes = (wrote.spans.iter())
                            .map(|&(at, count)| {
                                let first = at.saturating_sub(plane.at) / elem(plane.dtype);
                                first as usize..first as usize + count as usize
                            })
                            .collect();
                        (
                            plane.output.clone(),
                            self.pixel_out[flight.arm].clone(),
                            plane.at,
                            wrote.values,
                            plane.dtype,
                            lanes,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        self.harvest_through(landed.seq)?;
        // The pixel planes are this fire's answer: nobody asks for its rows.
        self.landed.remove(&landed.seq);
        (planes.into_iter())
            .map(|(output, seat, at, count, dtype, lanes)| {
                let mut raw = vec![0u8; count as usize * elem(dtype) as usize];
                seat.read(at, &mut raw)?;
                let values = if dtype == Dtype::F32 {
                    (raw.as_chunks::<4>().0.iter())
                        .map(|word| f32::from_le_bytes(*word))
                        .collect()
                } else {
                    (raw.as_chunks::<2>().0.iter())
                        .map(|pair| bf16(u16::from_le_bytes(*pair)))
                        .collect()
                };
                Ok(PlaneRead {
                    output,
                    values,
                    lanes,
                })
            })
            .collect()
    }

    #[must_use]
    pub fn kv_page_bytes(&self) -> u64 {
        self.pools.page_bytes()
    }

    /// Where `slots` lays each capturing lane's rows: the segment buffer
    /// of the score room they lie in, and each one's source lane and the
    /// bytes of that buffer its key row and page row start at.
    #[allow(clippy::type_complexity)]
    fn capture_rows(
        &self,
        composition: &Composition,
        slots: &SlotTable,
    ) -> Option<(B::Buffer, Vec<(u32, u64, Option<u64>)>)> {
        let rows = self.span.capture().filter(|_| slots.1.rows() > 0)?;
        let start = |grain: crate::arena::Grain| {
            slots.0.iter().enumerate().find_map(|(at, slot)| {
                let slot = (*slot)?;
                (crate::arena::grain(&self.compiled.arena, ValueId(at as u32)) == Some(grain))
                    .then(|| {
                        self.handles
                            .get(slot.buf)
                            .map(|row| (row.buffer().clone(), row.offset()))
                    })
                    .flatten()
            })
        };
        let (room, keys) = start(crate::arena::Grain::Keys)?;
        let pages = start(crate::arena::Grain::Pages).map(|(_, at)| at);
        let scored = &slots.1;
        let laid = composition
            .lanes()
            .iter()
            .enumerate()
            .filter_map(|(lane, row)| {
                let lane = u32::try_from(lane).unwrap_or(u32::MAX);
                let key = scored.row(lane)?;
                let page = scored
                    .page_row(lane)
                    .zip(pages)
                    .map(|(page, at)| at + u64::from(page) * rows.page_bytes());
                Some((row.source, keys + u64::from(key) * rows.key_bytes(), page))
            })
            .collect();
        Some((room, laid))
    }

    /// The last fire's capturing lanes' rows, read back where it laid them
    /// once every fire has landed: each one's source lane, key row and page
    /// row (empty where its program reads no pages). None where no lane of
    /// it captured; a later fire lays its own over them.
    #[allow(clippy::type_complexity)]
    pub fn score_rows(&mut self) -> Result<Vec<(u32, Vec<f32>, Vec<f32>)>> {
        self.drain()?;
        let (Some(rows), Some((buffer, laid))) = (self.span.capture(), &self.last_capture) else {
            return Ok(Vec::new());
        };
        let read = |at: u64, bytes: u64| -> Result<Vec<f32>> {
            let mut raw = vec![0u8; usize::try_from(bytes).unwrap_or(usize::MAX)];
            buffer.read(at, &mut raw)?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| f32::from_le_bytes(*w))
                .collect())
        };
        laid.iter()
            .map(|&(source, keys, pages)| {
                Ok((
                    source,
                    read(keys, rows.key_bytes())?,
                    match pages {
                        Some(at) => read(at, rows.page_bytes())?,
                        None => Vec::new(),
                    },
                ))
            })
            .collect()
    }

    pub fn drain(&mut self) -> Result<()> {
        while !self.inflight.is_empty() {
            self.harvest_one()?;
        }

        if let Some(grafted) = self.grafted.take() {
            grafted.wait()?;
        }
        Ok(())
    }

    /// Interior rows the whole record can land. Ring loads cut at each
    /// checkpoint until the window rows can land with the recurrent state.
    #[must_use]
    pub fn rs_snapshots(&self) -> u32 {
        if self.snaps.is_some() {
            crate::rs::snapshots(&self.trace)
        } else {
            0
        }
    }

    #[must_use]
    pub fn state_slot_bytes(&self) -> u64 {
        self.pools.state_slot_bytes()
    }

    pub fn register_adapter(
        &mut self,
        id: u32,
        planes: &[crate::weights::AdapterPlane<'_>],
    ) -> Result<()> {
        self.weights.register_adapter(id, planes)
    }

    #[must_use]
    pub fn bank_seats(&self) -> Vec<crate::weights::BankSeat> {
        self.weights.bank_seats()
    }

    #[must_use]
    pub fn banks(&self) -> Vec<(&str, u32, u64)> {
        self.weights.banks()
    }

    /// Binds instance `instance`'s adapter, `planes` its program's lora
    /// sink laid at bind: a slot of its own, its planes registered there
    /// the first time it is taken.
    pub fn bind_adapter(
        &mut self,
        instance: engine::program::InstanceId,
        planes: &[crate::weights::AdapterPlane<'_>],
    ) -> Result<crate::adapter::Binding> {
        let key = crate::adapter::Key::Instance(instance);
        let grant = self.adapters.acquire(key.clone())?;
        if !grant.fresh {
            return Ok(crate::adapter::Binding {
                slot: grant.slot,
                landed: false,
                key,
            });
        }
        match self.weights.register_adapter(grant.slot, planes) {
            Ok(()) => Ok(crate::adapter::Binding {
                slot: grant.slot,
                landed: true,
                key,
            }),
            Err(why) => {
                self.adapters.abandon(&key);
                Err(why)
            }
        }
    }

    #[must_use]
    pub fn adapter_slots(&self) -> &crate::adapter::Slots {
        &self.adapters
    }

    pub fn release_adapter(&mut self, binding: &crate::adapter::Binding) {
        self.adapters.release(&binding.key);
    }

    #[must_use]
    pub fn adapted_word(&self, word: u64) -> Option<u64> {
        let bit = self.adapter_fact?;
        self.compiled
            .classes
            .adapted_word(&self.corrected, bit, word)
    }

    #[must_use]
    pub fn serves_rs_verbs(&self) -> bool {
        self.rs_layout.is_some()
    }

    /// The state rows of the record `record` names (fixed slot refs, a
    /// piece each), read on the host once every frame has landed.
    pub fn state_bytes(&mut self, record: &[u32]) -> Result<Vec<u8>> {
        self.drain()?;
        let units = self.pools.record(Some(record), 0)?;
        self.pools.read_record(&units)
    }

    /// Opens a frame: the steps fired from here are the ones a ticket can
    /// ask for their rows. The rows kept for the frame before are let go,
    /// and those its steps still in flight land are not kept.
    pub fn open_frame(&mut self) {
        self.kept_from = self.airborne.entered();
        self.landed.clear();
    }

    pub fn rows_of(&mut self, landed: &Landed) -> Result<Vec<Vec<f32>>> {
        self.harvest_through(landed.seq)?;
        self.landed
            .remove(&landed.seq)
            .ok_or_else(|| Fault::Unbound {
                what: format!(
                    "step {}'s rows, which have already been taken, or whose frame gave \
                 way to a later one — a step's rows are kept until they are taken or \
                 the next frame is submitted",
                    landed.seq
                ),
            })
    }

    /// The rows the host has had read back for it, and the bytes the fires
    /// copied into readout seats, since the load.
    #[must_use]
    pub fn readout_tally(&self) -> (u64, u64) {
        self.readout_tally
    }

    fn tally_reads(&mut self, layout: &[ReadSpan]) {
        for span in layout {
            if span.hosted {
                self.readout_tally.0 += u64::from(span.rows);
            }
            if span.seated {
                self.readout_tally.1 += span.bytes();
            }
        }
    }

    /// The buffer a fire's span lies in: a [`ReadSpan::spanned`] read's
    /// rows lie there, at its `at`, until a later fire carves over them.
    pub fn span_buffer(&self) -> Result<&B::Buffer> {
        self.span.buffer()
    }

    /// Readout plane `plane`'s output name.
    #[must_use]
    pub fn output_name(&self, plane: u32) -> &str {
        self.readouts
            .get(plane as usize)
            .map_or("", |plane| plane.output.as_str())
    }

    /// Each readout plane's output name, by plane.
    #[must_use]
    pub fn output_names(&self) -> Vec<String> {
        self.readouts
            .iter()
            .map(|plane| plane.output.clone())
            .collect()
    }

    /// The pixel planes the load reads out.
    #[must_use]
    pub fn pixel_planes(&self) -> usize {
        self.pixels.len()
    }

    /// Pixel plane `plane`'s output name.
    #[must_use]
    pub fn pixel_output(&self, plane: usize) -> &str {
        self.pixels
            .get(plane)
            .map_or("", |plane| plane.output.as_str())
    }

    /// The element pixel plane `plane` lands as: bf16 or f32.
    #[must_use]
    pub fn pixel_dtype(&self, plane: usize) -> Option<Dtype> {
        self.pixels.get(plane).map(|plane| plane.dtype)
    }

    fn feed(&self, p: &Prepared<'_, B>) -> Result<Option<B::Pending>> {
        // A backend that keeps recordings runs a fire's beam groups here,
        // ahead of the body it replays; one that keeps none encodes them in
        // the walk's own frame, one submission (`Shell::walk_with`).
        let beams = p
            .beams
            .as_ref()
            .filter(|planned| B::RECORDS && !planned.is_empty());
        if p.feeds.is_empty()
            && p.input_copies.is_empty()
            && p.beginning.is_empty()
            && beams.is_none()
        {
            return Ok(None);
        }
        let (store, tokens) = self.inputs[p.arm].token_seat();
        let mut frame = self.device.frame()?;
        // A fresh lane's record is zeroed in queue order: after every frame
        // in flight that read the slot, before the fire that folds into it.
        for units in &p.beginning {
            self.pools.clear(&mut frame, units)?;
        }
        for &(row, cell) in &p.feeds {
            frame.copy(&cell.buffer, cell.at, store, tokens + u64::from(row) * 4, 4)?;
        }
        for copy in p.input_copies.iter().filter(|copy| !copy.cast) {
            frame.copy(&copy.cell.buffer, copy.cell.at, store, copy.at, copy.bytes)?;
        }
        let casts: Vec<&InputCopy<'_, B>> =
            p.input_copies.iter().filter(|copy| copy.cast).collect();
        if !casts.is_empty() {
            // A seat may sit at any bf16 element of the store, past what a
            // descriptor's offset may name: the store binds whole and the
            // kernel takes the seat's element.
            let sink = B::sink(&self.device, &frame, &self.pipelines, &self.handles);
            let elements = u32::try_from(store.bytes() / 2).map_err(|_| Fault::Ceiling {
                what: "bf16 elements of an input store",
                need: store.bytes() / 2,
                have: u64::from(u32::MAX),
            })?;
            let whole = self.handles.bind(store, 0, store.bytes())?;
            let into = crate::kernels_slang::Tensor::new(whole, 1, elements, Dtype::Bf16);
            for copy in casts {
                let values = u32::try_from(copy.bytes / 2).unwrap_or(u32::MAX);
                let source =
                    self.handles
                        .bind(&copy.cell.buffer, copy.cell.at, u64::from(values) * 4)?;
                let at = u32::try_from(copy.at / 2).unwrap_or(u32::MAX);
                crate::kernels_slang::runtime::port::cast(
                    &sink,
                    crate::kernels_slang::Tensor::new(source, 1, values, Dtype::F32),
                    into,
                    at,
                )
                .map_err(crate::error::kernel)?;
            }
        }
        if let Some(planned) = beams {
            self.run_beams(&mut frame, p.arm, planned)?;
        }
        frame.commit_async(None).map(Some)
    }

    /// Plans the fire's beam groups over its staged tables
    /// ([`crate::beam::plan`]).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn plan_beams<'a, 'r>(
        &self,
        arm: usize,
        beams: &'a [crate::beam::Group<B>],
        geometries: &[poem_exec::store::kv::Geometry],
        seats: &[Seat],
        seat_of: &[Option<(usize, u32)>],
        rs: Option<(
            &'r [i32],
            &'r dyn Fn(usize) -> Option<(usize, bool)>,
            &'r dyn Fn(usize) -> Option<(u32, &'r [u32])>,
        )>,
        fold_pages: &[Option<(u32, u32)>],
    ) -> Result<crate::beam::Planned<'a, B>> {
        let laid = self.inputs[arm].laid();
        let room = laid.beams().ok_or_else(|| {
            program(
                "serve::beams",
                "a fire of beam groups on a load that laid no room for them".to_string(),
            )
        })?;
        if self.pools.pages_hold_more_than_kv() || self.copies {
            return Err(program(
                "serve::beams",
                "a beam group (parents) on a load whose pages hold more than kv rows, or \
                 whose windows copy their tables: a beam's copy moves kv planes alone and its \
                 step resolves the staged tables alone"
                    .to_string(),
            ));
        }
        let (unit, planes) = self.pools.kv_planes()?;
        let tables = geometries
            .iter()
            .enumerate()
            .map(|(at, geometry)| {
                let words = laid.table_words(at).ok_or_else(|| {
                    program("serve::beams", format!("page table {at} is laid nowhere"))
                })?;
                Ok((geometry.indptr.as_slice(), words))
            })
            .collect::<Result<Vec<_>>>()?;
        let staged = crate::beam::Staged {
            room,
            tables,
            windowed: self
                .pools
                .tables()
                .iter()
                .any(|&paged| paged != crate::store::Paged::List),
            page: self.pools.paging().page_size,
            planes,
            unit,
        };
        let seat = |lane: usize| {
            let (at, row_offset) = (*seat_of.get(lane)?)?;
            let held = seats.get(at)?;
            Some(crate::beam::Seat {
                seat: at,
                row_offset,
                have: held.have,
                rows: held.rows,
            })
        };
        // A hybrid's beams page their rs rows by their lists (§11): where
        // the load buffers rows, the fire's staged rs table, each rs plane
        // and the words an rs unit counts.
        let rs_staged = match (&self.rs_layout, &self.rs_buffers) {
            (Some(layout), Some(buffers)) => {
                let Some((table, header, set)) = rs else {
                    return Err(program(
                        "serve::beams",
                        "a beam group (parents) on a hybrid whose fire buffers no recurrent \
                         rows: its beams' rows stay in their set's buffer and its state is \
                         never written while it searches (BEAM-PAGE-LISTS.md §11)"
                            .to_string(),
                    ));
                };
                let word = laid.rs_carry_word().ok_or_else(|| {
                    program("serve::beams", "a load that laid no rs table".to_string())
                })?;
                let words = |bytes: u64, what: &str| {
                    u32::try_from(bytes / 4)
                        .ok()
                        .filter(|_| bytes.is_multiple_of(4))
                        .ok_or_else(|| {
                            program(
                                "serve::beams",
                                format!(
                                    "{what} of {bytes} bytes: a beam's rs copy moves whole words"
                                ),
                            )
                        })
                };
                let planes = layout
                    .planes
                    .iter()
                    .zip(&buffers.plane_at())
                    .map(|(plane, &at)| {
                        Ok([
                            words(at, "an rs plane's offset")?,
                            words(plane.row_bytes, "an rs row")?,
                        ])
                    })
                    .collect::<Result<Vec<_>>>()?;
                let folds_word = laid.rs_folds_word();
                Some(crate::beam::RsStaged {
                    table,
                    word,
                    header,
                    set,
                    folds: fold_pages
                        .iter()
                        .map(|fold| {
                            fold.and_then(|(at, entries)| Some((folds_word? + at, entries)))
                        })
                        .collect(),
                    tokens: buffers.page_tokens(),
                    planes,
                    unit: words(buffers.stride(), "an rs unit")?,
                })
            }
            _ => None,
        };
        let planned = crate::beam::plan(
            beams,
            &staged,
            &seat,
            &mut |refs: &[u32]| self.pools.kv_pages(refs, None),
            rs_staged.as_ref(),
        )?;
        let mut appended = self
            .beam_appended
            .lock()
            .expect("beam appends lock poisoned");
        for (instance, base, entries) in &planned.appended {
            appended.insert(*instance, (*base, entries.clone()));
        }
        drop(appended);
        Ok(planned)
    }

    /// The fire's beam groups' step and page copies, ahead of its forward
    /// in `frame`, behind the passes whose parents cells it copies in.
    fn run_beams(
        &self,
        frame: &mut B::Frame,
        arm: usize,
        planned: &crate::beam::Planned<'_, B>,
    ) -> Result<()> {
        let store = self.inputs[arm].store();
        for &(cell, word) in &planned.cells {
            frame.copy(
                &cell.buffer,
                cell.at,
                store,
                u64::from(word) * 4,
                cell.bytes,
            )?;
        }
        self.dispatch_beams(frame, arm, planned.steps, planned.copies, planned.planes)?;
        if planned.rs_copies > 0 {
            self.dispatch_rs_copies(frame, arm, planned.rs_copies, planned.rs_planes)?;
        }
        Ok(())
    }

    /// The rs copies over arm `arm`'s records (§11.2): `copies` beams' over
    /// `planes` rs planes, after the kv planes in the plane table.
    fn dispatch_rs_copies(
        &self,
        frame: &B::Frame,
        arm: usize,
        copies: u32,
        planes: u32,
    ) -> Result<()> {
        let store = self.inputs[arm].store();
        let kv_planes = self
            .pools
            .kv_planes()
            .map_or(0, |(_, planes)| planes.len() as u32);
        {
            let room = self.inputs[arm].laid().beams().ok_or_else(|| {
                program(
                    "serve::beams",
                    "a load that laid no room for beam groups".to_string(),
                )
            })?;
            let sink = B::sink(&self.device, frame, &self.pipelines, &self.handles);
            let whole = self.handles.bind(store, 0, store.bytes())?;
            crate::kernels_slang::runtime::beam::copy_rs_rows(
                &sink,
                crate::kernels_slang::runtime::beam::Records {
                    store: crate::kernels_slang::Tensor::new(
                        whole,
                        1,
                        crate::inputs::count("inputs store words", store.bytes() / 4)?,
                        Dtype::U32,
                    ),
                    pool: self.pools.segments(&self.handles)?,
                    runs: room.rs_copies.0,
                    count: copies,
                    planes: room.planes.0 + 2 * kv_planes,
                },
                planes,
                self.pools.paging().page_size,
            )
            .map_err(crate::error::kernel)?;
        }
        Ok(())
    }

    /// The beam kernels over arm `arm`'s records: `steps` groups' steps,
    /// then `copies` beams' copies over `planes` kv planes.
    fn dispatch_beams(
        &self,
        frame: &B::Frame,
        arm: usize,
        steps: u32,
        copies: u32,
        planes: u32,
    ) -> Result<()> {
        let store = self.inputs[arm].store();
        let room = self.inputs[arm].laid().beams().ok_or_else(|| {
            program(
                "serve::beams",
                "a load that laid no room for beam groups".to_string(),
            )
        })?;
        let sink = B::sink(&self.device, frame, &self.pipelines, &self.handles);
        let whole = self.handles.bind(store, 0, store.bytes())?;
        let words = crate::inputs::count("inputs store words", store.bytes() / 4)?;
        let pool = self.pools.segments(&self.handles)?;
        let records = |runs: u32, count: u32| crate::kernels_slang::runtime::beam::Records {
            store: crate::kernels_slang::Tensor::new(whole, 1, words, Dtype::U32),
            pool,
            runs,
            count,
            planes: room.planes.0,
        };
        crate::kernels_slang::runtime::beam::step(&sink, records(room.steps.0, steps))
            .map_err(crate::error::kernel)?;
        crate::kernels_slang::runtime::beam::copy_pages(
            &sink,
            records(room.copies.0, copies),
            planes,
            self.pools.paging().page_size,
        )
        .map_err(crate::error::kernel)?;
        Ok(())
    }

    /// Each pixel plane the fire writes: its byte in the span, its rows and
    /// its index.
    fn pixel_rects(&self, p: &Prepared<'_, B>) -> Result<Vec<(u64, u32, usize)>> {
        let mut rects = Vec::new();
        for (plane, pixels) in self.pixels.iter().enumerate() {
            let Some(rect) = p.slots.0[pixels.plane.0 as usize]
                .filter(|_| (p.classes.iter()).any(|&class| pixels.classes.contains(class)))
            else {
                continue;
            };
            let row = self.handles.get(rect.buf).ok_or_else(|| Fault::Unbound {
                what: format!(
                    "handle {}, a pixel plane's, which this fire minted no row for",
                    rect.buf
                ),
            })?;
            rects.push((row.offset(), rect.rows, plane));
        }
        Ok(rects)
    }

    /// The pixel planes the fire writes and each lane's span of them: the
    /// rows its clips make there.
    pub fn pixel_spans(&self, p: &Prepared<'_, B>) -> Result<Vec<PixelSpans>> {
        (self.pixel_rects(p)?.into_iter())
            .map(|(_, rows, plane)| self.plane_spans(p, rows, plane))
            .collect()
    }

    fn plane_spans(&self, p: &Prepared<'_, B>, rows: u32, plane: usize) -> Result<PixelSpans> {
        let pixels = &self.pixels[plane];
        let mut spans = vec![(0u64, 0u32); p.lanes.len()];
        for row in &p.rows {
            if row.clips == 0 || !pixels.classes.contains(row.class as usize) {
                continue;
            }
            let starts = &p.bindings.clip_starts;
            let (first, count) =
                self.laid
                    .clips()
                    .lane_rows(&self.trace.values, pixels.plane, row, starts);
            let (first, count) = (u64::from(first), u64::from(count));
            if count == 0 {
                return Err(Fault::Program {
                    at: "serve::pixels",
                    why: format!(
                        "lane {}'s clips have boxes its grids do not map",
                        row.source
                    ),
                });
            }
            if first + count > u64::from(rows) {
                return Err(Fault::Program {
                    at: "serve::pixels",
                    why: format!(
                        "lane {}'s pixels run to row {} and the plane holds {rows}",
                        row.source,
                        first + count
                    ),
                });
            }
            if let Some(span) = spans.get_mut(row.source as usize) {
                *span = (
                    pixels.at + first * u64::from(pixels.width) * elem(pixels.dtype),
                    u32::try_from(count * u64::from(pixels.width)).unwrap_or(u32::MAX),
                );
            }
        }
        Ok(PixelSpans {
            plane,
            values: rows * pixels.width,
            spans,
        })
    }

    fn copy_pixels(&self, frame: &mut B::Frame, p: &Prepared<'_, B>) -> Result<Vec<PixelSpans>> {
        for (at, rows, plane) in self.pixel_rects(p)? {
            let into = &self.pixel_out[p.arm];
            // Whole words: a plane of an odd count of bf16 values copies its
            // last one with the half word past it (WebGPU copies 4-byte
            // words).
            let pixels = &self.pixels[plane];
            let bytes = (u64::from(rows) * u64::from(pixels.width) * elem(pixels.dtype))
                .next_multiple_of(4);
            let end = (self.pixels.get(plane + 1)).map_or(into.bytes(), |next| next.at);
            if pixels.at + bytes > end {
                return Err(Fault::Ceiling {
                    what: "pixel plane bytes",
                    need: bytes,
                    have: end - pixels.at,
                });
            }
            frame.copy(self.span.buffer()?, at, into, pixels.at, bytes)?;
        }
        self.pixel_spans(p)
    }

    /// What step `landed`, still in flight, read out for its lane `lane`:
    /// each output's seat, offset, element count, dtype and name. Its arm
    /// stays taken until the harvest, so a reader submitted behind it on the
    /// queue sees its readout; a spanned read's rows lie in the fire's span,
    /// read only while no later fire was submitted to carve over them.
    /// `None` where the step is no longer in flight.
    #[must_use]
    pub fn flight_seats(&self, landed: &Landed, lane: u32) -> Option<Vec<ReadSeat<'_, B>>> {
        let flight = self.inflight.iter().find(|f| f.seq == landed.seq)?;
        self.seats_of(flight.arm, &flight.rows, landed, lane)
    }

    /// What arm `arm`'s reads `rows` read out for lane `lane` of step
    /// `landed`, as [`Shell::flight_seats`] states them.
    #[must_use]
    pub fn seats_of(
        &self,
        arm: usize,
        rows: &[ReadSpan],
        landed: &Landed,
        lane: u32,
    ) -> Option<Vec<ReadSeat<'_, B>>> {
        let seat = self.readout.get(arm)?;
        let span = self.span_buffer().ok()?;
        let last = landed.seq + 1 == self.airborne.entered();
        let reads: Vec<&ReadSpan> = (rows.iter())
            .filter(|read| read.lane == lane && read.rows > 0)
            .filter(|read| read.seated || read.spanned)
            .collect();
        if !last && reads.iter().any(|read| read.spanned) {
            return None;
        }
        Some(
            reads
                .into_iter()
                .map(|read| {
                    (
                        if read.spanned { span } else { seat },
                        read.at,
                        read.values(),
                        read.dtype,
                        self.output_name(read.plane),
                    )
                })
                .collect(),
        )
    }

    /// Lane `lane`'s span of each pixel plane `landed`'s fire wrote: its
    /// seat, the offset, the element count, the plane's element (bf16 or
    /// f32) and its output.
    #[must_use]
    pub fn pixels_rows(&self, landed: &Landed, lane: u32) -> Vec<ReadSeat<'_, B>> {
        let Some(flight) = self.inflight.iter().find(|f| f.seq == landed.seq) else {
            return Vec::new();
        };
        (flight.pixels.iter())
            .filter_map(|written| {
                let &(at, values) = written.spans.get(lane as usize)?;
                let plane = self.pixels.get(written.plane)?;
                (values > 0).then(|| {
                    (
                        &self.pixel_out[flight.arm],
                        at,
                        values,
                        plane.dtype,
                        plane.output.as_str(),
                    )
                })
            })
            .collect()
    }

    #[must_use]
    pub fn pixels_width(&self) -> Option<u32> {
        self.pixels.iter().map(|pixels| pixels.width).min()
    }

    fn land_merges(&self, frame: &mut B::Frame, p: &Prepared<'_, B>) -> Result<()> {
        for land in &p.merge_lands {
            let column = p.slots.0[land.merge.0 as usize].ok_or_else(|| Fault::Unbound {
                what: format!(
                    "value {}, a merge over a guest input, which the carve gave no rectangle",
                    land.merge.0
                ),
            })?;
            let row_bytes = land.seat.row_bytes();
            let bytes = u64::from(land.rows) * row_bytes;
            let row = self.handles.get(column.buf).ok_or_else(|| Fault::Unbound {
                what: format!(
                    "handle {}, a merged column's, which this fire minted no row for",
                    column.buf
                ),
            })?;
            let into = row.buffer().clone();
            let into_at = row.offset() + u64::from(land.first) * row_bytes;
            if !land.fed {
                frame.fill_zero(&into, into_at, bytes)?;
                continue;
            }
            let (store, at) =
                self.inputs[p.arm]
                    .seat(land.seat.id)
                    .ok_or_else(|| Fault::Unbound {
                        what: format!(
                            "the guest input {} rectangle, which this load carved none of",
                            land.seat.id
                        ),
                    })?;
            frame.copy(
                store,
                at + u64::from(land.first) * row_bytes,
                &into,
                into_at,
                bytes,
            )?;
        }
        Ok(())
    }

    /// A voxel lane that feeds no cell keeps the payload its clips carried.
    fn feed_inputs<'a>(
        &mut self,
        arm: usize,
        composition: &Composition,
        lanes: &'a [Seated<'a, B>],
        shots_of: &[Vec<&Clips<'_>>],
    ) -> Result<Vec<InputCopy<'a, B>>> {
        let mut copies = Vec::new();
        if self.feeds.inputs.is_empty() {
            return Ok(copies);
        }
        for (at_lane, row) in composition.lanes().iter().enumerate() {
            let seated = &lanes[row.source as usize];
            for (seat, readers) in &self.feeds.inputs {
                if !readers.contains(row.class as usize) {
                    continue;
                }
                let voxel = seat.voxel();
                let Some((_, cell)) = seated.inputs.iter().find(|(feed, _)| feed.id == seat.id)
                else {
                    if voxel
                        && shots_of[row.source as usize]
                            .iter()
                            .any(|tile| tile.input == seat.id && !tile.payload.is_empty())
                    {
                        continue;
                    }
                    return Err(program(
                        "serve::feed_inputs",
                        format!(
                            "lane {} runs in class {}, which reads guest input {}, and the \
                             lane feeds no channel for it",
                            row.source, row.class, seat.id
                        ),
                    ));
                };
                let (cells, offset) = if seat.per_lane() {
                    (1u64, at_lane as u64)
                } else if voxel {
                    (u64::from(row.voxels), u64::from(row.voxel_offset))
                } else {
                    (u64::from(row.rows), u64::from(row.row_offset))
                };
                let bytes = cells * seat.row_bytes();
                let seated_at = if voxel {
                    (self.voxel_inputs.iter())
                        .position(|input| input.id == seat.id)
                        .and_then(|index| self.inputs[arm].voxel_payload(index))
                } else {
                    self.inputs[arm].seat(seat.id)
                };
                let (_, base) = seated_at.ok_or_else(|| {
                    program(
                        "serve::feed_inputs",
                        format!("this load carved no seat for guest input {}", seat.id),
                    )
                })?;
                let at = base + offset * seat.row_bytes();
                match cell {
                    InputCell::Refused | InputCell::Zeros => {
                        self.inputs[arm].write_input(at, &vec![0u8; bytes as usize])?;
                    }
                    InputCell::Host { bytes: raw, dtype } => {
                        let landed = input_bytes(raw, *dtype, seat.dtype, bytes).ok_or_else(|| {
                            program(
                                "serve::feed_inputs",
                                format!(
                                    "lane {} feeds a {:?} guest input of {bytes} bytes with a {:?} cell \
                                     of {} bytes",
                                    row.source,
                                    seat.dtype,
                                    dtype,
                                    raw.len()
                                ),
                            )
                        })?;
                        self.inputs[arm].write_input(at, &landed)?;
                    }
                    InputCell::Device { cell, dtype } => {
                        let same = matches!(
                            (*dtype, seat.dtype),
                            (eta_ir::types::Dtype::F32, Dtype::F32)
                                | (eta_ir::types::Dtype::I32, Dtype::I32)
                        );
                        let cast = matches!(
                            (*dtype, seat.dtype),
                            (eta_ir::types::Dtype::F32, Dtype::Bf16)
                        );
                        let needs = if cast { bytes * 2 } else { bytes };
                        if !(same || cast) || cell.bytes < needs {
                            return Err(program(
                                "serve::feed_inputs",
                                format!(
                                    "lane {} feeds a {:?} guest input of {bytes} bytes off a {:?} device \
                                     cell of {} bytes; a kept cell lands at its own element, or \
                                     arrives f32 and is cast",
                                    row.source, seat.dtype, dtype, cell.bytes
                                ),
                            ));
                        }
                        copies.push(InputCopy {
                            cell,
                            at,
                            bytes,
                            cast,
                        });
                    }
                }
            }
        }
        Ok(copies)
    }

    #[must_use]
    /// The pipelines built so far, the load's and any built since.
    pub fn pipelines(&self) -> &B::Pipelines {
        &self.pipelines
    }

    pub fn tier(&self) -> crate::kernels_slang::Tier {
        self.tier
    }

    #[must_use]
    pub fn device(&self) -> &B::Context {
        &self.device
    }

    /// The state pool, where guests' tables and cells lie.
    #[must_use]
    pub fn pools(&self) -> &Pools<B> {
        &self.pools
    }

    pub fn reap(&mut self) -> Result<()> {
        B::reap(self)
    }

    /// What holds a serving step to the platform's bound on one submission,
    /// where it states one (`crate::submit`).
    #[must_use]
    pub fn submit_bound(&self) -> Option<&crate::submit::SubmitBound> {
        self.submit_bound.as_ref()
    }

    /// For a test: the stated bound restated at `bound_ns`, every estimate
    /// read at the ratio the rates step measured alone from here (no probe
    /// re-times the clock, nothing measured kept), so a test admits a step
    /// at a ratio it knows. A load whose boot states no bound is left as it
    /// is.
    #[doc(hidden)]
    pub fn hold_to(&mut self, bound_ns: f64) {
        if let Some(held) = self.submit_bound.as_mut() {
            held.bound_ns = bound_ns;
            held.scale = 1.0;
            held.measured = crate::submit::Measured::default();
            self.probe = None;
        }
    }

    /// Under a stated submit bound, re-times the device's clock where frame
    /// `frame` follows an idle device: where the device's queue is empty as
    /// its first step goes out (every submission made on it so far landed,
    /// a forward's, a sampler's, a guest pass's or a copy's alike, read
    /// without waiting: `backend::Context::idle`), the probe is fired alone and timed, and its time over its
    /// curve time is the scale every step's estimate is read at from here
    /// ([`crate::submit::SubmitBound::scale`]). A frame queued behind work
    /// still running follows no idle and keeps the scale. Nothing is done
    /// where no bound is stated.
    pub fn retime(&mut self, frame: engine::FrameId) -> Result<()> {
        if self.probe.is_none() {
            return Ok(());
        }
        if !crate::backend::Context::idle(&self.device) {
            return Ok(());
        }
        let (Some((probe, clock)), Some(held)) = (self.probe.as_mut(), self.submit_bound.as_mut())
        else {
            return Ok(());
        };
        // The probe is admitted by its own estimate, as every submission is.
        let estimate = clock.probe_ns() * held.worst.max(1.0);
        if estimate > held.bound_ns {
            return Err(Fault::Device {
                call: "submit bound: probe",
                why: format!(
                    "the probe ({:?} matmul) is estimated at {:.1} ms at its last ratio {:.3} \
                     and the worst ratio {:.3}, past the platform's stated bound of {:.0} ms on \
                     one GPU submission: not submitted",
                    crate::submit::PROBE,
                    estimate / 1e6,
                    clock.ratio,
                    held.worst,
                    held.bound_ns / 1e6
                ),
            });
        }
        let took = probe.fire(&self.device)?;
        self.probed += 1;
        clock.probed(took);
        held.probed(clock.ratio, held.clock_now());
        tracing::debug!(
            frame = frame.0,
            took_us = took / 1e3,
            curve_us = clock.curve_ns / 1e3,
            scale = held.scale,
            "submit bound: the device idled; re-timed"
        );
        Ok(())
    }

    /// The next step this shell enqueues walks in submissions of
    /// `layers_a_piece` consecutive layers (or, at `None`, as its backend
    /// plans it).
    pub fn split_next(&mut self, layers_a_piece: Option<u32>) {
        self.split_next = layers_a_piece.is_some();
        self.split_layers = layers_a_piece.unwrap_or(1).max(1);
    }

    /// Under a stated submit bound, the next step this shell enqueues is
    /// `next` (its estimate at a ratio of 1), admitted at the clock the GPU
    /// runs at now where the platform states it; `None` clears it.
    pub fn estimate_next(&mut self, next: Option<crate::submit::Estimated>) {
        self.estimate_next = match (next, self.submit_bound.as_ref()) {
            (Some(next), Some(held)) => Some(crate::submit::Estimated {
                hz: held.clock_now(),
                ..next
            }),
            _ => None,
        };
    }

    /// A step estimated at `estimate` (its flight's) landed; its device
    /// time is read from `time` once its backend fills it, without waiting
    /// ([`Shell::track`]). The clock it ran at is the faster of the GPU's
    /// as it was admitted and as its landing is seen here (a drop inside
    /// it read at the clock before: its ratio only rises by that). Nothing
    /// where the step carries no estimate (no bound is stated).
    pub fn timed(
        &mut self,
        estimate: Option<crate::submit::Estimated>,
        time: crate::submit::DeviceTime,
    ) {
        if let Some(spans) = self.spans.as_mut() {
            spans.push(time.clone());
        }
        let (Some(estimate), Some(held)) = (estimate, self.submit_bound.as_ref()) else {
            return;
        };
        let hz = match (estimate.hz, held.clock_now()) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        self.timing
            .push((crate::submit::Estimated { hz, ..estimate }, time));
    }

    /// The kernels the last walked step picked, by class (a dense matmul at
    /// its rows, attention tiled or walked).
    #[must_use]
    pub fn last_picks(&self) -> &[String] {
        &self.last_picks
    }

    /// The device time, ns, of the last fire whose time [`Shell::track`]
    /// read, under a stated bound.
    #[must_use]
    pub fn last_landed_ns(&self) -> Option<u64> {
        self.last_landed
    }

    /// Under a stated submit bound, every landed fire's device time filled
    /// so far is read against its estimate into the bound's measured ratios
    /// (`crate::submit::Measured`), and what landed more than a bound ago
    /// drops out: before a step is admitted. Reads only what the backends
    /// filled where they saw the fires land; waits on nothing.
    pub fn track(&mut self) {
        let Some(held) = self.submit_bound.as_mut() else {
            return;
        };
        let now = crate::Instant::now();
        let last = &mut self.last_landed;
        self.timing.retain(|(estimate, time)| match time.get() {
            None => true,
            Some(None) => false,
            Some(Some(ns)) => {
                *last = Some(ns);
                // A step that went out a layer at a time spans the host's
                // encoding between its submissions too (a desktop GPU's
                // 0.5 ms layers ran ~10x their estimate so): its time is
                // said, its ratio not kept. A step in one submission, the
                // decodes and every prompt piece that fits whole, keeps
                // the device's own.
                let ratio = if estimate.pieces > 1 {
                    held.age(now);
                    None
                } else {
                    held.landed(now, estimate.rows, estimate.ns, ns, estimate.hz)
                };
                // Each fire's device time against its estimate, at debug
                // (its fields computed only where it is enabled).
                tracing::debug!(
                    frame = estimate.at.frame.0,
                    step = estimate.at.step,
                    rows = estimate.rows,
                    lanes = estimate.lanes,
                    pieces = estimate.pieces,
                    estimate_ms = estimate.ns / 1e6,
                    measured_ms = ns as f64 / 1e6,
                    clock_mhz = %estimate
                        .hz
                        .map_or_else(|| "unknown".to_string(), |hz| (hz / 1_000_000).to_string()),
                    ratio = ?ratio,
                    "submit bound: a fire landed"
                );
                false
            }
        });
        held.age(now);
    }

    pub fn harvest_through(&mut self, seq: u64) -> Result<()> {
        while self
            .inflight
            .front()
            .is_some_and(|flight| flight.seq <= seq)
        {
            self.harvest_one()?;
        }
        Ok(())
    }

    fn harvest_one(&mut self) -> Result<()> {
        B::harvest_one(self)
    }

    /// Arm `arm`'s token seat: its buffer and the first byte there.
    #[must_use]
    pub fn token_seat(&self, arm: usize) -> (&B::Buffer, u64) {
        self.inputs[arm].token_seat()
    }

    /// Reads token seat row `row` of arm `arm`, as a fed check does once
    /// the fire there landed.
    pub fn token_row_reader(&self, arm: usize) -> crate::settle::ReadRow {
        let (store, tokens) = self.inputs[arm].token_seat();
        let store = store.clone();
        Box::new(move |row| {
            let mut word = [0u8; 4];
            store
                .read(tokens + u64::from(row) * 4, &mut word)
                .ok()
                .map(|()| u32::from_le_bytes(word))
        })
    }

    /// Arm `arm`'s input store.
    #[must_use]
    pub fn inputs_store(&self, arm: usize) -> &B::Buffer {
        self.inputs[arm].store()
    }

    /// Reads u32 word `word` of arm `arm`'s input store.
    pub fn store_word_reader(&self, arm: usize) -> crate::settle::ReadRow {
        let store = self.inputs[arm].store().clone();
        Box::new(move |word| {
            let mut bytes = [0u8; 4];
            store
                .read(u64::from(word) * 4, &mut bytes)
                .ok()
                .map(|()| u32::from_le_bytes(bytes))
        })
    }

    /// Takes step `seq`'s host `rows` and gives its arm back.
    pub fn land(&mut self, seq: u64, arm: usize, rows: Vec<Vec<f32>>) {
        self.arms.give(arm);
        // Kept for the frame that can still ask: every step of it, however
        // many it fired.
        if seq >= self.kept_from {
            self.landed.insert(seq, rows);
        }
    }

    fn stage<'a>(&mut self, step: StepView<'a, B>) -> Result<Prepared<'a, B>> {
        let StepView {
            lanes,
            attachments: _,
            media,
            clips,
            folds,
            mut done,
            guests,
            beams,
        } = step;
        // A fire whose fold length is the device's: its lanes report what
        // their folds froze.
        let device_fire = lanes.iter().any(|seated| counted_on_device(seated.rs));
        let mut wrote: Vec<engine::KvWrites> = Vec::new();
        let mut left: Vec<(Vec<u32>, Option<u32>)> = Vec::new();

        while self.inflight.len() >= self.arms.depth() {
            self.harvest_one()?;
        }

        let arm = self.arms.free().ok_or(Fault::Ceiling {
            what: "in-flight steps",
            need: self.arms.depth() as u64 + 1,
            have: self.arms.depth() as u64,
        })?;

        let lane_rows: Vec<u32> = lanes
            .iter()
            .map(|seated| seated.lane.tokens.len() as u32)
            .collect();

        let mut media_of: Vec<Option<&Media<'_>>> = vec![None; lanes.len()];
        for shot in media {
            let Some(seat) = self.patch_seat else {
                return Err(Fault::from(poem_exec::Error::Fire(
                    poem_exec::fire::Fault::Towerless { lane: shot.lane },
                )));
            };
            let at = shot.lane as usize;
            if at >= lanes.len() {
                return Err(program(
                    "serve::prepare",
                    format!(
                        "a media row names lane {} of the {} this fire has",
                        shot.lane,
                        lanes.len()
                    ),
                ));
            }
            if media_of[at].is_some() {
                return Err(program(
                    "serve::prepare",
                    format!(
                        "lane {} carries two media rows; one lane's spans are one \
                         concatenation with one payload order",
                        shot.lane
                    ),
                ));
            }
            let patch_rows = shot.rows.iter().copied().fold(0u32, u32::saturating_add) as u64;
            let rows_here = u64::from(lane_rows[at]);
            let owed = patch_rows.saturating_mul(seat.row_bytes);
            for (what, have, want) in [
                ("payload bytes", shot.patches.len() as u64, owed),
                ("routes", shot.routes.len() as u64, patch_rows),
                (
                    "grid positions",
                    shot.positions.len() as u64,
                    patch_rows * 3,
                ),
                (
                    "image grids",
                    shot.grids.len() as u64,
                    shot.rows.len() as u64 * 3,
                ),
            ] {
                if have != want {
                    return Err(Fault::PatchPayload {
                        lane: shot.lane,
                        what,
                        have,
                        want,
                    });
                }
            }

            if !shot.token_positions.is_empty()
                && shot.token_positions.len() as u64 != rows_here * 3
            {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    what: "trunk rotation triples",
                    have: shot.token_positions.len() as u64,
                    want: rows_here * 3,
                });
            }

            if !shot.marks.is_empty() && shot.marks.len() as u64 != rows_here {
                return Err(Fault::PatchPayload {
                    lane: shot.lane,
                    what: "image marks",
                    have: shot.marks.len() as u64,
                    want: rows_here,
                });
            }

            let drop = self.drops_patch_rows;
            let rows_here32 = lane_rows[at];
            if let Some((j, &route)) = shot.routes.iter().enumerate().find(|&(_, &route)| {
                !(drop && route == PATCH_ROUTE_DROP) && (route < 0 || route as u32 >= rows_here32)
            }) {
                return Err(Fault::from(poem_exec::Error::Fire(
                    poem_exec::fire::Fault::PatchRoute {
                        at: j as u32,
                        route,
                        rows: rows_here32,
                    },
                )));
            }
            media_of[at] = Some(shot);
        }

        // Each lane's clips (its first record), and every record it
        // submits: one a voxel input it lays from the host, each over the
        // same clips.
        let mut clips_of: Vec<Option<&Clips<'_>>> = vec![None; lanes.len()];
        let mut shots_of: Vec<Vec<&Clips<'_>>> = vec![Vec::new(); lanes.len()];
        for tile in clips {
            let at = tile.lane as usize;
            if self.voxel_seat.is_none()
                || at >= lanes.len()
                || tile.boxes.is_empty()
                || clips_of[at].is_some_and(|first| {
                    first.boxes != tile.boxes
                        || shots_of[at].iter().any(|held| held.input == tile.input)
                })
            {
                return Err(program(
                    "serve::prepare",
                    format!(
                        "lane {} submits {} VAE clip(s), and this load seats {} voxel row \
                         for a {}-lane fire; a lane's clips are one record, each voxel \
                         input it lays one payload over them",
                        tile.lane,
                        tile.boxes.len(),
                        if self.voxel_seat.is_some() { "a" } else { "no" },
                        lanes.len()
                    ),
                ));
            }
            clips_of[at].get_or_insert(tile);
            shots_of[at].push(tile);
        }
        // A clip a conv reflecting its pads has too few voxels to mirror is
        // refused in its request's words, before the fire is built.
        for (seated, tile) in lanes.iter().zip(&clips_of) {
            let Some(tile) = tile else { continue };
            let classes = &self.compiled.classes;
            let Some(class) = classes.class_of(seated.lane.word & classes.mask) else {
                continue;
            };
            for clip in tile.boxes {
                if let Some(why) =
                    poem_exec::feeds::reflect_refusal(&self.trace, classes, class, *clip)
                {
                    return Err(program("voxel grid", format!("lane {}: {why}", tile.lane)));
                }
            }
        }
        let submitted: Vec<FireLane> = lanes
            .iter()
            .zip(&lane_rows)
            .enumerate()
            .map(|(at, (seated, &rows))| match (media_of[at], clips_of[at]) {
                (None, None) => FireLane::new(seated.lane.word, rows),
                (Some(shot), _) => FireLane::with_images(
                    seated.lane.word,
                    rows,
                    shot.rows.len() as u32,
                    shot.rows.iter().copied().fold(0u32, u32::saturating_add),
                ),
                (None, Some(tile)) => FireLane::with_clips(
                    seated.lane.word,
                    rows,
                    tile.boxes.len() as u32,
                    tile.boxes
                        .iter()
                        .map(|b| b[0].saturating_mul(b[1]).saturating_mul(b[2]))
                        .fold(0u32, u32::saturating_add),
                ),
            })
            .collect();
        let mut voxel_slots: Vec<i32> = Vec::new();
        let mut voxel_token_grid: Vec<i32> = Vec::new();
        let voxel_ids: Vec<u32> = self.voxel_inputs.iter().map(|input| input.id).collect();
        let mut voxel_payloads: Vec<Vec<u8>> = vec![Vec::new(); voxel_ids.len()];
        let composition = compose_axes(&self.compiled, &self.budgets, &submitted)?;
        let descriptor = FireDescriptor::of(&composition);
        let rows = composition.rows();
        let lane_count = composition.lane_count();
        // The lanes that carry clips, in the order their voxels lie, which
        // need not be their tokens': a clip's row of the fire's tables is
        // where its class's window counts it.
        let mut clipped: Vec<_> = (composition.lanes().iter().enumerate())
            .filter_map(|(lane, row)| Some((lane, row, clips_of[row.source as usize]?)))
            .collect();
        clipped.sort_by_key(|(_, row, _)| row.clip_offset);
        let mut voxel_grid: Vec<i32> = Vec::new();
        for (_, row, tile) in &clipped {
            let mut offset = row.voxel_offset;
            for &[t, h, w] in tile.boxes {
                voxel_grid.extend_from_slice(&[t, h, w, offset].map(|n| narrow(u64::from(n))));
                offset = offset.saturating_add(t.saturating_mul(h).saturating_mul(w));
            }
        }
        let clip_starts = self.laid.clips().starts(&voxel_grid, composition.lanes());

        // A seat-addressed lane writes the seats' runs, which the weight
        // cache's slots must not share (they hold rows a fire reads).
        if lanes.iter().any(|seated| !seated.refs)
            && (self
                .row_caches
                .holds_in(1..1 + self.pools.layout().seat_chunks())
                || self
                    .expert_caches
                    .holds_in(1..1 + self.pools.layout().seat_chunks()))
        {
            return Err(program(
                "serve::stage",
                "a seat-addressed lane beside weight slots in the seats' chunks".to_string(),
            ));
        }
        let mut seats: Vec<Seat> = Vec::with_capacity(lanes.len());
        // Each lane's seat in the staged tables and its first row.
        let mut seat_of: Vec<Option<(usize, u32)>> = vec![None; lanes.len()];
        // Each lane's header in the staged rs table, and its buffer's base
        // and pages (units), where it buffers rows: a hybrid's beams read
        // them (`crate::beam::RsStaged`).
        let mut rs_header_of: Vec<Option<usize>> = vec![None; lanes.len()];
        let mut rs_set_of: Vec<Option<(u32, Vec<u32>)>> = vec![None; lanes.len()];
        // Each lane's beam group, the slot each group's set's state is
        // folded to this fire, and the folds the fire runs (§11.3).
        let mut beam_of: Vec<Option<usize>> = vec![None; lanes.len()];
        for (at, group) in beams.iter().enumerate() {
            for &lane in &group.lanes {
                if let Some(of) = beam_of.get_mut(lane) {
                    *of = Some(at);
                }
            }
        }
        let mut beam_to: Vec<Option<u32>> = vec![None; beams.len()];
        let mut beam_folds: Vec<bool> = vec![false; beams.len()];
        let mut group_folds: Vec<GroupFold> = Vec::new();
        let mut kv_less: Vec<bool> = Vec::with_capacity(lanes.len());

        let mut tables: Vec<std::borrow::Cow<'_, [u32]>> = Vec::with_capacity(lanes.len());
        // Each lane's windowed rows, where the load has them.
        let mut ring_lanes: Vec<crate::ring::Seat> = Vec::new();
        let mut tokens: Vec<i32> = Vec::with_capacity(rows as usize);
        let mut positions: Vec<i32> = Vec::with_capacity(rows as usize);
        let mut rotations: Vec<i32> = Vec::with_capacity(rows as usize);
        // Each row's stated position, the mrope table's fill where a row
        // carries no stream of its own.
        let mut stated_rows: Vec<i32> = Vec::with_capacity(rows as usize);
        let mut slot_ids: Vec<i32> = Vec::with_capacity(lanes.len());
        // Each lane's own record, by its index in the fire: a clip's frames
        // are written whatever the lane folds.
        let mut own_records: Vec<Vec<i32>> = Vec::new();

        let mut request_of_token: Vec<i32> = Vec::with_capacity(rows as usize);
        let mut spans: Vec<i32> = Vec::new();
        // Each row's last key: its own, a picture's rows its last one's, all
        // within the fire.
        let mut lasts: Vec<i32> = Vec::new();

        let mut rs_plans: Vec<engine::rs::LanePlan> = Vec::with_capacity(lanes.len());
        // Whether each lane's decode steps carry its buffered rows in their
        // own kernels (its class is [`Shell::carrying`]'s).
        let mut rs_carried: Vec<bool> = Vec::with_capacity(lanes.len());
        let mut rs_active = false;

        let mut slot_of_row: Vec<i32> = Vec::with_capacity(rows as usize);

        let mut masks: Vec<crate::mask::LaneMask<'_>> = Vec::with_capacity(lanes.len());

        let mut adapter_routes: Vec<i32> = Vec::new();
        let any_adapter = lanes.iter().any(|seated| seated.adapter.is_some());
        if any_adapter {
            adapter_routes.reserve(rows as usize);
        }

        let mut beginning: Vec<Vec<u32>> = Vec::new();
        // Each lane's snapshot entry (`crate::kernels_slang::ssm::Snapshots`): its
        // rows, then each snapshot's record as units.
        let mut snap_entries: Vec<Vec<i32>> = Vec::with_capacity(lanes.len());
        let mut snap_units = 0u32;

        let mut writes: Vec<Option<(i32, i32)>> = Vec::with_capacity(rows as usize);
        // The rows of padding lanes: their kv write entries are -1.
        let mut pad_rows: Vec<std::ops::Range<usize>> = Vec::new();
        let mut feeds: Vec<(u32, &'a DeviceCell<B>)> = Vec::new();
        let mut fed_lanes: Vec<(u32, u32)> = Vec::new();
        for row in composition.lanes() {
            let source = row.source as usize;
            let seated = &lanes[source];
            let lane = &seated.lane;
            if seated.pad {
                let first = row.row_offset as usize;
                pad_rows.push(first..first + row.rows as usize);
            }
            if let Some(cell) = seated.feed {
                if row.rows != 1 {
                    return Err(program(
                        "serve::stage",
                        format!(
                            "lane {source} is fed one token on the device and carries {} rows",
                            row.rows
                        ),
                    ));
                }
                feeds.push((row.row_offset, cell));
                fed_lanes.push((row.source, row.row_offset));
            }

            let have = match seated.held {
                _ if seated.kv_less => 0,
                Some(held) => held,
                None => self
                    .held
                    .get(lane.slot as usize)
                    .copied()
                    .ok_or(Fault::Ceiling {
                        what: "slots",
                        need: u64::from(lane.slot) + 1,
                        have: self.held.len() as u64,
                    })?,
            };
            debug_assert_eq!(
                row.row_offset as usize,
                tokens.len(),
                "a lane's rows stand where the composition placed them"
            );

            // The lane's slots as kernels address them: slot refs the
            // runtime names, or a seat's runs for a direct fire.
            // A lane by refs names its record (the null record where it
            // carries no state); a load that holds state is told one for
            // every lane.
            let seat_slot = lane.slot;
            let record_ref = match (seated.refs, seated.record) {
                (false, _) => None,
                (true, Some(record)) => Some(record),
                (true, None) if self.pools.has_state() => {
                    return Err(program(
                        "serve::rs",
                        format!("lane {} names no record of this load's state", row.source),
                    ));
                }
                (true, None) => None,
            };
            // A lane that carries no state names the null record, which holds
            // no slot: its layers of state, none, read and fold nothing.
            let stateless = self.pools.has_state()
                && record_ref.is_some_and(|refs| refs.iter().all(|&piece| piece == 0));
            if stateless && self.stateful.contains(row.class as usize) {
                return Err(program(
                    "serve::rs",
                    format!(
                        "lane {} reads recurrent state and names the null record, which holds none",
                        row.source
                    ),
                ));
            }
            let record = if stateless {
                vec![0; self.pools.pieces() as usize]
            } else {
                self.pools.record(record_ref, seat_slot)?
            };
            // The slots the record stands in: where its own frozen position
            // is kept.
            let record_refs = self
                .pools
                .record_refs(record_ref, seat_slot)?
                .filter(|_| !stateless);
            let fresh = match seated.rs_reset {
                engine::fire::RsReset::Inferred => have == 0,
                engine::fire::RsReset::Fresh => true,
                engine::fire::RsReset::Held => false,
            };
            // The buffered rows' rs-list pages, as units of the pool.
            let verb = match seated.rs {
                engine::fire::RsVerb::Buffer {
                    pages,
                    base,
                    folded,
                    fold,
                    lineage,
                } if self.pools.rs_rows().is_some() => engine::fire::RsVerb::Buffer {
                    pages: self
                        .pools
                        .rs_pages(pages, (!seated.refs).then_some(seat_slot))?,
                    base: *base,
                    folded: *folded,
                    fold: *fold,
                    lineage: *lineage,
                },
                other => other.clone(),
            };
            if let engine::fire::RsVerb::Buffer { pages, base, .. } = &verb {
                rs_set_of[source] = Some((*base, pages.clone()));
            }
            // The stated frozen length is a lower bound where the device
            // counts the fold: the lane replays from the further of it and
            // where the record's last fold left it. A record begun afresh
            // holds nothing.
            let device = folds.get(source).copied().unwrap_or_default();
            let held = record_refs
                .as_deref()
                .filter(|_| !fresh)
                .and_then(|pieces| self.pools.frozen_at(pieces));
            // A beam group's lanes share their set's state: the fold their
            // verb states runs once for all of them, ahead of any step that
            // reads the state (§11.3, `GroupFold`), and each lane replays
            // only the rows past it, folds none itself and reports none.
            let group = beam_of.get(source).copied().flatten();
            let fold = match (group, &verb) {
                (
                    Some(group),
                    engine::fire::RsVerb::Buffer {
                        pages,
                        base,
                        folded,
                        fold: engine::fire::FoldLen::Host(count),
                        lineage,
                    },
                ) => {
                    let from = held.map_or(*folded, |held| held.max(*folded));
                    let to = match beam_to[group] {
                        Some(to) => to,
                        None => {
                            let to = folded.saturating_add(*count).min(have).max(from);
                            beam_to[group] = Some(to);
                            if to > from {
                                // A copy-on-write pair's written side (the
                                // run side copied into it ahead of the
                                // fire) is what the fold folds, and what
                                // the group's lanes read after it.
                                beam_folds[group] = true;
                                group_folds.push(GroupFold {
                                    lane: source,
                                    from,
                                    to,
                                    base: *base,
                                    pages: pages.clone(),
                                    record: crate::store::slot_entries(&record)?,
                                });
                            }
                            to
                        }
                    };
                    let mut lane_fold = LaneFold::of(
                        &engine::fire::RsVerb::Buffer {
                            pages: pages.clone(),
                            base: *base,
                            folded: to,
                            fold: engine::fire::FoldLen::Host(0),
                            lineage: *lineage,
                        },
                        row.rows,
                        have,
                        None,
                        device.count,
                        Some(to),
                    )
                    .map_err(|error| {
                        program("serve::rs", format!("lane {}: {error}", row.source))
                    })?;
                    // The record holds the rows below the group's fold now.
                    lane_fold.left = (to > from || held.is_some()).then_some(to);
                    lane_fold
                }
                _ => LaneFold::of(
                    &verb,
                    row.rows,
                    have,
                    seated.mask.filter(|_| !seated.kv_less),
                    device.count,
                    held,
                )
                .map_err(|error| program("serve::rs", format!("lane {}: {error}", row.source)))?,
            };
            let report = crate::store::frozen::lane_report(&verb, &fold, device, device_fire);
            if let Some(report) = report {
                wrote.push(report);
            }
            if let Some(pieces) = record_refs.filter(|_| !seated.pad) {
                left.push((pieces, fold.left));
            }
            let plan = fold.plan;
            // A lane of a copy-on-write group that folds nothing reads the
            // run side, which no lane writes this fire (CONTRACT-BC 15).
            // A beam group whose set's state is folded this fire reads the
            // side the fold writes (§11.3).
            let folded_group = group.is_some_and(|group| beam_folds[group]);
            let state = match seated.record_run {
                Some(run) if plan.commit == 0 && !folded_group => {
                    self.pools.record(Some(run), seat_slot)?
                }
                _ => record.clone(),
            };
            // The record as the slot tables state it, once a lane; a padding
            // lane's is none (-1 a piece), so its recurrent layers fold
            // nothing, and so is a lane's that carries no state.
            let mut state = crate::store::slot_entries(&state)?;
            if self.voxel_seat.is_some() {
                own_records.push(if seated.pad || stateless {
                    vec![-1; state.len()]
                } else {
                    crate::store::slot_entries(&record)?
                });
            }
            if seated.pad || stateless {
                state.fill(-1);
            } else if fresh {
                beginning.push(record);
            }
            seat_of[source] = Some((seats.len(), row.row_offset));
            seats.push(Seat {
                slot: lane.slot,
                have,
                rows: row.rows,
                kv_less: seated.kv_less,
            });
            kv_less.push(seated.kv_less);

            let pages = (u64::from(have) + u64::from(row.rows))
                .div_ceil(u64::from(self.pools.paging().page_size.max(1)))
                .max(1);
            tables.push(std::borrow::Cow::Owned(if seated.sunk {
                vec![0; pages as usize]
            } else if seated.refs {
                self.pools.kv_pages(seated.pages, None)?
            } else {
                self.pools.kv_pages(
                    &[],
                    Some((lane.slot, u32::try_from(pages).unwrap_or(u32::MAX))),
                )?
            }));
            // The lane's windowed rows (CONTRACT-BC 19, 21): its fold, and
            // its window-buffer slots from the table's base. A seat-addressed
            // lane folds every row it brings, its buffer its seat's run.
            if self.pools.rings().is_some() && (seated.kv_less || seated.sunk) {
                // A kv-less lane carries no attention rows, and a sunk one
                // (refused, firing to keep the composition) keeps none: its
                // rows land in its fire slots, read by nothing past the fire,
                // and it folds nothing into its record's ring or its buffer.
                ring_lanes.push(crate::ring::Seat {
                    folded: have,
                    fold: 0,
                    base: have,
                    first: have,
                    rows: row.rows,
                    buffer: Vec::new(),
                    reads: Vec::new(),
                    record: u32::try_from(seats.len().saturating_sub(1)).unwrap_or(u32::MAX),
                    keeps: false,
                });
            } else if self.pools.rings().is_some() {
                let tokens = self.pools.paging().page_size.max(1);
                // A lane stating no fold (a seat-addressed one, or one of the
                // engine's own bind walks; the runtime's are refused at the
                // fire's validation) folds every row it brings.
                let window = match seated.window {
                    Some(window) => window,
                    None => engine::fire::WindowFold {
                        base: (have + row.rows) / tokens * tokens,
                        fold: engine::fire::FoldLen::Host(row.rows),
                        lineage: engine::fire::Lineage::Set,
                    },
                };
                let folded = if seated.window.is_some() {
                    seated.folded
                } else {
                    have
                };
                // A fold the device counts: the count its program's `fold`
                // port holds at the fire, as the recurrent scans take it.
                let fold = match window.fold {
                    engine::fire::FoldLen::Host(fold) => fold,
                    engine::fire::FoldLen::Device => device.count.ok_or_else(|| {
                        program(
                            "serve::stage",
                            format!(
                                "lane {source} folds its windowed layers by a count its \
                                 program makes on the device, and no attached program holds \
                                 one at the fire"
                            ),
                        )
                    })?,
                };
                // The buffered rows its lineage reads, as its recurrent
                // layers replay them.
                let reads = engine::fire::buffered_reads(
                    seated.mask.filter(|_| seated.window.is_some()),
                    folded,
                    have,
                    window.lineage,
                )
                .map_err(|why| program("serve::stage", format!("lane {source}: {why}")))?;
                // A lane stating no fold folds all it brings: it reads and
                // leaves no buffered row, so it names no buffer slot.
                let buffer = match seated
                    .windows
                    .iter()
                    .find(|(id, _)| *id == crate::store::layout::WINDOW)
                    .map(|(_, refs)| refs.as_slice())
                {
                    Some(refs) if seated.refs && seated.window.is_some() => {
                        self.pools
                            .list_pages(crate::store::Paged::Buffer, refs, None)?
                    }
                    _ => Vec::new(),
                };
                ring_lanes.push(crate::ring::Seat {
                    folded,
                    fold,
                    base: window.base,
                    first: have,
                    rows: row.rows,
                    buffer,
                    reads,
                    // The lane's entry of the fire's record table.
                    record: u32::try_from(seats.len().saturating_sub(1)).unwrap_or(u32::MAX),
                    keeps: true,
                });
            }

            // A kv-less lane's mask goes to its group-packed attention, not the paged prefill.
            let masking = seated.mask.filter(|_| !seated.kv_less);
            let runs_masked_arm = self.masked.contains(row.class as usize);
            if masking.is_some() && self.masked.is_empty() {
                return Err(Fault::Maskless { lane: row.source });
            }
            // The mask is per-lane data: a lane stating none reads every key
            // in a masked arm too. One stated where no arm applies it is refused.
            if masking.is_some() && !runs_masked_arm {
                return Err(Fault::MaskUnread {
                    lane: row.source,
                    word: lane.word,
                });
            }
            let ends = media_of[source]
                .filter(|_| self.states_ends)
                .map_or(&[][..], |shot| shot.ends);
            if let Some([from, to]) = ends
                .iter()
                .find(|&&[from, to]| from >= 0 && to >= 0 && (to < from || to as u32 >= row.rows))
            {
                return Err(program(
                    "serve::prepare",
                    format!(
                        "lane {}'s picture reads on to its row {to} from row {from}, past this \
                         fire's {} rows of it: a fire holds a picture whole",
                        row.source, row.rows
                    ),
                ));
            }
            if self.states_ends {
                let at = lasts.len();
                lasts.extend((0..row.rows).map(|row| narrow(u64::from(have) + u64::from(row))));
                for &[from, to] in ends.iter().filter(|[from, to]| *from >= 0 && *to >= 0) {
                    lasts[at + from as usize] = narrow(u64::from(have)) + to;
                }
            }
            masks.push(crate::mask::LaneMask {
                mask: masking,
                have,
                folded: seated.folded.min(have),
                rows: row.rows,
                wide: self.wide.contains(row.class as usize),
                ends,
            });

            let runs_correction = self.corrected.contains(row.class as usize);
            if seated.adapter.is_some() && self.corrected.is_empty() {
                return Err(Fault::Adapterless { lane: row.source });
            }
            let unreachable = seated.adapter.is_some()
                && !runs_correction
                && !self
                    .compiled
                    .classes
                    .correction_reaches(&self.corrected, lane.word);
            if seated.adapter.is_some() != runs_correction && !unreachable {
                return Err(Fault::AdapterWord {
                    lane: row.source,
                    word: lane.word,
                    runs_correction,
                });
            }
            if any_adapter {
                let id = seated
                    .adapter
                    .map_or(-1, |id| i32::try_from(id).unwrap_or(-1));
                adapter_routes.extend(std::iter::repeat_n(id, row.rows as usize));
            }

            slot_ids.extend_from_slice(&state);
            {
                const MAX: usize = crate::kernels_slang::ssm::RS_SNAPSHOTS as usize;
                let snaps = seated.rs_snapshots;
                if snaps.len() > MAX
                    || (!snaps.is_empty() && row.rows as usize != lane.tokens.len())
                    || snaps
                        .iter()
                        .any(|snap| snap.row == 0 || snap.row >= row.rows)
                {
                    return Err(program(
                        "serve::rs",
                        format!(
                            "lane {source} snapshots its recurrent state at rows {:?} and runs \
                             {} of its {} rows in this fire; a fire lands at most {MAX} \
                             interior rows of a lane it runs whole",
                            snaps.iter().map(|snap| snap.row).collect::<Vec<_>>(),
                            row.rows,
                            lane.tokens.len()
                        ),
                    ));
                }
                let pieces = state.len();
                let mut entry = vec![0i32; MAX * (1 + pieces)];
                for (n, snap) in snaps.iter().enumerate() {
                    let fixed = snap
                        .fixed
                        .iter()
                        .find(|(shape, _)| *shape == crate::store::layout::FIXED)
                        .map(|(_, refs)| refs.as_slice())
                        .unwrap_or_default();
                    let units = self.pools.record(Some(fixed), seat_slot)?;
                    if units.len() != pieces {
                        return Err(program(
                            "serve::rs",
                            format!(
                                "lane {source}'s snapshot at row {} names a record of {} \
                                 pieces, where its own takes {pieces}",
                                snap.row,
                                units.len()
                            ),
                        ));
                    }
                    entry[n] = narrow(u64::from(snap.row));
                    for (p, &unit) in units.iter().enumerate() {
                        entry[MAX + n * pieces + p] = crate::store::slot_entry(unit)?;
                        snap_units = snap_units.max(unit.saturating_add(1));
                    }
                }
                if !snaps.is_empty() && !matches!(seated.rs, engine::fire::RsVerb::Fold) {
                    return Err(program(
                        "serve::rs",
                        format!("lane {source} snapshots its state and does not fold every row"),
                    ));
                }
                snap_entries.push(entry);
            }
            let at_lane = (slot_ids.len() / state.len().max(1)) as i32 - 1;

            if !matches!(seated.rs, engine::fire::RsVerb::Fold) {
                if self.rs_layout.is_none() {
                    return Err(program(
                        "serve::rs",
                        format!(
                            "lane {} asks a recurrent verb of a plan that declares no \
                             recurrent state to buffer",
                            row.source
                        ),
                    ));
                }
                rs_active = true;
            }
            rs_header_of[source] = Some(rs_plans.len());
            rs_plans.push(plan);
            rs_carried.push(self.carrying.contains(row.class as usize));

            if !seated.positions.is_empty() && seated.positions.len() != lane.tokens.len() {
                return Err(Fault::Positions {
                    lane: row.source,
                    stated: seated.positions.len() as u64,
                    rows: lane.tokens.len() as u64,
                });
            }

            let rows_here = row.rows as usize;
            if !self.wide.is_empty() {
                let end = narrow(u64::from(have) + u64::from(row.rows));
                spans.extend([0, end].repeat(rows_here));
            }
            {
                {
                    for (at, token) in lane.tokens.iter().enumerate() {
                        tokens.push(*token as i32);
                        let row = narrow(u64::from(have) + at as u64);
                        let stated = seated
                            .positions
                            .get(at)
                            .map_or(row, |&p| narrow(u64::from(p)));
                        // The causal bound is the row order, the cache row; a
                        // stated position rotates the row and bounds nothing.
                        // With mrope the rotation rides its own table.
                        positions.push(row);
                        rotations.push(if self.states_mrope { row } else { stated });
                        stated_rows.push(stated);
                        request_of_token.push(at_lane);
                        slot_of_row.extend_from_slice(&state);
                    }
                    match seated.slots {
                        None => writes.extend(std::iter::repeat_n(None, rows_here)),
                        Some(slots) => {
                            let placed = self.placed_writes(source, seated, slots, rows_here)?;
                            writes.extend(placed.into_iter().map(Some));
                        }
                    }
                }
            }
        }

        let page_size = u64::from(self.pools.paging().page_size).max(1);
        // A fire of KV-less lanes takes no pages; its geometry is never read.
        let kv_free = !kv_less.is_empty() && kv_less.iter().all(|&free| free);
        let paging = if kv_free {
            let widest = seats.iter().map(|seat| seat.rows).max().unwrap_or(0);
            Paging {
                pages_per_slot: u32::try_from(u64::from(widest).div_ceil(page_size).max(1))
                    .unwrap_or(u32::MAX),
                slots: seats.iter().map(|seat| seat.slot + 1).max().unwrap_or(1),
                ..self.pools.paging()
            }
        } else {
            self.pools.paging()
        };
        let written = writes
            .iter()
            .flatten()
            .map(|&(page, _)| u64::from(page.max(0) as u32).saturating_add(1))
            .max()
            .unwrap_or(0);
        let demand = Demand {
            kv_pages: seats
                .iter()
                .zip(&tables)
                .map(|(seat, table)| {
                    let after = u64::from(seat.have).saturating_add(u64::from(seat.rows));
                    let pages = after.div_ceil(page_size).max(1);
                    if table.is_empty() {
                        paging.base(seat.slot).saturating_add(pages)
                    } else {
                        table
                            .iter()
                            .take(pages as usize)
                            .copied()
                            .max()
                            .map_or(0, |page| u64::from(page).saturating_add(1))
                    }
                })
                .chain(std::iter::once(written))
                .max()
                .filter(|_| !kv_free)
                .map_or(0, |pages| u32::try_from(pages).unwrap_or(u32::MAX)),
            state_slots: slot_ids
                .iter()
                .filter(|&&row| row >= 0)
                .map(|&row| (row as u32).saturating_add(1))
                .chain(std::iter::once(snap_units))
                .max()
                .unwrap_or(0),

            workspace: 0,
        };
        self.pools.admit(demand)?;

        // A carrying lane's buffered rows are its decode steps' data, no
        // rows of the extended run (`engine::fire::lane_carried`).
        let rows_ext = rows.saturating_add(
            rs_plans
                .iter()
                .zip(&rs_carried)
                .filter(|(_, carried)| !**carried)
                .map(|(plan, _)| plan.replay)
                .sum::<u32>(),
        );
        // The lanes whose class captures, compacted in lane order: a key row
        // each, and a page row each of those whose program reads pages.
        let scored = Scored::of(composition.lanes().iter().map(|row| {
            let captures = self.captures(row.class as usize);
            let pages = captures
                && lanes[row.source as usize]
                    .reads
                    .iter()
                    .any(|name| name == SCORE_PAGES);
            (captures, pages)
        }));
        let (readout_rows, readout_indptr, readout_layout) = readout_table(
            &composition,
            lanes,
            &self.readouts,
            &scored,
            |class| self.readout_for(class),
            |plane| self.gathers_readout && self.readouts[plane].seam == Kind::Readout,
            |plane, row| {
                let value = self.readouts[plane].values[0];
                self.laid
                    .clips()
                    .lane_rows(&self.trace.values, value, row, &clip_starts)
            },
        )?;
        // (a load's own fires read out one row a lane, and answer none)
        for (row, read) in composition.lanes().iter().zip(readout_indptr.windows(2)) {
            let walks = self.block_walks.contains(row.class as usize);
            if walks && self.serving && !self.arming && read[1] - read[0] != row.rows {
                return Err(Fault::Ceiling {
                    what: "rows a drafted block's lane reads out, which its walk reads whole",
                    need: u64::from(row.rows),
                    have: u64::from(read[1] - read[0]),
                });
            }
        }
        // The readouts are the table's rows, and a row for each lane that
        // goes through the table at least (a lane of a readout plane reads
        // out its last row where it names none, and a lane of a class with
        // no plane is counted as it always was). A lane whose plane is read
        // where it lies (a row plane's every row, a voxel plane's voxels: a
        // direct span of its own) puts no row into the table and counts
        // none: else a head gathering the table moves more rows than it
        // names.
        let in_place = readout_layout
            .iter()
            .filter(|span| span.own && span.direct)
            .count() as u64;
        let readouts = (u64::from(lane_count) - in_place.min(u64::from(lane_count)))
            .max(readout_rows.len() as u64);
        let readouts_ceiling = poem_compiler::arena::readouts_ceiling(&self.budgets.tokens);
        if readouts > readouts_ceiling {
            return Err(Fault::Ceiling {
                what: "rows one fire reads logits for",
                need: readouts,
                have: readouts_ceiling,
            });
        }
        let fire_rows = FireRows {
            tokens: u64::from(rows),
            lanes: u64::from(lane_count),
            patches: u64::from(composition.patch_rows()),
            images: u64::from(composition.images()),
            voxels: u64::from(composition.voxel_widest()),
            clips: u64::from(composition.clips()),
            readouts,
        };
        // The narrowest rung that holds the fire: its carve at its fixed
        // place under the span's end.
        // Rows carried: the recurrent rows a fire replays, and the windowed
        // rows its lanes fold from their buffers (CONTRACT-BC 19: a fire
        // carries at most its rung's tokens).
        let window_carried: u32 = ring_lanes
            .iter()
            .filter(|seat| seat.keeps)
            .map(|seat| seat.first.saturating_sub(seat.folded))
            .sum();
        let rung = self.span.rung_of(
            fire_rows,
            if rs_active { rows_ext - rows } else { 0 }.max(window_carried),
        );
        // The fire's windowed rows (CONTRACT-BC 19, 21): its own rows in
        // its rung's fire slots, read and folded as the ring kernels say.
        let ring = self.stage_rings(&ring_lanes, &slot_ids, rung)?;
        let ring_layers = if self.pools.rings().is_some() {
            self.pools.ring_layers()?
        } else {
            Vec::new()
        };
        if let Some(staged) = &ring {
            let most =
                crate::ring::most_jobs(self.span.rung_tokens(rung), self.span.rung_tokens(rung));
            let jobs = u32::try_from(staged.jobs.first().copied().unwrap_or(0)).unwrap_or(0);
            if jobs > most {
                return Err(Fault::Ceiling {
                    what: "rows a fire folds into its rings and buffers, its rung's own rows and \
                           as many carried",
                    need: u64::from(jobs),
                    have: u64::from(most),
                });
            }
        }
        let page_size_u32 = self.pools.paging().page_size;
        let indptr_host = kv::indptr(&seats)?;
        let table_refs: Vec<&[u32]> = tables.iter().map(std::convert::AsRef::as_ref).collect();
        let mut geometries = Vec::with_capacity(self.page_tables);
        for (at, &paged) in self.pools.tables().iter().enumerate() {
            geometries.push(match paged {
                crate::store::Paged::List => kv::geometry_with(&paging, &seats, &table_refs)?,
                // The window buffer's table as the ring kernels read it: each
                // lane's buffer slots of its carried rows, then its fire
                // slots; every row of the fire written to its fire slot.
                crate::store::Paged::Buffer => {
                    let _ = at;
                    let staged = ring.as_ref();
                    let lanes = seats.len();
                    let mut geometry = kv::Geometry {
                        indptr: staged.map_or_else(|| vec![0; lanes + 1], |s| s.indptr.clone()),
                        indices: staged.map_or_else(Vec::new, |s| s.indices.clone()),
                        last_page_len: vec![narrow(u64::from(page_size_u32)); lanes],
                        kv_len: seats
                            .iter()
                            .map(|seat| narrow(u64::from(seat.have) + u64::from(seat.rows)))
                            .collect(),
                        write_page: staged.map_or_else(Vec::new, |s| s.write_page.clone()),
                        write_offset: staged.map_or_else(Vec::new, |s| s.write_offset.clone()),
                    };
                    // Kv-less lanes write no windowed row: their rows point at
                    // the first fire slot, never read.
                    if geometry.write_page.len() < rows as usize {
                        let filler = geometry.indices.first().copied().unwrap_or(0);
                        geometry.write_page.resize(rows as usize, filler);
                        geometry.write_offset.resize(rows as usize, 0);
                    }
                    if geometry.indptr.len() < lanes + 1 {
                        let last = geometry.indptr.last().copied().unwrap_or(0);
                        geometry.indptr.resize(lanes + 1, last);
                    }
                    geometry
                }
            });
        }

        if writes.iter().any(Option::is_some) {
            // Explicit write descriptors name kv list pages.
            for (geometry, _) in geometries
                .iter_mut()
                .zip(self.pools.tables())
                .filter(|(_, paged)| **paged == crate::store::Paged::List)
            {
                for (row, stated) in writes.iter().enumerate() {
                    let Some((page, offset)) = *stated else {
                        continue;
                    };
                    let (Some(write_page), Some(write_offset)) = (
                        geometry.write_page.get_mut(row),
                        geometry.write_offset.get_mut(row),
                    ) else {
                        return Err(program(
                            "serve::prepare",
                            format!(
                                "row {row} states an explicit write descriptor and the \
                                 page arithmetic placed {} row(s)",
                                geometry.write_page.len()
                            ),
                        ));
                    };
                    *write_page = page;
                    *write_offset = offset;
                }
            }
        }
        for geometry in &mut geometries {
            for rows in &pad_rows {
                for row in rows.clone() {
                    if let Some(page) = geometry.write_page.get_mut(row) {
                        *page = -1;
                    }
                }
            }
        }
        let geometries = geometries;
        // STEP 3, BOTH WAYS: the plan beside what this function worked out.
        {
            let placed: Vec<Option<[Vec<u32>; 2]>> = (composition.lanes().iter())
                .map(|row| {
                    let own = row.row_offset as usize..(row.row_offset + row.rows) as usize;
                    let own: Option<Vec<(i32, i32)>> = writes[own].iter().copied().collect();
                    let own = own.filter(|own| !own.is_empty())?;
                    Some([
                        own.iter().map(|&(page, _)| page as u32).collect(),
                        own.iter().map(|&(_, offset)| offset as u32).collect(),
                    ])
                })
                .collect();
            let plan = self.row_plan(
                &composition,
                lanes,
                &media_of,
                &seats,
                &tables,
                &placed,
                &beam_of,
                &paging,
            )?;
            let same = |what: &str, new: &[i32], old: &[i32]| {
                assert!(
                    new == old,
                    "step 3: {what}: the plan {new:?}, the engine {old:?}"
                );
            };
            let index = |held: &[Option<CacheIndex>]| -> Vec<i32> {
                held.iter()
                    .map(|at| at.map_or(-1, |at| at.0 as i32))
                    .collect()
            };
            same("cache rows", &index(&plan.index), &positions);
            let stated: Vec<i32> = plan.position.iter().map(|p| p.0 as i32).collect();
            same("positions", &stated, &stated_rows);
            same("lanes", &ints(&plan.lanes, "lanes")?, &request_of_token);
            if self.states_ends {
                same("last keys", &index(&plan.last), &lasts);
            }
            if self.states_mrope {
                for row in composition.lanes() {
                    let old = media_of[row.source as usize]
                        .map(|shot| shot.token_positions)
                        .filter(|stream| !stream.is_empty());
                    let own = row.row_offset as usize..(row.row_offset + row.rows) as usize;
                    let new: Vec<i32> = plan.triple[own].iter().flat_map(|t| t.0).collect();
                    if let Some(old) = old {
                        same("position triples", &new, old);
                    }
                }
            }
            let listed = (geometries.iter().zip(self.pools.tables()))
                .filter(|(_, paged)| **paged == crate::store::Paged::List)
                .map(|(geometry, _)| geometry);
            assert_eq!(plan.tables.len(), listed.clone().count(), "step 3: tables");
            for (table, old) in plan.tables.iter().zip(listed) {
                let new = staged(&plan, table)?;
                same("page bounds", &new.indptr, &old.indptr);
                same("pages", &new.indices, &old.indices);
                same("last pages", &new.last_page_len, &old.last_page_len);
                same("kept", &new.kv_len, &old.kv_len);
                for (at, lane) in plan.lanes.iter().enumerate() {
                    // (a refused lane's rows went to the null page, which no
                    // table names; they are written nowhere now)
                    let row = &composition.lanes()[*lane as usize];
                    if !lanes[row.source as usize].sunk {
                        same(
                            "write page",
                            &new.write_page[at..=at],
                            &old.write_page[at..=at],
                        );
                        same(
                            "write row",
                            &new.write_offset[at..=at],
                            &old.write_offset[at..=at],
                        );
                    }
                }
            }
            same(
                "readout rows",
                &ints(&plan.read_out.rows, "")?,
                &readout_rows,
            );
            assert_eq!(plan.read_out.bounds, readout_indptr, "step 3: readouts");
            tracing::info!(
                rows,
                lanes = lane_count,
                "step 3: the plan and the engine agree"
            );
        }
        let pages = geometries
            .first()
            .map_or(0, |geometry| geometry.indices.len() as u32);

        let bucket = self
            .budgets
            .tokens
            .buckets
            .iter()
            .position(|&rows| rows == composition.bucket())
            .unwrap_or(0) as u32;
        let staged =
            crate::mask::stage(&masks).map_err(|fault| fault.of_rows(composition.lanes()))?;
        let mut windows = Windows::of(
            &self.trace,
            &self.compiled,
            poem_ir::PerAxis::new([
                composition.classes(),
                composition.patch_classes(),
                composition.voxel_classes(),
            ]),
            &indptr_host,
            crate::window::Copies {
                bucket,

                // A mask is per-row data: a copied window carries its rows'.
                enabled: self.copies,
                page_tables: &geometries,
                positions: &positions,
                rotations: &rotations,
                request_of_token: &request_of_token,
                mask_words: staged.as_ref().map_or(&[], |staged| &staged.words),
                spans: &spans,
                lasts: &lasts,
            },
            (B::NAMES || self.arming || cfg!(debug_assertions)).then(|| composition.lanes()),
        )?;
        let boundaries = windows.packed();

        let patch_rows = composition.patch_rows() as usize;
        let mut patch_payload: Vec<u8> = Vec::new();
        let mut patch_segments: Vec<i32> = Vec::new();
        let mut patch_routes: Vec<i32> = Vec::new();
        let mut patch_positions: Vec<i32> = Vec::new();
        let mut patch_grids: Vec<i32> = Vec::new();
        let mut patch_places: Vec<i32> = Vec::new();
        let mut run_segments: Vec<i32> = Vec::new();
        if patch_rows > 0 {
            let seat = self.patch_seat.expect(
                "a composition with patch rows came out of budgets with a patch ladder, and \
                 the seat is derived from the same trace the ladder admitted",
            );
            let stride = seat.row_bytes as usize;
            patch_payload = vec![0u8; patch_rows * stride];
            patch_positions = vec![0i32; patch_rows * 3];
            patch_grids = vec![0i32; composition.images() as usize * 3];

            patch_routes = vec![
                if self.drops_patch_rows {
                    PATCH_ROUTE_DROP
                } else {
                    0
                };
                patch_rows
            ];
            let mut per_image: Vec<u32> = vec![0; composition.images() as usize];
            patch_places = vec![-1i32; patch_rows * 4];
            let mut runs = vec![None; composition.images() as usize];
            for row in composition.lanes() {
                let Some(shot) = media_of[row.source as usize] else {
                    continue;
                };
                let at = row.patch_offset as usize * stride;
                patch_payload[at..at + shot.patches.len()].copy_from_slice(shot.patches);

                place_routes(
                    &mut patch_routes,
                    row.patch_offset,
                    row.patches,
                    row.row_offset,
                    self.patch_fold,
                    shot.routes,
                );
                let triples = row.patch_offset as usize * 3;
                patch_positions[triples..triples + shot.positions.len()]
                    .copy_from_slice(shot.positions);
                let at_grids = row.image_offset as usize * 3;
                patch_grids[at_grids..at_grids + shot.grids.len()].copy_from_slice(shot.grids);
                for (i, &rows) in shot.rows.iter().enumerate() {
                    per_image[row.image_offset as usize + i] = rows;
                    runs[row.image_offset as usize + i] =
                        shot.runs.get(i).map(|&run| (row.source, run));
                }
                let at_places = row.patch_offset as usize * 4;
                patch_places[at_places..at_places + shot.places.len()].copy_from_slice(shot.places);
            }
            run_segments = engine::fire::run_segments(&per_image, &runs);

            patch_segments = Vec::with_capacity(per_image.len() + 1);
            let mut at = 0i32;
            patch_segments.push(at);
            for rows in per_image {
                at = at.saturating_add(rows as i32);
                patch_segments.push(at);
            }
        }

        // Each row's image mark: 0 but where its lane's media marks it.
        let image_marks = self.states_marks.then(|| {
            let mut image_marks = vec![0i32; rows as usize];
            for row in composition.lanes() {
                let marks = media_of[row.source as usize].map_or(&[][..], |shot| shot.marks);
                let at = row.row_offset as usize;
                image_marks[at..at + marks.len()].copy_from_slice(marks);
            }
            image_marks
        });

        let mut mrope_positions: Vec<i32> = Vec::new();
        if self.states_mrope {
            mrope_positions = vec![0i32; rows as usize * 3];
            for row in composition.lanes() {
                let stated = media_of[row.source as usize]
                    .map(|shot| shot.token_positions)
                    .filter(|stream| !stream.is_empty());
                let at = row.row_offset as usize * 3;
                match stated {
                    Some(stream) => {
                        mrope_positions[at..at + stream.len()].copy_from_slice(stream);
                    }
                    None => {
                        for i in 0..row.rows as usize {
                            let p = stated_rows[row.row_offset as usize + i];
                            mrope_positions[at + 3 * i] = p;
                            mrope_positions[at + 3 * i + 1] = p;
                            mrope_positions[at + 3 * i + 2] = p;
                        }
                    }
                }
            }
        }

        let rs_replay: Vec<i32> = rs_plans.iter().map(|plan| plan.replay as i32).collect();
        let rs_commit: Vec<i32> = rs_plans.iter().map(|plan| plan.commit as i32).collect();
        // The staged rs table: every lane's header, then its carried
        // tokens and its buffer pages. A fire carries no more rows than the
        // widest bucket's tokens, the most the runtime lets one carry.
        // A beam lane's pages resolve through its list (`prim/carry.slang`):
        // the table names neither its rows nor its pages.
        let rs_beam: Vec<bool> = {
            let mut beamed = vec![false; rs_plans.len()];
            for (source, group) in beam_of.iter().enumerate() {
                if group.is_some()
                    && let Some(Some(at)) = rs_header_of.get(source)
                    && let Some(flag) = beamed.get_mut(*at)
                {
                    *flag = true;
                }
            }
            beamed
        };
        // The staged rs table: every lane's header, then the carried tokens
        // of a lane whose rows are not one run and the pages of a lane that
        // is no beam's. A fire is refused only where that is past the table
        // the load laid (`inputs::rs_carry_ints`), never by its rows alone:
        // a lane carrying one run of rows takes a span.
        let rs_carry = if rs_active {
            let page_tokens = self
                .rs_buffers
                .as_ref()
                .map_or(1, crate::rs::Buffers::page_tokens);
            let table = carry_table(&rs_plans, page_tokens, &rs_beam)?;
            let laid = self
                .inputs
                .first()
                .map_or(0, |store| store.laid().rs_table_ints().0);
            if table.len() as u64 > laid {
                return Err(Fault::Ceiling {
                    what: "ints of the staged rs table a fire's buffered rows take (a header \
                           a lane, a non-beam lane's pages, a scattered lane's tokens)",
                    need: table.len() as u64,
                    have: laid,
                });
            }
            let beamed: u32 = rs_plans
                .iter()
                .zip(&rs_beam)
                .filter(|(_, beamed)| **beamed)
                .map(|(plan, _)| plan.replay)
                .sum();
            if beamed > self.budget().max_tokens {
                tracing::debug!(
                    replayed = beamed,
                    widest = self.budget().max_tokens,
                    "beam lanes replay past the widest bucket's rows, resolved through their lists"
                );
            }
            Some(table)
        } else {
            None
        };
        // The beam groups' folds (§11.3): a lane each of a table of their
        // own, ordered by their group's first lane in the fire: its rows the
        // shared ones (`from..to`, buffer tokens), its pages its set's from
        // the buffer's base (resolved over beam 0's list by the head step),
        // all committed, no own row; and each one's record.
        group_folds.sort_by_key(|fold| rs_header_of.get(fold.lane).copied().flatten());
        let mut fold_table: Vec<i32> = Vec::new();
        let mut fold_slots: Vec<i32> = Vec::new();
        let mut fold_lanes: Vec<u32> = Vec::with_capacity(group_folds.len());
        // Per group: where its fold's pages lie in the table, and how many.
        let mut fold_pages: Vec<Option<(u32, u32)>> = vec![None; beams.len()];
        for fold in &group_folds {
            tracing::debug!(
                lane = fold.lane,
                from = fold.from,
                to = fold.to,
                "a beam group's set folds the rows its live beams share (§11.3)"
            );
        }
        if !group_folds.is_empty() {
            let tokens = self
                .rs_buffers
                .as_ref()
                .map(crate::rs::Buffers::page_tokens)
                .ok_or_else(|| {
                    program(
                        "serve::beams",
                        "a beam group folds its set on a load that buffers no rs rows".to_string(),
                    )
                })?
                .max(1);
            let header = crate::inputs::FOLD_HEADER as usize;
            fold_table.resize(group_folds.len() * header, 0);
            let int = |n: u64| {
                i32::try_from(n).map_err(|_| Fault::Ceiling {
                    what: "an entry of a beam fold's table",
                    need: n,
                    have: i32::MAX as u64,
                })
            };
            for (at, fold) in group_folds.iter().enumerate() {
                let (from, to) = (fold.from - fold.base, fold.to - fold.base);
                let h = at * header;
                fold_table[h] = -1;
                fold_table[h + 1] = int(u64::from(to - from))?;
                // Its rows one run of the set's buffer, resolved over beam 0's
                // list from its record (`prim/carry.slang`).
                fold_table[h + 2] = -int(u64::from(from))? - 1;
                let entries = to.div_ceil(tokens);
                let pages = fold.pages.get(..entries as usize).ok_or_else(|| {
                    program(
                        "serve::beams",
                        format!(
                            "lane {}'s beam group folds its set to slot {} past its buffer's {} \
                             pages",
                            fold.lane,
                            fold.to,
                            fold.pages.len()
                        ),
                    )
                })?;
                let _ = pages;
                fold_table[h + 3] = -int(fold_table.len() as u64)? - 1;
                if let Some(group) = beam_of.get(fold.lane).copied().flatten() {
                    fold_pages[group] =
                        Some((u32::try_from(fold_table.len()).unwrap_or(u32::MAX), entries));
                }
                fold_table.extend([0i32; RESOLVE_INTS]);
                fold_table[h + 4] = int(u64::from(to - from))?;
                if fold.record.len() != self.pools.pieces() as usize {
                    return Err(program(
                        "serve::beams",
                        format!(
                            "lane {}'s beam group's record holds {} piece(s) of the load's {}",
                            fold.lane,
                            fold.record.len(),
                            self.pools.pieces()
                        ),
                    ));
                }
                fold_slots.extend_from_slice(&fold.record);
                fold_lanes.push(
                    rs_header_of
                        .get(fold.lane)
                        .copied()
                        .flatten()
                        .and_then(|lane| u32::try_from(lane).ok())
                        .unwrap_or(u32::MAX),
                );
            }
        }
        let planned = if beams.is_empty() {
            None
        } else {
            let header = |lane: usize| {
                let at = (*rs_header_of.get(lane)?)?;
                Some((at, rs_carried.get(at).copied().unwrap_or(false)))
            };
            let set = |lane: usize| {
                rs_set_of
                    .get(lane)?
                    .as_ref()
                    .map(|(base, pages)| (*base, pages.as_slice()))
            };
            Some(self.plan_beams(
                arm,
                beams,
                &geometries,
                &seats,
                &seat_of,
                rs_carry.as_deref().map(|table| {
                    (
                        table,
                        &header as &dyn Fn(usize) -> _,
                        &set as &dyn Fn(usize) -> _,
                    )
                }),
                &fold_pages,
            )?)
        };

        let (group_of_lane, packings) = if self.feeds.selections.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let facts: Vec<poem_exec::fire::LaneFacts> = lanes
                .iter()
                .map(|seated| poem_exec::fire::LaneFacts {
                    group: seated.group,
                })
                .collect();
            let group_of_lane = poem_exec::fire::group_of_lane(composition.lanes(), &facts);
            let mut packings = Vec::with_capacity(self.feeds.selections.len());
            let boxes = |source: u32| {
                (clips_of.get(source as usize).copied().flatten())
                    .map_or_else(Vec::new, |clips| clips.boxes.to_vec())
            };
            (self.feeds.check_clips(composition.lanes(), &boxes))
                .map_err(|fault| Fault::from(poem_exec::Error::Fire(fault)))?;
            for &key in &self.feeds.selections {
                packings.push(
                    poem_exec::fire::pack(key, composition.lanes(), &group_of_lane, rows, &boxes)
                        .map_err(|fault| Fault::from(poem_exec::Error::Fire(fault)))?,
                );
            }
            (group_of_lane, packings)
        };
        let group_masks =
            self.group_masks_of(lanes, &composition, &group_of_lane, &packings, &clips_of)?;
        // A fire carrying no clip: a lane of a class that reads a clip's own
        // grid or rows is refused by name; token rows that read their cells
        // off the token grid read one clip of no rows (as CUDA stages it),
        // where every row is a token's.
        let (empty_clip, empty_slots) = ([0i32; 4], vec![-1; self.pools.pieces().max(1) as usize]);
        let unclipped = if composition.clips() > 0 {
            None
        } else {
            if let Some((row, value)) = (composition.lanes().iter())
                .find_map(|row| Some((row, self.clip_reads[row.class as usize]?)))
            {
                return Err(Fault::Program {
                    at: "serve::voxels",
                    why: format!(
                        "lane {} is of class {}, which reads value {value} of a clip's own grid \
                         or rows, and no lane of this fire carries a clip",
                        row.source, row.class
                    ),
                });
            }
            self.always_binds_clips()
                .then_some(crate::inputs::VoxelFire {
                    grid: &empty_clip,
                    token_grid: &empty_clip,
                    slots: &empty_slots,
                    inputs: &[],
                    payloads: &[],
                })
        };
        if composition.clips() > 0 {
            assert!(
                self.voxel_seat.is_some(),
                "a clip fire is refused without a voxel seat"
            );
            let tokened = self.token_patches.iter().any(Option::is_some);
            for &(lane, row, tile) in &clipped {
                let record = &own_records[lane];
                let patch = self.token_patches[row.class as usize];
                let mut token_row = row.row_offset;
                for boxed in tile.boxes {
                    voxel_slots.extend_from_slice(record);
                    match patch {
                        Some(p) => {
                            token_row = token_cell(&mut voxel_token_grid, *boxed, p, token_row)
                                .ok_or_else(|| token_refusal(row.source))?;
                        }
                        // (a clip of no token rows keeps its place among
                        // those that have some)
                        None if tokened => voxel_token_grid.extend([0; 4]),
                        None => {}
                    }
                }
                if patch.is_some() && token_row > row.row_offset + row.rows {
                    return Err(token_refusal(row.source));
                }
                // Each voxel input a host record lays, in its own rows at
                // its own width and element.
                for shot in shots_of[row.source as usize]
                    .iter()
                    .filter(|t| !t.payload.is_empty())
                {
                    let Some(k) =
                        (self.voxel_inputs.iter()).position(|input| input.id == shot.input)
                    else {
                        return Err(program(
                            "serve::prepare",
                            format!(
                                "lane {} lays voxel input {}, which the plan does not read",
                                row.source, shot.input
                            ),
                        ));
                    };
                    let row_bytes = self.voxel_inputs[k].row_bytes();
                    let payload = &mut voxel_payloads[k];
                    if payload.is_empty() {
                        *payload =
                            vec![0u8; composition.voxel_rows() as usize * row_bytes as usize];
                    }
                    let at = u64::from(row.voxel_offset) * row_bytes;
                    let end = at + shot.payload.len() as u64;
                    if end > payload.len() as u64 {
                        return Err(Fault::Ceiling {
                            what: "voxel payload bytes",
                            need: end,
                            have: payload.len() as u64,
                        });
                    }
                    payload[at as usize..end as usize].copy_from_slice(shot.payload);
                }
            }
        }
        let packing_fires: Vec<crate::inputs::PackingFire<'_>> = packings
            .iter()
            .map(|packed| crate::inputs::PackingFire {
                group_indptr: &packed.group_indptr,
                lane_indptr: &packed.lane_indptr,
                lane_bounds: &packed.lane_bounds,
                permutation: &packed.permutation,
            })
            .collect();

        // Each capturing lane's rows by their bases in the score room's
        // key and page rows ([`crate::arena::Span::slots`] binds them).
        let capture_table = self.span.capture().map_or_else(Vec::new, |rows| {
            scored.table(&indptr_host, rows.keys, rows.pages)
        });
        let bound = self.inputs[arm].write(
            &self.handles,
            &crate::inputs::Fire {
                tokens: &tokens,
                positions: &positions,
                rotations: &rotations,
                readout_rows: &readout_rows,
                windows: &boundaries,
                slot_ids: &slot_ids,
                slot_of_row: &slot_of_row,
                rs_replay: rs_active.then_some(rs_replay.as_slice()),
                rs_commit: rs_active.then_some(rs_commit.as_slice()),
                rs_carry: rs_carry.as_deref(),
                rs_folds: (!fold_lanes.is_empty())
                    .then_some((fold_table.as_slice(), fold_slots.as_slice())),
                request_of_token: &request_of_token,
                adapter_routes: any_adapter.then_some(adapter_routes.as_slice()),
                image_marks: image_marks.as_deref(),
                page_tables: &geometries,
                mask: staged.as_ref(),
                spans: &spans,
                lasts: &lasts,
                patches: (patch_rows > 0).then_some(crate::inputs::PatchFire {
                    payload: &patch_payload,
                    segments: &patch_segments,
                    routes: &patch_routes,
                    positions: &patch_positions,
                    grids: &patch_grids,
                    places: &patch_places,
                    runs: &run_segments,
                }),
                mrope_positions: self.states_mrope.then_some(mrope_positions.as_slice()),
                group_of_lane: &group_of_lane,
                packings: &packing_fires,
                voxels: if composition.clips() > 0 {
                    Some(crate::inputs::VoxelFire {
                        grid: &voxel_grid,
                        token_grid: &voxel_token_grid,
                        slots: &voxel_slots,
                        inputs: &voxel_ids,
                        payloads: &voxel_payloads,
                    })
                } else {
                    unclipped
                },
                capture: &capture_table,
                ring_lanes: ring.as_ref().map_or(&[], |staged| staged.lanes.as_slice()),
                ring_jobs: ring.as_ref().map_or(&[], |staged| staged.jobs.as_slice()),
                ring_layers: &ring_layers,
            },
        )?;
        if let Some(planned) = &planned {
            for (at, words) in &planned.writes {
                self.inputs[arm].write_words(*at, words)?;
            }
        }
        let group_masks =
            self.inputs[arm].stage_group_masks(&self.device, &self.handles, &group_masks)?;
        windows.bind(&self.handles, bound.windows)?;
        let input_copies = self.feed_inputs(arm, &composition, lanes, &shots_of)?;
        let mut merge_lands: Vec<MergeLand> = Vec::new();
        for (at_lane, row) in composition.lanes().iter().enumerate() {
            let seated = &lanes[row.source as usize];
            for merged in &self.feeds.merged {
                if !merged.select.holds(row.word) {
                    continue;
                }
                let fed = seated
                    .inputs
                    .iter()
                    .any(|(feed, _)| feed.id == merged.seat.id);
                merge_lands.push(MergeLand {
                    merge: merged.merge,
                    seat: merged.seat,
                    first: if merged.seat.per_lane() {
                        at_lane as u32
                    } else {
                        row.row_offset
                    },
                    rows: if merged.seat.per_lane() { 1 } else { row.rows },
                    fed,
                });
            }
        }

        // A fire's capturing lanes' rows lie in the score room of its first
        // capturing lane's pair, laid for the most lanes a fire carries.
        let room = composition
            .lanes()
            .iter()
            .enumerate()
            .filter(|&(lane, _)| {
                scored
                    .row(u32::try_from(lane).unwrap_or(u32::MAX))
                    .is_some()
            })
            .find_map(|(_, row)| lanes[row.source as usize].scores)
            .map(|cell| (&cell.buffer, cell.at, cell.bytes));
        let score_room = room.map(|(buffer, at, _)| (buffer.clone(), at));
        // A naming walk fires nothing: its capturing classes' rows bind the
        // span's buffer, which no kernel writes.
        let named = match (room, B::NAMES) {
            (None, true) => Some(self.span.buffer()?),
            _ => None,
        };
        let room = room.or(named.map(|buffer| (buffer, 0, u64::MAX)));
        let slots = self
            .span
            .slots(&self.handles, rung, fire_rows, scored, room)?;
        if B::NAMES || self.arming || cfg!(debug_assertions) {
            use poem_exec::fire::{cells, reach::Readouts};
            cells::Fire {
                trace: &self.trace,
                compiled: &self.compiled,
                lanes: composition.lanes(),
                laid: &self.laid,
                read_out: Readouts {
                    bounds: &readout_indptr,
                    every: u32::try_from(readouts).unwrap_or(u32::MAX),
                },
                clips: &clip_starts,
                place: &|id| {
                    let slot = (*slots.0.get(id.0 as usize)?)?;
                    Some(cells::Place {
                        buffer: 0,
                        first: self.handles.get(slot.buf)?.offset(),
                        row_bytes: u64::from(slot.width)
                            * poem_compiler::arena::elem_bytes(slot.dtype)?,
                        rows: slot.rows,
                    })
                },
                windows: &|region| {
                    let runs = 0..windows.runs(region);
                    runs.map(|run| &**windows.at(region, run)).collect()
                },
            }
            .check()
            .map_err(|why| program("fire::cells", why))?;
        }
        self.last_capture = self.capture_rows(&composition, &slots);
        let below = self.carve_below(rung)?;
        let caches = self.pools.table(
            &self.handles,
            &self.inputs[arm].seats(&self.handles, &bound, pages, rows, lane_count),
            below,
        )?;

        let mut geometry = Vec::with_capacity(self.page_tables);
        for table in 0..self.page_tables {
            let seat = bound.page_tables[table];
            geometry.push(CacheGeometry {
                indptr: Some(seat.indptr),
                indices: Some(seat.indices),
                seq_lens: None,
                last_page_len: Some(seat.last_page_len),
                kv_len: Some(seat.kv_len),
                row_valid: Some(bound.row_valid),

                request_of_token: Some(bound.request_of_token),
                write_page: Some(seat.write_page),
                write_offset: Some(seat.write_offset),
            });
        }
        // The snapshot table, where a lane snapshots: in a buffer of the
        // shell's, rewritten once every fire that might read it has landed.
        let rs_snaps = if lanes.iter().any(|seated| !seated.rs_snapshots.is_empty()) {
            let table: Vec<u8> = snap_entries
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            self.drain()?;
            let bytes = table.len() as u64;
            let held = self.snaps.as_mut().ok_or_else(|| {
                program(
                    "serve::rs",
                    "a lane snapshots its recurrent state, and the load laid no snapshot table: its trace lands none".into(),
                )
            })?;
            if held.bytes() < bytes {
                return Err(program(
                    "serve::rs",
                    format!(
                        "a fire's snapshot table takes {bytes} bytes, where the load laid {} for the most lanes a fire seats",
                        held.bytes()
                    ),
                ));
            }
            held.write(0, &table)?;
            // Bound whole, as laid: every fire's table binds the one view.
            let whole = held.bytes();
            let handle = self.handles.bind(held, 0, whole)?;
            Some(crate::kernels_slang::Tensor::new(
                handle,
                crate::inputs::count("table ints", whole / 4)?,
                1,
                Dtype::I32,
            ))
        } else {
            None
        };
        let patch_seats = bound.patches;
        // The rows a gather of the fire's token ids reads of a block no slot
        // holds are laid in the arm's stage now, where the fire binds buffers
        // that stand across fires and records; else the host hands it the
        // token ids.
        let row_ring = (B::RECORDS
            && feeds.is_empty()
            && !self.row_caches.is_empty()
            && self.row_caches.by_tokens()
            && !windows.gathers())
        .then_some(arm);
        if row_ring.is_some() && !self.row_caches.whole() {
            let host = self.weights.host().ok_or_else(|| Fault::Unbound {
                what: "the host copy of the weight cache's tables".to_string(),
            })?;
            let planes = self.weights.cached_planes(|at| self.row_caches.streams(at));
            self.row_caches.prestage(arm, host, &planes, &tokens)?;
        }
        let bindings = FireBindings {
            rs_snaps,
            row_ring,
            tokens_host: (!B::RECORDS && feeds.is_empty())
                .then(|| std::sync::Arc::from(tokens.as_slice())),
            group_masks,
            tokens: bound.tokens,
            positions: bound.positions,
            rotations: bound.rotations,
            readout_rows: bound.readout_rows,
            readout_indptr,
            clip_starts,
            readouts: u32::try_from(readouts).unwrap_or(u32::MAX),

            adapter_routes: bound.adapter_routes,
            image_marks: bound.image_marks,

            patches: patch_seats.map(|seats| seats.patches),
            patch_segments: patch_seats.map(|seats| seats.segments),
            patch_routes: patch_seats.map(|seats| seats.routes),
            patch_positions: patch_seats.map(|seats| seats.positions),

            patch_grids: patch_seats.map(|seats| seats.grids),

            patch_places: patch_seats.map(|seats| seats.places),

            run_segments: patch_seats.map(|seats| seats.runs),

            mrope_positions: bound.mrope_positions,
            geometry,
            window_tables: self.pools.window_tables(),
            // The fold's grid a rung's: its own rows and as many carried.
            ring_jobs: bound.ring_jobs.map(|(jobs, most)| {
                (
                    jobs,
                    most.min(crate::ring::most_jobs(
                        self.span.rung_tokens(rung),
                        self.span.rung_tokens(rung),
                    )),
                )
            }),
            tables: FireTables {
                request_of_token: bound.request_of_token,
                mask: bound.mask,
                mask_words: bound.mask_words,
                spans: bound.spans,
                lasts: bound.lasts,
            },

            group_of_lane: bound.group_of_lane,
            packings: self
                .feeds
                .selections
                .iter()
                .copied()
                .zip(bound.packings.iter().copied())
                .collect(),
            inputs: bound.inputs,
            voxels: bound.voxels,
            capture: bound.capture,
            rs: if rs_active {
                let (Some(layout), Some(buffers), Some(held)) =
                    (&self.rs_layout, &self.rs_buffers, &self.rs_held)
                else {
                    return Err(Fault::Unbound {
                        what: "the recurrent seat of a fire whose plan buffers nothing".to_string(),
                    });
                };
                let (Some(replay), Some(commit), Some(carry)) =
                    (bound.rs_replay, bound.rs_commit, bound.rs_carry)
                else {
                    return Err(Fault::Unbound {
                        what: "the recurrent seat's per-lane tables".to_string(),
                    });
                };

                #[allow(clippy::arc_with_non_send_sync)]
                let seat = std::sync::Arc::new(crate::rs::Seat::mint(
                    &self.handles,
                    layout,
                    buffers,
                    [
                        self.pools
                            .segments_below(&self.handles, self.carve_below(rung)?)?,
                        self.pools.segments(&self.handles)?,
                    ],
                    (self.device.pool_segments() == 1)
                        .then(|| self.pools.segment_buffers().first().map(|b| b.slab_id()))
                        .flatten(),
                    held,
                    rs_plans,
                    rs_carried,
                    replay,
                    commit,
                    carry,
                    bound.slot_ids,
                    rows_ext,
                    bound.rs_folds.map(|(table, slots)| crate::rs::Folds {
                        table,
                        slots,
                        count: u32::try_from(fold_lanes.len()).unwrap_or(u32::MAX),
                    }),
                    fold_lanes,
                    self.budgets.tokens.max_lanes,
                    self.span.rung_tokens(rung),
                )?);
                Some(seat)
            } else {
                None
            },
        };

        // The step's own completion carries its reports; a step another
        // pass reports leaves them for that pass.
        if let Some(done) = done.as_mut() {
            done.wrote = std::mem::take(&mut wrote);
        }
        Ok(Prepared {
            lanes,
            score_room,
            done,
            wrote,
            left: merged(left),
            beginning: if self.pools.has_state() {
                beginning
            } else {
                Vec::new()
            },
            feeds,
            fed_lanes,
            fed_check: None,
            input_copies,
            merge_lands,
            classes: composition
                .lanes()
                .iter()
                .map(|row| row.class as usize)
                .collect(),
            rows: composition.lanes().to_vec(),
            arm,
            readout_rows,
            readout_layout,
            descriptor,
            seats,
            kv_less,
            tables,
            windows,
            slots,
            rung,
            caches,
            bindings,
            demand,
            guests,
            beam_faults: planned
                .as_ref()
                .map_or_else(Vec::new, |planned| planned.faults.clone()),
            beam_commons: planned
                .as_ref()
                .map_or_else(Vec::new, |planned| planned.commons.clone()),
            beams: planned,
            beam_tail: None,
        })
    }

    /// The fire's windowed lanes staged for the ring kernels at rung
    /// `rung`: each lane's rows in fire slots of the rung's own, from a
    /// slot's first row; `None` where the load has no windowed rows.
    fn stage_rings(
        &self,
        seats: &[crate::ring::Seat],
        slot_ids: &[i32],
        rung: usize,
    ) -> Result<Option<crate::ring::Staged>> {
        let Some((rows, _)) = self.pools.rings() else {
            return Ok(None);
        };
        let tokens = self.pools.paging().page_size.max(1);
        let (at, held) = self.span.fire_slots(rung)?;
        let wants: Vec<u32> = seats
            .iter()
            .map(|seat| seat.rows.div_ceil(tokens))
            .collect();
        let need: u32 = wants.iter().sum();
        if need > held {
            return Err(Fault::Ceiling {
                what: "fire slots of the fire's own windowed rows",
                need: u64::from(need),
                have: u64::from(held),
            });
        }
        let units = self.pools.fire_units(at, need)?;
        let mut from = 0usize;
        let mut owned = Vec::with_capacity(seats.len());
        for want in &wants {
            owned.push(&units[from..from + *want as usize]);
            from += *want as usize;
        }
        let pieces = self.pools.pieces() as usize;
        let lanes: Vec<crate::ring::Lane<'_>> = seats
            .iter()
            .zip(owned)
            .map(|(seat, fire)| {
                let at = seat.record as usize * pieces;
                seat.with(fire, slot_ids.get(at..at + pieces).unwrap_or(&[]))
            })
            .collect();
        crate::ring::stage(&lanes, tokens, rows, &self.pools.windows()).map(Some)
    }

    /// Where a fire at rung `rung` binds the pool's last segment up to: its
    /// carve's start past its fire slots (which lie first there,
    /// `Span::with_fire_slots`), on a device whose pool is one segment, so the pool's
    /// binding holds the state and none of the fire's activations (a
    /// browser's WebGPU refuses two views of one buffer that overlap); the
    /// whole segment elsewhere, as it serves.
    fn carve_below(&self, rung: usize) -> Result<Option<u64>> {
        use crate::backend::Context as _;
        if self.device.pool_segments() == 1 {
            self.span.arena_start(rung).map(Some)
        } else {
            Ok(None)
        }
    }

    fn walk_once(&self, p: &Prepared<'_, B>, keep: bool, split: bool) -> Result<Walked<B>> {
        let place = At::new();
        self.walk_with(p, keep, split, false, &place, &mut Cursor::new(&place))
    }

    /// A walk of `p` into a fill frame ([`Serve::fill_frame`]): what it lays
    /// and what its commands would carry, nothing recorded.
    fn walk_fill(&self, p: &Prepared<'_, B>) -> Result<Walked<B>> {
        let place = At::new();
        let frame = B::fill_frame(&self.device, p.arm)?;
        self.walk_into(
            frame,
            p,
            false,
            false,
            true,
            &place,
            &mut Cursor::new(&place),
        )
    }

    /// Lays `prepared`'s fill of the armed family whose kernels it runs
    /// from a lay-only pass ([`Serve::lay_frame`]): the fire's dispatch
    /// arguments and group counts, and its readout copies, computed on the
    /// host from its own rows and reads, with nothing bound, hashed,
    /// recorded or built. Whether a family took it.
    fn lay_once(&mut self, prepared: &mut Prepared<'_, B>) -> Result<bool> {
        self.windows_unlaid = false;
        let Some(frame) = B::lay_frame(&self.device, prepared.arm)? else {
            return Ok(false);
        };
        let at = crate::Instant::now();
        // What the pass mints goes again after it; the fire's own staged
        // rows stand, for a walk of it the pass fills no family for.
        let mark = self.handles.len();
        let place = At::new();
        let walked = self.walk_into(
            frame,
            prepared,
            false,
            false,
            true,
            &place,
            &mut Cursor::new(&place),
        );
        let walked = match walked {
            Ok(walked) => walked,
            Err(fault) => {
                self.handles.rewind_to(mark);
                return Err(fault);
            }
        };
        let mut frame = walked.frame.expect("the walk opened a frame");
        let laid = self.readout_copies(prepared).and_then(|(layout, regions)| {
            for (from, list, most) in &regions {
                frame.copy_rows(from, &self.readout[prepared.arm], list, *most)?;
            }
            self.copy_pixels(&mut frame, prepared)?;
            Ok(layout)
        });
        self.handles.rewind_to(mark);
        let layout = laid?;
        let filled = B::lay_fill(self, frame, prepared, &layout, walked.launches)?;
        if self.arming {
            self.lay_walk_ns = self
                .lay_walk_ns
                .saturating_add(at.elapsed().as_nanos() as u64);
        }
        if filled && self.arming {
            self.laid_walk += 1;
        } else if filled {
            let ns = at.elapsed().as_nanos() as u64;
            self.lay_ns = self.lay_ns.saturating_add(ns);
            self.laid_at_first_fire += 1;
            tracing::info!(
                rung = prepared.rung,
                rows = ?prepared.seats.iter().map(|seat| seat.rows).collect::<Vec<_>>(),
                us = ns / 1000,
                "a lay-only pass laid a fire's fill of its armed family (counted \
                 laid_at_first_fire)"
            );
        }
        Ok(filled)
    }

    /// Fills an armed body for `prepared`'s shape from a walk that records
    /// nothing ([`Plan::Fill`]): the walk, the fire's readout copies and its
    /// pixels laid in a fill frame, and the backend's fill from what they
    /// laid. Whether an armed body took it.
    fn fill_once(&mut self, prepared: &mut Prepared<'_, B>) -> Result<bool> {
        // A fill that finds no family leaves the fire's own staged rows
        // standing: an arm walk's walks again to record one, a serving fire's
        // walks eagerly, and each reads the handles the fire bound.
        let mark = self.handles.len();
        let rewind = |handles: &Handles<B>| handles.rewind_to(mark);
        let walked = self.walk_fill(prepared);
        let walked = match walked {
            Ok(walked) => walked,
            Err(fault) => {
                rewind(&self.handles);
                return Err(fault);
            }
        };
        let mut frame = walked.frame.expect("the walk opened a frame");
        let laid = self.readout_copies(prepared).and_then(|(layout, regions)| {
            for (from, list, most) in &regions {
                frame.copy_rows(from, &self.readout[prepared.arm], list, *most)?;
            }
            self.copy_pixels(&mut frame, prepared)?;
            Ok(layout)
        });
        rewind(&self.handles);
        let layout = laid?;
        B::fill(self, frame, prepared, &layout, walked.launches, walked.cuts)
    }

    /// A serving fire whose walk matched no armed body and which the load
    /// did not state eager (`why`): a bug under the capture rule. Named
    /// once a kind; refused by name in a debug build; walked eagerly, never
    /// recorded, in a release one, and counted ([`engine::live::Tally::Unrecorded`]).
    fn unarmed(&mut self, prepared: &Prepared<'_, B>, why: &str) -> Result<Plan<B>> {
        let rows: Vec<u32> = prepared.seats.iter().map(|seat| seat.rows).collect();
        let what = format!(
            "a serving fire of {} lane(s), rows {:?}, classes {:?}, rung {}, on arm {}: {why}",
            rows.len(),
            rows,
            prepared.descriptor.classes,
            prepared.rung,
            prepared.arm,
        );
        if cfg!(debug_assertions) && self.serving {
            return Err(Fault::Unbound {
                what: format!(
                    "{what}; the load armed no body for it and stated it no eager fire (the \
                     capture rule: no recording while serving)"
                ),
            });
        }
        let kind = format!("{:?} {}", prepared.descriptor.classes, prepared.rung);
        if self.unarmed_named.insert(kind) {
            tracing::warn!(
                "{what}: the load armed no body for it and stated it no eager fire; walked \
                 eagerly, never recorded"
            );
        }
        Ok(Plan::Walk {
            keep: None,
            split: false,
        })
    }

    /// [`Shell::walk_once`] with the walk's sink the caller's: `cursor` moves
    /// `place`, which the walk's dispatches read.
    fn walk_with<S: poem_exec::fire::Sink>(
        &self,
        p: &Prepared<'_, B>,
        keep: bool,
        split: bool,
        bind_only: bool,
        place: &At,
        cursor: &mut S,
    ) -> Result<Walked<B>> {
        let frame = if bind_only {
            B::bind_frame(&self.device)?
        } else if self.arm_filled {
            B::fill_frame(&self.device, p.arm)?
        } else {
            B::walk_frame(&self.device, keep, self.stamps.get(p.arm))?
        };
        let dry = bind_only || self.arming || self.arm_filled;
        self.walk_into(frame, p, split, bind_only, dry, place, cursor)
    }

    /// [`Shell::walk_with`] into `frame`, opened by the caller.
    #[allow(clippy::too_many_arguments)]
    fn walk_into<S: poem_exec::fire::Sink>(
        &self,
        frame: B::Frame,
        p: &Prepared<'_, B>,
        split: bool,
        bind_only: bool,
        dry: bool,
        place: &At,
        cursor: &mut S,
    ) -> Result<Walked<B>> {
        let mut frame = Some(frame);
        self.land_merges(frame.as_mut().expect("just opened"), p)?;
        if !B::RECORDS
            && !bind_only
            && let Some(planned) = p.beams.as_ref().filter(|planned| !planned.is_empty())
        {
            self.run_beams(frame.as_mut().expect("just opened"), p.arm, planned)?;
        }
        // The sink borrows the frame, which leaves in `Walked`, so it ends
        // with this block.
        let cuts = {
            let sink = Encoded(B::sink(
                &self.device,
                frame.as_ref().expect("the walk opened a frame"),
                &self.pipelines,
                &self.handles,
            ));
            let mut run = Run::new(
                &sink,
                &self.handles,
                &self.trace.values,
                &self.trace.nodes,
                self.weights.table(),
                &p.slots,
                &p.caches,
                p.bindings.clone(),
                &p.windows,
                place,
                self.span.scratch(p.rung)?,
                self.weights.hashes(),
                &self.tuning,
                self.tier,
                &self.dense,
                self.weights.gathered(),
                self.weights.host(),
            )
            .with_laid(&self.laid)
            .with_stages(!dry && !self.arming)
            .with_cache(
                &self.row_caches,
                &self.expert_caches,
                self.weights.cached_planes(|at| {
                    self.row_caches.streams(at) || self.expert_caches.streams(at)
                }),
                self.pools
                    .segments_below(&self.handles, self.carve_below(p.rung)?)?,
            );
            #[cfg(not(target_arch = "wasm32"))]
            {
                run = run.with_host_comm(if B::NAMES {
                    crate::run::HostCommMode::DryNoOp
                } else {
                    match self.host_comm.as_deref() {
                        None => crate::run::HostCommMode::Disabled,
                        Some(_) if dry => crate::run::HostCommMode::DryNoOp,
                        Some(hc) => crate::run::HostCommMode::Live(hc),
                    }
                });
            }
            #[cfg(target_arch = "wasm32")]
            let _ = dry;
            if split {
                run.flush_between_layers(p.done.as_ref().map(|done| done.at), self.split_layers);
            }
            walk(
                &self.trace,
                &self.compiled,
                &p.descriptor,
                &mut run,
                cursor,
                Filter::default(),
            )?;
            run.fold_rings()?;
            (run.take_cuts(), run.take_picks())
        };
        let (cuts, picks) = cuts;

        let launches = (0..self.compiled.template().len() as u32)
            .map(|region| p.windows.runs(region).max(1))
            .sum();
        Ok(Walked {
            frame,
            launches,
            cuts,
            picks,
        })
    }

    /// Moves each seat-addressed lane's held rows past `p`'s, and leaves
    /// each record where `p`'s folds put it. Only a step that went to the
    /// device does either, so this takes the submit's own `airborne`: a
    /// step whose submit failed fired nothing, and its records and seats
    /// stand where it found them.
    pub fn advance(&mut self, p: &Prepared<'_, B>, _airborne: &B::Pending) {
        for (pieces, at) in &p.left {
            self.pools.leave_frozen(pieces, *at);
        }
        for ((seat, table), kv_less) in p.seats.iter().zip(&p.tables).zip(&p.kv_less) {
            if table.is_empty()
                && !kv_less
                && let Some(slot) = self.held.get_mut(seat.slot as usize)
            {
                *slot = seat.have + seat.rows;
            }
        }
    }
}

struct Walked<B: Serve> {
    frame: Option<B::Frame>,

    /// The host step of each segment the walk's expert stages cut.
    cuts: Vec<crate::store::experts::Cut<B>>,

    launches: u32,

    /// The kernels it picked, by class (`Run::take_picks`).
    picks: Vec<String>,
}

/// One lane's VAE clips: each box `[t, h, w]` and the voxel rows they hold,
/// row-major, at the plan's voxel element.
pub struct Clips<'a> {
    pub lane: u32,
    pub boxes: &'a [[u32; 3]],
    pub payload: &'a [u8],
    /// The voxel input a host `payload` feeds.
    pub input: u32,
}

pub struct StepView<'a, B: Serve> {
    pub lanes: &'a [Seated<'a, B>],

    pub attachments: &'a [Attached],

    pub media: &'a [Media<'a>],

    pub clips: &'a [Clips<'a>],

    /// Each lane's fold as the device counts it, at the lane's index; a
    /// lane past the end has none.
    pub folds: &'a [DeviceFold],

    pub done: Option<Done>,

    pub guests: Option<B::Guests>,

    /// The fire's beam groups (`crate::beam`): each reorders its beams'
    /// page lists on the device ahead of the forward.
    pub beams: &'a [crate::beam::Group<B>],
}

pub struct Prepared<'a, B: Serve> {
    pub lanes: &'a [Seated<'a, B>],
    /// The score room the fire's capturing lanes lay their rows in (its
    /// first capturing lane's pair's): its buffer and byte.
    pub score_room: Option<(B::Buffer, u64)>,
    pub done: Option<Done>,
    /// The fold reports of a step whose completion another pass reports
    /// (`done` is `None`): its lanes' reports, for that pass to carry.
    pub wrote: Vec<engine::KvWrites>,
    /// Where the fire leaves each record it folds
    /// ([`crate::store::frozen`]), kept once the fire is on its way.
    left: Vec<(Vec<u32>, Option<u32>)>,
    /// The record of each lane the fire begins, zeroed on the queue before
    /// the fire ([`Shell::feed`]).
    beginning: Vec<Vec<u32>>,
    feeds: Vec<(u32, &'a DeviceCell<B>)>,
    /// Each device-fed lane: its index among the step's lanes and its row
    /// in the token seat.
    pub fed_lanes: Vec<(u32, u32)>,
    /// The check of what those lanes embedded, where the engine checks it.
    pub fed_check: Option<crate::settle::FedCheck>,
    input_copies: Vec<InputCopy<'a, B>>,
    merge_lands: Vec<MergeLand>,
    classes: Vec<usize>,
    rows: Vec<LaneRow>,
    pub arm: usize,
    readout_rows: Vec<i32>,
    readout_layout: Vec<ReadSpan>,
    pub descriptor: FireDescriptor,
    pub seats: Vec<Seat>,
    kv_less: Vec<bool>,

    tables: Vec<std::borrow::Cow<'a, [u32]>>,
    pub windows: Windows,
    pub slots: SlotTable,
    /// The activation rung the fire takes ([`crate::arena::Span::rung_of`]).
    pub rung: usize,
    pub caches: CacheTable,
    pub bindings: FireBindings,
    demand: Demand,

    pub guests: Option<B::Guests>,

    /// What the fire's beam groups run ahead of its forward
    /// ([`Shell::feed`]), and each beam's fault word, its lane and its
    /// instance, read once the fire lands.
    beams: Option<crate::beam::Planned<'a, B>>,
    pub beam_faults: Vec<(u32, usize, engine::InstanceId)>,
    /// Each beam group's common slot word (§11.3) and its instance.
    pub beam_commons: Vec<(u32, engine::InstanceId)>,
    /// Where the fire's beam fault words land in its readout seat, past its
    /// rows, as the enqueue lays them.
    pub beam_tail: Option<BeamTail>,
}

/// A beam group's fold of one fire (`BEAM-PAGE-LISTS.md` §11.3): its first
/// lane, the slots its set's state is folded over (`from..to`, the rows
/// every live beam shares), its buffer's base and pages (units), and its
/// record as the slot tables state it.
#[derive(Debug, Clone)]
struct GroupFold {
    lane: usize,
    from: u32,
    to: u32,
    base: u32,
    pages: Vec<u32>,
    record: Vec<i32>,
}

/// A fire's beam fault words and common slots in its readout seat, one run
/// of the arm's input store: its first byte there, its first word in the
/// store, and its words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeamTail {
    pub at: u64,
    pub word: u32,
    pub words: u32,
}

impl<B: Serve> PreparedPhase for Prepared<'_, B> {
    fn demand(&self) -> Demand {
        self.demand
    }
}

pub struct Enqueued<'a, B: Serve> {
    pending: B::Pending,
    fed: Option<B::Pending>,
    fed_check: Option<crate::settle::FedCheck>,
    seq: u64,
    arm: usize,

    rows: Vec<ReadSpan>,
    launches: u32,
    pixels: Vec<PixelSpans>,

    step: PhantomData<&'a ()>,
}

impl<B: Serve> EnqueuedPhase for Enqueued<'_, B> {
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

/// The output a capturing lane's page row reads out (`poem`'s finish).
pub const SCORE_PAGES: &str = "attn.scores.pages";

/// `table` of `plan` as the kernels read it. A row the device places holds the
/// page its lane's own has there until then; one written nowhere none, at the
/// row it reads as.
fn staged(plan: &RowPlan, table: &PageTable) -> Result<kv::Geometry> {
    let [write_page, write_offset] = table.written(|row, cell| {
        let lane = plan.lanes[row] as usize;
        let index = plan.index[row].map_or(0, |index| index.0);
        let (page, offset) = (index / table.page_size, index % table.page_size);
        match cell {
            Cell::Device { offset } => {
                let held = table.pages[(table.bounds[lane] + page) as usize];
                [held as i32, offset as i32]
            }
            _ if table.kept[lane] == 0 => [-1, -1],
            _ => [-1, offset as i32],
        }
    })?;
    Ok(kv::Geometry {
        indptr: ints(&table.bounds, "kv page bounds")?,
        indices: ints(&table.pages, "kv pages")?,
        last_page_len: ints(&table.last_page, "a page's rows")?,
        kv_len: ints(&table.kept, "kv rows")?,
        write_page,
        write_offset,
    })
}

/// The table's rows, where each placed lane's start among them (and their
/// end), and the spans.
type ReadoutTable = (Vec<i32>, Vec<u32>, Vec<ReadSpan>);

/// Each lane's host span (at its index) and then a span of every other
/// output its program reads, with the readout table the host spans pick.
/// `gathered(plane)` tells a plane whose table rows the program gathers into
/// rows of their own, in table order.
fn readout_table<B: Serve>(
    composition: &Composition,
    lanes: &[Seated<'_, B>],
    planes: &[ReadoutPlane],
    scored: &Scored,
    host_of: impl Fn(usize) -> Option<usize>,
    gathered: impl Fn(usize) -> bool,
    voxels_of: impl Fn(usize, &LaneRow) -> (u32, u32),
) -> Result<ReadoutTable> {
    let span_of = |plane: usize, first: u32, rows: u32, at: u64, direct: bool, lane: u32| {
        let read = &planes[plane];
        ReadSpan {
            lane,
            first,
            rows,
            plane: u32::try_from(plane).unwrap_or(u32::MAX),
            at,
            width: read.width,
            layers: u32::try_from(read.values.len()).unwrap_or(u32::MAX),
            dtype: read.dtype,
            direct,
            own: false,
            hosted: false,
            seated: false,
            spanned: false,
        }
    };
    // A span is copied into the seat where the host reads it, or where a
    // program reads it there: one a program reads on the device where it
    // lies in the span, as one run (`run`), is copied nowhere.
    let placed = |mut span: ReadSpan, at: &mut u64, hosted: bool, read: bool, run: bool| {
        span.hosted = hosted;
        // Score rows lie in rooms of their own, not the span.
        let in_span = planes[span.plane as usize].captured.is_none();
        span.spanned = !hosted && read && run && in_span && B::READS_SPAN;
        span.seated = hosted || (read && !span.spanned);
        if span.seated {
            span.at = *at;
            *at += span.seat_bytes();
        }
        span
    };
    // Rows the table picks lie as one run where the program gathers them,
    // or where they follow one another; a span of more layers than one
    // lies in as many runs.
    let one_run = |plane: usize, picks: &[i32]| {
        planes[plane].values.len() == 1
            && (gathered(plane) || picks.windows(2).all(|w| w[1] == w[0] + 1))
    };
    let mut table: Vec<i32> = Vec::with_capacity(lanes.len());
    let mut layout: Vec<ReadSpan> = (0..lanes.len()).map(ReadSpan::empty).collect();
    let mut bounds: Vec<u32> = Vec::with_capacity(lanes.len() + 1);
    let mut at = 0u64;
    for row in composition.lanes() {
        bounds.push(u32::try_from(table.len()).unwrap_or(u32::MAX));
        let source = row.source as usize;
        let Some(host) = host_of(row.class as usize) else {
            continue;
        };
        let plane = &planes[host];
        let seated = lanes.get(source);
        let hosts = seated.is_some_and(|seated| seated.hosts);
        // Its program reads the plane at the lane's own rows.
        let read = seated.is_some_and(|seated| {
            seated.reads.iter().any(|name| {
                planes.iter().position(|plane| {
                    plane.output == *name && plane.classes.contains(row.class as usize)
                }) == Some(host)
            })
        });
        let (first, owned) = if plane.voxels {
            voxels_of(host, row)
        } else {
            (row.row_offset, row.rows)
        };
        if owned == 0 {
            continue;
        }
        if plane.voxels {
            layout[source] = placed(
                ReadSpan {
                    own: true,
                    ..span_of(host, first, owned, 0, true, row.source)
                },
                &mut at,
                hosts,
                read,
                plane.values.len() == 1,
            );
            continue;
        }
        let named = lanes.get(source).and_then(|seated| seated.readout);
        if let Some(&at) = named.and_then(|list| list.iter().find(|&&at| at >= owned)) {
            return Err(Fault::Ceiling {
                what: "rows in the lane a readout names",
                need: u64::from(at) + 1,
                have: u64::from(owned),
            });
        }
        // Rows read where they lie, as a voxel plane's are, are no rows of
        // the table, which holds those read out through the readout planes
        // (the rows a head carved at the readouts ceiling gathers).
        if let Some((from, count)) = plane.run(named, owned) {
            layout[source] = placed(
                ReadSpan {
                    own: true,
                    ..span_of(host, first + from, count, 0, true, row.source)
                },
                &mut at,
                hosts,
                read,
                plane.values.len() == 1,
            );
            continue;
        }
        let picks: Vec<u32> = match named {
            Some(list) if !list.is_empty() => list.iter().map(|&at| first + at).collect(),
            _ if plane.seam != Kind::Readout => (first..first + owned).collect(),
            _ => vec![first + owned - 1],
        };
        let rows: Vec<i32> = (picks.iter())
            .map(|&at| i32::try_from(at).unwrap_or(i32::MAX))
            .collect();
        layout[source] = placed(
            ReadSpan {
                own: true,
                ..span_of(
                    host,
                    u32::try_from(table.len()).unwrap_or(u32::MAX),
                    u32::try_from(picks.len()).unwrap_or(u32::MAX),
                    0,
                    false,
                    row.source,
                )
            },
            &mut at,
            hosts,
            read,
            one_run(host, &rows),
        );
        table.extend(
            picks
                .iter()
                .map(|&at| i32::try_from(at).unwrap_or(i32::MAX)),
        );
    }
    bounds.push(u32::try_from(table.len()).unwrap_or(u32::MAX));
    for (lane_row, row) in composition.lanes().iter().enumerate() {
        let source = row.source as usize;
        let class = row.class as usize;
        let host = layout[source];
        let hosts = lanes.get(source).is_some_and(|seated| seated.hosts);
        for name in lanes.get(source).map_or(&[][..], |seated| seated.reads) {
            let Some(index) = planes
                .iter()
                .position(|plane| plane.output == *name && plane.classes.contains(class))
            else {
                continue;
            };
            if host.rows > 0 && host.plane as usize == index {
                continue;
            }
            let plane = &planes[index];
            let (first, rows, direct) = match plane.seam {
                Kind::Readout if host.direct || host.rows == 0 => {
                    return Err(Fault::Unbound {
                        what: format!(
                            "lane {source} reads output `{name}` at its readout rows, and the \
                             lane picks none"
                        ),
                    });
                }
                Kind::Readout => (host.first, host.rows, false),
                Kind::Lane => {
                    let lane = u32::try_from(lane_row).unwrap_or(u32::MAX);
                    // A score row is the lane's among the capturing ones.
                    let first = match plane.captured {
                        None => lane,
                        Some(grain) => {
                            let row = match grain {
                                crate::arena::Grain::Keys => scored.row(lane),
                                crate::arena::Grain::Pages => scored.page_row(lane),
                            };
                            row.ok_or_else(|| Fault::Unbound {
                                what: format!(
                                    "lane {source} reads output `{name}`, a score row its \
                                     fire lays it none of: its class captures no scores"
                                ),
                            })?
                        }
                    };
                    (first, 1, true)
                }
                Kind::Rows if plane.voxels => {
                    let (first, rows) = voxels_of(index, row);
                    (first, rows, true)
                }
                Kind::Rows => (row.row_offset, row.rows, true),
            };
            if rows == 0 {
                continue;
            }
            let span = span_of(index, first, rows, 0, direct, row.source);
            let run = if direct {
                plane.values.len() == 1
            } else {
                let picked = &table[first as usize..(first + rows) as usize];
                one_run(index, picked)
            };
            layout.push(placed(span, &mut at, hosts, true, run));
        }
    }
    Ok((table, bounds, layout))
}

/// The bytes an arm's readout seat takes for a fire of `budget`: the host's
/// read back, at most the fire's readout rows (the runtime's per-fire
/// ceiling, `poem_compiler::arena::readouts_ceiling`: its lanes' rows and
/// their drafts) of the widest readout plane it hosts, beside the fire's
/// tokens of the widest row plane (every row its lanes carry) and its
/// `voxels` of the widest voxel plane, and every lane's score rows beside
/// them; and a row a lane of the widest plane that holds one (an embedding),
/// which a lane's program reads through the seat.
fn readout_seat(
    planes: &[ReadoutPlane],
    budget: &poem_compiler::Budget,
    voxels: u32,
    capture: Option<crate::arena::CaptureRows>,
) -> u64 {
    let readouts = poem_compiler::arena::readouts_ceiling(budget);
    let scored_rows = capture.map_or(0, |rows| {
        u64::from(budget.max_lanes) * (rows.key_bytes() + rows.page_bytes())
    });
    // A fire lays each kind's rows after the other's: the widest readout
    // plane's readouts, the widest row plane's every row its lanes carry
    // (the fire's tokens), the widest voxel plane's voxels, each row of a
    // plane of several layers (a text encoder's hidden layers) once a layer.
    let widest = |kind: fn(&ReadoutPlane) -> bool, rows: u64| {
        planes
            .iter()
            .filter(|plane| kind(plane))
            .map(|plane| {
                let row = (u64::from(plane.width) * elem(plane.dtype)).next_multiple_of(4);
                rows * row * plane.values.len() as u64
            })
            .max()
            .unwrap_or(0)
    };
    widest(
        |plane| plane.hosts() && !plane.voxels && plane.seam != Kind::Rows,
        readouts,
    )
    .saturating_add(widest(
        |plane| plane.hosts() && !plane.voxels && plane.seam == Kind::Rows,
        u64::from(budget.max_tokens),
    ))
    .saturating_add(widest(
        |plane| plane.hosts() && plane.voxels,
        u64::from(voxels),
    ))
    .saturating_add(widest(
        |plane| plane.seam == Kind::Lane && plane.captured.is_none(),
        u64::from(budget.max_lanes),
    ))
    .saturating_add(scored_rows)
    .max(1)
    // (a WebGPU binding is whole words)
    .next_multiple_of(4)
}

/// Lanes' rows of a guest input's seat (zeros where a lane feeds none),
/// landed in the merge's column.
#[derive(Debug, Clone, Copy)]
struct MergeLand {
    merge: ValueId,
    seat: crate::inputs::Seat,
    first: u32,
    rows: u32,
    fed: bool,
}

struct InputCopy<'a, B: GpuApi> {
    cell: &'a DeviceCell<B>,
    at: u64,
    bytes: u64,
    cast: bool,
}

/// A step settled and not yet harvested.
pub struct Flight<B: Serve> {
    pub seq: u64,
    pub arm: usize,
    /// Read back at the landing: the arm is given back once it was.
    pub fed_check: Option<crate::settle::FedCheck>,
    pub rows: Vec<ReadSpan>,
    pub pixels: Vec<PixelSpans>,
    pub api: B::Flight,
    /// Under a stated submit bound, the step's estimate at a ratio of 1,
    /// which its measured device time is read against once it lands
    /// ([`Shell::timed`]).
    pub estimate: Option<crate::submit::Estimated>,
}

impl<B: Serve> engine::frame::Shell for Shell<B> {
    type Step<'a> = StepView<'a, B>;
    type Prepared<'a> = Prepared<'a, B>;
    type Enqueued<'a> = Enqueued<'a, B>;
    type Settled = Landed;
    type Error = Fault;

    fn prepare<'a>(
        &mut self,
        step: StepView<'a, B>,
        prev: Option<&Prepared<'a, B>>,
    ) -> Result<Prepared<'a, B>>
    where
        Self: 'a,
    {
        let _ = prev;
        self.stage(step)
    }

    fn enqueue<'a>(&mut self, mut prepared: Prepared<'a, B>) -> Result<Enqueued<'a, B>>
    where
        Self: 'a,
    {
        let fed = self.feed(&prepared)?;
        let mut need = prepared
            .readout_layout
            .iter()
            .filter(|span| span.seated)
            .map(|span| span.at + span.seat_bytes())
            .max()
            .unwrap_or(0);
        // A fire's beam fault words ride its readout back, past its rows: a
        // backend that reads its seat back through a copy lands them with
        // the rows, no read of the store apart ([`Prepared::beam_tail`]).
        prepared.beam_tail = match self.inputs[prepared.arm].laid().beams() {
            Some(room) if !prepared.beam_faults.is_empty() => {
                // The fault words, then the common slots right past them.
                let words =
                    room.faults.1 + u32::try_from(prepared.beam_commons.len()).unwrap_or(u32::MAX);
                let within = |word: u32| word >= room.faults.0 && word - room.faults.0 < words;
                if !(prepared
                    .beam_faults
                    .iter()
                    .all(|&(word, _, _)| within(word))
                    && prepared.beam_commons.iter().all(|&(word, _)| within(word)))
                {
                    return Err(program(
                        "serve::beams",
                        "a fire's beam fault words and common slots lie apart in its store, \
                         and its readout carries them as one run"
                            .to_string(),
                    ));
                }
                let at = need.next_multiple_of(4);
                need = at + u64::from(words) * 4;
                Some(BeamTail {
                    at,
                    word: room.faults.0,
                    words,
                })
            }
            _ => None,
        };
        if need > self.readout[prepared.arm].bytes() {
            self.readout[prepared.arm] =
                B::Buffer::host(&self.device, need, crate::books::owners::READOUT)?;
            B::grown(self, prepared.arm, need)?;
        }
        // A step past the platform's bound whole walks a layer at a time,
        // never kept nor replayed: a recording replays as one submit.
        let plan = if std::mem::take(&mut self.split_next) {
            Plan::Walk {
                keep: None,
                split: true,
            }
        } else if self.walk_only {
            Plan::Walk {
                keep: None,
                split: false,
            }
        } else if self.armed && !self.arming && B::RECORDS && self.eager_kind(&prepared) {
            // A fire of a kind the load stated eager walks eagerly, laying its
            // block in its arm's as any fire does: a frame opened with none
            // reserves one of its own.
            B::ready_fill(self, &prepared);
            self.eager_next = true;
            Plan::Walk {
                keep: None,
                split: false,
            }
        } else if self.arming && B::RECORDS {
            // An arm walk whose commands a held family's are fills that
            // family (its fill kept before ready, for the serving fires of
            // its shape) and records nothing: a body is recorded once, each
            // composition of it a table of data.
            B::ready_fill(self, &prepared);
            // A composition whose kernels name a family already recorded is
            // laid, not walked: a lay-only pass, its picks the family's.
            self.arm_filled = B::derive_fill(self, &prepared) || self.lay_once(&mut prepared)? || {
                // A pass that laid none took what the plan laid for the next
                // frame: laid again for the fill walk's.
                B::ready_fill(self, &prepared);
                self.fill_once(&mut prepared)?
            };
            B::plan(self, &mut prepared)?
        } else {
            B::plan(self, &mut prepared)?
        };
        // An armed body with no fill for the step's shape fills from a walk
        // that records nothing, then replays.
        let plan = match plan {
            // A fire of an armed family whose fill the walk did not lay
            // (a row count it enumerates no composition of) lays it on the
            // host, once a length.
            Plan::Fill if self.serving && self.lay_once(&mut prepared)? => {
                match B::plan(self, &mut prepared)? {
                    Plan::Fill => self.unarmed(&prepared, "its laid fill replays no body")?,
                    plan => plan,
                }
            }
            // A fire the arm walk left out, whose kernels no family it
            // recorded holds: eager, as stated.
            Plan::Fill
                if self.serving
                    && self.eager_by_rows(prepared.seats.iter().map(|seat| seat.rows).sum()) =>
            {
                B::ready_fill(self, &prepared);
                self.eager_next = true;
                Plan::Walk {
                    keep: None,
                    split: false,
                }
            }
            // A fire whose windows (a class's rows behind lanes of another
            // length) lie where no recorded body's do: no body answers
            // their rows, and none is recorded while serving, so it walks
            // live, counted apart from what the load stated eager.
            Plan::Fill
                if self.serving && !self.arming && std::mem::take(&mut self.windows_unlaid) =>
            {
                B::ready_fill(self, &prepared);
                if !self.walked_for_window_named {
                    self.walked_for_window_named = true;
                    tracing::warn!(
                        classes = ?prepared.descriptor.classes,
                        rows = ?prepared.seats.iter().map(|seat| seat.rows).collect::<Vec<_>>(),
                        rung = prepared.rung,
                        "a serving fire's class windows lie where no body of its kernels was \
                         recorded: it walks live, never recorded (counted walked_for_window; \
                         named once a load)"
                    );
                }
                self.window_walk = true;
                Plan::Walk {
                    keep: None,
                    split: false,
                }
            }
            Plan::Fill => {
                // A lay-only pass that laid no fill took what the plan laid
                // for the next frame: laid again for the fill walk's.
                if self.serving {
                    B::ready_fill(self, &prepared);
                }
                self.filled_in_fire += 1;
                if self.serving {
                    let kind = format!(
                        "{:?} rung {} rows {:?}",
                        prepared.descriptor.classes,
                        prepared.rung,
                        prepared
                            .seats
                            .iter()
                            .map(|seat| seat.rows)
                            .collect::<Vec<_>>()
                    );
                    if self.unarmed_named.insert(kind.clone()) {
                        tracing::warn!(
                            shape = %kind,
                            "a serving fire walked for its fill, which the arm walk laid for                              none of its shape (counted filled_in_fire)"
                        );
                    }
                }
                if self.fill_once(&mut prepared)? {
                    match B::plan(self, &mut prepared)? {
                        Plan::Fill => self.unarmed(&prepared, "its fill replays no body")?,
                        plan => plan,
                    }
                } else {
                    self.unarmed(&prepared, "its walk matches no armed body")?
                }
            }
            plan => plan,
        };
        // How each step went to the device, where a bound is stated: the
        // recording it replayed, or the walk it took (kept to replay, eager,
        // or split in runs of `layers_a_piece` layers).
        if self.submit_bound.is_some() {
            tracing::debug!(
                target: "backend_gpu::api",
                rung = prepared.rung,
                plan = match &plan {
                    Plan::Replayed { .. } => "replayed",
                    Plan::Walk { split: true, .. } => "walked split",
                    Plan::Walk { keep: Some(_), .. } => "walked, kept to replay",
                    Plan::Walk { keep: None, .. } => "walked eagerly",
                    Plan::Fill => "filled",
                },
                layers_a_piece = self.split_layers,
                "submit bound: a step goes to the device"
            );
        }
        let (keep, split) = match plan {
            Plan::Replayed {
                pending,
                seq,
                rows,
                launches,
                pixels,
            } => {
                self.tally_reads(&rows);
                return Ok(Enqueued {
                    pending,
                    fed,
                    fed_check: prepared.fed_check.take(),
                    seq,
                    arm: prepared.arm,
                    rows,
                    launches,
                    pixels,
                    step: PhantomData,
                });
            }
            Plan::Walk { keep, split } => (keep, split),
            Plan::Fill => unreachable!("a fill was walked or answered a walk above"),
        };
        // A fire the load stated eager walks unrecorded, and is counted so:
        // by its rows (past the bodies' allowance), or by its kind (one no
        // recording can hold, as its backend's plan said).
        let stated_eager = std::mem::take(&mut self.eager_next)
            || self.eager_by_rows(prepared.seats.iter().map(|seat| seat.rows).sum::<u32>());
        let window_walk = std::mem::take(&mut self.window_walk);
        let keep = keep.filter(|_| !stated_eager && !window_walk);
        self.recorded += u64::from(keep.is_some());
        self.eager += u64::from(stated_eager);
        self.walked_for_window += u64::from(window_walk);
        self.unkept += u64::from(keep.is_none() && !stated_eager && !window_walk);
        // An arm walk's fire its fill answered runs nothing: it lands on an
        // empty submission, and walking it again would only lay what the
        // fill laid.
        let walked = if self.arming && self.arm_filled {
            B::fill_frame(&self.device, prepared.arm).map(|frame| Walked {
                frame: Some(frame),
                cuts: Vec::new(),
                launches: 0,
                picks: Vec::new(),
            })
        } else {
            self.walk_once(&prepared, keep.is_some(), split)
        };
        self.split_layers = 1;
        let walked = walked?;
        // The kernels the walk picked, by class: what a split step ran
        // against the whole step its rung records (its own line, kept).
        if self.submit_bound.is_some() {
            tracing::debug!(
                target: "backend_gpu::api",
                rung = prepared.rung,
                split,
                kept = keep.is_some(),
                picks = ?walked.picks,
                "submit bound: a walked step's kernel picks"
            );
        }
        self.last_picks.clone_from(&walked.picks);
        let mut frame = walked.frame.expect("the walk opened a frame");

        let (layout, regions) = self.readout_copies(&prepared)?;
        for (from, list, most) in &regions {
            frame.copy_rows(from, &self.readout[prepared.arm], list, *most)?;
        }

        self.tally_reads(&layout);
        let pixels = self.copy_pixels(&mut frame, &prepared)?;
        self.walked = (
            self.walked.0.max(frame.dispatches()),
            self.walked.1.max(walked.launches),
        );

        let seq = self.airborne.enter();
        let launch = Launch {
            seq,
            layout: &layout,
            launches: walked.launches,
            cuts: walked.cuts,
            pixels: &pixels,
            keep,
            counts: self.airborne.clone(),
            done: prepared.done.take(),
            fed_check: prepared.fed_check.clone(),
        };
        let pending = match B::submit(self, frame, &mut prepared, launch) {
            Ok(pending) => pending,
            Err(fault) => {
                self.airborne.abandon();
                self.handles.rewind();
                return Err(fault);
            }
        };
        self.advance(&prepared, &pending);

        self.handles.rewind();

        Ok(Enqueued {
            pending,
            fed,
            fed_check: prepared.fed_check.take(),
            seq,
            arm: prepared.arm,
            rows: layout,
            launches: walked.launches,
            pixels,
            step: PhantomData,
        })
    }

    fn settle<'a>(&mut self, enqueued: Enqueued<'a, B>) -> Result<Landed>
    where
        Self: 'a,
    {
        let Enqueued {
            pending,
            fed,
            fed_check,
            seq,
            arm,
            rows,
            launches,
            pixels,
            step: _,
        } = enqueued;
        let lanes = rows.iter().filter(|span| span.own).count();
        self.arms.take(arm);
        self.inflight.push_back(Flight {
            seq,
            arm,
            fed_check,
            rows,
            pixels,
            api: B::fly(pending, fed),
            estimate: self.estimate_next.take(),
        });
        Ok(Landed {
            seq,
            lanes,
            launches,
        })
    }
}

/// A buffering fire's staged rs table (`crate::kernels_slang::ssm::Carry`): each
/// lane's header (where its own rows land in its buffer, or -1; the rows it
/// carries; where its carried tokens and its pages start; its commit
/// length), then each lane's carried tokens and its buffer pages (units of
/// the pool's rs list).
fn carry_table(
    plans: &[engine::rs::LanePlan],
    page_tokens: u32,
    beam: &[bool],
) -> Result<Vec<i32>> {
    let header = crate::kernels_slang::ssm::CARRY_HEADER as usize;
    let mut table = vec![0i32; plans.len() * header];
    let int = |n: u64| {
        i32::try_from(n).map_err(|_| Fault::Ceiling {
            what: "an entry of the staged rs table",
            need: n,
            have: i32::MAX as u64,
        })
    };
    for (lane, plan) in plans.iter().enumerate() {
        let at = lane * header;
        table[at] = match &plan.scatter {
            Some(run) => int(u64::from(run.from))?,
            None => -1,
        };
        table[at + 1] = int(u64::from(plan.replay))?;
        // A beam lane's carried rows are one run of its buffer from its
        // group's fold point, however far its lineage ran: a span, and its
        // pages resolved through its list from the record its head step
        // writes (`prim/carry.slang`), so the table holds neither, whatever
        // the rows.
        // Any lane whose carried rows are one run of its buffer takes a span.
        if plan.gathers.len() <= 1 {
            let from = plan.gathers.first().map_or(0, |run| run.from);
            table[at + 2] = -int(u64::from(from))? - 1;
        } else {
            table[at + 2] = int(table.len() as u64)?;
            for run in &plan.gathers {
                for token in run.from..run.from + run.count {
                    table.push(int(u64::from(token))?);
                }
            }
        }
        if beam.get(lane).copied().unwrap_or(false) {
            if plan.gathers.len() > 1 {
                return Err(program(
                    "serve::rs",
                    format!(
                        "beam lane {lane} carries {} runs of rows: a beam's are one run past its \
                         group's fold",
                        plan.gathers.len()
                    ),
                ));
            }
            table[at + 3] = -int(table.len() as u64)? - 1;
            table.extend([0i32; RESOLVE_INTS]);
            table[at + 4] = int(u64::from(plan.commit))?;
            continue;
        }
        table[at + 3] = int(table.len() as u64)?;
        let pages = plan
            .scatter
            .as_ref()
            .or(plan.gathers.first())
            .map_or(&[][..], |run| run.pages.as_slice());
        // The pages the lane's rows touch this fire, from its buffer's base:
        // its runs' last token's.
        let end = plan
            .gathers
            .iter()
            .chain(plan.scatter.as_ref())
            .map(|run| run.from + run.count)
            .max()
            .unwrap_or(0);
        let touched = (end.div_ceil(page_tokens.max(1)) as usize).min(pages.len());
        for &page in &pages[..touched] {
            table.push(int(u64::from(page))?);
        }
        table[at + 4] = int(u64::from(plan.commit))?;
    }
    Ok(table)
}

/// The ints a beam lane's resolve record takes in an rs table: its list's
/// first pool word, the group's `f0`, the kv page's slots, the buffer's
/// base slot, the pool word of the set's rs entries and how many
/// (`prim/carry.slang`), which its head step writes.
pub const RESOLVE_INTS: usize = 6;

/// The walk's sink: a kernel's fire, its absent argument, the target and
/// whether it names, and nothing else of the backend's sink.
struct Encoded<S>(S);

impl<S: crate::kernels_slang::Encode> crate::kernels_slang::Encode for Encoded<S> {
    fn fire(
        &self,
        fire: crate::kernels_slang::Fire,
        args: &[crate::kernels_slang::ArgValue],
    ) -> std::result::Result<(), crate::kernels_slang::Error> {
        self.0.fire(fire, args)
    }

    fn absent(
        &self,
    ) -> std::result::Result<crate::kernels_slang::ArgValue, crate::kernels_slang::Error> {
        self.0.absent()
    }

    fn target(&self) -> crate::kernels_slang::Target {
        self.0.target()
    }

    fn naming(&self) -> Option<&dyn crate::kernels_slang::Naming> {
        self.0.naming()
    }

    fn fixed_rows(&self) -> bool {
        self.0.fixed_rows()
    }

    fn binds_only(&self) -> bool {
        self.0.binds_only()
    }

    fn binds_overlap(&self) -> bool {
        self.0.binds_overlap()
    }
}

/// An f32 cell lands in a bf16 seat rounded; any other as it is.
fn input_bytes(raw: &[u8], from: eta_ir::types::Dtype, to: Dtype, bytes: u64) -> Option<Vec<u8>> {
    let bytes = usize::try_from(bytes).ok()?;
    match (from, to) {
        (eta_ir::types::Dtype::F32, Dtype::Bf16) => {
            let values = bytes / 2;
            if raw.len() < values * 4 {
                return None;
            }
            Some(
                raw.as_chunks::<4>().0[..values]
                    .iter()
                    .flat_map(|word| {
                        let bits = f32::from_le_bytes(*word).to_bits();
                        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                        ((rounded >> 16) as u16).to_le_bytes()
                    })
                    .collect(),
            )
        }
        _ if raw.len() >= bytes => Some(raw[..bytes].to_vec()),
        _ => None,
    }
}

fn elem(dtype: Dtype) -> u64 {
    poem_compiler::arena::elem_bytes(dtype).unwrap_or(2)
}

/// Each lane's own span of `layout` in `raw`, widened to f32: nothing for
/// a lane the host reads back nothing of.
#[must_use]
pub fn rows_from(raw: &[u8], layout: &[ReadSpan]) -> Vec<Vec<f32>> {
    layout
        .iter()
        .filter(|span| span.own)
        .map(|span| {
            if !span.hosted {
                return Vec::new();
            }
            let from = span.at as usize;
            let row = &raw[from..from + span.bytes() as usize];
            if span.dtype == Dtype::F32 {
                row.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect()
            } else {
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| bf16(u16::from_le_bytes([pair[0], pair[1]])))
                    .collect()
            }
        })
        .collect()
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// One copy of a read: `bytes` from byte `from` of the span's buffer to
/// byte `to` of the arm's readout seat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpanCopy {
    from: u64,
    to: u64,
    bytes: u64,
}

/// The copies that land `span` in the seat, `layers` each layer's base in
/// the span's buffer and `row_bytes` a row's: every layer's rows after the
/// last from `span.at`, as [`ReadSpan::bytes`] counts and a reader takes
/// them. A direct span's rows run from `span.first`; a table span's `k`th
/// row is the layer's row `source_row(k)`.
fn span_copies(
    span: &ReadSpan,
    layers: &[u64],
    row_bytes: u64,
    source_row: impl Fn(u32) -> u64,
) -> Vec<SpanCopy> {
    let bytes = u64::from(span.rows) * row_bytes;
    if span.direct {
        return layers
            .iter()
            .enumerate()
            .map(|(layer, base)| SpanCopy {
                from: base + u64::from(span.first) * row_bytes,
                to: span.at + layer as u64 * bytes,
                bytes,
            })
            .collect();
    }
    (0..span.rows)
        .flat_map(|k| {
            let row = source_row(k);
            layers
                .iter()
                .enumerate()
                .map(move |(layer, base)| SpanCopy {
                    from: base + row * row_bytes,
                    to: span.at + layer as u64 * bytes + u64::from(k) * row_bytes,
                    bytes: row_bytes,
                })
        })
        .collect()
}

/// `copies` of `span` moving whole words, as WebGPU copies: runs that follow
/// one another as one, and a run of odd 16-bit rows from the word its first
/// value lies in to the one its last does, the span moved to start as far
/// into its first word. Rows of odd widths apart from one another stay as
/// they are.
fn worded(span: &mut ReadSpan, copies: Vec<SpanCopy>) -> Vec<SpanCopy> {
    let mut runs: Vec<SpanCopy> = Vec::with_capacity(copies.len());
    for copy in copies {
        match runs.last_mut() {
            Some(run) if (run.from + run.bytes, run.to + run.bytes) == (copy.from, copy.to) => {
                run.bytes += copy.bytes;
            }
            _ => runs.push(copy),
        }
    }
    if let [run] = runs.as_mut_slice()
        && !(run.from | run.bytes).is_multiple_of(4)
    {
        let lead = run.from % 4;
        span.at += lead;
        run.from -= lead;
        run.bytes = (run.bytes + lead).next_multiple_of(4);
    }
    runs
}

impl<B: Serve> Shell<B> {
    /// What a lane of `row` naming the rows `named` puts into the fire's
    /// readout table: nothing where its plane is read where it lies
    /// ([`ReadoutPlane::run`], a voxel plane's rows), else the rows named, or
    /// its last.
    fn reads_out<'r>(&self, row: &LaneRow, named: Option<&'r [u32]>) -> Reads<'r> {
        let plane = (self.readout_for(row.class as usize)).map(|host| &self.readouts[host]);
        match (plane, named) {
            (None, _) => Reads::Nothing,
            (Some(plane), _) if plane.voxels => Reads::Nothing,
            (Some(plane), named) if plane.run(named, row.rows).is_some() => Reads::Nothing,
            (_, Some(named)) if !named.is_empty() => Reads::Named(named),
            (Some(plane), _) if plane.seam != Kind::Readout => Reads::Every,
            _ => Reads::Last,
        }
    }

    /// The fire's rows and pages: what its lanes state, `tables` their pages
    /// in the pool and `placed` the cells those that place their rows state.
    #[allow(clippy::too_many_arguments)]
    fn row_plan(
        &self,
        composition: &Composition,
        lanes: &[Seated<'_, B>],
        media: &[Option<&Media<'_>>],
        seats: &[Seat],
        tables: &[std::borrow::Cow<'_, [u32]>],
        placed: &[Option<[Vec<u32>; 2]>],
        beams: &[Option<usize>],
        paging: &Paging,
    ) -> Result<RowPlan> {
        // (a load that pages nothing by its list lays its lanes' runs there)
        let runs = (seats.iter().zip(tables))
            .map(|(seat, table)| match table.is_empty() && !seat.kv_less {
                true => paging.run(seat.slot, seat.have + seat.rows),
                false => Ok(Vec::new()),
            })
            .collect::<std::result::Result<Vec<Vec<u32>>, _>>()?;
        let listed = (self.pools.tables().iter())
            .filter(|&&paged| paged == crate::store::Paged::List)
            .count();
        let held: Vec<Vec<&[u32]>> = (tables.iter().zip(&runs))
            .map(|(table, run)| {
                let pages: &[u32] = if table.is_empty() { run } else { table };
                vec![pages; listed]
            })
            .collect();
        let page_sizes = vec![paging.page_size; listed];
        let plan = RowPlan::of(composition, &page_sizes, |at, row| {
            let source = row.source as usize;
            let seated = &lanes[source];
            let writes = match &placed[at] {
                _ if seated.pad || seated.sunk => Writes::Nowhere,
                _ if beams.get(source).copied().flatten().is_some() => Writes::Device,
                Some([pages, offsets]) => Writes::Stated {
                    pages,
                    offsets,
                    of: &tables[at],
                    page_size: paging.page_size,
                },
                None => Writes::Behind,
            };
            let shot = media.get(source).copied().flatten();
            Stated {
                memory: if seated.kv_less {
                    Memory::Nothing
                } else {
                    Memory::Kept {
                        have: seats[at].have,
                        pages: &held[at],
                        writes,
                    }
                },
                positions: seated.positions,
                triples: shot
                    .filter(|_| self.states_mrope)
                    .map_or(&[][..], |shot| shot.token_positions),
                ends: shot
                    .filter(|_| self.states_ends)
                    .map_or(&[][..], |shot| shot.ends),
                reads: self.reads_out(row, seated.readout),
            }
        })?;
        // (the lanes a load walks name stand-in pages, one set for them all)
        if cfg!(debug_assertions) && self.serving && !self.arming {
            (plan.check()).map_err(|why| program("fire::rows", why))?;
        }
        Ok(plan)
    }

    /// The explicit write descriptor, `(page, offset)` in the kv list, of
    /// each of lane `source`'s `rows` rows its program lands at `slots` of
    /// its working set, whose pages `seated.pages` names.
    fn placed_writes(
        &self,
        source: usize,
        seated: &Seated<'_, B>,
        slots: &[u32],
        rows: usize,
    ) -> Result<Vec<(i32, i32)>> {
        if slots.len() != rows {
            return Err(program(
                "serve::stage",
                format!(
                    "lane {source} places {} slot(s) for its {rows} row(s)",
                    slots.len()
                ),
            ));
        }
        if !seated.refs {
            return Err(program(
                "serve::stage",
                format!(
                    "lane {source} places its rows at working-set slots and is seat-addressed: \
                     a seat has no working set whose pages the slots index"
                ),
            ));
        }
        let page = self.pools.paging().page_size.max(1);
        slots
            .iter()
            .map(|&slot| {
                let named = seated.pages.get((slot / page) as usize).ok_or_else(|| {
                    program(
                        "serve::stage",
                        format!(
                            "lane {source} places a row at slot {slot}, on page {} of its \
                             working set, and its table names {} page(s)",
                            slot / page,
                            seated.pages.len()
                        ),
                    )
                })?;
                Ok((
                    narrow(u64::from(self.pools.kv_page(*named)?)),
                    narrow(u64::from(slot % page)),
                ))
            })
            .collect()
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

fn program(at: &'static str, why: String) -> Fault {
    Fault::Program { at, why }
}

impl<B: Serve> Shell<B> {
    fn group_masks_of(
        &self,
        lanes: &[Seated<'_, B>],
        composition: &Composition,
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
        if self.feeds.ragged.is_empty() {
            return Err(program(
                "serve::mask",
                "a kv-less lane states an attention mask and this model packs no attention \
                 group; the mask applies to group-packed `attention.ragged` only"
                    .to_string(),
            ));
        }
        let fire = |fault| Fault::from(poem_exec::Error::Fire(fault));
        let mut guests = vec![poem_exec::fire::GuestRows::default(); lanes.len()];
        for row in composition.lanes() {
            // A lane outside the token grid reads its rows as they are.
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
                    program(
                        "serve::mask",
                        format!("no packing of selection {select:?} was staged for this fire"),
                    )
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

/// What a load's fires can ask of its device, named before the device holds
/// a byte of the model: every kernel a walk of it asks for, the most
/// dispatches one fire makes, whatever classes its lanes mix, and the
/// classes the kernels refuse a fire of, which no bind is served by.
#[derive(Debug, Clone, Default)]
pub struct Asks {
    pub kernels: Vec<crate::naming::Kernel>,
    pub dispatches: u32,
    pub unservable: Vec<crate::naming::Unservable>,
    /// The rungs of the load's span, the one named from among them.
    pub rungs: Vec<u32>,
}

/// What a rung's naming fires found of the regions: which ran, which a fire
/// cut into runs, what one launch of each dispatches, the most a fire made
/// of each whole, and the most a fire dispatches outside them.
struct Found {
    walked: Vec<bool>,
    cut: Vec<bool>,
    launch: Vec<u32>,
    whole: Vec<u32>,
    rest: u32,
}

impl Found {
    fn new(regions: usize) -> Found {
        Found {
            walked: vec![false; regions],
            cut: vec![false; regions],
            launch: vec![0; regions],
            whole: vec![0; regions],
            rest: 0,
        }
    }

    /// The most dispatches a fire makes: what it makes outside its regions,
    /// and each region at the most of its launch once a run of `runs` and
    /// what a fire that cut it made of it.
    fn most(&self, runs: &[u32]) -> u32 {
        let regions = self.launch.iter().zip(&self.whole).zip(runs);
        self.rest
            + regions
                .map(|((launch, whole), runs)| (launch * runs).max(*whole))
                .sum::<u32>()
    }
}

/// The walk's cursor, noting what each region dispatched into the naming
/// sink.
struct Counting<'a> {
    cursor: Cursor<'a>,
    names: &'a crate::naming::Names,
    began: u32,
    made: Vec<u32>,
}

impl poem_exec::fire::Sink for Counting<'_> {
    fn region_begin(&mut self, index: u32, region: &poem_compiler::Region) {
        self.began = self.names.dispatched();
        self.cursor.region_begin(index, region);
    }

    fn region_end(&mut self, region: &poem_compiler::Region) {
        self.cursor.region_end(region);
        self.made.push(self.names.dispatched() - self.began);
    }

    fn run(&mut self, run: u32, runs: u32) {
        self.cursor.run(run, runs);
    }

    fn cond_begin(&mut self, lowering: &poem_compiler::Lowering) {
        self.cursor.cond_begin(lowering);
    }

    fn cond_arm(&mut self, arm: u8) {
        self.cursor.cond_arm(arm);
    }

    fn cond_end(&mut self) {
        self.cursor.cond_end();
    }

    fn fork(&mut self, event: poem_exec::fire::EventId) {
        self.cursor.fork(event);
    }

    fn join(&mut self, event: poem_exec::fire::EventId) {
        self.cursor.join(event);
    }
}

/// A naming fire that cuts a mask into runs ([`Shell::cuts`]): three lanes
/// in the class order's turn, a class each, the middle one outside the mask.
type Cut = [usize; 3];

/// The lanes of the widest seat-addressed fire a load's naming walk makes, a
/// [`Cut`]'s: the seats a load whose lanes name their slots by ref is asked
/// to lay.
#[must_use]
pub fn naming_lanes() -> u32 {
    u32::try_from(std::mem::size_of::<Cut>() / std::mem::size_of::<usize>()).unwrap_or(u32::MAX)
}

/// One lane of a naming fire: what its class has a lane carry, all zeros.
struct NamingLane<B: Serve> {
    word: u64,
    tokens: Vec<u32>,
    mask: Option<Masking>,
    adapter: Option<u32>,
    media: Option<NamingMedia>,
    boxes: Vec<[u32; 3]>,
    /// What each voxel input its class reads is fed over `boxes`, by its id.
    payloads: Vec<(u32, Vec<u8>)>,
    inputs: Vec<(engine::fire::InputFeed, InputCell<B>)>,
    /// The score rows the class writes: a capturing lane named reads them
    /// all, so its fire names every kernel a capture asks for.
    reads: Vec<String>,
    /// Where it names its slots by ref, its pages and its record (the null
    /// record, ref 0 a piece), as a fire of more lanes than seats names them.
    by_ref: Option<(Vec<u32>, Vec<u32>)>,
    /// Its recurrent verb: the bind walk's rs lanes buffer their rows
    /// (`RsVerb::Buffer`), so the committed scans bind as a speculative
    /// fire's do.
    rs: engine::fire::RsVerb,
    /// The rows it holds before its own (its first row's position), which
    /// an rs lane folded at 0 replays from its buffer.
    carried: u32,
    /// The rows it names to read out: of a lane ahead of another class's,
    /// two that make no run, which go through the table of rows read out.
    names: Option<[u32; 2]>,
    /// The rows it lands its state as of: a prompt's lane that snapshots,
    /// whose scans take their snapshot twins.
    snapshots: Vec<engine::fire::RsSnapshot>,
}

/// How a load's walk makes a lane's recurrent state.
#[derive(Clone, Copy)]
enum RsWalk {
    /// Buffering its rows and carrying this many before them, which it
    /// replays from its buffer: a speculative fire's committed scans.
    Buffer(u32),
    /// Folding every row and landing its state as of its first row in its
    /// own seat: a prompt that snapshots, whose chunked scans take their
    /// snapshot twins.
    Snapshot,
}

impl<B: Serve> NamingLane<B> {
    /// Whether the lane carries an image or a clip: its class runs the patch
    /// tower or the voxel plane.
    fn carries_media(&self) -> bool {
        self.media.is_some() || !self.boxes.is_empty()
    }
}

struct NamingMedia {
    rows: Vec<u32>,
    patches: Vec<u8>,
    routes: Vec<i32>,
    positions: Vec<i32>,
    grids: Vec<i32>,
}

/// Where each pixel plane of `bytes` lies in an arm's seat, one after the
/// other (a fire may write several), and the bytes they take together.
fn pixel_seats(bytes: impl Iterator<Item = u64>) -> (Vec<u64>, u64) {
    let mut end = 0;
    let at = bytes
        .map(|bytes| {
            let at = end;
            end += bytes.next_multiple_of(crate::arena::ALIGN);
            at
        })
        .collect();
    (at, end)
}

/// What a load's guest plane reserves by, which a backend's shelf reserves
/// before the pool is sized ([`Serve::shelf`]): a guest pass reads at most
/// one row of each of the `planes` a fire reads out per lane, from the
/// `seats` (each arm's readout and pixel seats), and reads back at most a
/// chunk of the pool.
#[derive(Debug, Clone, Copy)]
pub struct GuestRoom {
    pub chunk_bytes: u64,
    pub seats: usize,
    pub max_lanes: u32,
    pub planes: u32,
    /// The most token rows a fire carries.
    pub max_tokens: u32,
    /// The bytes one pass takes of a lane's whole plane, beside the chunk
    /// ([`crate::guest::ring::guest_whole`]): 0 for a load that reads none
    /// whole.
    pub whole: u64,
}

/// The bytes, as f32, of each plane a guest pass may take whole for one
/// lane: each pixel plane (`(bytes, dtype)` as laid), and each voxel input
/// at the most one lane is admitted with, the load's `voxels` or the fewer
/// its program states.
fn lane_planes(
    trace: &poem_ir::Trace,
    pixels: impl IntoIterator<Item = (u64, Dtype)>,
    voxels: u32,
) -> Vec<u64> {
    let mut planes: Vec<u64> = pixels
        .into_iter()
        .map(|(bytes, dtype)| bytes / elem(dtype) * 4)
        .collect();
    for decl in &trace.values {
        if let poem_ir::Def::Input(poem_ir::RuntimeInput::Guest {
            id,
            axis: poem_ir::InputAxis::Voxel,
            width,
            ..
        }) = decl.def
        {
            let stated = trace
                .inputs
                .get(id as usize)
                .and_then(|input| input.rows)
                .and_then(|rows| match rows {
                    poem_ir::RowCount::Exact(n) => Some(n),
                    rows => rows.most(),
                });
            let rows = stated.map_or(voxels, |most| most.min(voxels));
            planes.push(u64::from(rows) * u64::from(width) * 4);
        }
    }
    planes
}

/// The views a fire of `owned` lanes stages: its seated lanes, their media
/// and their clips, each lane at its own slot.
#[allow(clippy::type_complexity)]
/// Lane `at`'s share of `total` over `lanes`: an equal part, the last
/// taking what the division leaves.
fn spread(total: u64, lanes: u64, at: u64) -> u64 {
    let each = total / lanes;
    if at + 1 == lanes {
        total - each * (lanes - 1)
    } else {
        each
    }
}

fn lane_views<B: Serve>(
    owned: &[NamingLane<B>],
) -> (Vec<Seated<'_, B>>, Vec<Media<'_>>, Vec<Clips<'_>>) {
    let seated = owned
        .iter()
        .enumerate()
        .map(|(at, lane)| Seated {
            mask: lane.mask.as_ref(),
            adapter: lane.adapter,
            inputs: &lane.inputs,
            reads: &lane.reads,
            refs: lane.by_ref.is_some(),
            held: lane.by_ref.as_ref().map(|_| lane.carried),
            pages: lane.by_ref.as_ref().map_or(&[][..], |(pages, _)| pages),
            record: lane.by_ref.as_ref().map(|(_, record)| record.as_slice()),
            rs: &lane.rs,
            rs_snapshots: &lane.snapshots,
            readout: lane.names.as_ref().map(|names| &names[..]),
            ..Seated::of(Lane {
                slot: at as u32,
                word: lane.word,
                tokens: &lane.tokens,
            })
        })
        .collect();
    let media = owned
        .iter()
        .enumerate()
        .filter_map(|(at, lane)| {
            lane.media.as_ref().map(|shot| Media {
                lane: at as u32,
                rows: &shot.rows,
                patches: &shot.patches,
                routes: &shot.routes,
                positions: &shot.positions,
                grids: &shot.grids,
                token_positions: &[],
                ends: &[],
                marks: &[],
                runs: &[],
                places: &[],
            })
        })
        .collect();
    let clips = owned
        .iter()
        .enumerate()
        .filter(|(_, lane)| !lane.boxes.is_empty())
        .flat_map(|(at, lane)| {
            (lane.payloads.iter()).map(move |(input, payload)| Clips {
                lane: at as u32,
                boxes: &lane.boxes,
                payload,
                input: *input,
            })
        })
        .collect();
    (seated, media, clips)
}

/// How an arm walk's fire buffers its recurrent rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Buffering {
    /// Folds every row.
    None,
    /// Buffers every row (a decode lane carrying one more).
    All,
    /// A prompt folds all but its last row and buffers that.
    Tail,
}

/// The most time a load spends arming bodies before it is ready.
const ARM_TIME: std::time::Duration = std::time::Duration::from_secs(120);
/// The share of the host memory it finds that a load's bodies may take: one
/// part of so many.
const ARM_SHARE: u64 = 4;

/// Where an arm walk's fire of `lanes`, each `(class, rows)`, goes in the
/// walk, which may stop before its end: decodes, then one prompt alone, then
/// prompts beside other lanes; smallest rows first in each, more lanes first
/// within a count of rows.
fn arm_rank(lanes: &[(usize, u32)]) -> (u8, u32, std::cmp::Reverse<usize>) {
    let prompts = lanes.iter().any(|&(_, rows)| rows > 1);
    (
        if !prompts {
            0
        } else if lanes.len() == 1 {
            1
        } else {
            2
        },
        lanes.iter().map(|&(_, rows)| rows).sum(),
        std::cmp::Reverse(lanes.len()),
    )
}

/// Why an arm walk `spent` in, its bodies holding `used` bytes of the host's
/// `allowance`, stops before a composition whose bodies may take `next`.
fn arm_stop(
    spent: std::time::Duration,
    used: u64,
    next: u64,
    allowance: u64,
) -> Option<&'static str> {
    if spent >= ARM_TIME {
        Some("the time a load spends on it")
    } else if used.saturating_add(next) > allowance / ARM_SHARE {
        Some("its share of the host's memory")
    } else {
        None
    }
}

/// The composition (CONTRACT-BC 24) of an arm walk's fire of `lanes`, each
/// `(class, rows)` reading its last row, buffering where `buffered` (a decode
/// lane carrying a row, which a composition counts none of: `lane_carried`),
/// each class's lanes carrying `attachments[class]`.
fn step_of(
    lanes: &[(usize, u32)],
    buffered: bool,
    attachments: &[engine::Attachments],
) -> engine::StepComposition {
    let mut step = engine::StepComposition::default();
    for &(class, rows) in lanes {
        if rows <= 1 {
            step.decode_lanes += 1;
            step.rows += 1;
        } else {
            step.prompt_lanes += 1;
            step.prompt_rows += rows;
            step.rows += rows;
            step.lane_rows = if step.prompt_lanes == 1 {
                engine::shapes::Span { lo: rows, hi: rows }
            } else {
                engine::shapes::Span {
                    lo: step.lane_rows.lo.min(rows),
                    hi: step.lane_rows.hi.max(rows),
                }
            };
        }
        step.readout_rows += 1;
        if let Some(carries) = attachments.get(class) {
            step.attachments = step.attachments.union(*carries);
        }
    }
    if buffered {
        step.treatment = engine::shapes::Treatment::Buffers;
    }
    step
}

/// A lane of a class, as a load's walks make one: the naming walk over
/// its named shell, the bind walk over the device's.
impl<B: Serve> Shell<B> {
    /// Walks every fire shape this load serves on the device, bind-only
    /// ([`Serve::BINDS_AT_LOAD`]), before it serves: for every class, a
    /// decode of each power of two of lanes up to the lane cap and a prefill
    /// of each power of two of rows up to the top rung, each on every arm.
    /// A backend whose dispatch binds a group per set of views (each view
    /// the power of two over what it holds) builds every group a fire of
    /// the load can ask for here. Nothing is encoded or submitted. The fires
    /// walked.
    pub fn walk_binds(&mut self) -> Result<u64> {
        if !B::BINDS_AT_LOAD {
            return Ok(0);
        }
        // What the walk itself builds (a rebased twin under its kernel's
        // name) is the load's, never a fire's: the count moves past it alone,
        // and what was built before it stays owed to the next count.
        let owed = self.built_serving();
        self.built_owed.extend(owed);
        let walked = self.walk_binds_of_load();
        self.built = B::compiled(&self.pipelines);
        walked
    }

    fn walk_binds_of_load(&mut self) -> Result<u64> {
        let top = self
            .span
            .rungs()
            .last()
            .map_or(1, |rung| rung.tokens)
            .max(1);
        // A fire of more lanes than the load holds seats names its slots by
        // ref, as the runtime's fires do: every count of lanes it serves.
        let seats = u32::try_from(self.held.len()).unwrap_or(u32::MAX);
        let lanes_cap = self.budget().max_lanes.clamp(1, top);
        // Each power of two under the cap, and the cap.
        let mut counts: Vec<u32> = std::iter::successors(Some(1u32), |n| n.checked_mul(2))
            .take_while(|&n| n < lanes_cap)
            .collect();
        counts.push(lanes_cap);
        let mut shapes: Vec<Vec<(usize, u32)>> = Vec::new();
        // A capturing class's lanes lay score rows in a bound program's score
        // room, which no instance has at load: the walk leaves those classes
        // to the fires that bind them.
        let classes: Vec<usize> = (0..self.compiled.classes.classes.len())
            .filter(|&class| !self.captures(class))
            .collect();
        for &class in &classes {
            // Every count of lanes with every power of two of rows they can
            // bring between them (a decode is rows = lanes, a prefill one
            // lane), the rows spread over the lanes: each rung's views are
            // fixed (bound at what the rung lays), and what changes with the
            // rows and lanes is the kernels a fire takes. Kernels of one
            // layout share a group, so a variant the walk's rows don't pick
            // binds what its sibling's fire built.
            // A class whose lanes each carry an image (or a clip) assembles
            // at most the images the artifact was baked for: its counts stop
            // there, the cap among them.
            let most = self.media_lanes(class).unwrap_or(lanes_cap);
            let class_counts: Vec<u32> = counts
                .iter()
                .copied()
                .filter(|&lanes| lanes < most)
                .chain(std::iter::once(most.min(lanes_cap)))
                .collect();
            // Each such shape also behind a one-row lane of another class:
            // the class's region then starts past an aligned row, and a
            // window of a value bound there binds through its kernel's
            // rebased twin. The kernels a class's lanes take follow its own
            // rows and lanes, so a kernel only a wider fire of the class
            // takes is walked behind another class too (its rows one fewer
            // at the top rung, where the filler's row leaves no more, and
            // its lanes one fewer at the lane cap). A twin is its kernel's,
            // whatever row a window starts at, so a fire of three classes or
            // of a lane between two others binds what these build; the scans
            // of the buffering and snapshot shapes below bind their planes
            // whole, and only a capturing class's own kernels go unwalked, a
            // fire of them needing a twin refused by name.
            let behind = classes.iter().copied().find(|&other| other != class);
            for &lanes in &class_counts {
                let lanes = u64::from(lanes);
                let mut rows = lanes.next_power_of_two();
                while rows <= u64::from(top) {
                    let lay = |rows: u64, lanes: u64| {
                        (0..lanes).map(move |at| {
                            (
                                class,
                                u32::try_from(spread(rows, lanes, at)).unwrap_or(u32::MAX),
                            )
                        })
                    };
                    shapes.push(lay(rows, lanes).collect());
                    // The filler's lane in place of one of the class's
                    // where they fill the lane cap.
                    let ahead = if lanes >= u64::from(lanes_cap) && lanes > 1 {
                        lanes - 1
                    } else {
                        lanes
                    };
                    let fits = rows.min(u64::from(top) - 1);
                    if let Some(filler) = behind
                        && fits >= ahead
                    {
                        // Fewer of the class's lanes where the filler's
                        // carries an image or a clip their seats are full of:
                        // the widest fire behind it a load takes.
                        let mut ahead = ahead;
                        let mut shape: Vec<(usize, u32)> = std::iter::once((filler, 1))
                            .chain(lay(fits, ahead))
                            .collect();
                        while ahead > 1 && !self.media_fit(&shape) {
                            ahead -= 1;
                            shape = std::iter::once((filler, 1))
                                .chain(lay(fits, ahead))
                                .collect();
                        }
                        shapes.push(shape);
                    }
                    rows = rows.saturating_mul(2);
                }
            }
            // A lane of the class with one row beside a lane of another class
            // bringing the rest of each rung's rows: a class's region runs
            // its own rows, and a fire of its lanes alone brings it few rows
            // only at the smallest rungs, where a decode of few rows takes
            // its own kernels (the attention's split over keys) at whatever
            // rung its fire's other lanes choose.
            let filler = classes
                .iter()
                .copied()
                .find(|&other| other != class)
                .unwrap_or(class);
            let mut tokens = 2u32;
            while tokens <= top {
                shapes.push(vec![(filler, tokens - 1), (class, 1)]);
                tokens = tokens.saturating_mul(2);
            }
        }
        // No fire holds more lanes than the load's cap (a cap of one lane
        // has no fire of two classes), nor more images or clips than the
        // artifact was baked for (a class's lane behind another's that
        // carries them too).
        shapes.retain(|lanes| lanes.len() <= lanes_cap as usize && self.walk_fits(lanes));
        // Where the trace buffers a recurrence, a lane buffering its rows at
        // each power of two of rows: the committed scans bind the rung's
        // recurrent planes, which every speculative fire of the rung binds.
        // A lane buffering its rows at each rung's least rows and at its
        // tokens (a rung's fires extend past half its tokens and up to twice
        // them, and a scan's kernel follows the rows; the planes and the
        // work plane are one view whatever the lanes), and one replaying a
        // page it carries (the buffer's rows gathered back). One lane each:
        // what binds is the rung and the rows, never the lanes.
        let mut dress: Vec<Option<RsWalk>> = vec![None; shapes.len()];
        if let Some(rs) = self
            .rs_buffers
            .as_ref()
            .filter(|_| self.rs_layout.is_some())
        {
            let page = rs.page_tokens();
            for class in (0..self.compiled.classes.classes.len()).filter(|&c| !self.captures(c)) {
                let mut tokens = 1u32;
                while tokens <= top {
                    for rows in [tokens / 2 + 1, tokens] {
                        shapes.push(vec![(class, rows)]);
                        dress.push(Some(RsWalk::Buffer(0)));
                    }
                    tokens = tokens.saturating_mul(2);
                }
                shapes.push(vec![(class, 1)]);
                dress.push(Some(RsWalk::Buffer(page)));
            }
        }
        // Where a prompt's lane lands its state as of rows inside it, a lane
        // run whole that snapshots at each rung: the scans' snapshot twins
        // bind the rung's views and the snapshot table, laid whole at load.
        // One lane each, at most a seat's rows.
        if self.snaps.is_some() {
            let seat = self.seat_rows().unwrap_or(u64::from(top));
            for class in (0..self.compiled.classes.classes.len()).filter(|&c| !self.captures(c)) {
                let mut tokens = 2u32;
                while tokens <= top {
                    let rows =
                        u32::try_from(u64::from(tokens).min(seat).max(2)).unwrap_or(u32::MAX);
                    shapes.push(vec![(class, rows)]);
                    dress.push(Some(RsWalk::Snapshot));
                    tokens = tokens.saturating_mul(2);
                }
            }
        }
        let rs_shapes = dress.iter().filter(|dress| dress.is_some()).count();
        let depth = self.arms.depth();
        tracing::info!(
            top,
            seats,
            lanes_cap,
            shapes = shapes.len(),
            rs_shapes,
            arms = depth,
            rungs = ?self.span.rungs().iter().map(|rung| rung.tokens).collect::<Vec<_>>(),
            "the bind walk's fire shapes"
        );
        let mut walked = 0u64;
        let mut built_nothing = 0u64;
        for (at, lanes) in shapes.iter().enumerate() {
            // Every arm: each walk holds its arm until the shape has taken
            // them all, then gives them back. An arm's fire binds what the
            // shape's fire on another arm does, its stage's buffers in place
            // of that arm's: where the shape's first fire builds nothing,
            // every view it binds was built by an earlier fire, whose shape
            // was walked on every arm, so its fires on the others would
            // build nothing either, and the walk leaves them.
            let mut taken = Vec::with_capacity(depth);
            let mut fault = None;
            for turn in 0..depth {
                let before = B::bound(&self.pipelines);
                match self.bind_fire(lanes, dress[at]) {
                    Ok(arm) => {
                        // A bind-only fire settles nothing, which is where
                        // a fire takes its arm: the walk takes it, so the
                        // next fire stages on the next arm.
                        self.arms.take(arm);
                        taken.push(arm);
                        walked += 1;
                        if turn == 0 && B::bound(&self.pipelines) == before {
                            built_nothing += 1;
                            break;
                        }
                    }
                    Err(why) => {
                        fault = Some(why);
                        break;
                    }
                }
            }
            for arm in taken {
                self.arms.give(arm);
            }
            if let Some(why) = fault {
                return Err(why);
            }
        }
        // A fire's beam groups' kernels bind each arm's store whole and the
        // pool (`Shell::run_beams`), outside the walk: bound here, at load,
        // so a serving beam fire binds nothing.
        for arm in 0..self.inputs.len() {
            let frame = B::bind_frame(&self.device)?;
            let planes = self
                .pools
                .kv_planes()
                .map_or(0, |(_, planes)| planes.len() as u32);
            self.dispatch_beams(&frame, arm, 1, 1, planes.max(1))?;
            if self.rs_buffers.is_some() {
                self.dispatch_rs_copies(&frame, arm, 1, 1)?;
            }
            self.handles.rewind();
            walked += 1;
        }
        tracing::info!(
            walked,
            shapes = shapes.len(),
            built_nothing,
            arms = depth,
            "the bind walk: a shape whose first fire built nothing is left on the other arms"
        );
        Ok(walked)
    }

    /// Records, on a backend that keeps recordings, the bodies of the
    /// load's decodes and prefills before it serves, the likeliest and
    /// smallest first ([`arm_rank`]), within [`ARM_TIME`] and one part in
    /// [`ARM_SHARE`] of the host's memory ([`arm_stop`]): for each
    /// class a plain one-row request lands in, a decode of each decode
    /// bucket's lanes ([`Shell::decode_buckets`]); for each class a plain
    /// longer request lands in, a prefill of every count of rows up to the
    /// vector GEMM's widest row tile (rows its commands carry), then of each
    /// power of two past it up to the top rung (rows read from the fire
    /// block, one body for every count of rows the power of two holds), over
    /// each power of two of lanes up to the lane cap; and a prompt of each
    /// such count of rows beside each power of two of decode lanes; each on
    /// every arm. Their lanes pad (they read the pool's walk
    /// refs and write nothing), so a fire runs as a serving one of its shape
    /// does and is recorded. The bodies recorded.
    ///
    /// `steps`, where the load states them (CONTRACT-BC 24), is the set of
    /// compositions its step builder forms: the walk arms only compositions
    /// of a stated shape, and a shape it left a composition of is stated
    /// eager by its index ([`Shell::eager_shapes`]).
    pub fn record_bodies(&mut self, steps: Option<&engine::StepShapes>) -> Result<u64> {
        if !B::RECORDS {
            return Ok(0);
        }
        // A body binds the pool's segments by place: their places stated
        // before the first is recorded.
        B::rebind(self)?;
        let facts = &self.trace.facts;
        let table = &self.compiled.classes;
        let mut decoding = vec![false; table.classes.len()];
        let mut prefilling = vec![false; table.classes.len()];
        // The walk arms classes without a score capture, an adapter, a
        // guest input or media. A class whose lanes carry one binds commands
        // of its own per attachment, which multiplies the bodies past what a
        // device holds; it is stated eager at load, by name, until its
        // commands read the attachment as data. A class running the patch
        // tower or the voxel plane reads its fire's images or clips, which
        // the walk's fires carry none of (`lane_views` lays them beside the
        // lanes, and an arm's fire takes the lanes alone). (A mask is armed:
        // every class of a load that masks carries one.) A class that reads
        // neither kv nor a state (an encoder's) is fired without a seat,
        // which no recording holds ([`Shell::eager_kind`]).
        let seatless: Vec<bool> = (self.classes().classes.iter())
            .map(|class| !class.reads_kv && !class.reads_state)
            .collect();
        let attached: Vec<bool> = (0..table.classes.len())
            .map(|class| {
                let lane = self.naming_lane(class, 1).ok();
                seatless[class]
                    || self.captures(class)
                    || lane.as_ref().is_some_and(|lane| lane.adapter.is_some())
                    || lane.as_ref().is_some_and(|lane| !lane.inputs.is_empty())
                    || lane.as_ref().is_some_and(NamingLane::carries_media)
            })
            .collect();
        for request in facts.requests() {
            if let Some(class) = table.class_of(facts.word(&request) & table.mask) {
                if request.query_len() == 1 {
                    decoding[class] = true;
                } else {
                    prefilling[class] = true;
                }
            }
        }
        for (class, eager) in attached.iter().enumerate() {
            decoding[class] &= !eager;
            prefilling[class] &= !eager;
        }
        let eager_classes: Vec<String> = (0..attached.len())
            .filter(|&class| attached[class])
            .map(|class| {
                let lane = self.naming_lane(class, 1).ok();
                let mut what = Vec::new();
                if seatless[class] {
                    what.push("no kv nor state");
                }
                if self.captures(class) {
                    what.push("capture");
                }
                if lane.as_ref().is_some_and(|lane| lane.mask.is_some()) {
                    what.push("mask");
                }
                if lane.as_ref().is_some_and(|lane| lane.adapter.is_some()) {
                    what.push("adapter");
                }
                if lane.as_ref().is_some_and(|lane| !lane.inputs.is_empty()) {
                    what.push("inputs");
                }
                if lane.as_ref().is_some_and(NamingLane::carries_media) {
                    what.push("media");
                }
                format!("class {class} ({})", what.join("+"))
            })
            .collect();
        self.eager_classes = attached;
        if !eager_classes.is_empty() {
            tracing::info!(
                classes = eager_classes.len(),
                eager = ?eager_classes,
                "request classes whose lanes carry an attachment (their commands do not yet read \
                 it as data) or keep neither kv nor state run eager, stated at load; float fires \
                 too"
            );
        }
        // A load no fire of which a recording holds has none to arm: every
        // step of it is stated eager, and its shapes are not walked.
        if B::records_none(self).is_some() {
            match steps {
                Some(steps) => self.eager_steps = (0..steps.len()).collect(),
                None => self.eager_rows = Some(0),
            }
            self.armed = true;
            return Ok(0);
        }
        let tile = *crate::kernels_slang::linear::gemm::VECTOR_ROWS
            .last()
            .expect("the vector GEMM states its row tiles");
        let top = (self.span.rungs().iter())
            .map(|rung| rung.tokens)
            .max()
            .unwrap_or(1);
        let mut prefill_rows: Vec<u32> = (2..=tile.min(top)).collect();
        prefill_rows.extend(
            std::iter::successors(Some(tile.saturating_add(1).next_power_of_two()), |rows| {
                rows.checked_mul(2)
            })
            .take_while(|&rows| rows <= top),
        );
        let cap = self.budget().max_lanes.max(1);
        // The rows a lane from which prefill attention tiles
        // (`kernel.sdpa.tile_rows_per_request`); short of it a lane's rows
        // are walked as decode rows: another body.
        let tile_from = self.tuning.sdpa_tile_rows_per_request();
        // Each lane's (class, rows).
        let mut shapes: Vec<Vec<(usize, u32)>> = Vec::new();
        // Every class, a capturing one too: its lanes lay their score rows
        // in a room laid as a pair's is (a run of chunks under the span),
        // which a replay binds where the fire's room lies.
        let classes: Vec<usize> = (0..decoding.len()).collect();
        let arming_room = if classes.iter().any(|&class| self.captures(class)) {
            self.arming_room()?
        } else {
            None
        };
        let pow2_lanes = |most: u32| {
            std::iter::successors(Some(1u32), |lanes| lanes.checked_mul(2))
                .take_while(move |&lanes| lanes <= most && lanes <= cap)
        };
        for &class in &classes {
            if decoding[class] {
                for bucket in self.decode_buckets() {
                    shapes.push(vec![(class, 1); bucket]);
                }
            }
            if prefilling[class] {
                // Each count of rows over each power of two of lanes that
                // holds a row each: a prefill's lanes set its readout's rows
                // (the logits' M, by their power of two) and its attention's
                // form (tiled or walked, by the rows a lane).
                for &rows in &prefill_rows {
                    for lanes in pow2_lanes(rows) {
                        let each = rows / lanes;
                        let more = rows % lanes;
                        shapes.push(
                            (0..lanes)
                                .map(|at| (class, each + u32::from(at < more)))
                                .collect(),
                        );
                        // Where the class's fires a lane may fall either
                        // side of the rows a lane attention tiles from,
                        // the walked form too: as many lanes, each just
                        // short of it, within the class.
                        let short = tile_from.saturating_sub(1);
                        if each >= tile_from && short > 0 && short * lanes > rows / 2 {
                            shapes.push(vec![(class, short); lanes as usize]);
                        }
                    }
                }
            }
        }
        // A prompt beside decodes: one prefill lane and each power of two of
        // decode lanes, at each count of rows the prefills take.
        for &prefill in classes.iter().filter(|&&class| prefilling[class]) {
            for &decode in classes
                .iter()
                .filter(|&&class| decoding[class] && class != prefill)
            {
                for &rows in &prefill_rows {
                    // The prompt's own lane counts against the cap.
                    for decodes in pow2_lanes(rows.saturating_sub(1).min(cap.saturating_sub(1))) {
                        let mut lanes = vec![(prefill, rows - decodes)];
                        lanes.extend(std::iter::repeat_n((decode, 1), decodes as usize));
                        shapes.push(lanes);
                        // The prompt short of the rows attention tiles from.
                        let short = tile_from.saturating_sub(1);
                        if rows - decodes >= tile_from && short > 0 && short + decodes > rows / 2 {
                            let mut lanes = vec![(prefill, short)];
                            lanes.extend(std::iter::repeat_n((decode, 1), decodes as usize));
                            shapes.push(lanes);
                        }
                    }
                }
            }
        }
        shapes.sort_by_key(|lanes| arm_rank(lanes));
        shapes.dedup();
        // No fire of more images or clips than the artifact was baked for,
        // nor reading out more rows than the load serves one fire: what a
        // deployment asks for alone.
        shapes.retain(|lanes| self.walk_fits(lanes));
        // A decode whose token a pass still on the queue writes is fed it on
        // the device: where the weight cache streams the token table's rows,
        // the host cannot lay its misses in the arm's stage, and its gather
        // reads the fire's own (`FireBindings::row_ring`): another body.
        // Each shape carrying decode lanes is recorded so too.
        let fed_too = !self.row_caches.is_empty() && self.row_caches.by_tokens();
        let capturing: Vec<bool> = (0..decoding.len())
            .map(|class| self.captures(class))
            .collect();
        // Each class's outputs a lane of it may read out, captures apart.
        let readable: Vec<Vec<String>> = (0..decoding.len())
            .map(|class| {
                self.readouts
                    .iter()
                    .filter(|plane| plane.captured.is_none() && plane.classes.contains(class))
                    .map(|plane| plane.output.clone())
                    .collect()
            })
            .collect();
        // Where the trace buffers a recurrence, a decode lane carries the
        // rows it has not folded (the lagged fold): its scans are the
        // carried forms, another body. Each shape carrying decode lanes is
        // recorded so too.
        let carried_too = self.rs_buffers.is_some() && self.rs_layout.is_some();
        #[allow(clippy::type_complexity)]
        let shapes: Vec<(Vec<(usize, u32)>, bool, Buffering, u8)> = shapes
            .into_iter()
            .flat_map(|lanes| {
                let decodes = lanes
                    .iter()
                    .any(|&(class, rows)| rows == 1 && decoding[class]);
                let fed = fed_too && decodes;
                // Every composition buffering its rows too: a decode lane
                // carrying a row it has not folded, a prompt lane buffering
                // its own (a buffered step of the stated set).
                // A prompt buffering its rows either buffers them all or
                // folds what its program accepted and buffers the rest: two
                // forms of commands (the folding scans run or not), each
                // serving every split of its form (the split the fire's
                // data).
                let prompts = lanes.iter().any(|&(_, rows)| rows >= 2);
                let mut forms = vec![Buffering::None];
                if carried_too {
                    forms.push(Buffering::All);
                    if prompts {
                        forms.push(Buffering::Tail);
                    }
                }
                // A capturing class's lanes read their page rows, or their key
                // rows alone: a fire laying no page row sums none (another
                // form of commands).
                let pageless = [false, true];
                let captures = lanes.iter().any(|&(class, _)| capturing[class]);
                // Its lanes reading out nothing, or every output their class
                // reads out (a sampler on the host reads its logits): what a
                // lane reads lays its fire's readout data, so a serving fire
                // finds a fill laid for its reads.
                let reading = lanes.iter().any(|&(class, _)| !readable[class].is_empty());
                forms
                    .into_iter()
                    .flat_map(move |form| {
                        let lanes = lanes.clone();
                        pageless
                            .into_iter()
                            .filter(move |&keys_only| !keys_only || captures)
                            .flat_map(move |keys_only| {
                                let lanes = lanes.clone();
                                [false, true]
                                    .into_iter()
                                    .filter(move |&reads| !reads || reading)
                                    .flat_map(move |reads| {
                                        let lanes = lanes.clone();
                                        let flags = u8::from(keys_only) | u8::from(reads) << 1;
                                        std::iter::once((lanes.clone(), false, form, flags))
                                            .chain(fed.then_some((lanes, true, form, flags)))
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        // Where the load states its steps, each composition's shape: those of
        // none are left (the step builder forms none of them).
        let (shapes, tags): (Vec<_>, Vec<Option<usize>>) = match steps {
            None => shapes.into_iter().map(|entry| (entry, None)).unzip(),
            Some(steps) => {
                let carries = |class: usize| -> engine::Attachments {
                    let lane = self.naming_lane(class, 1).ok();
                    engine::Attachments {
                        mask: lane.as_ref().is_some_and(|lane| lane.mask.is_some()),
                        adapter: lane.as_ref().is_some_and(|lane| lane.adapter.is_some()),
                        inputs: lane.as_ref().is_some_and(|lane| !lane.inputs.is_empty()),
                        ..engine::Attachments::default()
                    }
                };
                let attachments: Vec<engine::Attachments> =
                    (0..decoding.len()).map(carries).collect();
                #[allow(clippy::type_complexity)]
                let mut tagged: Vec<(
                    (Vec<(usize, u32)>, bool, Buffering, u8),
                    usize,
                )> = shapes
                    .into_iter()
                    .filter_map(|entry| {
                        let step = step_of(&entry.0, entry.2 != Buffering::None, &attachments);
                        steps.shape_of(&step).map(|at| (entry, at))
                    })
                    .collect();
                tagged.sort_by_key(|((lanes, fed, carried, flags), at)| {
                    (arm_rank(lanes), *at, *fed, *carried as u8, *flags)
                });
                let mut covered = vec![false; steps.len()];
                for (_, at) in &tagged {
                    covered[*at] = true;
                }
                let bare: Vec<String> = (steps.shapes.iter().zip(&covered))
                    .filter(|&(_, &covered)| !covered)
                    .map(|(shape, _)| shape.to_string())
                    .collect();
                // A stated shape the walk lays no composition of has no
                // body: stated eager at load, its fires counted eager.
                self.eager_steps = (0..steps.len()).filter(|&at| !covered[at]).collect();
                if !bare.is_empty() {
                    tracing::info!(
                        shapes = bare.len(),
                        of = steps.len(),
                        eager = ?bare,
                        "stated step shapes the arm walk lays no composition of run eager, \
                         stated at load"
                    );
                }
                tagged
                    .into_iter()
                    .map(|(entry, at)| (entry, Some(at)))
                    .unzip()
            }
        };
        let cell = {
            let (store, at) = self.inputs[0].token_seat();
            DeviceCell {
                buffer: store.clone(),
                at,
                bytes: 4,
            }
        };
        let page = self.pools.paging().page_size.max(1);
        let depth = self.arms.depth();
        let mut recorded = 0u64;
        // The shapes whose walks recorded a family.
        let mut armed_shapes = 0usize;
        // Bodies are recorded, not run: a recording's commands need no
        // execution, and the widest prefills would take the load seconds.
        self.arming = true;
        // A body's cost is the host memory its command buffer and
        // descriptor sets take (the driver holds them there: what it holds
        // on the device for them measures nothing), measured as it is
        // recorded. The allowance is the host memory the load has: what the
        // host has available, less the host tier the pool laid (pageable,
        // taken as it fills). On a device that shares the host's memory it
        // is the one allowance the device has left. The next body is
        // recorded only while the allowance holds what the dearest so far
        // took.
        let rss = || {
            std::fs::read_to_string("/proc/self/statm")
                .ok()
                .and_then(|statm| statm.split_whitespace().nth(1)?.parse::<u64>().ok())
                .map_or(0, |pages| pages * 4096)
        };
        let available = || {
            std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|meminfo| {
                    meminfo
                        .lines()
                        .find(|line| line.starts_with("MemAvailable:"))?
                        .split_whitespace()
                        .nth(1)?
                        .parse::<u64>()
                        .ok()
                })
                .map_or(0, |kib| kib * 1024)
        };
        // What the host can still give the walk, read live before each
        // shape: what it has available past what a low-memory killer
        // defends and under the process's cgroups, less the safety floor
        // (`host_memory::Room::net`), less what the load still places on
        // the host after the walk (the host tier, pageable, taken as it
        // fills). A driver that cannot get host memory for a recording
        // aborts the process (an allocator's mmap fails inside it, past any
        // error a call returns), so the walk stays under this before it
        // records, never finding the line by crossing it.
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let host_room: Box<dyn Fn() -> Option<u64>> = match crate::host_memory::reader() {
            Ok(reader) => Box::new(move || {
                reader
                    .read()
                    .ok()
                    .map(|room| u64::try_from(room.net()).unwrap_or(0))
            }),
            Err(_) => Box::new(|| None),
        };
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let host_room: Box<dyn Fn() -> Option<u64>> = Box::new(|| None);
        let still_placed = if self.device.host_room().is_some() {
            0
        } else {
            self.pools.host_tier_bytes()
        };
        let remaining = || -> u64 {
            let room = host_room().unwrap_or_else(available);
            room.saturating_sub(still_placed)
        };
        let allowance = remaining();
        // The memory maps the process may still make: a driver maps for its
        // allocations (on Android a kgsl mapping each), and a process past
        // vm.max_map_count maps nothing more, the runtime's sandbox pool
        // among it. The walk leaves at least as many as the process held
        // when it began (what the load mapped before it, which the runtime
        // maps again at most after it); `None` where the host states no
        // limit it can read.
        let map_count = || {
            std::fs::read_to_string("/proc/self/maps")
                .ok()
                .map(|maps| maps.lines().count() as u64)
        };
        let max_maps = std::fs::read_to_string("/proc/sys/vm/max_map_count")
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
            .or_else(|| B::max_maps(self));
        let maps_before = map_count().unwrap_or(0);
        let mut dearest_maps = 0u64;
        // The process's maps as last read: the file lists every map, so a
        // read costs as many as the process holds (a kgsl map each driver
        // allocation, on Android). A recording makes them; a shape that
        // records none reads the count it left, re-read each 64 shapes.
        let mut maps_seen = map_count();
        let before = rss();
        let mut dearest = 0u64;
        let mut dearest_device = 0u64;
        let mut left_out: Option<(usize, &'static str)> = None;
        let started = crate::Instant::now();
        // The most command buffers one composition's bodies took.
        let mut dearest_cmds = 0u64;
        let _ = B::spent();
        // `flags`: 1 a capturing lane of the pageless form (its key rows
        // alone), 2 every lane reading out its class's outputs.
        for (at, (lanes, fed, carried, flags)) in shapes.iter().enumerate() {
            let used = rss().saturating_sub(before);
            // The next shape's bodies cost what the dearest so far did, on
            // each arm: on the host (its resident bytes) and on the device
            // (what the driver's budget says the process took, live). The
            // walk stops where either would not hold them: a body the device
            // cannot hold faults the driver.
            let next = dearest.saturating_mul(depth as u64);
            let next_device = dearest_device.saturating_mul(depth as u64);
            let device_short = next_device > 0 && self.device.left() < next_device;
            let host_short = remaining() < next;
            let (live_cmds, most_cmds) = B::command_buffers(self);
            let cmds_short = most_cmds.is_some_and(|most| {
                live_cmds.saturating_add(dearest_cmds.saturating_mul(depth as u64)) >= most
            });
            if at % 64 == 0 {
                maps_seen = map_count();
            }
            let maps_now = maps_seen;
            let maps_short = max_maps.zip(maps_now).is_some_and(|(most, now)| {
                now.saturating_add(dearest_maps.saturating_mul(depth as u64))
                    .saturating_add(maps_before)
                    >= most
            });
            let short = if device_short {
                Some("the device's memory")
            } else if host_short {
                Some("the host's memory")
            } else if cmds_short {
                Some("the driver's command buffers")
            } else if maps_short {
                Some("the process's memory maps")
            } else {
                arm_stop(started.elapsed(), used, next, allowance)
            };
            if let Some(short) = short {
                left_out = Some((at, short));
                break;
            }
            if at % 64 == 0 {
                tracing::info!(
                    walked = at,
                    of = shapes.len(),
                    families = armed_shapes,
                    host_bytes = rss().saturating_sub(before),
                    "the arm walk so far"
                );
            }
            if at % 256 == 0 {
                tracing::info!(
                    walked = at,
                    of = shapes.len(),
                    shapes_recording = armed_shapes,
                    host_bytes = rss().saturating_sub(before),
                    dearest,
                    maps = ?map_count(),
                    held = %B::held(),
                    "the arm walk so far"
                );
            }
            let families = self.recorded;
            for arm in 0..depth {
                let ahead = rss();
                let cmds_ahead = B::command_buffers(self).0;
                let maps_ahead = maps_seen;
                let left_ahead = self.device.left();
                let bodies_ahead = self.recorded;
                let owned = lanes
                    .iter()
                    .map(|&(class, rows)| {
                        let mut lane = self.naming_lane(class, rows)?;
                        // A capturing lane of a pageless form reads its key
                        // rows alone: its fire lays no page row.
                        if *flags & 1 != 0 {
                            lane.reads.retain(|read| read != SCORE_PAGES);
                        }
                        if *flags & 2 != 0 {
                            lane.reads.extend(readable[class].iter().cloned());
                        }
                        lane.by_ref = Some(self.pools.walk_refs(rows.div_ceil(page).max(1))?);
                        if *carried != Buffering::None {
                            let carry = u32::from(rows == 1 && decoding[class]);
                            self.rs_walk_lane(&mut lane, rows, carry)?;
                            // A tail-buffering prompt folds what its program
                            // accepted and buffers the rest (the lagged
                            // fold): all but its last row, its scans the
                            // folding ones beside the buffer's copy.
                            if rows >= 2
                                && *carried == Buffering::Tail
                                && let engine::fire::RsVerb::Buffer { fold, .. } = &mut lane.rs
                            {
                                *fold = engine::fire::FoldLen::Host(rows - 1);
                            }
                        }
                        Ok(lane)
                    })
                    .collect::<Result<Vec<NamingLane<B>>>>()?;
                let (mut seated, _, _) = lane_views(&owned);
                for (lane, &(class, rows)) in seated.iter_mut().zip(lanes) {
                    lane.pad = true;
                    lane.hosts = false;
                    if *fed && rows == 1 && decoding[class] {
                        lane.feed = Some(&cell);
                    }
                    if self.captures(class) {
                        lane.scores = arming_room.as_ref();
                    }
                }
                // The fire stages on the first free arm: the ones before
                // `arm` are held while it fires.
                for before in 0..arm {
                    self.arms.take(before);
                }
                self.walk_at = Some(at);
                let fired = self.fire_seated(&seated);
                self.walk_at = None;
                self.arm_filled = false;
                for before in 0..arm {
                    self.arms.give(before);
                }
                if let Err(fault) = fired {
                    // A driver out of what a recording takes (command buffers,
                    // descriptor pools, its memory) ends the walk where it
                    // stands, the rest stated eager, as the allowance does; any
                    // other failure fails the load.
                    let spent = B::spent();
                    if !spent {
                        tracing::error!(
                            %fault,
                            arm,
                            lanes = ?lanes,
                            "the arm walk's fire failed; the load fails with it"
                        );
                        self.arming = false;
                        return Err(fault);
                    }
                    tracing::warn!(
                        %fault,
                        arm,
                        walked = at,
                        "the arm walk ran the driver out of what a recording takes"
                    );
                    left_out = Some((at, "what the driver has for a recording"));
                    break;
                }
                // A body's cost: what it took of the host's memory or of the
                // device's (a driver that keeps its command buffers and
                // descriptors in device-visible memory), whichever is more.
                // An arm that recorded no body (its fill derived, laid or
                // walked into a family recorded before) cost none.
                if self.recorded == bodies_ahead {
                    recorded += 1;
                    continue;
                }
                let on_device = left_ahead.saturating_sub(self.device.left());
                let cost = rss().saturating_sub(ahead).max(on_device);
                dearest = dearest.max(cost);
                dearest_device = dearest_device.max(on_device);
                dearest_cmds =
                    dearest_cmds.max(B::command_buffers(self).0.saturating_sub(cmds_ahead));
                maps_seen = map_count();
                if let (Some(ahead), Some(after)) = (maps_ahead, maps_seen) {
                    dearest_maps = dearest_maps.max(after.saturating_sub(ahead));
                }
                recorded += 1;
            }
            if self.recorded > families {
                armed_shapes += 1;
            }
            if left_out.is_some() {
                break;
            }
        }
        if let Some((at, short)) = left_out {
            self.eager_steps.extend(tags[at..].iter().flatten());
            if steps.is_none() {
                self.eager_rows = (shapes[at..].iter())
                    .map(|(lanes, ..)| lanes.iter().map(|&(_, rows)| rows).sum())
                    .min();
            }
            let mut kinds = [0usize; 3];
            for (lanes, ..) in &shapes[at..] {
                kinds[usize::from(arm_rank(lanes).0)] += 1;
            }
            tracing::warn!(
                walked = at,
                of = shapes.len(),
                decodes = kinds[0],
                one_prompt = kinds[1],
                several_lanes_of_prompts = kinds[2],
                ms = started.elapsed().as_millis() as u64,
                host_bytes = rss().saturating_sub(before),
                allowance,
                device_left = self.device.left(),
                "the arm walk stopped at {short}: the compositions it left out run without a \
                 body armed before ready"
            );
        }
        self.arming = false;
        self.armed = true;
        tracing::info!(
            allowance,
            bodies = recorded,
            host_bytes = rss().saturating_sub(before),
            dearest,
            "the recorded bodies' host memory against the allowance"
        );
        Ok(recorded)
    }

    /// The score room the arm walk's capturing lanes lay their rows in: as
    /// a pair's is laid, a run of whole chunks right under the span, in one
    /// segment. `None` where the load captures no scores.
    fn arming_room(&self) -> Result<Option<DeviceCell<B>>> {
        let Some(rows) = self.span.capture() else {
            return Ok(None);
        };
        let lanes = self.budgets.tokens.max_lanes;
        let bytes = rows.region(lanes, lanes).1;
        let layout = self.pools.layout();
        let run = u32::try_from(bytes.div_ceil(layout.chunk_bytes.max(1))).unwrap_or(u32::MAX);
        let Some(first) = layout
            .total_chunks
            .checked_sub(self.pools.span_chunks())
            .and_then(|below| below.checked_sub(run))
        else {
            return Ok(None);
        };
        let (buffer, at) = self.pools.chunk_place(first)?;
        Ok(Some(DeviceCell {
            buffer: buffer.clone(),
            at,
            bytes,
        }))
    }

    fn walk_snapshot(&self, at: usize) -> Result<engine::fire::RsSnapshot> {
        let refs = self.pools.record_refs(None, at as u32)?.unwrap_or_default();
        Ok(engine::fire::RsSnapshot {
            row: 1,
            fixed: vec![(crate::store::layout::FIXED, refs)],
        })
    }

    /// One fire of `lanes`, each `(class, rows)`, staged and walked
    /// bind-only, its lanes buffering their rows where `rs` states the rows
    /// each carries ahead of its own; the arm it took.
    fn bind_fire(&mut self, lanes: &[(usize, u32)], rs: Option<RsWalk>) -> Result<usize> {
        let owned = lanes
            .iter()
            .enumerate()
            .map(|(at, &(class, rows))| {
                let mut lane = self.naming_lane(class, rows)?;
                match rs {
                    Some(RsWalk::Buffer(carried)) => self.rs_walk_lane(&mut lane, rows, carried)?,
                    Some(RsWalk::Snapshot) => lane.snapshots.push(self.walk_snapshot(at)?),
                    None if lanes.len() > self.held.len() => {
                        // Refs the pool takes as any lane's: a bind-only fire
                        // reads and writes none, and a load need lay no seat
                        // runs ([`Pools::walk_refs`]).
                        let page = self.pools.paging().page_size.max(1);
                        lane.by_ref = Some(self.pools.walk_refs(rows.div_ceil(page).max(1))?);
                    }
                    None => {}
                }
                // A lane whose rows are read where they lie puts none into
                // the table of rows read out: ahead of another class's lane
                // it names two that make no run, so that the rows read out
                // behind it start past the table's first.
                let rowed = (self.readout_for(class))
                    .is_some_and(|plane| self.readouts[plane].seam == Kind::Rows);
                if rowed && rows > 1 && at + 1 < lanes.len() && lanes[at + 1].0 != class {
                    lane.names = Some([1, 0]);
                }
                Ok(lane)
            })
            .collect::<Result<Vec<NamingLane<B>>>>()?;

        let (seated, media, clips) = lane_views(&owned);
        if seated.iter().any(|lane| !lane.refs) {
            let seats = self.pools.seat_segments();
            self.commit_segments(seats)?;
        }
        let prepared = self.stage(StepView {
            lanes: &seated,
            attachments: &[],
            media: &media,
            clips: &clips,
            folds: &[],
            done: None,
            guests: None,
            beams: &[],
        })?;
        let arm = prepared.arm;
        self.feed(&prepared)?;
        let place = At::new();
        self.walk_with(
            &prepared,
            false,
            false,
            true,
            &place,
            &mut Cursor::new(&place),
        )?;
        Ok(arm)
    }

    /// `lane` (of `rows` rows) as a load's walks make an rs lane: buffering
    /// its rows (`RsVerb::Buffer`, folded at 0) and carrying `carried` rows
    /// before them, which it replays from its buffer; its kv and rs pages
    /// named by ref, as a walk's lanes past the seats are (a walk reads and
    /// writes none of them), and a masked class's mask reaching the rows it
    /// carries too.
    fn rs_walk_lane(&self, lane: &mut NamingLane<B>, rows: u32, carried: u32) -> Result<()> {
        let page = self.pools.paging().page_size.max(1);
        lane.by_ref = Some(
            self.pools
                .walk_refs((rows + carried).div_ceil(page).max(1))?,
        );
        lane.carried = carried;
        if lane.mask.is_some() {
            let extent = rows + carried;
            lane.mask = Some(Masking::Extent(engine::fire::Mask::new(
                vec![0, extent],
                u64::from(extent),
            )));
        }
        let rs_page = self.rs_buffers.as_ref().map_or(1, |rs| rs.page_tokens());
        lane.rs = engine::fire::RsVerb::Buffer {
            pages: self
                .pools
                .walk_rs_refs((rows + carried).div_ceil(rs_page).max(1))?,
            base: 0,
            folded: 0,
            fold: engine::fire::FoldLen::Host(0),
            lineage: engine::fire::Lineage::Set,
        };
        Ok(())
    }

    /// The most lanes of `class` a fire assembles, where each carries an
    /// image or a clip: the images (or clips) the artifact was baked for.
    /// `None` for a class whose lanes carry no media.
    fn media_lanes(&self, class: usize) -> Option<u32> {
        let images = self
            .patch_seat
            .filter(|_| self.class_runs(class, poem_ir::RowAxis::Patches))
            .map(|seat| seat.images);
        let clips = self
            .voxel_seat
            .filter(|_| self.carries_clip(class))
            .map(|seat| seat.clips);
        let most = match (images, clips) {
            (Some(a), Some(b)) => a.min(b),
            (a, b) => a.or(b)?,
        };
        Some(u32::try_from(most).unwrap_or(u32::MAX).max(1))
    }

    /// Whether a load's walk (the bind walk's and the arm walk's alike)
    /// names a fire of `lanes`: no more images and clips than the load's
    /// seats take ([`Self::media_fit`]), no more rows read out than one fire
    /// serves ([`Self::readouts_fit`]), and no masked lane of more rows than
    /// its context (a top rung past it holds several lanes), whose mask no
    /// plane is laid for.
    fn walk_fits(&self, lanes: &[(usize, u32)]) -> bool {
        let context = self.paging().context();
        self.media_fit(lanes)
            && self.readouts_fit(lanes)
            && (lanes.iter()).all(|&(class, rows)| rows <= context || !self.masked.contains(class))
    }

    /// The clip a naming lane of `class` carries: the least of whole patches
    /// every conv reflecting its pads mirrors where it reads it, a smaller
    /// one a fire's to refuse (`reflect_refusal`), and every tiling of it
    /// holds a window of.
    fn naming_box(&self, class: usize) -> [u32; 3] {
        poem_exec::feeds::naming_clip(
            &self.trace,
            &self.compiled.classes,
            class,
            self.token_patches[class],
        )
    }

    /// Whether a walk's fire of `lanes` holds no more images, no more clips
    /// and no more of their voxels than the load's seats take.
    fn media_fit(&self, lanes: &[(usize, u32)]) -> bool {
        let carrying = |carries: &dyn Fn(usize) -> bool| {
            lanes.iter().filter(|&&(class, _)| carries(class)).count() as u64
        };
        self.patch_seat.is_none_or(|seat| {
            carrying(&|class| self.class_runs(class, poem_ir::RowAxis::Patches)) <= seat.images
        }) && self.voxel_seat.is_none_or(|seat| {
            let clips = carrying(&|class| self.carries_clip(class));
            // (a lone clip stands: a load no naming clip fits is refused
            // by that fire's name)
            // (grown by the widest growth among them, as a fire's are
            // counted: `compose`)
            let voxels = || -> u64 {
                let classes: std::collections::BTreeSet<usize> = (lanes.iter())
                    .map(|&(class, _)| class)
                    .filter(|&class| self.carries_clip(class))
                    .collect();
                let (n, d) = (classes.iter())
                    .filter_map(|&class| self.compiled.voxel_growth.get(class).copied())
                    .max_by(|a, b| {
                        let cross =
                            |a: &(u32, u32), b: &(u32, u32)| u64::from(a.0) * u64::from(b.1);
                        cross(a, b).cmp(&cross(b, a))
                    })
                    .unwrap_or((1, 1));
                let rows: u64 = (classes.into_iter())
                    .map(|class| {
                        carrying(&|held| held == class)
                            * self
                                .naming_box(class)
                                .map(u64::from)
                                .iter()
                                .product::<u64>()
                    })
                    .sum();
                (rows * u64::from(n)).div_ceil(u64::from(d.max(1)))
            };
            clips <= seat.clips && (clips <= 1 || voxels() <= seat.rows)
        })
    }

    /// Whether a lane of `class` carries a clip: where it reads a clip's own
    /// grid or rows (the voxel grid or a voxel input), on whichever row axis
    /// it reads them, and where it runs a voxel region (a decoder whose
    /// voxel rows come from a channel and read no grid of their own: SD 1.5's
    /// and SDXL's VAE decode, which the first alone would leave none). A
    /// class whose token rows read only their cells off the token grid
    /// carries none: a fire of no clip lays it one of no rows.
    fn carries_clip(&self, class: usize) -> bool {
        self.clip_reads[class].is_some() || self.class_runs(class, poem_ir::RowAxis::Voxels)
    }

    /// Whether a lane of `class` runs a region of `axis`.
    fn class_runs(&self, class: usize, axis: poem_ir::RowAxis) -> bool {
        self.compiled
            .template()
            .iter()
            .enumerate()
            .any(|(at, region)| self.compiled.axis_of(at) == axis && region.mask.contains(class))
    }

    /// A lane of `class` over `rows` token rows, carrying what a lane of
    /// the class must: its mask, its adapter, an image where the class runs
    /// the patch tower, a clip where it reads a clip's own grid or rows, and a cell for
    /// every guest input its class reads.
    fn naming_lane(&self, class: usize, rows: u32) -> Result<NamingLane<B>> {
        let word = self.compiled.classes.classes[class].word();
        let media = self
            .patch_seat
            .filter(|_| self.class_runs(class, poem_ir::RowAxis::Patches))
            .map(|seat| {
                // One image of one folded row, routed to the lane's first.
                let patches = self.patch_fold.max(1);
                let mut routes = vec![
                    if self.drops_patch_rows {
                        PATCH_ROUTE_DROP
                    } else {
                        0
                    };
                    patches as usize
                ];
                routes[0] = 0;
                NamingMedia {
                    rows: vec![patches],
                    patches: vec![0u8; patches as usize * seat.row_bytes as usize],
                    routes,
                    positions: vec![0i32; patches as usize * 3],
                    grids: vec![1, patches as i32, 1],
                }
            });
        let clip = self.voxel_seat.filter(|_| self.carries_clip(class));
        let boxes: Vec<[u32; 3]> = clip.iter().map(|_| self.naming_box(class)).collect();
        // A clip whose patches are the class's token rows carries as many
        // rows as its patches: a clip grown to its grids carries more than
        // one.
        let rows = match self.token_patches[class] {
            Some(p) if !p.contains(&0) => {
                let patches: u32 = (boxes.iter())
                    .map(|b| (0..3).map(|k| b[k] / p[k]).product::<u32>())
                    .sum();
                rows.max(patches)
            }
            _ => rows,
        };
        let voxels: u64 = boxes
            .iter()
            .map(|b| u64::from(b[0]) * u64::from(b[1]) * u64::from(b[2]))
            .sum();
        // Each voxel input the class reads, at its own row.
        let zeros = |row_bytes: u64| vec![0u8; (voxels * row_bytes) as usize];
        let mut payloads: Vec<(u32, Vec<u8>)> = Vec::new();
        if let Some(seat) = clip {
            payloads.extend(
                (self.feeds.inputs.iter())
                    .filter(|(input, readers)| input.voxel() && readers.contains(class))
                    .map(|(input, _)| (input.id, zeros(input.row_bytes()))),
            );
            // A class whose voxel regions read no input of its own (a
            // UNet's text beside its picture) lays the plan's first.
            if payloads.is_empty() {
                payloads.push(match self.voxel_inputs.first() {
                    Some(input) => (input.id, zeros(input.row_bytes())),
                    None => (0, zeros(seat.row_bytes)),
                });
            }
        }
        let mut inputs = Vec::new();
        for (seat, readers) in &self.feeds.inputs {
            if !readers.contains(class) || (seat.voxel() && !payloads.is_empty()) {
                continue;
            }
            let cells = if seat.per_lane() {
                1
            } else if seat.voxel() {
                voxels
            } else {
                u64::from(rows)
            };
            let bytes = cells * seat.row_bytes();
            // A cell the device keeps arrives f32 and is cast where the
            // seat is bf16: the one kernel a fire asks for beside its walk.
            let cell = if B::CHANNEL_CELLS && seat.dtype == Dtype::Bf16 {
                InputCell::Device {
                    cell: DeviceCell {
                        buffer: crate::backend::Buffer::<B>::host(
                            &self.device,
                            bytes * 2,
                            crate::books::owners::CHANNELS,
                        )?,
                        at: 0,
                        bytes: bytes * 2,
                    },
                    dtype: eta_ir::types::Dtype::F32,
                }
            } else {
                InputCell::Host {
                    bytes: vec![0u8; bytes as usize],
                    dtype: eta_ir::types::Dtype::I32,
                }
            };
            inputs.push((
                engine::fire::InputFeed {
                    id: seat.id,
                    channel: engine::channel::ChannelId(0),
                },
                cell,
            ));
        }
        Ok(NamingLane {
            word,
            tokens: vec![0u32; rows as usize],
            mask: self
                .masked
                .contains(class)
                .then(|| Masking::Extent(engine::fire::Mask::new(vec![0, rows], u64::from(rows)))),
            adapter: self.corrected.contains(class).then_some(0),
            media,
            boxes,
            payloads,
            inputs,
            reads: self
                .readouts
                .iter()
                .filter(|plane| plane.captured.is_some() && plane.classes.contains(class))
                .map(|plane| plane.output.clone())
                .collect(),
            by_ref: None,
            rs: engine::fire::RsVerb::Fold,
            carried: 0,
            names: None,
            snapshots: Vec::new(),
        })
    }

    /// The lanes of a fire of `rows` rows of `class` alone: as many as its
    /// seats take.
    fn alone(&self, class: usize, rows: u64) -> Vec<(usize, u32)> {
        let seat = self.seat_rows().unwrap_or(rows);
        let slots = (self.held.len() as u64).max(1);
        let lanes = rows.div_ceil(seat).clamp(1, slots);
        (0..lanes)
            .map(|at| {
                let rows = (rows.saturating_sub(at * seat)).clamp(1, seat);
                (class, u32::try_from(rows).unwrap_or(u32::MAX))
            })
            .collect()
    }

    /// The rows one seat holds, where the pool pages them.
    fn seat_rows(&self) -> Option<u64> {
        let paging = self.pools.paging();
        match u64::from(paging.pages_per_slot) * u64::from(paging.page_size) {
            0 => None,
            seat => Some(seat),
        }
    }
}

impl<B: Serve> Shell<Named<B>> {
    /// The fires that cut a mask into runs. A fire's rows go in the class
    /// order, so a mask the order leaves in more than one run is cut by
    /// three lanes in the order's turn, the middle one outside the mask.
    /// Each such mask gives one, where the shell may move the mask's rows
    /// together and launch once, whether or not its lanes state attention
    /// masks (per-row data a copied window carries). Token rows only: a
    /// patch or voxel mask in runs is a fire the shell refuses.
    ///
    /// A mask's three are classes whose fires the kernels admit where there
    /// are such: a class in `refused` only where no other three cut it. Three
    /// whose lanes carry more clips (or images) than the seats hold are none:
    /// no serving fire is such, so a mask only they would cut is never cut.
    fn cuts(&self, refused: &[bool]) -> Vec<Cut> {
        let axis = poem_ir::RowAxis::Tokens;
        let Some(order) = self.compiled.order_for(axis) else {
            return Vec::new();
        };
        let classes = self.compiled.classes.classes.len();
        let order = order.class_order(&poem_ir::ClassSet::of(0..classes));
        let mut seen: Vec<&poem_ir::ClassSet> = Vec::new();
        let mut cuts: Vec<Cut> = Vec::new();
        for (at, region) in self.compiled.template().iter().enumerate() {
            // A region the compiler promised whole comes in one run under
            // every fire it admits; a fire that cut it is refused.
            if self.compiled.axis_of(at) != axis
                || seen.contains(&&region.mask)
                || fallback::promised(&self.compiled, axis, region)
                || fallback::bound(&self.compiled, axis, &region.mask) <= 1
            {
                continue;
            }
            seen.push(&region.mask);
            let three = |admitted: bool| {
                for (first, &a) in order.iter().enumerate() {
                    if !region.mask.contains(a as usize) {
                        continue;
                    }
                    for (between, &b) in order.iter().enumerate().skip(first + 1) {
                        if region.mask.contains(b as usize) {
                            continue;
                        }
                        for &c in &order[between + 1..] {
                            let trio = [a as usize, b as usize, c as usize];
                            // Three lanes of one row each, as the walk fires
                            // them: no more clips (or images) than the seats
                            // hold, as no serving fire does.
                            if region.mask.contains(c as usize)
                                && !(admitted && trio.iter().any(|class| refused[*class]))
                                && self.media_fit(&trio.map(|class| (class, 1)))
                            {
                                return Some(trio);
                            }
                        }
                    }
                }
                None
            };
            if let Some(trio) = three(true).or_else(|| three(false))
                && !cuts.contains(&trio)
            {
                cuts.push(trio);
            }
        }
        cuts
    }

    /// Stages and walks one fire of `lanes`, each a class and its rows, and
    /// notes into `found` the regions it ran and what each dispatched.
    ///
    /// A fire the kernels refuse is answered with the refusal: a serving
    /// fire of these classes is refused in the same words at the same
    /// kernel, before it asks for a pipeline past it, so its regions count
    /// as run and nothing of it is counted.
    fn name_fire(
        &mut self,
        lanes: &[(usize, u32)],
        found: &mut Found,
        rs: Option<RsWalk>,
    ) -> Result<Option<poem_exec::KernelError>> {
        let owned = lanes
            .iter()
            .enumerate()
            .map(|(at, &(class, rows))| {
                let mut lane = self.naming_lane(class, rows)?;
                match rs {
                    Some(RsWalk::Buffer(carried)) => {
                        self.rs_walk_lane(&mut lane, rows, carried)?;
                    }
                    Some(RsWalk::Snapshot) => lane.snapshots.push(self.walk_snapshot(at)?),
                    None => {}
                }
                Ok(lane)
            })
            .collect::<Result<Vec<NamingLane<Named<B>>>>>()?;
        let (seated, media, clips) = lane_views(&owned);
        // Its seat-addressed lanes read the seats' runs: back their segments
        // before staging, as a direct fire does (`Shell::fire_seated`).
        if seated.iter().any(|lane| !lane.refs) {
            let seats = self.pools.seat_segments();
            self.commit_segments(seats)?;
        }
        let prepared = self.stage(StepView {
            lanes: &seated,
            attachments: &[],
            media: &media,
            clips: &clips,
            folds: &[],
            done: None,
            guests: None,
            beams: &[],
        })?;
        let mut whole = Vec::with_capacity(self.compiled.template().len());
        for (at, region) in self.compiled.template().iter().enumerate() {
            let spans = prepared
                .descriptor
                .table(self.compiled.axis_of(at))
                .spans(&region.mask);
            found.walked[at] |= spans.iter().any(|span| span.rows > 0);
            found.cut[at] |= spans.len() > 1;
            whole.push(spans.len() <= 1);
        }
        self.feed(&prepared)?;
        let place = At::new();
        let mut sink = Counting {
            cursor: Cursor::new(&place),
            names: &self.pipelines.0,
            began: 0,
            made: Vec::with_capacity(whole.len()),
        };
        match self.walk_with(&prepared, false, false, false, &place, &mut sink) {
            Ok(_) => {}
            Err(Fault::Fire(poem_exec::Error::Kernel(refusal))) => {
                self.pipelines.0.abandon();
                return Ok(Some(refusal));
            }
            Err(fault) => return Err(fault),
        }
        let Counting { made, .. } = sink;
        let fire = self.pipelines.0.take_dispatches();
        for (at, &made) in made.iter().enumerate() {
            if whole[at] {
                found.launch[at] = found.launch[at].max(made);
            }
            found.whole[at] = found.whole[at].max(made);
        }
        found.rest = found.rest.max(fire - made.iter().sum::<u32>());
        Ok(None)
    }

    /// Names what this load's fires ask for from fires at one rung of the
    /// span, `rung` or the smallest where every mix runs: a fire of each
    /// class alone, and a fire
    /// for each way a mix of classes cuts a mask into runs
    /// ([`Shell::cuts`]), staged and walked as a serving fire is, into the
    /// sink that fires nothing. One rung names what every rung does: a host
    /// that picks its kernel by a fire's rows names every kernel its widths
    /// allow and the longest way it can take, so neither the kernels nor
    /// the dispatches of a fire change with its rows (the suite holds every
    /// rung to this one's), but a prefill under a work budget, which counts
    /// at the most rows a fire of the load brings, as the naming sink states
    /// them ([`crate::kernels_slang::Naming::most_rows`]). A mix runs at three
    /// lanes of a row or more each. A fire makes at
    /// most what the rung's fires made outside their regions and of each
    /// region, a region the walk launches a run at a time counted at every
    /// run its mask can come in. A region no such fire runs, or one in runs
    /// that no fire cut, has kernels this cannot name, and refuses the load
    /// here.
    ///
    /// A class whose fire alone the kernels refuse is held unservable: said
    /// once, here, and the load stands; a bind that only such classes serve
    /// is refused at the bind ([`crate::naming::refuses`]). Where no class is
    /// left to answer a request, the load is refused
    /// ([`crate::naming::serves_none`]). A mix the kernels refuse of classes
    /// they admit alone refuses the load.
    fn asks(mut self, rung: Option<u32>) -> Result<Asks> {
        let regions = self.compiled.template().len();
        let span: Vec<u32> = self.span.rungs().iter().map(|rung| rung.tokens).collect();
        let mixes = self.held.len() >= naming_lanes() as usize;
        let rungs: Vec<u32> = rung
            .or_else(|| {
                span.iter()
                    .copied()
                    .filter(|&tokens| !mixes || tokens >= naming_lanes())
                    .min()
            })
            .or_else(|| span.iter().copied().max())
            .into_iter()
            .collect();
        self.pipelines
            .0
            .bound_rows(span.iter().copied().max().unwrap_or(1));
        let classes = self.compiled.classes.classes.len();
        let lane_classes = self.classes();
        let facts = self.trace.facts.clone();
        let refused = |class: usize, refusal: &poem_exec::KernelError| crate::naming::Unservable {
            class,
            what: (lane_classes.classes.get(class)).map_or_else(String::new, |of| {
                crate::naming::plainly(&facts, &of.words, &of.outputs)
            }),
            why: refusal.to_string(),
        };
        let mut unservable: Vec<crate::naming::Unservable> = Vec::new();
        let mut mixes: Vec<(Cut, poem_exec::KernelError)> = Vec::new();
        // The launches the walk makes of a region at most: its mask's runs
        // in the class order, or one where it launches a cut region once.
        let runs: Vec<u32> = self
            .compiled
            .template()
            .iter()
            .enumerate()
            .map(|(at, region)| {
                let axis = self.compiled.axis_of(at);
                if fallback::promised(&self.compiled, axis, region)
                    || fallback::grouped(&self.compiled, axis, region.nodes.clone())
                {
                    1
                } else {
                    fallback::bound(&self.compiled, axis, &region.mask)
                }
            })
            .collect();
        // (a region of no class: no output reads what it makes, so no fire
        // runs it, and none asks for its kernels)
        let mut walked: Vec<bool> = (self.compiled.template().iter())
            .map(|region| region.mask.is_empty())
            .collect();
        let mut cut = vec![false; regions];
        let mut mixed = false;
        let mut dispatches = 0;
        for tokens in rungs {
            let tokens = tokens.max(1);
            let mut found = Found::new(regions);
            for class in 0..classes {
                let lanes = self.alone(class, u64::from(tokens));
                if let Some(refusal) = self.name_fire(&lanes, &mut found, None)?
                    && !unservable.iter().any(|held| held.class == class)
                {
                    tracing::warn!(
                        class,
                        rung = tokens,
                        "the kernels refuse a fire of this lane class, so the load holds it \
                         unservable and refuses a bind that only such classes serve: {refusal}"
                    );
                    unservable.push(refused(class, &refusal));
                }
            }
            // A step of each servable class: lanes of a row each, which
            // walk their keys as decodes (whole, or split by the device's
            // want) where a lane of the rung's rows walks them as a prompt.
            // At a rung of one row the fires above were these; the cuts
            // below hold such lanes only where their trio is servable.
            if tokens > 1 {
                let lanes = tokens.min(u32::try_from(self.held.len()).unwrap_or(u32::MAX));
                let servable: Vec<usize> = (0..classes)
                    .filter(|&c| !unservable.iter().any(|held| held.class == c))
                    .collect();
                for class in servable {
                    // A class whose lanes each carry a clip (or an image)
                    // steps no more of them than the seat holds, nor more
                    // than its voxels do.
                    let most = self.media_lanes(class).unwrap_or(u32::MAX);
                    let mut step = vec![(class, 1); lanes.clamp(1, most) as usize];
                    while step.len() > 1 && !self.media_fit(&step) {
                        step.pop();
                    }
                    if let Some(refusal) = self.name_fire(&step, &mut found, None)? {
                        tracing::warn!(
                            class,
                            rung = tokens,
                            "the kernels refuse a step of this lane class, so the load holds it \
                             unservable and refuses a bind that only such classes serve: {refusal}"
                        );
                        unservable.push(refused(class, &refusal));
                    }
                }
            }
            // Three lanes of a row or more each.
            if tokens >= naming_lanes() && self.held.len() >= naming_lanes() as usize {
                mixed = true;
                let third = u64::from(tokens / naming_lanes());
                let rows = self.seat_rows().map_or(third, |seat| third.min(seat)) as u32;
                let refused: Vec<bool> = (0..classes)
                    .map(|class| unservable.iter().any(|held| held.class == class))
                    .collect();
                for trio in self.cuts(&refused) {
                    let lanes = trio.map(|class| (class, rows));
                    if let Some(refusal) = self.name_fire(&lanes, &mut found, None)? {
                        mixes.push((trio, refusal));
                    }
                }
            }
            // Where the trace buffers a recurrence, a lane of each servable
            // class buffering its rows, and one replaying a page it carries:
            // a speculative fire's committed scans and the buffer's gather.
            if let Some(page) = self
                .rs_buffers
                .as_ref()
                .filter(|_| self.rs_layout.is_some())
                .map(|rs| rs.page_tokens())
            {
                for class in
                    (0..classes).filter(|&c| !unservable.iter().any(|held| held.class == c))
                {
                    for (rows, carried) in [(tokens.min(page), 0), (1, page)] {
                        if let Some(refusal) = self.name_fire(
                            &[(class, rows)],
                            &mut found,
                            Some(RsWalk::Buffer(carried)),
                        )? {
                            return Err(Fault::Fire(poem_exec::Error::Kernel(refusal)));
                        }
                    }
                }
            }
            // Where a prompt's lane lands its state as of rows inside it, a
            // lane of each servable class run whole that snapshots: the
            // chunked scans' snapshot twins (`StatePool::entry`).
            if self.snaps.is_some() {
                let seat = self.seat_rows().unwrap_or(u64::from(tokens));
                let rows = u32::try_from(u64::from(tokens).min(seat).max(2)).unwrap_or(u32::MAX);
                for class in
                    (0..classes).filter(|&c| !unservable.iter().any(|held| held.class == c))
                {
                    if let Some(refusal) =
                        self.name_fire(&[(class, rows)], &mut found, Some(RsWalk::Snapshot))?
                    {
                        return Err(Fault::Fire(poem_exec::Error::Kernel(refusal)));
                    }
                }
            }
            dispatches = dispatches.max(found.most(&runs));
            for at in 0..regions {
                walked[at] |= found.walked[at];
                cut[at] |= found.cut[at];
            }
        }
        if let Some(held) = crate::naming::serves_none(&unservable, &lane_classes) {
            return Err(Fault::Residency(format!(
                "this deployment cannot serve any request: the kernels refuse every pass that \
                 answers one, as {}: {}",
                held.what, held.why
            )));
        }
        // A refused mix is its unservable class's refusal, said above; one
        // of classes the kernels admit alone is a fire of servable binds
        // the load cannot name, whatever rung the classes were found at.
        let admitted = mixes.into_iter().find(|(trio, _)| {
            !trio
                .iter()
                .any(|class| unservable.iter().any(|held| held.class == *class))
        });
        if let Some((_, refusal)) = admitted {
            return Err(Fault::Fire(poem_exec::Error::Kernel(refusal)));
        }
        if let Some(region) = walked.iter().position(|walked| !walked) {
            let nodes = &self.compiled.template()[region].nodes;
            return Err(program(
                "serve::asks",
                format!(
                    "region {region} (nodes {}..{}) runs in no fire the load could name its \
                     kernels from, so a fire of it would ask for a pipeline the load did not \
                     build",
                    nodes.start, nodes.end
                ),
            ));
        }
        let uncut = (0..regions).find(|&at| {
            mixed
                && !cut[at]
                && self.compiled.axis_of(at) == poem_ir::RowAxis::Tokens
                && !fallback::promised(
                    &self.compiled,
                    poem_ir::RowAxis::Tokens,
                    &self.compiled.template()[at],
                )
                && fallback::bound(
                    &self.compiled,
                    poem_ir::RowAxis::Tokens,
                    &self.compiled.template()[at].mask,
                ) > 1
        });
        if let Some(region) = uncut {
            let nodes = &self.compiled.template()[region].nodes;
            return Err(program(
                "serve::asks",
                format!(
                    "region {region} (nodes {}..{}) comes in more than one run under the class \
                     order and no fire the load named cut it, so a fire that does would ask \
                     for what the load did not name",
                    nodes.start, nodes.end
                ),
            ));
        }
        // A fire's beam groups run their step and copies ahead of its
        // forward, outside its walk (`Shell::feed`): every load serves
        // them, so it names their kernels with its own.
        for fire in crate::kernels_slang::runtime::beam::kernels() {
            self.pipelines.0.name(fire).map_err(crate::error::kernel)?;
        }
        Ok(Asks {
            kernels: self.pipelines.0.kernels(),
            dispatches,
            unservable,
            rungs: span,
        })
    }
}

/// Where a held load seats every atom of its weight shapes: each shape's
/// in chunks of its own from chunk `first` on, a token-id table's blocks
/// and a routed bank's experts alike. The budget decides: the seating
/// stands where it `fits` the `room` chunks the pool has past its
/// activation span (`Shell::preseat_weights`), else the runtime places them
/// and the cache streams.
struct HeldSeats {
    /// Each shape's first slot.
    seated: Vec<(engine::chunk::ShapeId, u32)>,
    resident: Vec<engine::chunk::ResidentWeight>,
    /// The chunk past the last a shape takes.
    end: u32,
    fits: bool,
}

fn held_seats(shapes: &[engine::chunk::WeightShape], first: u32, room: u32) -> HeldSeats {
    let mut end = first;
    let mut resident = Vec::new();
    let mut seated = Vec::with_capacity(shapes.len());
    for shape in shapes {
        let per = shape.slots_per_chunk.max(1);
        seated.push((shape.id, end * per));
        resident.extend((0..shape.count).map(|atom| engine::chunk::ResidentWeight {
            atom: engine::chunk::WeightAtom {
                shape: shape.id,
                atom,
            },
            slot: end * per + atom,
        }));
        end += shape.count.div_ceil(per);
    }
    HeldSeats {
        seated,
        resident,
        end,
        fits: end <= room,
    }
}

#[cfg(test)]
mod held_tables {
    use super::held_seats;
    use engine::chunk::{ShapeId, WeightKind, WeightShape};

    fn table(id: u32, count: u32, per: u32) -> WeightShape {
        WeightShape {
            id: ShapeId(id),
            kind: WeightKind::Rows,
            slot_bytes: 1 << 20,
            slots_per_chunk: per,
            count,
            floor_slots: 1,
            name: format!("table{id}"),
            seated: None,
            lendable: 0,
            reclaimable: false,
        }
    }

    /// A held load's token-id table is seated whole where the pool past
    /// its activation span holds it, and left to the runtime (streamed)
    /// where it does not: the budget decides, nothing else.
    #[test]
    fn a_token_id_table_is_seated_where_the_budget_holds_it() {
        // gemma-4-E2B's per-layer table on an L40S: 2,048 blocks two a
        // chunk past 3 seat chunks, in a pool of 4,125 with 197 spanned.
        let shapes = [table(9, 2048, 2)];
        let seats = held_seats(&shapes, 1 + 3, 4125 - 197);
        assert!(seats.fits, "a roomy budget seats it");
        assert_eq!(seats.end, 4 + 1024);
        assert_eq!(seats.seated, vec![(ShapeId(9), 8)]);
        assert_eq!(seats.resident.len(), 2048);
        assert_eq!(seats.resident.last().map(|r| r.slot), Some(8 + 2047));
        // Exactly the room: seated; a chunk short: streamed.
        assert!(held_seats(&shapes, 4, 1028).fits);
        assert!(!held_seats(&shapes, 4, 1027).fits);
        // A tight budget (a pool of 900 chunks): streamed.
        assert!(!held_seats(&shapes, 4, 900 - 197).fits);
        // Shapes follow each other a chunk boundary apart.
        let two = held_seats(&[table(9, 3, 2), table(10, 4, 4)], 1, 4);
        assert_eq!(two.seated, vec![(ShapeId(9), 2), (ShapeId(10), 12)]);
        assert_eq!(two.end, 1 + 2 + 1);
        assert!(two.fits);
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, ReadSpan, ReadoutPlane, SpanCopy, readout_seat, span_copies, worded};
    use poem_ir::Dtype;

    /// An arm walk that stops early has armed what a load fires most, and
    /// one that ends in time and small is never cut.
    #[test]
    fn an_arm_walk_takes_the_likeliest_first_and_stops_at_its_bounds() {
        use super::{ARM_TIME, arm_rank, arm_stop};
        let decode = |lanes: usize| vec![(0, 1); lanes];
        let mut walk = vec![
            vec![(1, 2), (0, 1)],
            vec![(1, 8192)],
            vec![(1, 2), (1, 2)],
            decode(512),
            vec![(1, 2)],
            decode(1),
        ];
        walk.sort_by_key(|lanes| arm_rank(lanes));
        let want = [
            decode(1),
            decode(512),
            vec![(1, 2)],
            vec![(1, 8192)],
            vec![(1, 2), (0, 1)],
            vec![(1, 2), (1, 2)],
        ];
        assert_eq!(walk, want);

        let (ms, gib) = (std::time::Duration::from_millis, 1u64 << 30);
        // A 4B dense model's whole walk: 2.4 s and 563 MB, 8 GiB free.
        assert_eq!(arm_stop(ms(2400), 563 << 20, 20 << 20, 8 * gib), None);
        assert!(arm_stop(ARM_TIME, 0, 0, 8 * gib).is_some());
        assert_eq!(arm_stop(ms(1), 2 * gib - 1, 1, 8 * gib), None);
        assert!(arm_stop(ms(1), 2 * gib, 1, 8 * gib).is_some());
    }

    /// A voxel ceiling fitted to memory that laid no rung says why: where
    /// its least rung's widest reservation lies in one binding (ACE-Music's
    /// 0 MiB, LTX-2.5's 11 MiB, against 4095 MiB) that rung's own refusal,
    /// not the binding; where it does not, the binding.
    #[test]
    fn a_voxel_ceiling_that_lays_no_rung_names_its_least_rungs_refusal() {
        use crate::store::pool::{PAST_ONE_BINDING, PAST_THE_POOL, Rung};
        let binding = 4095u64 << 20;
        let narrow = Rung {
            tokens: 1,
            act: 1,
            left: 0,
            widest: 11 << 20,
        };
        let said = super::no_voxel_ceiling(
            (1 << 30, 1),
            &narrow,
            Some(PAST_THE_POOL),
            binding,
            "maxBufferSize",
        );
        assert!(
            said.contains(&format!(
                "its least rung of 1 tokens is refused: {PAST_THE_POOL}"
            )),
            "{said}"
        );
        assert!(!said.contains("past the 4095 MiB"), "{said}");
        let wide = Rung {
            widest: 5000 << 20,
            ..narrow
        };
        let said = super::no_voxel_ceiling(
            (1 << 30, 1),
            &wide,
            Some(PAST_ONE_BINDING),
            binding,
            "maxBufferSize",
        );
        assert!(
            said.contains("5000 MiB, past the 4095 MiB one binding holds (maxBufferSize)"),
            "{said}"
        );
    }

    /// An arm's readout seat holds a fire's every kind of row beside the
    /// others, each row of a plane of several layers once a layer: the
    /// readout plane at the readouts ceiling, the row plane (three hidden
    /// layers) at the fire's tokens, as the fire's spans count them.
    #[test]
    fn a_readout_seat_holds_each_kind_and_each_layer() {
        let plane = |seam: Kind, layers: u32, width: u32| ReadoutPlane {
            values: (0..layers).map(poem_ir::ValueId).collect(),
            output: String::new(),
            seam,
            classes: poem_ir::ClassSet::default(),
            width,
            dtype: Dtype::Bf16,
            voxels: false,
            captured: None,
        };
        let budget = poem_compiler::Budget {
            max_lanes: 4,
            max_tokens: 64,
            buckets: vec![16, 64],
            max_adapters: 0,
            readouts_per_lane: 4,
            lane_readouts: 0,
        };
        let planes = [plane(Kind::Readout, 1, 32), plane(Kind::Rows, 3, 8)];
        let readouts = poem_compiler::arena::readouts_ceiling(&budget);
        assert_eq!(readouts, 16);
        assert_eq!(
            readout_seat(&planes, &budget, 0, None),
            16 * 32 * 2 + 64 * 8 * 2 * 3
        );
    }

    const SENTINEL: u8 = 0xAA;
    const ROW_BYTES: u64 = 16;
    const LAYERS: [u64; 2] = [1000, 5000];
    const PICKS: [u64; 3] = [7, 2, 9];

    /// A span's buffer whose every byte names its place: no row of one
    /// layer reads like a row of another.
    fn source() -> Vec<u8> {
        (0..8000).map(|at| (at % 251) as u8).collect()
    }

    /// The seat after `copies` land in one filled with [`SENTINEL`].
    fn landed(copies: &[SpanCopy], from: &[u8]) -> Vec<u8> {
        let mut seat = vec![SENTINEL; 256];
        for copy in copies {
            let (f, t, n) = (copy.from as usize, copy.to as usize, copy.bytes as usize);
            seat[t..t + n].copy_from_slice(&from[f..f + n]);
        }
        seat
    }

    /// Two layers of three picked rows, four f32 wide, at byte 32.
    fn table_span() -> ReadSpan {
        ReadSpan {
            lane: 0,
            first: 0,
            rows: 3,
            plane: 0,
            at: 32,
            width: 4,
            layers: 2,
            dtype: Dtype::F32,
            direct: false,
            own: true,
            hosted: true,
            seated: true,
            spanned: false,
        }
    }

    /// Whether every byte a reader takes of `span` in `seat` is the layer's
    /// own picked row, layer after layer, and nothing past it was touched.
    fn reads_whole(span: &ReadSpan, seat: &[u8], from: &[u8]) -> bool {
        let (at, end) = (span.at as usize, (span.at + span.bytes()) as usize);
        let read = &seat[at..end];
        let rows = PICKS.len();
        let each = LAYERS.iter().enumerate().all(|(layer, base)| {
            PICKS.iter().enumerate().all(|(k, row)| {
                let to = (layer * rows + k) * ROW_BYTES as usize;
                let want = (base + row * ROW_BYTES) as usize;
                read[to..to + ROW_BYTES as usize] == from[want..want + ROW_BYTES as usize]
            })
        });
        each && seat[..at].iter().all(|&b| b == SENTINEL)
            && seat[end..].iter().all(|&b| b == SENTINEL)
    }

    /// A table span lands each layer's picked rows, layer after layer:
    /// every byte a reader takes of it (`ReadSpan::bytes` from `at`) is one
    /// the copies wrote.
    #[test]
    fn a_table_span_lands_every_layer_of_its_rows() {
        let span = table_span();
        let from = source();
        let copies = span_copies(&span, &LAYERS, ROW_BYTES, |k| PICKS[k as usize]);
        assert_eq!(span.bytes(), 2 * 3 * ROW_BYTES);
        assert!(reads_whole(&span, &landed(&copies, &from), &from));
    }

    /// Rows of an odd count of 16-bit values, the first of them mid-word:
    /// one copy of whole words, and a reader finds them where the span says.
    #[test]
    fn odd_rows_move_as_whole_words() {
        let mut span = ReadSpan {
            first: 1,
            rows: 2,
            width: 7,
            layers: 1,
            dtype: Dtype::Bf16,
            direct: true,
            ..table_span()
        };
        let from: Vec<u8> = (0..64).collect();
        let copies = span_copies(&span, &[4], 14, u64::from);
        let copies = worded(&mut span, copies);
        assert!((copies.iter()).all(|c| (c.from | c.to | c.bytes).is_multiple_of(4)));
        let seat = landed(&copies, &from);
        assert_eq!(seat[span.at as usize..][..28], from[4 + 14..][..28]);
        assert!(copies[0].to + copies[0].bytes <= 32 + span.seat_bytes());
    }
}

#[cfg(test)]
mod settle_row_tests {
    use super::{ROW_KEPT, ROW_KEPT_UNNAMED, ROW_REPLACED, kept_row, layered, nearest, row_tactic};
    use crate::kernels_slang::linear::gemm::Tactic;

    /// A load whose stored settle decided one range serves a committed one's
    /// picks at the ranges it did not: each range by the nearest settle that
    /// states it, so a range weighed here changes that range's pick alone.
    #[test]
    fn a_partial_stored_settle_leaves_the_committed_picks_at_the_other_ranges() {
        let of = |vector| [ROW_KEPT, vector, 0, 0];
        let row = |bottom, top, vector| {
            let [kept, v, wide, tier] = of(vector);
            [bottom, top, kept, v, wide, tier]
        };
        let (committed, stored) = ([row(1, 1, 1), row(2, 2, 4)], [row(1, 1, 8)]);
        let ranges = std::collections::VecDeque::from([(1, 1), (2, 2), (3, 4)]);
        let cold = layered(&ranges, &[&committed], |_| true);
        let got = |picks: &[((u32, u32), Tactic, usize)]| {
            picks
                .iter()
                .map(|&(r, t, at)| (r, t.vector, at))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            got(&cold),
            [((1, 1), 1, 0), ((2, 2), 4, 0)],
            "3-4 rows: the curves'"
        );
        // One range decided by the stored settle: the other range is served
        // the committed pick, as before it.
        let left = std::collections::VecDeque::from([(2, 2), (3, 4)]);
        assert_eq!(
            got(&layered(&left, &[&stored, &committed], |_| true)),
            [((2, 2), 4, 1)]
        );
        // A stored row under a changed key serves its range over the
        // committed one's; a kernel not built, and a row naming none, keep
        // the curves' pick.
        assert_eq!(
            got(&layered(&ranges, &[&stored, &committed], |_| true)),
            [((1, 1), 8, 0), ((2, 2), 4, 1)]
        );
        assert_eq!(
            got(&layered(&ranges, &[&stored, &committed], |t| t.vector != 8)),
            [((2, 2), 4, 1)]
        );
        let unnamed = [[1, 1, ROW_KEPT_UNNAMED, 0, 0, 0]];
        assert_eq!(
            got(&layered(&ranges, &[&unnamed, &committed], |_| true)),
            [((2, 2), 4, 1)]
        );
    }

    /// At a rung of another key (a phone whose available memory moved), the
    /// one range the last boot stored does not drop the committed picks: each
    /// settle of another key is a layer, the most planes shared first, the
    /// stored first on a tie.
    #[test]
    fn a_stored_range_of_another_key_leaves_the_committed_picks_of_another_key() {
        let settle =
            |of, planes: &[(u32, u32)], ranges: &[[u32; 6]]| profile::curves::DenseSettled {
                method: 1,
                of,
                code: 0,
                ranges: ranges.to_vec(),
                planes: planes.to_vec(),
            };
        let mine = [(1024, 2048), (4096, 1024)];
        let row = |bottom, top, vector| [bottom, top, ROW_KEPT, vector, 0, 0];
        let stored = settle(1, &mine, &[row(1, 1, 8)]);
        let committed = settle(2, &mine, &[row(1, 1, 1), row(2, 2, 4)]);
        let fewer = settle(3, &mine[..1], &[row(3, 4, 16)]);
        let apart = settle(4, &[(7, 7)], &[row(3, 4, 2)]);
        let own = settle(9, &[], &[row(5, 8, 2)]);
        let all = [
            ("stored", &stored),
            ("committed", &fewer),
            ("committed", &apart),
            ("committed", &committed),
            ("committed", &own),
        ];
        let near = nearest(9, &mine, &all);
        assert_eq!(
            near.iter()
                .map(|(_, s, shared)| (s.of, *shared))
                .collect::<Vec<_>>(),
            [(9, None), (1, Some(2)), (2, Some(2)), (3, Some(1))]
        );
        let layers: Vec<&[[u32; 6]]> = near.iter().map(|(_, s, _)| s.ranges.as_slice()).collect();
        let left = std::collections::VecDeque::from([(1, 1), (2, 2), (3, 4), (9, 16)]);
        let got: Vec<_> = layered(&left, &layers, |_| true)
            .iter()
            .map(|&(r, t, _)| (r, t.vector))
            .collect();
        assert_eq!(got, [((1, 1), 8), ((2, 2), 4), ((3, 4), 16)]);
    }

    /// A settle row names the kernel it kept where every plane took one, and
    /// a load reads it back as that kernel; a row that names none (an old
    /// row's 0) serves the curves' pick, never a guess.
    #[test]
    fn a_kept_row_names_its_kernel_and_an_unnamed_one_serves_the_curves() {
        let gemv = Tactic {
            tier: crate::kernels_slang::Tier::Baseline,
            vector: 8,
            wide: false,
        };
        let standing = crate::dense::Dense::path(&[1, 2, 4, 8], |_| gemv);
        let row = kept_row(&standing, 5, 8);
        assert_eq!(row[2], ROW_KEPT);
        assert_eq!(row_tactic(row), Some(gemv), "the kept kernel read back");
        assert_eq!(
            row_tactic([5, 8, ROW_KEPT_UNNAMED, 0, 0, 0]),
            None,
            "the curves' pick"
        );
        assert_eq!(
            row_tactic([5, 8, ROW_REPLACED, 4, 1, 0]),
            Some(Tactic {
                tier: crate::kernels_slang::Tier::Baseline,
                vector: 4,
                wide: true
            })
        );
    }
}
