use std::cell::Cell;

use crate::kernels_cuda::attn::plan::{
    DecodePlan, Device, Live, MlaPlan, PrefillPlan, Shape, Toggles, Workspace,
};
#[cfg(feature = "device")]
use crate::kernels_cuda::linear::lora::Segments;
use crate::kernels_cuda::linear::moe::ExpertTable;
use crate::kernels_cuda::{Ctx, KvPool, Pad, RaggedTensor, RecurrentPool, Tensor};
use poem_exec::fire::MaskSpan;
use poem_exec::fire::reach::ByFireLane;
use poem_ir::{Def, Dim, GeomKind, Node, RuntimeInput, StructKind, Ty, ValueDecl, ValueId};

use crate::dispatch::copy::CopyPlan;
use crate::record::Carve;
use crate::window::{Admit, At, Window, Windows};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightRow {
    Dense(Tensor),

    Planes {
        codes: Tensor,
        scales: Tensor,
        biases: Option<Tensor>,
        repacked: bool,
        /// The scales lie in the tcgen05 GEMM's atoms, laid there at load
        /// for a low-precision product, not row-major.
        atoms: bool,
        /// An mxfp4 bank in the matrix core's lane order (ROCm:
        /// `linear::moe::mxfp4_lanes`), which only routed selects read.
        lanes: bool,
    },

    /// A resident plane in the matrix core's order, which only the products
    /// that read it so take (ROCm: an fp8b32 or fp8b128 projection,
    /// `e4m3fn_shuffle`, read by `act_quant::matmul_fp8b32_lanes` or, beside
    /// f32 factors, `act_quant::matmul_fp8_quantized`).
    Ordered(Tensor),
}

#[derive(Clone, Debug, Default)]
pub struct WeightTable(
    pub Vec<Option<WeightRow>>,
    /// A dense row requantized in place at load to fp8b128 (codes,
    /// atom-laid exponents; `kernel.gemm.fp8_o_down`): its bf16 is gone.
    pub std::collections::BTreeMap<usize, (Tensor, Tensor)>,
    /// A block-FP8 dense row's bf16 copy widened at load beside its codes
    /// (`kernel.gemm.fp8_shadow`), which a batch's rows read on cuBLAS.
    pub std::collections::BTreeMap<usize, Tensor>,
    /// An MXFP4 bank's fp8b128 copy (codes, atoms) widened at load beside
    /// it (`kernel.moe.mxfp4_fp8_from`), which wide selects read W8A8.
    pub std::collections::BTreeMap<usize, (Tensor, Tensor)>,
    /// A block-FP8 dense row's exponents spread to 1x32 blocks at load
    /// (`kernel.gemm.fp8_mx`), which a batch's rows read on cuBLASLt's MXFP8 GEMM.
    pub std::collections::BTreeMap<usize, Tensor>,
    /// Per-request adapter bank device pointer tables (`Def::Bank(b)` -> `u64*`
    /// table of `ADAPTER_IDS` plane pointers, carrying logical `[rows, cols]`
    /// and `dtype` of one single-adapter plane).
    pub Vec<Tensor>,
);

#[derive(Clone, Debug, Default)]
pub struct SlotTable {
    pub slots: Vec<Option<Tensor>>,
    /// Per-cover statically carved ephemeral Arena scratch `(cover_id, dev_ptr, bytes)`.
    pub cover_scratch: Vec<(poem_ir::CoverId, u64, u64)>,
}

impl SlotTable {
    #[must_use]
    pub fn from_slots(slots: Vec<Option<Tensor>>) -> Self {
        Self {
            slots,
            cover_scratch: Vec::new(),
        }
    }

    #[must_use]
    pub fn cover_scratch(&self, id: poem_ir::CoverId) -> (u64, u64) {
        self.cover_scratch
            .iter()
            .find(|(cid, _, _)| *cid == id)
            .map_or((0, 0), |&(_, ptr, bytes)| (ptr, bytes))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum CachePool {
    /// `table`: the fire's page table the row's pages are named in.
    Kv {
        table: u32,
        pool: KvPool,
    },
    Recurrent(RecurrentPool),
}

#[derive(Clone, Debug, Default)]
pub struct CacheTable(pub Vec<CachePool>);

#[derive(Clone, Debug)]
pub struct CachePlanning {
    pub kv_indptr: Vec<i32>,

    pub kv_len: Vec<i32>,
}

#[derive(Clone, Copy, Debug)]
pub struct ScheduleSeat {
    pub shape: Shape,

    pub window: Option<u32>,

    pub workspace: Workspace,
}

#[derive(Clone, Copy, Debug)]
pub struct Planning<'a> {
    pub kv_indptr: &'a [i32],
    pub kv_len: &'a [i32],
    pub shape: Shape,
    pub live: Live,
    pub rows: u32,
    pub window: Option<u32>,
    pub workspace: Workspace,
}

#[derive(Clone, Debug, Default)]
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

    pub mask: Option<Tensor>,

    pub planning: Option<CachePlanning>,
}

#[derive(Clone, Copy, Debug)]
pub struct PoolSlabs {
    pub state_kv: Tensor,

    pub state_score: Tensor,

    pub ape: Tensor,
    /// The state's elements from one page's rows to the next page's.
    pub stride: i64,
}

#[derive(Clone, Debug)]
pub struct FireTables {
    pub mask_indptr: Option<Tensor>,
    /// Per lane its mask word: its committed boundary and its wide bit.
    pub mask_origin: Option<Tensor>,

    pub pool_state: Vec<(u32, PoolSlabs)>,

    /// The row table of each table streamed by its rows, by its param.
    pub row_tables: Vec<(u32, crate::kernels_cuda::linear::moe::RowTable)>,

    /// The expert table of each bank streamed by its experts, by its param.
    pub expert_tables: Vec<(u32, ExpertTable)>,

    /// Where a select stages a host-resident bank's experts, laid at load
    /// (`experts::staging`); `None` where the load stages none.
    pub expert_staging: Option<crate::experts::staging::Staged>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RsMove<'a> {
    None,
    /// The lane's rows land in its rs buffer pages `pages`, from token `at`
    /// of them.
    Scatter {
        pages: &'a [u32],
        at: u32,
        fold: u32,
    },
}

pub(crate) fn replayed(reads: &[std::ops::Range<u32>]) -> u32 {
    reads.iter().map(|span| span.end - span.start).sum()
}

/// Planes' places and the bytes of a row of each, by the layers that take one
/// (lone convs of a row's bytes, or, `None`, the recurrences) and the order
/// their windows do.
type Planes = std::cell::RefCell<std::collections::HashMap<(Option<u64>, usize), (u64, u64)>>;

/// Layout words' places and bytes, by a window's first lane and the op of its
/// layer that lays them.
type Words = std::cell::RefCell<std::collections::HashMap<(u32, u32), (u64, u64)>>;

/// The extended runs' scratch of a fire: one run of `rows` extended rows,
/// the fire's own and the rows it carries, the widest bucket's tokens of
/// each whatever the fire's bucket (`store::rs::Buffers::rows_ext`): a
/// fire composes at the bucket of its own rows and may carry up to the
/// largest rung's tokens, so a body recorded at any bucket serves whatever
/// its lanes replay. A plane of it holds a row of one extended operand for
/// every row of the run, and a lane's rows lie in every plane where the
/// staged tables say (`channel::RsLane::ext`), so the windows of a fire,
/// which may run on side streams of one another, share the planes and no
/// row of them. A window takes a layer's planes in the order its ops ask;
/// the next layer takes them anew.
#[derive(Debug)]
pub struct RsScratch {
    ptr: u64,
    bytes: u64,
    rows: u32,
    next: Cell<u64>,
    /// Convs of one width share theirs.
    planes: Planes,
    words: Words,
    /// The planes and the layouts each window (by its first lane) has
    /// taken of this layer, and whether that layer is a lone conv's.
    taken: std::cell::RefCell<std::collections::HashMap<u32, (usize, u32, bool)>>,
    layouts: std::cell::RefCell<std::collections::HashMap<u32, RsLayout>>,
    ext: std::cell::RefCell<std::collections::HashMap<(u32, u32), Tensor>>,
}

/// A window's extended rows, as `channel.rs_ext_csr` lays them on the
/// device: lane r's replayed rows then its own from `csr[r]`, and the live
/// words the recurrent kernels read them by, which carry the window's place
/// in the fire's extended run. Each extended op lays its own on the stream
/// it launches on ([`Run::rs_begin`]): the ops of a layer may run on side
/// streams of one another, and a layout one laid would be read by another
/// before the fork joins.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RsLayout {
    csr: Tensor,
    ext_win: u64,
    /// Whether a launch of the op has laid it on the device yet: its first
    /// gather does (`channel.rs_ext_gather`), else `channel.rs_ext_csr`.
    laid: bool,
}

impl RsScratch {
    /// The scratch at `ptr` for a fire whose extended run reaches `rows`
    /// rows.
    #[must_use]
    pub fn new(ptr: u64, bytes: u64, rows: u32) -> Self {
        Self {
            ptr,
            bytes,
            rows,
            next: Cell::new(0),
            planes: Planes::default(),
            words: Words::default(),
            taken: std::cell::RefCell::new(std::collections::HashMap::new()),
            layouts: std::cell::RefCell::new(std::collections::HashMap::new()),
            ext: std::cell::RefCell::new(std::collections::HashMap::new()),
        }
    }

    /// The bytes the extended runs of a fire reaching `rows_ext` rows take:
    /// a layer's planes of them and its windows' layout words.
    #[must_use]
    pub fn need(rows_ext: u32, ext_row_bytes: u64) -> u64 {
        u64::from(rows_ext.max(1) + 64) * ext_row_bytes + 4 * 1024 * 1024
    }

    fn lay(&self, bytes: u64) -> crate::error::Result<u64> {
        let base = self.next.get();
        let end = base + bytes.max(4).next_multiple_of(256);
        if end > self.bytes {
            return Err(crate::error::Fault::Ceiling {
                what: "recurrent extended-run scratch bytes",
                need: end,
                have: self.bytes,
            });
        }
        self.next.set(end);
        Ok(base)
    }

    /// The next plane window `lane0` takes of its layer, a row of it
    /// `row_bytes`: the one every window takes there.
    fn plane(&self, lane0: u32, row_bytes: u64) -> crate::error::Result<u64> {
        let (at, lone) = {
            let mut taken = self.taken.borrow_mut();
            let (planes, _, lone) = taken.entry(lane0).or_default();
            *planes += 1;
            (*planes - 1, lone.then_some(row_bytes))
        };
        let held = self.planes.borrow().get(&(lone, at)).copied();
        let (base, held) = match held {
            Some(plane) => plane,
            None => {
                let base = self.lay(u64::from(self.rows) * row_bytes)?;
                self.planes
                    .borrow_mut()
                    .insert((lone, at), (base, row_bytes));
                (base, row_bytes)
            }
        };
        if held != row_bytes {
            return Err(crate::error::Fault::program(
                "run::rs",
                format!(
                    "the window from lane {lane0} takes plane {at} of its recurrent layer                      at {row_bytes} bytes a row, and the plane was laid at {held}; the                      windows of a fire share a layer's planes, operand for operand"
                ),
            ));
        }
        Ok(self.ptr + base)
    }

    /// The layout words the next extended op of window `lane0`'s layer
    /// lays, `bytes` of them.
    fn layout(&self, lane0: u32, bytes: u64) -> crate::error::Result<u64> {
        let at = {
            let mut taken = self.taken.borrow_mut();
            let (_, layouts, _) = taken.entry(lane0).or_default();
            *layouts += 1;
            *layouts - 1
        };
        let held = self.words.borrow().get(&(lane0, at)).copied();
        let (base, held) = match held {
            Some(words) => words,
            None => {
                let base = self.lay(bytes)?;
                self.words.borrow_mut().insert((lane0, at), (base, bytes));
                (base, bytes)
            }
        };
        if bytes > held {
            return Err(crate::error::Fault::Ceiling {
                what: "recurrent extended-run layout bytes of a window",
                need: bytes,
                have: held,
            });
        }
        Ok(self.ptr + base)
    }

    /// Window `lane0`'s layer is done: the next one takes its planes and
    /// layouts anew.
    /// Window `lane0`'s layer is a lone conv's (Qwen4's PLE conv): it takes
    /// the planes lone convs lay, not a recurrence's.
    fn begin_lone(&self, lane0: u32) {
        self.taken.borrow_mut().entry(lane0).or_default().2 = true;
    }

    fn layer_done(&self, lane0: u32) {
        self.taken.borrow_mut().remove(&lane0);
        self.layouts.borrow_mut().remove(&lane0);
        self.ext.borrow_mut().retain(|(_, lane), _| *lane != lane0);
    }

    fn reset(&self) {
        self.next.set(0);
        self.planes.borrow_mut().clear();
        self.words.borrow_mut().clear();
        self.taken.borrow_mut().clear();
        self.layouts.borrow_mut().clear();
        self.ext.borrow_mut().clear();
    }
}

/// A fire's fold gate as its body reads it: each lane's commit word's
/// address (`commits`, staged with the fire's tables), the lanes' mask rows
/// (`indptr`) and the mask the folds read (`mask`), over `lanes` lanes, the
/// most the fire's body carries, so one body serves every fire of its key.
#[derive(Clone, Copy, Debug)]
pub struct Gate {
    pub commits: u64,
    pub indptr: u64,
    pub mask: u64,
    pub lanes: u32,
}

/// A buffering fire's recurrent rows: the staged tables its kernels address
/// them through, and whether its recurrences run extended (a lane of it
/// replays buffered rows).
#[derive(Debug, Clone, Copy)]
pub struct RsSeat<'a> {
    pub buffers: &'a crate::store::rs::Buffers,
    pub tables: crate::kernels_cuda::runtime::channel::RsTables,
    pub extended: bool,
    /// Whether its decode steps split their carried rows over the spare
    /// blocks (`record::RsBody::Splits`).
    pub splits: bool,
    pub scratch: Option<&'a RsScratch>,
    /// The beam groups' fold table and its entries, where the fire stages
    /// folds: every recurrent layer folds them ahead of the body.
    pub folds: Option<(u64, u32)>,
    /// Arming warm walk whose synthetic rows are never read: skip launching
    /// `rs_ext_gather` / `rs_ext_land` outside graph capture (the small
    /// 1-thread `rs_ext_csr` still lays valid `csr`/`ext_win` metadata, and
    /// `Graph::capture` always records the real gather/land nodes).
    pub skip_ext_copy: bool,
}

/// A recurrent pool as a one-token arm reads it: a lane of one row folds it
/// or not (the predicate), never part of it, so the arm takes no commit
/// length or segment origin a buffering fire's other lanes carry.
pub(crate) fn one_token(pool: RecurrentPool) -> RecurrentPool {
    RecurrentPool {
        commit_len: Tensor::ABSENT,
        begin_at: Tensor::ABSENT,
        ..pool
    }
}

#[derive(Clone, Debug)]
pub struct FireBindings {
    pub tokens: Tensor,

    pub positions: Tensor,

    pub adapter_routes: Option<Tensor>,

    pub readout_rows: Tensor,

    /// A device word: how many of `readout_rows` are live.
    pub readout_live: u64,

    /// Cumulative readout-row offsets indexed by placed lane order (`lanes + 1` entries),
    /// used to slice `Dim::Readouts` tensors over windowed lane spans.
    pub readout_indptr: Vec<u32>,

    /// Where each clip's rows start in every value they make.
    pub clip_starts: poem_exec::fire::clips::ClipStarts,

    pub patches: Option<Tensor>,
    pub patch_segments: Option<Tensor>,
    pub patch_routes: Option<Tensor>,
    pub patch_positions: Option<Tensor>,
    pub patch_grids: Option<Tensor>,
    pub patch_places: Option<Tensor>,
    pub run_segments: Option<Tensor>,
    pub mrope_positions: Option<Tensor>,
    /// Each token row's image mark, `[rows]` i32, where the trace reads it.
    pub image_marks: Option<Tensor>,
    /// Each token row's last key, `[rows]` i32, where the trace reads it.
    pub picture_ends: Option<Tensor>,
    pub grid: Option<Tensor>,
    pub token_grid: Option<Tensor>,
    /// Each voxel input the fire feeds, by id.
    pub voxels: Vec<(u32, Tensor)>,
    pub clip_lanes: Option<Tensor>,

    pub lane_of_row: Tensor,
    pub group_of_lane: Option<Tensor>,
    pub packings: Vec<(poem_exec::fire::PackingKey, crate::inputs::PackingHandles)>,

    pub group_masks: Vec<crate::inputs::GroupMaskHandles>,
    pub inputs: Vec<InputBinding>,

    /// The fire's page tables, one a kv shape.
    pub geometry: Vec<CacheGeometry>,
    /// The page table the kv rows retained through each window read, by
    /// the window's tokens: its window list's. A window not named here is
    /// paged in full, in the kv list's (the first, which the All axis
    /// reads).
    pub window_tables: Vec<(u32, u32)>,

    /// Each plan value's schedule seat, keyed `run * plan_values + plan`
    /// and sorted by key: a fire's few plan values, not one seat per value.
    pub schedules: Vec<(usize, ScheduleSeat)>,
    pub plan_values: usize,

    pub tables: FireTables,

    pub device: Device,

    pub toggles: Toggles,

    pub capture: bool,

    /// Where the fire's capturing lanes write their readers' rows; `None`
    /// where the load captures none.
    pub score_rows: Option<crate::kernels_cuda::attn::score::CaptureRows>,

    /// Contiguous `[lanes, context]` `f32` cross-PP score staging buffer pointer
    /// and whether this stage is an intermediate (non-Eta) PP stage.
    pub score_staged: Option<(u64, bool)>,
}

#[derive(Clone, Copy, Debug)]
pub struct InputBinding {
    pub id: u32,
    pub tensor: Tensor,
}

#[derive(Clone, Debug)]
pub enum StructSlot {
    Decode(DecodePlan),

    Prefill(PrefillPlan),

    Mla(MlaPlan),

    /// Device-planned paged attention (`paged.cu`), used for head widths
    /// outside the FA2 host-planner lattice (`64/128/256/512`). Carries
    /// whether this window runs in the decode regime.
    DevicePlanned(bool),
}

#[derive(Clone, Copy, Default)]
pub struct Ceilings<'c> {
    pub pads: poem_ir::PerAxis<Pad>,

    pub bodied: bool,

    pub shifted: &'c [bool],

    pub admits: &'c [Admit],

    pub readers: &'c [Option<u32>],

    pub carve: Option<Carve<'c>>,

    /// The template's regions, each walked whole: what one region holds
    /// back for a later op of its own lands within the walk.
    pub regions: &'c [poem_compiler::Region],
}

impl<'c> Ceilings<'c> {
    fn pad_on(&self, axis: poem_ir::RowAxis) -> Pad {
        self.pads[axis]
    }

    fn admit(&self, region: u32) -> Option<Admit> {
        self.bodied
            .then(|| self.admits.get(region as usize).copied())
            .flatten()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Standing {
    pad: Pad,

    whole: bool,

    held: Held,
}

#[derive(Clone, Copy)]
enum Held {
    Eager,

    Captured {
        plane: bool,

        ceiling: Option<(u32, u32)>,

        lanes: Option<(u32, u32)>,
    },
}

impl Standing {
    fn of(
        window: &Window,
        axis: poem_ir::RowAxis,
        pad: Pad,
        captured: bool,
        moves: bool,
        carve: Option<Carve<'_>>,
    ) -> Self {
        let held = if captured {
            let span = window.span();
            Held::Captured {
                plane: moves && window.is_interval(),
                ceiling: carve
                    .and_then(|carve| carve.on(axis))
                    .and_then(|carve| carve.ceiling(span)),
                lanes: carve
                    .and_then(|carve| carve.on(axis))
                    .and_then(|carve| carve.lanes(span)),
            }
        } else {
            Held::Eager
        };
        Self {
            pad,
            whole: window.is_whole(pad.rows),
            held,
        }
    }

    fn plane(&self) -> bool {
        matches!(self.held, Held::Captured { plane: true, .. })
    }

    fn absolute(&self) -> bool {
        match self.held {
            Held::Eager => false,
            Held::Captured { plane, .. } => plane || self.whole,
        }
    }

    fn armed(&self) -> bool {
        match self.held {
            Held::Eager => false,
            Held::Captured { plane, .. } => self.whole || plane,
        }
    }

    fn ceiling(&self) -> Option<(u32, u32)> {
        match self.held {
            Held::Eager => None,
            Held::Captured { ceiling, .. } => ceiling,
        }
    }

    fn lane_carve(&self) -> Option<(u32, u32)> {
        match self.held {
            Held::Eager => None,
            Held::Captured { lanes, .. } => lanes,
        }
    }

    pub(crate) fn rows(&self, span: MaskSpan) -> Option<u32> {
        let Held::Captured { plane, ceiling, .. } = self.held else {
            return None;
        };
        assert!(
            self.pad.bucket >= self.pad.rows,
            "a bodied fire carries an armed pad, and an armed bucket holds the \
             fire's {} rows; this one spells {}",
            self.pad.rows,
            self.pad.bucket,
        );
        let rows = if self.whole {
            self.pad.bucket
        } else if plane {
            let (_, own) = ceiling?;
            own.min(self.pad.bucket)
        } else {
            return None;
        };
        (rows >= span.rows).then_some(rows)
    }

    pub(crate) fn lanes(&self, windows: &Windows, span: MaskSpan) -> Option<u32> {
        let Held::Captured {
            plane: true, lanes, ..
        } = self.held
        else {
            return None;
        };
        let (before, own) = lanes?;
        let staged = windows
            .qo_absolute()
            .map_or(0, |bounds| bounds.rows.saturating_sub(1));
        let lanes = own.min(staged.checked_sub(before)?);
        assert!(
            u64::from(lanes) < windows.slots().stride(),
            "a ceiling grid of {lanes} requests wants {} boundary words, and a window \
             slot holds {}",
            lanes + 1,
            windows.slots().stride(),
        );
        (lanes >= span.lanes).then_some(lanes)
    }
}

/// Rows quantized for the FP8 products, where they are held.
#[cfg(feature = "rocm")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fp8Rows {
    pub value: u32,
    pub pow2: bool,
    pub stage: u64,
    pub ctx: usize,
    pub region: u32,
    pub hold: usize,
    pub codes: Tensor,
    pub scales: Tensor,
}

/// Execution mode for host-bridged `comm` collectives (`Send`/`Recv` and
/// remote/heterogeneous TCP/SHM collectives) inside [`Run`].
#[derive(Clone, Copy)]
pub enum HostCommMode<'c> {
    Disabled,
    DryNoOp,
    Live(&'c comm::HostBridge),
}

/// Execution mode for direct GPU-to-GPU `comm::GpuComm` (`CudaIpc` / `Nccl`)
/// collectives inside [`Run`].
#[derive(Clone, Copy)]
pub enum GpuCommMode<'c> {
    Disabled,
    /// Arming walk: emits real GPU transport ops ONLY while the stream is
    /// actively capturing a CUDA Graph (`is_capturing == true`), and acts as a
    /// no-op during non-capturing warm fires so ranks arm independently.
    CaptureOnly(&'c comm::GpuComm),
    Live(&'c comm::GpuComm),
}

pub struct Run<'c> {
    ctx: &'c Ctx,

    values: &'c [ValueDecl],

    nodes: &'c [Node],

    weights: &'c WeightTable,

    arena: &'c SlotTable,

    caches: &'c CacheTable,

    /// The plan payloads built so far, keyed by [`Run::struct_at`] and
    /// sorted by key: a fire builds a few, so it holds those, not a slot
    /// per value per run.
    structs: Vec<(usize, Admit, StructSlot)>,
    values_wide: usize,

    fire: FireBindings,

    rs: Option<RsSeat<'c>>,

    /// The fire's fold gate, when its lanes' commits gate their folds: the
    /// body lays its mask ahead of every kernel that reads it
    /// ([`Run::lay_gate`]).
    gate: Option<Gate>,

    windows: &'c Windows,

    place: &'c At,

    side: &'c [&'c Ctx],

    stream: &'c Cell<u32>,

    body: Option<&'c Ctx>,

    decoded: &'c [u64],

    copy: CopyPlan,

    ceilings: Ceilings<'c>,

    stood: Cell<Option<(u32, u32, Standing)>>,

    /// The fire's taps, told of each node's layer as it is enqueued.
    tapping: Option<&'c crate::tap::Tapping>,

    /// The values an expert region makes, by id (`CompiledModel::expert`).
    expert: &'c [bool],

    /// Values declared as `Dim::Tokens` / `Dim::TokensTimes(k)` whose row-carrying
    /// inputs are all readout-rowed (e.g. MoE inside an MTP head), paired with a
    /// seated `Dim::Readouts` probe value whose row count sets the readout span.
    readout_rowed: (&'c [bool], Option<ValueId>),

    /// Per value: a selection's packing table, or made of them alone
    /// ([`poem_ir::packing_rowed`]); a class window leaves these whole.
    packing_rowed: &'c [bool],

    /// Per value: the patches one row of it is made of
    /// ([`poem_ir::Trace::patch_folds`]).
    patch_folds: &'c [u32],

    /// How each value lies clip by clip.
    clip_rows: &'c poem_exec::fire::clips::ClipRows,

    /// The generated kernels the trace's `fused.region`s / `SynthRegion` covers fire.
    regions: &'c crate::synth::Regions,

    /// Loaded Layer-1 binaries and Layer-2 `.so`/static plugins for this Shell.
    packs: Option<&'c crate::plugins::LoadedPacks>,
    /// Sizing-only mode: bypass Tier-1 `.poem` primitives (and covers whose
    /// interior nodes all hold arena slots) so built-in fallback arms resolve
    /// deterministically at load.
    resolving_builtins: bool,

    /// This rank's expert-parallel group, where the trace dispatches.
    ep: Option<&'c crate::ep::EpRank>,

    /// Optional host-bridged `comm` mode.
    host_comm: HostCommMode<'c>,

    /// Optional GPU-to-GPU (`CudaIpc` / `Nccl`) `comm` mode.
    gpu_comm: GpuCommMode<'c>,

    /// Rank of the Eta owner (`Stage P-1, TP Rank 0`) in the `OverlayFeedback`
    /// GPU communicator.
    overlay_root: u32,

    /// The node launching works on the received rows (an expert region's,
    /// past its dispatch): its kernels see no window of this rank's.
    received: Cell<bool>,

    /// Rows this walk quantized for the FP8 products, by value, staged
    /// window and context, with the region and hold they sit in: their codes
    /// and scales, for the later products of the same rows.
    #[cfg(feature = "rocm")]
    pub(crate) fp8_rows: Vec<Fp8Rows>,
    /// The holds each region has handed out this walk.
    #[cfg(feature = "rocm")]
    pub(crate) fp8_holds: Vec<(u32, usize)>,

    /// The fp8 1x128 activations a producer last landed itself (its codes
    /// beside its bf16 row), for the projection that reads that row next.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    held: Option<HeldAct>,

    /// The routed GLU rows that land read back through e4m3 already
    /// ([`Run::lands_read_back`]).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    read_back: Cell<Option<ValueId>>,
}

/// A producer's own fp8 1x128 copy of value `value` (at `ptr`, on the
/// stream `stream`): its codes and atoms in `planes`, `rows x k`.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) struct HeldAct {
    pub value: ValueId,
    pub ptr: u64,
    pub stream: usize,
    pub rows: u32,
    pub k: u32,
    pub planes: [u64; 2],
}

impl<'c> Run<'c> {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    #[inline]
    pub fn new(
        ctx: &'c Ctx,
        values: &'c [ValueDecl],
        nodes: &'c [Node],
        weights: &'c WeightTable,
        arena: &'c SlotTable,
        caches: &'c CacheTable,
        fire: FireBindings,
        windows: &'c Windows,
        place: &'c At,
    ) -> Self {
        Self {
            ctx,
            values,
            nodes,
            weights,
            arena,
            caches,
            structs: Vec::new(),
            values_wide: values.len(),
            fire,
            rs: None,
            gate: None,
            windows,
            place,
            side: &[],
            stream: &place.region,
            body: None,
            decoded: &[],
            copy: CopyPlan::default(),
            ceilings: Ceilings::default(),
            stood: Cell::new(None),
            tapping: None,
            expert: &[],
            readout_rowed: (&[], None),
            packing_rowed: &[],
            patch_folds: &[],
            clip_rows: &poem_exec::fire::clips::DECLARED,
            regions: &crate::synth::NONE,
            packs: None,
            resolving_builtins: false,
            ep: None,
            host_comm: HostCommMode::Disabled,
            gpu_comm: GpuCommMode::Disabled,
            overlay_root: 0,
            received: Cell::new(false),
            #[cfg(feature = "rocm")]
            fp8_rows: Vec::new(),
            #[cfg(feature = "rocm")]
            fp8_holds: Vec::new(),
            held: None,
            read_back: Cell::new(None),
        }
    }

    /// Forget the rows quantized so far: the next pass quantizes its own.
    #[cfg(feature = "rocm")]
    pub(crate) fn forget_fp8_rows(&mut self) {
        self.fp8_rows.clear();
        self.fp8_holds.clear();
    }

    #[must_use]
    pub fn packs(mut self, packs: &'c crate::plugins::LoadedPacks) -> Self {
        self.packs = Some(packs);
        self
    }

    #[must_use]
    pub fn resolving_builtins(mut self, yes: bool) -> Self {
        self.resolving_builtins = yes;
        self
    }

    pub(crate) fn resolving_builtins_on(&self) -> bool {
        self.resolving_builtins
    }

    pub(crate) fn loaded_packs(&self) -> Option<&'c crate::plugins::LoadedPacks> {
        self.packs
    }

    pub(crate) fn cover_scratch(&self, id: poem_ir::CoverId) -> (u64, u64) {
        self.arena.cover_scratch(id)
    }

    /// Whether `y`, a routed GLU's rows, lands as its e4m3 1x128 read-back: its one
    /// reader, the routed down select, reads it back ([`Run::reading_back`]).
    #[cfg(feature = "cuda")]
    pub(crate) fn lands_read_back(&self, y: ValueId) -> bool {
        self.read_back.get() == Some(y)
    }

    /// `f` with `rows` landing as their read-back ([`Run::lands_read_back`]).
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn reading_back<R>(&mut self, rows: ValueId, f: impl FnOnce(&mut Self) -> R) -> R {
        let was = self.read_back.replace(Some(rows));
        let r = f(self);
        self.read_back.set(was);
        r
    }

    /// The planes [`Run::hold_e4m3`] gave `act`'s producer, when `act` (at
    /// `t`) is the value they hold, on this stream.
    #[cfg(feature = "cuda")]
    pub(crate) fn held_e4m3(&self, act: ValueId, t: &Tensor) -> Option<[u64; 2]> {
        let held = self.held?;
        (held.value == act
            && held.ptr == t.ptr
            && held.rows == t.rows
            && held.k == t.width
            && held.stream == self.ctx().stream().addr())
        .then_some(held.planes)
    }

    #[must_use]
    pub fn ceilings(mut self, ceilings: Ceilings<'c>) -> Self {
        self.ceilings = ceilings;
        self
    }

    #[must_use]
    pub fn tapping(mut self, tapping: Option<&'c crate::tap::Tapping>) -> Self {
        self.tapping = tapping;
        self
    }

    #[must_use]
    pub fn expert(mut self, held: &'c [bool]) -> Self {
        self.expert = held;
        self
    }

    #[must_use]
    pub fn readout_rowed(mut self, held: (&'c [bool], Option<ValueId>)) -> Self {
        self.readout_rowed = held;
        self
    }

    #[must_use]
    pub fn packing_rowed(mut self, held: &'c [bool]) -> Self {
        self.packing_rowed = held;
        self
    }

    #[must_use]
    pub fn patch_folds(mut self, held: &'c [u32]) -> Self {
        self.patch_folds = held;
        self
    }

    #[must_use]
    pub fn clip_rows(mut self, held: &'c poem_exec::fire::clips::ClipRows) -> Self {
        self.clip_rows = held;
        self
    }

    fn fold(&self, id: ValueId) -> u32 {
        (self.patch_folds.get(id.0 as usize)).map_or(1, |&fold| fold.max(1))
    }

    #[must_use]
    pub fn regions(mut self, regions: &'c crate::synth::Regions) -> Self {
        self.regions = regions;
        self
    }

    #[must_use]
    pub fn ep(mut self, ep: Option<&'c crate::ep::EpRank>) -> Self {
        self.ep = ep;
        self
    }

    #[must_use]
    pub fn with_host_comm(mut self, host_comm: HostCommMode<'c>) -> Self {
        self.host_comm = host_comm;
        self
    }

    #[must_use]
    pub(crate) fn host_comm(&self) -> HostCommMode<'c> {
        self.host_comm
    }

    #[must_use]
    pub fn with_gpu_comm(mut self, gpu_comm: GpuCommMode<'c>) -> Self {
        self.gpu_comm = gpu_comm;
        self
    }

    #[must_use]
    pub fn with_overlay_root(mut self, root: u32) -> Self {
        self.overlay_root = root;
        self
    }

    #[must_use]
    pub(crate) fn gpu_comm(&self) -> GpuCommMode<'c> {
        self.gpu_comm
    }

    /// True when an `OverlayFeedback` GPU channel (`CudaIpc` / `Nccl`) is active
    /// and should be captured as the leading node of every CUDA Graph body.
    #[must_use]
    pub(crate) fn has_gpu_overlay(&self) -> bool {
        match self.gpu_comm {
            GpuCommMode::CaptureOnly(gc) | GpuCommMode::Live(gc) => gc
                .channel_of_kind(comm::CommGroupKind::OverlayFeedback)
                .is_some(),
            GpuCommMode::Disabled => false,
        }
    }

    /// Broadcasts the Eta owner's staged device token buffer (`handles.tokens`)
    /// to every shard over the `OverlayFeedback` GPU communicator on the active
    /// CUDA stream, with zero host synchronization.
    ///
    /// During `GpuCommMode::CaptureOnly` (arming), emits real GPU ops ONLY while
    /// the stream is capturing a CUDA Graph (`is_capturing == true`), and acts
    /// as a no-op during non-capturing warm fires so ranks arm independently.
    pub(crate) fn lay_overlay(&self) -> Result<(), crate::kernels_cuda::Error> {
        if crate::sizing::active() {
            return Ok(());
        }
        let gc = match self.gpu_comm {
            GpuCommMode::CaptureOnly(gc)
                if gc
                    .channel_of_kind(comm::CommGroupKind::OverlayFeedback)
                    .is_some() =>
            {
                if !crate::device::graph::is_capturing(self.ctx.stream()) {
                    return Ok(());
                }
                gc
            }
            GpuCommMode::Live(gc)
                if gc
                    .channel_of_kind(comm::CommGroupKind::OverlayFeedback)
                    .is_some() =>
            {
                gc
            }
            _ => return Ok(()),
        };
        let rows = self.ceilings.pads[poem_ir::RowAxis::Tokens]
            .bucket
            .max(self.fire.tokens.rows);
        let bytes = (rows as usize).saturating_mul(4);
        if bytes == 0 {
            return Ok(());
        }
        gc.broadcast_overlay(
            self.overlay_root,
            self.fire.tokens.ptr,
            bytes,
            self.ctx.stream() as usize as u64,
        )
        .map_err(|e| crate::kernels_cuda::Error::Backend {
            op: "comm::overlay",
            detail: e.to_string(),
        })
    }

    /// Notes whether `node` works on the received rows: it makes an expert
    /// region's value and is not the dispatch that receives them (which
    /// reads this rank's own live tokens).
    pub(crate) fn enter(&self, node: &poem_ir::Node) {
        use poem_ir::Operands;
        if self.expert.is_empty() {
            return;
        }
        let dispatch = matches!(
            node.op,
            poem_ir::Operation::Collective(poem_ir::Collective::Dispatch { .. })
        );
        let mut outs = Vec::new();
        node.op.outputs(&mut outs);
        let held = outs
            .iter()
            .any(|v| self.expert.get(v.0 as usize).copied().unwrap_or(false));
        self.received.set(held && !dispatch);
    }

    pub(crate) fn ep_rank(&self) -> Option<&'c crate::ep::EpRank> {
        self.ep
    }

    /// The step's token bucket, every rank's under expert parallelism.
    pub(crate) fn bucket(&self) -> u32 {
        self.ceilings.pad_on(poem_ir::RowAxis::Tokens).bucket
    }

    /// The walk has completed all nodes strictly before `node_end`.
    pub(crate) fn reached(&self, node_end: u32) {
        if let Some(tapping) = self.tapping {
            tapping.reached(node_end);
        }
    }

    fn standing(&self) -> Standing {
        let region = self.place.region.get();
        let run = self.place.run.get();
        if let Some((at_region, at_run, standing)) = self.stood.get()
            && at_region == region
            && at_run == run
        {
            return standing;
        }
        let standing = self.standing_at(region, run);
        self.stood.set(Some((region, run, standing)));
        standing
    }

    fn reading_standing(&self, plan: ValueId) -> Standing {
        let run = self.place.run.get();
        let here = self.place.region.get();
        let eager = || self.standing_as(here, run, false);
        let Some(region) = self
            .ceilings
            .readers
            .get(plan.0 as usize)
            .copied()
            .flatten()
        else {
            return eager();
        };
        if run >= self.windows.runs(region) {
            return eager();
        }
        self.standing_at(region, run)
    }

    pub(crate) fn standing_at(&self, region: u32, run: u32) -> Standing {
        self.standing_as(
            region,
            run,
            matches!(self.ceilings.admit(region), Some(Admit::Captured)),
        )
    }

    pub(crate) fn standing_as(&self, region: u32, run: u32, captured: bool) -> Standing {
        let axis = self.windows.axis_of(region);
        Standing::of(
            self.windows.at(region, run),
            axis,
            self.ceilings.pad_on(axis),
            captured,
            self.ceilings
                .shifted
                .get(region as usize)
                .copied()
                .unwrap_or(false),
            self.ceilings.carve,
        )
    }

    pub(crate) fn windows(&self) -> &'c Windows {
        self.windows
    }

    pub fn buffered(mut self, rs: RsSeat<'c>) -> Self {
        self.rs = Some(rs);
        self
    }

    /// The fire's lanes' commits gate their folds through `gate`.
    pub fn gated(mut self, gate: Gate) -> Self {
        self.gate = Some(gate);
        self
    }

    /// Lays the fold gate's mask from the lanes' commit words, on the fire's
    /// stream ahead of anything that reads it: the first thing the body
    /// records (`record::Bodies::fire_body`), and what an eager walk runs
    /// first. Nothing where the fire gates no fold.
    pub(crate) fn lay_gate(&self) -> Result<(), crate::kernels_cuda::Error> {
        let Some(gate) = self.gate else {
            return Ok(());
        };
        crate::kernels_cuda::runtime::channel::mask_from_commit(
            self.ctx,
            gate.commits,
            gate.indptr,
            gate.mask,
            gate.lanes,
        )
    }

    /// Whether the fire's lanes' commits gate their folds.
    pub(crate) fn gates(&self) -> bool {
        self.gate.is_some()
    }

    fn rs_fault(op: &'static str, fault: crate::error::Fault) -> crate::kernels_cuda::Error {
        crate::kernels_cuda::Error::Backend {
            op,
            detail: fault.to_string(),
        }
    }

    /// The rs tables as this window's kernels index them: whole under an
    /// armed window (its live words carry its first lane), from the
    /// window's first lane otherwise.
    fn rs_tables(&self, seat: &RsSeat<'_>) -> crate::kernels_cuda::runtime::channel::RsTables {
        let mut tables = seat.tables;
        if self.live_at() == 0 {
            tables.lanes += u64::from(self.window().span().lane_offset)
                * size_of::<crate::kernels_cuda::runtime::channel::RsLane>() as u64;
        }
        tables
    }

    /// The window's qo boundaries as its recurrent kernels read them: to
    /// the carved lanes under a body.
    fn rs_indptr(&self) -> (Tensor, u32) {
        let indptr = self.qo_indptr();
        let indptr = match self.carve_lanes() {
            Some(lanes) if lanes + 1 > indptr.rows => {
                Tensor::new(indptr.ptr, lanes + 1, indptr.width, indptr.dtype)
            }
            _ => indptr,
        };
        (indptr, indptr.rows.saturating_sub(1))
    }

    /// A row of `rows` in bytes, checked against the buffered plane it lands
    /// in.
    fn rs_row_bytes(
        op: &'static str,
        rows: Tensor,
        plane: Option<crate::store::rs::Plane>,
    ) -> Result<u32, crate::kernels_cuda::Error> {
        let elem = poem_compiler::arena::elem_bytes(rows.dtype).ok_or_else(|| {
            crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{:?} has no element size", rows.dtype),
            }
        })?;
        let bytes = u64::from(rows.width) * elem;
        // A plane counts bf16 elements: an f32 row (a gated delta product's
        // gates) takes two a value.
        if let Some(plane) = plane
            && plane.width * 2 != bytes
        {
            return Err(crate::kernels_cuda::Error::Backend {
                op,
                detail: format!(
                    "a buffered plane reserved at {} elements a token is bound {} wide ({:?}) \
                     this fire",
                    plane.width, rows.width, rows.dtype
                ),
            });
        }
        u32::try_from(bytes)
            .ok()
            .filter(|bytes| bytes % 2 == 0)
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("a recurrent row of {bytes} bytes the rs copies cannot move"),
            })
    }

    /// Lands this window's rows of value `id` (`rows`) at its lanes' rs
    /// buffer tokens, where it is a buffered plane.
    pub(crate) fn rs_move(
        &self,
        op: &'static str,
        id: ValueId,
        rows: Tensor,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let Some(seat) = self.rs.as_ref() else {
            return Ok(());
        };
        let Some(plane) = seat.buffers.planes().of(id) else {
            return Ok(());
        };
        let place = seat
            .buffers
            .place(plane)
            .map_err(|fault| Self::rs_fault(op, fault))?;
        let row_bytes = Self::rs_row_bytes(op, rows, Some(plane))?;
        let (indptr, lanes) = self.rs_indptr();
        let tables = self.rs_tables(seat);
        crate::kernels_cuda::runtime::channel::rs_scatter(
            self.ctx(),
            rows.ptr,
            row_bytes,
            indptr.ptr,
            lanes,
            tables,
            place,
        )
    }

    /// Whether this fire buffers recurrent rows (its lanes carry rows past
    /// their states).
    pub(crate) fn rs_buffering(&self) -> bool {
        self.rs.is_some()
    }

    /// Whether the fire's recurrences run over extended rows: a lane of it
    /// replays buffered rows. One answer a fire, so a body keyed by it
    /// replays the kernels it recorded.
    pub(crate) fn rs_extended(&self) -> bool {
        self.rs
            .as_ref()
            .is_some_and(|seat| seat.extended && seat.scratch.is_some())
    }

    fn rs_seat_and_scratch(
        &self,
        op: &'static str,
    ) -> Result<(&RsSeat<'c>, &'c RsScratch), crate::kernels_cuda::Error> {
        let seat = self
            .rs
            .as_ref()
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: "the extended recurrent run of a fire with no buffered plane".to_string(),
            })?;
        let scratch = seat
            .scratch
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: "the extended recurrent run of a fire the shell grew no scratch for"
                    .to_string(),
            })?;
        Ok((seat, scratch))
    }

    /// This window's extended layout, laid on the device by the extended op
    /// that first asks and read by the rest of it.
    fn rs_layout(&self, op: &'static str) -> Result<RsLayout, crate::kernels_cuda::Error> {
        let (_, scratch) = self.rs_seat_and_scratch(op)?;
        let lane0 = self.window().span().lane_offset;
        if let Some(layout) = scratch.layouts.borrow().get(&lane0) {
            return Ok(*layout);
        }
        let (_, lanes) = self.rs_indptr();
        let at = scratch
            .layout(lane0, 16 + u64::from(lanes + 1) * 4)
            .map_err(|fault| Self::rs_fault(op, fault))?;
        let layout = RsLayout {
            csr: Tensor::new(at + 16, lanes + 1, 1, poem_ir::Dtype::I32),
            ext_win: at,
            laid: false,
        };
        scratch.layouts.borrow_mut().insert(lane0, layout);
        Ok(layout)
    }

    /// The window's layout, laid on the device: by `channel.rs_ext_csr` where
    /// no gather of the op has laid it.
    fn rs_laid(&self, op: &'static str) -> Result<RsLayout, crate::kernels_cuda::Error> {
        let layout = self.rs_layout(op)?;
        if layout.laid {
            return Ok(layout);
        }
        let (seat, scratch) = self.rs_seat_and_scratch(op)?;
        let (indptr, lanes) = self.rs_indptr();
        let tables = self.rs_tables(seat);
        crate::kernels_cuda::runtime::channel::rs_ext_csr(
            self.ctx(),
            indptr.ptr,
            lanes,
            lanes,
            tables.lanes,
            layout.csr.ptr,
            layout.ext_win,
        )?;
        self.rs_mark_laid(scratch);
        Ok(RsLayout {
            laid: true,
            ..layout
        })
    }

    fn rs_mark_laid(&self, scratch: &RsScratch) {
        if let Some(layout) = scratch
            .layouts
            .borrow_mut()
            .get_mut(&self.window().span().lane_offset)
        {
            layout.laid = true;
        }
    }

    /// The extended rows' boundaries: what an extended op reads its lanes by.
    pub(crate) fn rs_ext_csr(
        &self,
        op: &'static str,
    ) -> Result<Tensor, crate::kernels_cuda::Error> {
        Ok(self.rs_laid(op)?.csr)
    }

    /// The stream context an extended op launches on: armed with the
    /// extended rows' live words, which carry the window's place in the
    /// fire's extended run.
    pub(crate) fn rs_ext_ctx(
        &self,
        op: &'static str,
    ) -> Result<&'c Ctx, crate::kernels_cuda::Error> {
        let layout = self.rs_laid(op)?;
        let ctx = self.ctx();
        ctx.arm_stage(layout.ext_win);
        Ok(ctx)
    }

    /// Whether this walk is an arming warm walk (neither sizing nor recording a
    /// graph) where synthetic extended rows are never read back, so
    /// `rs_ext_gather` / `rs_ext_land` row copies can be skipped while
    /// `rs_ext_csr` still lays valid layout metadata.
    fn rs_skip_ext_copy(&self, seat: &RsSeat<'c>) -> bool {
        seat.skip_ext_copy
            && !crate::sizing::active()
            && crate::device::graph::active_capture_epoch() == 0
    }

    /// Value `id`'s extended rows: each lane's replayed buffer rows (when
    /// `buffered`) ahead of its own, which land in its buffer first.
    pub(crate) fn rs_extend(
        &self,
        op: &'static str,
        id: ValueId,
        buffered: bool,
    ) -> Result<Tensor, crate::kernels_cuda::Error> {
        let (seat, scratch) = self.rs_seat_and_scratch(op)?;
        let own = self.tensor(id);
        let plane = seat.buffers.planes().of(id);
        if buffered && plane.is_none() {
            return Err(crate::kernels_cuda::Error::Backend {
                op,
                detail: format!(
                    "value {} is no plane this load buffers, so a lane's replay has nowhere to \
                     read its tokens from; the read path serves the chunked recurrence's class",
                    id.0
                ),
            });
        }
        let layout = self.rs_layout(op)?;
        let row_bytes = Self::rs_row_bytes(op, own, plane)?;
        let at = scratch
            .plane(self.window().span().lane_offset, u64::from(row_bytes))
            .map_err(|fault| Self::rs_fault(op, fault))?;
        let ext = Tensor::new(at, scratch.rows, own.width, own.dtype);
        let place = plane
            .map(|plane| seat.buffers.place(plane))
            .transpose()
            .map_err(|fault| Self::rs_fault(op, fault))?;
        if self.rs_skip_ext_copy(seat) {
            let _ = self.rs_laid(op)?;
            return Ok(ext);
        }
        let (indptr, lanes) = self.rs_indptr();
        let tables = self.rs_tables(seat);
        crate::kernels_cuda::runtime::channel::rs_ext_gather(
            self.ctx(),
            own.ptr,
            ext.ptr,
            row_bytes,
            indptr.ptr,
            (!layout.laid).then_some((layout.csr.ptr, layout.ext_win)),
            lanes,
            tables,
            place,
        )?;
        self.rs_mark_laid(scratch);
        Ok(ext)
    }

    /// Room for value `id`'s extended rows, an extended op's output, which a
    /// later op of the layer reads ([`Run::rs_ext_of`]).
    pub(crate) fn rs_out(
        &self,
        op: &'static str,
        id: ValueId,
    ) -> Result<Tensor, crate::kernels_cuda::Error> {
        let (_, scratch) = self.rs_seat_and_scratch(op)?;
        let own = self.tensor(id);
        let elem = poem_compiler::arena::elem_bytes(own.dtype).ok_or_else(|| {
            crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{:?} has no element size", own.dtype),
            }
        })?;
        let lane0 = self.window().span().lane_offset;
        let at = scratch
            .plane(lane0, u64::from(own.width) * elem)
            .map_err(|fault| Self::rs_fault(op, fault))?;
        let ext = Tensor::new(at, scratch.rows, own.width, own.dtype);
        scratch.ext.borrow_mut().insert((id.0, lane0), ext);
        Ok(ext)
    }

    pub(crate) fn rs_ext_of(
        &self,
        op: &'static str,
        id: ValueId,
    ) -> Result<Tensor, crate::kernels_cuda::Error> {
        let (_, scratch) = self.rs_seat_and_scratch(op)?;
        let lane0 = self.window().span().lane_offset;
        scratch
            .ext
            .borrow()
            .get(&(id.0, lane0))
            .copied()
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!(
                    "value {} was not landed extended by an earlier recurrent op of this fire",
                    id.0
                ),
            })
    }

    /// Each lane's own rows of the extended `ext` back onto value `id`.
    pub(crate) fn rs_land(
        &self,
        op: &'static str,
        ext: Tensor,
        id: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let (seat, _) = self.rs_seat_and_scratch(op)?;
        let target = self.tensor(id);
        let row_bytes = Self::rs_row_bytes(op, ext, None)?;
        let layout = self.rs_laid(op)?;
        if self.rs_skip_ext_copy(seat) {
            return Ok(());
        }
        let (indptr, lanes) = self.rs_indptr();
        let tables = self.rs_tables(seat);
        crate::kernels_cuda::runtime::channel::rs_ext_land(
            self.ctx(),
            ext.ptr,
            target.ptr,
            row_bytes,
            indptr.ptr,
            layout.csr.ptr,
            lanes,
            tables.lanes,
        )
    }

    /// Forgets what an earlier walk of this fire laid in the scratch: a
    /// capture after the warm walk records every extended layout it reads.
    pub(crate) fn rs_rewind(&self) {
        if let Some(scratch) = self.rs.as_ref().and_then(|seat| seat.scratch) {
            scratch.reset();
        }
    }

    /// An extended op begins: it lays the window's layout anew, on its own
    /// stream ([`RsLayout`]).
    pub(crate) fn rs_begin(&self) {
        if let Some(scratch) = self.rs.as_ref().and_then(|seat| seat.scratch) {
            scratch
                .layouts
                .borrow_mut()
                .remove(&self.window().span().lane_offset);
        }
    }

    /// The extended op about to run is a lone conv's, a layer of its own.
    pub(crate) fn rs_begin_lone(&self) {
        if let Some(scratch) = self.rs.as_ref().and_then(|seat| seat.scratch) {
            scratch.begin_lone(self.window().span().lane_offset);
        }
    }

    /// Whether `id` is a lone conv's buffered rows.
    pub(crate) fn rs_lone(&self, id: ValueId) -> bool {
        self.rs
            .as_ref()
            .is_some_and(|seat| seat.buffers.planes().lone(id))
    }

    pub(crate) fn rs_layer_done(&self) {
        if let Some(scratch) = self.rs.as_ref().and_then(|seat| seat.scratch) {
            scratch.layer_done(self.window().span().lane_offset);
        }
    }

    /// Whether `id` is a buffered plane of this buffering fire: a decode
    /// step reading it carries each lane's buffered rows ahead of its own
    /// and lands its own row in the buffer itself.
    pub(crate) fn rs_buffered(&self, id: ValueId) -> bool {
        self.rs
            .as_ref()
            .is_some_and(|seat| seat.buffers.planes().of(id).is_some())
    }

    /// Whether `gates` is a decode step's gate prep output in a buffering
    /// fire, whose `[b | a]` its recurrence lands.
    pub(crate) fn rs_step_gates(&self, gates: ValueId) -> bool {
        self.rs
            .as_ref()
            .is_some_and(|seat| seat.buffers.planes().step_gates(gates).is_some())
    }

    /// Value `id`'s buffered plane.
    pub(crate) fn rs_plane(
        &self,
        op: &'static str,
        id: ValueId,
    ) -> Result<crate::store::rs::Plane, crate::kernels_cuda::Error> {
        self.rs
            .as_ref()
            .and_then(|seat| seat.buffers.planes().of(id))
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!(
                    "value {} is no plane this load buffers, so a lane's carried rows have \
                     nowhere to be read from",
                    id.0
                ),
            })
    }

    /// The window's qo boundaries as its recurrent kernels read them.
    pub(crate) fn rs_qo_indptr(&self) -> Tensor {
        self.rs_indptr().0
    }

    /// This load's buffered planes, where the fire buffers.
    pub(crate) fn rs_planes(&self) -> Option<&'c crate::store::rs::Planes> {
        self.rs.as_ref().map(|seat| seat.buffers.planes())
    }

    /// The carried rows a decode step of this window reads: the staged
    /// tables, the commit lengths of `pool` and the places of the step's
    /// buffered `planes` (in the order its kernel reads them).
    /// The beam groups' folds a recurrent layer runs before its step: a
    /// carry over the fire's whole lane table
    /// (a fold names its representative by its fire lane) placing `planes`,
    /// the fold table, and its entries. `None`: the fire's body folds none.
    pub(crate) fn rs_group_folds(
        &self,
        op: &'static str,
        planes: &[crate::store::rs::Plane],
    ) -> Result<Option<(crate::kernels_cuda::ssm::Carry, Tensor, u32)>, crate::kernels_cuda::Error>
    {
        let Some(seat) = self.rs.as_ref() else {
            return Ok(None);
        };
        let Some((folds, entries)) = seat.folds else {
            return Ok(None);
        };
        let tables = seat.tables;
        let mut carry = crate::kernels_cuda::ssm::Carry {
            lanes: tables.lanes,
            pages: tables.pages,
            lane_rows: tables.lane_rows,
            replay_spans: tables.replay_spans,
            page_tokens: tables.page_tokens.max(1),
            ..crate::kernels_cuda::ssm::Carry::NONE
        };
        for (at, &plane) in planes.iter().enumerate() {
            let place = seat
                .buffers
                .place(plane)
                .map_err(|fault| Self::rs_fault(op, fault))?;
            carry.plane_off[at] = place.off;
            carry.plane_stride[at] = place.stride;
        }
        let table = Tensor::new(folds, entries, 3, poem_ir::Dtype::U32);
        Ok(Some((carry, table, entries)))
    }

    /// The buffered ids of the n-gram window whose state is `state`, in a
    /// buffering fire.
    pub(crate) fn rs_window(
        &self,
        op: &'static str,
        state: ValueId,
    ) -> Result<Option<crate::store::rs::Plane>, crate::kernels_cuda::Error> {
        let Some(seat) = self.rs.as_ref() else {
            return Ok(None);
        };
        let row = match self.values.get(state.0 as usize).map(|v| &v.def) {
            Some(Def::Cache(row)) => *row,
            _ => u32::MAX,
        };
        match seat.buffers.planes().window(row) {
            Some(plane) => Ok(Some(plane)),
            None => Err(crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("value {} is no n-gram window this load buffers", state.0),
            }),
        }
    }

    pub(crate) fn rs_carry(
        &self,
        op: &'static str,
        planes: &[crate::store::rs::Plane],
        pool: &RecurrentPool,
    ) -> Result<crate::kernels_cuda::ssm::Carry, crate::kernels_cuda::Error> {
        let Some(seat) = self.rs.as_ref() else {
            return Ok(crate::kernels_cuda::ssm::Carry::NONE);
        };
        let tables = self.rs_tables(seat);
        let mut carry = crate::kernels_cuda::ssm::Carry {
            lanes: tables.lanes,
            pages: tables.pages,
            lane_rows: tables.lane_rows,
            replay_spans: tables.replay_spans,
            commit_len: pool.commit_len.ptr,
            page_tokens: tables.page_tokens.max(1),
            #[cfg(not(feature = "rocm"))]
            split: if seat.splits {
                seat.buffers.split_room()
            } else {
                0
            },
            ..crate::kernels_cuda::ssm::Carry::NONE
        };
        for (at, &plane) in planes.iter().enumerate() {
            let place = seat
                .buffers
                .place(plane)
                .map_err(|fault| Self::rs_fault(op, fault))?;
            carry.plane_off[at] = place.off;
            carry.plane_stride[at] = place.stride;
        }
        Ok(carry)
    }

    pub(crate) fn values(&self) -> &'c [ValueDecl] {
        self.values
    }

    pub(crate) fn nodes(&self) -> &'c [Node] {
        self.nodes
    }

    pub(crate) fn at_region(&self) -> u32 {
        self.place.region.get()
    }

    pub(crate) fn uncut(&self, id: ValueId) -> Tensor {
        self.whole(id)
    }

    /// Backing row capacity starting at `self.tensor(id).ptr`: when the
    /// standing window addresses the full plane (`plane_base() == true`),
    /// kernels add `row0` from `WINDOW` so TMA descriptors must span `whole.rows`.
    #[cfg(feature = "device")]
    pub(crate) fn backing_rows(&self, id: ValueId) -> u32 {
        let t = self.tensor(id);
        if self.plane_base() {
            self.whole(id).rows.max(t.rows)
        } else {
            t.rows
        }
    }

    pub(crate) fn set_copy(&mut self, plan: CopyPlan) {
        self.copy = plan;
    }

    #[must_use]
    pub fn across(mut self, side: &'c [&'c Ctx], stream: &'c Cell<u32>) -> Self {
        self.side = side;
        self.stream = stream;
        self
    }

    #[must_use]
    pub fn conditional(mut self, body: &'c Ctx, stream: &'c Cell<u32>) -> Self {
        self.body = Some(body);
        self.stream = stream;
        self
    }

    /// The decoded-weight tile each stream was warmed with at load, main
    /// stream first; a plane wider than its tile is served by the
    /// fused-dequant arm rather than growing it.
    #[must_use]
    pub fn decoded_tiles(mut self, tiles: &'c [u64]) -> Self {
        self.decoded = tiles;
        self
    }

    /// Whether this region's stream holds an `[n, k]` plane in bf16. A
    /// conditional body runs in the main stream's order and decodes into its
    /// tile; a load that warmed no tiles decodes as it did.
    pub(crate) fn decoded_tile_holds(&self, n: u32, k: u32) -> bool {
        let at = self.stream_index() as usize;
        self.decoded
            .get(at)
            .is_none_or(|tile| u64::from(n).saturating_mul(u64::from(k)).saturating_mul(2) <= *tile)
    }

    /// The stream this region launches on, as its region states it: 0 the
    /// fire's main stream (a fire walked on no side stream, or a
    /// conditional body, which runs in the main stream's order).
    pub(crate) fn stream_index(&self) -> u32 {
        match self.stream.get() {
            _ if self.side.is_empty() => 0,
            crate::window::BODY => 0,
            n => n,
        }
    }

    pub(crate) fn ctx(&self) -> &'c Ctx {
        let ctx = match self.body {
            Some(body) if self.stream.get() == crate::window::BODY => body,
            _ if self.side.is_empty() => self.ctx,
            _ => match self.stream.get() {
                0 => self.ctx,
                n => self.side.get(n as usize - 1).copied().unwrap_or(self.ctx),
            },
        };
        // The received rows are every rank's, padding marked -1: neither
        // this rank's window nor its pad says which are live.
        if self.received.get() {
            ctx.arm(Pad::default());
            ctx.arm_stage(0);
        } else {
            ctx.arm(self.here());
            ctx.arm_stage(self.live_at());
        }
        let region = self.place.region.get();
        media_fence(ctx, region);
        ctx.arm_region(region);
        ctx.arm_lane(self.place.lane.get());
        ctx
    }

    fn here(&self) -> Pad {
        let standing = self.standing();
        let pad = standing.pad;
        if pad.bucket <= pad.rows {
            return Pad::default();
        }
        if standing.whole { pad } else { Pad::default() }
    }

    fn plane_base(&self) -> bool {
        self.standing().plane()
    }

    fn absolute_base(&self) -> bool {
        self.standing().absolute()
    }

    /// Whether `id`'s rows are laid at its plane's base under this window,
    /// the window's own `win[1]` rows in (`Run::cut` leaves a token-rowed
    /// value of the primary axis uncut under a moving window): a kernel
    /// reading them adds the staged offset itself.
    fn at_plane_base(&self, id: ValueId) -> bool {
        let at = id.0 as usize;
        if !self.plane_base()
            || self.window().gathered.is_some()
            || self.expert.get(at).copied().unwrap_or(false)
            || self.readout_rowed_shaped(id)
        {
            return false;
        }
        let Some(Ty::Tensor { shape, .. }) = self.values.get(at).map(|decl| &decl.ty) else {
            return false;
        };
        shape.first().is_some_and(|dim| {
            matches!(
                dim,
                Dim::Tokens | Dim::TokensTimes(_) | Dim::Patches | Dim::Voxels
            ) && dim.axis() == Some(poem_ir::RowAxis::PRIMARY)
        })
    }

    /// The staged window a floor launch over result `out` and parameters
    /// `ins` reads: under a recorded body a token-rowed result sits at its
    /// plane's base with the window `win[1]` rows in, and the floor's
    /// kernels land only what the window says; none where `out` is cut to
    /// its rows already.
    pub(crate) fn floor_staged(&self, out: ValueId, ins: &[ValueId]) -> crate::floor::Staged {
        let win = self.live_at();
        if win == 0 || !self.at_plane_base(out) {
            return crate::floor::Staged::NONE;
        }
        let follows = ins
            .iter()
            .enumerate()
            .filter(|&(_, &v)| self.at_plane_base(v))
            .fold(crate::floor::Staged::RESULT, |bits, (k, _)| bits | (1 << k));
        crate::floor::Staged {
            win,
            follows,
            fan: self.plane_fan(out).max(1),
        }
    }

    fn live_at(&self) -> u64 {
        let at = self
            .windows
            .live_at(self.place.region.get(), self.place.run.get());
        if at == 0 || !self.standing().armed() {
            0
        } else {
            at
        }
    }

    fn carve_rows(&self) -> Option<u32> {
        self.standing().rows(self.window().span())
    }

    fn carve_lanes(&self) -> Option<u32> {
        self.standing().lanes(self.windows, self.window().span())
    }

    /// How many rows of `plane` (a value laid over token rows, a run of
    /// them per token) one token takes. An expert region's value is laid
    /// over every rank's tokens at the bucket.
    pub(crate) fn plane_fan(&self, plane: ValueId) -> u32 {
        // A plane over selected, lane, voxel, or ragged rows is no per-token
        // packing (`TokensTimes(k)`), however many rows its carve or scale
        // factor gives it: a readout ceiling or upsampled voxel grid may
        // exceed the fire's token count.
        if let Some(Ty::Tensor { shape, .. }) =
            self.values.get(plane.0 as usize).map(|decl| &decl.ty)
            && matches!(
                shape.first(),
                Some(
                    Dim::Readouts
                        | Dim::Lanes
                        | Dim::LanesPlus(_)
                        | Dim::Const(_)
                        | Dim::Voxels
                        | Dim::VoxelsScaled(..)
                        | Dim::Images
                        | Dim::ImagesPlus(_)
                        | Dim::Clips
                        | Dim::ClipsPlus(_)
                        | Dim::Patches
                        | Dim::Ragged { .. }
                )
            )
        {
            return 1;
        }
        // An expert region's value, or a readout-rowed one, is laid over
        // other rows than the token window's (every rank's tokens at the
        // bucket; the fire's readout rows): its fan is the one it states.
        if (self.expert.get(plane.0 as usize).copied().unwrap_or(false)
            || self.readout_rowed_shaped(plane))
            && let Some(Ty::Tensor { shape, .. }) =
                self.values.get(plane.0 as usize).map(|decl| &decl.ty)
        {
            return match shape.first() {
                Some(Dim::TokensTimes(k)) => (*k).max(1),
                Some(Dim::Tokens) => 1,
                _ => 1,
            };
        }
        let plane_rows = self.tensor(plane).rows;
        let tokens = if self.expert.get(plane.0 as usize).copied().unwrap_or(false) {
            self.bucket() * self.ep_rank().map_or(1, |ep| ep.wires.len() as u32)
        } else {
            self.carve_rows()
                .unwrap_or_else(|| self.window().span().rows)
        };
        // Fewer rows than tokens: a plane over selected rows (a readout's, a draft's).
        if tokens == 0 || plane_rows < tokens {
            return 1;
        }
        assert_eq!(
            plane_rows % tokens,
            0,
            "a {plane_rows}-row packed plane (value {}, {:?}) does not divide into {tokens} \
             token rows, so no fan-out scales the staged seat onto its row axis",
            plane.0,
            self.values.get(plane.0 as usize).map(|decl| &decl.ty),
        );
        (plane_rows / tokens).max(1)
    }

    pub(crate) fn bindings(&self) -> &FireBindings {
        &self.fire
    }

    pub(crate) fn window(&self) -> &'c Window {
        self.windows
            .at(self.place.region.get(), self.place.run.get())
    }

    #[cfg(feature = "device")]
    pub(crate) fn segments(&self) -> Option<Segments> {
        let window = self.window();
        let count = window.segs();
        if count == 0 {
            return None;
        }
        Some(Segments {
            list: window.segments,
            count,
            cap: window.segment_cap,
            max_rows: window.segment_rows(),
        })
    }

    fn struct_at(&self, id: ValueId) -> usize {
        self.place.run.get() as usize * self.values_wide + id.0 as usize
    }

    pub(crate) fn qo_indptr(&self) -> Tensor {
        self.window().indptr
    }

    pub(crate) fn qo_indptr_host(&self) -> &'c [i32] {
        &self.window().indptr_host
    }

    /// Whether the active region/window runs in the single-token decode regime
    /// vs. multi-token chunked prefill regime ([`Windows::steps`]).
    pub(crate) fn is_step_window(&self) -> bool {
        self.windows
            .steps(self.place.region.get(), self.place.run.get())
    }

    pub(crate) fn qo_indptr_absolute(&self) -> Option<Tensor> {
        debug_assert!(
            {
                let absolute = self.qo_indptr_absolute_host();
                let rebased = self.qo_indptr_host();
                rebased.is_empty()
                    || absolute.is_empty()
                    || (absolute.len() == rebased.len()
                        && absolute
                            .iter()
                            .zip(rebased)
                            .all(|(there, here)| there - absolute[0] == *here))
            },
            "a window's two readings of its qo boundaries disagree",
        );
        self.windows.qo_absolute()
    }

    pub(crate) fn qo_indptr_absolute_host(&self) -> &'c [i32] {
        let span = self.window().span();
        let first = span.lane_offset as usize;
        let last = first + span.lanes as usize;
        self.windows
            .qo_absolute_host()
            .get(first..=last)
            .unwrap_or_default()
    }

    pub(crate) fn total_tokens(&self) -> u32 {
        self.window().span().rows
    }

    /// A non-causal prefill stating no mask reads these: its classes stage every key.
    pub(crate) fn mask_bits(&self) -> Tensor {
        self.maybe_mask_bits().unwrap_or_else(|| {
            panic!("a prefill that is not causal reads mask bits this fire left unbound")
        })
    }

    /// Fire-wide attention mask bitplane when staged by this fire.
    pub(crate) fn maybe_mask_bits(&self) -> Option<Tensor> {
        self.fire.geometry.first().and_then(|seat| seat.mask)
    }

    /// Whether `id` is a model runtime input (e.g. fire-staged attention mask).
    pub(crate) fn is_port_value(&self, id: ValueId) -> bool {
        self.values
            .get(id.0 as usize)
            .is_some_and(|v| matches!(v.def, Def::Input(_)))
    }

    /// Each lane's mask word, cut to the window's lanes as `mask_indptr` is
    /// (a copied window's own, gathered).
    pub(crate) fn mask_origin(&self) -> Option<Tensor> {
        if let Some(gathered) = &self.window().gathered {
            return gathered.mask.as_ref().map(|mask| mask.origin);
        }
        if self.plane_base() {
            return self.fire.tables.mask_origin;
        }
        let span = self.window().span();
        self.fire
            .tables
            .mask_origin
            .map(|table| skip(table, span.lane_offset, span.lanes))
    }

    pub(crate) fn mask_indptr(&self) -> Option<Tensor> {
        if let Some(gathered) = &self.window().gathered {
            return gathered.mask.as_ref().map(|mask| mask.indptr);
        }
        if self.plane_base() {
            return self.fire.tables.mask_indptr;
        }
        let span = self.window().span();
        self.fire
            .tables
            .mask_indptr
            .map(|table| skip(table, span.lane_offset, span.lanes + 1))
    }

    fn cut(&self, id: ValueId, handle: Tensor) -> Tensor {
        let at = id.0 as usize;
        if self.expert.get(at).copied().unwrap_or(false) {
            return self.received(at, handle);
        }
        // The mask bits stay where the fire staged them: a copied window's
        // lanes read them through their gathered offsets.
        if self.window().gathered.is_some()
            && !matches!(self.values[at].def, Def::Input(RuntimeInput::Mask))
        {
            return self.compacted(id, handle);
        }
        // A selection's packing tables are indexed by group, or by the
        // selection's own lanes in packing order, never by the fire's lanes:
        // a class window's lane offset does not slice them (as the kv
        // indptr it shares a shape with is sliced), nor what is made of them
        // alone, row for row (a group's bounds scaled to a coarser grid).
        if matches!(self.values[at].def, Def::Input(RuntimeInput::Mask))
            || self.packing_rowed.get(at).copied().unwrap_or(false)
        {
            return handle;
        }
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return handle;
        };
        let seated = self.window();
        let window = seated.span();
        let plane = self.plane_base();
        let ceiling = self.carve_rows();
        let rows = ceiling.unwrap_or(window.rows);

        let Some(&dim) = shape.first() else {
            return handle;
        };
        let Some(axis) = dim.axis() else {
            return handle;
        };
        let span = seated.on(axis);

        let row = |times: u32| {
            let primary = axis == poem_ir::RowAxis::PRIMARY;
            let extent = if primary { rows } else { span.rows };
            let offset = if primary && plane { 0 } else { span.row_offset };
            (offset * times, extent * times)
        };
        let lane = |plus: u32| (span.lane_offset, span.lanes + plus);

        let readout_cut = |times: u32| -> Option<(u32, u32)> {
            if !self.readout_rowed.0.get(at).copied().unwrap_or(false) {
                return None;
            }
            let probe = self.readout_rowed.1?;
            let cap = self.whole(probe).rows;
            let (r_skip, r_keep) = if self.absolute_base() || ceiling.is_some() {
                (0, cap)
            } else {
                readout_span(&self.fire.readout_indptr, span.lane_offset, span.lanes, cap)
            };
            Some((r_skip * times, r_keep * times))
        };

        let (skip, keep) = match dim {
            Dim::Const(_) => return handle,
            Dim::Tokens => readout_cut(1).unwrap_or_else(|| row(1)),
            Dim::TokensTimes(k) => readout_cut(k).unwrap_or_else(|| row(k)),
            // A merged row stands at its patches' over the merge.
            Dim::Patches => {
                let (first, rows) = row(1);
                poem_ir::value::scaled_span(1, self.fold(id), first, rows)
            }
            Dim::Readouts => {
                // During whole-fire / armed-body walks (where the synthetic
                // arming fire carries fewer live readouts than the carved
                // readout ceiling), keep the full carved ceiling so captured
                // readout/MTP kernels cover every live readout row at replay.
                if self.absolute_base() || ceiling.is_some() {
                    return handle;
                }
                readout_span(
                    &self.fire.readout_indptr,
                    span.lane_offset,
                    span.lanes,
                    handle.rows,
                )
            }
            Dim::Lanes => {
                // Under a captured whole-fire body, keep the fire's lane carve
                // so one body serves every lane count without re-capturing.
                // Otherwise (or on a sub-window such as a per-stream `merge`
                // branch), slice to this window's own lanes so branches read
                // and write only their own rows.
                if self.standing().armed() && self.standing().whole {
                    return handle;
                }
                lane(0)
            }
            // A capturing lane's rows are its reader's, never a carve's.
            Dim::Capturing | Dim::ContextTimes(_) | Dim::ContextPages => return handle,
            Dim::LanesPlus(k) => lane(k),
            Dim::Images => lane(0),
            Dim::ImagesPlus(k) => lane(k),
            Dim::Voxels | Dim::VoxelsScaled(..) => {
                (self.clip_rows).span((id, dim), span, &self.fire.clip_starts)
            }
            Dim::Clips => lane(0),
            Dim::ClipsPlus(k) => lane(k),
            Dim::Ragged { num, den, .. } => {
                poem_ir::value::scaled_span(num, den, span.row_offset, span.rows)
            }
        };
        if skip == 0 && keep >= handle.rows {
            return handle;
        }
        let stride = u64::from(handle.width)
            * poem_compiler::arena::elem_bytes(handle.dtype).unwrap_or_else(|| {
                panic!(
                    "value {at} is stored as {:?}, which has no element size and so no \
                     row to step by",
                    handle.dtype
                )
            });
        Tensor::new(
            handle.ptr + u64::from(skip) * stride,
            keep.min(handle.rows.saturating_sub(skip)),
            handle.width,
            handle.dtype,
        )
    }

    /// An expert region's value: the rows this rank received, every rank's
    /// tokens at the step's bucket from the first, whatever this rank's own
    /// window or walk. Its arena slot is carved at the bucket for it.
    fn received(&self, at: usize, handle: Tensor) -> Tensor {
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return handle;
        };
        let times = match shape.first() {
            Some(Dim::TokensTimes(k)) => *k,
            Some(Dim::Tokens) => 1,
            _ => return handle,
        };
        let bucket = self.ceilings.pad_on(poem_ir::RowAxis::Tokens).bucket;
        Tensor::new(
            handle.ptr,
            (bucket * times).min(handle.rows),
            handle.width,
            handle.dtype,
        )
    }

    fn compacted(&self, id: ValueId, handle: Tensor) -> Tensor {
        let at = id.0 as usize;
        let gathered = self
            .window()
            .gathered
            .as_ref()
            .expect("`compacted` is reached only through a gathered window");
        if let Def::Input(RuntimeInput::Geometry { kind }) = &self.values[at].def {
            let Some(table) = gathered.page_tables.get(self.table_of(*kind)) else {
                return handle;
            };
            return match kind {
                GeomKind::Indptr => table.page_indptr,
                GeomKind::Indices => table.page_indices,
                GeomKind::LastPageLen => table.last_page_lens,
                GeomKind::KvLen => table.kv_len,
                _ => handle,
            };
        }
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return handle;
        };
        match shape.first() {
            Some(Dim::Tokens | Dim::TokensTimes(_)) => {
                assert_eq!(
                    self.copy.region,
                    self.place.region.get(),
                    "value {at} is being resolved inside a copied region whose gather \
                     has not run; `poem_exec::fire::walk` brackets a copied region's \
                     nodes and this is what says the bracket was lost",
                );
                self.copy.tight(handle.ptr).unwrap_or_else(|| {
                    panic!(
                        "value {at} is row-shaped and its column was not compacted; the \
                         copy plan is built from the same region's operands the walk is \
                         dispatching, so a miss is a plan and a template built apart"
                    )
                })
            }
            _ => handle,
        }
    }

    pub(crate) fn packing(
        &self,
        at: usize,
        key: poem_exec::fire::PackingKey,
    ) -> crate::inputs::PackingHandles {
        self.fire
            .packings
            .iter()
            .find(|(have, _)| *have == key)
            .map(|(_, tables)| *tables)
            .unwrap_or_else(|| {
                panic!(
                    "value {at} reads the packing tables of {key:?}, which this fire staged \
                     none of; the load carves one per selection the plan reads"
                )
            })
    }

    /// Each seat's packed rows (`poem_exec::fire::Packed::lane_bounds`) of the
    /// selection whose packed segments `csr` bounds; `None` where `csr` is no
    /// selection's lane bounds.
    pub(crate) fn lane_bounds(&self, csr: ValueId) -> Option<Tensor> {
        let at = csr.0 as usize;
        match &self.values[at].def {
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::LaneIndptr { select },
                ..
            }) => Some(
                self.packing(at, poem_exec::fire::PackingKey::of(*select))
                    .lane_bounds,
            ),
            _ => None,
        }
    }

    fn guest(&self, at: usize, id: u32) -> Tensor {
        self.fire
            .inputs
            .iter()
            .find(|bound| bound.id == id)
            .map(|bound| bound.tensor)
            .unwrap_or_else(|| {
                panic!("value {at} reads guest input {id}, which this load carved no rectangle for")
            })
    }

    pub(crate) fn run_index(&self) -> u32 {
        self.place.run.get()
    }

    /// The epilogue the load loaded for the anchored region of `key`.
    #[cfg(not(feature = "rocm"))]
    pub(crate) fn anchor_epilogue(
        &self,
        key: u64,
    ) -> Option<&'static crate::kernels_cuda::linear::skeleton::Epilogue> {
        self.regions.anchor(key)
    }

    /// The kernel the load generated for the region of `body` over rows
    /// `width` wide, its parameters read as `forms` says and landing in
    /// `outs` as their planes store them.
    pub(crate) fn region_kernel(
        &self,
        body: u64,
        width: u32,
        forms: &[crate::kernels_cuda::synth::In],
        outs: &[ValueId],
    ) -> Option<crate::kernels_cuda::synth::Synthesized> {
        let results: Vec<crate::kernels_cuda::synth::Out> = outs
            .iter()
            .map(|&v| crate::kernels_cuda::synth::Out::Rows(self.tensor(v).dtype))
            .collect();
        self.regions.get(body, width, forms, &results)
    }

    pub(crate) fn lane_shaped(&self, id: ValueId) -> bool {
        matches!(
            &self.values[id.0 as usize].ty,
            Ty::Tensor { shape, .. } if matches!(shape.first(), Some(Dim::Lanes | Dim::Readouts))
        )
    }

    /// Whether `id` is laid over the fire's token rows as a row index
    /// names them: from the fire's first row, as `readout_rows` counts
    /// every lane's rows, so a window that starts past it reads `id` from
    /// the fire's first row and not its own. A gathered window's rows are
    /// its own, and so are a readout-rowed or expert value's.
    pub(crate) fn indexed_fire_wide(&self, id: ValueId) -> bool {
        #[cfg(feature = "device")]
        if self.expert_shaped(id) {
            return false;
        }
        self.window().gathered.is_none()
            && !self.readout_rowed_shaped(id)
            && matches!(
                &self.values[id.0 as usize].ty,
                Ty::Tensor { shape, .. } if matches!(shape.first(), Some(Dim::Tokens))
            )
    }

    pub(crate) fn voxel_shaped(&self, id: ValueId) -> bool {
        matches!(
            &self.values[id.0 as usize].ty,
            Ty::Tensor { shape, .. } if matches!(shape.first(), Some(Dim::Voxels | Dim::VoxelsScaled(..)))
        )
    }

    /// Whether `id`'s leading dimension is scaled relative to its axis window
    /// (`Dim::VoxelsScaled(n, d)` or `Dim::Ragged { num, den, .. }` with `n != d`),
    /// so the unscaled axis window (`ctx.stage()` / `span.rows` / `span.row_offset`)
    /// does not match `id`'s row count or offset (`run.tensor(id)` already holds
    /// the exact scaled slice).
    pub(crate) fn scaled_shaped(&self, id: ValueId) -> bool {
        matches!(
            &self.values[id.0 as usize].ty,
            Ty::Tensor { shape, .. }
                if matches!(
                    shape.first(),
                    Some(Dim::VoxelsScaled(n, d)) if n != d
                ) || matches!(
                    shape.first(),
                    Some(Dim::Ragged { num, den, .. }) if num != den
                )
        )
    }

    /// Whether `id` states its rows itself (a weight at another dtype): the
    /// same ones in every window, so none starts past the first of them.
    pub(crate) fn constant_shaped(&self, id: ValueId) -> bool {
        matches!(
            &self.values[id.0 as usize].ty,
            Ty::Tensor { shape, .. } if matches!(shape.first(), Some(Dim::Const(_)))
        )
    }

    /// Whether `id`'s rows do not align 1:1 with the unscaled axis window
    /// (`constant_shaped`, `lane_shaped`, `voxel_shaped` or `scaled_shaped`), requiring
    /// unwindowed dispatch against `run.tensor(id)`'s own pointer and row count.
    pub(crate) fn unwindowed_shaped(&self, id: ValueId) -> bool {
        self.constant_shaped(id)
            || self.lane_shaped(id)
            || self.voxel_shaped(id)
            || self.scaled_shaped(id)
            || self.readout_rowed_shaped(id)
    }

    /// Whether `id` is declared over tokens (`Dim::Tokens`,
    /// `Dim::TokensTimes(k)`) but made on a purely readout-rowed path (an
    /// MoE inside an MTP head): its rows are the fire's readout rows, as
    /// [`Run::tensor`] cuts them, not the token window's, so the window's
    /// span and staged seat say nothing of them.
    pub(crate) fn readout_rowed_shaped(&self, id: ValueId) -> bool {
        self.readout_rowed
            .0
            .get(id.0 as usize)
            .copied()
            .unwrap_or(false)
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

    /// Whether `id` lives inside an EP expert region whose rows span every
    /// rank's received tokens (`world * bucket`) rather than this rank's
    /// local token window (`win->live_rows`).
    #[cfg(feature = "device")]
    pub(crate) fn expert_shaped(&self, id: ValueId) -> bool {
        self.expert.get(id.0 as usize).copied().unwrap_or(false)
    }

    /// Declared IR `(dtype, last_const_dim)` for values without a single flat
    /// device `Tensor` (e.g. quantized multi-plane weights or KV pools).
    #[cfg(feature = "device")]
    pub(crate) fn value_dtype_and_cols(&self, id: ValueId) -> Option<(poem_ir::Dtype, u32)> {
        let Ty::Tensor { dtype, shape } = &self.values.get(id.0 as usize)?.ty else {
            return None;
        };
        let cols = shape
            .last()
            .and_then(|d| match d {
                Dim::Const(c) => u32::try_from(*c).ok(),
                _ => None,
            })
            .unwrap_or(0);
        Some((*dtype, cols))
    }

    pub(crate) fn unseated<T>(&self, launch: impl FnOnce() -> T) -> T {
        let held = match self.ctx().stage() {
            crate::kernels_cuda::ArgValue::Ptr(at) => at,
            _ => 0,
        };
        self.ctx().disarm_stage();
        let out = launch();
        if held != 0 {
            self.ctx().arm_stage(held);
        }
        out
    }

    pub(crate) fn unseated_mut<T>(&mut self, launch: impl FnOnce(&mut Self) -> T) -> T {
        let held = match self.ctx().stage() {
            crate::kernels_cuda::ArgValue::Ptr(at) => at,
            _ => 0,
        };
        self.ctx().disarm_stage();
        let out = launch(self);
        if held != 0 {
            self.ctx().arm_stage(held);
        }
        out
    }

    pub(crate) fn tensor(&self, id: ValueId) -> Tensor {
        self.cut(id, self.whole(id))
    }

    /// Each row's lane in the fire (`request_of_token`'s table), cut as
    /// `rows` is: row for row beside it, walked or captured. `None` where
    /// the region reads gathered seats.
    pub(crate) fn lanes_of_rows(&self, rows: ValueId) -> Option<Tensor> {
        if self.window().gathered.is_some() {
            return None;
        }
        Some(self.cut(rows, self.fire.lane_of_row))
    }

    pub(crate) fn resolvable(&self, id: ValueId) -> bool {
        let at = id.0 as usize;
        match self.values.get(at).map(|decl| &decl.def) {
            Some(Def::Op(_) | Def::Merge(_)) => {
                self.arena.slots.get(at).copied().flatten().is_some()
            }
            Some(Def::Weight(w)) => matches!(
                self.weights.0.get(*w as usize).copied().flatten(),
                Some(WeightRow::Dense(_) | WeightRow::Ordered(_))
            ),
            Some(Def::Bank(b)) => self.weights.5.get(*b as usize).is_some(),
            Some(Def::Input(input)) => match input {
                RuntimeInput::Tokens | RuntimeInput::ReadoutRows | RuntimeInput::Positions => true,
                RuntimeInput::Mask => self.fire.geometry.first().and_then(|s| s.mask).is_some(),
                RuntimeInput::AdapterRoutes => self.fire.adapter_routes.is_some(),
                RuntimeInput::Patches => self.fire.patches.is_some(),
                RuntimeInput::PatchSegments => self.fire.patch_segments.is_some(),
                RuntimeInput::PatchRoutes => self.fire.patch_routes.is_some(),
                RuntimeInput::ImageMarks => self.fire.image_marks.is_some(),
                RuntimeInput::PictureEnds => self.fire.picture_ends.is_some(),
                RuntimeInput::ImageGrids => self.fire.patch_grids.is_some(),
                RuntimeInput::PatchPlaces => self.fire.patch_places.is_some(),
                RuntimeInput::RunSegments => self.fire.run_segments.is_some(),
                RuntimeInput::PatchPositions => self.fire.patch_positions.is_some(),
                RuntimeInput::MropePositions => self.fire.mrope_positions.is_some(),
                RuntimeInput::Grid => self.fire.grid.is_some(),
                RuntimeInput::TokenGrid { .. } => self.fire.token_grid.is_some(),
                RuntimeInput::Guest {
                    id,
                    axis: poem_ir::InputAxis::Voxel,
                    ..
                } => self.fire.voxels.iter().any(|(fed, _)| fed == id),
                RuntimeInput::RowPermutation { select } => {
                    let key = poem_exec::fire::PackingKey::of(*select);
                    self.fire.packings.iter().any(|(have, _)| *have == key)
                }
                RuntimeInput::Guest { id, .. } => self.fire.inputs.iter().any(|b| b.id == *id),
                RuntimeInput::Geometry { kind } => match kind {
                    GeomKind::RequestOfToken => true,
                    GeomKind::GroupOfLane => self.fire.group_of_lane.is_some(),
                    GeomKind::GroupIndptr { select } | GeomKind::LaneIndptr { select } => {
                        let key = poem_exec::fire::PackingKey::of(*select);
                        self.fire.packings.iter().any(|(have, _)| *have == key)
                    }
                    GeomKind::GroupIndptrAt { select, down } => {
                        let key = poem_exec::fire::PackingKey {
                            select: *select,
                            down: Some(*down),
                        };
                        self.fire.packings.iter().any(|(have, _)| *have == key)
                    }
                    _ => self.fire.geometry.get(self.table_of(*kind)).is_some_and(
                        |seat| match kind {
                            GeomKind::Indptr => seat.indptr.is_some(),
                            GeomKind::Indices => seat.indices.is_some(),
                            GeomKind::SeqLens => seat.seq_lens.is_some(),
                            GeomKind::LastPageLen => seat.last_page_len.is_some(),
                            GeomKind::KvLen => seat.kv_len.is_some(),
                            GeomKind::RowValid => seat.row_valid.is_some(),
                            GeomKind::WritePage { .. } => seat.write_page.is_some(),
                            GeomKind::WriteOffset { .. } => seat.write_offset.is_some(),
                            GeomKind::RequestOfToken
                            | GeomKind::GroupOfLane
                            | GeomKind::GroupIndptr { .. }
                            | GeomKind::GroupIndptrAt { .. }
                            | GeomKind::LaneIndptr { .. } => true,
                        },
                    ),
                },
            },
            _ => false,
        }
    }

    #[cfg(feature = "device")]
    pub(crate) fn is_weight(&self, id: ValueId) -> bool {
        matches!(
            self.values.get(id.0 as usize).map(|decl| &decl.def),
            Some(Def::Weight(_))
        )
    }

    pub(crate) fn fire_wide(&self, id: ValueId) -> Tensor {
        self.whole(id)
    }

    /// The fire row `tensor(id)`'s row 0 stands at; fire-wide grids add it back.
    fn row_base(&self, id: ValueId) -> u32 {
        let (cut, whole) = (self.tensor(id), self.whole(id));
        let row = cut.dtype.row_bytes(cut.width).unwrap_or(0);
        if row == 0 || cut.ptr < whole.ptr {
            return 0;
        }
        u32::try_from((cut.ptr - whole.ptr) / row).unwrap_or(0)
    }

    /// The row `segments` counts `rows`' row 0 at: a fire's table (the
    /// patch rows' segments or runs, a selection's lane or group bounds)
    /// counts the fire's rows, so [`Self::row_base`]; an op's, its own rows
    /// from 0. A runtime input holding no row bounds is refused, and so is a
    /// gathered window, whose rows its compacted copy no longer stands at.
    pub(crate) fn segments_base(&self, segments: ValueId, rows: ValueId) -> Result<u32, String> {
        let Def::Input(input) = &self.values[segments.0 as usize].def else {
            return Ok(0);
        };
        let fire_rows = match input {
            RuntimeInput::PatchSegments | RuntimeInput::RunSegments => {
                if self.fold(rows) > 1 {
                    return Err(format!(
                        "the fire's {input:?} counts patches, and a row here is {} of them",
                        self.fold(rows)
                    ));
                }
                true
            }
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
        if !fire_rows {
            return Err(format!("the fire's {input:?} holds no row bounds"));
        }
        if self.window().gathered.is_some() {
            return Err(
                "a gathered window's rows stand where the fire's bounds do not count".into(),
            );
        }
        Ok(self.row_base(rows))
    }

    /// The box of each clip the op's window holds of `grid`, as the host
    /// works them out: none where the fire states no clips.
    #[cfg(feature = "device")]
    pub(crate) fn grid_boxes(&self, grid: ValueId) -> Vec<[u32; 3]> {
        let mut clips = self.window().on(poem_ir::RowAxis::Voxels);
        // (a copied window reads its voxels, and their grids, whole)
        if self.window().gathered.is_some() {
            (clips.lane_offset, clips.lanes) = (0, u32::MAX);
        }
        (self.clip_rows).boxes(grid, clips, &self.fire.clip_starts)
    }

    /// The row `grid` counts `rows`' first at: a grid, the fire's or one an
    /// op made, counts the rows of the plane it boxes; a token grid the
    /// fire's token rows.
    pub(crate) fn grid_base(
        &self,
        grid: ValueId,
        rows: ValueId,
    ) -> Result<u32, crate::kernels_cuda::Error> {
        let decl = &self.values[grid.0 as usize];
        if !matches!(decl.def, Def::Input(RuntimeInput::TokenGrid { .. })) {
            // (a copied window reads its voxels, and their grids, whole)
            if self.window().gathered.is_some() {
                return Ok(0);
            }
            let voxels = self.window().on(poem_ir::RowAxis::Voxels);
            return Ok((self.clip_rows).grid_first(grid, voxels, &self.fire.clip_starts));
        }
        let of_tokens = matches!(
            &self.values[rows.0 as usize].ty,
            Ty::Tensor { shape, .. } if shape.first() == Some(&Dim::Tokens)
        );
        match self.row_base(rows) {
            base if base == 0 || of_tokens => Ok(base),
            _ => Err(crate::kernels_cuda::Error::Backend {
                op: "a clip's grid",
                detail: "a token grid counts token rows, and it is read beside others past the \
                         fire's first"
                    .to_owned(),
            }),
        }
    }

    pub(crate) fn group_mask(
        &self,
        q: poem_ir::Selection,
        kv: poem_ir::Selection,
    ) -> Option<crate::inputs::GroupMaskHandles> {
        self.fire
            .group_masks
            .iter()
            .find(|mask| mask.q == q && mask.kv == kv)
            .copied()
    }

    fn whole(&self, id: ValueId) -> Tensor {
        let at = id.0 as usize;
        match &self.values[at].def {
            Def::Input(RuntimeInput::Tokens) => self.fire.tokens,
            Def::Input(RuntimeInput::ReadoutRows) => self.fire.readout_rows,
            Def::Input(RuntimeInput::Positions) => self.fire.positions,
            Def::Input(RuntimeInput::Mask) => {
                let seat = self.geometry(at, 0);
                seat.mask.unwrap_or_else(|| {
                    panic!("value {at} reads the mask bits, which this fire left unbound")
                })
            }
            Def::Input(RuntimeInput::AdapterRoutes) => {
                self.fire.adapter_routes.unwrap_or_else(|| {
                    panic!("value {at} reads this fire's adapter ids, which no lane of it carried")
                })
            }
            Def::Input(RuntimeInput::Patches) => self.fire.patches.unwrap_or_else(|| {
                panic!("value {at} reads this fire's patch rows, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::PatchSegments) => {
                self.fire.patch_segments.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's image boundaries, which no lane of it \
                         submitted"
                    )
                })
            }
            Def::Input(RuntimeInput::ImageMarks) => self.fire.image_marks.unwrap_or_else(|| {
                panic!(
                    "value {at} reads this fire's image marks, which this load reserved no \
                     stream for"
                )
            }),
            Def::Input(RuntimeInput::PictureEnds) => self.fire.picture_ends.unwrap_or_else(|| {
                panic!(
                    "value {at} reads this fire's picture ends, which this load reserved no \
                     stream for"
                )
            }),
            Def::Input(RuntimeInput::PatchRoutes) => self.fire.patch_routes.unwrap_or_else(|| {
                panic!(
                    "value {at} reads where this fire's tower rows land, and no lane of it \
                         submitted an image"
                )
            }),
            Def::Input(RuntimeInput::ImageGrids) => self.fire.patch_grids.unwrap_or_else(|| {
                panic!("value {at} reads this fire's image grids, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::PatchPlaces) => self.fire.patch_places.unwrap_or_else(|| {
                panic!("value {at} reads this fire's patch places, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::RunSegments) => self.fire.run_segments.unwrap_or_else(|| {
                panic!("value {at} reads this fire's run segments, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::PatchPositions) => {
                self.fire.patch_positions.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads where this fire's patches sit in their grids, and no \
                         lane of it submitted an image"
                    )
                })
            }
            Def::Input(RuntimeInput::MropePositions) => {
                self.fire.mrope_positions.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's (t, h, w) token positions, which this load \
                         reserved no stream for"
                    )
                })
            }
            Def::Input(RuntimeInput::Grid) => self.fire.grid.unwrap_or_else(|| {
                panic!("value {at} reads this fire's clip grid, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::TokenGrid { .. }) => {
                self.fire.token_grid.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's token-side clip grid, which no lane of \
                         it submitted"
                    )
                })
            }
            Def::Input(RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Voxel,
                width,
                dtype,
            }) => {
                let fed = (self.fire.voxels.iter())
                    .find(|(fed, _)| fed == id)
                    .map(|(_, rows)| *rows)
                    .unwrap_or_else(|| {
                        panic!(
                            "value {at} reads this fire's voxel input {id}, which no lane of it \
                             fed"
                        )
                    });
                assert_eq!(
                    (fed.width, fed.dtype),
                    (*width, *dtype),
                    "value {at} reads voxel input {id} as {width}-wide {dtype:?} and this fire \
                     staged it otherwise",
                );
                fed
            }
            Def::Input(RuntimeInput::RowPermutation { select }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))
                    .permutation
            }
            Def::Input(RuntimeInput::Guest { id, .. }) => self.guest(at, *id),
            Def::Input(RuntimeInput::Geometry { kind }) => {
                match kind {
                    GeomKind::RequestOfToken => return self.fire.lane_of_row,
                    GeomKind::GroupOfLane => {
                        return self.fire.group_of_lane.unwrap_or_else(|| {
                            panic!(
                                "value {at} reads the group table, which this fire staged none of"
                            )
                        });
                    }
                    GeomKind::GroupIndptr { select } => {
                        return self
                            .packing(at, poem_exec::fire::PackingKey::of(*select))
                            .group_indptr;
                    }
                    GeomKind::GroupIndptrAt { select, down } => {
                        let key = poem_exec::fire::PackingKey {
                            select: *select,
                            down: Some(*down),
                        };
                        return self.packing(at, key).group_indptr;
                    }
                    GeomKind::LaneIndptr { select } => {
                        return self
                            .packing(at, poem_exec::fire::PackingKey::of(*select))
                            .lane_indptr;
                    }
                    _ => {}
                }
                let table = self.table_of(*kind);
                let seat = self.geometry(at, table);
                let bound = match kind {
                    GeomKind::Indptr => seat.indptr,
                    GeomKind::Indices => seat.indices,
                    GeomKind::SeqLens => seat.seq_lens,
                    GeomKind::LastPageLen => seat.last_page_len,
                    GeomKind::KvLen => seat.kv_len,
                    GeomKind::RowValid => seat.row_valid,
                    GeomKind::RequestOfToken => unreachable!("the row-to-lane map returns early"),
                    GeomKind::WritePage { .. } => seat.write_page,
                    GeomKind::WriteOffset { .. } => seat.write_offset,
                    GeomKind::GroupOfLane
                    | GeomKind::GroupIndptr { .. }
                    | GeomKind::GroupIndptrAt { .. }
                    | GeomKind::LaneIndptr { .. } => unreachable!("the D2 tables return early"),
                };
                bound.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads {kind:?} of page table {table}, which this \
                         fire left unbound"
                    )
                })
            }
            Def::Weight(w) => {
                let row = *w as usize;
                match self.weights.0.get(row).copied().flatten() {
                    Some(WeightRow::Dense(handle) | WeightRow::Ordered(handle)) => handle,
                    Some(WeightRow::Planes { .. }) => panic!(
                        "value {at} is weight {row}, a split-plane bank; it resolves \
                         through `Run::planes`, never as one dense handle"
                    ),
                    None => panic!("value {at} is weight {row}, which the shell has not bound"),
                }
            }
            Def::Bank(b) => *self.weights.5.get(*b as usize).unwrap_or_else(|| {
                panic!("value {at} is adapter bank {b}, which the shell has not bound")
            }),
            Def::Op(_) | Def::Merge(_) => self
                .arena
                .slots
                .get(at)
                .copied()
                .flatten()
                .unwrap_or_else(|| {
                    panic!("value {at} has no arena slot, which the compiler should have cut")
                }),
            Def::Cache(_) => panic!(
                "value {at} is a cache row; it resolves to a pool through `Run::pool`, \
                 never to a tensor"
            ),
        }
    }

    pub(crate) fn has_arena_slot(&self, id: ValueId) -> bool {
        self.arena
            .slots
            .get(id.0 as usize)
            .copied()
            .flatten()
            .is_some()
    }

    /// Whether this compile serves `node`: every value it reads or makes
    /// that the arena holds has its slot (a regime split's twin that no
    /// class of the compile runs has none).
    pub(crate) fn runs_node(&self, node: &poem_ir::Node) -> bool {
        let mut values = Vec::new();
        poem_ir::Operands::inputs(&node.op, &mut values);
        poem_ir::Operands::outputs(&node.op, &mut values);
        values.iter().all(|v| {
            let at = v.0 as usize;
            match self.values.get(at).map(|d| &d.def) {
                Some(Def::Op(_) | Def::Merge(_)) => {
                    self.arena.slots.get(at).copied().flatten().is_some()
                }
                _ => true,
            }
        })
    }

    pub(crate) fn ragged(&self, id: ValueId) -> RaggedTensor {
        RaggedTensor {
            data: self.tensor(id),
            indptr: self.qo_indptr(),
        }
    }

    pub(crate) fn ragged_q(&self, id: ValueId) -> RaggedTensor {
        let indptr = if self.absolute_base() {
            self.qo_indptr_absolute()
                .unwrap_or_else(|| self.qo_indptr())
        } else {
            self.qo_indptr()
        };
        RaggedTensor {
            data: self.tensor(id),
            indptr,
        }
    }

    pub(crate) fn ragged_lanes(&self, id: ValueId) -> RaggedTensor {
        let indptr = self.qo_indptr();
        let indptr = match self.carve_lanes() {
            Some(lanes) if lanes + 1 > indptr.rows => {
                Tensor::new(indptr.ptr, lanes + 1, indptr.width, indptr.dtype)
            }
            _ => indptr,
        };
        RaggedTensor {
            data: self.tensor(id),
            indptr,
        }
    }

    /// The row table weight `id`'s gather reads its rows through: the
    /// weight cache's where the table streams by its rows, else none (the
    /// contiguous table).
    pub(crate) fn row_table(&self, id: ValueId) -> crate::kernels_cuda::linear::moe::RowTable {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return crate::kernels_cuda::linear::moe::RowTable::RESIDENT;
        };
        self.fire
            .tables
            .row_tables
            .iter()
            .find(|(param, _)| param == w)
            .map_or(
                crate::kernels_cuda::linear::moe::RowTable::RESIDENT,
                |(_, rows)| *rows,
            )
    }

    pub(crate) fn maybe_planes(&self, id: ValueId) -> Option<(Tensor, Tensor, Option<Tensor>)> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            return None;
        };
        match self.weights.0.get(*w as usize).copied().flatten() {
            Some(WeightRow::Planes {
                codes,
                scales,
                biases,
                repacked: false,
                atoms: false,
                lanes: false,
            }) => Some((codes, scales, biases)),
            _ => None,
        }
    }

    /// The fp8b128 codes and atom-laid exponents a grouped projection's bf16
    /// plane was requantized to in place at load (`kernel.gemm.fp8_o_down`).
    #[cfg(feature = "cuda")]
    pub(crate) fn fp8_grouped_plane(&self, id: ValueId) -> Option<(Tensor, Tensor)> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        self.weights.1.get(&(*w as usize)).copied()
    }

    /// The bf16 copy a block-FP8 dense plane keeps (`kernel.gemm.fp8_shadow`).
    #[cfg(feature = "cuda")]
    pub(crate) fn fp8_shadow(&self, id: ValueId) -> Option<Tensor> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        self.weights.2.get(&(*w as usize)).copied()
    }

    /// The 1x32 exponents a block-FP8 dense plane keeps (`kernel.gemm.fp8_mx`).
    #[cfg(feature = "cuda")]
    pub(crate) fn fp8_mx_atoms(&self, id: ValueId) -> Option<Tensor> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        self.weights.4.get(&(*w as usize)).copied()
    }

    /// The fp8b128 copy an MXFP4 bank keeps (`kernel.moe.mxfp4_fp8_from`).
    #[cfg(feature = "cuda")]
    pub(crate) fn mxfp4_fp8_bank(&self, id: ValueId) -> Option<(Tensor, Tensor)> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        self.weights
            .3
            .get(&(*w as usize))
            .copied()
            .filter(|(c, _)| c.dtype == poem_ir::Dtype::E4m3)
    }

    /// The bf16 copy an MXFP4 bank keeps (`kernel.moe.mxfp4_bf16_from`).
    #[cfg(feature = "cuda")]
    pub(crate) fn mxfp4_bf16_bank(&self, id: ValueId) -> Option<Tensor> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        self.weights
            .3
            .get(&(*w as usize))
            .map(|(c, _)| *c)
            .filter(|c| c.dtype == poem_ir::Dtype::Bf16)
    }

    pub(crate) fn maybe_tiled_planes(&self, id: ValueId) -> Option<(Tensor, Tensor, Tensor)> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            return None;
        };
        match self.weights.0.get(*w as usize).copied().flatten() {
            Some(WeightRow::Planes {
                codes,
                scales,
                biases: Some(biases),
                repacked: true,
                atoms: false,
                lanes: _,
            }) => Some((codes, scales, biases)),
            _ => None,
        }
    }

    #[cfg(not(feature = "rocm"))]
    pub(crate) fn maybe_stored(&self, id: ValueId) -> Option<Tensor> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            return None;
        };
        let Some(WeightRow::Dense(handle)) = self.weights.0.get(*w as usize).copied().flatten()
        else {
            return None;
        };
        // A ternary bank keeps its dtype and logical width: its kernel reads
        // its blocks' bytes off the contraction it walks.
        let stored = match handle.dtype {
            poem_ir::Dtype::U2g16k | poem_ir::Dtype::I3g16k => poem_ir::Dtype::U8,
            poem_ir::Dtype::Ptq1_0 => poem_ir::Dtype::Ptq1_0,
            _ => return None,
        };
        let seated = self.cut(id, handle);
        Some(Tensor::new(seated.ptr, seated.rows, seated.width, stored))
    }

    /// Whether `id` is backed by a single dense (non-quantized, non-tiled,
    /// non-stored, non-ordered, non-FP8-requantized) tensor plane.
    #[cfg(feature = "device")]
    pub(crate) fn is_dense_weight(&self, id: ValueId) -> bool {
        let Some(Def::Weight(w)) = self.values.get(id.0 as usize).map(|d| &d.def) else {
            return true;
        };
        let Some(WeightRow::Dense(_)) = self.weights.0.get(*w as usize).copied().flatten() else {
            return false;
        };
        #[cfg(not(feature = "rocm"))]
        if self.maybe_stored(id).is_some() {
            return false;
        }
        #[cfg(feature = "cuda")]
        if self.fp8_grouped_plane(id).is_some() {
            return false;
        }
        true
    }

    pub(crate) fn planes(&self, id: ValueId) -> (Tensor, Tensor, Option<Tensor>) {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            panic!("value {at} is not a weight, and split-plane banks live in the weight table");
        };
        let row = *w as usize;
        match self.weights.0.get(row).copied().flatten() {
            Some(WeightRow::Planes {
                codes,
                scales,
                biases,
                repacked: _,
                atoms: _,
                lanes: _,
            }) => (codes, scales, biases),
            Some(WeightRow::Dense(_) | WeightRow::Ordered(_)) => {
                panic!(
                    "value {at} is weight {row}, bound as one dense handle, and this op reads \
                 a split-plane bank"
                )
            }
            None => panic!("value {at} is weight {row}, which the shell has not bound"),
        }
    }

    /// Whether weight `id`'s scales were laid into tcgen05 atoms at load.
    #[cfg(feature = "cuda")]
    pub(crate) fn scales_in_atoms(&self, id: ValueId) -> bool {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return false;
        };
        matches!(
            self.weights.0.get(*w as usize).copied().flatten(),
            Some(WeightRow::Planes { atoms: true, .. })
        )
    }

    /// Whether `id` is `linear.group_routes`' over `groups` (route g for
    /// every row's group g).
    #[cfg(feature = "rocm")]
    pub(crate) fn group_routes_of(&self, id: ValueId, groups: u32) -> bool {
        let Def::Op(at) = self.values[id.0 as usize].def else {
            return false;
        };
        matches!(
            self.nodes.get(at as usize).map(|node| &node.op),
            Some(poem_ir::Operation::Linear(poem_ir::Linear::GroupRoutes { groups: g, routes }))
                if *g == groups && *routes == id
        )
    }

    /// Whether the split-plane bank `id` names landed in the matrix core's
    /// lane order.
    #[cfg(feature = "rocm")]
    pub(crate) fn planes_in_lanes(&self, id: ValueId) -> bool {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return false;
        };
        matches!(
            self.weights.0.get(*w as usize).copied().flatten(),
            Some(WeightRow::Planes { lanes: true, .. })
        )
    }

    /// The bank `id` names, if it landed in the matrix core's order.
    #[cfg(feature = "rocm")]
    pub(crate) fn ordered_bank(&self, id: ValueId) -> Option<Tensor> {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return None;
        };
        match self.weights.0.get(*w as usize).copied().flatten() {
            Some(WeightRow::Ordered(handle)) => Some(self.cut(id, handle)),
            _ => None,
        }
    }

    /// The table a packed bank's select reads its experts through, where
    /// the weight cache streams the bank (an entry an expert its codes,
    /// scales and third plane); the contiguous bank's otherwise.
    pub(crate) fn bank_table(&self, id: ValueId) -> ExpertTable {
        let Def::Weight(w) = &self.values[id.0 as usize].def else {
            return ExpertTable::RESIDENT;
        };
        self.fire
            .tables
            .expert_tables
            .iter()
            .find(|(param, _)| *param == *w)
            .map_or(ExpertTable::RESIDENT, |(_, table)| *table)
    }

    /// Where a select stages a host-resident bank's experts, if the load
    /// laid a staging for them.
    pub(crate) fn expert_staging(&self) -> Option<&crate::experts::staging::Staged> {
        self.fire.tables.expert_staging.as_ref()
    }

    pub(crate) fn expert_bank(&self, id: ValueId) -> (Tensor, ExpertTable) {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            panic!("value {at} is not a weight, and a routed bank is a weight row");
        };
        let row = *w as usize;
        match self.weights.0.get(row).copied().flatten() {
            // A bank the weight cache streams reads its experts through the
            // cache's table; any other is the contiguous bank.
            Some(WeightRow::Dense(handle)) => (
                self.cut(id, handle),
                self.fire
                    .tables
                    .expert_tables
                    .iter()
                    .find(|(param, _)| *param == *w)
                    .map_or(ExpertTable::RESIDENT, |(_, table)| *table),
            ),
            Some(WeightRow::Planes { .. }) => panic!(
                "value {at} is weight {row}, a split-plane bank; a dense routed select \
                 does not read one"
            ),
            Some(WeightRow::Ordered(_)) => panic!(
                "value {at} is weight {row}, a bank in the matrix core's order; only \
                 `Run::ordered_bank`'s readers take it"
            ),
            None => panic!("value {at} is weight {row}, which the shell has not bound"),
        }
    }

    pub(crate) fn pool(&self, id: ValueId) -> KvPool {
        match self.cache(id) {
            CachePool::Kv { table, pool } => {
                let window = self.window().span();
                if let Some(gathered) = &self.window().gathered {
                    let seat = gathered.page_tables.get(*table as usize);
                    return KvPool {
                        page_indptr: seat.map_or(pool.page_indptr, |seat| seat.page_indptr),
                        page_indices: seat.map_or(pool.page_indices, |seat| seat.page_indices),
                        last_page_lens: seat
                            .map_or(pool.last_page_lens, |seat| seat.last_page_lens),
                        row_valid: skip(pool.row_valid, 0, window.rows),
                        ..*pool
                    };
                }
                KvPool {
                    page_indptr: skip(pool.page_indptr, window.lane_offset, window.lanes + 1),
                    last_page_lens: skip(pool.last_page_lens, window.lane_offset, window.lanes),
                    row_valid: if self.plane_base() {
                        pool.row_valid
                    } else {
                        skip(pool.row_valid, window.row_offset, window.rows)
                    },
                    ..*pool
                }
            }
            CachePool::Recurrent(_) => panic!(
                "value {} is a recurrent state row, and this op walks a paged kv pool",
                id.0
            ),
        }
    }

    pub(crate) fn pool_absolute(&self, id: ValueId) -> KvPool {
        let pool = self.pool(id);
        if !self.plane_base() {
            return pool;
        }
        match self.cache(id) {
            CachePool::Kv { pool: whole, .. } => KvPool {
                page_indptr: whole.page_indptr,
                last_page_lens: whole.last_page_lens,
                ..pool
            },
            CachePool::Recurrent(_) => pool,
        }
    }

    /// `id`'s pool with the whole fire's page tables, indexed by the fire's own
    /// request ids (`request_of_token`); `None` where the region reads gathered seats.
    pub(crate) fn pool_whole(&self, id: ValueId) -> Option<ByFireLane<KvPool>> {
        if self.window().gathered.is_some() {
            return None;
        }
        let pool = self.pool(id);
        Some(ByFireLane::whole(match self.cache(id) {
            CachePool::Kv { pool: whole, .. } => KvPool {
                page_indptr: whole.page_indptr,
                last_page_lens: whole.last_page_lens,
                ..pool
            },
            CachePool::Recurrent(_) => pool,
        }))
    }

    /// Returns `(kv_table_id, pool)` if `id` is a paged KV cache value, using
    /// fire-wide absolute tables when `plane_base()` is active (moving-window
    /// CUDA Graphs) and window-sliced tables otherwise.
    #[cfg(feature = "device")]
    pub(crate) fn kv_table_and_pool(&self, id: ValueId) -> Option<(u32, KvPool)> {
        let Def::Cache(c) = self.values.get(id.0 as usize)?.def else {
            return None;
        };
        match self.caches.0.get(c as usize)? {
            CachePool::Kv { table, .. } => {
                let pool = if self.absolute_base() {
                    self.pool_absolute(id)
                } else {
                    self.pool(id)
                };
                Some((*table, pool))
            }
            CachePool::Recurrent(_) => None,
        }
    }

    /// Whether value `id` is a dynamic per-request adapter bank (`Def::Bank`).
    pub(crate) fn is_adapter_bank(&self, id: ValueId) -> bool {
        matches!(
            self.values.get(id.0 as usize).map(|v| &v.def),
            Some(Def::Bank(_))
        )
    }

    /// Codes device pointer for a weight or bank value (`WeightRow::Planes` or
    /// `WeightRow::Dense`/`Ordered`), or `0` when absent.
    #[cfg(feature = "device")]
    pub(crate) fn weight_codes_ptr(&self, id: ValueId) -> u64 {
        match self.values.get(id.0 as usize).map(|v| &v.def) {
            Some(Def::Weight(w)) => match self.weights.0.get(*w as usize).copied().flatten() {
                Some(WeightRow::Planes { codes, .. }) => codes.ptr,
                Some(WeightRow::Dense(h) | WeightRow::Ordered(h)) => self.cut(id, h).ptr,
                None => 0,
            },
            Some(Def::Bank(b)) => self.weights.5.get(*b as usize).map_or(0, |t| t.ptr),
            _ => 0,
        }
    }

    /// Codes tensor metadata `(dtype, rows, width)` for a split-plane weight
    /// value (`WeightRow::Planes`), or `None` when not split-plane.
    #[cfg(feature = "device")]
    pub(crate) fn weight_plane_meta(&self, id: ValueId) -> Option<(poem_ir::Dtype, u32, u32)> {
        let Def::Weight(w) = self.values.get(id.0 as usize)?.def else {
            return None;
        };
        match self.weights.0.get(w as usize).copied().flatten() {
            Some(WeightRow::Planes { codes, .. }) => Some((codes.dtype, codes.rows, codes.width)),
            _ => None,
        }
    }

    /// Detailed split-plane flags `(repacked, atoms, lanes, scales_dtype, has_aux1, is_host)`
    /// for a `WeightRow::Planes` weight value.
    #[cfg(feature = "device")]
    pub(crate) fn weight_plane_flags(
        &self,
        id: ValueId,
    ) -> Option<(bool, bool, bool, poem_ir::Dtype, bool, bool)> {
        let Def::Weight(w) = self.values.get(id.0 as usize)?.def else {
            return None;
        };
        match self.weights.0.get(w as usize).copied().flatten() {
            Some(WeightRow::Planes {
                codes,
                scales,
                biases,
                repacked,
                atoms,
                lanes,
            }) => Some((
                repacked,
                atoms,
                lanes,
                scales.dtype,
                biases.is_some(),
                crate::device::alloc::is_host_pointer(codes.ptr),
            )),
            _ => None,
        }
    }

    /// Auxiliary device pointer (`index`: 0 = scales, 1 = biases) for a
    /// quantized weight value, or `0` when absent.
    #[cfg(feature = "device")]
    pub(crate) fn weight_aux_ptr(&self, id: ValueId, index: u8) -> u64 {
        let Some(Def::Weight(w)) = self.values.get(id.0 as usize).map(|v| &v.def) else {
            return 0;
        };
        match self.weights.0.get(*w as usize).and_then(Option::as_ref) {
            Some(WeightRow::Planes { scales, biases, .. }) => match index {
                0 => scales.ptr,
                1 => biases.map_or(0, |b| b.ptr),
                _ => 0,
            },
            #[cfg(feature = "cuda")]
            Some(WeightRow::Dense(_)) if index == 0 => self
                .weights
                .1
                .get(&(*w as usize))
                .map_or(0, |(_, atoms)| atoms.ptr),
            _ => 0,
        }
    }

    #[cfg(feature = "device")]
    pub(crate) fn caches(&self) -> &CacheTable {
        self.caches
    }

    #[cfg(feature = "device")]
    pub(crate) fn fire_kv_len_ptr(&self, table: u32) -> u64 {
        self.fire
            .geometry
            .get(table as usize)
            .and_then(|g| g.kv_len)
            .map_or(0, |t| t.ptr)
    }

    /// The lanes of the window this run stands in.
    pub(crate) fn window_lanes(&self) -> u32 {
        self.qo_indptr_absolute_host().len().saturating_sub(1) as u32
    }

    /// The lanes of the whole fire, whatever region this run stands in: a
    /// region's window holds its own classes' alone, and none where the fire
    /// brings no lane of them.
    #[cfg(feature = "device")]
    pub(crate) fn fire_lanes(&self) -> u32 {
        self.windows.qo_absolute_host().len().saturating_sub(1) as u32
    }

    /// The whole fire's mask tables, `(indptr, origin)`, indexed by its own
    /// lanes: [`Self::mask_indptr`] and [`Self::mask_origin`] are a window's.
    #[cfg(feature = "device")]
    pub(crate) fn fire_masks(&self) -> (Option<Tensor>, Option<Tensor>) {
        (self.fire.tables.mask_indptr, self.fire.tables.mask_origin)
    }

    /// The most lanes this window carries over every launch of what is
    /// configured now: an eager fire its own lanes, a captured body its lane
    /// carve, and a captured body with none every one of `bucket_rows` a lane.
    /// A plan sized to it (a prefill's CTA tile and padded grid) holds every
    /// replay without assuming a lane a row where the carve says fewer.
    pub(crate) fn lane_bound(&self, bucket_rows: u32) -> u32 {
        let span = self.window().span();
        let lanes = match self.standing().held {
            Held::Eager => self.window_lanes(),
            Held::Captured {
                lanes: Some((_, own)),
                ..
            } => own,
            Held::Captured { lanes: None, .. } => bucket_rows,
        };
        lanes.max(span.lanes).max(1)
    }

    #[cfg(feature = "device")]
    pub(crate) fn is_absolute_base(&self) -> bool {
        self.absolute_base()
    }

    #[cfg(feature = "device")]
    pub(crate) fn is_whole_fire(&self) -> bool {
        self.standing().whole
    }

    /// Maximum rows this window can hold across replays of its captured body
    /// (or `live_rows` in eager execution). Moving-window bodies (`plane == true`,
    /// `whole == false`) carry `ctx.pad().bucket == 0`, so their true row ceiling
    /// comes from `Standing::rows(span)` / `standing.pad.bucket`.
    pub(crate) fn window_bucket_rows(&self, live_rows: u32) -> u32 {
        let standing = self.standing();
        let span = self.window().span();
        let ceiling = standing.rows(span).unwrap_or(standing.pad.bucket);
        ceiling.max(self.ctx().pad().bucket).max(live_rows).max(1)
    }

    /// A fire-wide plane's rows cut to this window's, where planes are laid
    /// per window (the score capture's query rows).
    pub(crate) fn windowed(&self, handle: Tensor) -> Tensor {
        if !self.plane_base() {
            return handle;
        }
        let window = self.window().span();
        skip(handle, window.row_offset, window.rows)
    }

    /// Each of this window's clips' lane in the fire, cut as its grids
    /// index lanes, and the lane the recurrent pools' lane tables start at
    /// in this window ([`Self::recurrent`]): clip `l` reads row
    /// `lanes[l] - base` of them.
    pub(crate) fn clip_lanes(&self) -> Option<(Tensor, u32)> {
        let lanes = self.fire.clip_lanes?;
        let base = self.window().span().lane_offset;
        if self.window().gathered.is_some() {
            return Some((lanes, base));
        }
        let span = self.window().on(poem_ir::RowAxis::Voxels);
        Some((skip(lanes, span.lane_offset, span.lanes), base))
    }

    /// `id`'s state rows cut to the window's lanes, for a kernel that counts
    /// its lanes from the window's first under a stage too (the conv
    /// caches' clip lanes, less their base). Every other state op reads
    /// [`Self::recurrent_absolute`], its lane `r + win[3]` under a stage.
    pub(crate) fn recurrent(&self, id: ValueId) -> RecurrentPool {
        RecurrentPool {
            begin_at: Tensor::ABSENT,
            ..self.recurrent_cut(id, false)
        }
    }

    /// `id`'s state with the whole fire's tables under any window, its rows
    /// indexed by the fire's own lanes: a beam group's fold names its lanes
    /// so, and runs before the body with whichever window is first.
    pub(crate) fn recurrent_whole(&self, id: ValueId) -> RecurrentPool {
        match self.cache(id) {
            CachePool::Recurrent(pool) => RecurrentPool {
                begin_at: Tensor::ABSENT,
                ..*pool
            },
            CachePool::Kv { .. } => panic!(
                "value {} is a paged kv pool, and this op folds a recurrent state",
                id.0
            ),
        }
    }

    pub(crate) fn recurrent_absolute(&self, id: ValueId) -> RecurrentPool {
        RecurrentPool {
            begin_at: Tensor::ABSENT,
            ..self.recurrent_cut(id, true)
        }
    }

    #[cfg(feature = "device")]
    pub(crate) fn recurrent_for_aux(&self, id: ValueId, absolute: bool) -> Option<RecurrentPool> {
        let Def::Cache(c) = self.values.get(id.0 as usize)?.def else {
            return None;
        };
        match self.caches.0.get(c as usize)? {
            CachePool::Recurrent(_) => Some(if absolute {
                self.recurrent_absolute(id)
            } else {
                self.recurrent(id)
            }),
            CachePool::Kv { .. } => None,
        }
    }

    pub(crate) fn recurrent_tail_absolute(&self, id: ValueId) -> Option<RecurrentPool> {
        let cut = self.recurrent_cut(id, true);
        if cut.begin_at.is_absent() {
            return None;
        }
        Some(RecurrentPool {
            write_state: false,
            commit_len: Tensor::ABSENT,
            snapshots: crate::kernels_cuda::Snapshots::NONE,
            ..cut
        })
    }

    fn recurrent_cut(&self, id: ValueId, absolute: bool) -> RecurrentPool {
        match self.cache(id) {
            CachePool::Recurrent(pool) => {
                let window = self.window().span();
                assert!(
                    absolute || !self.plane_base() || window.lane_offset == 0,
                    "value {} takes the window-local recurrent lane door under a \
                     plane base at lane offset {}; a body would bake that slice \
                     and replay it at another split (`crate::lane_shifted`)",
                    id.0,
                    window.lane_offset,
                );
                let lanes = |table: Tensor| {
                    if absolute && self.plane_base() {
                        table
                    } else {
                        skip(table, window.lane_offset, window.lanes)
                    }
                };
                RecurrentPool {
                    slot_ids: lanes(pool.slot_ids),
                    write_state_mask: lanes(pool.write_state_mask),
                    commit_len: lanes(pool.commit_len),
                    begin_at: lanes(pool.begin_at),
                    snapshots: crate::kernels_cuda::Snapshots {
                        indptr: lanes(pool.snapshots.indptr),
                        ..pool.snapshots
                    },
                    ..*pool
                }
            }
            CachePool::Kv { .. } => panic!(
                "value {} is a paged kv row, and this op scans a recurrent state pool",
                id.0
            ),
        }
    }

    fn cache(&self, id: ValueId) -> &CachePool {
        let at = id.0 as usize;
        match &self.values[at].def {
            Def::Cache(c) => {
                let row = *c as usize;
                self.caches.0.get(row).unwrap_or_else(|| {
                    panic!(
                        "value {at} is cache row {row}, and the shell binds {} pools",
                        self.caches.0.len()
                    )
                })
            }
            _ => panic!("value {at} is not a cache row; tensors resolve through `Run::tensor`"),
        }
    }

    /// The page table of the fire's that geometry input `kind` reads: the
    /// All axis's (the first), or a write descriptor's row's list's.
    fn table_of(&self, kind: GeomKind) -> usize {
        poem_exec::store::kv::geometry_window(kind)
            .and_then(|window| {
                self.fire
                    .window_tables
                    .iter()
                    .find(|(tokens, _)| *tokens == window)
            })
            .map_or(0, |(_, table)| *table as usize)
    }

    fn geometry(&self, at: usize, table: usize) -> &CacheGeometry {
        self.fire.geometry.get(table).unwrap_or_else(|| {
            panic!(
                "value {at} reads page table {table}, and this fire binds {} page tables",
                self.fire.geometry.len()
            )
        })
    }

    pub(crate) fn planning(
        &self,
        geom: ValueId,
        plan: ValueId,
    ) -> Result<Planning<'_>, crate::kernels_cuda::Error> {
        let at = geom.0 as usize;
        let Def::Input(RuntimeInput::Geometry { kind }) = &self.values[at].def else {
            panic!(
                "value {at} is not declared cache geometry, and a plan op routes to its \
                 page table through its geometry input"
            );
        };
        let table = self.table_of(*kind);
        let seat = self.geometry(at, table);
        let seat = seat.planning.as_ref().unwrap_or_else(|| {
            panic!(
                "page table {table} carries no planning seat; the shell binds the host \
                 geometry twins before a plan op can fire"
            )
        });
        let run = self.place.run.get() as usize;
        let key = run * self.fire.plan_values + plan.0 as usize;
        let schedules = &self.fire.schedules;
        let schedule = schedules
            .binary_search_by_key(&key, |(at, _)| *at)
            .ok()
            .map(|i| schedules[i].1)
            .unwrap_or_else(|| {
                panic!(
                    "plan value {} carries no schedule seat for run {run} of its \
                     window; the shell reads every schedule's reading off the plan op \
                     that defines it and carves one grant per run of the region that \
                     builds it, so a plan op firing without one is a value \
                     `store::kv::probe` never walked",
                    plan.0
                )
            });
        let window = self.window();
        let span = window.span();
        let standing = self.reading_standing(plan);
        let carve = standing.ceiling();
        let carve_lanes = standing.lane_carve();
        let staged = self
            .windows
            .qo_absolute()
            .map_or(0, |bounds| bounds.rows.saturating_sub(1))
            .min((seat.kv_indptr.len() as u32).saturating_sub(1))
            .min(seat.kv_len.len() as u32);
        let ceiling: Option<(u32, u32)> = standing
            .absolute()
            .then_some(carve_lanes)
            .flatten()
            .and_then(|(before, own)| {
                let covered = staged.checked_sub(before)?;
                Some((before, own.min(covered)))
            })
            .filter(|(before, lanes)| {
                *lanes >= span.lanes && before + lanes >= span.lane_offset + span.lanes
            });
        let use_decode = self.plan_as_decode(plan, schedule.shape, schedule.window);
        let rows_ceiling: Option<u32> = (!use_decode)
            .then_some(carve)
            .flatten()
            .map(|(_, own)| own.min(standing.pad.bucket))
            .filter(|rows| *rows >= span.rows);
        let (kv_indptr, kv_len) = match window
            .gathered
            .as_ref()
            .and_then(|g| g.page_tables.get(table))
        {
            Some(gathered) => (
                gathered.page_indptr_host.as_slice(),
                gathered.kv_len_host.as_slice(),
            ),
            None => window_tables(
                &seat.kv_indptr,
                &seat.kv_len,
                span.lane_offset as usize,
                ceiling.map_or(span.lanes, |(_, lanes)| lanes) as usize,
            )?,
        };
        let shape = Shape {
            num_requests: ceiling.map_or(span.lanes, |(_, lanes)| lanes),
            lane_offset: match ceiling {
                Some((_, lanes)) => staged.saturating_sub(lanes),
                None if standing.plane() => span.lane_offset,
                None => 0,
            },
            ..schedule.shape
        };
        let live = Live {
            requests: span.lanes,
            lane_offset: if standing.plane() {
                span.lane_offset
            } else {
                0
            },
            row_offset: if standing.plane() { span.row_offset } else { 0 },
            rows: span.rows,
        };
        assert!(
            shape.num_requests >= live.requests,
            "a carve is never narrower than the fire"
        );
        assert!(
            shape.lane_offset >= live.lane_offset,
            "a carve starts at or before the fire"
        );
        assert!(shape.lane_offset + shape.num_requests >= live.lane_offset + live.requests);
        let rows = rows_ceiling.unwrap_or(span.rows);
        assert!(
            rows >= live.rows,
            "a row carve is never narrower than the fire"
        );
        Ok(Planning {
            kv_indptr,
            kv_len,
            shape,
            live,
            rows,
            window: schedule.window,
            workspace: schedule.workspace,
        })
    }

    pub(crate) fn declared(&self, id: ValueId) -> StructKind {
        match &self.values[id.0 as usize].ty {
            Ty::Struct(kind) => *kind,
            Ty::Tensor { .. } => panic!(
                "value {} declares a tensor, and a plan op defines a struct",
                id.0
            ),
        }
    }

    pub(crate) fn slabs(&self, pages: ValueId) -> PoolSlabs {
        let at = pages.0 as usize;
        let Some(Def::Cache(row)) = self.values.get(at).map(|v| &v.def) else {
            panic!("value {at} is not a cache row; the pooled state is keyed by one")
        };
        self.fire
            .tables
            .pool_state
            .iter()
            .find(|(held, _)| held == row)
            .map(|(_, slabs)| *slabs)
            .unwrap_or_else(|| {
                panic!(
                    "this fire binds no compressor slabs for cache row {row}, which \
                     `attention.pool_gather` reads beside the pool"
                )
            })
    }

    pub(crate) fn schedule_shape(&self) -> u64 {
        use core::fmt::Write;
        use std::hash::{DefaultHasher, Hasher};

        struct Sink(DefaultHasher);
        impl Write for Sink {
            fn write_str(&mut self, text: &str) -> core::fmt::Result {
                self.0.write(text.as_bytes());
                Ok(())
            }
        }

        let mut sink = Sink(DefaultHasher::new());
        for (at, admit, slot) in &self.structs {
            if *admit == Admit::Island {
                continue;
            }
            let _ = write!(sink, "{at}:");
            let _ = match slot {
                // Where the mask tables lie, a decode's as a prefill's: a
                // copied window's are its own (`window::GatheredMask`).
                StructSlot::Decode(p) => write!(
                    sink,
                    "d{:?}{:?}{:?}{:?}{:?}",
                    p.info,
                    p.workspace,
                    p.shape,
                    p.window,
                    (
                        p.mask_indptr.map(|table| table.ptr),
                        p.mask_origin.map(|table| table.ptr)
                    )
                ),
                StructSlot::Prefill(p) => write!(
                    sink,
                    "p{:?}{:?}{:?}{:?}{}{}{}{:?}",
                    p.info,
                    p.workspace,
                    p.shape,
                    p.window,
                    p.total_tokens,
                    p.causal,
                    p.graph_capturable,
                    // Where the mask tables lie, not how many lanes this fire
                    // staged in them: a body reads each fire's entries.
                    (
                        p.mask_indptr.map(|table| table.ptr),
                        p.mask_origin.map(|table| table.ptr)
                    )
                ),
                StructSlot::Mla(p) => write!(
                    sink,
                    "m{:?}{:?}{}{}",
                    p.info, p.workspace, p.num_heads, p.causal
                ),
                StructSlot::DevicePlanned(use_decode) => write!(sink, "dp{use_decode}"),
            };
        }
        sink.0.finish()
    }

    /// Whether the fire can be recorded: not where a select stages a
    /// host-resident bank's experts, which reads the fire's routes back to
    /// the host (`experts::staging`), nor where a prefill plan was planned
    /// for no graph.
    pub(crate) fn capturable(&self) -> bool {
        self.fire.tables.expert_staging.is_none()
            && self.structs.iter().all(|(_, _, slot)| match slot {
                StructSlot::Prefill(plan) => plan.graph_capturable,
                _ => true,
            })
    }

    pub(crate) fn uncapturable_why(&self) -> Vec<String> {
        self.fire
            .tables
            .expert_staging
            .as_ref()
            .map(|_| {
                "a select stages a host-resident bank's experts by its routes, read back as \
                 the fire walks"
                    .to_string()
            })
            .into_iter()
            .chain(
                self.structs
                    .iter()
                    .any(|(_, _, slot)| matches!(slot, StructSlot::Prefill(plan) if !plan.graph_capturable))
                    .then(|| "a prefill schedule was planned for no graph".to_string()),
            )
            .collect()
    }

    pub(crate) fn put(&mut self, id: ValueId, built: StructSlot) {
        let at = self.struct_at(id);
        let admit = self
            .ceilings
            .admit(self.place.region.get())
            .unwrap_or(Admit::Captured);
        match self.structs.binary_search_by_key(&at, |(key, ..)| *key) {
            Ok(i) => self.structs[i] = (at, admit, built),
            Err(i) => self.structs.insert(i, (at, admit, built)),
        }
    }

    pub(crate) fn slot(&self, id: ValueId) -> &StructSlot {
        let at = self.struct_at(id);
        self.structs
            .binary_search_by_key(&at, |(key, ..)| *key)
            .ok()
            .map(|i| &self.structs[i].2)
            .unwrap_or_else(|| {
                panic!(
                    "value {} holds no plan payload for run {} of its window; its plan \
                 op has not fired, and the prepare phase runs first",
                    id.0,
                    self.place.run.get(),
                )
            })
    }

    pub(crate) fn is_decode_plan(&self, id: ValueId) -> bool {
        matches!(
            self.slot(id),
            StructSlot::Decode(_) | StructSlot::DevicePlanned(true)
        )
    }

    /// Whether unified `Attn::Plan` should build a `DecodePlan` vs. a
    /// `PrefillPlan` for this window, subsuming the retired `grouped_decode.rs`
    /// wide-GQA rewrite in-place at dispatch time.
    pub(crate) fn plan_as_decode(&self, plan: ValueId, shape: Shape, window: Option<u32>) -> bool {
        use poem_ir::{Attn, Operation};
        let mut any_reader = false;
        let mut all_readout_rows = true;
        let mut has_lse = false;
        let mut plain_for_grouped = true;
        for node in self.nodes {
            match &node.op {
                Operation::Attn(Attn::ScoreCapture { plan: p, .. }) if *p == plan => {
                    return false;
                }
                Operation::Attn(Attn::Paged {
                    q,
                    plan: p,
                    causal,
                    floor,
                    selection,
                    bias,
                    lse,
                    ..
                }) if *p == plan => {
                    if !*causal || floor.is_some() {
                        return false;
                    }
                    any_reader = true;
                    all_readout_rows &= self.attends_a_row_a_lane(*q);
                    if selection.is_some() || bias.is_some() {
                        plain_for_grouped = false;
                    }
                    if lse.is_some() {
                        has_lse = true;
                    }
                }
                _ => {}
            }
        }
        if !(self.is_step_window() || (any_reader && all_readout_rows)) {
            return false;
        }
        // Wide-GQA grouped prefill gate (replaces retired `grouped_decode.rs`).
        // On ROCm, `paged_decode_mfma` supports `group <= 16`; wider groups
        // (e.g. DeepSeek V4 `hd=512, group=64`) exceed the 64 KiB LDS limit of
        // the vector `paged_decode` fallback and must route through MFMA
        // `paged_prefill` / `paged_prefill_wide` just like `main`.
        #[cfg(feature = "rocm")]
        {
            let _ = window;
            if plain_for_grouped && shape.num_kv_heads > 0 {
                let group = shape.num_q_heads / shape.num_kv_heads;
                let vector_lds_bytes =
                    (u64::from(group) * u64::from(shape.head_dim) * 2 + u64::from(group) * 2) * 4;
                if group > 16 && (!has_lse || vector_lds_bytes > 65_536) {
                    return false;
                }
            }
        }
        #[cfg(not(feature = "rocm"))]
        if plain_for_grouped && shape.num_kv_heads > 0 {
            let group = shape.num_q_heads / shape.num_kv_heads;
            let tuning = self.ctx().tuning();
            let from = tuning.decode_grouped_prefill_from();
            let unstamped = !crate::kernels_cuda::attn::fa2::DECODE_GROUPS.contains(&group);
            let wide = (from > 0 && group >= from) || unstamped;
            if wide {
                // `fa2::decode` cannot execute an unstamped GQA group at all,
                // so unstamped groups must fall back to prefill even with LSE.
                let lse_ok = !has_lse
                    || unstamped
                    || (tuning.decode_grouped_prefill_lse()
                        && (window.is_none() || tuning.decode_grouped_prefill_window()));
                let left = window.map_or(-1, |w| i32::try_from(w).unwrap_or(i32::MAX) - 1);
                let clustered = !has_lse
                    && crate::kernels_cuda::attn::decode_gqa::Gate::of(tuning).ranks(
                        shape.head_dim,
                        group,
                        1,
                        shape.num_kv_heads,
                        left,
                        u32::MAX,
                    ) > 0;
                if lse_ok && !clustered {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn is_device_planned(&self, id: ValueId) -> bool {
        matches!(self.slot(id), StructSlot::DevicePlanned(_))
    }

    pub(crate) fn decode_plan(&self, id: ValueId) -> &DecodePlan {
        match self.slot(id) {
            StructSlot::Decode(plan) => plan,
            _ => panic!(
                "value {} holds another plan kind, and this op consumes a decode plan",
                id.0
            ),
        }
    }

    pub(crate) fn prefill_plan(&self, id: ValueId) -> &PrefillPlan {
        match self.slot(id) {
            StructSlot::Prefill(plan) => plan,
            _ => panic!(
                "value {} holds another plan kind, and this op consumes an fa2 prefill plan",
                id.0
            ),
        }
    }

    pub(crate) fn mla_plan(&self, id: ValueId) -> &MlaPlan {
        match self.slot(id) {
            StructSlot::Mla(plan) => plan,
            _ => panic!(
                "value {} holds another plan kind, and this op consumes an mla plan",
                id.0
            ),
        }
    }
}

fn skip(handle: Tensor, skip: u32, keep: u32) -> Tensor {
    if skip == 0 && keep >= handle.rows {
        return handle;
    }
    let stride = u64::from(handle.width)
        * poem_compiler::arena::elem_bytes(handle.dtype).unwrap_or_else(|| {
            panic!(
                "a {:?} table has no element size and so no row to step by",
                handle.dtype
            )
        });
    Tensor::new(
        handle.ptr + u64::from(skip) * stride,
        keep.min(handle.rows.saturating_sub(skip)),
        handle.width,
        handle.dtype,
    )
}

/// The window's own lanes `first..first + lanes` of the fire's kv tables, or
/// the fire fails by name: the whole table from lane 0 in their place plans
/// each lane on another's pages.
fn window_tables<'a>(
    kv_indptr: &'a [i32],
    kv_len: &'a [i32],
    first: usize,
    lanes: usize,
) -> Result<(&'a [i32], &'a [i32]), crate::kernels_cuda::Error> {
    let short = |table: &str, len: usize, want: usize| crate::kernels_cuda::Error::Backend {
        op: "run::planning",
        detail: format!(
            "the window's lanes {first}..{} need {table} entries through {want}, \
             and the fire's table holds {len}",
            first + lanes,
        ),
    };
    Ok((
        kv_indptr
            .get(first..=first + lanes)
            .ok_or_else(|| short("kv_indptr", kv_indptr.len(), first + lanes + 1))?,
        kv_len
            .get(first..first + lanes)
            .ok_or_else(|| short("kv_len", kv_len.len(), first + lanes))?,
    ))
}

/// The values laid over the rows read out though declared over tokens
/// ([`poem_ir::readout_rowed`]), paired with a seated `Dim::Readouts` probe
/// value whose row count drives `Run::cut`.
pub(crate) fn readout_rowed(
    trace: &poem_ir::Trace,
    arena: &poem_compiler::ArenaMap,
) -> (Vec<bool>, Option<ValueId>) {
    let probe = trace.values.iter().enumerate().find_map(|(at, decl)| {
        let vid = ValueId(at as u32);
        (matches!(decl.def, Def::Op(_)) && arena.readout_ceiling_of(vid).is_some()).then_some(vid)
    });
    (poem_ir::readout_rowed(trace), probe)
}

/// Slices a `Dim::Readouts` buffer over a windowed lane range `[lane_offset .. lane_offset + lanes]`
/// using `readout_indptr`, returning `(row_skip, row_count)`.
pub(crate) fn readout_span(
    indptr: &[u32],
    lane_offset: u32,
    lanes: u32,
    fallback_rows: u32,
) -> (u32, u32) {
    if indptr.len() < 2 {
        return (0, fallback_rows);
    }
    let start = indptr.get(lane_offset as usize).copied().unwrap_or(0);
    let end = indptr
        .get((lane_offset + lanes) as usize)
        .copied()
        .unwrap_or(fallback_rows);
    (start, end.saturating_sub(start))
}

#[cfg(test)]
mod tests {
    /// A window's lanes the fire's kv tables do not hold fail by name; the
    /// whole table from lane 0 is never planned in their place.
    #[test]
    fn a_window_past_the_fires_kv_tables_is_refused_not_planned_on_lane_0() {
        let indptr = [0, 4, 9, 12];
        let len = [4, 5, 3];
        let (ip, kl) = super::window_tables(&indptr, &len, 1, 2).unwrap();
        assert_eq!((ip, kl), (&indptr[1..4], &len[1..3]));
        for (first, lanes) in [(2, 2), (3, 1), (0, 4)] {
            let why = super::window_tables(&indptr, &len, first, lanes)
                .unwrap_err()
                .to_string();
            assert!(why.contains("the fire's table holds"), "{why}");
        }
    }

    #[test]
    fn readout_span_slices_heterogeneous_readout_windows() {
        // 3 lanes requesting [2, 1, 4] readout rows -> indptr = [0, 2, 3, 7].
        let indptr = [0u32, 2, 3, 7];
        assert_eq!(super::readout_span(&indptr, 0, 1, 7), (0, 2));
        assert_eq!(super::readout_span(&indptr, 1, 1, 7), (2, 1));
        assert_eq!(super::readout_span(&indptr, 1, 2, 7), (2, 5));
        assert_eq!(super::readout_span(&indptr, 2, 1, 7), (3, 4));
    }
}

thread_local! {
    /// A walked fire that carries media fences its stream at each region
    /// boundary: the region last fenced, or `None` while no media fire walks.
    static MEDIA_FENCE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Opens (`true`) or closes (`false`) region fencing for the fire this
/// thread walks next. A media fire's tower runs eagerly beside the text
/// layers' kernels; a fence where its regions meet keeps a text kernel from
/// starting on memory the tower's launches still hold.
pub(crate) fn media_fencing(on: bool) {
    MEDIA_FENCE.with(|f| f.set(if on { Some(u32::MAX) } else { None }));
}

fn media_fence(ctx: &Ctx, region: u32) {
    MEDIA_FENCE.with(|f| {
        if let Some(last) = f.get()
            && last != region
        {
            if last != u32::MAX {
                let _ = crate::device::ctx::sync(ctx.stream());
            }
            f.set(Some(region));
        }
    });
}
