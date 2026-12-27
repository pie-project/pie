use crate::kernels_slang::attn::mla::MlaPlan;
use crate::kernels_slang::attn::sdpa::Tables;
use crate::kernels_slang::linear::moe::select::RoutedScratch;
use crate::kernels_slang::{Bank, Ctx, KvPool, RaggedTensor, Tensor};
use poem_exec::fire::At;
use poem_ir::{Def, Dim, Dtype, GeomKind, Node, RuntimeInput, StructKind, Ty, ValueDecl, ValueId};

use crate::backend::GpuApi;
use crate::dispatch::copy::CopyPlan;
use crate::handles::Handles;
use crate::scratch::FireScratch;
use crate::window::{Window, Windows};

use crate::store::RecurrentPool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightRow {
    Dense(Tensor),

    Planes(Bank),
}

/// The weight rows by param, and beside them each bank whose planes outgrow
/// one binding cut by its rows: each piece's first row and bank, the pieces
/// in order (none where the bank binds whole).
#[derive(Clone, Debug, Default)]
pub struct WeightTable(
    pub Vec<Option<WeightRow>>,
    pub Vec<Vec<(u32, Bank)>>,
    pub Vec<Option<Tensor>>,
);

/// A fire's carve: each value's rectangle, and its capturing lanes.
#[derive(Clone, Debug, Default, Hash)]
pub struct SlotTable(pub Vec<Option<Tensor>>, pub Scored);

/// A fire's capturing lanes (`poem_ir::Dim::Capturing`), compacted: each
/// takes a key row in lane order, and those whose program reads pages a
/// page row too, in lane order among themselves. The fire's other lanes
/// take none.
#[derive(Clone, Debug, Default, Hash, PartialEq, Eq)]
pub struct Scored {
    /// For each capturing lane in lane order: the fire lane, and its page
    /// row where it reads pages.
    capturing: Vec<(u32, Option<u32>)>,
    /// For each lane of the fire, its key row where it captures.
    rows: Vec<Option<u32>>,
    pages: u32,
}

impl Scored {
    /// The fire's lanes in order, each as `(captures, reads pages)`.
    #[must_use]
    pub fn of(lanes: impl IntoIterator<Item = (bool, bool)>) -> Scored {
        let mut scored = Scored::default();
        for (lane, (captures, pages)) in lanes.into_iter().enumerate() {
            if !captures {
                scored.rows.push(None);
                continue;
            }
            let row = u32::try_from(scored.capturing.len()).unwrap_or(u32::MAX);
            let page = pages.then(|| {
                scored.pages += 1;
                scored.pages - 1
            });
            scored.rows.push(Some(row));
            scored
                .capturing
                .push((u32::try_from(lane).unwrap_or(u32::MAX), page));
        }
        if scored.capturing.is_empty() {
            return Scored::default();
        }
        scored
    }

    /// The key rows: the fire's capturing lanes.
    #[must_use]
    pub fn rows(&self) -> u32 {
        u32::try_from(self.capturing.len()).unwrap_or(u32::MAX)
    }

    /// The page rows: the capturing lanes whose program reads pages.
    #[must_use]
    pub fn page_rows(&self) -> u32 {
        self.pages
    }

    /// The key row lane `lane` writes, where it captures.
    #[must_use]
    pub fn row(&self, lane: u32) -> Option<u32> {
        self.rows.get(lane as usize).copied().flatten()
    }

    /// The page row lane `lane` writes, where it captures and reads pages.
    #[must_use]
    pub fn page_row(&self, lane: u32) -> Option<u32> {
        let row = self.row(lane)?;
        self.capturing.get(row as usize)?.1
    }

    /// The capture table a fire stages for its kernels
    /// (`crate::kernels_slang::attn::score::TABLE_INTS` a capturing lane): each
    /// capturing lane's fire lane, its first and end query row by `indptr`
    /// (the fire's), and the base of its key row and of its page row (or
    /// -1), in f32s from the start of the rows the fire binds: `keys` and
    /// `pages` f32s a row, its row among them.
    #[must_use]
    pub fn table(&self, indptr: &[i32], keys: u32, pages: u32) -> Vec<i32> {
        let at = |lane: u32| indptr.get(lane as usize).copied().unwrap_or(0);
        let int = |n: u64| i32::try_from(n).unwrap_or(i32::MAX);
        self.capturing
            .iter()
            .enumerate()
            .flat_map(|(row, &(lane, page))| {
                [
                    int(u64::from(lane)),
                    at(lane),
                    at(lane + 1),
                    int(row as u64 * u64::from(keys)),
                    page.map_or(-1, |page| int(u64::from(page) * u64::from(pages))),
                ]
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Hash)]
pub enum CachePool {
    Kv(KvPool),

    Recurrent(RecurrentPool),
}

#[derive(Clone, Debug, Default, Hash)]
pub struct CacheTable(
    pub Vec<CachePool>,
    /// Each compressor's state, by the kv row its gather keys by.
    pub Vec<(u32, crate::kernels_slang::attn::pool::PoolState)>,
);

#[derive(Clone, Copy, Debug, Default, Hash)]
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

    /// The fire's mask plane, whole: no window cuts it.
    pub mask: Tensor,

    /// Two words a row: its boundary (`mask::NONE` stating no mask) and its
    /// offset in the plane; a window cuts them by its rows.
    pub mask_words: Tensor,

    /// Two i32 a row: the keys `[first, end)` its lane holds; a window cuts
    /// them by its rows.
    pub spans: Tensor,

    /// Each row's last key (`RuntimeInput::PictureEnds`), an i32 a row; a
    /// window cuts them by its rows.
    pub lasts: Tensor,
}

#[derive(Clone, Copy, Debug)]
pub enum StructSlot {
    Decode(Tables),

    Prefill(Tables),

    Mla(MlaPlan),
}

#[derive(Clone, Debug)]
pub struct FireBindings {
    pub tokens: Tensor,

    /// Each row's cache row: attention's causal bound.
    pub positions: Tensor,

    /// Each row's stated position: the rotation `RuntimeInput::Positions`
    /// reads.
    pub rotations: Tensor,

    pub readout_rows: Tensor,

    /// Where each lane's rows read out start, in the fire's lane order, and
    /// their end: `lanes + 1` entries.
    pub readout_indptr: Vec<u32>,

    /// The rows a value over the readouts is laid at in this fire.
    pub readouts: u32,

    pub adapter_routes: Option<Tensor>,
    /// Each token row's image mark, staged where the model reads them.
    pub image_marks: Option<Tensor>,

    pub patches: Option<Tensor>,

    pub patch_segments: Option<Tensor>,

    pub patch_routes: Option<Tensor>,

    pub patch_positions: Option<Tensor>,

    pub patch_grids: Option<Tensor>,

    pub patch_places: Option<Tensor>,

    pub run_segments: Option<Tensor>,

    pub mrope_positions: Option<Tensor>,

    pub geometry: Vec<CacheGeometry>,

    /// The page table each window's write descriptors read, by the window
    /// a geometry input states (CONTRACT-BC 21); any other reads table 0.
    pub window_tables: Vec<(u32, usize)>,

    /// The fold's job table of the fire's windowed rows and the most jobs
    /// its grid takes (`crate::kernels_slang::attn::ring::fold`), where the load
    /// has them.
    pub ring_jobs: Option<(Tensor, u32)>,

    pub tables: FireTables,

    pub rs: Option<std::sync::Arc<crate::rs::Seat>>,

    /// Where the prompt scans land the state as of rows inside a lane, when
    /// a lane of the fire snapshots (CONTRACT-BC 16).
    pub rs_snaps: Option<Tensor>,

    /// The fire arm whose row-table stage the host laid this fire's token
    /// rows in ([`crate::store::rows::RowCaches::prestage`]), where it did.
    pub row_ring: Option<usize>,

    /// The fire's token ids as the host wrote them, where no lane's token
    /// is fed on the device and no ring stage holds them: a gather of them
    /// reads its ids from here.
    pub tokens_host: Option<std::sync::Arc<[i32]>>,

    pub group_of_lane: Option<Tensor>,
    pub packings: Vec<(poem_exec::fire::PackingKey, crate::inputs::PackingHandles)>,
    pub group_masks: Vec<crate::inputs::GroupMaskHandles>,
    pub inputs: Vec<(u32, Tensor)>,
    pub voxels: Option<crate::inputs::VoxelHandles>,
    /// The fire's capture table, where a lane of it captures scores.
    pub capture: Option<Tensor>,
}

/// A step submitted a layer at a time: the layer whose work the frame holds
/// unsubmitted, the step it is (for the per-layer line), and when the last
/// layer's submission returned.
struct Split {
    step: Option<engine::StepDone>,
    since: crate::Instant,
    /// Compute slices a submission takes, and slices finished since the last.
    each: u32,
    begun: u32,
}

/// The most workgroups one axis launches on every device this backend runs
/// (WebGPU's `max_compute_workgroups_per_dimension`, Vulkan's least).
pub(crate) const GROUPS_AN_AXIS: u32 = 65_535;

/// The rows of one run of a row-wise op ([`Run::in_runs`]): under
/// [`GROUPS_AN_AXIS`], and whole multiples of 256 bytes at any even width, so
/// a run starts where a binding may.
const ROWS_A_RUN: u32 = 65_408;

pub struct Run<'c, B: GpuApi> {
    pub ctx: &'c Ctx<'c>,

    handles: &'c Handles<B>,

    values: &'c [ValueDecl],

    /// Per value: a selection's packing table, or made of them alone
    /// ([`poem_ir::packing_rowed`]); a window leaves these whole.
    packing_rowed: &'c [bool],

    /// Per value: declared over tokens, its rows those read out
    /// ([`poem_ir::readout_rowed`]).
    readout_rowed: &'c [bool],

    /// Per region and row axis: whether a fire starts the region's rows past
    /// the fire's first ([`crate::Shell::walk_binds`]); none outside a
    /// load's bind walk.
    late: &'c [[bool; poem_ir::RowAxis::COUNT]],

    nodes: &'c [Node],

    weights: &'c WeightTable,

    rows: Option<&'c crate::experts::Gathered<B>>,

    host: Option<&'c crate::experts::HostTier<B>>,

    /// The weight cache's row tables and routed experts, their host copies
    /// by param, the pool their slots lie in, the ids a fire's gathers read
    /// back, and the layer whose routed experts were staged last.
    row_caches: Option<&'c crate::store::rows::RowCaches<B>>,
    expert_caches: Option<&'c crate::store::experts::ExpertCaches<B>>,
    cached_planes: std::collections::BTreeMap<usize, &'c crate::experts::HostPlane>,
    cache_pool: Option<crate::kernels_slang::Segments>,
    row_ids: std::cell::RefCell<Option<(u32, Vec<i32>)>>,
    staged_layer: std::cell::RefCell<crate::store::experts::Staged<B>>,

    /// The walk's expert stages land the experts their routes name: a walk
    /// whose fire runs. A walk that runs nothing (an arm walk's, a fill
    /// walk's) cuts its segments alone, its stages repeated where it replays.
    stages: bool,

    arena: &'c SlotTable,

    caches: &'c CacheTable,

    structs: Vec<Option<StructSlot>>,

    values_wide: usize,

    fire: FireBindings,

    windows: &'c Windows,

    place: &'c At,

    copy: CopyPlan,

    /// The run of a row-wise op's voxel rows in hand, its first and its
    /// count ([`Run::in_runs`]): every voxel value is cut to it.
    voxel_run: std::cell::Cell<Option<(u32, u32)>>,

    scratch: FireScratch<'c, B>,

    hashes: &'c crate::weights::NgramHashes<B>,

    tuning: &'c B::Tuning,

    /// The layer whose work the frame holds unsubmitted, when the step is
    /// submitted a layer at a time.
    split: Option<Split>,

    /// The kernels the walk picked, by class (a dense matmul at its rows,
    /// attention, its tile or its walk), each once: what a step's line says
    /// it ran ([`Run::take_picks`]).
    picks: std::cell::RefCell<std::collections::BTreeSet<String>>,

    /// The highest kernels-slang tier the adapter runs, where the backend's
    /// tactics read it.
    tier: crate::kernels_slang::Tier,

    /// The dense matmul's tactic at each rung.
    dense: &'c crate::dense::Dense,

    /// Host-bridged `comm` execution mode for cross-process TCP PP / UDS+SHM TP.
    #[cfg(not(target_arch = "wasm32"))]
    host_comm: HostCommMode<'c>,
}

/// How host-bridged `comm` collectives execute during a walk.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, Default)]
pub enum HostCommMode<'c> {
    /// No host-bridged `comm` configured (unsupported ops return `Unsupported`).
    #[default]
    Disabled,
    /// Configured, but this walk is a load-time bind/arm walk (no-op, zero I/O).
    DryNoOp,
    /// Live serving fire: flush recording, read/write device buffers, and transfer.
    Live(&'c comm::HostBridge),
}

impl<'c, B: GpuApi> Run<'c, B> {
    pub fn tuning(&self) -> &'c B::Tuning {
        self.tuning
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &'c Ctx<'c>,
        handles: &'c Handles<B>,
        values: &'c [ValueDecl],
        nodes: &'c [Node],
        weights: &'c WeightTable,
        arena: &'c SlotTable,
        caches: &'c CacheTable,
        fire: FireBindings,
        windows: &'c Windows,
        place: &'c At,
        scratch: FireScratch<'c, B>,
        hashes: &'c crate::weights::NgramHashes<B>,
        tuning: &'c B::Tuning,
        tier: crate::kernels_slang::Tier,
        dense: &'c crate::dense::Dense,
        rows: Option<&'c crate::experts::Gathered<B>>,
        host: Option<&'c crate::experts::HostTier<B>>,
    ) -> Self {
        Self {
            ctx,
            handles,
            values,
            voxel_run: std::cell::Cell::new(None),
            packing_rowed: &[],
            readout_rowed: &[],
            late: &[],
            nodes,
            weights,
            rows,
            host,
            row_caches: None,
            expert_caches: None,
            cached_planes: std::collections::BTreeMap::new(),
            cache_pool: None,
            row_ids: std::cell::RefCell::new(None),
            staged_layer: std::cell::RefCell::new(crate::store::experts::Staged::default()),
            stages: true,
            arena,
            caches,
            structs: vec![None; values.len() * windows.max_runs() as usize],
            values_wide: values.len(),
            fire,
            windows,
            place,
            copy: CopyPlan::default(),
            scratch,
            hashes,
            tuning,
            split: None,
            picks: std::cell::RefCell::new(std::collections::BTreeSet::new()),
            tier,
            dense,
            #[cfg(not(target_arch = "wasm32"))]
            host_comm: HostCommMode::Disabled,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn with_host_comm(mut self, mode: HostCommMode<'c>) -> Self {
        self.host_comm = mode;
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub(crate) fn host_comm(&self) -> HostCommMode<'c> {
        self.host_comm
    }

    pub fn tier(&self) -> crate::kernels_slang::Tier {
        self.tier
    }

    /// The dense matmul's tactic at each rung.
    pub fn dense(&self) -> &'c crate::dense::Dense {
        self.dense
    }

    /// Submits the frame after every `each` compute slice anchors
    /// (`crate::submit::pack_layers`).
    pub fn flush_between_layers(&mut self, step: Option<engine::StepDone>, each: u32) {
        self.split = Some(Split {
            step,
            since: crate::Instant::now(),
            each: each.max(1),
            begun: 0,
        });
    }

    /// After `node` runs: submits what the frame holds once `each` compute
    /// slice anchors have run. A failed submit faults the frame, which its
    /// commit reports.
    pub fn split_at(&mut self, node: &Node) {
        let Some(split) = self.split.as_mut() else {
            return;
        };
        if matches!(
            node.op,
            poem_ir::Operation::Conv(poem_ir::Conv::Conv3d { .. })
        ) {
            if let Err(fault) = B::flush_recording() {
                tracing::warn!(%fault, "submitting a convolution of a split step");
            }
            return;
        }
        if !crate::submit::is_slice_anchor(&node.op) {
            return;
        }
        split.begun += 1;
        if split.begun % split.each == 0 {
            let at = crate::Instant::now();
            let flushed = B::submit_recording();
            let done = crate::Instant::now();
            tracing::debug!(
                target: "backend_gpu::api",
                frame = split.step.map(|s| s.frame.0),
                step = split.step.map(|s| s.step),
                slice = split.begun,
                wall_ms = done.duration_since(split.since).as_secs_f64() * 1e3,
                submit_ms = done.duration_since(at).as_secs_f64() * 1e3,
                "submit bound: a slice's submission landed"
            );
            split.since = done;
            if let Err(fault) = flushed {
                tracing::warn!(%fault, "submitting a slice of a split step");
            }
        }
    }

    pub fn window(&self) -> &'c Window {
        self.windows
            .at(self.place.region.get(), self.place.run.get())
    }

    fn struct_at(&self, id: ValueId) -> usize {
        self.place.run.get() as usize * self.values_wide + id.0 as usize
    }

    pub fn qo_indptr(&self) -> Tensor {
        self.window().indptr
    }

    /// The window's query CSR as the scans bind it: the fire's packed
    /// windows table whole (one view whatever window a fire cuts), the
    /// window's boundaries from their int in it.
    pub fn csr(&self) -> crate::kernels_slang::ssm::Csr {
        let window = self.window();
        crate::kernels_slang::ssm::Csr {
            table: self.windows.table(),
            at: window.indptr_at,
            lanes: u32::try_from(window.indptr_host.len().saturating_sub(1)).unwrap_or(u32::MAX),
        }
    }

    pub fn qo_indptr_host(&self) -> &'c [i32] {
        &self.window().indptr_host
    }

    /// Whether every lane in the active window carries exactly 1 token
    /// (single-token decode step regime vs. multi-token / ragged chunked regime).
    pub(crate) fn is_step_window(&self) -> bool {
        let window = self.window();
        if window.indptr_host.len() >= 2 {
            window.indptr_host.windows(2).all(|w| w[1] - w[0] == 1)
        } else {
            window.span.rows == window.span.lanes
        }
    }

    pub fn cut_rows(&self, handle: Tensor) -> Tensor {
        if let Some(gathered) = &self.window().gathered {
            if handle.buf == self.fire.positions.buf {
                return gathered.positions;
            }
            if handle.buf == self.fire.rotations.buf {
                return gathered.rotations;
            }
            if handle.buf == self.fire.tables.request_of_token.buf {
                return gathered.request_of_token;
            }
            if handle.buf == self.fire.tables.mask_words.buf {
                return gathered.mask_words;
            }
            if handle.buf == self.fire.tables.spans.buf {
                return gathered.spans;
            }
            if handle.buf == self.fire.tables.lasts.buf {
                return gathered.lasts;
            }
        }
        let span = self.window().span;
        let cut = self.slice(handle, span.row_offset, span.rows);
        self.late_on(poem_ir::RowAxis::Tokens, cut)
    }

    /// A row-shaped value as attention binds it: in a window of the fire's
    /// own rows, the fire's whole value, the window's rows from
    /// [`Self::row0`] on (so its views are the ones the load bound, whatever
    /// window a fire cuts); in a gathered window, its compacted column.
    pub fn attended(&self, id: ValueId) -> Tensor {
        if self.window().gathered.is_some() {
            self.tensor(id)
        } else {
            self.uncut(id)
        }
    }

    /// A fire table as attention binds it, as [`Self::attended`]: whole, or
    /// a gathered window's own.
    pub fn attended_rows(&self, handle: Tensor) -> Tensor {
        if self.window().gathered.is_some() {
            self.cut_rows(handle)
        } else {
            handle
        }
    }

    /// The row of what [`Self::attended`] binds the window's first row is.
    pub fn row0(&self) -> u32 {
        if self.window().gathered.is_some() {
            0
        } else {
            self.window().span.row_offset
        }
    }

    /// The window's rows of what [`Self::attended`] binds, from
    /// [`Self::row0`].
    pub fn row_span(&self) -> crate::kernels_slang::ssm::RowSpan {
        crate::kernels_slang::ssm::RowSpan {
            row0: self.row0(),
            rows: self.window_rows(),
        }
    }

    /// The window's rows.
    pub fn window_rows(&self) -> u32 {
        match &self.window().gathered {
            Some(gathered) => gathered.positions.rows,
            None => self.window().span.rows,
        }
    }

    pub fn at_region(&self) -> u32 {
        self.place.region.get()
    }

    pub fn run_index(&self) -> u32 {
        self.place.run.get()
    }

    pub fn nodes(&self) -> &'c [Node] {
        self.nodes
    }

    pub fn rs_seat(&self) -> Option<std::sync::Arc<crate::rs::Seat>> {
        self.fire.rs.clone()
    }

    /// The snapshot table this window's scans read, when a lane of the fire
    /// snapshots: its requests from the window's first lane.
    pub fn rs_snapshots(&self) -> Option<crate::kernels_slang::ssm::Snapshots> {
        self.fire
            .rs_snaps
            .map(|table| crate::kernels_slang::ssm::Snapshots {
                table,
                lane0: self.window().span.lane_offset,
            })
    }

    pub fn handles(&self) -> &'c Handles<B> {
        self.handles
    }

    pub fn values(&self) -> &'c [ValueDecl] {
        self.values
    }

    pub fn uncut(&self, id: ValueId) -> Tensor {
        self.whole(id)
    }

    pub fn group_mask(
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

    pub fn address(&self, handle: u32) -> Option<(u64, u64)> {
        let row = self.handles.get(handle)?;
        Some((row.slab_id(), row.offset()))
    }

    pub(crate) fn set_copy(&mut self, plan: CopyPlan) {
        self.copy = plan;
    }

    pub(crate) fn staged_copy(&self) -> &CopyPlan {
        &self.copy
    }

    pub fn copy_room(&self, offset: u64, bytes: u64) -> Option<u32> {
        Some(
            self.scratch
                .copy(self.handles, offset, bytes)?
                .unwrap_or_else(|fault| {
                    panic!("the copy rectangle this load reserved does not mint: {fault}")
                }),
        )
    }

    pub fn bindings(&self) -> &FireBindings {
        &self.fire
    }

    fn slice(&self, handle: Tensor, skip: u32, keep: u32) -> Tensor {
        if skip == 0 && keep >= handle.rows {
            return handle;
        }
        let stride = u64::from(handle.width)
            * poem_compiler::arena::elem_bytes(handle.dtype).unwrap_or_else(|| {
                panic!(
                    "a {:?} rectangle has no element size and so no row to step by",
                    handle.dtype
                )
            });
        let rows = keep.min(handle.rows.saturating_sub(skip));
        let cut = self
            .handles
            .window(
                handle.buf,
                u64::from(skip) * stride,
                u64::from(rows) * stride,
            )
            .unwrap_or_else(|fault| {
                panic!(
                    "the window's cut of handle {} at row {skip} for {rows} rows does \
                     not land: {fault}",
                    handle.buf
                )
            });
        Tensor::new(cut, rows, handle.width, handle.dtype)
    }

    /// Value `id` cut to the window's rows ([`Self::late_on`]).
    fn cut(&self, id: ValueId, handle: Tensor) -> Tensor {
        let cut = self.cut_here(id, handle);
        match self.axis_of(id) {
            Some(axis) => self.late_on(axis, cut),
            None => cut,
        }
    }

    /// `cut`, the window's rows on `axis`: in a load's bind walk one that some
    /// fire starts past its first row says so ([`Handles::late`]), its
    /// kernel's form for that built whatever lane this fire has ahead.
    fn late_on(&self, axis: poem_ir::RowAxis, cut: Tensor) -> Tensor {
        let region = self.place.region.get() as usize;
        let late = (self.late.get(region)).is_some_and(|late| late[axis as usize]);
        if late && self.window().gathered.is_none() {
            Tensor::new(self.handles.late(cut.buf), cut.rows, cut.width, cut.dtype)
        } else {
            cut
        }
    }

    /// The row axis a window cuts value `id` on; `None` where it binds it
    /// whole.
    fn axis_of(&self, id: ValueId) -> Option<poem_ir::RowAxis> {
        use poem_ir::RowAxis::{Patches, Tokens, Voxels};
        let at = id.0 as usize;
        let decl = &self.values[at];
        let Ty::Tensor { shape, .. } = &decl.ty else {
            return None;
        };
        if matches!(decl.def, Def::Input(RuntimeInput::Mask))
            || self.packing_rowed.get(at).copied().unwrap_or(false)
        {
            return None;
        }
        match shape.first()? {
            Dim::Tokens
            | Dim::TokensTimes(_)
            | Dim::Lanes
            | Dim::LanesPlus(_)
            | Dim::Readouts
            | Dim::Ragged { .. } => Some(Tokens),
            Dim::Patches | Dim::Images | Dim::ImagesPlus(_) => Some(Patches),
            Dim::Voxels | Dim::VoxelsScaled(..) | Dim::Clips | Dim::ClipsPlus(_) => Some(Voxels),
            Dim::Capturing | Dim::ContextTimes(_) | Dim::ContextPages | Dim::Const(_) => None,
        }
    }

    fn cut_here(&self, id: ValueId, handle: Tensor) -> Tensor {
        let at = id.0 as usize;

        // The mask plane is whole in every window: its rows' entries say
        // where their columns lie.
        if matches!(self.values[at].def, Def::Input(RuntimeInput::Mask)) {
            return handle;
        }
        if self.window().gathered.is_some() {
            return self.compacted(id, handle);
        }
        // A selection's packing tables are indexed by group, or by the
        // selection's own lanes in packing order, never by the fire's lanes:
        // a window's lane offset slices neither them nor what is made of
        // them alone (a group's bounds scaled to a coarser grid).
        if self.packing_rowed.get(at).copied().unwrap_or(false) {
            return handle;
        }
        match self.span_of(id) {
            Some((skip, keep)) => self.slice(handle, skip, keep),
            None => handle,
        }
    }

    /// The rows of value `id` a window of the fire's own rows cuts, its
    /// first and its count; `None` where it binds the value whole (no row
    /// dimension, the capture's rows).
    fn span_of(&self, id: ValueId) -> Option<(u32, u32)> {
        let at = id.0 as usize;
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return None;
        };
        let seated = self.window();
        let window = seated.span;
        let tokens = seated.tokens;

        let patch = seated.patch;
        if self.readout_rowed.get(at).copied().unwrap_or(false) {
            let (first, rows) = self.readouts_of(window.lane_offset, window.lanes);
            let each = match shape.first() {
                Some(Dim::TokensTimes(k)) => *k,
                _ => 1,
            };
            return Some((first * each, rows * each));
        }
        Some(match shape.first() {
            Some(Dim::Tokens) => (tokens.row_offset, tokens.rows),
            Some(Dim::TokensTimes(k)) => (tokens.row_offset * k, tokens.rows * k),
            Some(Dim::Lanes) => (window.lane_offset, window.lanes),
            Some(Dim::LanesPlus(k)) => (window.lane_offset, window.lanes + k),
            Some(Dim::Readouts) => self.readouts_of(window.lane_offset, window.lanes),
            // A capture's rows are the fire's capturing lanes, whatever the
            // window: its kernels walk them through the capture table.
            Some(Dim::Capturing | Dim::ContextTimes(_) | Dim::ContextPages) => return None,
            Some(Dim::Const(_)) | None => return None,
            Some(Dim::Patches) => (patch.row_offset, patch.rows),
            Some(Dim::Images) => (patch.lane_offset, patch.lanes),
            Some(Dim::ImagesPlus(k)) => (patch.lane_offset, patch.lanes + k),
            Some(Dim::Voxels) => self.run_of((seated.voxel.row_offset, seated.voxel.rows)),
            Some(&Dim::VoxelsScaled(n, d)) => self.run_of(poem_ir::value::scaled_span(
                n,
                d,
                seated.voxel.row_offset,
                seated.voxel.rows,
            )),
            Some(Dim::Clips) => (seated.voxel.lane_offset, seated.voxel.lanes),
            Some(Dim::ClipsPlus(k)) => (seated.voxel.lane_offset, seated.voxel.lanes + k),
            Some(&Dim::Ragged { num, den, .. }) => {
                poem_ir::value::scaled_span(num, den, window.row_offset, window.rows)
            }
        })
    }

    /// The rows read out of the `lanes` lanes from lane `first` on, their
    /// first and their count; every one where the lanes are the fire's.
    fn readouts_of(&self, first: u32, lanes: u32) -> (u32, u32) {
        let bounds = &self.fire.readout_indptr;
        let at = |lane: u32| bounds.get(lane as usize).or(bounds.last()).copied();
        if first == 0 && lanes as usize + 1 >= bounds.len() {
            return (0, self.fire.readouts);
        }
        let (from, to) = (at(first).unwrap_or(0), at(first + lanes).unwrap_or(0));
        (from, to - from)
    }

    /// `(first, rows)` of a voxel value cut to the run in hand.
    fn run_of(&self, (first, rows): (u32, u32)) -> (u32, u32) {
        self.voxel_run.get().map_or((first, rows), |(skip, keep)| {
            (first + skip, keep.min(rows.saturating_sub(skip)))
        })
    }

    /// Fires a row-wise op over `ins` and `outs` in runs of its rows where
    /// they are voxel rows past the workgroups one axis launches
    /// ([`ROWS_A_RUN`]), else whole: `fire` says whether it took the op, and
    /// takes every run or none. A naming walk makes the runs of the most rows
    /// the load lays.
    pub(crate) fn in_runs<E>(
        &mut self,
        ins: &[Option<ValueId>],
        outs: &[Option<ValueId>],
        mut fire: impl FnMut(&mut Self) -> std::result::Result<bool, E>,
        torn: impl FnOnce() -> E,
    ) -> std::result::Result<bool, E> {
        let Some((rows, most)) = self.voxel_rows(ins, outs) else {
            return fire(self);
        };
        if self.ctx.naming().is_some() {
            for _ in 1..most.div_ceil(ROWS_A_RUN) {
                fire(self)?;
            }
            return fire(self);
        }
        // A run past the first binds each value from a row past its first,
        // which some device's kernels have a form of their own for.
        if self.ctx.binds_only() && most > GROUPS_AN_AXIS && rows > 2 {
            self.voxel_run.set(Some((2, (rows - 2).min(ROWS_A_RUN))));
            let took = fire(self);
            self.voxel_run.set(None);
            took?;
        }
        if rows <= GROUPS_AN_AXIS {
            return fire(self);
        }
        for first in (0..rows).step_by(ROWS_A_RUN as usize) {
            self.voxel_run.set(Some((first, ROWS_A_RUN)));
            let took = fire(self);
            self.voxel_run.set(None);
            if !took? {
                return if first == 0 { Ok(false) } else { Err(torn()) };
            }
        }
        Ok(true)
    }

    /// [`Self::in_runs`] of one row-wise `op`.
    pub(crate) fn op_in_runs(
        &mut self,
        op: &impl poem_ir::Operands,
        mut fire: impl FnMut(&mut Self) -> std::result::Result<(), crate::kernels_slang::Error>,
    ) -> std::result::Result<(), poem_exec::KernelError> {
        let (mut ins, mut outs) = (Vec::new(), Vec::new());
        op.inputs(&mut ins);
        op.outputs(&mut outs);
        let some = |ids: Vec<ValueId>| ids.into_iter().map(Some).collect::<Vec<_>>();
        self.in_runs(
            &some(ins),
            &some(outs),
            |run| fire(run).map(|()| true),
            || crate::kernels_slang::Error::Unsupported { op: op.name() },
        )
        .map(|_| ())
        .map_err(crate::error::kernel)
    }

    /// The voxel rows every operand of an op holds, and the most their carve
    /// lays; `None` where one has rows of another axis or another count.
    fn voxel_rows(&self, ins: &[Option<ValueId>], outs: &[Option<ValueId>]) -> Option<(u32, u32)> {
        let mut held: Option<(u32, u32)> = None;
        for &id in ins.iter().chain(outs).flatten() {
            let decl = self.values.get(id.0 as usize)?;
            if matches!(decl.def, Def::Weight(_) | Def::Bank(_)) {
                continue;
            }
            let Ty::Tensor { shape, .. } = &decl.ty else {
                return None;
            };
            match shape.first() {
                Some(Dim::Voxels | Dim::VoxelsScaled(..)) => {
                    let (_, rows) = self.span_of(id)?;
                    let most = self.scratch.capacity(id).max(rows);
                    if held.is_some_and(|(before, _)| before != rows) {
                        return None;
                    }
                    held = Some((rows, held.map_or(most, |(_, before)| before.max(most))));
                }
                Some(Dim::Const(_)) | None => {}
                Some(_) => return None,
            }
        }
        held
    }

    /// Value `id` as a kernel that adds a first row to its rows binds it
    /// (that row the fire's data, not its commands'): whole, the row of it
    /// the window's first is, and the rows of it the window holds (what a
    /// cut of it holds). A value no window cuts (the mask, a
    /// weight) is whole from row 0; in a gathered window, its compacted
    /// column, from row 0.
    pub fn rowed(&self, id: ValueId) -> (Tensor, u32, u32) {
        let uncut = matches!(
            self.values[id.0 as usize].def,
            Def::Input(RuntimeInput::Mask)
                | Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::Indices,
                    ..
                })
        );
        if self.window().gathered.is_some() {
            let cut = self.tensor(id);
            return (cut, 0, cut.rows);
        }
        let whole = self.whole(id);
        match self.span_of(id) {
            Some((skip, keep)) if !uncut => {
                (whole, skip, keep.min(whole.rows.saturating_sub(skip)))
            }
            _ => (whole, 0, whole.rows),
        }
    }

    /// Row-shaped values as a kernel that adds one first row to each of
    /// their rows binds them ([`Self::rowed`]), and the window's rows of
    /// them from it ([`crate::kernels_slang::ssm::RowSpan`]), the first's. Where
    /// their first rows part, each is cut as [`Self::tensor`] cuts it and
    /// the span starts at 0.
    pub fn windowed<const N: usize>(
        &self,
        ids: [ValueId; N],
    ) -> ([Tensor; N], crate::kernels_slang::ssm::RowSpan) {
        let bound = ids.map(|id| self.rowed(id));
        let (row0, rows) = bound
            .first()
            .map_or((0, 0), |&(_, row0, rows)| (row0, rows));
        if bound.iter().all(|&(_, at, _)| at == row0) {
            return (
                bound.map(|(t, _, _)| t),
                crate::kernels_slang::ssm::RowSpan { row0, rows },
            );
        }
        let cut = ids.map(|id| self.tensor(id));
        let rows = cut.first().map_or(0, |t| t.rows);
        (cut, crate::kernels_slang::ssm::RowSpan { row0: 0, rows })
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
            Some(Dim::Tokens) => {
                assert_eq!(
                    self.copy.region,
                    self.place.region.get(),
                    "value {at} is being resolved inside a copied region whose gather \
                     has not run; `poem_exec::fire::walk` brackets a copied region's \
                     nodes and this is what says the bracket was lost",
                );
                let Some(key) = self.address(handle.buf) else {
                    panic!(
                        "value {at} is row-shaped and its handle {} resolves to no \
                         binding; every operand of a copied region was minted by this \
                         same fire",
                        handle.buf
                    )
                };
                self.copy.tight(key).unwrap_or_else(|| {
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

    pub fn tensor(&self, id: ValueId) -> Tensor {
        self.cut(id, self.whole(id))
    }

    /// Value `id`, cut as `cut` ([`Self::tensor`]), as a kernel that reads
    /// or lands bf16 values by halves binds it: the cut, and the halves of another
    /// window before the cut's first value in the word the binding starts
    /// at. A bf16 cut that starts mid-word (a one-wide value's rows past an
    /// odd row) is bound from the word below, one half of another window
    /// first, where a binding of words names no window inside a word
    /// (backend-vulkan and backend-wgpu refuse it); any other cut is bound
    /// as it stands, none before it.
    pub fn halves(&self, id: ValueId, cut: Tensor) -> (Tensor, u32) {
        if cut.dtype != Dtype::Bf16 || self.window().gathered.is_some() {
            return (cut, 0);
        }
        let whole = self.whole(id);
        let at = |handle: u32| self.handles.get(handle).map(|binding| binding.offset());
        let (Some(at), Some(from)) = (at(cut.buf), at(whole.buf)) else {
            return (cut, 0);
        };
        if at % 4 != 2 || at < from + 2 {
            return (cut, 0);
        }
        let bytes = u64::from(cut.rows) * u64::from(cut.width) * 2;
        match self.handles.window(whole.buf, at - 2 - from, bytes + 2) {
            Ok(word) => (Tensor::new(word, cut.rows, cut.width, cut.dtype), 1),
            Err(_) => (cut, 0),
        }
    }

    /// [`Self::tensor`] as a kernel that moves 16-bit values by halves binds
    /// it ([`Self::halves`]).
    pub fn led(&self, id: ValueId) -> crate::kernels_slang::gather::rows::Led {
        self.halves(id, self.tensor(id)).into()
    }

    /// `dst = src` ahead of an arm that then updates `dst` in place. A `dst` the
    /// planner seated over `src` already holds it, and copying a view onto itself
    /// binds it twice writable, which WebGPU refuses.
    pub fn copy_into(&self, src: Tensor, dst: Tensor) -> Result<(), crate::kernels_slang::Error> {
        if src.dtype == dst.dtype && self.handles.same_place(src.buf, dst.buf) {
            return Ok(());
        }
        crate::kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
    }

    /// The row `segments` counts `rows`' row 0 at: a fire's table (the
    /// patch rows' segments or runs, a selection's lane or group bounds)
    /// counts the fire's rows, so the window's first row of `rows`; an op's,
    /// its own rows from 0. A runtime input holding no row bounds is
    /// refused, and so is a gathered window, whose rows its compacted copy no
    /// longer stands at.
    pub fn segments_base(&self, segments: ValueId, rows: ValueId) -> Result<u32, String> {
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
        if !fire_rows {
            return Err(format!("the fire's {input:?} holds no row bounds"));
        }
        if self.window().gathered.is_some() {
            return Err(
                "a gathered window's rows stand where the fire's bounds do not count".into(),
            );
        }
        Ok(self.span_of(rows).map_or(0, |(first, _)| first))
    }

    /// The row `grid` addresses `rows`' row 0 at: the fire's grids hold fire-wide rows, so the
    /// window's first row; a grid an op derived counts from the window's first clip, so 0.
    pub fn grid_base(&self, grid: ValueId, rows: ValueId) -> u32 {
        let seated = self.window();
        if seated.gathered.is_some()
            || !matches!(
                self.values[grid.0 as usize].def,
                Def::Input(RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
            )
        {
            return 0;
        }
        let Ty::Tensor { shape, .. } = &self.values[rows.0 as usize].ty else {
            return 0;
        };
        match shape.first() {
            Some(Dim::Tokens) => seated.tokens.row_offset,
            Some(Dim::Voxels) => seated.voxel.row_offset,
            _ => 0,
        }
    }

    fn whole(&self, id: ValueId) -> Tensor {
        let at = id.0 as usize;
        match &self.values[at].def {
            Def::Input(RuntimeInput::Tokens) => self.fire.tokens,
            Def::Input(RuntimeInput::ReadoutRows) => self.fire.readout_rows,
            Def::Input(RuntimeInput::Positions) => self.fire.rotations,
            Def::Input(RuntimeInput::PictureEnds) => self.fire.tables.lasts,

            Def::Input(RuntimeInput::Mask) => self.fire.tables.mask,

            Def::Input(RuntimeInput::AdapterRoutes) => {
                self.fire.adapter_routes.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's adapter ids, which no lane of it \
                         carried"
                    )
                })
            }

            Def::Input(RuntimeInput::Patches) => self.fire.patches.unwrap_or_else(|| {
                panic!("value {at} reads this fire's patch rows, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::PatchSegments) => {
                self.fire.patch_segments.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's image boundaries, which no lane of \
                         it submitted"
                    )
                })
            }
            Def::Input(RuntimeInput::ImageMarks) => self.fire.image_marks.unwrap_or_else(|| {
                panic!("value {at} reads this fire's image marks, which were not staged")
            }),
            Def::Input(RuntimeInput::PatchRoutes) => self.fire.patch_routes.unwrap_or_else(|| {
                panic!(
                    "value {at} reads where this fire's tower rows land, which no lane \
                     of it submitted"
                )
            }),
            Def::Input(RuntimeInput::PatchPositions) => {
                self.fire.patch_positions.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's patch grid positions, which no lane \
                         of it submitted"
                    )
                })
            }
            Def::Input(RuntimeInput::ImageGrids) => self.fire.patch_grids.unwrap_or_else(|| {
                panic!("value {at} reads this fire's image grids, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::PatchPlaces) => self.fire.patch_places.unwrap_or_else(|| {
                panic!("value {at} reads this fire's patch places, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::RunSegments) => self.fire.run_segments.unwrap_or_else(|| {
                panic!("value {at} reads this fire's run segments, which no lane of it submitted")
            }),
            Def::Input(RuntimeInput::MropePositions) => {
                self.fire.mrope_positions.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads the fire's (t, h, w) token positions, and this \
                         load reserved no triple — the plan declares no multimodal rotation"
                    )
                })
            }
            Def::Input(RuntimeInput::RowPermutation { select }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))
                    .permutation
            }
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupOfLane,
                ..
            }) => self.fire.group_of_lane.unwrap_or_else(|| {
                panic!("value {at} reads the group-of-lane table, which this load carved none of")
            }),
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select },
                ..
            }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))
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
                self.packing(at, key).group_indptr
            }
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::LaneIndptr { select },
                ..
            }) => {
                self.packing(at, poem_exec::fire::PackingKey::of(*select))
                    .lane_indptr
            }
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::RequestOfToken,
                ..
            }) if self.fire.geometry.is_empty() => self.fire.tables.request_of_token,
            Def::Input(RuntimeInput::Grid) => self.voxel_seat(at).grid,
            // Each voxel input its own rectangle, at its own rows, width and
            // element.
            Def::Input(RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Voxel,
                width,
                dtype,
            }) => {
                let rows = (self.voxel_seat(at).payloads.iter())
                    .find(|(fed, _)| fed == id)
                    .map(|(_, rows)| *rows)
                    .unwrap_or_else(|| {
                        panic!("value {at} reads voxel input {id}, which this fire seats none of")
                    });
                Tensor {
                    width: *width,
                    dtype: *dtype,
                    ..rows
                }
            }
            Def::Input(RuntimeInput::Guest { id, .. }) => self.guest(at, *id),
            Def::Input(RuntimeInput::TokenGrid { .. }) => {
                self.voxel_seat(at).token_grid.unwrap_or_else(|| {
                    panic!("value {at} reads the token side of the patchify pair, which this load carved none of")
                })
            }
            Def::Input(RuntimeInput::Geometry { kind }) => {
                // The All axis's table, or a write descriptor's row's list's.
                let table = self.table_of(*kind);
                let seat = self.fire.geometry.get(table).unwrap_or_else(|| {
                    panic!(
                        "value {at} reads page table {table}, and this fire binds {}",
                        self.fire.geometry.len()
                    )
                });
                let bound = match kind {
                    GeomKind::Indptr => seat.indptr,
                    GeomKind::Indices => seat.indices,
                    GeomKind::SeqLens => seat.seq_lens,
                    GeomKind::LastPageLen => seat.last_page_len,
                    GeomKind::KvLen => seat.kv_len,
                    GeomKind::RowValid => seat.row_valid,
                    GeomKind::RequestOfToken => seat.request_of_token,
                    GeomKind::WritePage { .. } => seat.write_page,
                    GeomKind::WriteOffset { .. } => seat.write_offset,
                    GeomKind::GroupOfLane
                    | GeomKind::GroupIndptr { .. }
                    | GeomKind::GroupIndptrAt { .. }
                    | GeomKind::LaneIndptr { .. } => None,
                };
                bound.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads {kind:?} of the page table, which this \
                         fire left unbound"
                    )
                })
            }
            Def::Weight(w) => {
                let row = *w as usize;
                match self.weights.0.get(row).copied().flatten() {
                    Some(WeightRow::Dense(handle)) => handle,
                    Some(WeightRow::Planes(_)) => panic!(
                        "value {at} is weight {row}, a split-plane bank; it resolves \
                         through `Run::planes`, never as one dense handle"
                    ),
                    None => panic!("value {at} is weight {row}, which the shell has not bound"),
                }
            }
            Def::Bank(b) => {
                let idx = *b as usize;
                self.weights.2.get(idx).copied().flatten().unwrap_or_else(|| {
                    panic!("value {at} is adapter bank {idx}, which the shell has not bound")
                })
            }

            Def::Op(_) | Def::Merge(_) => {
                self.arena.0.get(at).copied().flatten().unwrap_or_else(|| {
                    let made = match self.values[at].def {
                        Def::Op(node) => poem_ir::operands::Operands::name(&self.nodes[node as usize].op),
                        _ => "a merge",
                    };
                    panic!("value {at}, {made}'s, has no arena slot, which the compiler should have cut")
                })
            }
            Def::Cache(_) => panic!(
                "value {at} is a cache row; it resolves to a pool through `Run::pool`, \
                 never to a tensor"
            ),
        }
    }

    pub(crate) fn is_adapter_bank(&self, id: ValueId) -> bool {
        matches!(
            self.values.get(id.0 as usize).map(|v| &v.def),
            Some(Def::Bank(_))
        )
    }

    pub fn spatial_moments(&self, clips: u32, groups: u32) -> Option<(Tensor, Tensor)> {
        Some(
            self.scratch
                .spatial_moments(self.handles, clips, groups)?
                .unwrap_or_else(|fault| {
                    panic!("the moment planes this load reserved do not mint: {fault}")
                }),
        )
    }

    pub fn channel_weights(&self, rows: u32, dim: u32) -> Option<Tensor> {
        Some(
            self.scratch
                .channel_weights(self.handles, rows, dim)?
                .unwrap_or_else(|fault| {
                    panic!("the channel weights this load reserved do not mint: {fault}")
                }),
        )
    }

    pub fn blend_run(&self, rows: u32, width: u32) -> Option<Tensor> {
        Some(
            self.scratch
                .blend_run(self.handles, rows, width)?
                .unwrap_or_else(|fault| {
                    panic!("the blend's room this load reserved does not mint: {fault}")
                }),
        )
    }

    pub fn distances(&self, rows: u32, width: u32) -> Option<Tensor> {
        Some(
            self.scratch
                .distances(self.handles, rows, width)?
                .unwrap_or_else(|fault| {
                    panic!("the distances this load reserved do not mint: {fault}")
                }),
        )
    }

    /// The fire's voxel handles: a fire with no clip carries them where its
    /// token rows read the token grid (one clip of no rows), and one whose
    /// lane reads a clip's own grid or rows is refused before it is staged
    /// (`serve::voxels`), so a value of the voxel axis always finds them.
    fn voxel_seat(&self, at: usize) -> &crate::inputs::VoxelHandles {
        self.fire.voxels.as_ref().unwrap_or_else(|| {
            panic!("value {at} reads the voxel axis, and no lane of this fire submitted a clip")
        })
    }

    fn guest(&self, at: usize, id: u32) -> Tensor {
        self.fire
            .inputs
            .iter()
            .find(|(seat, _)| *seat == id)
            .map(|(_, tensor)| *tensor)
            .unwrap_or_else(|| {
                panic!("value {at} reads guest input {id}, which this load carved no rectangle for")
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

    fn packing(
        &self,
        at: usize,
        key: poem_exec::fire::PackingKey,
    ) -> crate::inputs::PackingHandles {
        self.fire
            .packings
            .iter()
            .find(|(held, _)| *held == key)
            .map(|(_, packing)| *packing)
            .unwrap_or_else(|| {
                panic!("value {at} reads a packing of {key:?}, which this fire staged none of")
            })
    }

    pub fn ragged(&self, id: ValueId) -> RaggedTensor {
        RaggedTensor {
            data: self.tensor(id),
            indptr: self.qo_indptr(),
        }
    }

    pub fn planes(&self, id: ValueId) -> Bank {
        self.banked(id).unwrap_or_else(|| {
            panic!(
                "value {} is bound as one dense handle, and this op reads a split-plane \
                 bank",
                id.0
            )
        })
    }

    pub fn maybe_stored(&self, id: ValueId) -> Option<Tensor> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            return None;
        };
        let Some(WeightRow::Dense(handle)) = self.weights.0.get(*w as usize).copied().flatten()
        else {
            return None;
        };
        if !matches!(handle.dtype, Dtype::U2g16k | Dtype::I3g16k) {
            return None;
        }
        let seated = self.cut(id, handle);
        Some(Tensor::new(
            seated.buf,
            seated.rows,
            seated.width,
            Dtype::U8,
        ))
    }

    pub fn banked(&self, id: ValueId) -> Option<Bank> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            panic!("value {at} is not a weight, and split-plane banks live in the weight table");
        };
        let row = *w as usize;
        match self.weights.0.get(row).copied().flatten() {
            Some(WeightRow::Planes(bank)) => Some(Bank { ..bank }),
            Some(WeightRow::Dense(_)) => None,
            None => panic!("value {at} is weight {row}, which the shell has not bound"),
        }
    }

    /// Weight value `id`'s bank cut by its rows where a plane of it
    /// outgrows one binding: each piece's first row and bank, in order;
    /// empty where the bank binds whole.
    pub fn bank_pieces(&self, id: ValueId) -> &'c [(u32, Bank)] {
        match &self.values[id.0 as usize].def {
            Def::Weight(w) => self.weights.1.get(*w as usize).map_or(&[], Vec::as_slice),
            _ => &[],
        }
    }

    /// Weight value `id`'s split-plane bank as the load bound it: the
    /// scheme a tabled kernel reads it at.
    pub fn scheme(&self, id: ValueId) -> Bank {
        let at = id.0 as usize;
        match &self.values[at].def {
            Def::Weight(w) => match self.weights.0.get(*w as usize).copied().flatten() {
                Some(WeightRow::Planes(bank)) => bank,
                _ => {
                    panic!("value {at} is not a split-plane bank, and a quantized select reads one")
                }
            },
            _ => {
                panic!("value {at} is not a weight, and split-plane banks live in the weight table")
            }
        }
    }

    /// The packing tables of the trace, and what is made of them alone
    /// ([`poem_ir::packing_rowed`]).
    #[must_use]
    pub fn with_packing_rowed(mut self, rowed: &'c [bool]) -> Self {
        self.packing_rowed = rowed;
        self
    }

    /// The regions a fire starts past its first rows, by row axis: what a
    /// load's bind walk builds each window for.
    #[must_use]
    pub(crate) fn with_late(mut self, late: &'c [[bool; poem_ir::RowAxis::COUNT]]) -> Self {
        self.late = late;
        self
    }

    /// The values declared over tokens whose rows are those read out
    /// ([`poem_ir::readout_rowed`]).
    #[must_use]
    pub fn with_readout_rowed(mut self, rowed: &'c [bool]) -> Self {
        self.readout_rowed = rowed;
        self
    }

    /// This run's expert stages landing their experts (`stages`) or only
    /// cutting their segments, for a walk that runs nothing.
    #[must_use]
    pub fn with_stages(mut self, stages: bool) -> Self {
        self.stages = stages;
        self
    }

    /// This run with the weight cache's row tables and routed experts:
    /// `planes` their host copies by param, `pool` the pool their slots
    /// lie in.
    #[must_use]
    pub fn with_cache(
        mut self,
        rows: &'c crate::store::rows::RowCaches<B>,
        experts: &'c crate::store::experts::ExpertCaches<B>,
        planes: std::collections::BTreeMap<usize, &'c crate::experts::HostPlane>,
        pool: crate::kernels_slang::Segments,
    ) -> Self {
        if !rows.is_empty() {
            self.row_caches = Some(rows);
        }
        if !experts.is_empty() {
            self.expert_caches = Some(experts);
        }
        if !rows.is_empty() || !experts.is_empty() {
            self.cached_planes = planes;
            self.cache_pool = Some(pool);
        }
        self
    }

    /// The planes a routed op reading weight values `bank` and `bias` reads,
    /// where the weight cache streams them.
    fn expert_planes(
        &self,
        bank: Option<ValueId>,
        bias: Option<ValueId>,
    ) -> Option<[Option<usize>; 4]> {
        let param = |v: Option<ValueId>| {
            v.and_then(|v| match &self.values[v.0 as usize].def {
                Def::Weight(w) => Some(*w as usize),
                _ => None,
            })
        };
        self.expert_caches?.planes_of(param(bank), param(bias))
    }

    /// The passes a routed op reading weight values `bank` and `bias` runs
    /// in for a fire of `pairs` routes: more than one where the stage of
    /// its layer does not seat every expert they may name.
    #[must_use]
    pub fn expert_passes(&self, bank: Option<ValueId>, bias: Option<ValueId>, pairs: u32) -> u32 {
        match (self.expert_caches, self.expert_planes(bank, bias)) {
            (Some(experts), Some(planes)) => experts.passes(planes, pairs),
            _ => 1,
        }
    }

    /// The expert table a routed op reading weight values `bank` and
    /// `bias` through `routes` reads, where the weight cache streams them
    /// (`op` names it in a fault), and the routes it runs over: pass `pass`
    /// of [`Run::expert_passes`] for a fire of `pairs` routes.
    pub fn expert_table(
        &self,
        op: &'static str,
        bank: Option<ValueId>,
        bias: Option<ValueId>,
        routes: Tensor,
        (pairs, pass): (u32, u32),
    ) -> Result<
        Option<(
            crate::kernels_slang::linear::moe::select::ExpertTable,
            Tensor,
        )>,
        crate::kernels_slang::Error,
    > {
        let (Some(experts), Some(pool), Some(host)) =
            (self.expert_caches, self.cache_pool, self.host)
        else {
            return Ok(None);
        };
        let Some(planes) = self.expert_planes(bank, bias) else {
            return Ok(None);
        };
        experts
            .table(
                self.handles,
                host,
                &self.cached_planes,
                planes,
                routes,
                (self.place.region.get(), self.place.run.get()),
                &self.staged_layer,
                pool,
                self.stages,
                (pairs, pass),
            )
            .map_err(|why| crate::kernels_slang::Error::Backend {
                op,
                detail: why.to_string(),
            })
    }

    /// The host steps of the expert stages this walk made, in order: one
    /// for each segment a kept frame's flushes cut.
    /// The walk picked `what` (a kernel by class).
    pub fn pick(&self, what: impl FnOnce() -> String) {
        if self.ctx.naming().is_none() {
            self.picks.borrow_mut().insert(what());
        }
    }

    /// The kernels the walk picked so far, by class, each once.
    pub fn take_picks(&self) -> Vec<String> {
        std::mem::take(&mut *self.picks.borrow_mut())
            .into_iter()
            .collect()
    }

    pub fn take_cuts(&self) -> Vec<crate::store::experts::Cut<B>> {
        std::mem::take(&mut self.staged_layer.borrow_mut().cuts)
    }

    /// Weight value `table`'s row table where the weight cache streams it,
    /// for a gather of `ids`.
    pub fn row_table(
        &self,
        table: ValueId,
        ids_value: ValueId,
    ) -> Result<Option<crate::kernels_slang::gather::embed::RowTable>, crate::kernels_slang::Error>
    {
        let ids = self.tensor(ids_value);
        // The fire's own token ids, this window's rows of them: the host
        // staged their misses in the arm's stage before the fire, which the
        // gather reads from the window's first row.
        let ring = match &self.values[ids_value.0 as usize].def {
            Def::Input(RuntimeInput::Tokens) if self.window().gathered.is_none() => {
                self.fire.row_ring
            }
            _ => None,
        };
        // The fire's row the window's ids start at: a stage is laid by the
        // fire's rows, each region's in its own.
        let first = match (
            &self.window().gathered,
            &self.values[ids_value.0 as usize].ty,
        ) {
            // A window counts tokens; routed ids hold `k` routes a token.
            (None, Ty::Tensor { shape, .. }) if shape.first() == Some(&Dim::Tokens) => {
                self.window().span.row_offset * ids.width.max(1)
            }
            _ => 0,
        };
        let known = match &self.values[ids_value.0 as usize].def {
            Def::Input(RuntimeInput::Tokens) if self.window().gathered.is_none() => {
                self.fire.tokens_host.as_deref().and_then(|tokens| {
                    let span = self.window().span;
                    tokens.get(span.row_offset as usize..(span.row_offset + span.rows) as usize)
                })
            }
            _ => None,
        };
        let (Some(rows), Some(pool), Some(host)) = (self.row_caches, self.cache_pool, self.host)
        else {
            return Ok(None);
        };
        let Def::Weight(w) = &self.values[table.0 as usize].def else {
            return Ok(None);
        };
        let param = *w as usize;
        let Some(plane) = self.cached_planes.get(&param) else {
            return Ok(None);
        };
        rows.table(
            self.handles,
            host,
            plane,
            param,
            ids,
            ring,
            first,
            known,
            &self.row_ids,
            pool,
        )
        .map_err(|why| crate::kernels_slang::Error::Backend {
            op: "gather.embed",
            detail: why.to_string(),
        })
    }

    pub fn gathered_table(
        &self,
        bank: Bank,
        ids: Tensor,
    ) -> Result<Option<(Bank, Tensor)>, crate::kernels_slang::Error> {
        let (Some(rows), Some(host)) = (self.rows, self.host) else {
            return Ok(None);
        };
        rows.stage(self.handles, host, bank, ids).map_err(|why| {
            crate::kernels_slang::Error::Backend {
                op: "gather.embed",
                detail: why.to_string(),
            }
        })
    }

    pub fn experts(&self, routes: ValueId) -> u32 {
        self.scratch.experts(routes)
    }

    pub fn routed_scratch(&self) -> Option<RoutedScratch> {
        Some(self.scratch.routed(self.handles)?.unwrap_or_else(|fault| {
            panic!("the routed scratch this load reserved does not mint: {fault}")
        }))
    }

    /// A score capture's normalisers' room, where the trace captures.
    pub fn score_stats(&self) -> Option<Tensor> {
        Some(
            self.scratch
                .score_stats(self.handles)?
                .unwrap_or_else(|fault| {
                    panic!("the score normalisers' room this load reserved does not mint: {fault}")
                }),
        )
    }

    /// The fire's capturing lanes: the rows of a capture.
    pub fn scored(&self) -> &Scored {
        &self.arena.1
    }

    pub fn index_scores(&self) -> Option<Tensor> {
        Some(
            self.scratch
                .index_scores(self.handles)?
                .unwrap_or_else(|fault| {
                    panic!("the index score slab this load reserved does not mint: {fault}")
                }),
        )
    }

    /// The room a projection whose bank outgrows one binding lands its
    /// logits in, a run of rows at a time.
    pub fn logits_scratch(&self) -> Option<Tensor> {
        Some(self.scratch.logits(self.handles)?.unwrap_or_else(|fault| {
            panic!("the logits room this load reserved does not mint: {fault}")
        }))
    }

    pub fn split_scratch(&self) -> Option<crate::kernels_slang::attn::sdpa::Split> {
        Some(self.scratch.split(self.handles)?.unwrap_or_else(|fault| {
            panic!("the split partials this load reserved do not mint: {fault}")
        }))
    }

    pub fn pool_state(
        &self,
        pages: ValueId,
    ) -> Option<crate::kernels_slang::attn::pool::PoolState> {
        let at = pages.0 as usize;
        let Some(Def::Cache(row)) = self.values.get(at).map(|v| &v.def) else {
            panic!("value {at} is not a cache row; the pooled state is keyed by one")
        };
        self.caches
            .1
            .iter()
            .find(|(keyed, _)| keyed == row)
            .map(|(_, state)| *state)
    }

    pub fn ple_hash(&self, mults: &[u64], primes: &[u64], offsets: &[u64]) -> Option<Tensor> {
        Some(
            self.hashes
                .bind(self.handles, mults, primes, offsets)?
                .unwrap_or_else(|fault| {
                    panic!("the PLE hash plane this load wrote does not mint: {fault}")
                }),
        )
    }

    pub fn capacity(&self, id: ValueId) -> u32 {
        self.scratch.capacity(id)
    }

    pub fn declared(&self, id: ValueId) -> StructKind {
        match &self.values[id.0 as usize].ty {
            Ty::Struct(kind) => *kind,
            Ty::Tensor { .. } => panic!(
                "value {} declares a tensor, and a plan op defines a struct",
                id.0
            ),
        }
    }

    /// The page table geometry input `kind` reads: the All axis's (the
    /// first), or a write descriptor's row's list's.
    fn table_of(&self, kind: GeomKind) -> usize {
        poem_exec::store::kv::geometry_window(kind)
            .and_then(|window| {
                self.fire
                    .window_tables
                    .iter()
                    .find(|(held, _)| *held == window)
                    .map(|&(_, table)| table)
            })
            .unwrap_or(0)
    }

    /// Every row's pool the fire binds, in the pools' row order.
    pub fn cache_pools(&self) -> &'c [CachePool] {
        &self.caches.0
    }

    /// Each compressor's state, by the kv row its gather keys by.
    pub fn pool_states(&self) -> &'c [(u32, crate::kernels_slang::attn::pool::PoolState)] {
        &self.caches.1
    }

    pub fn is_kv_cache(&self, id: ValueId) -> bool {
        let Some(Def::Cache(c)) = self.values.get(id.0 as usize).map(|v| &v.def) else {
            return false;
        };
        matches!(self.caches.0.get(*c as usize), Some(CachePool::Kv(_)))
    }

    pub fn pool(&self, id: ValueId) -> &KvPool {
        match self.cache(id) {
            CachePool::Kv(pool) => pool,
            CachePool::Recurrent(_) => panic!(
                "value {} is a recurrent state row, and this op walks a paged kv pool",
                id.0
            ),
        }
    }

    pub fn recurrent(&self, id: ValueId) -> RecurrentPool {
        match self.cache(id) {
            CachePool::Recurrent(pool) => RecurrentPool {
                slots: self.attended_rows(pool.slots),
                ..*pool
            },
            CachePool::Kv(_) => panic!(
                "value {} is a paged kv row, and this op scans a recurrent state pool",
                id.0
            ),
        }
    }

    /// The frames each of the window's clips keeps in state row `id`, a
    /// record a clip in the order its grids name them; `None` where no lane
    /// of the fire carries a clip.
    pub(crate) fn kept_frames(&self, id: ValueId) -> Option<crate::kernels_slang::ssm::StatePool> {
        let slots = self.fire.voxels.as_ref()?.slots;
        let seated = self.window();
        let slots = if seated.gathered.is_some() {
            slots
        } else {
            let cut = self.slice(slots, seated.voxel.lane_offset, seated.voxel.lanes);
            self.late_on(poem_ir::RowAxis::Voxels, cut)
        };
        let pool = self.recurrent(id);
        Some(crate::kernels_slang::ssm::StatePool {
            bank: pool.state,
            slots,
            pool: pool.pool,
            origin: pool.origin,
            slot_stride: pool.slot_stride,
            pieces: pool.pieces,
            piece_first: pool.piece_first,
            piece_atoms: pool.piece_atoms,
            snapshots: None,
        })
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

    pub fn put(&mut self, id: ValueId, built: StructSlot) {
        let at = self.struct_at(id);
        self.structs[at] = Some(built);
    }

    pub fn slot(&self, id: ValueId) -> Option<&StructSlot> {
        self.structs[self.struct_at(id)].as_ref()
    }

    pub fn is_decode_plan(&self, id: ValueId) -> bool {
        matches!(self.slot(id), Some(StructSlot::Decode(_)))
    }

    pub fn plan_needs_prefill(&self, plan: ValueId) -> bool {
        self.nodes.iter().any(|node| match &node.op {
            poem_ir::Operation::Attn(poem_ir::Attn::ScoreCapture { plan: p, .. }) => *p == plan,
            poem_ir::Operation::Attn(poem_ir::Attn::Paged {
                plan: p,
                causal,
                floor,
                ceiling,
                ..
            }) if *p == plan => !*causal || floor.is_some() || ceiling.is_some(),
            _ => false,
        })
    }

    pub fn decode_plan(&self, id: ValueId) -> &Tables {
        match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Decode(plan)) => plan,
            Some(_) => panic!(
                "value {} holds another plan kind, and this op consumes a decode plan",
                id.0
            ),
            None => panic!(
                "value {} holds no plan payload; its plan op has not fired, and the \
                 prepare phase runs first",
                id.0
            ),
        }
    }

    pub fn prefill_plan(&self, id: ValueId) -> &Tables {
        match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Prefill(plan)) => plan,
            Some(_) => panic!(
                "value {} holds another plan kind, and this op consumes a prefill plan",
                id.0
            ),
            None => panic!(
                "value {} holds no plan payload; its plan op has not fired, and the \
                 prepare phase runs first",
                id.0
            ),
        }
    }
}
