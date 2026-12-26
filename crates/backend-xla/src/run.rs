//! A fire's walk: plan values resolved to handles, every node dispatched to
//! a kernels-xla entry that emits into the fire's tracer.
//!
//! This is backend-wgpu's `Run` with the device-memory machinery taken out:
//! no expert seats, pumps or scratch rooms (every weight is resident and XLA
//! plans its own temporaries), and no copy compaction (a traced slice is
//! free).

use crate::emit::Ctx;
use crate::handle::{Bank, DecodePlan, KvPool, PrefillPlan, RaggedTensor, RecurrentPool, Tensor};
use poem_exec::fire::At;
use poem_ir::{Def, Dim, Dtype, GeomKind, RuntimeInput, StructKind, Ty, ValueDecl, ValueId};

use crate::store::{CachePool, CacheTable};
use crate::trace::Handles;
use crate::weights::{WeightRow, WeightTable};
use crate::window::{Window, Windows};

#[derive(Clone, Debug, Default)]
pub struct SlotTable(pub Vec<Option<Tensor>>);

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

    pub mask: Tensor,

    pub mask_enabled: Tensor,

    pub mask_stride: u32,
}

/// A fire's image-tower inputs.
#[derive(Clone, Copy, Debug)]
pub struct PatchBindings {
    pub patches: Tensor,
    pub segments: Tensor,
    pub routes: Tensor,
    pub positions: Tensor,
    pub grids: Tensor,
    /// Each patch row's place in its run's mosaic and the patch rows by run,
    /// where the plan reads them.
    pub places: Option<Tensor>,
    pub run_segments: Option<Tensor>,
}

/// One packing of a fire's rows by attention group (`poem_exec::fire::pack`),
/// for the selection of lanes a plan's grouped attention reads.
#[derive(Clone, Copy, Debug)]
pub struct PackingBindings {
    pub group_indptr: Tensor,
    pub lane_indptr: Tensor,
    /// `poem_exec::fire::Packed::lane_bounds`, a pair a seat.
    pub lane_bounds: Tensor,
    pub permutation: Tensor,
}

/// A group-packed attention's custom mask: u8 bits, an i32 byte offset a group.
#[derive(Clone, Copy, Debug)]
pub struct GroupMask {
    pub q: poem_ir::Selection,
    pub kv: poem_ir::Selection,
    pub bits: Tensor,
    pub indptr: Tensor,
}

#[derive(Clone, Copy, Debug)]
pub struct InputBinding {
    pub id: u32,
    pub tensor: Tensor,
}

/// The diffusion and video families' inputs; empty for a text fire.
#[derive(Clone, Debug, Default)]
pub struct DitBindings {
    pub grid: Option<Tensor>,
    pub token_grid: Option<Tensor>,
    /// Each voxel input the fire is fed, by id.
    pub voxels: Vec<(u32, Tensor)>,
    pub group_of_lane: Option<Tensor>,
    pub packings: Vec<(poem_exec::fire::PackingKey, PackingBindings)>,
    pub inputs: Vec<InputBinding>,
    pub group_masks: Vec<GroupMask>,
}

/// A fire's adapters' planes ([`FireBindings::adapter_planes`]): the pool,
/// and each registered bank's index, plane elements and first pool rows.
pub type AdapterPlanes = (Tensor, Vec<(usize, u32, Tensor)>);

#[derive(Clone, Debug)]
pub struct FireBindings {
    pub tokens: Tensor,

    /// Each token row's pool row and lane the last guest pass put its token
    /// in (row `-1`: the host staged it in `tokens`): the fire gathers them
    /// at its start, before any read of `tokens`. Staged at every fire, all
    /// `-1` where no guest pass fed one, so a fed fire and a host-fed one
    /// of the same shape are one program.
    pub token_words: (Tensor, Tensor),

    /// Each entry of the first page table's indices and each row's write
    /// page: the pool row and lane where a beam group's head resolved it
    /// (row `-1`: as staged), gathered at the fire's start. Staged at every
    /// fire, all `-1` where no lane is a beam, so a beam fire is the plain
    /// fire's program.
    pub beam_words: (Tensor, Tensor, Tensor, Tensor),

    /// Each row's stated position: what the rotary ops read.
    pub positions: Tensor,

    /// Each row's index in its lane's cache (`kv_len - qo_len + i`): what
    /// every attention bound reads, as backend-cuda counts it.
    pub cache_rows: Tensor,

    pub readout_rows: Tensor,

    /// Where each lane's readouts start in `readout_rows`, a lane at a time
    /// (the fire's lanes, then their end): a window's readouts are its
    /// lanes'.
    pub readout_indptr: Vec<u32>,

    /// The readout rows the fire's planes take, where its padding lanes'
    /// rows are left out (a fire whose lanes read more than their last row,
    /// padded): each plane row's index in `readout_rows`. `None`: the
    /// planes take `readout_rows` as they are.
    pub readout_pick: Option<Tensor>,

    pub adapter_routes: Option<Tensor>,
    /// The fire's adapters' planes: the pool, and for each registered bank
    /// (by param) its plane's elements and the first pool row of each
    /// fire-local adapter's plane of it, i32 `[k]`.
    pub adapter_planes: Option<AdapterPlanes>,

    pub mrope_positions: Option<Tensor>,

    /// Each token row's image mark, where the plan reads them.
    pub image_marks: Option<Tensor>,

    /// The last key each token row reads (`inputs.picture_ends()`), where the
    /// plan reads them: a picture's rows its last row's, any other its own.
    pub picture_ends: Option<Tensor>,

    /// The slot of each clip (voxel lane), i32, of each record piece, for
    /// the frame caches of causal video convolutions; none when the fire
    /// stages no voxels.
    pub clip_slots: Vec<Tensor>,

    pub patches: Option<PatchBindings>,

    /// One a page table: the All axis's first.
    pub geometry: Vec<CacheGeometry>,
    /// The page table of `geometry` a windowed row's write descriptor reads.
    pub window_table: usize,

    pub tables: FireTables,

    pub dit: DitBindings,
}

#[derive(Clone, Copy, Debug)]
pub enum StructSlot {
    Decode(DecodePlan),

    Prefill(PrefillPlan),

    Mla(crate::lower::stablehlo::attn::mla::MlaPlan),
}

pub struct Run<'c> {
    ctx: &'c Ctx<'c>,

    handles: &'c Handles,

    values: &'c [ValueDecl],

    weights: &'c WeightTable,

    arena: &'c SlotTable,

    caches: &'c CacheTable,

    structs: Vec<Option<StructSlot>>,

    values_wide: usize,

    /// The values a dense gemm of this program wrote (`kernel.norm.land_from`).
    pub(crate) dot_out: Vec<bool>,

    /// The rows, gain, epsilon and head width of each per-head rms norm this
    /// program lowered, by its result (`kernel.norm.rope_from`).
    pub(crate) norm_src: Vec<Option<(ValueId, poem_ir::NormWeight, f32, u32)>>,

    fire: FireBindings,

    windows: &'c Windows,

    place: &'c At,

    compressor: Vec<(u32, [Tensor; 2], [crate::store::Map; 2])>,

    rs: Option<std::rc::Rc<crate::rs::Seat>>,

    /// Values whose planes a debugging reader asked for, and what the walk
    /// read of them as their writers ran (see `DispatchProbe`).
    probes: Vec<ValueId>,
    probed: std::cell::RefCell<Vec<(ValueId, crate::lower::stablehlo::hlo::Val)>>,

    /// The values an unweighted per-head rms norm reads, with the head width:
    /// the projection landing one keeps the heads' sums of squares for it.
    head_norms: Vec<(ValueId, u32)>,

    /// Token-declared values on a readout-rowed path, cut to the readout
    /// rows (`crate::rows`), and a readout-rowed value telling them.
    readout_rowed: (std::sync::Arc<Vec<bool>>, Option<ValueId>),

    /// Per value: a selection's packing table, or made of them alone
    /// ([`poem_ir::packing_rowed`]); a window leaves these whole.
    packing_rowed: std::sync::Arc<Vec<bool>>,

    /// Index selections that list every key their rows see, and the ratio
    /// they were ranked at: the index pool's page bound holds no more keys
    /// than the budget, so `attn.index_topk` answers each row all of them,
    /// in order.
    pub(crate) full_selections: Vec<(ValueId, u32)>,

    /// What this fire appended to each kv cache, as the append read it: a
    /// prefill reads its own keys from it (`attn::flash`).
    pub(crate) appended: Vec<(ValueId, crate::lower::stablehlo::attn::flash::Appended)>,
    /// Routes `linear.group_routes` built (every row's slot `g` routed to
    /// group `g`), with their group count.
    pub(crate) group_routes: Vec<(ValueId, u32)>,
    /// Boundary positions a compressor gathered at, with the ratio their
    /// blocks close at.
    pub(crate) boundaries: Vec<(ValueId, u32)>,
    /// Routed results the grouped-matmul kernel left in its tile order, by
    /// value, with the routes value and the span they were cut on: the next
    /// routed op on the same routes reads them as they are.
    tiled: std::cell::RefCell<Vec<TiledEntry>>,
    /// The streamed weights' tables of this fire (`crate::store::streamed`).
    streamed: Option<std::sync::Arc<crate::store::streamed::Fire>>,
    /// Each streamed layer staged on this walk: `(group, routes, span)` and
    /// its banks' tables.
    staged: std::cell::RefCell<Vec<StagedGroup>>,
    /// Tensor-parallel rank & world size (`world == 1` on single-device loads).
    rank: u32,
    world: u32,
    /// Whether a host-bridged `comm::HostBridge` services cross-slice PP boundaries.
    host_comm: bool,
}

type StagedGroup = (
    (u32, ValueId, (u32, u32)),
    Vec<(usize, crate::lower::stablehlo::hlo::Val)>,
);

/// A tile-ordered routed result: its value, the routes value it was sorted
/// on, the span `(lane_offset, lanes)` it was cut on, and its rows.
type TiledEntry = (
    ValueId,
    ValueId,
    (u32, u32),
    crate::lower::stablehlo::linear::moe::Tiled,
);

impl<'c> Run<'c> {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &'c Ctx<'c>,
        handles: &'c Handles,
        values: &'c [ValueDecl],
        weights: &'c WeightTable,
        arena: &'c SlotTable,
        caches: &'c CacheTable,
        fire: FireBindings,
        windows: &'c Windows,
        place: &'c At,
    ) -> Self {
        Self {
            ctx,
            handles,
            values,
            weights,
            arena,
            caches,
            structs: vec![None; values.len() * windows.max_runs() as usize],
            values_wide: values.len(),
            dot_out: vec![false; values.len()],
            norm_src: vec![None; values.len()],
            fire,
            windows,
            place,
            compressor: Vec::new(),
            rs: None,
            probes: Vec::new(),
            probed: std::cell::RefCell::new(Vec::new()),
            head_norms: Vec::new(),
            readout_rowed: (std::sync::Arc::new(Vec::new()), None),
            packing_rowed: std::sync::Arc::new(Vec::new()),
            full_selections: Vec::new(),
            appended: Vec::new(),
            group_routes: Vec::new(),
            boundaries: Vec::new(),
            tiled: std::cell::RefCell::new(Vec::new()),
            staged: std::cell::RefCell::new(Vec::new()),
            streamed: None,
            rank: 0,
            world: 1,
            host_comm: false,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn values(&self) -> &'c [ValueDecl] {
        self.values
    }

    /// Configures shard rank, TP world size, and whether host-bridged PP comm
    /// is active for StableHLO collective lowering.
    #[must_use]
    pub fn with_shard(mut self, rank: u32, world: u32, host_comm: bool) -> Self {
        self.rank = rank;
        self.world = world.max(1);
        self.host_comm = host_comm;
        self
    }

    /// Hands the walk this fire's streamed-weight tables.
    #[must_use]
    pub fn with_streamed(
        mut self,
        streamed: Option<std::sync::Arc<crate::store::streamed::Fire>>,
    ) -> Self {
        self.streamed = streamed;
        self
    }

    fn weight_param(&self, id: ValueId) -> Option<usize> {
        match &self.values.get(id.0 as usize)?.def {
            Def::Weight(w) => Some(*w as usize),
            _ => None,
        }
    }

    /// Whether `id` is a dynamic per-request adapter bank (`Def::Bank`).
    pub(crate) fn is_adapter_bank(&self, id: ValueId) -> bool {
        matches!(
            self.values.get(id.0 as usize).map(|v| &v.def),
            Some(Def::Bank(_))
        )
    }

    /// A registered/dynamic adapter bank's planes this fire reads: the pool, its
    /// plane's elements and the first pool row of each fire-local adapter's plane.
    pub(crate) fn adapter_plane(&self, bank: ValueId) -> Option<(Tensor, u32, Tensor)> {
        let Def::Bank(b) = &self.values.get(bank.0 as usize)?.def else {
            return None;
        };
        let idx = *b as usize;
        let (view, banks) = self.fire.adapter_planes.as_ref()?;
        banks
            .iter()
            .find(|(p, ..)| *p == idx)
            .map(|&(_, plane, starts)| (*view, plane, starts))
    }

    /// Gathers a fire's distinct adapters' planes `[k, plane]` out of the pool
    /// for an adapter bank (`Def::Bank`).
    pub(crate) fn gather_adapter_plane(
        &self,
        bank: ValueId,
        op: &'static str,
        l: &mut crate::lower::Lower<'_, '_>,
    ) -> Result<crate::lower::stablehlo::tensor::Operand, crate::lower::stablehlo::Error> {
        let (pool, plane, starts) =
            self.adapter_plane(bank)
                .ok_or_else(|| crate::lower::stablehlo::Error::Backend {
                    op,
                    detail: "an adapter bank this fire binds no adapter planes for: an \
                         adapter's planes lie in the pool's Adapter slots and a fire \
                         reads only its own lanes' adapters"
                        .to_string(),
                })?;
        let pool_v = l.read(pool)?;
        let starts_v = l.read(starts)?;
        let f = l.f();
        let plane = i64::from(plane);
        // An `Adapter` slot is whole pool rows: u32 `[rows, 128]` a plane, two bf16 a word.
        let words = i64::from(pool.width);
        let width = words * 2;
        let rows = (plane + width - 1) / width;
        let k = i64::from(starts.rows);
        let at = f.reshape(starts_v.val, &[k, 1])?;
        let at = f.broadcast(at, &[k, rows], &[0, 1])?;
        let step = f.iota(crate::lower::stablehlo::hlo::Elem::I32, &[k, rows], 1);
        let at = f.add(at, step)?;
        let at = f.reshape(at, &[k * rows])?;
        let block = f.take_rows(pool_v.val, at)?;
        let block = f.bitcast(block, crate::lower::stablehlo::hlo::Elem::Bf16)?;
        let flat = f.reshape(block, &[k, rows * width])?;
        let val = if rows * width == plane {
            flat
        } else {
            f.slice_axis(flat, 1, 0, plane)?
        };
        Ok(crate::lower::stablehlo::tensor::Operand {
            val,
            rows: u32::try_from(k).unwrap_or(u32::MAX),
            width: u32::try_from(plane).unwrap_or(u32::MAX),
            dtype: dtype::Dtype::Bf16,
        })
    }

    /// A streamed table's pool view and the fire's row of it for each of
    /// its token rows.
    pub(crate) fn streamed_rows(&self, table: ValueId) -> Option<(Tensor, Tensor)> {
        let param = self.weight_param(table)?;
        self.streamed.as_ref()?.rows_of(param)
    }

    /// How a select reads a streamed bank.
    pub(crate) fn streamed_bank(&self, bank: ValueId) -> Option<crate::store::streamed::Bank> {
        let param = self.weight_param(bank)?;
        self.streamed.as_ref()?.bank_of(param)
    }

    /// Streamed bank `bank` as a select on `routes` reads it: its layer's
    /// banks staged first, once a `(routes, span)` (`Lower::stage_group`).
    pub(crate) fn streamed_operand(
        &self,
        l: &mut crate::lower::Lower<'_, '_>,
        bank: crate::store::streamed::Bank,
        param: usize,
        width: u32,
        routes: ValueId,
        routes_v: crate::lower::stablehlo::hlo::Val,
    ) -> Result<crate::lower::stablehlo::tensor::Operand, crate::lower::stablehlo::Error> {
        let span = self.window().span;
        let key = (bank.group, routes, (span.lane_offset, span.lanes));
        let known = self
            .staged
            .borrow()
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, t)| t.clone());
        let stages = self.streamed.as_ref().is_some_and(|f| f.stages);
        let tables = match known {
            Some(t) => t,
            None if !stages => {
                // Every expert where its table says: no staging.
                let group = self
                    .streamed
                    .as_ref()
                    .map(|f| f.group(bank.group))
                    .unwrap_or_default();
                let t = l.tables(&group)?;
                self.staged.borrow_mut().push((key, t.clone()));
                t
            }
            None => {
                let group = self
                    .streamed
                    .as_ref()
                    .map(|f| f.group(bank.group))
                    .unwrap_or_default();
                let t = l.stage_group(&group, routes_v)?;
                self.staged.borrow_mut().push((key, t.clone()));
                t
            }
        };
        let table = tables
            .iter()
            .find(|(p, _)| *p == param)
            .map(|&(_, t)| t)
            .ok_or_else(|| crate::lower::stablehlo::Error::Backend {
                op: "linear.indexed_matmul",
                detail: format!("streamed bank {param} staged with no table"),
            })?;
        l.pooled_bank(bank, width, table)
    }

    /// The param a weight value reads (a streamed bank's).
    pub(crate) fn weight_param_of(&self, id: ValueId) -> Option<usize> {
        self.weight_param(id)
    }

    /// The tile-ordered rows of `value` on `routes`, cut on this span.
    pub(crate) fn tiled(
        &self,
        value: ValueId,
        routes: ValueId,
    ) -> Option<crate::lower::stablehlo::linear::moe::Tiled> {
        let span = self.window().span;
        let key = (span.lane_offset, span.lanes);
        self.tiled
            .borrow()
            .iter()
            .rev()
            .find(|(v, r, s, _)| *v == value && *r == routes && *s == key)
            .map(|e| e.3)
    }

    pub(crate) fn keep_tiled(
        &self,
        value: ValueId,
        routes: ValueId,
        tiled: crate::lower::stablehlo::linear::moe::Tiled,
    ) {
        let span = self.window().span;
        self.tiled
            .borrow_mut()
            .push((value, routes, (span.lane_offset, span.lanes), tiled));
    }

    /// The routes the tile-ordered `value` was sorted on, if any.
    pub(crate) fn tiled_routes(&self, value: ValueId) -> Option<ValueId> {
        let span = self.window().span;
        let key = (span.lane_offset, span.lanes);
        self.tiled
            .borrow()
            .iter()
            .rev()
            .find(|(v, _, s, _)| *v == value && *s == key)
            .map(|e| e.1)
    }

    /// Cuts the token-declared values of a readout-rowed path to the
    /// fire's readout rows (see `crate::rows`).
    #[must_use]
    pub fn with_readout_rowed(
        mut self,
        rowed: &(std::sync::Arc<Vec<bool>>, Option<ValueId>),
    ) -> Self {
        self.readout_rowed = (std::sync::Arc::clone(&rowed.0), rowed.1);
        self
    }

    /// Leaves whole a selection's packing tables, and what is made of them
    /// alone ([`poem_ir::packing_rowed`]).
    #[must_use]
    pub fn with_packing_rowed(mut self, rowed: &std::sync::Arc<Vec<bool>>) -> Self {
        self.packing_rowed = std::sync::Arc::clone(rowed);
        self
    }

    /// Hands the walk this fire's recurrent seat, when a lane buffers.
    #[must_use]
    pub fn with_rs(mut self, rs: Option<std::rc::Rc<crate::rs::Seat>>) -> Self {
        self.rs = rs;
        self
    }

    /// Reads each of `probes` as its writer runs, for a debugging reader.
    #[must_use]
    pub fn with_probes(mut self, probes: Vec<ValueId>) -> Self {
        self.probes = probes;
        self
    }

    pub fn with_head_norms(mut self, head_norms: Vec<(ValueId, u32)>) -> Self {
        self.head_norms = head_norms;
        self
    }

    /// The head width an unweighted per-head rms norm reads `y` at.
    pub(crate) fn head_norm_of(&self, y: ValueId) -> Option<i64> {
        self.head_norms
            .iter()
            .find(|(v, _)| *v == y)
            .map(|(_, d)| i64::from(*d))
    }

    pub(crate) fn probes(&self) -> &[ValueId] {
        &self.probes
    }

    pub(crate) fn record_probe(&self, value: ValueId, read: crate::lower::stablehlo::hlo::Val) {
        self.probed.borrow_mut().push((value, read));
    }

    /// What the walk read of the probed values, in the order it wrote them.
    pub fn take_probed(&self) -> Vec<(ValueId, crate::lower::stablehlo::hlo::Val)> {
        std::mem::take(&mut self.probed.borrow_mut())
    }

    pub(crate) fn rs_seat(&self) -> Option<std::rc::Rc<crate::rs::Seat>> {
        self.rs.clone()
    }

    /// Hands the walk the compressor planes of each cache row that has them.
    #[must_use]
    pub fn with_compressor(
        mut self,
        compressor: Vec<(u32, [Tensor; 2], [crate::store::Map; 2])>,
    ) -> Self {
        self.compressor = compressor;
        self
    }

    pub(crate) fn window(&self) -> &'c Window {
        self.windows
            .at(self.place.region.get(), self.place.run.get())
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

    pub(crate) fn cut_rows(&self, handle: Tensor) -> Tensor {
        let span = self.window().span;
        self.slice(handle, span.row_offset, span.rows)
    }

    pub(crate) fn handles(&self) -> &'c Handles {
        self.handles
    }

    pub(crate) fn uncut(&self, id: ValueId) -> Tensor {
        self.whole(id)
    }

    pub(crate) fn ctx(&self) -> &'c Ctx<'c> {
        self.ctx
    }

    pub(crate) fn bindings(&self) -> &FireBindings {
        &self.fire
    }

    /// This replica's rank in the tensor-parallel group.
    pub(crate) fn rank(&self) -> u32 {
        self.rank
    }

    /// Tensor-parallel replica world size compiled into StableHLO collectives.
    pub(crate) fn world(&self) -> u32 {
        self.world
    }

    /// Whether host-bridged `comm` services cross-slice PP `Send`/`Recv`.
    pub(crate) fn host_comm_active(&self) -> bool {
        self.host_comm
    }

    pub(crate) fn group_mask(&self, q_indptr: ValueId, kv_indptr: ValueId) -> Option<GroupMask> {
        let select = |indptr: ValueId| match &self.values[indptr.0 as usize].def {
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::GroupIndptr { select },
                ..
            }) => Some(*select),
            _ => None,
        };
        let (q, kv) = (select(q_indptr)?, select(kv_indptr)?);
        self.fire
            .dit
            .group_masks
            .iter()
            .find(|mask| mask.q == q && mask.kv == kv)
            .copied()
    }

    /// The fire's table of the clips' slots of the record piece `state` lies
    /// in, cut to this window's clips.
    pub(crate) fn clip_slots(&self, state: ValueId) -> Option<Tensor> {
        let voxel = self.window().voxel;
        let slots = *self.fire.clip_slots.get(self.record_of(state))?;
        Some(self.slice(slots, voxel.lane_offset, voxel.lanes))
    }

    /// A fresh per-fire array of `rows × width` `dtype`, zeros until
    /// written: the scratch a GPU dispatch would carve from its arena.
    pub(crate) fn temp(&self, rows: u32, width: u32, dtype: Dtype) -> Tensor {
        self.handles.root(crate::trace::Root {
            source: crate::trace::Source::Temp,
            dtype,
            rows,
            width,
        })
    }

    fn slice(&self, handle: Tensor, skip: u32, keep: u32) -> Tensor {
        self.handles.cut(handle, skip, keep)
    }

    fn cut(&self, id: ValueId, handle: Tensor) -> Tensor {
        let at = id.0 as usize;
        // A selection's packing tables are indexed by group, or by the
        // selection's own lanes in packing order, never by the fire's lanes:
        // a window's lane offset slices neither them nor what is made of
        // them alone (a group's bounds scaled to a coarser grid).
        if matches!(self.values[at].def, Def::Input(RuntimeInput::Mask))
            || self.packing_rowed.get(at).copied().unwrap_or(false)
        {
            return handle;
        }
        let Ty::Tensor { shape, .. } = &self.values[at].ty else {
            return handle;
        };
        if self.readout_rowed.0.get(at).copied().unwrap_or(false)
            && let Some(probe) = self.readout_rowed.1
        {
            let (first, readouts) = self.readout_span().unwrap_or((0, self.whole(probe).rows));
            match shape.first() {
                Some(Dim::Tokens) => return self.slice(handle, first, readouts),
                Some(Dim::TokensTimes(k)) => {
                    return self.slice(handle, first * k, readouts * k);
                }
                _ => {}
            }
        }
        let seated = self.window();
        let window = seated.tokens;
        let patch = seated.patch;
        let voxel = seated.voxel;
        let (skip, keep) = match shape.first() {
            Some(Dim::Tokens) => (window.row_offset, window.rows),
            Some(Dim::TokensTimes(k)) => (window.row_offset * k, window.rows * k),
            Some(Dim::Lanes) => (window.lane_offset, window.lanes),
            Some(Dim::LanesPlus(k)) => (window.lane_offset, window.lanes + k),
            Some(Dim::Readouts) => match self.readout_span() {
                Some(span) => span,
                None => return handle,
            },
            Some(Dim::Const(_)) | None => return handle,
            // A capturing fire is refused before a value of either is cut.
            Some(Dim::Capturing | Dim::ContextTimes(_) | Dim::ContextPages) => return handle,
            Some(Dim::Patches) => (patch.row_offset, patch.rows),
            Some(Dim::Images) => (patch.lane_offset, patch.lanes),
            Some(Dim::ImagesPlus(k)) => (patch.lane_offset, patch.lanes + k),
            Some(Dim::Voxels) => (voxel.row_offset, voxel.rows),
            Some(&Dim::VoxelsScaled(n, d)) => {
                poem_ir::value::scaled_span(n, d, voxel.row_offset, voxel.rows)
            }
            Some(Dim::Clips) => (voxel.lane_offset, voxel.lanes),
            Some(Dim::ClipsPlus(k)) => (voxel.lane_offset, voxel.lanes + k),
            Some(&Dim::Ragged { num, den, .. }) => {
                poem_ir::value::scaled_span(num, den, window.row_offset, window.rows)
            }
        };
        self.slice(handle, skip, keep)
    }

    /// `mask`'s bits, or the fire's when a non-causal prefill states none.
    pub(crate) fn mask_bits(&self, mask: Option<ValueId>) -> Tensor {
        mask.map_or(self.fire.tables.mask, |mask| self.tensor(mask))
    }

    pub(crate) fn tensor(&self, id: ValueId) -> Tensor {
        self.cut(id, self.whole(id))
    }

    /// This window's readouts, `(first, count)` in the fire's, when its
    /// lanes hold fewer than all of them; `None` when they hold every one.
    fn readout_span(&self) -> Option<(u32, u32)> {
        let indptr = &self.fire.readout_indptr;
        let span = self.window().tokens;
        let at = |lane: u32| {
            indptr
                .get(lane as usize)
                .or(indptr.last())
                .copied()
                .unwrap_or(0)
        };
        let (first, end) = (at(span.lane_offset), at(span.lane_offset + span.lanes));
        let all = indptr.last().copied().unwrap_or(0);
        (first > 0 || end < all).then_some((first, end - first))
    }

    /// The fire's readout rows this window's lanes read out.
    pub(crate) fn readouts(&self) -> Tensor {
        let rows = self.fire.readout_rows;
        self.readout_span()
            .map_or(rows, |(first, count)| self.slice(rows, first, count))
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

    pub(crate) fn gemm_tensor(&self, id: ValueId) -> Tensor {
        let at = id.0 as usize;
        if let Def::Weight(w) = &self.values[at].def
            && let Some(handle) = self.weights.1.get(*w as usize).copied().flatten()
        {
            return self.cut(id, handle);
        }
        self.tensor(id)
    }

    /// The row `grid` addresses `rows`' row 0 at: the window's first row for the fire's
    /// fire-wide grids, 0 for a grid an op derived.
    pub(crate) fn grid_base(&self, grid: ValueId, rows: ValueId) -> u32 {
        if !matches!(
            self.values[grid.0 as usize].def,
            Def::Input(RuntimeInput::Grid | RuntimeInput::TokenGrid { .. })
        ) {
            return 0;
        }
        let at = |t: Tensor| self.handles.locate(t.buf).map_or(0, |(_, row)| row);
        at(self.tensor(rows)).saturating_sub(at(self.whole(rows)))
    }

    fn whole(&self, id: ValueId) -> Tensor {
        let at = id.0 as usize;
        match &self.values[at].def {
            Def::Input(RuntimeInput::Tokens) => self.fire.tokens,
            Def::Input(RuntimeInput::ReadoutRows) => self.fire.readout_rows,
            Def::Input(RuntimeInput::Positions) => self.fire.positions,
            Def::Input(RuntimeInput::Mask) => self.fire.tables.mask,
            Def::Input(RuntimeInput::AdapterRoutes) => {
                self.fire.adapter_routes.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads this fire's adapter ids, which no lane of it \
                         carried"
                    )
                })
            }
            Def::Input(RuntimeInput::MropePositions) => {
                self.fire.mrope_positions.unwrap_or_else(|| {
                    panic!(
                        "value {at} reads the fire's (t, h, w) token positions, and this \
                         load reserved no triple"
                    )
                })
            }
            Def::Input(
                which @ (RuntimeInput::Grid
                | RuntimeInput::TokenGrid { .. }
                | RuntimeInput::Guest { .. }
                | RuntimeInput::RowPermutation { .. }
                | RuntimeInput::Geometry {
                    kind:
                        GeomKind::GroupOfLane
                        | GeomKind::GroupIndptr { .. }
                        | GeomKind::GroupIndptrAt { .. }
                        | GeomKind::LaneIndptr { .. },
                    ..
                }),
            ) => self.dit_input(at, which),
            Def::Input(RuntimeInput::Geometry { kind }) => {
                let table = match poem_exec::store::kv::geometry_window(*kind) {
                    Some(_) => self.fire.window_table,
                    None => 0,
                };
                let seat = self.fire.geometry.get(table).unwrap_or_else(|| {
                    panic!(
                        "value {at} reads page table {table}, and this fire binds {} \
                         page tables",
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
                        "value {at} reads {kind:?} of page table {table}, which this \
                         fire left unbound"
                    )
                })
            }
            Def::Input(RuntimeInput::PictureEnds) => self.fire.picture_ends.unwrap_or_else(|| {
                panic!("value {at} reads this fire's picture ends, which it staged none of")
            }),
            Def::Input(RuntimeInput::ImageMarks) => self.fire.image_marks.unwrap_or_else(|| {
                panic!("value {at} reads this fire's image marks, which it staged none of")
            }),
            Def::Input(
                which @ (RuntimeInput::Patches
                | RuntimeInput::PatchSegments
                | RuntimeInput::PatchRoutes
                | RuntimeInput::PatchPositions
                | RuntimeInput::PatchPlaces
                | RuntimeInput::RunSegments
                | RuntimeInput::ImageGrids),
            ) => {
                let seat = self.fire.patches.unwrap_or_else(|| {
                    panic!("value {at} reads {which:?}, which no lane of this fire submitted")
                });
                match which {
                    RuntimeInput::Patches => seat.patches,
                    RuntimeInput::PatchSegments => seat.segments,
                    RuntimeInput::PatchRoutes => seat.routes,
                    RuntimeInput::PatchPositions => seat.positions,
                    RuntimeInput::PatchPlaces | RuntimeInput::RunSegments => {
                        let held = match which {
                            RuntimeInput::PatchPlaces => seat.places,
                            _ => seat.run_segments,
                        };
                        held.unwrap_or_else(|| {
                            panic!("value {at} reads {which:?}, which this fire staged none of")
                        })
                    }
                    _ => seat.grids,
                }
            }
            Def::Weight(w) | Def::Bank(w) => {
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
            Def::Op(_) | Def::Merge(_) => {
                self.arena.0.get(at).copied().flatten().unwrap_or_else(|| {
                    panic!("value {at} has no arena slot, which the compiler should have cut")
                })
            }
            Def::Cache(_) => panic!(
                "value {at} is a cache row; it resolves to a pool through `Run::pool`, \
                 never to a tensor"
            ),
        }
    }

    /// Each seat's packed rows (`poem_exec::fire::Packed::lane_bounds`) of the
    /// selection whose packed segments `csr` bounds; `None` where `csr` is no
    /// selection's lane bounds.
    pub(crate) fn lane_bounds(&self, csr: ValueId) -> Option<Tensor> {
        match &self.values[csr.0 as usize].def {
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::LaneIndptr { select },
                ..
            }) => {
                let key = poem_exec::fire::PackingKey::of(*select);
                (self.fire.dit.packings.iter())
                    .find(|(have, _)| *have == key)
                    .map(|(_, tables)| tables.lane_bounds)
            }
            _ => None,
        }
    }

    /// The diffusion/video inputs (`DitBindings`), by what the plan reads.
    fn dit_input(&self, at: usize, which: &RuntimeInput) -> Tensor {
        let dit = &self.fire.dit;
        let missing = |what: &str| -> ! {
            panic!("value {at} reads {which:?} ({what}), which this fire staged none of")
        };
        let packing = |key: poem_exec::fire::PackingKey| -> PackingBindings {
            dit.packings
                .iter()
                .find(|(have, _)| *have == key)
                .map(|(_, tables)| *tables)
                .unwrap_or_else(|| missing("the packing of its selection"))
        };
        match *which {
            RuntimeInput::Grid => dit.grid.unwrap_or_else(|| missing("the clip grid")),
            RuntimeInput::TokenGrid { .. } => dit
                .token_grid
                .unwrap_or_else(|| missing("the token-side clip grid")),
            RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Voxel,
                width,
                dtype,
            } => {
                let voxels = (dit.voxels.iter())
                    .find(|(fed, _)| *fed == id)
                    .map(|(_, rows)| *rows)
                    .unwrap_or_else(|| missing("the voxel input"));
                assert_eq!(
                    (voxels.width, voxels.dtype),
                    (width, dtype),
                    "value {at} reads voxel input {id} as {width}-wide {dtype:?} and this fire \
                     staged it otherwise",
                );
                voxels
            }
            RuntimeInput::Guest { id, width, .. } => {
                let tensor = dit
                    .inputs
                    .iter()
                    .find(|bound| bound.id == id)
                    .map(|bound| bound.tensor)
                    .unwrap_or_else(|| missing("a guest input"));
                assert_eq!(
                    tensor.width, width,
                    "value {at} reads guest input {id} {width} wide and this fire staged it {} \
                     wide",
                    tensor.width
                );
                tensor
            }
            RuntimeInput::RowPermutation { select } => {
                packing(poem_exec::fire::PackingKey::of(select)).permutation
            }
            RuntimeInput::Geometry { kind } => match kind {
                GeomKind::GroupOfLane => dit
                    .group_of_lane
                    .unwrap_or_else(|| missing("the group table")),
                GeomKind::GroupIndptr { select } => {
                    packing(poem_exec::fire::PackingKey::of(select)).group_indptr
                }
                GeomKind::GroupIndptrAt { select, down } => {
                    let key = poem_exec::fire::PackingKey {
                        select,
                        down: Some(down),
                    };
                    packing(key).group_indptr
                }
                GeomKind::LaneIndptr { select } => {
                    packing(poem_exec::fire::PackingKey::of(select)).lane_indptr
                }
                _ => missing("a geometry table"),
            },
            _ => missing("an input"),
        }
    }

    pub(crate) fn ragged(&self, id: ValueId) -> RaggedTensor {
        RaggedTensor {
            data: self.tensor(id),
            indptr: self.qo_indptr(),
        }
    }

    pub(crate) fn planes(&self, id: ValueId) -> Bank {
        self.banked(id).unwrap_or_else(|| {
            panic!(
                "value {} is bound as one dense handle, and this op reads a split-plane \
                 bank",
                id.0
            )
        })
    }

    /// A weight stored in a K-quant block format, as its raw bytes.
    pub(crate) fn maybe_stored(&self, id: ValueId) -> Option<Tensor> {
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
        Some(self.cut(id, handle))
    }

    pub(crate) fn banked(&self, id: ValueId) -> Option<Bank> {
        let at = id.0 as usize;
        let Def::Weight(w) = &self.values[at].def else {
            panic!("value {at} is not a weight, and split-plane banks live in the weight table");
        };
        let row = *w as usize;
        match self.weights.0.get(row).copied().flatten() {
            // A bank's codes reach the kernels as the handle of their stored
            // form (`crate::lower::stablehlo::pack`): one code per element under the
            // checkpoint's packed dtype, or `E5m2` pre-scaled mxfp4 weights.
            Some(WeightRow::Planes(bank)) => Some(bank),
            Some(WeightRow::Dense(_)) => None,
            None => panic!("value {at} is weight {row}, which the shell has not bound"),
        }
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

    pub(crate) fn pool(&self, id: ValueId) -> &KvPool {
        match self.cache(id) {
            CachePool::Kv(pool) => pool,
            CachePool::Recurrent(_) => panic!(
                "value {} is a recurrent state row, and this op walks a paged kv pool",
                id.0
            ),
        }
    }

    pub(crate) fn recurrent(&self, id: ValueId) -> RecurrentPool {
        match self.cache(id) {
            CachePool::Recurrent(pool) => RecurrentPool {
                slots: self.cut_rows(pool.slots),
                ..*pool
            },
            CachePool::Kv(_) => panic!(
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

    /// The compressor state planes `[kv, score]` of the cache row `pages`
    /// names.
    pub(crate) fn pool_state(
        &self,
        pages: ValueId,
    ) -> Option<([Tensor; 2], [crate::store::Map; 2])> {
        let Def::Cache(row) = self.values[pages.0 as usize].def else {
            return None;
        };
        self.compressor
            .iter()
            .find(|(held, ..)| *held == row)
            .map(|(_, planes, maps)| (*planes, *maps))
    }

    /// The record piece (`store::Pools::records`) the state row `id` lies in.
    pub(crate) fn record_of(&self, id: ValueId) -> usize {
        let at = id.0 as usize;
        match &self.values[at].def {
            Def::Cache(c) => self
                .caches
                .1
                .get(*c as usize)
                .copied()
                .flatten()
                .unwrap_or_else(|| panic!("value {at} is cache row {c}, which lies in no record")),
            _ => panic!("value {at} is not a cache row"),
        }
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

    pub(crate) fn decode_plan(&self, id: ValueId) -> &DecodePlan {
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

    /// Reads an attention plan as a [`DecodePlan`] for single-row-per-lane
    /// readout attention (`Dim::Readouts` with [`Self::attends_a_row_a_lane`]),
    /// whether the enclosing window built a decode or prefill slot.
    pub(crate) fn readout_decode_plan(&self, id: ValueId) -> DecodePlan {
        match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Decode(plan)) => *plan,
            Some(StructSlot::Prefill(plan)) => DecodePlan {
                kv_len: plan.kv_len,
                positions: plan.positions,
                request_of_token: plan.request_of_token,
                mask: plan.mask,
                mask_enabled: plan.mask_enabled,
                mask_stride: plan.mask_stride,
            },
            Some(_) => panic!(
                "value {} holds another plan kind, and this op consumes an attention plan",
                id.0
            ),
            None => panic!(
                "value {} holds no plan payload; its plan op has not fired, and the \
                 prepare phase runs first",
                id.0
            ),
        }
    }

    pub(crate) fn prefill_plan(&self, id: ValueId) -> PrefillPlan {
        match &self.structs[self.struct_at(id)] {
            Some(StructSlot::Prefill(plan)) => *plan,
            Some(StructSlot::Decode(d)) => PrefillPlan {
                kv_len: d.kv_len,
                positions: d.positions,
                request_of_token: d.request_of_token,
                mask: d.mask,
                mask_enabled: d.mask_enabled,
                mask_stride: d.mask_stride,
            },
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

impl poem_exec::fire::fallback::Serve for Run<'_> {}
