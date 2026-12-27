#![allow(unsafe_code)]
use crate::kernels_slang::Tensor;
use poem_compiler::Budget;
use poem_exec::feeds::VoxelRows;
use poem_ir::Dtype;

use crate::backend::{Buffer as _, GpuApi};
use crate::error::{Fault, Result};
use crate::store::TableSeat;
use crate::store::kv::{Geometry, Paging};

/// The most bytes a store's 32-bit word offsets address: every input lies
/// at a word `u32` names and runs no further than the last one.
pub const WORD_BYTES: u64 = u32::MAX as u64 * 4;

/// The 32-bit word at byte `bytes` of a laid store: [`Laid::lay`] refuses
/// a store past [`WORD_BYTES`], so every place in one names a word.
fn word_of(bytes: u64) -> u32 {
    u32::try_from(bytes / 4).expect("`Laid::lay` refuses a store past 32-bit words")
}

/// What bounds a voxel ceiling a load fits to memory: the least of one
/// binding of the device (`binding`, which holds a fire's whole inputs
/// store) and what the store's 32-bit word offsets address
/// ([`WORD_BYTES`]), and which of the two it is.
#[must_use]
pub fn voxel_store_limit(binding: u64) -> (u64, &'static str) {
    if binding < WORD_BYTES {
        (binding, "one binding of the device")
    } else {
        (WORD_BYTES, "the inputs store's 32-bit word offsets")
    }
}

/// The refusal of a voxel ceiling a load states (`rows`) whose payload
/// (each of `inputs` at the rows of the classes reading it) is past
/// [`voxel_store_limit`]: by name, with the bytes it asks and the limit.
/// The rows it may state are its own scaled to the limit: each input's grow
/// with the ceiling.
#[must_use]
pub fn voxel_ceiling_refusal(rows: u32, inputs: &[VoxelRows], binding: u64) -> Option<Fault> {
    let (limit, what) = voxel_store_limit(binding);
    let asked = (inputs.iter().map(VoxelRows::bytes)).fold(0, u64::saturating_add);
    (asked > limit).then(|| {
        Fault::Residency(format!(
            "the voxel ceiling this load states, {rows} rows of {} voxel input(s), stages \
             {asked} bytes a fire, past {what}: {limit} bytes; state a ceiling of at most {} rows",
            inputs.len(),
            u128::from(rows) * u128::from(limit) / u128::from(asked)
        ))
    })
}

/// The widest voxel value's rows of a fire holding what each voxel class of
/// `plan` states it reads: the voxels `tokens` tokens are the patches of, or
/// the rows its input states a lane (times the lanes a pass never cut
/// carries); more lanes are more fires. `None` where a class states nothing,
/// or some voxel input refuses no clip past what it states (`made_for(n)`,
/// its makers' largest): what memory holds serves a larger one.
#[must_use]
pub fn stated_voxels(
    trace: &poem_ir::Trace,
    plan: &poem_compiler::CompiledModel,
    tokens: u32,
) -> Option<u32> {
    if !(poem_exec::feeds::voxel_inputs(trace).iter()).all(|seat| refuses_past(trace, seat.id)) {
        return None;
    }
    (poem_exec::feeds::voxel_needs(trace, plan).iter())
        .map(|class| {
            let (n, d) = (plan.voxel_growth.get(class.class).copied()).unwrap_or((1, 1));
            let rows = class.need?.voxels(tokens, 1).saturating_mul(u64::from(n));
            Some(u32::try_from(rows.div_ceil(u64::from(d.max(1)))).unwrap_or(u32::MAX))
        })
        .try_fold(1, |most, rows| Some(most.max(rows?)))
}

/// Whether input `id` refuses a clip past what it states: an exact count is
/// the one size it reads, and one made for its rows (`made_for(n)`, its
/// makers' largest) refuses none.
fn refuses_past(trace: &poem_ir::Trace, id: u32) -> bool {
    let rows = trace.inputs.get(id as usize).and_then(|input| input.rows);
    rows.is_some_and(|rows| {
        matches!(rows, poem_ir::RowCount::Exact(_)) || rows.refused_past().is_some()
    })
}

/// What a fire of a voxel class reads at most, as its program states it
/// ([`stated_classes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatedClass {
    pub class: usize,
    /// The voxel rows it reads: `None` where it states nothing.
    pub reads: Option<u64>,
    /// Its widest voxel value over what it reads.
    pub growth: (u32, u32),
    /// Whether no fire of it can read more: its every input refuses a clip
    /// past what it states, or its voxels are the patches of its tokens.
    pub bounded: bool,
}

/// Each voxel class of `plan` with what one fire of it reads, of `tokens`
/// tokens at most: one lane, or the lanes of a pass never cut.
#[must_use]
pub fn stated_classes(
    trace: &poem_ir::Trace,
    plan: &poem_compiler::CompiledModel,
    tokens: u32,
) -> Vec<StatedClass> {
    // (the program's own, not the plan's, which a carve scales)
    let growth = poem_compiler::arena::voxel_growth(trace, &plan.classes);
    (poem_exec::feeds::voxel_needs(trace, plan).into_iter())
        .map(|class| StatedClass {
            class: class.class,
            reads: class.need.map(|need| need.voxels(tokens, 1)),
            growth: growth.get(class.class).copied().unwrap_or((1, 1)),
            bounded: matches!(class.need, Some(poem_exec::feeds::VoxelNeed::PerToken(..)))
                || (!class.read.is_empty() && class.read.iter().all(|&id| refuses_past(trace, id))),
        })
        .collect()
}

/// `ladder` with each class at the rows it states it reads, grown, where
/// they are fewer than the ladder's: a diffusion UNet of hundreds of
/// channels a latent is not carved at the rows of the pixels its VAE
/// decodes to. A class a larger clip than stated may come to keeps the
/// ladder's rows, unless `pressed` (memory does not hold it there, and a
/// smaller ceiling would take the rows from every class).
#[must_use]
pub fn own_rows(
    ladder: &poem_compiler::VoxelLadder,
    classes: &[StatedClass],
    pressed: bool,
) -> poem_compiler::VoxelLadder {
    let most = ladder.max_voxels;
    let own = |class: &StatedClass| {
        let (n, d) = (u64::from(class.growth.0), u64::from(class.growth.1.max(1)));
        class
            .reads
            .filter(|_| class.bounded || pressed)
            .map(|reads| reads.saturating_mul(n).div_ceil(d).max(1))
            .and_then(|rows| u32::try_from(rows).ok())
            .map_or(most, |rows| rows.min(most))
    };
    if classes.iter().all(|class| own(class) == most) {
        return ladder.clone();
    }
    let len = classes.iter().map(|class| class.class + 1).max();
    let mut rows = vec![0; len.unwrap_or(0)];
    let mut growth = vec![(1, 1); rows.len()];
    for class in classes {
        (rows[class.class], growth[class.class]) = (own(class), class.growth);
    }
    let mut laid = ladder.clone().with_class_rows(rows);
    // A growth of terms past 32 bits is carved rounded up, and may then
    // hold a row fewer than stated: that class keeps the widest rows.
    let carved = poem_compiler::arena::carve_growth(&growth, Some(&laid));
    for class in classes {
        let holds = |(n, d): (u32, u32), rows: u32| {
            u64::from(rows) * u64::from(d.max(1)) / u64::from(n.max(1))
        };
        let own = laid.class_rows[class.class];
        if holds(carved[class.class], laid.max_voxels) < holds(class.growth, own) {
            laid.class_rows[class.class] = laid.max_voxels;
        }
    }
    laid
}

/// The ladder a [`VoxelSearch`] compiles at `rows`: the ladder as fitted
/// (`fitted`) at those rows. Each try comes of the fitted one, not the try
/// before: a ladder at one row clamps its clips to one, which a ladder made
/// wider from it would keep, and its fires of more clips would be refused.
#[must_use]
pub fn voxel_try(
    fitted: Option<&poem_compiler::VoxelLadder>,
    rows: u32,
) -> Option<poem_compiler::VoxelLadder> {
    fitted.map(|ladder| ladder.clone().at(rows))
}

/// What a voxel ceiling fitted to memory is searched down for: its widest
/// token rung feasible, else any rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxelAim {
    Widest,
    Any,
}

/// A compile's reservations at some rows, as [`VoxelSearch::step`] reads
/// them: the widest reservation (span, store or pool against one binding)
/// of its widest token rung and of its least.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoxelMeasure {
    pub rows: u32,
    pub widest: u64,
    pub least: u64,
}

impl VoxelMeasure {
    fn of(&self, aim: VoxelAim) -> u64 {
        match aim {
            VoxelAim::Widest => self.widest,
            VoxelAim::Any => self.least,
        }
    }
}

/// The search a voxel ceiling fitted to memory takes where no rung of it is
/// feasible (its activation span, its inputs store or its pool past what one
/// binding and the pool's segments hold). Each compile costs the model's
/// plan again, so it first compiles at one row: where no rung is feasible
/// even there, nothing serves and the load is refused at once; where the
/// widest rung is not, it aims at the largest rows with any rung feasible,
/// else at the largest whose widest rung is (no token rung lost). Between
/// the rows known to serve and those known not to it steps where a
/// reservation linear in its rows meets the binding, halving the bracket's
/// ratio instead where that lands twice on one side, and stops within
/// [`VoxelSearch::CLOSE`] of the largest. Each [`VoxelSearch::step`] reads
/// how the rows last compiled fared and names the rows to compile at next,
/// or none where it is done.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoxelSearch {
    state: Option<Bracket>,
    done: bool,
    compiles: u32,
}

/// The rows a [`VoxelSearch`] was fitted at, its aim, the most rows known
/// to serve and the least known not to (each as measured), the end the
/// last step moved (`true`: the low) and how many steps in a row moved it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bracket {
    fitted: u32,
    aim: VoxelAim,
    lo: VoxelMeasure,
    hi: VoxelMeasure,
    moved: (bool, u8),
}

impl VoxelSearch {
    /// How near the largest rows that serve a search stops: within this
    /// part of them (1/32).
    pub const CLOSE: u32 = 32;

    /// The rows to compile at next, of `at` (the rows just compiled, with
    /// their reservations): whether their widest rung is feasible and
    /// whether any is, against `binding`. None where the search is not
    /// entered (a rung feasible at the fitted rows) or is done: the rows it
    /// ends at compiled last, the largest that serve, or (none serving even
    /// at one row) one row, whose refusal names the limit.
    pub fn step(
        &mut self,
        at: VoxelMeasure,
        widest_ok: bool,
        any_ok: bool,
        binding: u64,
    ) -> Option<u32> {
        if self.done {
            return None;
        }
        self.compiles += 1;
        let Some(mut bracket) = self.state else {
            if any_ok || at.rows <= 1 {
                self.done = true;
                return None;
            }
            // The fitted rows, measured; one row next.
            self.state = Some(Bracket {
                fitted: at.rows,
                aim: VoxelAim::Widest,
                lo: VoxelMeasure::default(),
                hi: at,
                moved: (false, 0),
            });
            return Some(1);
        };
        if bracket.lo.rows == 0 {
            // One row, measured: nothing serves there, or the aim is set.
            if !any_ok {
                self.done = true;
                return None;
            }
            if !widest_ok {
                bracket.aim = VoxelAim::Any;
            }
            bracket.lo = at;
        } else {
            let serves = match bracket.aim {
                VoxelAim::Widest => widest_ok,
                VoxelAim::Any => any_ok,
            };
            if serves {
                bracket.lo = at;
            } else {
                bracket.hi = at;
            }
            // (once stalled, it stays halving: a reservation that bends
            // once bends again)
            bracket.moved = match bracket.moved {
                (_, streak) if streak >= 2 => (serves, streak),
                (last, streak) if last == serves => (serves, streak.saturating_add(1)),
                _ => (serves, 1),
            };
        }
        self.state = Some(bracket);
        let (lo, hi) = (bracket.lo, bracket.hi);
        let near = lo.of(bracket.aim) >= binding - binding / u64::from(Self::CLOSE);
        if hi.rows - lo.rows <= (hi.rows / Self::CLOSE).max(1) || near {
            self.done = true;
            return (lo.rows != at.rows).then_some(lo.rows);
        }
        Some(self.toward(binding))
    }

    fn toward(&self, binding: u64) -> u32 {
        let b = self.state.expect("a bracket");
        let (lo, hi) = (b.lo, b.hi);
        let (lo_w, hi_w) = (lo.of(b.aim), hi.of(b.aim));
        let target = u128::from(binding - binding / 64);
        let geometric = || {
            let mean = (f64::from(lo.rows.max(1)) * f64::from(hi.rows)).sqrt();
            mean as u32
        };
        let at = if self.stalled() || hi_w <= lo_w {
            geometric()
        } else {
            let per = u128::from(hi_w - lo_w) / u128::from(hi.rows - lo.rows).max(1);
            let past = target.saturating_sub(u128::from(lo_w)) / per.max(1);
            u32::try_from(u128::from(lo.rows) + past).unwrap_or(u32::MAX)
        };
        at.clamp(lo.rows + 1, hi.rows.saturating_sub(1).max(lo.rows + 1))
    }

    /// Whether the last two steps moved one end of the bracket: the
    /// interpolation lands on one side, as where a reservation bends.
    fn stalled(&self) -> bool {
        self.state.is_some_and(|b| b.moved.1 >= 2)
    }

    /// The aim it is on.
    #[must_use]
    pub fn aim(&self) -> VoxelAim {
        self.state.map_or(VoxelAim::Widest, |b| b.aim)
    }

    /// The rows it was fitted at, the aim it ended on, the rows it stopped
    /// at (0 where none served) and the compiles it asked for, once done
    /// and entered.
    #[must_use]
    pub fn ended(&self) -> Option<(u32, VoxelAim, u32, u32)> {
        self.done
            .then_some(self.state)
            .flatten()
            .map(|b| (b.fitted, b.aim, b.lo.rows, self.compiles))
    }
}

/// `n` of `what` as the 32-bit count a kernel reads, or the fire refused
/// by name with the count it asks and the most one holds.
pub(crate) fn count(what: &'static str, n: u64) -> Result<u32> {
    u32::try_from(n).map_err(|_| Fault::Ceiling {
        what,
        need: n,
        have: u64::from(u32::MAX),
    })
}

const ALIGN: u64 = 256;

const AXES: u64 = 3;
/// A patch row's place: `(row, col, rows, cols)`.
const PLACE: u64 = 4;

#[derive(Debug, Clone, Copy)]
pub struct PatchSeat {
    pub rows: u64,

    pub row_bytes: u64,

    pub images: u64,

    pub dtype: Dtype,
}

#[derive(Debug, Clone, Copy)]
pub struct VoxelSeat {
    pub rows: u64,
    pub clips: u64,
    /// The widest voxel input row, in bytes: what a naming lane of a class
    /// reading no voxel input lays. The store lays each input at its own.
    pub row_bytes: u64,
    /// Whether a class reads a token grid: each clip then lays one.
    pub token_grid: bool,
}

#[derive(Debug, Clone)]
struct VoxelAt {
    /// Each voxel input's rectangle, in the order of their ids, and its
    /// first byte: as many rows as the classes reading it carry, at its own
    /// width and element.
    payloads: Vec<(VoxelRows, u64)>,
    grid: u64,
    token_grid: u64,
    slots: u64,
    seat: VoxelSeat,
}

#[derive(Debug, Clone)]
pub struct VoxelHandles {
    /// Each voxel input's rows, by id: its bytes, read at its own width and
    /// element.
    pub payloads: Vec<(u32, Tensor)>,
    pub grid: Tensor,
    pub token_grid: Option<Tensor>,
    /// Each clip's lane's record, its pieces a row.
    pub slots: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct VoxelFire<'a> {
    pub grid: &'a [i32],
    pub token_grid: &'a [i32],
    pub slots: &'a [i32],
    /// Each voxel input's id, in the seat's order, and the rows the host
    /// lays in it (none where a channel feeds it or no lane does).
    pub inputs: &'a [u32],
    pub payloads: &'a [Vec<u8>],
}

pub use poem_exec::feeds::Seat;

#[derive(Debug, Clone, Copy)]
struct SeatAt {
    seat: Seat,
    at: u64,
}

#[derive(Debug, Clone, Copy)]
struct PackingAt {
    group_indptr: u64,
    lane_indptr: u64,
    lane_bounds: u64,
    permutation: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct PackingHandles {
    pub group_indptr: Tensor,
    pub lane_indptr: Tensor,
    pub lane_bounds: Tensor,
    pub permutation: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct PackingFire<'a> {
    pub group_indptr: &'a [i32],
    pub lane_indptr: &'a [i32],
    pub lane_bounds: &'a [[i32; 2]],
    pub permutation: &'a [i32],
}

#[derive(Debug, Clone, Copy)]
struct PatchAt {
    payload: u64,
    segments: u64,
    routes: u64,
    positions: u64,
    grids: u64,
    places: u64,
    runs: u64,
    seat: PatchSeat,
}

#[derive(Debug, Clone, Copy)]
struct TableAt {
    indptr: u64,
    indices: u64,
    last_page_len: u64,
    kv_len: u64,
    write_page: u64,
    write_offset: u64,
}

#[derive(Debug, Clone)]
pub struct Handles {
    pub tokens: Tensor,

    /// Each row's cache row: attention's causal bound (and its window's).
    pub positions: Tensor,

    /// Each row's stated position, what `RuntimeInput::Positions` reads:
    /// the rotation. With mrope the rotation rides its own table and this
    /// holds the cache row.
    pub rotations: Tensor,

    pub readout_rows: Tensor,

    pub windows: u32,

    pub page_tables: Vec<TableHandles>,

    pub slot_ids: Tensor,

    pub slot_of_row: Tensor,

    pub row_valid: Tensor,

    pub adapter_routes: Option<Tensor>,

    /// Each token row's image mark (`inputs.image_marks()`).
    pub image_marks: Option<Tensor>,

    pub request_of_token: Tensor,

    /// The mask plane, bound whole whatever the fire stages: a recorded
    /// fire binds it as one with no mask does.
    pub mask: Tensor,

    /// Two u32 a row (`mask::Staged`'s words): the key the row's columns
    /// start at, `mask::NONE` where it states no mask, and its byte offset.
    pub mask_words: Tensor,

    /// Two i32 a row: the keys `[first, end)` its lane holds for it to read,
    /// staged where an attention of the program is not causal.
    pub spans: Tensor,

    /// An i32 a row: the row's last key, staged where the program reads it.
    pub lasts: Tensor,

    pub patches: Option<PatchHandles>,

    pub mrope_positions: Option<Tensor>,

    pub rs_replay: Option<Tensor>,
    pub rs_commit: Option<Tensor>,
    /// The fire's staged rs table (`crate::kernels_slang::ssm::Carry`), bound at
    /// its room whatever the fire stages: one view for every fire.
    pub rs_carry: Option<Tensor>,
    /// The fire's beam groups' folds' rs table and slot table (§11.3).
    pub rs_folds: Option<(Tensor, Tensor)>,

    pub group_of_lane: Option<Tensor>,
    pub packings: Vec<PackingHandles>,
    pub inputs: Vec<(u32, Tensor)>,
    pub voxels: Option<VoxelHandles>,
    /// The fire's capture table, where a lane of it captures scores.
    pub capture: Option<Tensor>,
    /// Where the load has windowed rows (CONTRACT-BC 19, 21): four ints a
    /// lane (folded, base, first, folded after; `crate::kernels_slang::Ring::lanes`), and the
    /// fold's job table, bound whole (`crate::kernels_slang::attn::ring::fold`).
    pub ring_lanes: Tensor,
    pub ring_jobs: Option<(Tensor, u32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct PatchHandles {
    pub patches: Tensor,

    pub segments: Tensor,

    pub routes: Tensor,

    pub positions: Tensor,

    pub grids: Tensor,

    pub places: Tensor,

    pub runs: Tensor,
}

#[derive(Debug, Clone, Copy)]
pub struct TableHandles {
    pub indptr: Tensor,

    pub indices: Tensor,

    pub last_page_len: Tensor,

    pub kv_len: Tensor,

    pub write_page: Tensor,

    pub write_offset: Tensor,
}

#[derive(Debug, Clone)]
pub struct Fire<'a> {
    pub tokens: &'a [i32],

    pub positions: &'a [i32],

    pub rotations: &'a [i32],

    pub readout_rows: &'a [i32],

    pub windows: &'a [i32],

    pub slot_ids: &'a [i32],

    pub slot_of_row: &'a [i32],

    pub adapter_routes: Option<&'a [i32]>,

    /// Each token row's image mark, where the model reads them.
    pub image_marks: Option<&'a [i32]>,

    pub request_of_token: &'a [i32],

    pub page_tables: &'a [Geometry],

    pub mask: Option<&'a crate::mask::Staged>,

    pub spans: &'a [i32],

    pub lasts: &'a [i32],

    pub patches: Option<PatchFire<'a>>,

    pub mrope_positions: Option<&'a [i32]>,

    pub rs_replay: Option<&'a [i32]>,
    pub rs_commit: Option<&'a [i32]>,
    pub rs_carry: Option<&'a [i32]>,
    /// The beam groups' folds' rs table and slot table, where it folds any.
    pub rs_folds: Option<(&'a [i32], &'a [i32])>,

    pub group_of_lane: &'a [i32],
    pub packings: &'a [PackingFire<'a>],
    pub voxels: Option<VoxelFire<'a>>,
    /// The capture table (`Scored::table`), empty where no lane captures.
    pub capture: &'a [i32],
    /// The windowed rows' lane table and fold jobs ([`crate::ring::Staged`]);
    /// empty where the load has none.
    pub ring_lanes: &'a [i32],
    pub ring_jobs: &'a [i32],
    /// Each ring's geometry the fold table opens with
    /// (`Pools::ring_layers`), as many entries as the load has rings.
    pub ring_layers: &'a [i32],
}

#[derive(Debug, Clone, Copy)]
pub struct PatchFire<'a> {
    pub payload: &'a [u8],

    pub segments: &'a [i32],

    pub routes: &'a [i32],

    pub positions: &'a [i32],

    pub grids: &'a [i32],

    pub places: &'a [i32],

    pub runs: &'a [i32],
}

/// Where a fire's inputs lie in an arm's store, and the store's bytes: a
/// function of the load's fires alone ([`Laid::lay`]), so a load weighs the
/// store against its largest binding before it lays one.
#[derive(Debug, Clone)]
pub struct Laid {
    /// Each input's room, by where it lies: what a dispatch binds over it,
    /// whatever rows a fire brings, so one view of it serves every fire.
    rooms: std::collections::BTreeMap<u64, u64>,
    tokens: u64,
    positions: u64,
    rotations: u64,
    readout_rows: u64,
    windows: u64,
    window_ints: u64,
    row_valid: u64,
    slot_ids: u64,
    slot_of_row: u64,
    /// The units a slot entry holds: a record's pieces.
    pieces: u32,
    adapter_routes: u64,
    image_marks: u64,
    request_of_token: u64,
    mask_planes: u64,
    mask_plane_bytes: u64,
    mask_words: u64,
    spans: u64,
    lasts: u64,
    /// The leading rows whose words state no mask as the store holds them:
    /// a fire stating none rewrites only past them.
    words_none: u32,
    page_tables: Vec<TableAt>,

    patch: Option<PatchAt>,

    mrope: Option<u64>,

    rs_replay: u64,
    rs_commit: u64,
    /// The rs table's place and ints, where the load buffers rs rows.
    rs_carry: Option<(u64, u64)>,
    /// The beam groups' folds' rs table and slot table: each place and its
    /// ints.
    rs_folds: Option<((u64, u64), (u64, u64))>,

    group_of_lane: u64,
    packings: Vec<PackingAt>,
    seats: Vec<SeatAt>,
    voxels: Option<VoxelAt>,
    /// The capture table's ints, laid where the trace captures scores:
    /// `TABLE_INTS` for each of a fire's lanes at most.
    capture: Option<(u64, u64)>,
    /// A fire's beam groups' records and what they read
    /// ([`crate::beam`]).
    beams: Option<BeamRoom>,
    /// The windowed rows' lane table, the fold's table (its rings'
    /// entries, then its jobs) and the most jobs it holds, and its rings,
    /// where the load has windowed rows.
    ring: Option<(u64, u64, u32, u32)>,
    /// The store's bytes.
    total: u64,
}

/// What a load lays a fire's beam groups for (`crate::beam`): the kv
/// planes a page holds and the rs planes an rs page holds, and the frames
/// in flight a freed page waits out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeamFacts {
    pub planes: u32,
    pub rs_planes: u32,
    pub frames: u32,
}

/// A [`BeamRoom`] as [`Laid::lay`] lays it, each part's first word and
/// words in u64 until the store is known to lie within 32-bit words.
#[derive(Debug, Clone, Copy)]
struct BeamWords {
    parents: (u64, u64),
    faults: (u64, u64),
    commons: (u64, u64),
    steps: (u64, u64),
    lists: (u64, u64),
    rs_lists: (u64, u64),
    copies: (u64, u64),
    rs_copies: (u64, u64),
    planes: (u64, u64),
    trans: (u64, u64),
    rs_bases: (u64, u64),
}

impl BeamWords {
    /// As the 32-bit words a beam's kernels read, of a store within them:
    /// each part lies in the store, so its first word and its words do.
    fn room(self) -> BeamRoom {
        let at = |(word, words): (u64, u64)| (word_of(word * 4), word_of(words * 4));
        BeamRoom {
            parents: at(self.parents),
            faults: at(self.faults),
            commons: at(self.commons),
            steps: at(self.steps),
            lists: at(self.lists),
            rs_lists: at(self.rs_lists),
            copies: at(self.copies),
            rs_copies: at(self.rs_copies),
            planes: at(self.planes),
            trans: at(self.trans),
            rs_bases: at(self.rs_bases),
        }
    }
}

/// Where a fire's beam groups' parts lie in the store, each its first u32
/// word (from the store's first byte) and the words laid for it: a fire's
/// most, its lanes all beams of groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BeamRoom {
    /// Each lane's parent (copied from its group's cell ahead of the step),
    /// and each lane's fault word.
    pub parents: (u32, u32),
    pub faults: (u32, u32),
    /// Each group's common slot (§11.3), right past the fault words: a
    /// fire's readout carries both as one run.
    pub commons: (u32, u32),
    /// The records: groups' steps, lanes' list runs (a table each), their
    /// rs list runs, their kv copies and rs copies.
    pub steps: (u32, u32),
    pub lists: (u32, u32),
    pub rs_lists: (u32, u32),
    pub copies: (u32, u32),
    pub rs_copies: (u32, u32),
    /// The kv planes, then the rs planes: two words a plane.
    pub planes: (u32, u32),
    /// Each group's pool pages' ids, and its set's rs entries' units.
    pub trans: (u32, u32),
    pub rs_bases: (u32, u32),
}

#[derive(Debug)]
pub struct Inputs<B: GpuApi> {
    store: B::Buffer,
    laid: Laid,
    /// Staged apart from the store: their size is the groups', not the load's.
    group_masks: Option<B::Buffer>,
    /// Smaller ones it outgrew, kept: an earlier fire may still read them.
    outgrown: Vec<B::Buffer>,
}

#[derive(Debug, Clone, Copy)]
pub struct GroupMaskHandles {
    pub q: poem_ir::Selection,
    pub kv: poem_ir::Selection,
    pub bits: Tensor,
    pub indptr: Tensor,
}

impl Laid {
    /// Lays a fire's inputs for fires of `budget`: where each lies in the
    /// store, and the store's bytes; no one input past `binding`, the most
    /// one reservation of the device binds.
    ///
    /// # Errors
    ///
    /// A store past what its 32-bit word offsets address ([`WORD_BYTES`]),
    /// refused by name with its bytes: its kernels could not name a place
    /// in it.
    #[allow(clippy::too_many_arguments)]
    pub fn lay(
        budget: &Budget,
        paging: Paging,
        page_tables: usize,
        table_pages: u32,
        classes: usize,
        gathered: usize,
        patch: Option<PatchSeat>,
        mrope: bool,
        seats: &[Seat],
        selections: usize,
        voxel: Option<VoxelSeat>,
        voxel_rows: &[VoxelRows],
        pieces: u32,
        capture: bool,
        rs_page_tokens: Option<u32>,
        rings: Option<u32>,
        binding: u64,
        beams: Option<BeamFacts>,
    ) -> Result<Laid> {
        let pieces = pieces.max(1);
        let rows = u64::from(budget.max_tokens);
        let lanes = u64::from(budget.max_lanes);
        // A lane's table holds as many pages as its narrowest list takes.
        let pages = u64::from(budget.max_lanes) * u64::from(paging.pages_per_slot.max(table_pages));

        // A gathered window's rows, positions, rotations, owners and last keys
        // an int a row, its mask entries and its keys' spans two each.
        let per_gathered = 9 * rows + page_tables as u64 * (2 * lanes + (lanes + 1) + pages);
        let window_ints =
            (classes * (classes + 1) / 2 + 1) as u64 * (lanes + 1) + gathered as u64 * per_gathered;

        let mut at = 0u64;
        let mut rooms = std::collections::BTreeMap::new();
        let mut take = |bytes: u64| {
            let here = at;
            // Its room is its bytes in whole words, within the binding the
            // load weighed it against; an input of no bytes lies where the
            // next one does, and has its room.
            let held: &mut u64 = rooms.entry(here).or_default();
            *held = (*held).max(bytes.next_multiple_of(4));
            at += bytes.next_multiple_of(ALIGN);
            here
        };
        let tokens = take(rows * 4);
        let positions = take(rows * 4);
        let rotations = take(rows * 4);
        let readout_rows = take(rows * 4);
        let windows = take(window_ints * 4);
        let row_valid = take(rows);
        let slot_ids = take(lanes * u64::from(pieces) * 4);

        let slot_of_row = take(rows * u64::from(pieces) * 4);

        let adapter_routes = take(rows * 4);
        let image_marks = take(rows * 4);
        let request_of_token = take(rows * 4);

        let context = u64::from(paging.pages_per_slot) * u64::from(paging.page_size);
        // A row's columns run from its lane's boundary to its own key, at
        // most the context; the plane is one binding, its offsets u32.
        let mask_plane_bytes = (rows * context).min(binding).min(u64::from(u32::MAX)) / 4 * 4;
        let mask_planes = take(mask_plane_bytes.max(4));

        let mask_words = take(rows * 8);
        let spans = take(rows * 8);
        let lasts = take(rows * 4);
        let page_tables: Vec<TableAt> = (0..page_tables)
            .map(|_| TableAt {
                indptr: take((lanes + 1) * 4),
                indices: take(pages * 4),
                last_page_len: take(lanes * 4),
                kv_len: take(lanes * 4),
                write_page: take(rows * 4),
                write_offset: take(rows * 4),
            })
            .collect();

        let patch = patch.map(|seat| PatchAt {
            payload: take(seat.rows * seat.row_bytes),
            segments: take((seat.images + 1) * 4),
            routes: take(seat.rows * 4),
            positions: take(seat.rows * AXES * 4),
            grids: take(seat.images * AXES * 4),
            places: take(seat.rows * PLACE * 4),
            runs: take((seat.images + 1) * 4),
            seat,
        });
        let mrope = mrope.then(|| take(rows * AXES * 4));
        let rs_replay = take(lanes * 4);
        let rs_commit = take(lanes * 4);
        // A fire's lanes carry no more buffered rows than its widest
        // bucket's tokens (`engine::fire::rung_holds`, refused past at the
        // stage): the table holds a header a lane, those rows' tokens, and
        // the pages they and the lanes' own rows lie in.
        let rs_carry = rs_page_tokens.map(|tokens| {
            let ints = rs_carry_ints(lanes, rows, tokens);
            (take(ints * 4), ints)
        });
        // A beam group's fold a lane of a table of its own, its rows no more
        // than a fire carries; its record a lane's.
        let rs_folds = rs_page_tokens.map(|tokens| {
            let ints = rs_carry_ints(lanes, rows, tokens);
            let table = (take(ints * 4), ints);
            let slots = lanes * u64::from(pieces);
            (table, (take(slots * 4), slots))
        });
        let group_of_lane = if selections == 0 { 0 } else { take(lanes * 4) };
        let packings: Vec<PackingAt> = (0..selections)
            .map(|_| PackingAt {
                group_indptr: take((lanes + 1) * 4),
                lane_indptr: take((lanes + 1) * 4),
                lane_bounds: take(lanes * 8),
                permutation: take(rows * 4),
            })
            .collect();
        let seats: Vec<SeatAt> = seats
            .iter()
            .map(|seat| {
                let bytes = if seat.per_lane() { lanes } else { rows } * seat.row_bytes();
                SeatAt {
                    seat: *seat,
                    at: take(bytes),
                }
            })
            .collect();
        let voxels = voxel.map(|seat| VoxelAt {
            payloads: (voxel_rows.iter())
                .map(|&input| (input, take(input.bytes())))
                .collect(),
            grid: take(seat.clips * 4 * 4),
            token_grid: if seat.token_grid {
                take(seat.clips * 4 * 4)
            } else {
                0
            },
            slots: take(seat.clips * u64::from(pieces) * 4),
            seat,
        });
        let capture = capture.then(|| {
            let ints = lanes * u64::from(crate::kernels_slang::attn::score::TABLE_INTS);
            (take(ints * 4), ints)
        });
        // A fire's beam groups: each a group of at least one of its lanes,
        // every lane a beam. A group's pool pages staged are at most
        // `B (c + 2) + B F + 1` (BEAM-PAGE-LISTS §3), `c` its column, at
        // most a lane's pages; its set's rs entries cover its pages' slots.
        let beams = beams.map(|facts| {
            use crate::kernels_slang::runtime::beam as kb;
            let tables = page_tables.len() as u64;
            let frames = u64::from(facts.frames.max(1));
            let columns = u64::from(paging.pages_per_slot.max(table_pages)) + 2;
            // The set's rs entries a fire appends to its group's state
            // (§11.1, the state holds the rest): those of the pool pages its
            // step may hand out past what the state holds, a group's at most
            // a page a beam and the frames' and a fire's rows' worth.
            let rs_appends = rs_page_tokens.map_or(0, |tokens| {
                let per_page = u64::from(paging.page_size).div_ceil(u64::from(tokens.max(1)));
                lanes * (frames + 2) * (per_page + 1) + rows.div_ceil(u64::from(tokens.max(1)))
            });
            // (each a first word and its words, as u64 until the store is
            // known to lie within 32-bit words)
            let mut word = |words: u64| (take(words.max(1) * 4) / 4, words);
            let parents = word(lanes);
            let both = word(2 * lanes);
            BeamWords {
                parents,
                faults: (both.0, lanes),
                commons: (both.0 + lanes, lanes),
                steps: word(lanes * u64::from(kb::STEP_WORDS)),
                lists: word(lanes * tables * u64::from(kb::LIST_WORDS)),
                rs_lists: word(if rs_page_tokens.is_some() {
                    lanes * u64::from(kb::RS_LIST_WORDS)
                } else {
                    0
                }),
                copies: word(lanes * u64::from(kb::COPY_WORDS)),
                rs_copies: word(if rs_page_tokens.is_some() {
                    lanes * u64::from(kb::RS_COPY_WORDS)
                } else {
                    0
                }),
                planes: word(2 * u64::from(facts.planes + facts.rs_planes)),
                trans: word(lanes * (columns + frames) + lanes),
                rs_bases: word(rs_appends),
            }
        });
        let ring = rings.map(|rings| {
            let most = crate::ring::most_jobs(budget.max_tokens, budget.max_tokens);
            let lanes_at = take(lanes * (crate::ring::LANE_INTS as u64 + u64::from(pieces)) * 4);
            let layer_ints =
                u64::from(rings) * u64::from(crate::kernels_slang::attn::ring::LAYER_INTS);
            let jobs_at = take((layer_ints + 1 + 4 * u64::from(most)) * 4);
            (lanes_at, jobs_at, most, rings)
        });
        let total = at;
        if total > WORD_BYTES {
            return Err(Fault::Residency(format!(
                "a fire's inputs for this load's budget ({} lanes, {} tokens) lay {total} \
                 bytes, and their kernels name a place in them by a 32-bit word: at most \
                 {WORD_BYTES} bytes",
                budget.max_lanes, budget.max_tokens
            )));
        }
        let beams = beams.map(BeamWords::room);

        Ok(Laid {
            ring,
            rooms,
            total,
            tokens,
            positions,
            rotations,
            readout_rows,
            windows,
            window_ints,
            row_valid,
            slot_ids,
            slot_of_row,
            pieces,
            adapter_routes,
            image_marks,
            request_of_token,
            mask_planes,
            mask_plane_bytes,
            mask_words,
            spans,
            lasts,
            words_none: 0,
            page_tables,
            patch,
            mrope,
            rs_replay,
            rs_commit,
            rs_carry,
            rs_folds,
            group_of_lane,
            packings,
            seats,
            voxels,
            capture,
            beams,
        })
    }

    /// Where a fire's beam groups' parts lie, where the load lays them.
    #[must_use]
    pub fn beams(&self) -> Option<BeamRoom> {
        self.beams
    }

    /// Where page table `table`'s staged indices, write pages and write
    /// offsets lie: their first u32 words in the store.
    #[must_use]
    pub fn table_words(&self, table: usize) -> Option<(u32, u32, u32)> {
        let at = self.page_tables.get(table)?;
        Some((
            word_of(at.indices),
            word_of(at.write_page),
            word_of(at.write_offset),
        ))
    }

    /// Where the beam groups' folds' rs table lies: its first u32 word in
    /// the store.
    #[must_use]
    pub fn rs_folds_word(&self) -> Option<u32> {
        self.rs_folds.map(|((at, _), _)| word_of(at))
    }

    /// The ints the rs table and the folds' table each hold a fire.
    #[must_use]
    pub fn rs_table_ints(&self) -> (u64, u64) {
        (
            self.rs_carry.map_or(0, |(_, ints)| ints),
            self.rs_folds.map_or(0, |((_, ints), _)| ints),
        )
    }

    /// Where the rs table lies: its first u32 word in the store.
    #[must_use]
    pub fn rs_carry_word(&self) -> Option<u32> {
        self.rs_carry.map(|(at, _)| word_of(at))
    }

    /// The store's bytes.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.total
    }

    /// The room laid at byte `at` of the store, which a view of the input
    /// there binds.
    fn room(&self, at: u64) -> Result<u64> {
        self.rooms.get(&at).copied().ok_or_else(|| Fault::Unbound {
            what: format!("an input at byte {at} of the store, where none was laid"),
        })
    }
}

impl<B: GpuApi> Inputs<B> {
    /// An arm's inputs, its store laid at `laid`.
    pub fn reserve(device: &B::Context, laid: Laid) -> Result<Inputs<B>> {
        Ok(Inputs {
            store: B::Buffer::host(device, laid.total, crate::books::owners::INPUTS)?,
            laid,
            group_masks: None,
            outgrown: Vec::new(),
        })
    }

    pub fn stage_group_masks(
        &mut self,
        device: &B::Context,
        handles: &crate::handles::Handles<B>,
        masks: &[(
            poem_ir::Selection,
            poem_ir::Selection,
            poem_exec::fire::GroupMask,
        )],
    ) -> Result<Vec<GroupMaskHandles>> {
        if masks.is_empty() {
            return Ok(Vec::new());
        }
        let mut image: Vec<u8> = Vec::new();
        let mut placed = Vec::with_capacity(masks.len());
        for (_, _, mask) in masks {
            let indptr = image.len();
            image.extend_from_slice(bytes_of(&mask.indptr));
            image.resize(image.len().next_multiple_of(ALIGN as usize), 0);
            let bits = image.len();
            // The kernel reads the bits a word at a time.
            image.extend_from_slice(&mask.bits);
            image.resize(image.len().next_multiple_of(ALIGN as usize), 0);
            placed.push((indptr, bits));
        }
        if self
            .group_masks
            .as_ref()
            .is_none_or(|held| held.bytes() < image.len() as u64)
        {
            let grown = B::Buffer::host(
                device,
                (image.len() as u64).next_power_of_two(),
                crate::books::owners::INPUTS,
            )?;
            if let Some(old) = self.group_masks.replace(grown) {
                self.outgrown.push(old);
            }
        }
        let buffer = self
            .group_masks
            .as_mut()
            .expect("the group mask buffer was just sized");
        buffer.write(0, &image)?;
        let buffer = &*buffer;
        masks
            .iter()
            .zip(placed)
            .map(|((q, kv, mask), (indptr, bits))| {
                let words = mask.bits.len().div_ceil(4).max(1) as u64;
                Ok(GroupMaskHandles {
                    q: *q,
                    kv: *kv,
                    bits: Tensor::new(
                        handles.bind(buffer, bits as u64, words * 4)?,
                        count("mask bytes of a group", words * 4)?,
                        1,
                        Dtype::U8,
                    ),
                    indptr: i32s(
                        handles,
                        buffer,
                        indptr as u64,
                        count("mask offsets of a group", mask.indptr.len() as u64)?,
                        mask.indptr.len() as u64 * 4,
                    )?,
                })
            })
            .collect()
    }

    /// Where the voxel input at `index` of the seat's order lies.
    #[must_use]
    pub fn voxel_payload(&self, index: usize) -> Option<(&B::Buffer, u64)> {
        let (_, first) = self.laid.voxels.as_ref()?.payloads.get(index)?;
        Some((&self.store, *first))
    }

    pub fn write_input(&mut self, at: u64, bytes: &[u8]) -> Result<()> {
        self.store.write(at, bytes)
    }

    #[must_use]
    pub fn store(&self) -> &B::Buffer {
        &self.store
    }

    /// Where its inputs lie.
    #[must_use]
    pub fn laid(&self) -> &Laid {
        &self.laid
    }

    /// Writes `words` from u32 word `at` of the store.
    pub fn write_words(&mut self, at: u32, words: &[u32]) -> Result<()> {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.store.write(u64::from(at) * 4, &bytes)
    }

    #[must_use]
    pub fn seat(&self, id: u32) -> Option<(&B::Buffer, u64)> {
        self.laid
            .seats
            .iter()
            .find(|at| at.seat.id == id)
            .map(|at| (&self.store, at.at))
    }

    #[must_use]
    pub fn patch_element(&self) -> Option<Dtype> {
        self.laid.patch.map(|at| at.seat.dtype)
    }

    /// The store and the offset of row 0's token id, for a token the device
    /// writes in place of the host.
    #[must_use]
    pub fn token_seat(&self) -> (&B::Buffer, u64) {
        (&self.store, self.laid.tokens)
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.store.bytes()
    }

    pub fn write(
        &mut self,
        handles: &crate::handles::Handles<B>,
        fire: &Fire<'_>,
    ) -> Result<Handles> {
        let rows = fire.tokens.len() as u32;
        let lanes = fire.slot_ids.len() as u32 / self.laid.pieces;

        // Whole words, its slot laid at `ALIGN`: a sub-word write would have
        // the device read its last word back first.
        let mut valid = vec![1u8; rows as usize];
        valid.resize(valid.len().next_multiple_of(4), 0);

        self.store.write(self.laid.tokens, bytes_of(fire.tokens))?;
        self.store
            .write(self.laid.positions, bytes_of(fire.positions))?;
        self.store
            .write(self.laid.rotations, bytes_of(fire.rotations))?;
        if fire.readout_rows.len() > rows as usize {
            return Err(Fault::Ceiling {
                what: "readout rows in one fire",
                need: fire.readout_rows.len() as u64,
                have: u64::from(rows),
            });
        }
        self.store
            .write(self.laid.readout_rows, bytes_of(fire.readout_rows))?;
        if fire.windows.len() as u64 > self.laid.window_ints {
            return Err(Fault::Ceiling {
                what: "packed window boundaries",
                need: fire.windows.len() as u64,
                have: self.laid.window_ints,
            });
        }
        self.store
            .write(self.laid.windows, bytes_of(fire.windows))?;
        self.store.write(self.laid.row_valid, &valid)?;
        self.store
            .write(self.laid.slot_ids, bytes_of(fire.slot_ids))?;
        self.store
            .write(self.laid.request_of_token, bytes_of(fire.request_of_token))?;
        self.store
            .write(self.laid.slot_of_row, bytes_of(fire.slot_of_row))?;
        let capture = if fire.capture.is_empty() {
            None
        } else {
            let Some((at, ints)) = self.laid.capture else {
                return Err(Fault::Unbound {
                    what: "the capture table, which this load laid no room for: its trace \
                           captures no scores"
                        .to_string(),
                });
            };
            if fire.capture.len() as u64 > ints {
                return Err(Fault::Ceiling {
                    what: "capture table ints in one fire",
                    need: fire.capture.len() as u64,
                    have: ints,
                });
            }
            self.store.write(at, bytes_of(fire.capture))?;
            Some(i32s(
                handles,
                &self.store,
                at,
                count("captured score ints", fire.capture.len() as u64)?,
                self.laid.room(at)?,
            )?)
        };
        let ring_jobs = match self.laid.ring {
            Some((lanes_at, jobs_at, most, rings)) => {
                let layer_ints =
                    rings as usize * crate::kernels_slang::attn::ring::LAYER_INTS as usize;
                if fire.ring_lanes.len()
                    > (crate::ring::LANE_INTS as u32 + self.laid.pieces) as usize * lanes as usize
                    || fire.ring_jobs.len() > 1 + 4 * most as usize
                    || fire.ring_layers.len() != layer_ints
                {
                    return Err(Fault::Ceiling {
                        what: "ints of a fire's windowed lane and fold tables",
                        need: (fire.ring_lanes.len()
                            + fire.ring_jobs.len()
                            + fire.ring_layers.len()) as u64,
                        have: u64::from(crate::ring::LANE_INTS as u32 + self.laid.pieces)
                            * u64::from(lanes)
                            + layer_ints as u64
                            + 1
                            + 4 * u64::from(most),
                    });
                }
                self.store.write(lanes_at, bytes_of(fire.ring_lanes))?;
                let none = [0i32];
                let jobs = if fire.ring_jobs.is_empty() {
                    &none[..]
                } else {
                    fire.ring_jobs
                };
                self.store.write(jobs_at, bytes_of(fire.ring_layers))?;
                self.store
                    .write(jobs_at + 4 * layer_ints as u64, bytes_of(jobs))?;
                let room = self.laid.room(jobs_at)?;
                Some((
                    i32s(
                        handles,
                        &self.store,
                        jobs_at,
                        count("ring job ints", room / 4)?,
                        room,
                    )?,
                    most,
                ))
            }
            None => None,
        };
        let ring_lanes = match self.laid.ring {
            Some((lanes_at, _, _, _)) => i32s(
                handles,
                &self.store,
                lanes_at,
                ((crate::ring::LANE_INTS as u32 + self.laid.pieces) * lanes).max(1),
                self.laid.room(lanes_at)?,
            )?,
            None => Tensor::new(crate::kernels_slang::ABSENT, 0, 1, Dtype::I32),
        };
        let rs_tables = match (fire.rs_replay, fire.rs_commit) {
            (Some(replay), Some(commit)) => {
                if replay.len() != lanes as usize || commit.len() != lanes as usize {
                    return Err(Fault::Ceiling {
                        what: "recurrent seat tables, one entry per lane",
                        need: replay.len().max(commit.len()) as u64,
                        have: u64::from(lanes),
                    });
                }
                self.store.write(self.laid.rs_replay, bytes_of(replay))?;
                self.store.write(self.laid.rs_commit, bytes_of(commit))?;
                true
            }
            _ => false,
        };
        let rs_carry = match (fire.rs_carry, self.laid.rs_carry) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(Fault::Unbound {
                    what: "the rs table of a fire on a load that buffers no rs rows".to_string(),
                });
            }
            (Some(table), Some((at, ints))) => {
                if table.len() as u64 > ints {
                    return Err(Fault::Ceiling {
                        what: "ints of the staged rs table: lanes' headers, carried tokens \
                               and buffer pages",
                        need: table.len() as u64,
                        have: ints,
                    });
                }
                self.store.write(at, bytes_of(table))?;
                Some(i32s(
                    handles,
                    &self.store,
                    at,
                    count("rs table ints", ints)?,
                    self.laid.room(at)?,
                )?)
            }
        };

        let rs_folds = match (fire.rs_folds, self.laid.rs_folds) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(Fault::Unbound {
                    what: "the beam folds' table of a fire on a load that buffers no rs rows"
                        .to_string(),
                });
            }
            (Some((table, slots)), Some(((table_at, table_ints), (slots_at, slots_ints)))) => {
                if table.len() as u64 > table_ints || slots.len() as u64 > slots_ints {
                    return Err(Fault::Ceiling {
                        what: "ints of the beam groups' folds' tables: their headers, rows, \
                               pages and records",
                        need: (table.len().max(slots.len())) as u64,
                        have: table_ints.min(slots_ints),
                    });
                }
                self.store.write(table_at, bytes_of(table))?;
                self.store.write(slots_at, bytes_of(slots))?;
                Some((
                    i32s(
                        handles,
                        &self.store,
                        table_at,
                        count("rs fold table ints", table_ints)?,
                        self.laid.room(table_at)?,
                    )?,
                    i32s(
                        handles,
                        &self.store,
                        slots_at,
                        count("rs fold slot ints", slots_ints)?,
                        self.laid.room(slots_at)?,
                    )?,
                ))
            }
        };

        let adapter_routes = match fire.adapter_routes {
            None => None,
            Some(routes) => {
                self.store
                    .write(self.laid.adapter_routes, bytes_of(routes))?;
                Some(routes.len() as u32)
            }
        };
        if let Some(marks) = fire.image_marks {
            self.store.write(self.laid.image_marks, bytes_of(marks))?;
        }

        if !fire.spans.is_empty() {
            self.store.write(self.laid.spans, bytes_of(fire.spans))?;
        }
        if !fire.lasts.is_empty() {
            self.store.write(self.laid.lasts, bytes_of(fire.lasts))?;
        }

        match fire.mask {
            None => {
                if rows > self.laid.words_none {
                    let from = self.laid.words_none;
                    let none = crate::mask::none((rows - from) as usize);
                    self.store
                        .write(self.laid.mask_words + u64::from(from) * 8, words_of(&none))?;
                    self.laid.words_none = rows;
                }
            }
            Some(staged) => {
                if staged.bytes.len() as u64 > self.laid.mask_plane_bytes {
                    return Err(Fault::Ceiling {
                        what: "mask plane bytes",
                        need: staged.bytes.len() as u64,
                        have: self.laid.mask_plane_bytes,
                    });
                }
                // Whole words, as `valid` above: the plane's body as it is,
                // its last part-word padded with zeros no row's columns reach.
                let (body, tail) = staged.bytes.split_at(staged.bytes.len() & !3);
                self.store.write(self.laid.mask_planes, body)?;
                if !tail.is_empty() {
                    let mut word = [0u8; 4];
                    word[..tail.len()].copy_from_slice(tail);
                    self.store
                        .write(self.laid.mask_planes + body.len() as u64, &word)?;
                }
                self.store
                    .write(self.laid.mask_words, words_of(&staged.words))?;
                self.laid.words_none = 0;
            }
        }

        let patches = match (fire.patches, self.laid.patch) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(Fault::Ceiling {
                    what: "patch rows against a load that reserved none",
                    need: 1,
                    have: 0,
                });
            }
            (Some(staged), Some(at)) => {
                let seat = at.seat;

                let rows = (staged.payload.len() as u64)
                    .checked_div(seat.row_bytes)
                    .unwrap_or(0);
                for (what, have, ceiling) in [
                    (
                        "patch payload bytes",
                        staged.payload.len() as u64,
                        seat.rows * seat.row_bytes,
                    ),
                    (
                        "patch segments",
                        staged.segments.len() as u64,
                        seat.images + 1,
                    ),
                    ("patch routes", staged.routes.len() as u64, seat.rows),
                    (
                        "patch positions",
                        staged.positions.len() as u64,
                        seat.rows * AXES,
                    ),
                    ("image grids", staged.grids.len() as u64, seat.images * AXES),
                    (
                        "patch places",
                        staged.places.len() as u64,
                        seat.rows * PLACE,
                    ),
                    ("run segments", staged.runs.len() as u64, seat.images + 1),
                ] {
                    if have > ceiling {
                        return Err(Fault::Ceiling {
                            what,
                            need: have,
                            have: ceiling,
                        });
                    }
                }
                self.store.write(at.payload, staged.payload)?;
                self.store.write(at.segments, bytes_of(staged.segments))?;
                self.store.write(at.routes, bytes_of(staged.routes))?;
                self.store.write(at.positions, bytes_of(staged.positions))?;
                self.store.write(at.grids, bytes_of(staged.grids))?;
                self.store.write(at.places, bytes_of(staged.places))?;
                self.store.write(at.runs, bytes_of(staged.runs))?;
                let rows32 = count("patch rows", rows)?;
                let element = poem_compiler::arena::elem_bytes(seat.dtype).unwrap_or(1);
                let width = count(
                    "patch row elements",
                    seat.row_bytes.checked_div(element).unwrap_or(0) as u64,
                )?;
                Some(PatchHandles {
                    patches: Tensor::new(
                        handles.bind(&self.store, at.payload, self.laid.room(at.payload)?)?,
                        rows32,
                        width,
                        seat.dtype,
                    ),
                    segments: i32s(
                        handles,
                        &self.store,
                        at.segments,
                        staged.segments.len() as u32,
                        self.laid.room(at.segments)?,
                    )?,
                    routes: i32s(
                        handles,
                        &self.store,
                        at.routes,
                        staged.routes.len() as u32,
                        self.laid.room(at.routes)?,
                    )?,

                    positions: Tensor::new(
                        handles.bind(&self.store, at.positions, self.laid.room(at.positions)?)?,
                        rows32,
                        AXES as u32,
                        Dtype::I32,
                    ),
                    grids: Tensor::new(
                        handles.bind(&self.store, at.grids, self.laid.room(at.grids)?)?,
                        staged.grids.len() as u32 / AXES as u32,
                        AXES as u32,
                        Dtype::I32,
                    ),
                    places: Tensor::new(
                        handles.bind(&self.store, at.places, self.laid.room(at.places)?)?,
                        staged.places.len() as u32 / PLACE as u32,
                        PLACE as u32,
                        Dtype::I32,
                    ),
                    runs: i32s(
                        handles,
                        &self.store,
                        at.runs,
                        staged.runs.len() as u32,
                        self.laid.room(at.runs)?,
                    )?,
                })
            }
        };

        let mrope_positions = match (fire.mrope_positions, self.laid.mrope) {
            (None, _) | (_, None) => None,
            (Some(triples), Some(at)) => {
                if triples.len() as u64 > u64::from(rows) * AXES {
                    return Err(Fault::Ceiling {
                        what: "trunk rotation triples",
                        need: triples.len() as u64,
                        have: u64::from(rows) * AXES,
                    });
                }
                self.store.write(at, bytes_of(triples))?;
                Some(Tensor::new(
                    handles.bind(&self.store, at, self.laid.room(at)?)?,
                    triples.len() as u32 / AXES as u32,
                    AXES as u32,
                    Dtype::I32,
                ))
            }
        };

        let group_of_lane = if self.laid.packings.is_empty() {
            None
        } else {
            if fire.group_of_lane.len() as u32 > lanes {
                return Err(Fault::Ceiling {
                    what: "group-of-lane entries",
                    need: fire.group_of_lane.len() as u64,
                    have: u64::from(lanes),
                });
            }
            self.store
                .write(self.laid.group_of_lane, bytes_of(fire.group_of_lane))?;
            Some(i32s(
                handles,
                &self.store,
                self.laid.group_of_lane,
                lanes,
                self.laid.room(self.laid.group_of_lane)?,
            )?)
        };
        if fire.packings.len() != self.laid.packings.len() {
            return Err(Fault::Ceiling {
                what: "packing tables against the selections this load carved",
                need: fire.packings.len() as u64,
                have: self.laid.packings.len() as u64,
            });
        }
        let mut packings = Vec::with_capacity(self.laid.packings.len());
        let mut scratch: Vec<i32> = Vec::new();
        for (at, staged) in self.laid.packings.iter().zip(fire.packings) {
            for (what, have, ceiling) in [
                (
                    "group indptr entries",
                    staged.group_indptr.len() as u64,
                    u64::from(lanes) + 1,
                ),
                (
                    "lane indptr entries",
                    staged.lane_indptr.len() as u64,
                    u64::from(lanes) + 1,
                ),
                (
                    "lane bounds by seat",
                    staged.lane_bounds.len() as u64,
                    u64::from(lanes),
                ),
                (
                    "packed row permutation",
                    staged.permutation.len() as u64,
                    u64::from(rows),
                ),
            ] {
                if have > ceiling {
                    return Err(Fault::Ceiling {
                        what,
                        need: have,
                        have: ceiling,
                    });
                }
            }
            csr(&mut scratch, staged.group_indptr, lanes + 1);
            self.store.write(at.group_indptr, bytes_of(&scratch))?;
            csr(&mut scratch, staged.lane_indptr, lanes + 1);
            self.store.write(at.lane_indptr, bytes_of(&scratch))?;
            scratch.clear();
            scratch.extend_from_slice(staged.lane_bounds.as_flattened());
            scratch.resize(lanes as usize * 2, 0);
            self.store.write(at.lane_bounds, bytes_of(&scratch))?;
            rows_table(&mut scratch, staged.permutation, rows);
            self.store.write(at.permutation, bytes_of(&scratch))?;
            packings.push(PackingHandles {
                group_indptr: i32s(
                    handles,
                    &self.store,
                    at.group_indptr,
                    lanes + 1,
                    self.laid.room(at.group_indptr)?,
                )?,
                lane_indptr: i32s(
                    handles,
                    &self.store,
                    at.lane_indptr,
                    lanes + 1,
                    self.laid.room(at.lane_indptr)?,
                )?,
                lane_bounds: entries(
                    handles,
                    &self.store,
                    at.lane_bounds,
                    lanes,
                    2,
                    self.laid.room(at.lane_bounds)?,
                )?,
                permutation: i32s(
                    handles,
                    &self.store,
                    at.permutation,
                    rows,
                    self.laid.room(at.permutation)?,
                )?,
            });
        }
        let mut inputs = Vec::with_capacity(self.laid.seats.len());
        for at in &self.laid.seats {
            let carved = if at.seat.per_lane() { lanes } else { rows };
            inputs.push((
                at.seat.id,
                Tensor::new(
                    handles.bind(&self.store, at.at, self.laid.room(at.at)?)?,
                    carved,
                    at.seat.width,
                    at.seat.dtype,
                ),
            ));
        }

        let voxels = match (fire.voxels, &self.laid.voxels) {
            (None, _) => None,
            (Some(_), None) => {
                return Err(Fault::Ceiling {
                    what: "voxel rows against a load that reserved none",
                    need: 1,
                    have: 0,
                });
            }
            (Some(staged), Some(at)) => {
                let seat = at.seat;
                let clips = (staged.grid.len() / 4) as u64;
                for (what, have, ceiling) in [
                    ("voxel clips", clips, seat.clips),
                    (
                        "voxel inputs",
                        staged.inputs.len().max(staged.payloads.len()) as u64,
                        at.payloads.len() as u64,
                    ),
                    (
                        "voxel token grid",
                        (staged.token_grid.len() / 4) as u64,
                        if seat.token_grid { seat.clips } else { 0 },
                    ),
                    (
                        "voxel clip slots",
                        staged.slots.len() as u64,
                        clips * u64::from(self.laid.pieces),
                    ),
                ] {
                    if have > ceiling {
                        return Err(Fault::Ceiling {
                            what,
                            need: have,
                            have: ceiling,
                        });
                    }
                }
                // (each input's own rectangle, before any is written: the
                // next one's rows lie right past it)
                for (payload, (input, _)) in staged.payloads.iter().zip(&at.payloads) {
                    if payload.len() as u64 > input.bytes() {
                        return Err(Fault::Ceiling {
                            what: "voxel payload bytes of an input, at the rows its classes read",
                            need: payload.len() as u64,
                            have: input.bytes(),
                        });
                    }
                }
                self.store.write(at.grid, bytes_of(staged.grid))?;
                self.store.write(at.slots, bytes_of(staged.slots))?;
                if !staged.token_grid.is_empty() {
                    self.store
                        .write(at.token_grid, bytes_of(staged.token_grid))?;
                }
                let mut payloads = Vec::with_capacity(staged.inputs.len());
                for (k, (&id, &(input, first))) in
                    staged.inputs.iter().zip(&at.payloads).enumerate()
                {
                    if let Some(payload) = staged.payloads.get(k).filter(|p| !p.is_empty()) {
                        self.store.write(first, payload)?;
                    }
                    payloads.push((
                        id,
                        Tensor::new(
                            handles.bind(&self.store, first, self.laid.room(first)?)?,
                            count("voxel rows", input.rows)?,
                            // Its bytes: the input reads them at its own
                            // width and element.
                            count("voxel row bytes", input.input.row_bytes())?,
                            Dtype::U8,
                        ),
                    ));
                }
                let clips32 = count("voxel clips", clips)?;
                Some(VoxelHandles {
                    payloads,
                    grid: Tensor::new(
                        handles.bind(&self.store, at.grid, self.laid.room(at.grid)?)?,
                        clips32,
                        4,
                        Dtype::I32,
                    ),
                    token_grid: if seat.token_grid {
                        Some(Tensor::new(
                            handles.bind(
                                &self.store,
                                at.token_grid,
                                self.laid.room(at.token_grid)?,
                            )?,
                            clips32,
                            4,
                            Dtype::I32,
                        ))
                    } else {
                        None
                    },
                    slots: Tensor::new(
                        handles.bind(&self.store, at.slots, self.laid.room(at.slots)?)?,
                        clips32,
                        self.laid.pieces,
                        Dtype::I32,
                    ),
                })
            }
        };

        let mut page_tables = Vec::with_capacity(self.laid.page_tables.len());
        for (at, geometry) in self.laid.page_tables.iter().zip(fire.page_tables) {
            self.store.write(at.indptr, bytes_of(&geometry.indptr))?;
            self.store.write(at.indices, bytes_of(&geometry.indices))?;
            self.store
                .write(at.last_page_len, bytes_of(&geometry.last_page_len))?;
            self.store.write(at.kv_len, bytes_of(&geometry.kv_len))?;
            self.store
                .write(at.write_page, bytes_of(&geometry.write_page))?;
            self.store
                .write(at.write_offset, bytes_of(&geometry.write_offset))?;
            page_tables.push(TableHandles {
                indptr: i32s(
                    handles,
                    &self.store,
                    at.indptr,
                    lanes + 1,
                    self.laid.room(at.indptr)?,
                )?,
                indices: i32s(
                    handles,
                    &self.store,
                    at.indices,
                    geometry.indices.len() as u32,
                    self.laid.room(at.indices)?,
                )?,
                last_page_len: i32s(
                    handles,
                    &self.store,
                    at.last_page_len,
                    lanes,
                    self.laid.room(at.last_page_len)?,
                )?,
                kv_len: i32s(
                    handles,
                    &self.store,
                    at.kv_len,
                    lanes,
                    self.laid.room(at.kv_len)?,
                )?,
                write_page: u32s(
                    handles,
                    &self.store,
                    at.write_page,
                    rows,
                    self.laid.room(at.write_page)?,
                )?,
                write_offset: u32s(
                    handles,
                    &self.store,
                    at.write_offset,
                    rows,
                    self.laid.room(at.write_offset)?,
                )?,
            });
        }

        Ok(Handles {
            tokens: i32s(
                handles,
                &self.store,
                self.laid.tokens,
                rows,
                self.laid.room(self.laid.tokens)?,
            )?,
            positions: i32s(
                handles,
                &self.store,
                self.laid.positions,
                rows,
                self.laid.room(self.laid.positions)?,
            )?,
            rotations: i32s(
                handles,
                &self.store,
                self.laid.rotations,
                rows,
                self.laid.room(self.laid.rotations)?,
            )?,
            readout_rows: i32s(
                handles,
                &self.store,
                self.laid.readout_rows,
                fire.readout_rows.len().max(1) as u32,
                self.laid.room(self.laid.readout_rows)?,
            )?,

            windows: handles.bind(
                &self.store,
                self.laid.windows,
                self.laid.room(self.laid.windows)?,
            )?,
            page_tables,
            slot_ids: entries(
                handles,
                &self.store,
                self.laid.slot_ids,
                lanes,
                self.laid.pieces,
                self.laid.room(self.laid.slot_ids)?,
            )?,
            slot_of_row: entries(
                handles,
                &self.store,
                self.laid.slot_of_row,
                rows,
                self.laid.pieces,
                self.laid.room(self.laid.slot_of_row)?,
            )?,
            image_marks: match fire.image_marks {
                None => None,
                Some(marks) => Some(i32s(
                    handles,
                    &self.store,
                    self.laid.image_marks,
                    marks.len() as u32,
                    self.laid.room(self.laid.image_marks)?,
                )?),
            },
            adapter_routes: match adapter_routes {
                None => None,
                Some(rows) => Some(i32s(
                    handles,
                    &self.store,
                    self.laid.adapter_routes,
                    rows,
                    self.laid.room(self.laid.adapter_routes)?,
                )?),
            },
            row_valid: Tensor::new(
                handles.bind(
                    &self.store,
                    self.laid.row_valid,
                    self.laid.room(self.laid.row_valid)?,
                )?,
                rows,
                1,
                Dtype::U8,
            ),
            request_of_token: i32s(
                handles,
                &self.store,
                self.laid.request_of_token,
                rows,
                self.laid.room(self.laid.request_of_token)?,
            )?,

            mask: Tensor::new(
                handles.bind(
                    &self.store,
                    self.laid.mask_planes,
                    self.laid.room(self.laid.mask_planes)?,
                )?,
                1,
                count("mask plane bytes", self.laid.mask_plane_bytes.max(4))?,
                Dtype::U8,
            ),
            mask_words: Tensor::new(
                handles.bind(
                    &self.store,
                    self.laid.mask_words,
                    self.laid.room(self.laid.mask_words)?,
                )?,
                rows,
                2,
                Dtype::U32,
            ),
            spans: Tensor::new(
                handles.bind(
                    &self.store,
                    self.laid.spans,
                    self.laid.room(self.laid.spans)?,
                )?,
                rows,
                2,
                Dtype::I32,
            ),
            lasts: i32s(
                handles,
                &self.store,
                self.laid.lasts,
                rows,
                self.laid.room(self.laid.lasts)?,
            )?,
            patches,
            mrope_positions,
            rs_replay: if rs_tables {
                Some(i32s(
                    handles,
                    &self.store,
                    self.laid.rs_replay,
                    lanes,
                    self.laid.room(self.laid.rs_replay)?,
                )?)
            } else {
                None
            },
            rs_commit: if rs_tables {
                Some(i32s(
                    handles,
                    &self.store,
                    self.laid.rs_commit,
                    lanes,
                    self.laid.room(self.laid.rs_commit)?,
                )?)
            } else {
                None
            },
            rs_carry,
            rs_folds,
            group_of_lane,
            packings,
            inputs,
            voxels,
            capture,
            ring_lanes,
            ring_jobs,
        })
    }

    #[must_use]
    pub fn seats(
        &self,
        _handles: &crate::handles::Handles<B>,
        views: &Handles,
        pages: u32,
        rows: u32,
        lanes: u32,
    ) -> crate::store::Seats {
        crate::store::Seats {
            lanes,
            rows,
            pages,
            page_tables: views
                .page_tables
                .iter()
                .map(|table| TableSeat {
                    page_indptr: table.indptr,
                    page_indices: table.indices,
                    last_page_lens: table.last_page_len,
                    row_valid: views.row_valid,
                })
                .collect(),
            slot_ids: views.slot_ids,
            slot_of_row: views.slot_of_row,
            ring_lanes: views.ring_lanes,
        }
    }
}

/// The ints a beam fold's header takes in its table: a lane's of the rs
/// table (`crate::kernels_slang::ssm::CARRY_HEADER`).
pub const FOLD_HEADER: u32 = crate::kernels_slang::ssm::CARRY_HEADER;

/// The ints a fire's staged rs table holds for fires of `lanes` lanes and
/// `rows` tokens over rs pages of `page_tokens`: a header a lane, as many
/// carried tokens as the fire's rows, and the pages those and the lanes' own
/// rows lie in (two partial pages a lane at most).
#[must_use]
pub fn rs_carry_ints(lanes: u64, rows: u64, page_tokens: u32) -> u64 {
    let pages = (2 * rows).div_ceil(u64::from(page_tokens.max(1))) + 2 * lanes;
    lanes * u64::from(crate::kernels_slang::ssm::CARRY_HEADER) + rows + pages
}

fn i32s<B: GpuApi>(
    handles: &crate::handles::Handles<B>,
    store: &B::Buffer,
    at: u64,
    rows: u32,
    bound: u64,
) -> Result<Tensor> {
    let buf = handles.bind(store, at, bound)?;
    Ok(Tensor::new(buf, rows, 1, Dtype::I32))
}

/// `rows` entries of `width` i32 units each: a slot table.
fn entries<B: GpuApi>(
    handles: &crate::handles::Handles<B>,
    store: &B::Buffer,
    at: u64,
    rows: u32,
    width: u32,
    bound: u64,
) -> Result<Tensor> {
    let buf = handles.bind(store, at, bound)?;
    Ok(Tensor::new(buf, rows, width, Dtype::I32))
}

fn u32s<B: GpuApi>(
    handles: &crate::handles::Handles<B>,
    store: &B::Buffer,
    at: u64,
    rows: u32,
    bound: u64,
) -> Result<Tensor> {
    let buf = handles.bind(store, at, bound)?;
    Ok(Tensor::new(buf, rows, 1, Dtype::U32))
}

fn words_of(values: &[u32]) -> &[u8] {
    // SAFETY: a `u32` slice is `size_of_val` initialized bytes with no
    // padding, `u8` has alignment 1, and the result borrows `values`.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    }
}

fn bytes_of(values: &[i32]) -> &[u8] {
    // SAFETY: an `i32` slice is `size_of_val` initialized bytes with no
    // padding, `u8` has alignment 1, and the result borrows `values`.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
    }
}

fn csr(into: &mut Vec<i32>, staged: &[i32], ceiling: u32) {
    into.clear();
    into.extend_from_slice(staged);
    let last = into.last().copied().unwrap_or(0);
    into.resize(ceiling as usize, last);
}

fn rows_table(into: &mut Vec<i32>, staged: &[i32], rows: u32) {
    into.clear();
    into.extend_from_slice(staged);
    into.resize(rows as usize, -1);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fire's inputs laid for 4 lanes of 256 tokens, its beams' room
    /// among them, and `rows` voxel rows of 128 bytes; the device's binding
    /// no bound.
    fn laid(rows: u64) -> Result<Laid> {
        laid_at(256, rows)
    }

    /// [`laid`] for fires of `tokens` tokens: a token rung of the load.
    fn laid_at(tokens: u32, rows: u64) -> Result<Laid> {
        laid_of(tokens, &[of_width(0, 32, rows)])
    }

    /// A voxel input of `rows` rows, `width` f32 each.
    fn of_width(id: u32, width: u32, rows: u64) -> VoxelRows {
        VoxelRows {
            input: poem_exec::feeds::Seat {
                id,
                axis: poem_ir::InputAxis::Voxel,
                width,
                dtype: Dtype::F32,
            },
            rows,
        }
    }

    /// [`laid_at`] of the voxel inputs `voxels`.
    fn laid_of(tokens: u32, voxels: &[VoxelRows]) -> Result<Laid> {
        Laid::lay(
            &Budget::new(4, tokens),
            Paging {
                page_size: 16,
                pages_per_slot: 4,
                slots: 4,
                pages: 16,
                window: None,
            },
            1,
            4,
            1,
            0,
            None,
            false,
            &[],
            0,
            Some(VoxelSeat {
                rows: voxels.iter().map(|input| input.rows).max().unwrap_or(1),
                clips: 1,
                row_bytes: 128,
                token_grid: false,
            }),
            voxels,
            1,
            false,
            None,
            None,
            u64::MAX,
            Some(BeamFacts {
                planes: 2,
                rs_planes: 0,
                frames: 1,
            }),
        )
    }

    /// Haru's voxel inputs each refuse a lane past what they state, and 16
    /// lanes of a live frame of 3,200 samples are the most one fire reads.
    /// One of them made for its rows, refusing none past them, leaves the
    /// ceiling to memory.
    #[test]
    fn a_ceiling_stops_at_what_every_voxel_input_refuses_past() {
        let source = poem::star::Source::dir(poem_compiler::catalog::models_dir());
        let program = poem::star::Program::open(&source, "haru.poem").expect("Haru opens");
        let deploy = poem::star::Deploy {
            parts: vec!["audio".to_string()],
            ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
        };
        let mut trace = poem_compiler::catalog::Deployment::of_target(program, deploy)
            .unwrap_or_else(|why| panic!("{}", why.0))
            .trace(poem_ir::Platform::Vulkan);
        let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(16, 256))
            .with_voxels(poem_compiler::VoxelLadder::new(1 << 20, 16));
        let plan = poem_compiler::compile_axes(&trace, &budgets, &Default::default())
            .unwrap_or_else(|why| panic!("Haru bakes: {why}"));
        assert_eq!(super::stated_voxels(&trace, &plan, 256), Some(16 * 3200));
        let heard = (trace.inputs.iter_mut())
            .find(|input| matches!(input.rows, Some(poem_ir::RowCount::Most(_))))
            .expect("a clip of at most so many samples");
        heard.rows = Some(poem_ir::RowCount::Sized {
            most: 3200,
            of: None,
        });
        assert_eq!(super::stated_voxels(&trace, &plan, 256), None);
    }

    /// Each voxel input's rectangle is its own rows at its own width: a
    /// narrow input of many rows (a picture's pixels) beside a wide one of
    /// few (its patches' features) takes the bytes of both, not the widest
    /// row at the most rows of each.
    #[test]
    fn a_long_narrow_voxel_input_and_a_short_wide_one_each_lie_at_their_own_rows() {
        let (pixels, features) = (of_width(0, 3, 268_324), of_width(1, 4096, 1369));
        assert_eq!((pixels.bytes(), features.bytes()), (3_219_888, 22_429_696));
        let none = laid_of(256, &[]).expect("no voxel input");
        let both = laid_of(256, &[pixels, features]).expect("both lie in one store");
        assert_eq!(
            both.bytes() - none.bytes(),
            pixels.bytes().next_multiple_of(ALIGN) + features.bytes().next_multiple_of(ALIGN)
        );
        let at = both.voxels.as_ref().expect("a voxel seat");
        for &(input, first) in &at.payloads {
            assert_eq!(both.room(first).expect("its room"), input.bytes());
        }
        assert_eq!(
            at.payloads[1].1 - at.payloads[0].1,
            pixels.bytes().next_multiple_of(ALIGN)
        );
    }

    /// SD 1.5's UNet holds hundreds of channels a latent and reads 32,768 of
    /// them (its guided pair at its makers' largest), its VAE 1,048,576
    /// pixels. Its latents are made for their rows and refuse none past
    /// them, so its classes keep one ceiling where memory holds it, and are
    /// carved at their own only where it does not: every size it states
    /// then lies in a tenth of the arena.
    #[test]
    fn a_unet_is_carved_at_its_latents_where_memory_presses() {
        let trace = poem_compiler::catalog::trace_of(
            "sd15",
            Dtype::Bf16,
            Dtype::Bf16,
            poem_ir::Platform::Vulkan,
        );
        let compile = |ladder: &poem_compiler::VoxelLadder| {
            let budgets = poem_compiler::Budgets::of(poem_compiler::Budget::new(4, 4096))
                .with_voxels(ladder.clone());
            poem_compiler::compile_axes(&trace, &budgets, &Default::default())
                .unwrap_or_else(|why| panic!("sd15 compiles: {why}"))
        };
        let one = poem_compiler::VoxelLadder::new(1 << 20, 4);
        let plan = compile(&one);
        let classes = stated_classes(&trace, &plan, 4096);
        assert_eq!(own_rows(&one, &classes, false), one, "one ceiling");
        let own = own_rows(&one, &classes, true);
        assert_eq!((own.max_voxels, own.max_clips), (1 << 20, 4));
        let carved = compile(&own);
        assert!(
            carved.arena.bytes < plan.arena.bytes / 10,
            "{} of {}",
            carved.arena.bytes,
            plan.arena.bytes
        );
        // Each class holds what it states.
        let lanes = poem_exec::feeds::lane_classes(&trace, &carved, &[]);
        let holds: Vec<(u64, u64)> = (classes.iter())
            .map(|class| {
                let holds = lanes.classes[class.class].voxel_rows;
                (class.reads.expect("stated"), holds.expect("voxels"))
            })
            .collect();
        assert_eq!(
            holds,
            [(32_768, 32_768), (16_384, 16_384), (1 << 20, 1 << 20)]
        );
    }

    /// A class that refuses more than it states is carved at it whatever
    /// memory holds; one that states nothing keeps the ladder's rows, as
    /// does one whose carve's growth would hold a row fewer than it states.
    #[test]
    fn a_class_is_carved_at_no_fewer_rows_than_it_states() {
        let class = |class, reads, growth, bounded| StatedClass {
            class,
            reads,
            growth,
            bounded,
        };
        let ladder = poem_compiler::VoxelLadder::new(268_324, 8);
        let at = |classes: &[StatedClass], pressed| own_rows(&ladder, classes, pressed);
        let read = [
            class(1, Some(4096), (1, 1), true),
            class(2, Some(1369), (196, 1), true),
            class(3, Some(1000), (4, 1), false),
            class(5, None, (1, 1), false),
        ];
        assert_eq!(
            at(&read, false).class_rows,
            [0, 4096, 268_324, 268_324, 0, 268_324]
        );
        assert_eq!(
            at(&read, true).class_rows,
            [0, 4096, 268_324, 4000, 0, 268_324]
        );
        // every class of fewer rows takes the fire's ceiling with it
        assert_eq!(at(&read[..1], false).max_voxels, 4096);
        for (reads, growth) in [(16_777_213, (255, 2)), (4_093, (65_521, 3)), (77, (1, 7))] {
            let ladder = poem_compiler::VoxelLadder::new(u32::MAX - 1, 8);
            let classes = [
                class(0, Some(reads), growth, true),
                class(1, None, (1, 1), false),
            ];
            let laid = own_rows(&ladder, &classes, false);
            let (n, d) = poem_compiler::arena::carve_growth(&[growth, (1, 1)], Some(&laid))[0];
            let holds = u64::from(laid.max_voxels) * u64::from(d) / u64::from(n);
            assert!(holds >= reads, "{holds} of {reads} at {growth:?}");
        }
    }

    /// Runs a [`VoxelSearch`] from `fitted` rows whose least rung reserves
    /// `least(rows)` bytes and widest `extra` more, against `binding`: the
    /// rows it ends at (0 where none served) and the compiles it took.
    fn searched(fitted: u32, least: impl Fn(u32) -> u64, extra: u64, binding: u64) -> (u32, u32) {
        let mut search = VoxelSearch::default();
        let mut rows = fitted;
        loop {
            let at = VoxelMeasure {
                rows,
                widest: least(rows) + extra,
                least: least(rows),
            };
            let next = search.step(at, at.widest <= binding, at.least <= binding, binding);
            match next {
                Some(next) => rows = next,
                None => {
                    return search
                        .ended()
                        .map_or((rows, 1), |(_, _, served, compiles)| (served, compiles));
                }
            }
        }
    }

    /// A search's tries each keep the clips the ladder was fitted with,
    /// its one-row try among them: a try made from the try before would
    /// keep the one clip the one-row ladder clamped to (a load of three
    /// clips then refused every fire of more than one).
    #[test]
    fn each_try_of_a_voxel_search_keeps_the_clips_it_was_fitted_with() {
        let fitted = poem_compiler::VoxelLadder {
            max_voxels: 9_975_792,
            buckets: Vec::new(),
            max_clips: 3,
            class_rows: Vec::new(),
        };
        let one = voxel_try(Some(&fitted), 1).expect("a ladder");
        assert_eq!(one.max_clips, 1, "one row holds one clip");
        let wide = voxel_try(Some(&fitted), 3_172_327).expect("a ladder");
        assert_eq!((wide.max_voxels, wide.max_clips), (3_172_327, 3));
        assert_eq!(
            one.clone().at(3_172_327).max_clips,
            1,
            "made from the try before"
        );
        assert!(voxel_try(None, 1).is_none());
    }

    /// A voxel ceiling fitted to memory whose reservation lies past one
    /// binding stops within 1/32 under the largest rows whose widest rung
    /// is feasible, in a few compiles: about linear, from the fitted rows
    /// and one row; bending, halving the bracket's ratio where the line
    /// lands on one side. A fit with a rung feasible is not searched; where
    /// the widest rung is not feasible at one row, the largest with any
    /// rung feasible; where none is at one row, it stops there, two
    /// compiles in, none served.
    #[test]
    fn a_voxel_ceiling_fitted_past_one_binding_stops_at_the_largest_that_lays_a_rung() {
        // Z-Image on an L40S's Vulkan: fitted at 43.5M rows, a span of some
        // 300 bytes a row, three times one 4 GiB binding.
        let binding = 4095u64 << 20;
        let fitted = 43_514_715u32;
        let linear = |rows: u32| (64u64 << 20) + 300 * u64::from(rows);
        let largest = |f: &dyn Fn(u32) -> u64, extra: u64| {
            (1..=fitted)
                .rev()
                .step_by(1 << 10)
                .find(|&r| f(r) + extra <= binding)
                .unwrap()
        };
        let close = |rows: u32, of: u32| rows <= of + (1 << 10) && rows + of / 32 + (1 << 10) >= of;
        let (rows, compiles) = searched(fitted, linear, 0, binding);
        let of = largest(&linear, 0);
        assert!(close(rows, of), "{rows} of {of}");
        assert!(compiles <= 4, "{compiles} compiles");

        // Bending: a reservation quadratic in its rows, and one that jumps.
        let mut worst = compiles;
        let bends: [(&dyn Fn(u32) -> u64, &str); 3] = [
            (&|r| (u64::from(r) * u64::from(r)) / (1 << 18), "quadratic"),
            (
                &|r| {
                    if r > 1 << 20 {
                        8 << 30
                    } else {
                        256 * u64::from(r)
                    }
                },
                "a jump",
            ),
            (
                &|r| 64 * u64::from(r) + (u64::from(r) / 4096).pow(3),
                "cubic",
            ),
        ];
        for (f, what) in bends {
            let (rows, compiles) = searched(fitted, f, 0, binding);
            let of = largest(f, 0);
            assert!(close(rows, of), "{what}: {rows} of {of}");
            worst = worst.max(compiles);
        }
        assert!(worst <= 13, "{worst} compiles at worst");

        // A rung feasible as fitted: kept, one compile.
        assert_eq!(searched(1 << 20, u64::from, 0, binding), (1 << 20, 1));

        // The widest rung never feasible (its tokens alone past the
        // binding): the largest rows with any rung feasible.
        let (rows, _) = searched(fitted, linear, binding, binding);
        let of = largest(&linear, 0);
        assert!(close(rows, of), "{rows} of {of}");

        // Nothing at one row: two compiles, none served.
        assert_eq!(searched(fitted, |_| binding * 2, 0, binding), (0, 2));
    }

    /// Voxel rows staged past 16 GiB are refused by name, with the bytes the
    /// store asks and the most its words address, and a stated ceiling past
    /// the limit with the rows it may state: never a place clamped to the
    /// last word, nor a sum past it.
    #[test]
    fn a_store_past_its_32_bit_words_is_refused_by_name() {
        let rows = (WORD_BYTES / 128) + 1;
        let Err(Fault::Residency(why)) = laid(rows) else {
            panic!("{} rows of 128 bytes lay past 32-bit words", rows);
        };
        assert!(
            why.contains(&format!("at most {WORD_BYTES} bytes")),
            "{why}"
        );
        assert!(why.contains("32-bit word"), "{why}");

        let stated = u32::try_from(rows).unwrap();
        let Some(Fault::Residency(why)) =
            voxel_ceiling_refusal(stated, &[of_width(0, 32, rows)], u64::MAX)
        else {
            panic!("a stated ceiling past the store's words is refused");
        };
        assert!(why.contains(&format!("{stated} rows")), "{why}");
        assert!(why.contains(&format!("{WORD_BYTES} bytes")), "{why}");
        assert!(
            why.contains(&format!("at most {} rows", WORD_BYTES / 128)),
            "{why}"
        );
        assert!(voxel_ceiling_refusal(4096, &[of_width(0, 32, 4096)], u64::MAX).is_none());
        assert_eq!(
            voxel_store_limit(u64::MAX).1,
            "the inputs store's 32-bit word offsets"
        );
        assert_eq!(voxel_store_limit(2 << 30).1, "one binding of the device");
    }
}
