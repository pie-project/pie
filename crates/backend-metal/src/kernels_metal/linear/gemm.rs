use crate::kernels_metal::Tuning;
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tuning::Dense;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, refuse, stated};
use crate::kernels_metal::tensor::Tensor;

pub const TILE_M: u32 = 32;

pub const TILE_N: u32 = 32;

const TILE_ENTRY: &str = "dense_gemm_t_bfloat16_bm_32_bk_32_bn_32";

const TILE_GROUP: [u32; 3] = [32, 2, 2];

const NARROW_M: u32 = 8;

const NARROW_ENTRY: &str = "dense_gemm_t_bfloat16_bm_8_bk_64_bn_32";

const NARROW_GROUP: [u32; 3] = [32, 1, 2];

const VECTOR_ENTRY: &str = "dense_gemv_t_bfloat16";

/// The row tiles over f16 planes, their sums f32 as the bf16 tiles' are.
const TILE_F16_ENTRY: &str = "dense_gemm_t_float16_bm_32_bk_32_bn_32";
const NARROW_F16_ENTRY: &str = "dense_gemm_t_float16_bm_8_bk_64_bn_32";

const KSPLIT_ENTRY: &str = "dense_gemv_t_ksplit_bfloat16";

const KSPLIT_F32_ENTRY: &str = "dense_gemv_t_ksplit_bfloat16_float32";

/// 2 to [`ROWS_MAX`] rows, each weight row read once for every row: a
/// simdgroup a column (wide) or a threadgroup a column (narrow), unrolled
/// for 2, 4 or 8 rows, the power of two at or above the rows.
const ROWS_ENTRY: [&str; 3] = [
    "dense_gemv_t_rows2_bfloat16",
    "dense_gemv_t_rows4_bfloat16",
    "dense_gemv_t_rows8_bfloat16",
];

const KSPLIT_ROWS_ENTRY: [&str; 3] = [
    "dense_gemv_t_ksplit_rows2_bfloat16",
    "dense_gemv_t_ksplit_rows4_bfloat16",
    "dense_gemv_t_ksplit_rows8_bfloat16",
];

/// The most rows the many-row vector forms take.
const ROWS_MAX: u32 = 8;

/// The unrolled form `rows` (2 to [`ROWS_MAX`]) takes: 2, 4 or 8 rows.
fn unrolled(rows: u32) -> usize {
    match rows {
        ..=2 => 0,
        3..=4 => 1,
        _ => 2,
    }
}

const VECTOR_GROUP: u32 = 128;

const KSPLIT_MAX_COLUMNS: u32 = 1024;

const LANES_PER_COLUMN: u32 = 32;

/// Rows below it take the vector forms: one row as it is, a few rows
/// against each weight row read once ([`ROWS_MAX`]). Past it a row tile
/// pads the rows; at 4 rows the tile cost ~2x one row's vector on the M1.
pub const VECTOR_MAX_ROWS: u32 = ROWS_MAX + 1;

const FILE: &str = "linear/gemm.metal";

const LANES_PER_TILE: u32 = 32;

const MPP_FILE: &str = "linear/gemm_mpp.metal";

pub fn matmul(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    act_x_wt(ctx, tuning, "linear.matmul", act, w, y)
}

pub fn lm_head(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    act_x_wt(ctx, tuning, "linear.matmul", act, w, y)
}

/// `act . w^T` for bf16 activations and weights. Past one row the kernel is
/// `kernel.dense`'s pick ([`Tuning::dense`]): the tensor-op tile on a GPU
/// with tensor ops where the profile picks it and the shape fits its tiles,
/// else the few-row vector forms or the simdgroup-matrix row tiles.
/// The first row count of each band the routing of [`act_x_wt`] keeps one
/// kernel over whatever the profile picks, at every shape and on either
/// tier: one row; the few-row forms unrolled for 2, 4 and 8 rows (2; 3-4;
/// 5-8); the tensor-op tile from 8 and its wider column tile past
/// [`MPP_NARROW_ROWS`]; the row tiles past [`VECTOR_MAX_ROWS`] and from
/// [`TILE_M`]. [`row_bands`] adds the row counts where the profile's
/// `kernel.dense` changes its pick. A load builds every pipeline a fire can
/// be routed to by walking each of these row counts its rungs reach beside
/// the rungs' own (a walk of the rungs alone missed the 8-row vector form
/// on a tensor-op GPU, where rows 5-7 take it and the 8-row rung takes the
/// tensor-op tile).
pub const ROW_BANDS: [u32; 8] = [1, 2, 3, 5, 8, VECTOR_MAX_ROWS, TILE_M, MPP_NARROW_ROWS + 1];

/// [`ROW_BANDS`] and every row count past one where `tuning`'s
/// `kernel.dense` may change its pick, ascending: the row counts a load's
/// walk visits beside its rungs.
#[must_use]
pub fn row_bands(tuning: &Tuning) -> Vec<u32> {
    let mut bands: Vec<u32> = ROW_BANDS
        .iter()
        .copied()
        .chain(tuning.dense_row_starts())
        .collect();
    bands.sort_unstable();
    bands.dedup();
    bands
}

/// What [`act_x_wt`] fires for a shape: the kernel and the grid it is
/// launched over. One cascade ([`route`]) the dispatch, a load's walk and a
/// gated unit's forms ([`matmul_glu`]) all route by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Route {
    /// f32 columns, a threadgroup each.
    KsplitF32,
    /// One row, a threadgroup a column.
    Ksplit,
    /// One row, a simdgroup a column.
    Vector,
    /// A few rows, unrolled for [`ROWS_UNROLLED`]`[at]`, a threadgroup a column.
    KsplitRows(usize),
    /// A few rows, unrolled for [`ROWS_UNROLLED`]`[at]`, a simdgroup a column.
    Rows(usize),
    /// The thin tensor-op blocks of a decode batch.
    Thin(Thin),
    /// The tensor-op tile, `bm` x `bn`.
    Mpp { bm: u32, bn: u32 },
    /// The simdgroup-matrix row tile below [`TILE_M`] rows.
    Narrow,
    /// The simdgroup-matrix row tile.
    Tile,
}

/// The rows each unrolled few-row form ([`Route::Rows`], [`Route::KsplitRows`]) takes.
const ROWS_UNROLLED: [u32; 3] = [2, 4, 8];

/// The simdgroups of a tensor-op tile's threadgroup.
const MPP_SIMDGROUPS: u32 = 4;

/// The contraction step of [`TILE_ENTRY`] and of [`NARROW_ENTRY`].
const TILE_K: u32 = 32;
const NARROW_K: u32 = 64;

impl Route {
    /// The kernel's entry point.
    #[must_use]
    pub fn entry(self) -> String {
        match self {
            Route::KsplitF32 => KSPLIT_F32_ENTRY.to_string(),
            Route::Ksplit => KSPLIT_ENTRY.to_string(),
            Route::Vector => VECTOR_ENTRY.to_string(),
            Route::KsplitRows(at) => KSPLIT_ROWS_ENTRY[at].to_string(),
            Route::Rows(at) => ROWS_ENTRY[at].to_string(),
            Route::Thin(thin) => thin.entry(),
            Route::Mpp { bm, bn } => format!("dense_gemm_mpp_m{bm}_n{bn}_s{MPP_SIMDGROUPS}"),
            Route::Narrow => NARROW_ENTRY.to_string(),
            Route::Tile => TILE_ENTRY.to_string(),
        }
    }

    /// The fire that builds the kernel: what the dispatch takes, and what a
    /// load's walk must have built.
    #[must_use]
    pub fn fire(self) -> Fire {
        match self {
            Route::Thin(thin) => thin.fire(BF16),
            Route::Mpp { bm, bn } => mpp_fire(bm, bn, MPP_SIMDGROUPS, BF16),
            Route::KsplitF32 => Fire::at(FILE, KSPLIT_F32_ENTRY),
            Route::Ksplit => Fire::at(FILE, KSPLIT_ENTRY),
            Route::Vector => Fire::at(FILE, VECTOR_ENTRY),
            Route::KsplitRows(at) => Fire::at(FILE, KSPLIT_ROWS_ENTRY[at]),
            Route::Rows(at) => Fire::at(FILE, ROWS_ENTRY[at]),
            Route::Narrow => Fire::at(FILE, NARROW_ENTRY),
            Route::Tile => Fire::at(FILE, TILE_ENTRY),
        }
    }

    /// The fire landing, in this route's form, the gated unit (`glu_unit.h`'s
    /// activation `form`) of the `[gate | up]` product it routes: each is
    /// stamped per activation from the product's own form. `None` for f32
    /// columns, which no unit lands.
    #[must_use]
    pub fn glu_fire(self, form: u32) -> Option<Fire> {
        let symbol = crate::kernels_metal::linear::qmm::symbol;
        let name = symbol(&format!("{}_glu{form}", self.entry()));
        let b = GATE_UP_BLOCK;
        let (file, stamp) = match self {
            Route::KsplitF32 => return None,
            Route::Ksplit => (
                GLU_FILE,
                format!("PIE_GLU_GEMV_KSPLIT_POINT(\"{name}\",{b},{form})"),
            ),
            Route::Vector => (
                GLU_FILE,
                format!("PIE_GLU_GEMV_POINT(\"{name}\",{VECTOR_SIMDGROUPS},{b},{form})"),
            ),
            Route::KsplitRows(at) => (
                GLU_FILE,
                format!(
                    "PIE_GLU_GEMV_KSPLIT_ROWS_POINT(\"{name}\",{},{b},{form})",
                    ROWS_UNROLLED[at]
                ),
            ),
            Route::Rows(at) => (
                GLU_FILE,
                format!(
                    "PIE_GLU_GEMV_ROWS_POINT(\"{name}\",{},{VECTOR_SIMDGROUPS},{b},{form})",
                    ROWS_UNROLLED[at]
                ),
            ),
            Route::Thin(thin) => (
                GLU_MPP_FILE,
                format!(
                    "PIE_GLU_THIN_POINT(\"{name}\",{},{},{},{},{b},{form})",
                    thin.um, thin.un, thin.sn, thin.ks
                ),
            ),
            Route::Mpp { bm, bn } => (
                GLU_MPP_FILE,
                format!("PIE_GLU_MPP_POINT(\"{name}\",{bm},{bn},{b},{form})"),
            ),
            Route::Narrow => (
                GLU_FILE,
                format!(
                    "PIE_GLU_GEMM_POINT(\"{name}\",{NARROW_M},{NARROW_K},{TILE_N},{},{},{b},{form})",
                    NARROW_GROUP[1], NARROW_GROUP[2]
                ),
            ),
            Route::Tile => (
                GLU_FILE,
                format!(
                    "PIE_GLU_GEMM_POINT(\"{name}\",{TILE_M},{TILE_K},{TILE_N},{},{},{b},{form})",
                    TILE_GROUP[1], TILE_GROUP[2]
                ),
            ),
        };
        Some(Fire::at(file, name).stamp(symbol(&stamp)))
    }

    /// The grid the kernel lands `rows` rows into `columns` columns over.
    fn grid(self, op: &'static str, rows: u32, columns: u32) -> Result<Grid, Error> {
        match self {
            Route::KsplitF32 | Route::Ksplit => ksplit_grid(op, rows, columns),
            Route::KsplitRows(_) => ksplit_grid(op, 1, columns),
            Route::Vector => vector_grid(op, rows, columns),
            Route::Rows(_) => vector_grid(op, 1, columns),
            Route::Thin(thin) => {
                let groups = rows.div_ceil(16 * thin.um) * (columns / (16 * thin.un * thin.sn));
                let threads = 32 * thin.sn * thin.ks;
                Ok(Grid::of([threads * groups, 1, 1], [threads, 1, 1]))
            }
            Route::Mpp { bm, bn } => Ok(Grid::of(
                [32 * MPP_SIMDGROUPS * (columns / bn), rows.div_ceil(bm), 1],
                [32 * MPP_SIMDGROUPS, 1, 1],
            )),
            Route::Narrow => tile_grid(op, rows, columns, NARROW_M, NARROW_GROUP),
            Route::Tile => tile_grid(op, rows, columns, TILE_M, TILE_GROUP),
        }
    }

    /// Whether a gated unit's form of this route launches over the unit's
    /// columns (a threadgroup lands one from its gate and up rows) rather
    /// than over the product's stored rows.
    fn per_unit_column(self) -> bool {
        matches!(self, Route::Ksplit | Route::KsplitRows(_))
    }
}

/// The kernel [`act_x_wt`] fires for `rows` rows into `columns` columns
/// over `contraction` (`f32_out`: f32 columns).
#[must_use]
pub fn route(tuning: &Tuning, rows: u32, columns: u32, contraction: u32, f32_out: bool) -> Route {
    if f32_out {
        Route::KsplitF32
    } else if rows == 1 && columns <= KSPLIT_MAX_COLUMNS {
        Route::Ksplit
    } else if rows == 1 {
        Route::Vector
    } else if few_rows(tuning, rows, columns, contraction) && columns <= KSPLIT_MAX_COLUMNS {
        Route::KsplitRows(unrolled(rows))
    } else if few_rows(tuning, rows, columns, contraction) {
        Route::Rows(unrolled(rows))
    } else if let Some(thin) = thin_fit(tuning, rows, columns, contraction) {
        Route::Thin(thin)
    } else if let Some((bm, bn)) = mpp_fit(tuning, rows, columns, contraction) {
        Route::Mpp { bm, bn }
    } else if rows < TILE_M {
        Route::Narrow
    } else {
        Route::Tile
    }
}
thread_local! {
    /// The shapes [`act_x_wt`] dispatched on this thread since
    /// [`record_shapes`] started recording, `(columns, contraction, f32
    /// columns)` and the most rows each took; `None` while not recording
    /// (serving: one borrow a matmul). Per thread, not per process: a load
    /// walks on its own thread, so two loads walking at once keep their own.
    static RECORDED: std::cell::RefCell<Option<Recorded>> = const { std::cell::RefCell::new(None) };
}

/// Recorded shapes, `(columns, contraction, what lands)`, to the most rows
/// each took.
type Recorded = std::collections::BTreeMap<(u32, u32, Out), u32>;

/// What a dense product lands: its own columns as bf16 or as f32, or the
/// gated unit of a `[gate | up]` product, `columns` its unit's columns and
/// the activation [`Glu::form`] ([`matmul_glu`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Out {
    Bf16,
    F32,
    Glu(u32),
    /// A bf16 product whose only reader splits its rows at this column:
    /// landed in the two halves where [`split_lands`], else the product
    /// as it is and the split's copy after it.
    Split(u32),
}

/// Starts (`true`) or stops (`false`) keeping every shape [`act_x_wt`]
/// dispatches on this thread, and returns what was kept since the last
/// start, `(columns, contraction, what lands, most rows)`: what a load's
/// walk checks the kernels it built against ([`route_of`] at every row
/// count up to the most).
pub fn record_shapes(on: bool) -> Vec<(u32, u32, Out, u32)> {
    RECORDED.with(|recorded| {
        let kept = recorded.replace(on.then(std::collections::BTreeMap::new));
        kept.unwrap_or_default()
            .into_iter()
            .map(|((columns, contraction, out), rows)| (columns, contraction, out, rows))
            .collect()
    })
}

/// Records a dense bf16 matmul shape when pipeline warm-up shape recording is active.
pub(crate) fn note_shape(rows: u32, columns: u32, contraction: u32, f32_out: bool) {
    note(
        rows,
        columns,
        contraction,
        if f32_out { Out::F32 } else { Out::Bf16 },
    );
}

fn note(rows: u32, columns: u32, contraction: u32, out: Out) {
    RECORDED.with(|recorded| {
        if let Some(recorded) = recorded.borrow_mut().as_mut() {
            let most = recorded.entry((columns, contraction, out)).or_insert(0);
            *most = (*most).max(rows);
        }
    });
}

/// Whether `tuning` picks the few-row vector forms for this dense bf16 matmul.
#[must_use]
pub(crate) fn uses_few_rows(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> bool {
    few_rows(tuning, rows, columns, contraction)
}

/// Whether `tuning` picks the MPP tensor-op tile for this dense bf16 matmul.
#[must_use]
pub(crate) fn uses_mpp(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> bool {
    mpp_fit(tuning, rows, columns, contraction).is_some()
}

pub fn act_x_wt(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    act: Tensor,
    w: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    let half = dtype_dispatch!(op, act.dtype, { Bf16 => false, F16 => true });
    let (rows, columns, contraction) = extent(op, act, y)?;
    if rows == 0 {
        return Ok(());
    }
    let fire = if half {
        fire_f16(tuning, op, [w, y], rows, columns, contraction)?
    } else {
        if w.dtype != dtype::Dtype::Bf16 {
            return Err(Error::DtypeUnsupported { op, dtype: w.dtype });
        }
        let f32_out = y.dtype == dtype::Dtype::F32;
        note_shape(rows, columns, contraction, f32_out);
        let routed = route(tuning, rows, columns, contraction, f32_out);
        routed.fire().apply(routed.grid(op, rows, columns)?)
    };
    ctx.fire(
        fire,
        &[
            act.arg(),
            w.arg(),
            y.arg_mut(),
            stated(op, rows)?.arg(),
            stated(op, columns)?.arg(),
            stated(op, contraction)?.arg(),
        ],
    )
}

/// The fire of a product over f16 planes: the tensor-op blocks where bf16's
/// takes them ([`route`]), else a row tile, fewer rows than it holds padded.
fn fire_f16(
    tuning: &Tuning,
    op: &'static str,
    planes: [Tensor; 2],
    rows: u32,
    columns: u32,
    contraction: u32,
) -> Result<Fire, Error> {
    if let Some(t) = planes.into_iter().find(|t| t.dtype != dtype::Dtype::F16) {
        return Err(Error::DtypeUnsupported { op, dtype: t.dtype });
    }
    let routed = route(tuning, rows, columns, contraction, false);
    let tensor_op = match routed {
        Route::Thin(thin) => Some(thin.fire(F16)),
        Route::Mpp { bm, bn } => Some(mpp_fire(bm, bn, MPP_SIMDGROUPS, F16)),
        _ => None,
    };
    if let Some(fire) = tensor_op {
        return Ok(fire.apply(routed.grid(op, rows, columns)?));
    }
    let (entry, tile, group) = if rows < TILE_M {
        (NARROW_F16_ENTRY, NARROW_M, NARROW_GROUP)
    } else {
        (TILE_F16_ENTRY, TILE_M, TILE_GROUP)
    };
    Ok(Fire::at(FILE, entry).apply(tile_grid(op, rows, columns, tile, group)?))
}

/// The tensor-op tile's rows where the columns are not whole 128-wide tiles
/// past [`MPP_NARROW_ROWS`] rows (those to it take the thin blocks): the
/// rows past a tail are masked.
const MPP_M: u32 = 32;

/// Rows up to which the tensor-op rung lands a decode batch's thin blocks
/// ([`thin_fit`]): a decode-sized matmul reads its weight once whatever its
/// rows, and small blocks over many threadgroups keep that read in flight.
///
/// The pipelines a shape takes change only at 4, 8 and here, and a load's
/// rung walk builds a fire's at each rung's rows: it covers every band while
/// the ladder has a rung in `8..=64` and one past 64, as powers of two from
/// 1 do. A ladder that stops at or below 64 rows is covered as well, for no
/// fire's rows pass it; one that skips `8..=64` while live rows land there
/// is not, and would meet a pipeline the walk did not build.
const MPP_NARROW_ROWS: u32 = 64;

/// The tensor-op tile `rows` rows into `columns` columns over `contraction`
/// take, where the GPU has tensor ops and the shape fits it.
/// The rows a dense matmul of `rows` rows computes, by the tile `act_x_wt`
/// takes at that shape: the vector forms each row as it is, a row tile
/// pads `rows` to its height. What a load weighs a rung's matmul rows by.
#[must_use]
pub fn rows_computed(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> u32 {
    if rows == 1 || few_rows(tuning, rows, columns, contraction) {
        rows
    } else if let Some(thin) = thin_fit(tuning, rows, columns, contraction) {
        rows.next_multiple_of(16 * thin.um)
    } else if let Some((bm, _)) = mpp_fit(tuning, rows, columns, contraction) {
        rows.next_multiple_of(bm.max(1))
    } else if rows < TILE_M {
        rows.next_multiple_of(NARROW_M)
    } else {
        rows.next_multiple_of(TILE_M)
    }
}

/// Whether `rows` (past one) take the few-row vector forms: where
/// `kernel.dense` picks them (up to [`ROWS_MAX`] rows).
fn few_rows(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> bool {
    rows > 1 && tuning.dense(rows, columns, contraction) == Dense::Rows
}

/// The tensor-op tile's `(row tile, column tile)`, where `kernel.dense`
/// picks it for `rows` rows (past one) at this shape on this GPU.
/// Past [`MPP_NARROW_ROWS`] rows, where the columns are whole 128-wide tiles,
/// the tile is [`MPP_WIDE_M`] x 128: on an M5 Max a 5122-row prompt over
/// Qwen3-8B's layer shapes runs at 60-64 TFLOPS on it, 54-60 on the 32-row
/// tile (its down projection: 8.6 ms against 9.5).
fn mpp_fit(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> Option<(u32, u32)> {
    let tile = if rows <= MPP_NARROW_ROWS || !columns.is_multiple_of(128) {
        (MPP_M, 64)
    } else {
        (MPP_WIDE_M, 128)
    };
    (rows > 1 && tuning.dense(rows, columns, contraction) == Dense::Mpp).then_some(tile)
}

/// The tensor-op tile's rows past [`MPP_NARROW_ROWS`] rows, over 128-wide
/// column tiles.
const MPP_WIDE_M: u32 = 64;

/// The element of a tensor-op kernel's rows, weight and answer: how its
/// entry's name ends, and Metal's word for it.
#[derive(Clone, Copy)]
pub(crate) struct Element {
    pub suffix: &'static str,
    pub name: &'static str,
}

pub(crate) const BF16: Element = Element {
    suffix: "",
    name: "bfloat",
};

pub(crate) const F16: Element = Element {
    suffix: "_f16",
    name: "half",
};

/// The thin tensor-op matmul (`dense_gemm_thin`): each simdgroup a `16 um` x
/// `16 un` block over a `ks`-th of the contraction, `sn` column blocks a
/// threadgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Thin {
    um: u32,
    un: u32,
    sn: u32,
    ks: u32,
}

impl Thin {
    fn entry(self) -> String {
        format!(
            "dense_gemm_thin_um{}_un{}_sn{}_ks{}",
            self.um, self.un, self.sn, self.ks
        )
    }

    fn fire(self, element: Element) -> Fire {
        let Element { suffix, name } = element;
        let entry = format!("{}{suffix}", self.entry());
        let entry = crate::kernels_metal::linear::qmm::symbol(&entry);
        let stamp = crate::kernels_metal::linear::qmm::symbol(&format!(
            "PIE_DENSE_THIN_POINT(\"{entry}\",{name},{},{},{},{})",
            self.um, self.un, self.sn, self.ks
        ));
        Fire::at(MPP_FILE, entry).stamp(stamp)
    }
}

/// The thin matmul's blocks: 32x32 a simdgroup, four simdgroups a threadgroup
/// splitting the contraction. On an M5 Max over 8B-class layer shapes at 8 to
/// 64 rows it streams the weight at 470-560 GB/s where the 32-row tile reads
/// it at 290-400 (Qwen3-8B's gate-up at 32 rows: 361 us against 559).
const THIN: Thin = Thin {
    um: 2,
    un: 2,
    sn: 1,
    ks: 4,
};

/// The rows of each half a gated unit's tile reads of a `[gate | up]` weight
/// stored interleaved (`poem_ir::ParamLayout::GateUpBlocks`): half the rows
/// one simdgroup of the thin block reads, `16 UN`, so each simdgroup's run
/// over contiguous stored rows is one gate block and its up block, as the
/// product's run is. The Metal catalog's `fused.matmul_glu` pattern states it
/// (`gate_up_block`); every unit form's run is a whole number of `2` of it.
pub const GATE_UP_BLOCK: u32 = 16 * THIN.un / 2;

/// The thin tensor-op matmul's blocks, where the tensor-op rung holds this
/// shape and its rows are a decode batch's ([`MPP_NARROW_ROWS`] or fewer).
fn thin_fit(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> Option<Thin> {
    (rows <= MPP_NARROW_ROWS
        && columns.is_multiple_of(16 * THIN.un * THIN.sn)
        && mpp_fit(tuning, rows, columns, contraction).is_some())
    .then_some(THIN)
}

/// The tensor-op tile's pipeline for a `bm` x `bn` tile over `simdgroups`
/// simdgroups: what [`mpp`] fires and a load's walk builds.
fn mpp_fire(bm: u32, bn: u32, simdgroups: u32, element: Element) -> Fire {
    let Element { suffix, name } = element;
    let entry = crate::kernels_metal::linear::qmm::symbol(&format!(
        "dense_gemm_mpp_m{bm}_n{bn}_s{simdgroups}{suffix}"
    ));
    let stamp = crate::kernels_metal::linear::qmm::symbol(&format!(
        "PIE_DENSE_MPP_POINT(\"{entry}\",{name},{bm},{bn},{simdgroups})"
    ));
    Fire::at(MPP_FILE, entry).stamp(stamp)
}

/// A gated unit's activation, as `glu_packed.metal`'s launches land it over
/// a packed `[gate | up]` plane: what [`matmul_glu`] applies to each gate and
/// up column pair in place of writing them (`glu_unit.h`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Glu {
    /// `silu(gate) . up`.
    Swiglu,
    /// The same, gate and up clamped at `limit`.
    SwigluClamp { limit: f32 },
    /// `gate . sigmoid(alpha . gate) . (up + 1)`, gate and up clamped at
    /// `limit` (the largest finite f32 where the model states none, as the
    /// packed launch takes it).
    SwigluAlpha { alpha: f32, limit: f32 },
    /// `gelu_tanh(gate) . up`.
    GegluTanh,
    /// `situ_beta(gate) . up`, up capped at `up_cap` where it is past 0.
    Situ { beta: f32, up_cap: f32 },
}

impl Glu {
    /// The unit `act` clamped at `limit` lands, where a packed launch lands
    /// it; `None` where none does.
    #[must_use]
    pub fn of(act: poem_ir::GluAct, limit: Option<f32>) -> Option<Self> {
        use poem_ir::GluAct;
        Some(match (act, limit) {
            (GluAct::Swiglu, None) => Self::Swiglu,
            (GluAct::Swiglu, Some(limit)) => Self::SwigluClamp { limit },
            (GluAct::SwigluAlpha { alpha }, limit) => Self::SwigluAlpha {
                alpha,
                limit: limit.unwrap_or(f32::MAX),
            },
            (GluAct::GegluTanh, None) => Self::GegluTanh,
            (GluAct::Situ { beta, up_cap }, None) => Self::Situ {
                beta,
                up_cap: up_cap.unwrap_or(0.0),
            },
            _ => return None,
        })
    }

    /// The activation's number in `glu_unit.h` (its kernels' `G`).
    #[must_use]
    pub const fn form(self) -> u32 {
        match self {
            Self::Swiglu => 0,
            Self::SwigluClamp { .. } => 1,
            Self::SwigluAlpha { .. } => 2,
            Self::GegluTanh => 3,
            Self::Situ { .. } => 4,
        }
    }

    /// `glu_unit.h`'s `p0`, `p1`, `p2`.
    const fn params(self) -> [f32; 3] {
        match self {
            Self::Swiglu | Self::GegluTanh => [0.0; 3],
            Self::SwigluClamp { limit } => [limit, 0.0, 0.0],
            Self::SwigluAlpha { alpha, limit } => [limit, alpha, 0.0],
            Self::Situ { beta, up_cap } => [0.0, beta, up_cap],
        }
    }
}

const GLU_FILE: &str = "linear/gemm_glu.metal";

/// The simdgroups of a vector form's threadgroup ([`vector_grid`]'s), which
/// a unit's vector forms pair their gate and up rows within.
const VECTOR_SIMDGROUPS: u32 = VECTOR_GROUP / LANES_PER_COLUMN;

const GLU_MPP_FILE: &str = "linear/gemm_glu_mpp.metal";

/// The fire landing a product of `rows` rows into `columns` columns over
/// `contraction` as `out` says they land: a gated unit's is the `[gate |
/// up]` product's own route ([`route`] at twice the unit's columns, as the
/// unfused product takes it) in its unit form. `None` where no kernel lands it.
#[must_use]
pub fn route_of(
    tuning: &Tuning,
    rows: u32,
    columns: u32,
    contraction: u32,
    out: Out,
) -> Option<Fire> {
    match out {
        Out::Bf16 => Some(route(tuning, rows, columns, contraction, false).fire()),
        Out::F32 => Some(route(tuning, rows, columns, contraction, true).fire()),
        Out::Glu(form) => {
            route(tuning, rows, columns.saturating_mul(2), contraction, false).glu_fire(form)
        }
        Out::Split(cut) => Some(match split_lands(tuning, rows, columns, contraction, cut) {
            Some((bm, bn)) => mpp_split_fire(bm, bn, MPP_SIMDGROUPS),
            None => route(tuning, rows, columns, contraction, false).fire(),
        }),
    }
}

/// The tensor-op tile, `(row tile, column tile)`, that lands a bf16 product
/// of `rows` rows into `columns` columns over `contraction` split at column
/// `cut` straight into the split's two halves: where the product routes to
/// the tile ([`Route::Mpp`]) and every boundary of the two segments (its
/// start, `cut` and its end) is a whole column tile, so each threadgroup's
/// tile lands in one half whole. `None` elsewhere: the product lands as it
/// is and the split copies its halves.
#[must_use]
pub fn split_lands(
    tuning: &Tuning,
    rows: u32,
    columns: u32,
    contraction: u32,
    cut: u32,
) -> Option<(u32, u32)> {
    match route(tuning, rows, columns, contraction, false) {
        Route::Mpp { bm, bn }
            if cut > 0 && cut < columns && cut.is_multiple_of(bn) && columns.is_multiple_of(bn) =>
        {
            Some((bm, bn))
        }
        _ => None,
    }
}

/// The split-landing form of the tensor-op tile ([`split_lands`]).
fn mpp_split_fire(bm: u32, bn: u32, simdgroups: u32) -> Fire {
    let entry = crate::kernels_metal::linear::qmm::symbol(&format!(
        "dense_gemm_mpp_m{bm}_n{bn}_s{simdgroups}_split"
    ));
    let stamp = crate::kernels_metal::linear::qmm::symbol(&format!(
        "PIE_DENSE_MPP_SPLIT_POINT(\"{entry}\",{bm},{bn},{simdgroups})"
    ));
    Fire::at(MPP_FILE, entry).stamp(stamp)
}

/// `act . w^T` for bf16 activations and weights, landed as a split of its
/// rows at `left`'s width would copy it: its first columns in `left`, the
/// rest in `right`, each its own rows. True where it landed so
/// ([`split_lands`]); false, landing nothing, where the caller lands the
/// product and its split as they are. The shape is recorded either way
/// ([`Out::Split`]), so a load builds what every row count takes.
pub fn matmul_split(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Tensor,
    left: Tensor,
    right: Tensor,
) -> Result<bool, Error> {
    const OP: &str = "linear.matmul";
    if [act.dtype, left.dtype, right.dtype, w.dtype] != [dtype::Dtype::Bf16; 4] {
        return Ok(false);
    }
    let cut = left.width;
    let columns = cut
        .checked_add(right.width)
        .ok_or_else(|| refuse(OP, "the split's halves will not count"))?;
    let (rows, contraction) = (act.rows, act.width);
    if rows == 0
        || left.rows != rows
        || right.rows != rows
        || w.rows != columns
        || w.width != contraction
    {
        return Ok(false);
    }
    note(rows, columns, contraction, Out::Split(cut));
    let Some((bm, bn)) = split_lands(tuning, rows, columns, contraction, cut) else {
        return Ok(false);
    };
    let grid = Route::Mpp { bm, bn }.grid(OP, rows, columns)?;
    ctx.fire(
        mpp_split_fire(bm, bn, MPP_SIMDGROUPS).apply(grid),
        &[
            act.arg(),
            w.arg(),
            left.arg_mut(),
            stated(OP, rows)?.arg(),
            stated(OP, columns)?.arg(),
            stated(OP, contraction)?.arg(),
            right.arg_mut(),
            stated(OP, cut)?.arg(),
        ],
    )?;
    Ok(true)
}

/// The gated unit of `act . w^T`, `w` a dense bf16 `[gate | up]` weight of
/// twice `y`'s columns stored with the gate's and the up's rows interleaved
/// in [`GATE_UP_BLOCK`]-row blocks (the gate's block `j`, then the up's;
/// `poem_ir::ParamLayout::GateUpBlocks`), into `y`, without
/// the `[rows, 2 columns]` product between them: the product's own route
/// ([`route`] at its columns, as [`act_x_wt`] takes it), each tile or dot
/// landing its unit's columns from the gate and up sums it holds. `y`
/// lands what the product then the packed launch of `glu` land, bit for bit.
pub fn matmul_glu(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Tensor,
    y: Tensor,
    glu: Glu,
) -> Result<(), Error> {
    const OP: &str = "linear.matmul_glu";
    dtype_dispatch!(OP, act.dtype, { Bf16 => () });
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    dtype_dispatch!(OP, w.dtype, { Bf16 => () });
    let (rows, columns, contraction) = extent(OP, act, y)?;
    let packed = columns
        .checked_mul(2)
        .ok_or_else(|| refuse(OP, "the gate and up columns will not count"))?;
    if !columns.is_multiple_of(GATE_UP_BLOCK) {
        return Err(refuse(
            OP,
            format!("{columns} unit columns are not whole {GATE_UP_BLOCK}-row blocks"),
        ));
    }
    if w.rows != packed || w.width != contraction {
        return Err(refuse(
            OP,
            format!(
                "the gate-up weight is {} x {}, and a unit of {columns} columns over \
                 {contraction} takes {packed} x {contraction}",
                w.rows, w.width
            ),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let form = glu.form();
    note(rows, columns, contraction, Out::Glu(form));
    let routed = route(tuning, rows, packed, contraction, false);
    let fire = routed
        .glu_fire(form)
        .ok_or_else(|| refuse(OP, format!("{} names no unit form", routed.entry())))?;
    let grid = routed.grid(
        OP,
        rows,
        if routed.per_unit_column() {
            columns
        } else {
            packed
        },
    )?;
    let [p0, p1, p2] = glu.params();
    ctx.fire(
        fire.apply(grid),
        &[
            act.arg(),
            w.arg(),
            y.arg_mut(),
            stated(OP, rows)?.arg(),
            stated(OP, columns)?.arg(),
            stated(OP, contraction)?.arg(),
            p0.arg(),
            p1.arg(),
            p2.arg(),
        ],
    )
}

fn extent(op: &'static str, act: Tensor, y: Tensor) -> Result<(u32, u32, u32), Error> {
    if y.width == 0 {
        return Err(refuse(op, "the columns this projection lands are zero"));
    }
    if act.width == 0 {
        return Err(refuse(op, "the contraction this projection walks is zero"));
    }
    debug_assert_eq!(
        act.rows, y.rows,
        "the activation's rows are the rows the result lands"
    );
    Ok((y.rows, y.width, act.width))
}

fn tile_grid(
    op: &'static str,
    rows: u32,
    columns: u32,
    block: u32,
    group: [u32; 3],
) -> Result<Grid, Error> {
    let tiles = |extent: u32, tile: u32, per: u32, what: &'static str| -> Result<u32, Error> {
        extent
            .div_ceil(tile)
            .checked_mul(per)
            .ok_or_else(|| refuse(op, format!("{what} will not launch at {extent}")))
    };
    Ok(Grid::of(
        [
            tiles(columns, TILE_N, LANES_PER_TILE, "the column tiles")?,
            tiles(rows, block, group[1], "the row tiles")?,
            group[2],
        ],
        group,
    ))
}

fn ksplit_grid(op: &'static str, rows: u32, columns: u32) -> Result<Grid, Error> {
    let lanes = columns.checked_mul(VECTOR_GROUP).ok_or_else(|| {
        refuse(
            op,
            format!("the {columns} columns, one threadgroup each, will not launch"),
        )
    })?;
    Ok(Grid::of([lanes, rows, 1], [VECTOR_GROUP, 1, 1]))
}

fn vector_grid(op: &'static str, rows: u32, columns: u32) -> Result<Grid, Error> {
    let lanes = columns
        .div_ceil(VECTOR_GROUP / LANES_PER_COLUMN)
        .checked_mul(VECTOR_GROUP)
        .ok_or_else(|| {
            refuse(
                op,
                format!("the {columns} columns, one simdgroup each, will not launch"),
            )
        })?;
    Ok(Grid::of([lanes, rows, 1], [VECTOR_GROUP, 1, 1]))
}

#[cfg(test)]
mod walk_tests {
    use super::{
        MPP_SIMDGROUPS, Out, Route, mpp_split_fire, route, route_of, row_bands, split_lands,
    };
    use crate::kernels_metal::Tuning;

    /// Today's default and a measured-looking `kernel.dense` whose picks
    /// change at row counts no fixed band names, each without tensor ops
    /// and with them.
    fn tunings() -> Vec<Tuning> {
        let mut registry = profile::Registry::new("metal", &[], &["rows"]);
        crate::kernels_metal::tuning::register(&mut registry);
        let measured = "[kernel]\ndense = [\n  { when = \"rows >= 24 and n >= 2048\", use = \"mpp\" },\n  \
                        { when = \"rows >= 12 and rows <= 13\", use = \"mpp\" },\n  \
                        { when = \"rows >= 40\", use = \"mpp\" },\n  { use = \"rows\" },\n  { use = \"tile\" },\n]\n";
        [
            registry.with_overrides(""),
            registry.with_overrides(measured),
        ]
        .into_iter()
        .flat_map(|profile| {
            let plain = Tuning::new(profile, false, None);
            [plain.clone(), plain.with_family(10)]
        })
        .collect()
    }

    /// Every row count up to a load's top rung is routed to a kernel the
    /// load's walk builds (its rungs' row counts and every band start below
    /// the top), on a GPU with tensor ops and without, at a layer's and a
    /// head's shapes, narrow and wide, f32 columns too. A walk of the rungs
    /// alone left rows 5-7 on a tensor-op GPU on the 8-row vector form no
    /// rung reached: every such fire was refused.
    #[test]
    fn every_row_count_is_routed_to_a_kernel_the_walk_builds() {
        let shapes = [
            (1024u32, 4096u32),
            (2048, 1024),
            (1024, 6144),
            (3072, 1024),
            (512, 192),
            (1024, 151_936),
            (1023, 640),
        ];
        for top in [8u32, 64, 512] {
            let rungs: Vec<u32> = (0..).map(|p| 1u32 << p).take_while(|&r| r <= top).collect();
            for tuning in tunings() {
                let walked: Vec<u32> = rungs
                    .iter()
                    .copied()
                    .chain(row_bands(&tuning).into_iter().filter(|&b| b <= top))
                    .collect();
                for &(k, n) in &shapes {
                    for f32_out in [false, true] {
                        let built: std::collections::BTreeSet<Route> = walked
                            .iter()
                            .map(|&rows| route(&tuning, rows, n, k, f32_out))
                            .collect();
                        for rows in 1..=top {
                            let kernel = route(&tuning, rows, n, k, f32_out);
                            assert!(
                                built.contains(&kernel),
                                "rows {rows} at K={k} N={n} (tensor ops {}, top {top}) take {kernel:?}, \
                                 which the walk of {walked:?} does not build",
                                tuning.tensor_ops()
                            );
                        }
                    }
                }
            }
        }
    }

    /// A product split at a column lands in the split's halves only on the
    /// tensor-op tile, and only where every boundary of the two segments
    /// (start, cut, end) is a whole column tile of the route at those rows,
    /// so each threadgroup's tile lies in one half; elsewhere its fire is
    /// the plain product's, and the split copies. Each case is reached:
    /// landed, on the tile but cut off it, and off the tile.
    #[test]
    fn a_split_lands_only_where_every_segment_boundary_is_a_column_tile() {
        let k = 1024;
        // (columns, cut): Qwen3.5-0.8B's in-projection (qkv 6144 | z 2048);
        // a cut half a 64-wide tile past it; a cut on 64 columns but not on
        // 128; columns of whole 64s but not 128s.
        let cases = [
            (8192u32, 6144u32),
            (8192, 6144 + 32),
            (8192, 64),
            (6208, 6144),
        ];
        let (mut landed, mut off_cut, mut off_tile) = (0, 0, 0);
        for tuning in tunings() {
            for &(columns, cut) in &cases {
                for rows in [1u32, 2, 8, 12, 24, 32, 64, 65, 90, 150, 600, 4096] {
                    let routed = route(&tuning, rows, columns, k, false);
                    let fire = route_of(&tuning, rows, columns, k, Out::Split(cut))
                        .expect("a split product has a fire");
                    match (routed, split_lands(&tuning, rows, columns, k, cut)) {
                        (Route::Mpp { bm, bn }, Some(tile)) => {
                            assert_eq!(tile, (bm, bn));
                            for first in (0..columns).step_by(bn as usize) {
                                assert!(
                                    first + bn <= cut || first >= cut,
                                    "{rows} x {columns} cut at {cut}: a {bn}-column tile at {first} straddles it"
                                );
                            }
                            assert_eq!(
                                fire.entrypoint,
                                mpp_split_fire(bm, bn, MPP_SIMDGROUPS).entrypoint
                            );
                            landed += 1;
                        }
                        (Route::Mpp { bn, .. }, None) => {
                            assert!(!cut.is_multiple_of(bn) || !columns.is_multiple_of(bn));
                            assert_eq!(fire.entrypoint, routed.fire().entrypoint);
                            off_cut += 1;
                        }
                        (other, Some(_)) => {
                            panic!("{rows} x {columns}: lands off the tile, on {other:?}")
                        }
                        (_, None) => {
                            assert_eq!(fire.entrypoint, routed.fire().entrypoint);
                            off_tile += 1;
                        }
                    }
                }
            }
        }
        assert!(
            landed > 0 && off_cut > 0 && off_tile > 0,
            "{landed} {off_cut} {off_tile}"
        );
    }

    /// Every route's fire builds the entry it names.
    #[test]
    fn every_routed_kernel_names_a_fire_that_builds_it() {
        let shapes = [(1152u32, 1152u32), (1152, 4304), (4096, 4096), (512, 192)];
        for tuning in tunings() {
            for &(k, n) in &shapes {
                for f32_out in [false, true] {
                    for rows in 1..=600 {
                        let routed = route(&tuning, rows, n, k, f32_out);
                        assert_eq!(routed.fire().entrypoint, routed.entry());
                    }
                }
            }
        }
    }

    /// A gated unit's fire is the `[gate | up]` product's own route at
    /// twice the unit's columns, in its unit form, never the product's.
    #[test]
    fn every_routed_unit_names_a_fire_of_the_products_form() {
        let shapes = [(1152u32, 6912u32), (640, 96)];
        for tuning in tunings() {
            for &(k, n) in &shapes {
                for form in 0..5 {
                    for rows in [1, 2, 3, 5, 8, 9, 12, 24, 32, 64, 65, 600] {
                        let product = route(&tuning, rows, 2 * n, k, false);
                        let fire = route_of(&tuning, rows, n, k, Out::Glu(form))
                            .expect("a bf16 product's unit has a form");
                        assert_eq!(fire.entrypoint, format!("{}_glu{form}", product.entry()));
                        assert_ne!(fire.file, product.fire().file);
                    }
                }
            }
        }
    }
}
