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

/// The kernel [`act_x_wt`] fires for `rows` rows into `columns` columns
/// over `contraction` (`f32_out`: f32 columns): what the dispatch takes,
/// and what a load's walk must have built.
#[must_use]
pub fn route(tuning: &Tuning, rows: u32, columns: u32, contraction: u32, f32_out: bool) -> String {
    if f32_out {
        KSPLIT_F32_ENTRY.to_string()
    } else if rows == 1 && columns <= KSPLIT_MAX_COLUMNS {
        KSPLIT_ENTRY.to_string()
    } else if rows == 1 {
        VECTOR_ENTRY.to_string()
    } else if few_rows(tuning, rows, columns, contraction) && columns <= KSPLIT_MAX_COLUMNS {
        KSPLIT_ROWS_ENTRY[unrolled(rows)].to_string()
    } else if few_rows(tuning, rows, columns, contraction) {
        ROWS_ENTRY[unrolled(rows)].to_string()
    } else if let Some(thin) = thin_fit(tuning, rows, columns, contraction) {
        thin.entry()
    } else if let Some((bm, bn)) = mpp_fit(tuning, rows, columns, contraction) {
        format!("dense_gemm_mpp_m{bm}_n{bn}_s4")
    } else if rows < TILE_M {
        NARROW_ENTRY.to_string()
    } else {
        TILE_ENTRY.to_string()
    }
}

/// The fire that builds `entry` (a [`route`] result), or `None` for no
/// dense entry of this file.
#[must_use]
pub fn kernel(entry: &str) -> Option<Fire> {
    if let Some(thin) = Thin::parse(entry) {
        return Some(thin.fire());
    }
    if let Some(tile) = entry.strip_prefix("dense_gemm_mpp_m") {
        // `{bm}_n{bn}_s{simdgroups}`, as `mpp` names its pipeline.
        let (bm, rest) = tile.split_once("_n")?;
        let (bn, simdgroups) = rest.split_once("_s")?;
        let (bm, bn, simdgroups) = (
            bm.parse::<u32>().ok()?,
            bn.parse::<u32>().ok()?,
            simdgroups.parse::<u32>().ok()?,
        );
        return Some(mpp_fire(bm, bn, simdgroups));
    }
    [
        TILE_ENTRY,
        NARROW_ENTRY,
        VECTOR_ENTRY,
        KSPLIT_ENTRY,
        KSPLIT_F32_ENTRY,
    ]
    .into_iter()
    .chain(ROWS_ENTRY)
    .chain(KSPLIT_ROWS_ENTRY)
    .find(|known| *known == entry)
    .map(|known| Fire::at(FILE, known))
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
    dtype_dispatch!(op, act.dtype, { Bf16 => () });
    let (rows, columns, contraction) = extent(op, act, y)?;
    if rows == 0 {
        return Ok(());
    }
    note_shape(rows, columns, contraction, y.dtype == dtype::Dtype::F32);
    let (entry, grid) = if y.dtype == dtype::Dtype::F32 {
        // f32 columns (`matmul_f32`), a threadgroup each.
        (KSPLIT_F32_ENTRY, ksplit_grid(op, rows, columns)?)
    } else if rows == 1 && columns <= KSPLIT_MAX_COLUMNS {
        (KSPLIT_ENTRY, ksplit_grid(op, rows, columns)?)
    } else if rows == 1 {
        (VECTOR_ENTRY, vector_grid(op, rows, columns)?)
    } else if few_rows(tuning, rows, columns, contraction) && columns <= KSPLIT_MAX_COLUMNS {
        (
            KSPLIT_ROWS_ENTRY[unrolled(rows)],
            ksplit_grid(op, 1, columns)?,
        )
    } else if few_rows(tuning, rows, columns, contraction) {
        (ROWS_ENTRY[unrolled(rows)], vector_grid(op, 1, columns)?)
    } else if let Some(thin) = thin_fit(tuning, rows, columns, contraction) {
        return thin_matmul(ctx, op, (act, w, y), (rows, columns, contraction), thin);
    } else if let Some((bm, bn)) = mpp_fit(tuning, rows, columns, contraction) {
        return mpp(ctx, op, (act, w, y), (rows, columns, contraction), (bm, bn));
    } else if rows < TILE_M {
        (
            NARROW_ENTRY,
            tile_grid(op, rows, columns, NARROW_M, NARROW_GROUP)?,
        )
    } else {
        (
            TILE_ENTRY,
            tile_grid(op, rows, columns, TILE_M, TILE_GROUP)?,
        )
    };
    debug_assert_eq!(
        entry,
        route(
            tuning,
            rows,
            columns,
            contraction,
            y.dtype == dtype::Dtype::F32
        ),
        "the dispatch and its route part"
    );
    ctx.fire(
        Fire::at(FILE, entry).apply(grid),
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

/// The thin tensor-op matmul (`dense_gemm_thin`): each simdgroup a `16 um` x
/// `16 un` block over a `ks`-th of the contraction, `sn` column blocks a
/// threadgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Thin {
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

    fn parse(entry: &str) -> Option<Thin> {
        let rest = entry.strip_prefix("dense_gemm_thin_um")?;
        let (um, rest) = rest.split_once("_un")?;
        let (un, rest) = rest.split_once("_sn")?;
        let (sn, ks) = rest.split_once("_ks")?;
        Some(Thin {
            um: um.parse().ok()?,
            un: un.parse().ok()?,
            sn: sn.parse().ok()?,
            ks: ks.parse().ok()?,
        })
    }

    fn fire(self) -> Fire {
        let entry = crate::kernels_metal::linear::qmm::symbol(&self.entry());
        let stamp = crate::kernels_metal::linear::qmm::symbol(&format!(
            "PIE_DENSE_THIN_POINT(\"{entry}\",{},{},{},{})",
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

fn thin_matmul(
    ctx: &Ctx<'_>,
    op: &'static str,
    (act, w, y): (Tensor, Tensor, Tensor),
    (rows, columns, contraction): (u32, u32, u32),
    thin: Thin,
) -> Result<(), Error> {
    let groups = rows.div_ceil(16 * thin.um) * (columns / (16 * thin.un * thin.sn));
    let threads = 32 * thin.sn * thin.ks;
    ctx.fire(
        thin.fire()
            .apply(Grid::of([threads * groups, 1, 1], [threads, 1, 1])),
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

/// The tensor-op tile's pipeline for a `bm` x `bn` tile over `simdgroups`
/// simdgroups: what [`mpp`] fires and a load's walk builds.
fn mpp_fire(bm: u32, bn: u32, simdgroups: u32) -> Fire {
    let entry = crate::kernels_metal::linear::qmm::symbol(&format!(
        "dense_gemm_mpp_m{bm}_n{bn}_s{simdgroups}"
    ));
    let stamp = crate::kernels_metal::linear::qmm::symbol(&format!(
        "PIE_DENSE_MPP_POINT(\"{entry}\",{bm},{bn},{simdgroups})"
    ));
    Fire::at(MPP_FILE, entry).stamp(stamp)
}

fn mpp(
    ctx: &Ctx<'_>,
    op: &'static str,
    (act, w, y): (Tensor, Tensor, Tensor),
    (rows, columns, contraction): (u32, u32, u32),
    (bm, bn): (u32, u32),
) -> Result<(), Error> {
    let simdgroups = 4;
    ctx.fire(
        mpp_fire(bm, bn, simdgroups).apply(Grid::of(
            [32 * simdgroups * (columns / bn), rows.div_ceil(bm), 1],
            [32 * simdgroups, 1, 1],
        )),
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

/// The kernel [`route_of`] names for a product of `rows` rows landing
/// `columns` columns over `contraction`, as `out` says they land: a gated
/// unit's is the `[gate | up]` product's own route ([`route`] at twice the
/// unit's columns, as the unfused product takes it) in its unit form.
#[must_use]
pub fn route_of(tuning: &Tuning, rows: u32, columns: u32, contraction: u32, out: Out) -> String {
    match out {
        Out::Bf16 => route(tuning, rows, columns, contraction, false),
        Out::F32 => route(tuning, rows, columns, contraction, true),
        Out::Glu(form) => format!(
            "{}_glu{form}",
            route(tuning, rows, columns.saturating_mul(2), contraction, false)
        ),
    }
}

/// The fire that builds a unit form `entry` ([`route_of`] under
/// [`Out::Glu`]), or `None` for no such form: each is stamped per
/// activation from the `[gate | up]` product's own form.
#[must_use]
pub fn glu_kernel(entry: &str) -> Option<Fire> {
    let (base, form) = entry.rsplit_once("_glu")?;
    let form: u32 = form.parse().ok()?;
    let symbol = crate::kernels_metal::linear::qmm::symbol;
    let name = symbol(entry);
    let at = |file: &'static str, stamp: String| Some(Fire::at(file, name).stamp(symbol(&stamp)));
    if let Some(thin) = Thin::parse(base) {
        return at(
            GLU_MPP_FILE,
            format!(
                "PIE_GLU_THIN_POINT(\"{name}\",{},{},{},{},{GATE_UP_BLOCK},{form})",
                thin.um, thin.un, thin.sn, thin.ks
            ),
        );
    }
    if let Some(tile) = base.strip_prefix("dense_gemm_mpp_m") {
        let (bm, rest) = tile.split_once("_n")?;
        let (bn, _) = rest.split_once("_s")?;
        let (bm, bn) = (bm.parse::<u32>().ok()?, bn.parse::<u32>().ok()?);
        return at(
            GLU_MPP_FILE,
            format!("PIE_GLU_MPP_POINT(\"{name}\",{bm},{bn},{GATE_UP_BLOCK},{form})"),
        );
    }
    let unrolled_rows = |entries: &[&str; 3]| {
        entries
            .iter()
            .position(|e| *e == base)
            .map(|at| [2u32, 4, 8][at])
    };
    let stamp = if base == VECTOR_ENTRY {
        format!("PIE_GLU_GEMV_POINT(\"{name}\",{VECTOR_SIMDGROUPS},{GATE_UP_BLOCK},{form})")
    } else if base == KSPLIT_ENTRY {
        format!("PIE_GLU_GEMV_KSPLIT_POINT(\"{name}\",{GATE_UP_BLOCK},{form})")
    } else if let Some(r) = unrolled_rows(&ROWS_ENTRY) {
        format!(
            "PIE_GLU_GEMV_ROWS_POINT(\"{name}\",{r},{VECTOR_SIMDGROUPS},{GATE_UP_BLOCK},{form})"
        )
    } else if let Some(r) = unrolled_rows(&KSPLIT_ROWS_ENTRY) {
        format!("PIE_GLU_GEMV_KSPLIT_ROWS_POINT(\"{name}\",{r},{GATE_UP_BLOCK},{form})")
    } else if base == TILE_ENTRY {
        format!("PIE_GLU_GEMM_POINT(\"{name}\",32,32,32,2,2,{GATE_UP_BLOCK},{form})")
    } else if base == NARROW_ENTRY {
        format!("PIE_GLU_GEMM_POINT(\"{name}\",8,64,32,1,2,{GATE_UP_BLOCK},{form})")
    } else {
        return None;
    };
    at(GLU_FILE, stamp)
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
    let entry = route_of(tuning, rows, columns, contraction, Out::Glu(form));
    let fire =
        glu_kernel(&entry).ok_or_else(|| refuse(OP, format!("{entry} names no unit form")))?;
    let grid = if rows == 1 && packed <= KSPLIT_MAX_COLUMNS {
        ksplit_grid(OP, rows, columns)?
    } else if rows == 1 {
        // A simdgroup a stored row, as the product's.
        vector_grid(OP, rows, packed)?
    } else if few_rows(tuning, rows, packed, contraction) && packed <= KSPLIT_MAX_COLUMNS {
        ksplit_grid(OP, 1, columns)?
    } else if few_rows(tuning, rows, packed, contraction) {
        vector_grid(OP, 1, packed)?
    } else if let Some(thin) = thin_fit(tuning, rows, packed, contraction) {
        let groups = rows.div_ceil(16 * thin.um) * (packed / (16 * thin.un * thin.sn));
        let threads = 32 * thin.sn * thin.ks;
        Grid::of([threads * groups, 1, 1], [threads, 1, 1])
    } else if let Some((bm, bn)) = mpp_fit(tuning, rows, packed, contraction) {
        let simdgroups = 4;
        Grid::of(
            [32 * simdgroups * (packed / bn), rows.div_ceil(bm), 1],
            [32 * simdgroups, 1, 1],
        )
    } else if rows < TILE_M {
        tile_grid(OP, rows, packed, NARROW_M, NARROW_GROUP)?
    } else {
        tile_grid(OP, rows, packed, TILE_M, TILE_GROUP)?
    };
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
    use super::{Out, glu_kernel, kernel, route, route_of, row_bands};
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
                        let built: std::collections::BTreeSet<String> = walked
                            .iter()
                            .map(|&rows| route(&tuning, rows, n, k, f32_out))
                            .collect();
                        for rows in 1..=top {
                            let kernel = route(&tuning, rows, n, k, f32_out);
                            assert!(
                                built.contains(&kernel),
                                "rows {rows} at K={k} N={n} (tensor ops {}, top {top}) take {kernel}, \
                                 which the walk of {walked:?} does not build",
                                tuning.tensor_ops()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Every kernel a row count routes to names a fire that builds it: the
    /// image fires' shapes are built by row count through [`kernel`], and a
    /// tensor-op tile it could not name was left unbuilt, refusing the load
    /// (Qwen3-VL's 1152-wide tower once its head no longer set the ladder).
    #[test]
    fn every_routed_kernel_names_a_fire_that_builds_it() {
        let shapes = [(1152u32, 1152u32), (1152, 4304), (4096, 4096), (512, 192)];
        for tuning in tunings() {
            for &(k, n) in &shapes {
                for f32_out in [false, true] {
                    for rows in 1..=600 {
                        let entry = route(&tuning, rows, n, k, f32_out);
                        let fire = kernel(&entry).unwrap_or_else(|| {
                            panic!(
                                "rows {rows} at K={k} N={n} route to {entry}, which names no fire"
                            )
                        });
                        assert_eq!(fire.entrypoint, entry);
                    }
                }
            }
        }
    }

    /// Every row count's gated unit names a fire that builds it, of the
    /// `[gate | up]` product's own form at twice the unit's columns: the
    /// unit takes the product's measured route, and a form it could not
    /// stamp would refuse the load. Its fires are not the product's.
    #[test]
    fn every_routed_unit_names_a_fire_of_the_products_form() {
        let shapes = [(1152u32, 6912u32), (2048, 6144), (1024, 3072), (640, 96)];
        for tuning in tunings() {
            for &(k, n) in &shapes {
                for form in 0..5 {
                    for rows in 1..=600 {
                        let entry = route_of(&tuning, rows, n, k, Out::Glu(form));
                        let product = route(&tuning, rows, 2 * n, k, false);
                        assert_eq!(entry, format!("{product}_glu{form}"));
                        let fire = glu_kernel(&entry).unwrap_or_else(|| {
                            panic!(
                                "rows {rows} at K={k} N={n} route to {entry}, which names no fire"
                            )
                        });
                        assert_eq!(fire.entrypoint, entry);
                        assert_ne!(Some(fire.file), kernel(&product).map(|f| f.file));
                    }
                }
            }
        }
    }
}
