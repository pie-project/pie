//! A projection over a quantized bank (`linear.matmul`, `linear.matmul`):
//! the profile's `kernel.qmm` ladder picks a kernel for the shape, each rung
//! running if it finds its scratch. The matrix kernels are this module's
//! (`mpp`, `nax`, `staged`, `sg`, `tiled`, one per `linear/qmm_*.metal` unit); the
//! vector ones are [`super::qmv`]'s.

pub mod block;
pub mod mpp;
pub mod nax;
pub mod sg;
pub mod staged;
pub mod tiled;

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use dtype::Dtype;

use crate::kernels_metal::Tuning;
use crate::kernels_metal::encode::{Ctx, dtype_dispatch, refuse, stated, unstamped};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::{Bank, Tensor};
use crate::kernels_metal::tuning::Qmm;

use super::qmv;

pub(crate) const GROUPS: [i32; 3] = [32, 64, 128];

pub(crate) const WIDTHS: [i32; 3] = [2, 4, 8];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Point {
    pub entry: &'static str,

    pub stamp: &'static str,
}

pub(crate) fn check(
    op: &'static str,
    points: &[i32],
    v: i32,
    what: &'static str,
) -> Result<(), Error> {
    points
        .contains(&v)
        .then_some(())
        .ok_or_else(|| unstamped(op, format!("no point is stamped at {what} {v}")))
}

/// The most rows of a bank one tile of the quantized kernels reads.
const TILE_ROWS_MAX: u64 = 64;

/// A bank whose in-tile offsets the quantized kernels can form. A row's base
/// is a 64-bit product in every kernel, but inside a tile they still step in
/// `int`: up to a tile's rows of the row stride at up to 8 bytes a pack
/// (`BROWS * src_ld * bytes_per_pack`, before the divide by the pack
/// factor). A row stride past that is refused by name, not read wrapped.
pub(crate) fn addressable(op: &'static str, ld: u32) -> Result<(), Error> {
    let reach = TILE_ROWS_MAX * u64::from(ld) * 8;
    if reach > i32::MAX as u64 {
        return Err(refuse(
            op,
            format!(
                "the bank's row stride is {ld} codes: a tile's {TILE_ROWS_MAX} rows of it \
                 step {reach} bytes, past the {} a quantized kernel's in-tile `int` \
                 offset reaches",
                i32::MAX
            ),
        ));
    }
    Ok(())
}

pub(crate) fn symbol(name: &str) -> &'static str {
    static INTERNED: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let mut map = INTERNED
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .expect("lock poisoned");
    if let Some(found) = map.get(name) {
        return found;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    map.insert(name.to_owned(), leaked);
    leaked
}

/// The register tile's input table for a matmul's activation: given the
/// table's rows, contraction and arrival counters, its room and whether it
/// already stands there (see [`Scratch::table`]).
pub type KeptTable<'a> = &'a dyn Fn(u32, u32, u32) -> Option<(Tensor, bool)>;

pub struct Scratch<'a> {
    pub precast: &'a dyn Fn(u32, u32) -> Option<Tensor>,

    pub partials: &'a dyn Fn(u32, u32) -> Option<Tensor>,

    /// The register tile's input table for this call's activation, when the
    /// caller keeps one across the matmuls that read the same activation (a
    /// layer's projections of one normed row): the room `precast` would mint
    /// for (`rows`, `contraction`), and whether it already holds the
    /// activation's rows with at least `counters` arrival counters zeroed, so
    /// the call skips its table pass. `None` lays the table every call.
    pub table: Option<KeptTable<'a>>,
}

pub fn matmul(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Bank,
    y: Tensor,
    scratch: Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    act_x_wt(
        ctx,
        tuning,
        "linear.matmul",
        act,
        w,
        y,
        scratch,
        capacity_rows,
    )
}

/// The leading `columns` columns of `act x w^T`, landed in place in `y`,
/// whose width is the row stride: the rest of each row is left alone, for
/// another engine to fill. `w` holds at least `columns` rows.
#[allow(clippy::too_many_arguments)]
pub fn matmul_columns(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Bank,
    y: Tensor,
    columns: u32,
    scratch: Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    act_x_wt_over(
        ctx,
        tuning,
        "linear.matmul",
        act,
        w,
        y,
        Some(columns),
        scratch,
        capacity_rows,
    )
}

pub fn lm_head(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    act: Tensor,
    w: Bank,
    y: Tensor,
    scratch: Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    act_x_wt(
        ctx,
        tuning,
        "linear.matmul",
        act,
        w,
        y,
        scratch,
        capacity_rows,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn act_x_wt(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    act: Tensor,
    w: Bank,
    y: Tensor,
    scratch: Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    act_x_wt_over(ctx, tuning, op, act, w, y, None, scratch, capacity_rows)
}

/// `act x w^T` over `y`'s leading `columns` (every column when `None`), at
/// `y`'s width as the row stride.
#[allow(clippy::too_many_arguments)]
fn act_x_wt_over(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    act: Tensor,
    w: Bank,
    y: Tensor,
    columns: Option<u32>,
    scratch: Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    dtype_dispatch!(op, act.dtype, { Bf16 => () });
    // PTQ1_0 is a single-plane inline-scale ternary bank: the fp16 scale lives
    // inside each 28-byte block, so there is no `scales`/`biases` plane to pair.
    // Route it to its own decode-in-dot kernel before the affine 3-plane checks.
    if w.codes.dtype == Dtype::Ptq1_0 {
        let (rows, stride, contraction) = extent(op, act, y)?;
        if columns.is_some_and(|c| c != stride) {
            return Err(refuse(op, "the ternary kernel lands whole rows only"));
        }
        if rows == 0 {
            return Ok(());
        }
        return qmv::ptq1_0::fire(ctx, tuning, op, act, w, y, rows, stride, contraction);
    }
    let Some(biases) = w.biases else {
        let shape @ (rows, stride, _) = extent(op, act, y)?;
        if columns.is_some_and(|c| c != stride) {
            return Err(refuse(op, "the block kernels land whole rows only"));
        }
        if rows == 0 {
            return Ok(());
        }
        return block::fire(ctx, tuning, op, (act, w, y), shape);
    };
    let (rows, stride, contraction) = extent(op, act, y)?;
    let columns = match columns {
        Some(c) if c == 0 || c > stride => {
            return Err(refuse(
                op,
                format!("{c} columns do not fit a row of {stride}"),
            ));
        }
        Some(c) => c,
        None => stride,
    };
    if rows == 0 {
        return Ok(());
    }
    if contraction % w.group != 0 {
        return Err(refuse(
            op,
            format!(
                "the contraction is {contraction}, not a whole number of {}-code \
                 groups: every point indexes its scales as `k / group`, so a \
                 partial group reads the next row's factor",
                w.group
            ),
        ));
    }
    if w.ld < contraction || !w.ld.is_multiple_of(w.group) {
        return Err(refuse(
            op,
            format!(
                "the bank's row stride is {} columns, which holds no {contraction}-wide row \
                 of whole {}-code groups",
                w.ld, w.group
            ),
        ));
    }
    addressable(op, w.ld)?;
    let shape = (rows, stride, contraction, columns);
    route(
        ctx,
        tuning,
        op,
        (act, w, biases, y),
        shape,
        &scratch,
        capacity_rows,
    )?;
    cover(
        ctx,
        tuning,
        op,
        (act, w, biases, y),
        shape,
        &scratch,
        capacity_rows,
    )
}

/// The profile's `kernel.qmm` rungs that fit `rows` rows of this shape, in
/// order, `ctx` encoding the first that finds its scratch.
fn route(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    (act, w, biases, y): (Tensor, Bank, Tensor, Tensor),
    (rows, stride, contraction, columns): (u32, u32, u32, u32),
    scratch: &Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    let group = stated(op, w.group)?;
    let bits = stated(op, w.bits)?;
    // `n` is the row stride every kernel lands by; `cols` is how many of
    // the row this call computes, and sizes the grids.
    let (m, n, k) = (
        stated(op, rows)?,
        stated(op, stride)?,
        stated(op, contraction)?,
    );
    let cols = stated(op, columns)?;
    let ld = stated(op, w.ld)?;
    let fp16 = tuning.fp16_gemm_format(w.bits, w.group);
    let at = tuning.qmm_at(rows, columns, contraction, w.bits, w.group);
    // The profile's `kernel.qmm` rungs that fit this shape, in order: each
    // runs if it finds its scratch, else the next one does.
    for choice in tuning.qmm(&at) {
        let fired = match choice {
            Qmm::Mpp => mpp::fire(
                ctx,
                tuning,
                (act, w, biases, y),
                scratch,
                (rows, columns, stride, contraction),
                capacity_rows,
                (k, n, ld),
            )?,
            Qmm::Nax => nax::fire(
                ctx,
                (act, w, biases, y),
                (rows, columns, contraction),
                (m, n, k, ld),
            )?,
            Qmm::Staged => {
                staged::TILE.unsigned_abs() <= capacity_rows
                    && staged::fire(ctx, op, (act, w, biases, y), scratch, (m, n, k, cols, ld))
                        .map(|()| true)?
            }
            Qmm::Register => sg::fire(
                ctx,
                tuning,
                (act, w, biases, y),
                scratch,
                contraction,
                (m, n, k, cols, ld),
            )?,
            Qmm::Tiled { crossover_tg } => tiled::fire(
                ctx,
                tuning,
                op,
                (act, w, biases, y),
                scratch,
                (crossover_tg, capacity_rows, fp16),
                (m, n, k, cols, ld, group, bits),
            )?,
            Qmm::Qmv {
                rows_max,
                packs,
                crossover_tg,
            } => {
                qmv::fire(
                    ctx,
                    op,
                    tuning.cores(),
                    (act, w, biases, y),
                    (rows_max, packs, crossover_tg),
                    (m, n, k, cols, ld, group, bits),
                )?;
                true
            }
        };
        if fired {
            return Ok(());
        }
    }
    unreachable!("`kernel.qmm` ends on the vector kernel, which serves every shape")
}

/// A pipeline's key as a fire names it: its file, entry and stamp.
type PointKey = (&'static str, &'static str, &'static str);

/// What one projection's route turns on past its rows: its columns, row
/// stride and contraction, the bank's codec, bits, group, packing and row
/// stride, the rows its planes hold, and whether it keeps a register table.
type Signature = (u32, u32, u32, Dtype, u32, u32, bool, u32, u32, bool);

/// The walk's cover of the `kernel.qmm` route ([`cover_rows`]).
#[derive(Default)]
struct Cover {
    /// Each projection signature's rows covered so far.
    probed: HashMap<Signature, u32>,
    /// The points the cover fired itself.
    fired: std::collections::HashSet<PointKey>,
}

thread_local! {
    /// The cover a load's walk keeps on this thread; `None` while serving.
    /// Per thread, as `gemm::record_shapes`: a load walks on its own thread.
    static COVER: std::cell::RefCell<Option<Cover>> = const { std::cell::RefCell::new(None) };
}

/// Starts (`true`) or stops (`false`) covering, on this thread, every row
/// count of each quantized projection a walk fires, and returns how many
/// points the cover fired since it started.
///
/// The walk fires its rungs' tops and the row bands; the `kernel.qmm`
/// route keys its points on more row counts than those (the MPP tile's
/// 8 / 16 / 24 / 32-row tiers, its pipelined and split forms, the tiled
/// kernel's row tiles, profile rungs on the fill), so a fire of rows
/// between two walked counts could reach a point no walk built (a 17-24
/// row prefill met `affine_qmm_mpp_*_m24_*`, refused while serving). While
/// covering, each projection the walk fires at `rows` also routes every
/// row count below it on a probe, over the same planes and scratch, and
/// fires (dry, as the walk does) each count whose points the cover has not
/// fired: every point a fire of at most the walked rows reaches is built
/// before ready.
pub fn cover_rows(on: bool) -> u32 {
    COVER.with(|cover| {
        let kept = cover.replace(on.then(Cover::default));
        kept.map_or(0, |kept| {
            u32::try_from(kept.fired.len()).unwrap_or(u32::MAX)
        })
    })
}

/// Whether a load's walk is covering on this thread ([`cover_rows`]).
fn covering() -> bool {
    COVER.with(|cover| cover.borrow().is_some())
}

/// The cover of one walked projection ([`cover_rows`]): each row count
/// below `rows` not covered yet routed on a probe, and fired on `ctx` where
/// the probe meets a point the cover has not fired. Nothing while serving.
fn cover(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    (act, w, biases, y): (Tensor, Bank, Tensor, Tensor),
    (rows, stride, contraction, columns): (u32, u32, u32, u32),
    scratch: &Scratch<'_>,
    capacity_rows: u32,
) -> Result<(), Error> {
    let signature: Signature = (
        columns,
        stride,
        contraction,
        w.codes.dtype,
        w.bits,
        w.group,
        w.mpp_codes.is_some(),
        w.ld,
        capacity_rows,
        scratch.table.is_some(),
    );
    let Some(from) = COVER.with(|cover| {
        cover
            .borrow()
            .as_ref()
            .map(|cover| cover.probed.get(&signature).copied().unwrap_or(0))
    }) else {
        return Ok(());
    };
    if from >= rows {
        return Ok(());
    }
    // A covered count lays its own register table (none is kept across
    // the cover's routes): its points are a kept table's and the laying
    // pass's.
    let alone = Scratch {
        precast: scratch.precast,
        partials: scratch.partials,
        table: None,
    };
    for at in (from + 1)..rows {
        let planes = (
            Tensor { rows: at, ..act },
            w,
            biases,
            Tensor { rows: at, ..y },
        );
        let shape = (at, stride, contraction, columns);
        let probe = crate::kernels_metal::probe::Probe::default();
        route(&probe, tuning, op, planes, shape, &alone, capacity_rows)?;
        let points: Vec<PointKey> = probe
            .fires()
            .iter()
            .map(|(fire, _)| (fire.file, fire.entrypoint, fire.stamp))
            .collect();
        let unfired = COVER.with(|cover| {
            cover
                .borrow()
                .as_ref()
                .is_some_and(|cover| points.iter().any(|point| !cover.fired.contains(point)))
        });
        if unfired {
            route(ctx, tuning, op, planes, shape, &alone, capacity_rows)?;
            COVER.with(|cover| {
                if let Some(cover) = cover.borrow_mut().as_mut() {
                    cover.fired.extend(points);
                }
            });
        }
    }
    COVER.with(|cover| {
        if let Some(cover) = cover.borrow_mut().as_mut() {
            cover.probed.insert(signature, rows);
        }
    });
    Ok(())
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
