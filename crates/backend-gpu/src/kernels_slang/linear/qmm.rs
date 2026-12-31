//! Affine-quantized matmuls (`linear.matmul`, `linear.matmul` over a bank):
//! the engine's `kernel.qmm` ladder, its rungs in order, and the first that
//! fits the shape runs. The tiled rung is `kernels/linear/qmm_tiled.slang`
//! on SPIR-V (with its cooperative-matrix tier) and `qmm_quad.slang` on
//! WGSL, which lands whole words; the register-tiled rung is
//! `qmm_register.slang` (SPIR-V); the vector rungs are `linear::qmv`'s.

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, Target, Tier, asked, distinct, dtype_dispatch, instantiated, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::{Bank, Placed, Tensor};

const TILED: &str = "linear/qmm_tiled.slang";

const QUAD: &str = "linear/qmm_quad.slang";

const REGISTER: &str = "linear/qmm_register.slang";

/// The tiled rung's row tiles, smallest first, and its column tiles.
const BM_RUNGS: [u32; 4] = [8, 16, 32, 64];

const BN_RUNGS: [u32; 2] = [16, 32];

/// The contraction the tiled rungs walk a step (`PIE_BK`): a shape whose
/// contraction is not a whole number of them falls to the vector kernel.
pub const TILE_K: u32 = 32;

/// The cooperative-matrix tile, square.
const COOPMAT_TILE: u32 = 64;

/// Whether the tiled rungs are instantiated for banks of `group`-code
/// groups at `bits` bits.
#[must_use]
pub const fn stamped(group: u32, bits: u32) -> bool {
    matches!(group, 32 | 64 | 128) && matches!(bits, 2 | 4 | 8)
}

/// The register-tiled rung's column tile.
const REGISTER_COLS: u32 = 64;

/// A `kernel.qmm` rung.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qmm {
    /// The tiled kernel at SPIR-V's cooperative-matrix tier, 64 x 64 tiles.
    Coopmat,
    /// The register-tiled kernel (SPIR-V): `bm` rows (32 or 64) a tile, each
    /// invocation holding an 8 x 4 block; `k16` walks 16 codes a step.
    RegisterTiled { bm: u32, k16: bool },
    /// The tiled kernel, through workgroup memory; on SPIR-V it declines a batch
    /// whose padded row tiles the row capacity cannot hold. A 32-wide column tile
    /// pays once the grid fills `crossover_tg` workgroups.
    Tiled { crossover_tg: u32 },
    /// The vector kernel at `vecs` activation rows a workgroup; it fits
    /// every shape.
    Qmv { vecs: u32 },
    /// The one-row kernel (SPIR-V's subgroup tier): `lanes` subgroup lanes a
    /// column, `rows` columns a lane.
    OneRow { lanes: u32, rows: u32 },
}

/// A matmul's operands and extents, checked once for every rung.
#[derive(Clone, Copy)]
pub(crate) struct Bounds {
    pub act: Tensor,
    pub w: Bank,
    pub biases: Tensor,
    pub y: Tensor,
    /// Activation rows, output columns, contraction.
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub group: u32,
    pub bits: u32,
}

fn bounds(op: &'static str, act: Tensor, w: Bank, y: Tensor) -> Result<Bounds, Error> {
    dtype_dispatch!(op, act.dtype, { Bf16 => () });
    let Some(biases) = w.biases else {
        return Err(refuse(
            op,
            format!(
                "the weight is a symmetric {}-bit bank in groups of {}, and no point is \
                 instantiated for one",
                w.bits, w.group
            ),
        ));
    };
    if y.width == 0 {
        return Err(refuse(op, "the columns this projection lands are zero"));
    }
    if act.width == 0 {
        return Err(refuse(op, "the contraction this projection walks is zero"));
    }
    if !stamped(w.group, w.bits) {
        return Err(refuse(
            op,
            format!(
                "no point is instantiated at group size {} and bit width {}",
                w.group, w.bits
            ),
        ));
    }
    if !act.width.is_multiple_of(w.group) {
        return Err(refuse(
            op,
            format!(
                "the contraction is {}, not a whole number of {}-code groups: every point \
                 indexes its scales as `k / group`",
                act.width, w.group
            ),
        ));
    }
    Ok(Bounds {
        act,
        w,
        biases,
        y,
        m: y.rows,
        n: y.width,
        k: act.width,
        group: w.group,
        bits: w.bits,
    })
}

/// `y = act * dequant(w)^T` at the first rung of `ladder` that fits;
/// `capacity_rows` is the rows `act` and `y` can hold, padding included.
pub fn matmul(
    ctx: &Ctx<'_>,
    ladder: &[Qmm],
    act: Tensor,
    w: Bank,
    y: Tensor,
    capacity_rows: u32,
) -> Result<(), Error> {
    fire(ctx, "linear.matmul", ladder, act, w, y, capacity_rows)
}

pub fn lm_head(
    ctx: &Ctx<'_>,
    ladder: &[Qmm],
    act: Tensor,
    w: Bank,
    y: Tensor,
    capacity_rows: u32,
) -> Result<(), Error> {
    fire(ctx, "linear.matmul", ladder, act, w, y, capacity_rows)
}

/// `y = act * w^T` landed in f32, an invocation an output: an f32 or a bf16
/// activation against a bank, as [`gemm::lane`](super::gemm::lane) reads a
/// dense weight.
pub fn lane(
    ctx: &Ctx<'_>,
    act: impl Into<Placed>,
    w: Bank,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "linear.matmul";
    let (act, y): (Placed, Placed) = (act.into(), y.into());
    let from = dtype_dispatch!(OP, act.dtype, { F32 => "f32", Bf16 => "bf16" });
    dtype_dispatch!(OP, y.dtype, { F32 => () });
    // (the other rungs' rules of a bank and its columns, their rows bf16)
    let b = bounds(
        OP,
        Tensor {
            dtype: Dtype::Bf16,
            ..act.of
        },
        w,
        y.of,
    )?;
    let name = format!(
        "linear_gemm_lane_{from}_affine_f32_gs_{}_b_{}",
        b.group, b.bits
    );
    let fire = Fire::at(
        "linear/gemm_lane.slang",
        crate::kernels_slang::encode::instantiated(OP, name)?,
    )
    .groups([b.n.div_ceil(64), b.m.div_ceil(4), 1])
    .group([64, 4, 1]);
    if b.m == 0 && ctx.naming().is_none() {
        return Ok(());
    }
    ctx.fire(
        fire,
        &[
            act.arg(),
            b.w.codes.arg(),
            b.w.scales.arg(),
            b.biases.arg(),
            y.arg_mut(),
            stated(OP, b.m)?.arg(),
            stated(OP, b.n)?.arg(),
            stated(OP, b.k)?.arg(),
            act.at.arg(),
            y.at.arg(),
        ],
    )
}

/// Whether an `n`-wide projection on `target` is [`halves`]': rows of an odd
/// count of bf16 values share words, and WGSL lands words.
#[must_use]
pub fn shares_words(target: Target, n: u32) -> bool {
    target == Target::Wgsl && !n.is_multiple_of(2)
}

/// Of `n` columns whose rows share words ([`shares_words`]), the first ones a
/// wide projection lands by its ladder, only the rest by [`halves`]: a walk of
/// every column by halves is some 20 times the vector kernel's (a head of
/// 280,845 columns, four rows). Whole 256s, so the rest of each of the bank's
/// planes starts where a binding may; none of fewer columns.
#[must_use]
pub fn even_columns(target: Target, n: u32) -> Option<u32> {
    let even = n / 256 * 256;
    (shares_words(target, n) && even > 0).then_some(even)
}

/// [`matmul`] over the window's rows (`span`) of `act` and `y`, both bound
/// whole, where rows share words ([`shares_words`]): a window's first row may
/// start inside one, whose other half is another window's.
pub fn halves(ctx: &Ctx<'_>, act: Tensor, w: Bank, y: Tensor, span: RowSpan) -> Result<(), Error> {
    const OP: &str = "linear.matmul";
    let b = Bounds {
        m: span.rows,
        ..bounds(OP, act, w, y)?
    };
    let kernel = crate::kernels_slang::linear::qmv::halves(OP, &b)?;
    if let Some(names) = ctx.naming() {
        return names.either(&[kernel], &args(OP, &b)?);
    }
    if b.m == 0 {
        return Ok(());
    }
    let mut args = args(OP, &b)?.to_vec();
    args.push(span.row0.arg());
    ctx.fire(kernel, &args)
}

fn fire(
    ctx: &Ctx<'_>,
    op: &'static str,
    ladder: &[Qmm],
    act: Tensor,
    w: Bank,
    y: Tensor,
    capacity_rows: u32,
) -> Result<(), Error> {
    let target = ctx.target();
    if shares_words(target, y.width) {
        return halves(ctx, act, w, y, RowSpan::whole(y));
    }
    let b = bounds(op, act, w, y)?;
    debug_assert_eq!(
        act.rows, y.rows,
        "the activation's rows are the rows the result lands"
    );
    if let Some(names) = ctx.naming() {
        // (WGSL's tile asks no room of the batch past its rows: named to the
        // most rows a fire brings)
        let capacity_rows = match target {
            Target::Wgsl => capacity_rows.max(names.most_rows()),
            Target::Spirv => capacity_rows,
        };
        return names.either(
            &kernels(target, op, ladder, &b, capacity_rows)?,
            &args(op, &b)?,
        );
    }
    if b.m == 0 {
        return Ok(());
    }
    for rung in ladder {
        if let Some(kernel) = kernel(target, op, *rung, &b, capacity_rows)? {
            return ctx.fire(kernel, &args(op, &b)?);
        }
    }
    Err(refuse(
        op,
        "no `kernel.qmm` rung fits: a ladder ends on the vector kernel, which fits every shape",
    ))
}

/// The kernel `rung` runs the batch with, at its grid; `None` where the rung
/// declines the batch.
pub(super) fn kernel(
    target: Target,
    op: &'static str,
    rung: Qmm,
    b: &Bounds,
    capacity_rows: u32,
) -> Result<Option<Fire>, Error> {
    Ok(match rung {
        Qmm::Coopmat => Some(coopmat(op, b)?),
        Qmm::RegisterTiled { bm, k16 } => Some(register(op, b, bm, k16)?),
        Qmm::Tiled { crossover_tg } => {
            let tiles = row_tile(target, b.m, capacity_rows).and_then(|(bm, padded)| {
                column_tile(b.n, padded / bm, crossover_tg).map(|bn| (bm, bn, padded))
            });
            match tiles {
                Some((bm, bn, padded)) => Some(tiled(target, op, b, bm, bn, padded)?),
                None => None,
            }
        }
        Qmm::OneRow { lanes, rows } => Some(crate::kernels_slang::linear::qmv::row_kernel(
            op, b, lanes, rows,
        )?),
        Qmm::Qmv { vecs } => Some(crate::kernels_slang::linear::qmv::kernel(op, b, vecs)?),
    })
}

/// Every kernel a rung of `ladder` runs some batch the capacity holds with,
/// whatever its rows: `ladder` is every rung some row count reaches.
fn kernels(
    target: Target,
    op: &'static str,
    ladder: &[Qmm],
    b: &Bounds,
    capacity_rows: u32,
) -> Result<Vec<Fire>, Error> {
    let mut all = Vec::new();
    for rung in ladder {
        for m in asked(&turns(target, *rung, b, capacity_rows), capacity_rows) {
            if let Some(kernel) = kernel(target, op, *rung, &Bounds { m, ..*b }, capacity_rows)? {
                distinct(&mut all, kernel);
            }
        }
    }
    Ok(all)
}

/// The row counts at which [`kernel`]'s answer changes on `rung`, for the
/// operands `b` whatever rows they hold.
pub(super) fn turns(target: Target, rung: Qmm, b: &Bounds, capacity_rows: u32) -> Vec<u32> {
    match rung {
        // Up to the largest tile's rows wherever the row tile changes; and,
        // for each row tile, the first of tiles enough for the wide column
        // tile.
        Qmm::Tiled { crossover_tg } if target == Target::Wgsl => {
            let tile = |m| row_tile(target, m, capacity_rows).map(|(bm, _)| bm);
            let wide = crossover_tg.div_ceil((b.n / 32).max(1)).max(1);
            let widens = |bm: u32| (wide - 1).saturating_mul(bm).saturating_add(1);
            (2..=BM_RUNGS[3])
                .filter(|&m| tile(m) != tile(m - 1))
                .chain(BM_RUNGS.map(widens))
                .collect()
        }
        // For each row tile: the first batch that fills it, the first past
        // the last whose padding the capacity holds, and the first of tiles
        // enough for the wide column tile.
        Qmm::Tiled { crossover_tg } => BM_RUNGS
            .iter()
            .flat_map(|&bm| {
                let wide = crossover_tg.div_ceil((b.n / 32).max(1)).max(1);
                let widens = (wide - 1).saturating_mul(bm).saturating_add(1);
                [bm, (capacity_rows / bm * bm).saturating_add(1), widens]
            })
            .collect(),
        Qmm::Coopmat => vec![columns_first(b)],
        // The one-row rung reads one row; the others run every batch with
        // one kernel.
        Qmm::RegisterTiled { .. } | Qmm::OneRow { .. } | Qmm::Qmv { .. } => Vec::new(),
    }
}

/// The tiled rung's arguments, in binding order.
fn args(
    op: &'static str,
    b: &Bounds,
) -> Result<[crate::kernels_slang::encode::ArgValue; 8], Error> {
    Ok([
        b.w.codes.arg(),
        b.w.scales.arg(),
        b.biases.arg(),
        b.act.arg(),
        b.y.arg_mut(),
        stated(op, b.k)?.arg(),
        stated(op, b.n)?.arg(),
        stated(op, b.m)?.arg(),
    ])
}

/// The row tile of a batch, and its rows in whole tiles. On WGSL the largest
/// whose last, part-filled, leaves less than half of the launch idle, else the
/// smallest: its kernel neither reads nor lands a row past the batch's. On
/// SPIR-V the largest at most the rows whose padding the capacity holds, else
/// the smallest, if its padding fits.
fn row_tile(target: Target, rows: u32, capacity: u32) -> Option<(u32, u32)> {
    if target == Target::Wgsl {
        let whole = |rung: u32| (rung, rows.max(1).div_ceil(rung) * rung);
        return (BM_RUNGS.iter().rev().copied().map(whole))
            .find(|&(_, padded)| 2 * (padded - rows) < padded)
            .or(Some(whole(BM_RUNGS[0])));
    }
    let fits = |rung: u32| {
        let padded = rows.max(1).div_ceil(rung) * rung;
        (padded <= capacity.max(1)).then_some((rung, padded))
    };
    BM_RUNGS
        .iter()
        .rev()
        .copied()
        .filter(|rung| rows >= *rung)
        .find_map(fits)
        .or_else(|| fits(BM_RUNGS[0]))
}

/// A 32-wide column tile once the grid fills `crossover_tg` workgroups, else
/// 16; none when the width is no whole number of 16.
fn column_tile(n: u32, row_tiles: u32, crossover_tg: u32) -> Option<u32> {
    if !n.is_multiple_of(BN_RUNGS[0]) {
        return None;
    }
    if n.is_multiple_of(32) && (n / 32) * row_tiles.max(1) >= crossover_tg {
        return Some(32);
    }
    Some(BN_RUNGS[0])
}

fn tiled(
    target: Target,
    op: &'static str,
    b: &Bounds,
    bm: u32,
    bn: u32,
    padded: u32,
) -> Result<Fire, Error> {
    let (g, bits) = (b.group, b.bits);
    let (unit, name) = match target {
        Target::Spirv => (
            TILED,
            format!("linear_qmm_tiled_bf16_gs_{g}_b_{bits}_bm_{bm}_bn_{bn}"),
        ),
        Target::Wgsl => (
            QUAD,
            format!("linear_qmm_quad_bf16_gs_{g}_b_{bits}_bm_{bm}_bn_{bn}"),
        ),
    };
    Ok(Fire::at(unit, instantiated(op, name)?)
        .groups([b.n.div_ceil(bn), padded / bm, 1])
        .group([32, 2, if bm < 16 { 1 } else { 2 }]))
}

/// The fewest rows whose activations are no fewer bytes than the bank's
/// codes. The side walked first is read whole for every tile of the other, so
/// it is the one a cache should hold: below this the tiles run down the rows
/// first, from it on down the columns.
fn columns_first(b: &Bounds) -> u32 {
    u32::try_from((u64::from(b.n) * u64::from(b.bits)).div_ceil(16)).unwrap_or(u32::MAX)
}

fn coopmat(op: &'static str, b: &Bounds) -> Result<Fire, Error> {
    let rows_first = b.m < columns_first(b);
    let entry = instantiated(
        op,
        format!(
            "linear_qmm_tiled_bf16_gs_{}_b_{}_bm_{COOPMAT_TILE}_bn_{COOPMAT_TILE}{}",
            b.group,
            b.bits,
            if rows_first { "_rows" } else { "" }
        ),
    )?;
    let (down, across) = (b.m.div_ceil(COOPMAT_TILE), b.n.div_ceil(COOPMAT_TILE));
    Ok(Fire::at(TILED, entry)
        .tier(Tier::Coopmat)
        .groups(if rows_first {
            [down, across, 1]
        } else {
            [across, down, 1]
        })
        .group([32, 4, 1]))
}

fn register(op: &'static str, b: &Bounds, bm: u32, k16: bool) -> Result<Fire, Error> {
    if !matches!(bm, 32 | 64) {
        return Err(refuse(
            op,
            format!("no register-tiled point holds {bm} rows a tile"),
        ));
    }
    let entry = instantiated(
        op,
        format!(
            "linear_qmm_register{}_bf16_gs_{}_b_{}_bm_{bm}",
            if k16 { "_k16" } else { "" },
            b.group,
            b.bits
        ),
    )?;
    Ok(Fire::at(REGISTER, entry)
        .groups([b.n.div_ceil(REGISTER_COLS), b.m.div_ceil(bm), 1])
        .group([REGISTER_COLS / 4, bm / 8, 1]))
}

/// A `kernel.qmm` rung's kernel, whatever its parameters: what a fired
/// module key tells of the rung that ran it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rung {
    Coopmat,
    RegisterTiled,
    Tiled,
    OneRow,
    Qmv,
}

/// The `kernel.qmm` rung a fired module key belongs to, for a tuner that
/// watches what a forced ladder ran.
#[must_use]
pub fn ran(key: &str) -> Option<Rung> {
    if key.starts_with("linear_qmm_tiled_") && key.ends_with(".coopmat") {
        Some(Rung::Coopmat)
    } else if key.starts_with("linear_qmm_register_") {
        Some(Rung::RegisterTiled)
    } else if key.starts_with("linear_qmm_tiled_") || key.starts_with("linear_qmm_quad_") {
        Some(Rung::Tiled)
    } else if key.starts_with("linear_qmv_row_") {
        Some(Rung::OneRow)
    } else if key.starts_with("linear_qmv_") {
        Some(Rung::Qmv)
    } else {
        None
    }
}
