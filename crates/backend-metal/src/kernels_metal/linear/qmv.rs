//! The matrix-vector kernels over a quantized bank (`linear/qmv.metal`): the
//! `kernel.qmm` ladder's last rung, which serves every shape; folded over a
//! few rows a launch in [`rows`]; and the ternary PTQ1_0 bank's in [`ptq1_0`].

pub mod ptq1_0;
pub mod rows;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::linear::qmm::{GROUPS, Point, WIDTHS, check, symbol};
use crate::kernels_metal::tensor::{Bank, Tensor};

const QMV_FILE: &str = "linear/qmv.metal";

pub(crate) const QMV_GROUP: [u32; 3] = [32, 2, 1];

pub fn qmv_point(op: &'static str, form: &str, group: i32, bits: i32) -> Result<Point, Error> {
    check(op, &GROUPS, group, "group size")?;
    check(op, &WIDTHS, bits, "bit width")?;
    Ok(Point {
        entry: symbol(&format!("affine_qmv_{form}_bfloat16_gs_{group}_b_{bits}")),
        stamp: "",
    })
}

pub fn qmv_grid(op: &'static str, vecs: i32, out_vec_size: i32) -> Result<[u32; 3], Error> {
    if vecs <= 0 {
        return Err(refuse(op, "the vectors are zero"));
    }
    if out_vec_size <= 0 {
        return Err(refuse(op, "the output vector is zero"));
    }
    let x = vecs
        .unsigned_abs()
        .checked_mul(32)
        .ok_or_else(|| refuse(op, format!("{vecs} vectors will not launch")))?;
    Ok([x, out_vec_size.unsigned_abs().div_ceil(4), 1])
}

/// The most simdgroups the split vector kernel (`affine_qmv_split`) splits a
/// threadgroup's contraction over: its partials' threadgroup room.
pub const QMV_SPLIT_MAX: u32 = 8;

/// Output rows one threadgroup of the split vector kernel lands.
const QMV_SPLIT_ROWS: u32 = 4;

/// Simdgroups in flight a GPU core the split vector kernel splits until it
/// reaches. On an M5 Max (40 cores) a 4-bit, 8192-wide contraction into 256
/// outputs runs in 12.0 us on the plain kernel (64 simdgroups), 3.5 us split
/// 8 ways (512); into 1024 outputs 3.4 us plain, 2.9 split 2 ways (512); and
/// 2048 outputs, 512 simdgroups unsplit, gain nothing from a split.
pub const QMV_SPLIT_FILL_PER_CORE: u32 = 12;

pub fn qmv_split_point(op: &'static str, group: i32, bits: i32) -> Result<Point, Error> {
    check(op, &GROUPS, group, "group size")?;
    check(op, &WIDTHS, bits, "bit width")?;
    Ok(Point {
        entry: symbol(&format!("affine_qmv_split_bfloat16_gs_{group}_b_{bits}")),
        stamp: "",
    })
}

/// The simdgroups each threadgroup of the split vector kernel splits the
/// contraction over, for `vecs` vectors into `cols` outputs over `k` codes
/// of `bits` bits on a GPU of `cores` cores; `None` where the plain vector
/// kernel (`affine_qmv_fast`) serves as well.
///
/// The plain kernel lands a 4-row stripe a simdgroup; where those stripes
/// leave the device short of [`QMV_SPLIT_FILL_PER_CORE`] simdgroups a core,
/// the split kernel doubles the simdgroups on each stripe until they fill it,
/// while each still has a block of the contraction to walk. It also takes a
/// contraction narrower than the plain kernel's block (two packs a lane),
/// whose lanes past it would idle (256 4-bit codes into 8192 outputs: 3.4 us
/// to 3.7), and every 2-bit bank, whose 32 codes a lane on the plain kernel
/// run behind one pack (4096 x 4096: 9.1 us to 10.0). The poem's
/// `linear.matmul` picks the same (`linear.poem`).
#[must_use]
pub fn qmv_split(vecs: u32, cols: u32, k: u32, bits: u32, cores: u32) -> Option<u32> {
    if bits == 0 || bits > 32 || vecs == 0 || cols == 0 || cores == 0 {
        return None;
    }
    // One 32-bit pack a lane a step.
    let block = 32 * (32 / bits);
    let blocks = k.div_ceil(block);
    let stripes = u64::from(vecs) * u64::from(cols.div_ceil(QMV_SPLIT_ROWS));
    let fill = u64::from(cores) * u64::from(QMV_SPLIT_FILL_PER_CORE);
    let mut split = 1u32;
    while split < QMV_SPLIT_MAX && stripes * u64::from(split) < fill && split * 2 <= blocks {
        split *= 2;
    }
    (split > 1 || k < 2 * block || bits == 2).then_some(split)
}

pub fn qmv_split_grid(op: &'static str, vecs: u32, cols: u32, split: u32) -> Result<Grid, Error> {
    if vecs == 0 || cols == 0 {
        return Err(refuse(op, "the split vector kernel has nothing to land"));
    }
    if split == 0 || split > QMV_SPLIT_MAX {
        return Err(refuse(
            op,
            format!("no threadgroup splits over {split} simdgroups"),
        ));
    }
    let x = vecs
        .checked_mul(32)
        .ok_or_else(|| refuse(op, format!("{vecs} vectors will not launch")))?;
    let y = cols
        .div_ceil(QMV_SPLIT_ROWS)
        .checked_mul(split)
        .ok_or_else(|| refuse(op, format!("{cols} outputs will not launch")))?;
    Ok(Grid::of([x, y, 1], [32, split, 1]))
}

/// The `Qmm::Qmv` rung: the rows folded a launch ([`rows`]) where that fills
/// the device, else the matrix-vector kernel, its contraction split where
/// its outputs leave the GPU's `cores` short of work ([`qmv_split`]).
pub(crate) fn fire(
    ctx: &Ctx<'_>,
    op: &'static str,
    cores: Option<u32>,
    (act, w, biases, y): (Tensor, Bank, Tensor, Tensor),
    (rows_max, packs, crossover_tg): (u32, u32, u32),
    (m, n, k, cols, ld, group, bits): (i32, i32, i32, i32, i32, i32, i32),
) -> Result<(), Error> {
    let crossover = i32::try_from(crossover_tg).unwrap_or(i32::MAX);
    let rows_max = i32::try_from(rows_max).unwrap_or(1);
    let packs = i32::try_from(packs).unwrap_or(rows::PACK_RUNGS[1]);
    if let Some(fold) = rows::qmv_rows_fold(m, cols, rows_max, crossover, packs, bits) {
        let point = rows::qmv_rows_point(op, group, bits, fold, packs)?;
        return ctx.fire(
            Fire::at(rows::QMV_ROWS_FILE, point.entry)
                .stamp(point.stamp)
                .apply(Grid::of(rows::qmv_rows_grid(op, m, fold, cols)?, QMV_GROUP)),
            &[
                w.codes.arg(),
                w.scales.arg(),
                biases.arg(),
                act.arg(),
                y.arg_mut(),
                k.arg(),
                n.arg(),
                m.arg(),
                ld.arg(),
            ],
        );
    }
    if let Some(split) = cores.and_then(|cores| {
        qmv_split(
            m.unsigned_abs(),
            cols.unsigned_abs(),
            k.unsigned_abs(),
            bits.unsigned_abs(),
            cores,
        )
    }) {
        let point = qmv_split_point(op, group, bits)?;
        return ctx.fire(
            Fire::at(QMV_FILE, point.entry).apply(qmv_split_grid(
                op,
                m.unsigned_abs(),
                cols.unsigned_abs(),
                split,
            )?),
            &[
                w.codes.arg(),
                w.scales.arg(),
                biases.arg(),
                act.arg(),
                y.arg_mut(),
                k.arg(),
                n.arg(),
                ld.arg(),
            ],
        );
    }
    let point = qmv_point(op, "fast", group, bits)?;
    let mut fast = vec![
        w.codes.arg(),
        w.scales.arg(),
        biases.arg(),
        act.arg(),
        y.arg_mut(),
        k.arg(),
        n.arg(),
    ];
    for _ in 7..12 {
        fast.push(ctx.absent()?);
    }
    fast.push(ld.arg());
    ctx.fire(
        Fire::at(QMV_FILE, point.entry).apply(Grid::of(qmv_grid(op, m, cols)?, QMV_GROUP)),
        &fast,
    )
}
