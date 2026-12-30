//! The vector points of an affine-quantized matmul: `kernel.qmm`'s `qmv`
//! rung from `kernels/linear/qmv.slang` (four 32-lane strips a workgroup,
//! two output columns a strip, `vecs` activation rows a workgroup) and its
//! `one_row` rung from `kernels/linear/qmv_row.slang` (one activation row,
//! `lanes` subgroup lanes a column folding by shuffles, SPIR-V's subgroup
//! tier).

use crate::kernels_slang::encode::{Fire, Tier, flat_grid, instantiated, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::linear::qmm::Bounds;

const QMV: &str = "linear/qmv.slang";

const QMV_ROW: &str = "linear/qmv_row.slang";

/// Output columns a workgroup lands: four strips of two.
const COLUMNS: u32 = 8;

/// The kernel of `y = dequant(w) x` over the bank `bounds` checked, `vecs`
/// activation rows (1, 2, 4 or 8) a workgroup; it takes the tiled rung's
/// arguments.
pub(crate) fn kernel(op: &'static str, b: &Bounds, vecs: u32) -> Result<Fire, Error> {
    if !matches!(vecs, 1 | 2 | 4 | 8) {
        return Err(refuse(
            op,
            format!("no vector point reads {vecs} rows a workgroup"),
        ));
    }
    let chunk = chunk_codes(b.bits, vecs);
    if !b.k.is_multiple_of(chunk) {
        return Err(refuse(
            op,
            format!(
                "the vector point walks the contraction in {chunk}-code chunks; this batch is \
                 {} x {}",
                b.m, b.k
            ),
        ));
    }
    let entry = instantiated(
        op,
        format!(
            "linear_qmv_bf16_gs_{}_b_{}{}",
            b.group,
            b.bits,
            if vecs == 4 {
                String::new()
            } else {
                format!("_v{vecs}")
            }
        ),
    )?;
    Ok(Fire::at(QMV, entry)
        .groups([b.n.div_ceil(COLUMNS), b.m.div_ceil(vecs), 1])
        .group([32, 4, 1]))
}

/// WGSL's kernel of an odd column count, whose rows share words: a word of
/// the landing an invocation, and one more where the window's first row
/// starts inside one. It takes the tiled rung's arguments, then that row.
pub(crate) fn halves(op: &'static str, b: &Bounds) -> Result<Fire, Error> {
    let words = (u64::from(b.m) * u64::from(b.n) / 2 + 1)
        .try_into()
        .map_err(|_| refuse(op, format!("the grid will not launch: {} x {}", b.m, b.n)))?;
    let name = format!("linear_qmv_halves_bf16_gs_{}_b_{}", b.group, b.bits);
    Ok(Fire::at(QMV, instantiated(op, name)?).apply(flat_grid(words)))
}

/// The codes a lane walks the contraction by: a lane holds `vecs` rows of
/// them as floats, at most 128 (`qmv.slang`'s rule), so eight rows take 16.
fn chunk_codes(bits: u32, vecs: u32) -> u32 {
    if vecs == 8 || bits == 8 { 16 } else { 32 }
}

/// Whether the one-row point serves a bank: it loads 128 bits of codes at
/// once, which must stay inside one scale group.
#[must_use]
pub fn row_fits(group: u32, bits: u32) -> bool {
    matches!(bits, 4 | 8) && 128 / bits <= group
}

/// The kernel of `y = dequant(w) x` for one activation row: `lanes` (8, 16
/// or 32) subgroup lanes a column, `rows` (1 or 2) columns a lane; it takes
/// the tiled rung's arguments.
pub(crate) fn row_kernel(
    op: &'static str,
    b: &Bounds,
    lanes: u32,
    rows: u32,
) -> Result<Fire, Error> {
    if b.m != 1 {
        return Err(refuse(
            op,
            format!(
                "the one-row point reads one activation row; this batch has {}",
                b.m
            ),
        ));
    }
    if !row_fits(b.group, b.bits) {
        return Err(refuse(
            op,
            format!(
                "the one-row point loads 128 bits of codes inside one scale group; {} bits in \
                 groups of {} straddle one",
                b.bits, b.group
            ),
        ));
    }
    if !matches!((lanes, rows), (8 | 16 | 32, 1 | 2)) {
        return Err(refuse(
            op,
            format!("no one-row point runs {lanes} lanes a column and {rows} columns a lane"),
        ));
    }
    let entry = instantiated(
        op,
        if (lanes, rows) == (32, 1) {
            format!("linear_qmv_row_bf16_gs_{}_b_{}", b.group, b.bits)
        } else {
            format!(
                "linear_qmv_row_bf16_gs_{}_b_{}_l{lanes}_r{rows}",
                b.group, b.bits
            )
        },
    )?;
    // 256 invocations land 256 / lanes columns, `rows` each.
    Ok(Fire::at(QMV_ROW, entry)
        .tier(Tier::Subgroup)
        .groups([b.n.div_ceil(256 / lanes * rows), 1, 1])
        .group([64, 4, 1]))
}
