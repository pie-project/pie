//! The staged tensor-op matmul (`linear/qmm_nax.metal`): 64x64 tiles, the
//! bank's codes decoded to bfloat in threadgroup memory a contraction step
//! ahead of Apple10's tensor ops. No scratch; it lands `y` directly.

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::{Bank, Tensor};

const FILE: &str = "linear/qmm_nax.metal";

/// The rows and columns of one tile, and the contraction of one step.
pub(crate) const TILE: u32 = 64;

/// The `Qmm::Nax` rung: whether it fired. It lands whole 64-column tiles of
/// 64-wide contraction steps (the rung's shape guarantees both).
pub(super) fn fire(
    ctx: &Ctx<'_>,
    (act, w, biases, y): (Tensor, Bank, Tensor, Tensor),
    (rows, columns, contraction): (u32, u32, u32),
    (m, n, k, ld): (i32, i32, i32, i32),
) -> Result<bool, Error> {
    if !columns.is_multiple_of(TILE) || !contraction.is_multiple_of(TILE) {
        return Ok(false);
    }
    let entry = match (w.bits, w.group, rows.is_multiple_of(TILE)) {
        (4, 64, true) => "affine_qmm_nax_gs_64_b_4_aligned",
        (4, 64, false) => "affine_qmm_nax_gs_64_b_4",
        (4, 32, true) => "affine_qmm_nax_gs_32_b_4_aligned",
        (4, 32, false) => "affine_qmm_nax_gs_32_b_4",
        (8, 64, true) => "affine_qmm_nax_gs_64_b_8_aligned",
        (8, 64, false) => "affine_qmm_nax_gs_64_b_8",
        (8, 32, true) => "affine_qmm_nax_gs_32_b_8_aligned",
        (8, 32, false) => "affine_qmm_nax_gs_32_b_8",
        _ => return Ok(false),
    };
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(
            [128 * (columns / TILE), rows.div_ceil(TILE), 1],
            [128, 1, 1],
        )),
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
    )?;
    Ok(true)
}
