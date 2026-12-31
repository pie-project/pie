//! A projection over a weight in block codes (`linear/fp_codes.h`: FP8, MXFP8,
//! NVFP4, MXFP4), its codes multiplied as they are stored: the decode-in-dot
//! vector kernel for a few rows, and for a prompt's many the tensor-op tile
//! the routed matmuls run (`linear/moe/qmm_nax.metal`), or the simdgroup one
//! (`linear/qmm_block.metal`) where the GPU has no tensor ops or the weight no
//! whole tiles.

use crate::kernels_metal::Tuning;
use crate::kernels_metal::encode::{
    Arg, Ctx, Fire, FunctionConst, Grid, refuse, stated, unstamped,
};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::linear::moe::zero_points;
use crate::kernels_metal::linear::qmv::QMV_GROUP;
use crate::kernels_metal::tensor::{Bank, BankFormat, Tensor};

use super::symbol;

/// The most rows the vector kernel takes: it decodes the weight once a row.
pub const VECTOR_ROWS: u32 = 4;

/// The rows, columns and contraction step of the tensor-op tile.
const NAX_TILE: u32 = 64;

/// The rows and columns of the simdgroup one.
const SG_TILE: u32 = 32;

/// The output rows a vector threadgroup lands (2 simdgroups of 4).
const VECTOR_COLUMNS: u32 = 8;

/// The columns every kernel here steps a row by.
const STEP: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Vector,
    Nax,
    Simdgroup,
}

/// The kernel `rows` rows of a `columns` by `contraction` weight take.
#[must_use]
pub fn route(tuning: &Tuning, rows: u32, columns: u32, contraction: u32) -> Kernel {
    let tiles = columns.is_multiple_of(NAX_TILE) && contraction.is_multiple_of(NAX_TILE);
    if rows <= VECTOR_ROWS {
        Kernel::Vector
    } else if tuning.tensor_ops() && tiles {
        Kernel::Nax
    } else {
        Kernel::Simdgroup
    }
}

pub(super) fn fire(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    op: &'static str,
    (act, w, y): (Tensor, Bank, Tensor),
    (rows, columns, contraction): (u32, u32, u32),
) -> Result<(), Error> {
    let kernel = route(tuning, rows, columns, contraction);
    fire_kernel(ctx, kernel, op, (act, w, y), (rows, columns, contraction))?;
    // While a load walks, the vector kernel a fire of fewer rows takes too.
    if super::covering() && kernel != Kernel::Vector {
        let few = |t: Tensor| Tensor { rows: 1, ..t };
        let planes = (few(act), w, few(y));
        fire_kernel(ctx, Kernel::Vector, op, planes, (1, columns, contraction))?;
    }
    Ok(())
}

/// [`fire`] with `kernel`, whatever the route would pick.
pub fn fire_kernel(
    ctx: &Ctx<'_>,
    kernel: Kernel,
    op: &'static str,
    (act, w, y): (Tensor, Bank, Tensor),
    (rows, columns, contraction): (u32, u32, u32),
) -> Result<(), Error> {
    let format = w.format();
    let Some((format, number)) = format.and_then(|f| Some((f, f.block()?))) else {
        return Err(unstamped(
            op,
            format!(
                "the weight's {} bits under {:?} scales a {} are no block format a kernel reads",
                w.bits, w.scales.dtype, w.group
            ),
        ));
    };
    if !contraction.is_multiple_of(STEP) || w.ld != contraction {
        return Err(refuse(
            op,
            format!(
                "a weight in block codes is read by whole rows of whole {STEP}-code runs: this \
                 one contracts {contraction} of a row of {}",
                w.ld
            ),
        ));
    }
    super::addressable(op, contraction)?;
    let (m, n) = (stated(op, rows)?, stated(op, columns)?);
    let k = stated(op, contraction)?;
    let planes = [
        w.codes.arg(),
        w.scales.arg(),
        zero_points(ctx, w)?,
        act.arg(),
        y.arg_mut(),
        k.arg(),
        n.arg(),
    ];
    let absent = |n: usize| std::iter::repeat_with(|| ctx.absent()).take(n);
    match kernel {
        Kernel::Vector => {
            let entry = match format {
                BankFormat::Mxfp4 => "mxfp4_qmv_bfloat16_gs_32_b_4",
                BankFormat::Nvfp4 => "nvfp4_qmv_bfloat16_gs_16_b_4",
                BankFormat::Mxfp8 => "mxfp8_qmv_bfloat16_gs_32_b_8",
                BankFormat::RowFp8 => "row_fp8_qmv_bfloat16_gs_128_b_8",
                BankFormat::Fp8b128 => "fp8b128_qmv_bfloat16_gs_128_b_8",
                BankFormat::Fp8b32 => "fp8b32_qmv_bfloat16_gs_32_b_8",
                BankFormat::TileFp8 | BankFormat::Affine => "tile_fp8_qmv_bfloat16_gs_128_b_8",
            };
            let grid = [32 * rows, 2 * columns.div_ceil(VECTOR_COLUMNS), 1];
            let mut args = planes.to_vec();
            args.extend(absent(2).collect::<Result<Vec<_>, _>>()?);
            args.extend([0i32.arg(), k.arg(), 1i32.arg()]);
            args.extend(absent(4).collect::<Result<Vec<_>, _>>()?);
            args.extend([0i32.arg(), 0i32.arg()]);
            ctx.fire(
                Fire::at("linear/qmv.metal", entry).apply(Grid::of(grid, QMV_GROUP)),
                &args,
            )
        }
        Kernel::Nax => {
            const PLAIN: &[(u32, FunctionConst)] = &[(15, FunctionConst::Bool(true))];
            let entry = symbol(&format!("routed_qmm_nax_m{NAX_TILE}_f{number}_b0"));
            let stamp = symbol(&format!(
                "PIE_ROUTED_NAX_POINT(\"{entry}\",{NAX_TILE},{number},false)"
            ));
            let grid = [
                2 * NAX_TILE * (columns / NAX_TILE),
                rows.div_ceil(NAX_TILE),
                1,
            ];
            let mut args = planes.to_vec();
            args.extend(absent(10).collect::<Result<Vec<_>, _>>()?);
            args.extend([0i32.arg(), 0i32.arg(), m.arg()]);
            ctx.fire(
                Fire::at("linear/moe/qmm_nax.metal", entry)
                    .stamp(stamp)
                    .function_constants(PLAIN)
                    .apply(Grid::of(grid, [2 * NAX_TILE, 1, 1])),
                &args,
            )
        }
        Kernel::Simdgroup => {
            let grid = [
                32 * columns.div_ceil(SG_TILE),
                4 * rows.div_ceil(SG_TILE),
                1,
            ];
            let mut args = planes.to_vec();
            args.push(m.arg());
            ctx.fire(
                Fire::at(
                    "linear/qmm_block.metal",
                    symbol(&format!("block_qmm_sg_f{number}")),
                )
                .apply(Grid::of(grid, [32, 4, 1])),
                &args,
            )
        }
    }
}
