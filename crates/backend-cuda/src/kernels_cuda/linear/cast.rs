//! Host-only: fallback launcher and tests for `kernels/cuda/linear/cast.cu`
//! (referenced on CUDA by `kernels/cuda/elemwise/elemwise.poem`).
//!
//! Dtype casts a weight lands through (`linear/cast.cu`): f32 planes to the
//! engine's dtype, and a scale over rows.

use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, stated,
};
use crate::kernels_cuda::linear::affine::extent;
use crate::kernels_cuda::tensor::Tensor;

const CAST: &str = "linear/cast.cu";

const BLOCK: u32 = 256;

const WARP: u32 = 32;

fn route_rows(rows: u32, width: u32) -> Launch {
    const MAX_BLOCK: u32 = 1024;

    Launch::per_row(
        rows,
        width
            .div_ceil(WARP)
            .max(1)
            .saturating_mul(WARP)
            .min(MAX_BLOCK),
    )
}

/// Loads the cast a fire's guest inputs land through (f32 cells into a bf16
/// rectangle) on the current device now: the host fires it ahead of a body,
/// so no walk resolves it, and nothing builds after ready.
pub fn load_input_casts() -> Result<(), Error> {
    kernel(CAST, "::pie::linear::cast_f32_to<::pie::bf16>").load()
}

pub fn cast_fp32_to(ctx: &Ctx, src: Tensor, dst: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "linear.quant_cast_fp32_to";
    debug_assert_eq!(src.dtype, Dtype::F32, "`{OP}` casts an f32 source");
    let t = dtype_dispatch!(OP, dst.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let n = dst.elements();
    let lanes = nonzero(OP, "the cast's element count", extent(OP, n)?)?;
    ctx.fire(
        OP,
        Fire::at(kernel(CAST, &format!("::pie::linear::cast_f32_to<{t}>")))
            .apply(Launch::flat(lanes, BLOCK)),
        &[
            src.arg(),
            dst.arg(),
            n.arg(),
            stated(OP, dst.width)?.arg(),
            // (its planes are cut to its rows)
            ArgValue::ABSENT,
        ],
    )
}

pub fn scale_rows(ctx: &Ctx, l: Tensor, buf: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "linear.quant_scale_rows";
    let t = dtype_dispatch!(OP, buf.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    nonzero(OP, "rows", buf.rows)?;
    let width = stated(OP, nonzero(OP, "width", buf.width)?)?;
    ctx.fire(
        OP,
        Fire::at(kernel(CAST, &format!("::pie::linear::scale_rows<{t}>")))
            .apply(route_rows(buf.rows, buf.width)),
        &[buf.arg(), l.arg(), width.arg()],
    )
}
