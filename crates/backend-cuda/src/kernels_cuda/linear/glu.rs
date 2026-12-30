//! Host-only: fallback launcher and tests for `kernels/cuda/linear/glu.cu`
//! (referenced on CUDA by `kernels/cuda/elemwise/elemwise.poem`).

use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;

const FILE: &str = "linear/glu.cu";

const BLOCK: u32 = 256;

fn elementwise_rows(op: &'static str, rows: u32, width: u32) -> Result<Launch, Error> {
    nonzero(op, "rows", rows)?;
    nonzero(op, "the activation's width", width)?;
    Ok(Launch::grid(
        [rows, width.div_ceil(BLOCK), 1],
        [BLOCK, 1, 1],
    ))
}

fn packed_halves(
    op: &'static str,
    packed: Tensor,
    intermediate: u32,
    fan: u32,
    y: &Tensor,
) -> Result<(Launch, i32), Error> {
    if fan == 0 || !y.rows.is_multiple_of(fan) {
        return Err(refuse(
            op,
            format!(
                "a fan-out of {fan} does not divide the {}-row plane it is stated for, so \
                 the staged seat cannot be scaled onto this rectangle's row axis",
                y.rows
            ),
        ));
    }
    debug_assert_eq!(
        packed.width,
        intermediate.saturating_mul(2),
        "the packed `[gate | up]` row is twice the intermediate width it states"
    );
    debug_assert_eq!(
        y.width, intermediate,
        "the activation's row is the intermediate width it states"
    );
    debug_assert_eq!(
        y.rows, packed.rows,
        "the activation lands one row per packed row"
    );
    Ok((elementwise_rows(op, y.rows, y.width)?, stated(op, y.width)?))
}

pub fn swiglu(
    ctx: &Ctx,
    packed: Tensor,
    intermediate: u32,
    fan: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let t = dtype_dispatch!(OP, packed.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let (launch, width) = packed_halves(OP, packed, intermediate, fan, y)?;
    // Eight columns a thread where the halves and both planes take whole
    // 16-byte runs: the same values, element for element.
    let (entry, launch) = if intermediate.is_multiple_of(8)
        && packed.ptr.is_multiple_of(16)
        && y.ptr.is_multiple_of(16)
    {
        (
            "swiglu_vec8",
            elementwise_rows(OP, y.rows, y.width / 8)?.programmatic(ctx.tuning().pdl()),
        )
    } else {
        ("swiglu", launch)
    };
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &format!("::pie::linear::{entry}<{t}>"))).apply(launch),
        &[
            packed.arg(),
            y.arg(),
            width.arg(),
            stated(OP, fan)?.arg(),
            ctx.stage(),
        ],
    )
}

/// Whether routed GLU rows `y` may land read back through e4m3 a 1x128 block:
/// bf16, whole 128-column blocks.
#[cfg(feature = "cuda")]
#[must_use]
pub(crate) fn routed_e4m3_spans(y: &Tensor) -> bool {
    y.dtype == dtype::Dtype::Bf16 && y.width.is_multiple_of(128)
}
