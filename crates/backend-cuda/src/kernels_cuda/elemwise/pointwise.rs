//! Host-only: fallback launcher and tests for `kernels/cuda/elemwise/pointwise.cu`
//! (owned on CUDA by `kernels/cuda/elemwise/elemwise.poem`).

use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, flat_wide, kernel, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

const POINTWISE: &str = "elemwise/pointwise.cu";

pub fn residual_add(ctx: &Ctx, x: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.residual_add";
    let t = dtype_dispatch!(OP, y.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let (launch, n) = elementwise(OP, *y)?;
    // Rows of whole 16-byte groups add eight lanes a thread.
    if y.dtype == Dtype::Bf16 && y.width.is_multiple_of(8) && (y.ptr | x.ptr).is_multiple_of(16) {
        let lanes = u32::try_from(n / 8).unwrap_or(u32::MAX);
        return ctx.fire(
            OP,
            Fire::at(kernel(POINTWISE, "::pie::elemwise::residual_add_vec8"))
                .apply(Launch::flat(lanes, BLOCK).programmatic(ctx.tuning().pdl())),
            &[
                y.arg(),
                x.arg(),
                (n / 8).arg(),
                stated(OP, y.width / 8)?.arg(),
                ctx.stage(),
            ],
        );
    }
    ctx.fire(
        OP,
        Fire::at(kernel(
            POINTWISE,
            &format!("::pie::elemwise::residual_add<{t}>"),
        ))
        .apply(launch),
        &[
            y.arg(),
            x.arg(),
            n.arg(),
            stated(OP, y.width)?.arg(),
            ctx.stage(),
        ],
    )
}

/// `o = x * s[0]`: `x` scaled by the one scalar `s` holds (bf16 or f32), as
/// the reference floor's binary multiply computes it (in f32), on rows of
/// `o`'s shape and dtype.
pub fn scale_scalar(ctx: &Ctx, x: Tensor, s: Tensor, o: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.scale_scalar";
    let t = dtype_dispatch!(OP, o.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let ts = dtype_dispatch!(OP, s.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    if s.elements() != 1 || x.dtype != o.dtype || x.rows < o.rows || x.width != o.width {
        return Err(refuse(
            OP,
            format!(
                "a scale of {} elements over {} x {} {:?} into {} x {} {:?}",
                s.elements(),
                x.rows,
                x.width,
                x.dtype,
                o.rows,
                o.width,
                o.dtype
            ),
        ));
    }
    let (launch, n) = elementwise(OP, *o)?;
    if o.dtype == Dtype::Bf16 && o.width.is_multiple_of(8) && (o.ptr | x.ptr).is_multiple_of(16) {
        let lanes = u32::try_from(n / 8).unwrap_or(u32::MAX);
        return ctx.fire(
            OP,
            Fire::at(kernel(
                POINTWISE,
                &format!("::pie::elemwise::scale_scalar_vec8<{ts}>"),
            ))
            .apply(Launch::flat(lanes, BLOCK)),
            &[
                x.arg(),
                s.arg(),
                o.arg(),
                (n / 8).arg(),
                stated(OP, o.width / 8)?.arg(),
                ctx.stage(),
            ],
        );
    }
    ctx.fire(
        OP,
        Fire::at(kernel(
            POINTWISE,
            &format!("::pie::elemwise::scale_scalar<{t}, {ts}>"),
        ))
        .apply(launch),
        &[
            x.arg(),
            s.arg(),
            o.arg(),
            n.arg(),
            stated(OP, o.width)?.arg(),
            ctx.stage(),
        ],
    )
}

const BLOCK: u32 = 256;

/// GELU through erf.
pub fn gelu(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_unary(ctx, "elemwise.unary", "3", x, o)
}

fn fire_unary(
    ctx: &Ctx,
    op: &'static str,
    stamp: &str,
    x: Tensor,
    o: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, o.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    if x.dtype != o.dtype || x.rows < o.rows || x.width != o.width {
        return Err(refuse(
            op,
            format!(
                "the operand is {} x {} {:?} and the answer is {} x {} {:?}; an activation \
                 does not reshape",
                x.rows, x.width, x.dtype, o.rows, o.width, o.dtype
            ),
        ));
    }
    let n = o.elements();
    if n == 0 {
        return Err(refuse(op, "the element count is 0"));
    }
    ctx.fire(
        op,
        Fire::at(kernel(
            POINTWISE,
            &format!("::pie::elemwise::activation<{t}, {stamp}>"),
        ))
        .apply(flat_wide(op, n, BLOCK)?),
        &[
            x.arg(),
            o.arg(),
            (n as i64).arg(),
            stated(op, o.width)?.arg(),
            ctx.stage(),
        ],
    )
}
