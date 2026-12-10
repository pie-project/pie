//! Host-only: fallback launcher and tests for `kernels/cuda/elemwise/pointwise.cu`
//! (owned on CUDA by `kernels/cuda/elemwise/elemwise.poem`).

use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, flat_wide, kernel, nonzero, refuse, stated,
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

pub fn add_bias(ctx: &Ctx, bias: Tensor, out: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.add_bias";
    let t = dtype_dispatch!(OP, out.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let tb = dtype_dispatch!(OP, bias.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    nonzero(OP, "rows", out.rows)?;
    let width = stated(OP, nonzero(OP, "the biased row's width", out.width)?)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            POINTWISE,
            &format!("::pie::elemwise::add_bias<{t}, {tb}>"),
        ))
        .apply(route_rows(out.rows, out.width)),
        &[out.arg(), bias.arg(), width.arg(), ctx.stage()],
    )
}

const BLOCK: u32 = 256;

pub fn silu(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_unary(ctx, "elemwise.unary", "0", x, o)
}

/// GELU through erf.
pub fn gelu(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_unary(ctx, "elemwise.unary", "3", x, o)
}

/// SnakeBeta over `x` in place, `alpha` and `beta` (f32 logs) a channel each.
pub fn snake(ctx: &Ctx, alpha: Tensor, beta: Tensor, x: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.snake";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    for p in [alpha, beta] {
        if p.dtype != Dtype::F32 || p.elements() < u64::from(x.width) {
            return Err(refuse(
                OP,
                format!(
                    "a parameter of {} {:?} for {} channels",
                    p.elements(),
                    p.dtype,
                    x.width
                ),
            ));
        }
    }
    let (launch, n) = elementwise(OP, *x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(POINTWISE, &format!("::pie::elemwise::snake<{t}>"))).apply(launch),
        &[
            x.arg(),
            alpha.arg(),
            beta.arg(),
            n.arg(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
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

pub fn clamp(ctx: &Ctx, lo: f32, hi: f32, x: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.clamp";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(lo <= hi) {
        return Err(refuse(
            OP,
            format!(
                "the bounds {lo} and {hi} cross, and a clamp between them is the constant {hi}"
            ),
        ));
    }
    let n = x.elements();
    let lanes = u32::try_from(n).map_err(|_| {
        refuse(
            OP,
            format!("{n} elements do not fit a 32-bit launch extent"),
        )
    })?;
    nonzero(OP, "the element count", lanes)?;
    ctx.fire(
        OP,
        Fire::at(kernel(POINTWISE, &format!("::pie::elemwise::clamp<{t}>")))
            .apply(Launch::flat(lanes, BLOCK)),
        &[
            x.arg(),
            lo.arg(),
            hi.arg(),
            n.arg(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
}

pub fn clamp_learned(ctx: &Ctx, lo: Tensor, hi: Tensor, x: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.clamp";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    for (what, bound) in [("lower", lo), ("upper", hi)] {
        if bound.dtype != x.dtype {
            return Err(refuse(
                OP,
                format!(
                    "the {what} bound is {:?} and the rows it clamps are {:?}; a learned bound \
                     rides the activation's element",
                    bound.dtype, x.dtype
                ),
            ));
        }
        if bound.elements() != 1 {
            return Err(refuse(
                OP,
                format!(
                    "the {what} bound is a {} x {} plane, and this clamp reads one scalar",
                    bound.rows, bound.width
                ),
            ));
        }
    }
    let n = x.elements();
    let lanes = u32::try_from(n).map_err(|_| {
        refuse(
            OP,
            format!("{n} elements do not fit a 32-bit launch extent"),
        )
    })?;
    nonzero(OP, "the element count", lanes)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            POINTWISE,
            &format!("::pie::elemwise::clamp_learned<{t}>"),
        ))
        .apply(Launch::flat(lanes, BLOCK)),
        &[
            x.arg(),
            lo.arg(),
            hi.arg(),
            n.arg(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
}
