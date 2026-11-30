use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated};
use crate::kernels_cuda::tensor::Tensor;

/// The most blocks a grid-stride sweep launches: enough to fill the device,
/// however far the launch's stated extent is padded past its live rows.
pub(crate) const SWEEP_BLOCKS: u64 = 2048;

/// A grid-stride sweep over `n` elements, `per` a thread.
#[allow(clippy::cast_possible_truncation)]
pub(crate) fn sweep(n: u64, per: u64) -> Launch {
    let units = n.div_ceil(per.max(1));
    let blocks = units.div_ceil(u64::from(BLOCK)).clamp(1, SWEEP_BLOCKS);
    Launch::grid([blocks as u32, 1, 1], [BLOCK, 1, 1])
}

pub fn residual_add(ctx: &Ctx, x: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.residual_add";
    let t = dtype_dispatch!(OP, y.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let n = elementwise(OP, *y)?.n.unsigned_abs();
    let packed = y.width.is_multiple_of(8) && x.ptr.is_multiple_of(16) && y.ptr.is_multiple_of(16);
    ctx.fire(
        OP,
        Fire::at(kernel(
            NORM_UNIT,
            &format!("::pie::elemwise::residual_add<{t}>"),
        ))
        .apply(sweep(n, if packed { 8 } else { 1 })),
        &[
            y.arg(),
            x.arg(),
            n.arg(),
            stated(OP, y.width)?.arg(),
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
            NORM_UNIT,
            &format!("::pie::elemwise::add_bias<{t}, {tb}>"),
        ))
        .apply(route_rows(out.rows, out.width)),
        &[out.arg(), bias.arg(), width.arg(), ctx.stage()],
    )
}

pub fn silu_scaled(ctx: &Ctx, s: f32, x: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.act";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let sweep = elementwise(OP, *x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            NORM_UNIT,
            &format!("::pie::elemwise::silu_scaled<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            s.arg(),
            sweep.count(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
}

pub fn mul_scalar(ctx: &Ctx, s: f32, x: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.act";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let sweep = elementwise(OP, *x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            NORM_UNIT,
            &format!("::pie::elemwise::mul_scalar<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            s.arg(),
            sweep.count(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
}

pub fn scale(ctx: &Ctx, s: Tensor, x: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.act";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let sweep = elementwise(OP, *x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            NORM_UNIT,
            &format!("::pie::elemwise::scale<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            s.arg(),
            sweep.count(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
}

const ACTIVATION_UNIT: &str = "elemwise/pointwise.hip";

/// Fills every element of `y` with `value` (cast from `f32` to `y.dtype`).
pub fn fill(ctx: &Ctx, value: f32, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.fill";
    let t = dtype_dispatch!(OP, y.dtype, {
        F32 => "float",
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        I32 => "::pie::i32",
        U32 => "::pie::u32",
        I64 => "long long",
    });
    let sweep = elementwise(OP, *y)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            ACTIVATION_UNIT,
            &format!("::pie::elemwise::fill<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            y.arg(),
            value.arg(),
            sweep.count(),
            stated(OP, y.width)?.arg(),
            ctx.stage(),
        ],
    )
}

/// Writes the column index `0..y.width` into every row of `y`.
pub fn iota(ctx: &Ctx, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.iota";
    let t = dtype_dispatch!(OP, y.dtype, {
        F32 => "float",
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        I32 => "::pie::i32",
        U32 => "::pie::u32",
        I64 => "long long",
    });
    let sweep = elementwise(OP, *y)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            ACTIVATION_UNIT,
            &format!("::pie::elemwise::iota<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            y.arg(),
            sweep.count(),
            stated(OP, y.width)?.arg(),
            ctx.stage(),
        ],
    )
}

const BLOCK: u32 = 256;

pub fn silu(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_unary(ctx, "elemwise.act", "0", x, o)
}

pub fn tanh(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_unary(ctx, "elemwise.act", "1", x, o)
}

pub fn gelu_tanh(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    crate::kernels_cuda::linear::glu::gelu_tanh(ctx, x, 1, o)
}

pub fn sqrt(ctx: &Ctx, x: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_unary(ctx, "elemwise.act", "2", x, o)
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
    let sweep = elementwise(op, *o)?;
    ctx.fire(
        op,
        Fire::at(kernel(
            ACTIVATION_UNIT,
            &format!(
                "::pie::elemwise::activation<{t}, {stamp}, {}>",
                sweep.index()
            ),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            o.arg(),
            sweep.count(),
            stated(op, o.width)?.arg(),
            ctx.stage(),
        ],
    )
}

const BINARY_UNIT: &str = "elemwise/pointwise.hip";

pub fn add(ctx: &Ctx, x: Tensor, y: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_binary(ctx, "elemwise.binary", "0", x, y, o)
}

pub fn mul(ctx: &Ctx, x: Tensor, y: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_binary(ctx, "elemwise.binary", "1", x, y, o)
}

pub fn div(ctx: &Ctx, x: Tensor, y: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_binary(ctx, "elemwise.binary", "2", x, y, o)
}

/// `x - y·floor(x / y)`: floored, as Python's `%`.
pub fn modulo(ctx: &Ctx, x: Tensor, y: Tensor, o: &mut Tensor) -> Result<(), Error> {
    fire_binary(ctx, "elemwise.binary", "3", x, y, o)
}

fn fire_binary(
    ctx: &Ctx,
    op: &'static str,
    stamp: &str,
    x: Tensor,
    y: Tensor,
    o: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, o.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    for (what, plane) in [("left", x), ("right", y)] {
        if plane.dtype != o.dtype || plane.rows < o.rows || plane.width != o.width {
            return Err(refuse(
                op,
                format!(
                    "the {what} operand is {} x {} {:?} and the answer is {} x {} {:?}; \
                     this op does not broadcast",
                    plane.rows, plane.width, plane.dtype, o.rows, o.width, o.dtype
                ),
            ));
        }
    }
    let sweep = elementwise(op, *o)?;
    ctx.fire(
        op,
        Fire::at(kernel(
            BINARY_UNIT,
            &format!("::pie::elemwise::binary<{t}, {stamp}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            y.arg(),
            o.arg(),
            sweep.count(),
            stated(op, o.width)?.arg(),
            ctx.stage(),
        ],
    )
}

const CLIP_UNIT: &str = "elemwise/clip.hip";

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
    let sweep = elementwise(OP, *x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            CLIP_UNIT,
            &format!("::pie::elemwise::clamp<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            lo.arg(),
            hi.arg(),
            sweep.count(),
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
    let sweep = elementwise(OP, *x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            CLIP_UNIT,
            &format!("::pie::elemwise::clamp_learned<{t}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            lo.arg(),
            hi.arg(),
            sweep.count(),
            stated(OP, x.width)?.arg(),
            ctx.stage(),
        ],
    )
}
