use crate::kernels_cuda::elemwise::Sweep;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;

const FILE: &str = "linear/glu.hip";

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

/// The launch of a packed GLU's eight-a-thread form, where the halves are
/// whole eights in 16-byte aligned planes.
fn vec8(packed: Tensor, intermediate: u32, y: &Tensor) -> Option<Launch> {
    (intermediate.is_multiple_of(8) && packed.ptr.is_multiple_of(16) && y.ptr.is_multiple_of(16))
        .then(|| {
            Launch::grid(
                [y.rows, (intermediate / 8).div_ceil(BLOCK), 1],
                [BLOCK, 1, 1],
            )
        })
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
    let (entry, launch) = vec8(packed, intermediate, y).map_or(
        (format!("::pie::linear::mlp_swiglu<{t}>"), launch),
        |packs| (format!("::pie::linear::mlp_swiglu_vec8<{t}>"), packs),
    );
    ctx.fire(
        OP,
        Fire::at(kernel(FILE, &entry)).apply(launch),
        &[
            packed.arg(),
            y.arg(),
            width.arg(),
            stated(OP, fan)?.arg(),
            ctx.stage(),
        ],
    )
}

pub fn swiglu_clamp(
    ctx: &Ctx,
    packed: Tensor,
    intermediate: u32,
    fan: u32,
    limit: f32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let t = dtype_dispatch!(OP, packed.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let (launch, width) = packed_halves(OP, packed, intermediate, fan, y)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::mlp_swiglu_clamp<{t}>"),
        ))
        .apply(launch),
        &[
            packed.arg(),
            y.arg(),
            width.arg(),
            limit.arg(),
            stated(OP, fan)?.arg(),
            ctx.stage(),
        ],
    )
}

/// A flat sweep over the activation's elements, a thread each.
fn flat_sweep(op: &'static str, y: &Tensor) -> Result<Sweep, Error> {
    let n = crate::kernels_cuda::elemwise::element_count(op, "the activation's element count", y)?;
    Ok(Sweep::of(n, BLOCK))
}

pub fn gelu_tanh(ctx: &Ctx, x: Tensor, fan: u32, y: &mut Tensor) -> Result<(), Error> {
    act(ctx, "linear.gelu_tanh", false, x, fan, y)
}

fn act(
    ctx: &Ctx,
    op: &'static str,
    relu2: bool,
    x: Tensor,
    fan: u32,
    y: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(
        op,
        x.dtype,
        { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" }
    );
    let sweep = flat_sweep(op, y)?;
    ctx.fire(
        op,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::mlp_act<{t}, {relu2}, {}>", sweep.index()),
        ))
        .apply(sweep.launch),
        &[
            x.arg(),
            y.arg(),
            sweep.count(),
            stated(op, y.width)?.arg(),
            stated(op, fan)?.arg(),
            ctx.stage(),
        ],
    )
}
