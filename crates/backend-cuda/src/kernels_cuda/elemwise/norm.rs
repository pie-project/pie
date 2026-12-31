//! Host-only: fallback launcher and tests for `kernels/cuda/elemwise/norm.cu`
//! (referenced on CUDA by `kernels/cuda/conv/conv.poem`).

use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, aligned16, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;
const NORM: &str = "elemwise/norm.cu";

fn rows_per_head(op: &'static str, rows: u32, width: u32, head_dim: u32) -> Result<Launch, Error> {
    nonzero(op, "rows", rows)?;
    if head_dim == 0 {
        return Ok(Launch::per_row(rows, BLOCK));
    }
    if width == 0 || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            op,
            format!("the {width}-wide row is not a whole number of {head_dim}-wide heads"),
        ));
    }
    let blocks = rows.checked_mul(width / head_dim).ok_or_else(|| {
        refuse(
            op,
            format!(
                "the grid will not launch: {rows} rows x {} heads",
                width / head_dim
            ),
        )
    })?;
    Ok(Launch::per_row(blocks, BLOCK))
}

/// `rmsnorm(x) * weight` over whole rows (the rates' measured elementwise pass).
pub fn rmsnorm(
    ctx: &Ctx,
    x: Tensor,
    weight: Tensor,
    eps: f32,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rmsnorm";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let hidden = stated(OP, nonzero(OP, "the normed width", y.width)?)?;
    let launch = Launch::per_row(nonzero(OP, "rows", y.rows)?, BLOCK);
    // A whole row's norm (no heads) in 16-byte runs a thread, read once.
    let runs = y.width.div_ceil(8 * BLOCK);
    if ctx.tuning().rows_vec()
        && y.width > 256
        && y.width.is_multiple_of(8)
        && runs <= 4
        && x.width.is_multiple_of(8)
        && [x.ptr, weight.ptr, y.ptr].iter().all(|&at| aligned16(at))
    {
        let runs = runs.next_power_of_two();
        return ctx.fire(
            OP,
            Fire::at(kernel(
                NORM,
                &format!("::pie::elemwise::rmsnorm_runs<{t}, {runs}, false>"),
            ))
            .apply(Launch::grid([y.rows, 1, 1], [BLOCK, 1, 1]).programmatic(ctx.tuning().pdl())),
            &[
                x.arg(),
                weight.arg(),
                y.arg(),
                hidden.arg(),
                hidden.arg(),
                hidden.arg(),
                eps.arg(),
                ctx.stage(),
            ],
        );
    }
    if ctx.tuning().rows_vec()
        && matches!(y.width, 128 | 256)
        && [x.ptr, weight.ptr, y.ptr].iter().all(|&at| aligned16(at))
    {
        return ctx.fire(
            OP,
            Fire::at(kernel(
                NORM,
                &format!(
                    "::pie::elemwise::rmsnorm_in_warp<{t}, {}, false>",
                    y.width / 32
                ),
            ))
            .apply(Launch::grid([y.rows.div_ceil(8), 1, 1], [BLOCK, 1, 1])),
            &[
                x.arg(),
                weight.arg(),
                y.arg(),
                stated(OP, y.rows)?.arg(),
                eps.arg(),
                1i32.arg(),
                ctx.stage(),
            ],
        );
    }
    // A whole row of 2048 to 8192 held in registers, read once.
    if matches!(y.width, 2048 | 4096 | 8192) {
        return ctx.fire(
            OP,
            Fire::at(kernel(
                NORM,
                &format!(
                    "::pie::elemwise::rmsnorm_held<{t}, {}, false>",
                    y.width / 256
                ),
            ))
            .apply(launch),
            &[x.arg(), weight.arg(), y.arg(), eps.arg(), ctx.stage()],
        );
    }
    ctx.fire(
        OP,
        Fire::at(kernel(NORM, &format!("::pie::elemwise::rmsnorm<{t}, 256>"))).apply(launch),
        &[
            x.arg(),
            weight.arg(),
            y.arg(),
            hidden.arg(),
            hidden.arg(),
            hidden.arg(),
            eps.arg(),
            1i32.arg(),
            ctx.stage(),
        ],
    )
}

/// Each `group`-wide run of `x`'s rows RMS-normed into `y` and scaled by
/// its own `weight`s (`1 + weight` under `plus_one`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rmsnorm_grouped(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    weight: Tensor,
    group: u32,
    eps: f32,
    plus_one: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let group = nonzero(op, "the group width", group)?;
    if y.width == 0 || !y.width.is_multiple_of(group) {
        return Err(refuse(
            op,
            format!(
                "the {}-wide row is not a whole number of {group}-wide groups",
                y.width
            ),
        ));
    }
    debug_assert_eq!(
        weight.width * weight.rows.max(1),
        y.width,
        "the weight spans the row's full width"
    );
    let groups = y.width / group;
    let launch = rows_per_head(op, y.rows, y.width, group)?;
    ctx.fire(
        op,
        Fire::at(kernel(
            NORM,
            &format!("::pie::elemwise::rmsnorm_grouped<{t}, 256, {plus_one}>"),
        ))
        .apply(launch),
        &[
            x.arg(),
            weight.arg(),
            y.arg(),
            stated(op, group)?.arg(),
            stated(op, groups)?.arg(),
            eps.arg(),
            ctx.stage(),
        ],
    )
}

const BLOCK: u32 = 256;
