//! Host-only: fallback launcher and tests for `kernels/cuda/elemwise/norm.cu`
//! (referenced on CUDA by `kernels/cuda/conv/conv.poem`).

use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, aligned16, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;
const NORM: &str = "elemwise/norm.cu";

const ABSOLUTE_BANK: &str = "rmsnorm";

const OFFSET_BANK: &str = "rmsnorm_plus_one";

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

const fn per_head_split(width: u32, head_dim: u32) -> u32 {
    #[allow(clippy::manual_checked_ops)]
    if head_dim == 0 { 1 } else { width / head_dim }
}

#[allow(clippy::too_many_arguments)]
fn rms_row(
    ctx: &Ctx,
    op: &'static str,
    template: &'static str,
    x: Tensor,
    weight: Tensor,
    y: &mut Tensor,
    per_head_dim: u32,
    eps: f32,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let hidden = stated(
        op,
        nonzero(
            op,
            "the normed width",
            if per_head_dim == 0 {
                y.width
            } else {
                per_head_dim
            },
        )?,
    )?;
    let launch = rows_per_head(op, y.rows, y.width, per_head_dim)?;
    let heads = stated(op, per_head_split(y.width, per_head_dim))?;
    let width = if per_head_dim == 0 {
        y.width
    } else {
        per_head_dim
    };
    // A whole row's norm (no heads) in 16-byte runs a thread, read once.
    let runs = y.width.div_ceil(8 * BLOCK);
    if ctx.tuning().rows_vec()
        && per_head_dim == 0
        && y.width > 256
        && y.width.is_multiple_of(8)
        && runs <= 4
        && x.width.is_multiple_of(8)
        && [x.ptr, weight.ptr, y.ptr].iter().all(|&at| aligned16(at))
    {
        let plus_one = template == OFFSET_BANK;
        let runs = runs.next_power_of_two();
        return ctx.fire(
            op,
            Fire::at(kernel(
                NORM,
                &format!("::pie::elemwise::rmsnorm_runs<{t}, {runs}, {plus_one}>"),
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
        && (width == 128 || width == 256)
        && [x.ptr, weight.ptr, y.ptr].iter().all(|&at| aligned16(at))
    {
        let units = y
            .rows
            .checked_mul(per_head_split(y.width, per_head_dim))
            .ok_or_else(|| {
                refuse(
                    op,
                    format!(
                        "{} rows of {} heads overflow a grid",
                        y.rows,
                        y.width / width
                    ),
                )
            })?;
        let plus_one = template == OFFSET_BANK;
        return ctx.fire(
            op,
            Fire::at(kernel(
                NORM,
                &format!(
                    "::pie::elemwise::rmsnorm_in_warp<{t}, {}, {plus_one}>",
                    width / 32
                ),
            ))
            .apply(Launch::grid([units.div_ceil(8), 1, 1], [BLOCK, 1, 1])),
            &[
                x.arg(),
                weight.arg(),
                y.arg(),
                stated(op, units)?.arg(),
                eps.arg(),
                heads.arg(),
                ctx.stage(),
            ],
        );
    }
    // A whole row of 2048 to 8192 held in registers, read once.
    if per_head_dim == 0 && matches!(width, 2048 | 4096 | 8192) {
        let plus_one = template == OFFSET_BANK;
        return ctx.fire(
            op,
            Fire::at(kernel(
                NORM,
                &format!(
                    "::pie::elemwise::rmsnorm_held<{t}, {}, {plus_one}>",
                    width / 256
                ),
            ))
            .apply(launch),
            &[x.arg(), weight.arg(), y.arg(), eps.arg(), ctx.stage()],
        );
    }
    ctx.fire(
        op,
        Fire::at(kernel(
            NORM,
            &format!("::pie::elemwise::{template}<{t}, 256>"),
        ))
        .apply(launch),
        &[
            x.arg(),
            weight.arg(),
            y.arg(),
            hidden.arg(),
            hidden.arg(),
            hidden.arg(),
            eps.arg(),
            heads.arg(),
            ctx.stage(),
        ],
    )
}

pub fn rmsnorm(
    ctx: &Ctx,
    x: Tensor,
    weight: Tensor,
    eps: f32,
    y: &mut Tensor,
) -> Result<(), Error> {
    rms_row(ctx, "elemwise.rmsnorm", ABSOLUTE_BANK, x, weight, y, 0, eps)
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
