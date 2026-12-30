use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, count, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;
use crate::kernels_cuda::voxels::{flat_elements, lanes_of};
use dtype::Dtype;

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

/// A per-head norm on its own lanes: a head of 8 to 512 elements (a power
/// of two) in planes that allow 16-byte reads, eight elements a lane. The
/// lanes a head, the launch and the head rows in all.
fn head_lanes(
    op: &'static str,
    y: &Tensor,
    head_dim: u32,
    planes: &[u64],
) -> Result<Option<(u32, Launch, i64)>, Error> {
    let lph = head_dim / VEC_WIDTH;
    if head_dim == 0
        || !head_dim.is_multiple_of(VEC_WIDTH)
        || !lph.is_power_of_two()
        || lph > WARP
        || !planes.iter().all(|p| p.is_multiple_of(16))
    {
        return Ok(None);
    }
    let total = u64::from(y.rows) * u64::from(y.width / head_dim);
    let blocks = u32::try_from(total.div_ceil(u64::from(BLOCK / lph)))
        .map_err(|_| refuse(op, format!("the grid will not launch: {total} head rows")))?;
    Ok(Some((
        lph,
        Launch::per_row(blocks, BLOCK),
        i64::try_from(total).unwrap_or(i64::MAX),
    )))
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
    if let Some((lph, lanes, total)) = head_lanes(op, y, per_head_dim, &[x.ptr, weight.ptr, y.ptr])?
    {
        let plus = template == OFFSET_BANK;
        return ctx.fire(
            op,
            Fire::at(kernel(
                NORM_UNIT,
                &format!("::pie::elemwise::rmsnorm_lanes<{t}, {lph}, {plus}>"),
            ))
            .apply(lanes),
            &[
                x.arg(),
                weight.arg(),
                y.arg(),
                total.arg(),
                eps.arg(),
                heads.arg(),
                ctx.stage(),
            ],
        );
    }
    ctx.fire(
        op,
        Fire::at(kernel(
            NORM_UNIT,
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
            NORM_UNIT,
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

const STATS_BLOCK: u32 = 1024;

/// One wavefront merges a (lane, group)'s splits.
const FINALIZE_BLOCK: u32 = 64;

const APPLY_BLOCK: u32 = 256;

/// Splits of a lane's rows at most: the one-wavefront merge
/// (`group_norm_finalize`) folds eight a lane.
const MAX_SPLITS: u32 = 512;

/// Rows a stats block reduces before the merge: a chosen granularity, not
/// a measured one.
const ROWS_PER_SPLIT: u32 = 256;

/// `base`: the row `grid` addresses `x`'s (and `o`'s) row 0 at.
#[allow(clippy::too_many_arguments)]
pub fn group_norm(
    ctx: &Ctx,
    x: Tensor,
    grid: Tensor,
    groups: u32,
    weight: Tensor,
    bias: Tensor,
    eps: f32,
    silu: bool,
    o: &mut Tensor,
    base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.group_norm";
    let elem = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    debug_assert!(
        o.rows == x.rows && o.width == x.width && o.dtype == x.dtype,
        "`{OP}` lands one row per input row"
    );
    let lanes = lanes_of(OP, "input", grid)?;
    let c = count(OP, "the channel count", x.width)?;
    let groups = count(OP, "the group count", groups)?;
    if !x.width.is_multiple_of(groups.unsigned_abs()) {
        return Err(refuse(
            OP,
            format!(
                "{} channels in {groups} groups: the width must divide by the groups",
                x.width
            ),
        ));
    }
    for (what, t) in [("weight", weight), ("bias", bias)] {
        if t.dtype != Dtype::F32 || t.elements() != u64::from(x.width) {
            return Err(refuse(
                OP,
                format!(
                    "the {what} is {}x{} {:?}; expected {} f32",
                    t.rows, t.width, t.dtype, x.width
                ),
            ));
        }
    }
    let rows = count(OP, "rows", x.rows)?;
    let splits = rows
        .unsigned_abs()
        .div_ceil(ROWS_PER_SPLIT)
        .clamp(1, MAX_SPLITS);
    let cells = usize::try_from(lanes)
        .ok()
        .and_then(|l| l.checked_mul(splits as usize))
        .and_then(|n| n.checked_mul(groups.unsigned_abs() as usize))
        .ok_or_else(|| refuse(OP, "the moments table overflows"))?;
    let partials = ctx.scratch(OP, "conv.group_norm.partials", cells * 16)? as u64;
    let stats = ctx.scratch(OP, "conv.group_norm.stats", cells * 8)? as u64;
    let splits = stated(OP, splits)?;
    let base = stated(OP, base)?;

    ctx.fire(
        OP,
        Fire::at(kernel(
            NORM_UNIT,
            &format!("::pie::elemwise::group_norm_stats<{elem}, 1024>"),
        ))
        .apply(Launch::grid(
            // a block reads at most `STATS_BLOCK` groups
            [
                splits.unsigned_abs(),
                lanes.unsigned_abs(),
                groups.unsigned_abs().div_ceil(STATS_BLOCK),
            ],
            [STATS_BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            grid.arg(),
            partials.arg(),
            c.arg(),
            groups.arg(),
            splits.arg(),
            base.arg(),
        ],
    )?;
    ctx.fire(
        OP,
        Fire::at(kernel(NORM_UNIT, "::pie::elemwise::group_norm_finalize")).apply(Launch::grid(
            [groups.unsigned_abs(), lanes.unsigned_abs(), 1],
            [FINALIZE_BLOCK, 1, 1],
        )),
        &[
            partials.arg(),
            stats.arg(),
            groups.arg(),
            splits.arg(),
            eps.arg(),
        ],
    )?;
    let (blocks, total) = flat_elements(OP, x, APPLY_BLOCK)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            NORM_UNIT,
            &format!("::pie::elemwise::group_norm_apply<{elem}, {silu}>"),
        ))
        .apply(Launch::grid([blocks, 1, 1], [APPLY_BLOCK, 1, 1])),
        &[
            x.arg(),
            grid.arg(),
            stats.arg(),
            weight.arg(),
            bias.arg(),
            o.arg(),
            c.arg(),
            groups.arg(),
            lanes.arg(),
            base.arg(),
            total.arg(),
        ],
    )
}
