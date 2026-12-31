//! Resampling over clip tables (`conv.upsample`, `conv.pixel_shuffle`,
//! `conv.pixel_unshuffle`, `conv.avg_down`, `conv.max_down`,
//! `conv.resize_bilinear`), from
//! `kernels/conv/resample.slang`.

use dtype::Dtype;

use super::{clip_pair, row_grid};
use crate::kernels_slang::encode::{
    Arg, ArgValue, Ctx, Fire, dtype_dispatch, flat_grid, nonzero, refuse,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Placed;

const RESAMPLE: &str = "conv/resample.slang";

/// Fire `entry` over `y`'s rows, a pair of its columns a lane; `scalars`
/// follow the four planes, the row count and span after them, then `bases`: `x`'s and
/// `y`'s first row in the grids' fire-wide rows, nonzero in a segmented fire's window; last
/// where the window starts in each plane.
fn fire(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    [x, grid, o_grid, y]: [Placed; 4],
    scalars: &[ArgValue],
    bases: [u32; 2],
) -> Result<(), Error> {
    if y.rows == 0 {
        return Ok(());
    }
    nonzero(op, "the row's width", y.width)?;
    let (mut entry, (mut shape, span)) = (entry, row_grid(y.width.div_ceil(2), y.rows, 256));
    if y.dtype == Dtype::Bf16 && !y.width.is_multiple_of(2) {
        // Rows that start or end mid-word land flat.
        let total = u64::from(y.rows) * u64::from(y.width);
        // (the first may be its word's second value)
        let lanes = u32::try_from((total + u64::from(y.at % 2)).div_ceil(2)).map_err(|_| {
            refuse(
                op,
                format!("{total} values is more than one launch addresses"),
            )
        })?;
        shape = flat_grid(lanes);
        entry = match entry {
            "conv_resample_upsample_bf16" => "conv_resample_upsample_flat_bf16",
            "conv_resample_shuffle_bf16" => "conv_resample_shuffle_flat_bf16",
            "conv_resample_unshuffle_bf16" => "conv_resample_unshuffle_flat_bf16",
            "conv_resample_avg_down_bf16" => "conv_resample_avg_down_flat_bf16",
            "conv_resample_max_down_bf16" => "conv_resample_max_down_flat_bf16",
            "conv_resample_bilinear_bf16" => "conv_resample_bilinear_flat_bf16",
            other => unreachable!("`{other}` lands no bf16 row"),
        };
    }
    let mut args = vec![x.arg(), grid.arg(), y.arg_mut(), o_grid.arg()];
    args.extend_from_slice(scalars);
    args.push(y.rows.arg());
    args.push(span.arg());
    args.push(bases[0].arg());
    args.push(bases[1].arg());
    args.extend([x, grid, y, o_grid].map(|plane| plane.at.arg()));
    ctx.fire(Fire::at(RESAMPLE, entry).apply(shape), &args)
}

/// Nearest upsampling by `factor` in `(t, h, w)`; with
/// `keep_first_frame`, the first frame is not repeated.
#[allow(clippy::too_many_arguments)]
pub fn upsample_nearest(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    factor: [u32; 3],
    keep_first_frame: bool,
    o_grid: impl Into<Placed>,
    y: impl Into<Placed>,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.upsample";
    let [x, grid, o_grid, y]: [Placed; 4] = [x.into(), grid.into(), o_grid.into(), y.into()];
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "conv_resample_upsample_bf16",
        F32 => "conv_resample_upsample_f32",
    });
    let clips = clip_pair(OP, grid.of, o_grid.of)?;
    if x.width != y.width || x.dtype != y.dtype {
        return Err(refuse(
            OP,
            format!(
                "an upsample does not reshape: {} {:?} into {} {:?}",
                x.width, x.dtype, y.width, y.dtype
            ),
        ));
    }
    fire(
        ctx,
        OP,
        entry,
        [x, grid, o_grid, y],
        &[
            y.width.arg(),
            clips.arg(),
            factor[0].arg(),
            factor[1].arg(),
            factor[2].arg(),
            u32::from(keep_first_frame).arg(),
        ],
        bases,
    )
}

/// Channel blocks of `r[0] r[1] r[2]` spread into time and space, the
/// first `trim_t` frames dropped.
#[allow(clippy::too_many_arguments)]
pub fn pixel_shuffle(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    r: [u32; 3],
    trim_t: u32,
    o_grid: impl Into<Placed>,
    y: impl Into<Placed>,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.pixel_shuffle";
    let [x, grid, o_grid, y]: [Placed; 4] = [x.into(), grid.into(), o_grid.into(), y.into()];
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "conv_resample_shuffle_bf16",
        F32 => "conv_resample_shuffle_f32",
    });
    let clips = clip_pair(OP, grid.of, o_grid.of)?;
    let block = r[0] * r[1] * r[2];
    if block == 0 || x.width != y.width * block || x.dtype != y.dtype {
        return Err(refuse(
            OP,
            format!(
                "a shuffle by {r:?} takes {} channels into {} and was handed {} {:?} into {} {:?}",
                y.width * block,
                y.width,
                x.width,
                x.dtype,
                y.width,
                y.dtype
            ),
        ));
    }
    fire(
        ctx,
        OP,
        entry,
        [x, grid, o_grid, y],
        &[
            y.width.arg(),
            clips.arg(),
            r[0].arg(),
            r[1].arg(),
            r[2].arg(),
            trim_t.arg(),
        ],
        bases,
    )
}

pub fn pixel_unshuffle(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    r: [u32; 3],
    o_grid: impl Into<Placed>,
    y: impl Into<Placed>,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.pixel_unshuffle";
    let [x, grid, o_grid, y]: [Placed; 4] = [x.into(), grid.into(), o_grid.into(), y.into()];
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "conv_resample_unshuffle_bf16",
        F32 => "conv_resample_unshuffle_f32",
    });
    let clips = clip_pair(OP, grid.of, o_grid.of)?;
    let block = r[0] * r[1] * r[2];
    if block == 0 || y.width != x.width * block || x.dtype != y.dtype {
        return Err(refuse(
            OP,
            format!(
                "an unshuffle by {r:?} takes {} channels into {} and was handed {} {:?} into {} {:?}",
                x.width,
                x.width * block,
                x.width,
                x.dtype,
                y.width,
                y.dtype
            ),
        ));
    }
    fire(
        ctx,
        OP,
        entry,
        [x, grid, o_grid, y],
        &[
            x.width.arg(),
            clips.arg(),
            r[0].arg(),
            r[1].arg(),
            r[2].arg(),
        ],
        bases,
    )
}

/// The unshuffle by `factor`, each output channel the mean of a run of
/// `group` unshuffled ones; time is front-padded to a multiple of
/// `factor[0]`.
#[allow(clippy::too_many_arguments)]
pub fn avg_down(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    factor: [u32; 3],
    group: u32,
    o_grid: impl Into<Placed>,
    y: impl Into<Placed>,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.avg_down";
    let [x, grid, o_grid, y]: [Placed; 4] = [x.into(), grid.into(), o_grid.into(), y.into()];
    if x.dtype != Dtype::Bf16 || y.dtype != Dtype::Bf16 {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: x.dtype,
        });
    }
    let clips = clip_pair(OP, grid.of, o_grid.of)?;
    let block = factor[0] * factor[1] * factor[2];
    let group = nonzero(OP, "the averaged run", group)?;
    if block == 0 || !(x.width * block).is_multiple_of(group) || y.width != x.width * block / group
    {
        return Err(refuse(
            OP,
            format!(
                "an avg-down by {factor:?} in runs of {group} takes {} channels into {} \
                 and was handed {} into {}",
                x.width,
                x.width * block / group,
                x.width,
                y.width
            ),
        ));
    }
    fire(
        ctx,
        OP,
        "conv_resample_avg_down_bf16",
        [x, grid, o_grid, y],
        &[
            x.width.arg(),
            clips.arg(),
            factor[0].arg(),
            factor[1].arg(),
            factor[2].arg(),
            group.arg(),
        ],
        bases,
    )
}

/// Each channel's largest value over its `factor` block, a clip's time padded
/// at its front to whole blocks by frames that hold nothing.
pub fn max_down(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    factor: [u32; 3],
    o_grid: impl Into<Placed>,
    y: impl Into<Placed>,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.max_down";
    let [x, grid, o_grid, y]: [Placed; 4] = [x.into(), grid.into(), o_grid.into(), y.into()];
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "conv_resample_max_down_bf16",
        F32 => "conv_resample_max_down_f32",
    });
    if factor.contains(&0) {
        return Err(refuse(OP, format!("a block of {factor:?} holds nothing")));
    }
    resampled(ctx, OP, entry, [x, grid, o_grid, y], factor, 0, bases)
}

/// Each frame's plane resampled bilinearly onto `o_grid`'s extent, the
/// corners' centres on each other where `align_corners`.
pub fn resize_bilinear(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    align_corners: bool,
    o_grid: impl Into<Placed>,
    y: impl Into<Placed>,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.resize_bilinear";
    let [x, grid, o_grid, y]: [Placed; 4] = [x.into(), grid.into(), o_grid.into(), y.into()];
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "conv_resample_bilinear_bf16",
        F32 => "conv_resample_bilinear_f32",
    });
    let align = u32::from(align_corners);
    resampled(ctx, OP, entry, [x, grid, o_grid, y], [1; 3], align, bases)
}

/// `entry` over planes of one width and element.
fn resampled(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    [x, grid, o_grid, y]: [Placed; 4],
    factor: [u32; 3],
    p3: u32,
    bases: [u32; 2],
) -> Result<(), Error> {
    let clips = clip_pair(op, grid.of, o_grid.of)?;
    if x.width != y.width || x.dtype != y.dtype {
        return Err(refuse(
            op,
            format!(
                "{} {:?} into {} {:?}: the channels are kept",
                x.width, x.dtype, y.width, y.dtype
            ),
        ));
    }
    let scalars = [y.width, clips, factor[0], factor[1], factor[2], p3].map(|v| v.arg());
    fire(ctx, op, entry, [x, grid, o_grid, y], &scalars, bases)
}
