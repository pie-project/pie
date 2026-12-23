use dtype::Dtype;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;

const FILE: &str = "conv/resample.metal";

fn grid_of(op: &'static str, columns: u32, rows: u32) -> Result<Grid, Error> {
    nonzero(op, "the row's width", columns)?;
    Ok(Grid::of([columns, rows, 1], [256.min(columns), 1, 1]))
}

#[allow(clippy::too_many_arguments)]
pub fn upsample_nearest(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    factor: [u32; 3],
    keep_first_frame: bool,
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.upsample";
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "upsample_nearest_bfloat16",
        F32 => "upsample_nearest_float32",
    });
    let clips = super::clip_pair(OP, grid, o_grid)?;
    if x.width != y.width {
        return Err(refuse(
            OP,
            format!("an upsample does not reshape: {} into {}", x.width, y.width),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, entry).apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            o_grid.arg(),
            y.width.arg(),
            clips.arg(),
            factor[0].arg(),
            factor[1].arg(),
            factor[2].arg(),
            u32::from(keep_first_frame).arg(),
            bases[0].arg(),
            bases[1].arg(),
        ],
    )
}

/// `bases` (`[x, y]`): `x`'s and `y`'s row 0 in the grids' fire-wide rows, nonzero in a
/// segmented fire's window.
#[allow(clippy::too_many_arguments)]
pub fn pixel_shuffle(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    r: [u32; 3],
    trim_t: u32,
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.pixel_shuffle";
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "pixel_shuffle_bfloat16",
        F32 => "pixel_shuffle_float32",
    });
    let clips = super::clip_pair(OP, grid, o_grid)?;
    let block = r[0] * r[1] * r[2];
    if block == 0 || x.width != y.width * block {
        return Err(refuse(
            OP,
            format!(
                "a shuffle by {r:?} takes {} channels into {} and was handed {} into {}",
                y.width * block,
                y.width,
                x.width,
                y.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, entry).apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            o_grid.arg(),
            y.width.arg(),
            clips.arg(),
            r[0].arg(),
            r[1].arg(),
            r[2].arg(),
            trim_t.arg(),
            bases[0].arg(),
            bases[1].arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn pixel_unshuffle(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    r: [u32; 3],
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.pixel_unshuffle";
    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "pixel_unshuffle_bfloat16",
        F32 => "pixel_unshuffle_float32",
    });
    let clips = super::clip_pair(OP, grid, o_grid)?;
    let block = r[0] * r[1] * r[2];
    if block == 0 || y.width != x.width * block {
        return Err(refuse(
            OP,
            format!(
                "an unshuffle by {r:?} takes {} channels into {} and was handed {} into {}",
                x.width,
                x.width * block,
                x.width,
                y.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, entry).apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            o_grid.arg(),
            x.width.arg(),
            clips.arg(),
            r[0].arg(),
            r[1].arg(),
            r[2].arg(),
            bases[0].arg(),
            bases[1].arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub fn avg_down(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    factor: [u32; 3],
    group: u32,
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.avg_down";
    if x.dtype != Dtype::Bf16 || y.dtype != Dtype::Bf16 {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: x.dtype,
        });
    }
    let clips = super::clip_pair(OP, grid, o_grid)?;
    let block = factor[0] * factor[1] * factor[2];
    let group = nonzero(OP, "the averaged run", group)?;
    if block == 0 || !block.is_multiple_of(group) || y.width != x.width * block / group {
        return Err(refuse(
            OP,
            format!(
                "an avg-down by {factor:?} in runs of {group} takes {} channels into {} \
                 and was handed {} into {}",
                x.width,
                x.width * block / group.max(1),
                x.width,
                y.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, "avg_down_bfloat16").apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            o_grid.arg(),
            x.width.arg(),
            clips.arg(),
            factor[0].arg(),
            factor[1].arg(),
            factor[2].arg(),
            group.arg(),
            bases[0].arg(),
            bases[1].arg(),
        ],
    )
}

/// Refuses planes of another type than bf16, and an op that changes the
/// width.
fn same_bf16(op: &'static str, x: Tensor, y: Tensor) -> Result<(), Error> {
    for t in [x, y] {
        if t.dtype != Dtype::Bf16 {
            return Err(Error::DtypeUnsupported { op, dtype: t.dtype });
        }
    }
    if x.width != y.width {
        return Err(refuse(
            op,
            format!("{} channels into {}: it keeps them", x.width, y.width),
        ));
    }
    Ok(())
}

pub fn resize_bilinear(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    align_corners: bool,
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.resize_bilinear";
    same_bf16(OP, x, y)?;
    let clips = super::clip_pair(OP, grid, o_grid)?;
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, "resize_bilinear").apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            o_grid.arg(),
            y.width.arg(),
            clips.arg(),
            u32::from(align_corners).arg(),
            bases[0].arg(),
            bases[1].arg(),
        ],
    )
}

pub fn max_down(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    factor: [u32; 3],
    o_grid: Tensor,
    y: Tensor,
    bases: [u32; 2],
) -> Result<(), Error> {
    const OP: &str = "conv.max_down";
    same_bf16(OP, x, y)?;
    let clips = super::clip_pair(OP, grid, o_grid)?;
    for r in factor {
        nonzero(OP, "the block's side", r)?;
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, "max_down").apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            o_grid.arg(),
            y.width.arg(),
            clips.arg(),
            factor[0].arg(),
            factor[1].arg(),
            factor[2].arg(),
            bases[0].arg(),
            bases[1].arg(),
        ],
    )
}

/// `x_base`: `x`'s row 0 in `grid`'s fire-wide rows; `y`'s rows and
/// `indptr`'s start at the first clip's.
pub fn windows(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    size: [u32; 2],
    y: Tensor,
    indptr: Tensor,
    x_base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.windows";
    same_bf16(OP, x, y)?;
    let clips = super::clips_of(OP, grid)?;
    if indptr.dtype != Dtype::I32 || indptr.width != 1 {
        return Err(refuse(
            OP,
            format!(
                "the windows' bounds are {} wide {:?}, and a row's is one i32",
                indptr.width, indptr.dtype
            ),
        ));
    }
    if indptr.rows > 0 {
        ctx.fire(
            Fire::at(FILE, "window_bounds").apply(Grid::of([indptr.rows, 1, 1], [32, 1, 1])),
            &[
                grid.arg(),
                indptr.arg_mut(),
                clips.arg(),
                size[0].arg(),
                size[1].arg(),
            ],
        )?;
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, "windows").apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            y.width.arg(),
            clips.arg(),
            size[0].arg(),
            size[1].arg(),
            x_base.arg(),
        ],
    )
}

/// `y_base`: `y`'s row 0 in `grid`'s fire-wide rows; `x`'s rows start at the
/// first clip's.
pub fn unwindows(
    ctx: &Ctx<'_>,
    x: Tensor,
    grid: Tensor,
    size: [u32; 2],
    y: Tensor,
    y_base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.unwindows";
    same_bf16(OP, x, y)?;
    let clips = super::clips_of(OP, grid)?;
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(FILE, "unwindows").apply(grid_of(OP, y.width, y.rows)?),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            y.width.arg(),
            clips.arg(),
            size[0].arg(),
            size[1].arg(),
            y_base.arg(),
            x.rows.arg(),
        ],
    )
}

/// `segments`: the slab's segment table ([`crate::kernels_metal::StateMap`]); a slot is
/// `[frames][plane][channels]` and its pieces are whole frames.
pub fn cache_gather(
    ctx: &Ctx<'_>,
    slab: Tensor,
    slot_ids: Tensor,
    segments: Tensor,
    grid: Tensor,
    frames: u32,
    cache: Tensor,
) -> Result<(), Error> {
    const OP: &str = "conv.cache_gather";
    for t in [slab, cache] {
        if t.dtype != Dtype::Bf16 {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: t.dtype,
            });
        }
    }
    let clips = super::clips_of(OP, grid)?;
    let frames = nonzero(OP, "cached frames", frames)?;
    let channels = nonzero(OP, "channels", cache.width)?;
    if slab.width != channels {
        return Err(refuse(
            OP,
            format!(
                "the gathered rectangle is {channels} wide and the slab {}",
                slab.width
            ),
        ));
    }
    if slot_ids.dtype != Dtype::I32
        || u64::from(slot_ids.rows) * u64::from(slot_ids.width) < u64::from(clips)
    {
        return Err(refuse(
            OP,
            format!(
                "the slot table is {} x {} {:?}, and this gather names one slot per clip \
                 of {clips}",
                slot_ids.rows, slot_ids.width, slot_ids.dtype
            ),
        ));
    }
    if cache.rows == 0 {
        return Ok(());
    }
    let stride = nonzero(OP, "the slot's rows", slab.rows)? * channels;
    ctx.fire(
        Fire::at(FILE, "cache_gather_bfloat16").apply(grid_of(OP, channels, cache.rows)?),
        &[
            slab.arg(),
            slot_ids.arg(),
            grid.arg(),
            cache.arg_mut(),
            clips.arg(),
            frames.arg(),
            channels.arg(),
            stride.arg(),
            segments.arg(),
        ],
    )
}

/// `x_base`: `x`'s row 0 in `grid`'s fire-wide rows, nonzero in a segmented fire's window;
/// `segments` as [`cache_gather`]'s.
#[allow(clippy::too_many_arguments)]
pub fn cache_store(
    ctx: &Ctx<'_>,
    x: Tensor,
    cache: Tensor,
    slot_ids: Tensor,
    segments: Tensor,
    grid: Tensor,
    frames: u32,
    slab: Tensor,
    x_base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.cache_store";
    for t in [x, cache, slab] {
        if t.dtype != Dtype::Bf16 {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: t.dtype,
            });
        }
    }
    let clips = super::clips_of(OP, grid)?;
    let frames = nonzero(OP, "cached frames", frames)?;
    let channels = nonzero(OP, "channels", x.width)?;
    if cache.width != channels || slab.width != channels {
        return Err(refuse(
            OP,
            format!(
                "the input is {channels} wide and the cache/slab are {}/{}",
                cache.width, slab.width
            ),
        ));
    }
    if slot_ids.dtype != Dtype::I32
        || u64::from(slot_ids.rows) * u64::from(slot_ids.width) < u64::from(clips)
    {
        return Err(refuse(
            OP,
            format!(
                "the slot table is {} x {} {:?}, and this store names one slot per clip \
                 of {clips}",
                slot_ids.rows, slot_ids.width, slot_ids.dtype
            ),
        ));
    }
    if cache.rows == 0 {
        return Ok(());
    }
    let stride = nonzero(OP, "the slot's rows", slab.rows)? * channels;
    ctx.fire(
        Fire::at(FILE, "cache_store_bfloat16").apply(grid_of(OP, channels, cache.rows)?),
        &[
            x.arg(),
            cache.arg(),
            slot_ids.arg(),
            grid.arg(),
            slab.arg_mut(),
            clips.arg(),
            frames.arg(),
            channels.arg(),
            stride.arg(),
            x_base.arg(),
            segments.arg(),
        ],
    )
}
