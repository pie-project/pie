use dtype::Dtype;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;

const FILE: &str = "attn/channel.metal";

const OP: &str = "attn.channel";

/// The widest group a thread holds the scores of.
const DIM_MAX: u32 = 64;

/// `weights`: the `[clips · C, head_dim]` f32 the op writes its softmaxes
/// in. `at`: the rectangles' row 0 in `grid`'s fire-wide rows.
pub fn attention(
    ctx: &Ctx<'_>,
    [q, k, v]: [Tensor; 3],
    grid: Tensor,
    head_dim: u32,
    weights: Tensor,
    o: Tensor,
    at: u32,
) -> Result<(), Error> {
    if let Some(t) = [q, k, v, o].iter().find(|t| t.dtype != Dtype::Bf16) {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let clips = crate::kernels_metal::conv::clips_of(OP, grid)?;
    let (rows, width) = (q.rows, q.width);
    if !(1..=DIM_MAX).contains(&head_dim) || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            OP,
            format!("groups of {head_dim} among {width} channels: a group is {DIM_MAX} at most"),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let (c, dim, base) = (stated(OP, width)?, stated(OP, head_dim)?, stated(OP, at)?);
    ctx.fire(
        Fire::at(FILE, "channel_scores").apply(Grid::of([width * 32, grid.rows, 1], [32, 1, 1])),
        &[
            q.arg(),
            k.arg(),
            grid.arg(),
            weights.arg_mut(),
            stated(OP, rows)?.arg(),
            c.arg(),
            dim.arg(),
            base.arg(),
        ],
    )?;
    ctx.fire(
        Fire::at(FILE, "channel_mix").apply(Grid::of([width, rows, 1], [32, 1, 1])),
        &[
            weights.arg(),
            v.arg(),
            grid.arg(),
            o.arg_mut(),
            clips.arg(),
            c.arg(),
            dim.arg(),
            base.arg(),
        ],
    )
}
