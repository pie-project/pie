//! Attention over the channels of each group within a clip (`attn.channel`),
//! from `kernels/attn/channel.slang`: the groups' softmaxes landed in a
//! table, then each row's mix of its values by them.

use dtype::Dtype;

use crate::kernels_slang::conv::{clips_of, even_row, row_grid};
use crate::kernels_slang::encode::{Arg, Ctx, Fire, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

const CHANNEL: &str = "attn/channel.slang";

const OP: &str = "attn.channel";

/// The widest group a workgroup holds the scores of, a thread a channel.
const DIM_MAX: u32 = 256;

/// The workgroup width the mix is built at.
const MIX_GROUP: u32 = 64;

/// `weights`: the `[clips * channels, head_dim]` f32 the softmaxes land in.
/// `base`: the rectangles' row 0 in `grid`'s fire-wide rows.
pub fn attention(
    ctx: &Ctx<'_>,
    [q, k, v]: [Placed; 3],
    grid: Placed,
    head_dim: u32,
    weights: Tensor,
    o: Placed,
    base: u32,
) -> Result<(), Error> {
    if let Some(t) = [q, k, v, o].iter().find(|t| t.dtype != Dtype::Bf16) {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let clips = clips_of(OP, grid.of)?;
    let (rows, width) = (q.rows, q.width);
    if let Some(t) = [k, v, o]
        .iter()
        .find(|t| (t.rows, t.width) != (rows, width))
    {
        return Err(refuse(
            OP,
            format!(
                "the query is {rows} x {width} and another plane {} x {}",
                t.rows, t.width
            ),
        ));
    }
    if !(1..=DIM_MAX).contains(&head_dim) || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            OP,
            format!("groups of {head_dim} among {width} channels: a group is {DIM_MAX} at most"),
        ));
    }
    even_row(OP, "channel row", width)?;
    if rows == 0 {
        return Ok(());
    }
    let sizes = [
        stated(OP, clips)?.arg(),
        stated(OP, rows)?.arg(),
        stated(OP, width)?.arg(),
        stated(OP, head_dim)?.arg(),
        stated(OP, base)?.arg(),
    ];
    let (scores, threads) = if head_dim <= 64 {
        ("attn_channel_scores_bf16_d_64", 64)
    } else {
        ("attn_channel_scores_bf16_d_256", DIM_MAX)
    };
    let mut args = vec![q.arg(), k.arg(), grid.arg(), weights.arg_mut()];
    args.extend(sizes);
    args.extend([grid, q, k].map(|plane| plane.at.arg()));
    ctx.fire(
        Fire::at(CHANNEL, scores)
            .groups([width, clips, 1])
            .group([threads, 1, 1]),
        &args,
    )?;
    let (shape, span) = row_grid(width / 2, rows, MIX_GROUP);
    let mut args = vec![weights.arg(), v.arg(), grid.arg(), o.arg_mut()];
    args.extend(sizes);
    args.push(span.arg());
    args.extend([grid, v, o].map(|plane| plane.at.arg()));
    ctx.fire(
        Fire::at(CHANNEL, "attn_channel_mix_bf16").apply(shape),
        &args,
    )
}
