//! Relative-position attention within a clip (`attn.rel_pos`), from
//! `kernels/attn/rel_pos.slang`: every distance's projected sinusoid landed
//! in a table, then each row's attention over its clip's keys.

use dtype::Dtype;
use poem_ir::Chunks;

use crate::kernels_slang::conv::{clips_of, even_row};
use crate::kernels_slang::encode::{Arg, Ctx, Fire, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

const REL_POS: &str = "attn/rel_pos.slang";

const OP: &str = "attn.rel_pos";

/// The widest row the table's workgroup holds a sinusoid of: 8 KiB of f32,
/// half the workgroup memory every device has.
const CHANNELS_MAX: u32 = 2048;

/// The widest head a workgroup holds the query of.
const HEAD_MAX: u32 = 256;

/// The rows a table of every distance between a query and a key it reads
/// takes, over clips of at most `rows`.
#[must_use]
pub fn table_rows(rows: u32, chunks: Option<Chunks>) -> u32 {
    2 * reach(rows, chunks) - 1
}

/// One more than the farthest a key lies from its query.
fn reach(rows: u32, chunks: Option<Chunks>) -> u32 {
    let far = chunks.map_or(rows, |c| c.size.saturating_mul(c.left.saturating_add(1)));
    far.min(rows).max(1)
}

/// The layer's weights: `rel_k` (bf16 `[C, C]`, out by in) and the two f32
/// biases, a row a head.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub rel_k: Tensor,
    pub bias_u: Tensor,
    pub bias_v: Tensor,
}

/// `table`: the `[table_rows, C]` f32 the distances land in. `first`: the
/// rectangles' row 0 in `grid`'s fire-wide rows.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &Ctx<'_>,
    [q, k, v]: [Placed; 3],
    grid: Placed,
    w: Weights,
    heads: u32,
    sm_scale: f32,
    base: f32,
    chunks: Option<Chunks>,
    table: Tensor,
    o: Placed,
    first: u32,
) -> Result<(), Error> {
    if let Some(t) = [q.of, k.of, v.of, w.rel_k, o.of]
        .iter()
        .find(|t| t.dtype != Dtype::Bf16)
    {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let clips = clips_of(OP, grid.of)?;
    let (rows, width) = (q.rows, q.width);
    let head_dim = width.checked_div(heads).unwrap_or(0);
    if [k, v, o].iter().any(|t| (t.rows, t.width) != (rows, width))
        || (w.rel_k.rows, w.rel_k.width) != (width, width)
        || head_dim == 0
        || !width.is_multiple_of(heads)
        || !head_dim.is_multiple_of(2)
        || head_dim > HEAD_MAX
        || width > CHANNELS_MAX
    {
        return Err(refuse(
            OP,
            format!(
                "{heads} heads over a {rows} x {width} query and a {} x {} projection: even \
                 heads of at most {HEAD_MAX}, rows of at most {CHANNELS_MAX} channels",
                w.rel_k.rows, w.rel_k.width
            ),
        ));
    }
    even_row(OP, "attention row", width)?;
    if rows == 0 {
        return Ok(());
    }
    let reach = reach(rows, chunks);
    ctx.fire(
        Fire::at(REL_POS, "attn_rel_pos_table_bf16")
            .groups([2 * reach - 1, 1, 1])
            .group([128, 1, 1]),
        &[
            w.rel_k.arg(),
            table.arg_mut(),
            stated(OP, reach)?.arg(),
            stated(OP, width)?.arg(),
            base.arg(),
        ],
    )?;
    let (chunk, left) = chunks.map_or((0, 0), |c| (c.size, c.left));
    ctx.fire(
        Fire::at(REL_POS, "attn_rel_pos_bf16")
            .groups([1, heads, rows])
            .group([64, 1, 1]),
        &[
            q.arg(),
            k.arg(),
            v.arg(),
            grid.arg(),
            w.bias_u.arg(),
            w.bias_v.arg(),
            table.arg(),
            o.arg_mut(),
            stated(OP, clips)?.arg(),
            stated(OP, rows)?.arg(),
            stated(OP, reach)?.arg(),
            stated(OP, heads)?.arg(),
            stated(OP, head_dim)?.arg(),
            stated(OP, chunk)?.arg(),
            stated(OP, left)?.arg(),
            stated(OP, first)?.arg(),
            sm_scale.arg(),
            q.at.arg(),
            k.at.arg(),
            v.at.arg(),
            grid.at.arg(),
            o.at.arg(),
        ],
    )
}
