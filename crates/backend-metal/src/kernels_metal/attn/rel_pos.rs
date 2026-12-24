use dtype::Dtype;
use poem_ir::Chunks;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;

const FILE: &str = "attn/rel_pos.metal";

const OP: &str = "attn.rel_pos";

/// The distances and the columns a simdgroup of the projection lands.
const TILE: u32 = 16;

/// The farthest a key lies from its query, itself counted, among `rows`.
fn reach(rows: u32, chunks: Option<Chunks>) -> u32 {
    chunks.map_or(rows, |chunks| {
        rows.min(chunks.size.saturating_mul(chunks.left.saturating_add(1)))
    })
}

/// The rows of the two distance tables, one under the other, that a fire of
/// `rows` takes.
#[must_use]
pub fn table_rows(rows: u32, chunks: Option<Chunks>) -> u32 {
    let span = (2 * reach(rows, chunks)).saturating_sub(1);
    2 * span.next_multiple_of(TILE)
}

/// The op's planes: the rows, `rel_k` `[C, C]`, the biases, and `tables`, the
/// two halves of the `[table_rows, C]` f32 it writes its distances in.
#[derive(Clone, Copy)]
pub struct Planes {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub grid: Tensor,
    pub rel_k: Tensor,
    pub bias_u: Tensor,
    pub bias_v: Tensor,
    pub tables: [Tensor; 2],
    pub o: Tensor,
}

/// `at`: the rectangles' row 0 in `grid`'s fire-wide rows.
pub fn attention(
    ctx: &Ctx<'_>,
    p: Planes,
    heads: u32,
    sm_scale: f32,
    base: f32,
    chunks: Option<Chunks>,
    at: u32,
) -> Result<(), Error> {
    let typed = [
        (p.q, Dtype::Bf16),
        (p.k, Dtype::Bf16),
        (p.v, Dtype::Bf16),
        (p.rel_k, Dtype::Bf16),
        (p.o, Dtype::Bf16),
        (p.bias_u, Dtype::F32),
        (p.bias_v, Dtype::F32),
    ];
    if let Some((t, _)) = typed.iter().find(|(t, held)| t.dtype != *held) {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let clips = crate::kernels_metal::conv::clips_of(OP, p.grid)?;
    let (rows, width) = (p.q.rows, p.q.width);
    let dim = width / heads.max(1);
    if dim * heads != width || !dim.is_multiple_of(32) || !(32..=256).contains(&dim) {
        return Err(refuse(
            OP,
            format!("{heads} heads of {width} columns: a head is 32 to 256 wide, by 32"),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let reach = reach(rows, chunks);
    let span = table_rows(rows, chunks) / 2;
    let [sinusoids, projected] = p.tables;
    for table in p.tables {
        if table.rows < span || table.width != width {
            return Err(refuse(
                OP,
                format!(
                    "a distance table of {}x{} where this fire takes {span}x{width}",
                    table.rows, table.width
                ),
            ));
        }
    }
    ctx.fire(
        Fire::at(FILE, "rel_pos_sinusoids").apply(Grid::of([width / 2, span, 1], [32, 1, 1])),
        &[
            sinusoids.arg_mut(),
            stated(OP, reach)?.arg(),
            stated(OP, width)?.arg(),
            base.arg(),
        ],
    )?;
    ctx.fire(
        Fire::at(FILE, "rel_pos_project")
            .apply(Grid::of([width / TILE * 32, span / TILE, 1], [32, 1, 1])),
        &[
            sinusoids.arg(),
            p.rel_k.arg(),
            projected.arg_mut(),
            stated(OP, width)?.arg(),
        ],
    )?;
    let chunk = chunks.map_or((0, 0), |chunks| (chunks.size, chunks.left));
    ctx.fire(
        Fire::at(FILE, "rel_pos_attention")
            .apply(Grid::of([heads * 128, rows.div_ceil(4), 1], [128, 1, 1])),
        &[
            p.q.arg(),
            p.k.arg(),
            p.v.arg(),
            p.grid.arg(),
            p.bias_u.arg(),
            p.bias_v.arg(),
            projected.arg(),
            p.o.arg_mut(),
            clips.arg(),
            stated(OP, rows)?.arg(),
            stated(OP, reach)?.arg(),
            stated(OP, heads)?.arg(),
            stated(OP, dim)?.arg(),
            stated(OP, chunk.0)?.arg(),
            stated(OP, chunk.1)?.arg(),
            stated(OP, at)?.arg(),
            sm_scale.arg(),
        ],
    )
}
