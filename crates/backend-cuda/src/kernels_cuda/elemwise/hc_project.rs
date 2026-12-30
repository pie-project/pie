//! Host-only: fallback launcher for `kernels/cuda/elemwise/hc_project.cu`
//! (owned on CUDA by `kernels/cuda/elemwise/elemwise.poem`).

use crate::kernels_cuda::error::Error;
use dtype::Dtype;

use crate::kernels_cuda::elemwise::hc::MAX_HC_MULT;
use crate::kernels_cuda::jit::{Arg, Ctx, Fire, Launch, kernel, nonzero, refuse, stated};
use crate::kernels_cuda::tensor::Tensor;

const HC_PROJECT: &str = "elemwise/hc_project.cu";

const BLOCK: u32 = 256;

pub fn project(
    ctx: &Ctx,
    normed: Tensor,
    hc_fn: Tensor,
    stream_count: u32,
    mixes: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_project";
    debug_assert!(
        normed.dtype == Dtype::F32 && hc_fn.dtype == Dtype::F32 && mixes.dtype == Dtype::F32,
        "`{OP}` projects an f32 row through an f32 plane into an f32 row"
    );
    debug_assert_eq!(
        mixes.rows, normed.rows,
        "the projection lands one mix row per stream row"
    );
    let fan = nonzero(OP, "the stream row this projection contracts", normed.width)?;
    if hc_fn.width != fan {
        return Err(refuse(
            OP,
            format!(
                "the dynamic plane contracts {} and the stream row is {fan} wide",
                hc_fn.width
            ),
        ));
    }
    if stream_count == 0 || stream_count > MAX_HC_MULT {
        return Err(refuse(
            OP,
            format!(
                "the stream count is {stream_count}, not one of the {MAX_HC_MULT} the \
                 mixers unroll"
            ),
        ));
    }
    let mix_hc = hc_fn.rows;
    let layer_row = 2 * stream_count + stream_count * stream_count;
    let independent_row = 2 * stream_count;
    if mixes.width != mix_hc
        || (mix_hc != layer_row && mix_hc != independent_row && mix_hc != stream_count)
    {
        return Err(refuse(
            OP,
            format!(
                "a {stream_count}-stream mix row is {layer_row} wide ({independent_row} without \
                 its combine) and a trunk collapse row is {stream_count}; the plane lands {} \
                 rows into a {}-wide row",
                hc_fn.rows, mixes.width
            ),
        ));
    }
    let rows = nonzero(OP, "rows", mixes.rows)?;
    // Four rows a block, a warp's mix columns every eighth (three of a
    // layer's 24), the row's width cut into slices across blocks where the
    // rows alone would leave the SMs idle (a decode fire). The kernel below
    // read a row once a mix column and walked it alone (DeepSeek-V4-Flash:
    // 8.3 s of a 32x4096 prefill, 3.3 ms a decode8 step).
    if ctx.tuning().hc_tile()
        && fan.is_multiple_of(TILE_K)
        && rows >= TILE_FROM
        && mix_hc <= TILE_COLS
        && normed.ptr.is_multiple_of(16)
        && hc_fn.ptr.is_multiple_of(16)
    {
        return project_sliced(ctx, OP, normed, hc_fn, mixes, rows, fan, mix_hc, true);
    }
    if fan.is_multiple_of(4) && mix_hc <= 8 * PROJECT_COLS {
        return project_sliced(ctx, OP, normed, hc_fn, mixes, rows, fan, mix_hc, false);
    }
    ctx.fire(
        OP,
        Fire::at(kernel(HC_PROJECT, "::pie::elemwise::hc_project<256>"))
            .apply(Launch::grid([rows * mix_hc, 1, 1], [BLOCK, 1, 1])),
        &[
            normed.arg(),
            hc_fn.arg(),
            mixes.arg(),
            stated(OP, fan)?.arg(),
            stated(OP, mix_hc)?.arg(),
            ctx.stage(),
        ],
    )
}

const PROJECT_ROWS: u32 = 4;
const PROJECT_COLS: u32 = 3;

/// `hc_project_tile`'s rows a block, column ceiling, shared tile, thread
/// groups over the tile and tiles in flight: 64 x 4 x 64 x 2 projects
/// DeepSeek-V4-Flash's 16384 rows of 16384 into 24 in 427 us where the
/// four-row split walk took 1339 (64 x 4 x 32 x 3: 506; 64 x 4 x 128 x 2,
/// past the default shared memory: 409).
const TILE_ROWS: u32 = 64;
const TILE_COLS: u32 = 24;
const TILE_K: u32 = 64;
const TILE_STAGES: u32 = 2;
const TILE_GROUPS: u32 = 4;
/// Below this many rows the four-row split walk serves: a tile of 64 would
/// mostly repeat its last row.
pub(crate) const TILE_FROM: u32 = 128;

/// `hc_project` on `hc_project_tile` (`tile`) or `hc_project_split`, the
/// row cut into slices across blocks for a decode's few rows, and
/// `hc_project_fold` past one slice. At most 2048 partial rows: a region
/// captured on its own holds its own partial slab.
#[allow(clippy::too_many_arguments)]
fn project_sliced(
    ctx: &Ctx,
    op: &'static str,
    normed: Tensor,
    hc_fn: Tensor,
    mixes: &mut Tensor,
    rows: u32,
    fan: u32,
    mix_hc: u32,
    tile: bool,
) -> Result<(), Error> {
    const PARTIAL_ROWS: u32 = 2048;
    let want = 2 * ctx.multiprocessors().unwrap_or(132);
    let (br, kg, kt, stages) = (TILE_ROWS, TILE_GROUPS, TILE_K, TILE_STAGES);
    let (block_rows, floor, most, step) = if tile {
        (br, 512, u32::MAX, kt)
    } else {
        (PROJECT_ROWS, 256, 64, 4)
    };
    let row_blocks = rows.div_ceil(block_rows);
    let slices = want
        .div_ceil(row_blocks)
        .clamp(1, (fan / floor).max(1))
        .min(most)
        .min((PARTIAL_ROWS / rows).max(1));
    let slice = fan.div_ceil(slices).next_multiple_of(step);
    let slices = fan.div_ceil(slice);
    let out = if slices > 1 {
        ctx.scratch_shared(
            op,
            "elemwise.hc_project_partial",
            (slices * rows * mix_hc) as usize * core::mem::size_of::<f32>(),
        )? as usize as u64
    } else {
        mixes.ptr
    };
    let fire = if tile {
        Fire::at(kernel(
            HC_PROJECT,
            &format!("::pie::elemwise::hc_project_tile<{br}, {kg}, {kt}, {stages}>"),
        ))
        .apply(Launch {
            smem: stages * (br + TILE_COLS) * (kt + 4) * 4,
            ..Launch::grid([row_blocks, slices, 1], [br * kg, 1, 1])
        })
    } else {
        Fire::at(kernel(
            HC_PROJECT,
            &format!("::pie::elemwise::hc_project_split<{PROJECT_ROWS}, {PROJECT_COLS}>"),
        ))
        .apply(Launch::grid([row_blocks, slices, 1], [BLOCK, 1, 1]))
    };
    ctx.fire(
        op,
        fire,
        &[
            normed.arg(),
            hc_fn.arg(),
            crate::kernels_cuda::jit::ArgValue::Ptr(out),
            stated(op, fan)?.arg(),
            stated(op, mix_hc)?.arg(),
            stated(op, rows)?.arg(),
            stated(op, slice)?.arg(),
            ctx.stage(),
        ],
    )?;
    if slices == 1 {
        return Ok(());
    }
    ctx.fire(
        op,
        Fire::at(kernel(HC_PROJECT, "::pie::elemwise::hc_project_fold"))
            .apply(Launch::flat(rows * mix_hc, BLOCK)),
        &[
            crate::kernels_cuda::jit::ArgValue::Ptr(out),
            mixes.arg(),
            stated(op, mix_hc)?.arg(),
            stated(op, rows)?.arg(),
            stated(op, slices)?.arg(),
            ctx.stage(),
        ],
    )
}
