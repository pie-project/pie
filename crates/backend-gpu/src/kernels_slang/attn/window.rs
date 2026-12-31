//! Attention of each voxel over the box of cells around it
//! (`attn.voxel_window`), from `kernels/attn/window.slang`.

use dtype::Dtype;

use crate::kernels_slang::conv::{clips_of, row_grid};
use crate::kernels_slang::encode::{Arg, Ctx, Fire, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Tensor;

const WINDOW: &str = "attn/window.slang";

const OP: &str = "attn.voxel_window";

/// The rows a workgroup makes a head of.
const RUN: u32 = 32;

/// The widest window along a line a workgroup lays the keys of.
const REACH: u32 = 11;

/// The rows one dispatch makes, whole runs: a clip's rows are millions, and
/// a device answers for each dispatch within its own time.
pub const STRIP: u32 = 1 << 18;

/// How a row reads its box.
#[derive(Clone, Copy)]
pub struct Window {
    pub cells: [u32; 3],
    pub head_dim: u32,
    pub sm_scale: f32,
    /// The rows a dispatch makes at most, whole runs ([`STRIP`]).
    pub strip: u32,
}

/// `o` each row of `q` (bf16, the clips of `grid`) attended over the keys and
/// values of the box around it. `base`: the rectangles' row 0 in `grid`'s
/// fire-wide rows.
pub fn attention(
    ctx: &Ctx<'_>,
    [q, k, v]: [Tensor; 3],
    grid: Tensor,
    window: Window,
    o: Tensor,
    base: u32,
) -> Result<(), Error> {
    for t in [q, k, v, o] {
        if t.dtype != Dtype::Bf16 {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: t.dtype,
            });
        }
        if (t.rows, t.width) != (q.rows, q.width) {
            return Err(refuse(
                OP,
                format!(
                    "a value of {} x {} beside a query of {} x {}",
                    t.rows, t.width, q.rows, q.width
                ),
            ));
        }
    }
    let clips = clips_of(OP, grid)?;
    let [t, h, w] = window.cells;
    let entry = match window.head_dim {
        8 => "attn_window_bf16_h_8",
        32 => "attn_window_bf16_h_32",
        64 => "attn_window_bf16_h_64",
        _ => "",
    };
    if entry.is_empty() || !q.width.is_multiple_of(window.head_dim) || w > REACH {
        return Err(refuse(
            OP,
            format!(
                "heads of {} channels over a window {w} wide, and the kernel holds heads of 8, 32 \
                 and 64 over windows of at most {REACH}",
                window.head_dim
            ),
        ));
    }
    if window.strip == 0 || !window.strip.is_multiple_of(RUN) {
        return Err(refuse(
            OP,
            format!(
                "a strip of {} rows, and a strip is whole runs of {RUN}",
                window.strip
            ),
        ));
    }
    let heads = q.width / window.head_dim;
    for first in (0..q.rows).step_by(window.strip as usize) {
        let runs = (q.rows - first).min(window.strip).div_ceil(RUN);
        let (shape, span) = row_grid(heads * RUN, runs, RUN);
        ctx.fire(
            Fire::at(WINDOW, entry).apply(shape),
            &[
                q.arg(),
                k.arg(),
                v.arg(),
                o.arg_mut(),
                grid.arg(),
                q.width.arg(),
                clips.arg(),
                t.arg(),
                h.arg(),
                w.arg(),
                window.sm_scale.arg(),
                q.rows.arg(),
                span.arg(),
                first.arg(),
                stated(OP, base)?.arg(),
            ],
        )?;
    }
    Ok(())
}
