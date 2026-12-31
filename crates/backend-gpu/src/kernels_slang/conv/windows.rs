//! A clip's planes tiled into windows and back (`conv.windows`,
//! `conv.unwindows`), from `kernels/conv/windows.slang`.

use dtype::Dtype;

use super::{clips_of, even_row, row_grid};
use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::Placed;

const WINDOWS: &str = "conv/windows.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 64;

/// `x`'s raster rows window-major in `y`, a padding row zero, and each
/// window's first row in `indptr`. `base`: `x`'s row 0 in `grid`'s fire-wide
/// rows; `y`'s rows and `indptr`'s start at the first clip's.
pub fn windows(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    size: [u32; 2],
    y: impl Into<Placed>,
    indptr: impl Into<Placed>,
    base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.windows";
    let [x, grid, y, indptr]: [Placed; 4] = [x.into(), grid.into(), y.into(), indptr.into()];
    let clips = clips_of(OP, grid.of)?;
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
            Fire::at(WINDOWS, "conv_windows_bounds")
                .apply(Grid::of([indptr.rows, 1, 1], [GROUP, 1, 1])),
            &[
                grid.arg(),
                indptr.arg_mut(),
                stated(OP, clips)?.arg(),
                stated(OP, size[0])?.arg(),
                stated(OP, size[1])?.arg(),
                stated(OP, indptr.rows)?.arg(),
                grid.at.arg(),
                indptr.at.arg(),
            ],
        )?;
    }
    moved(ctx, OP, "conv_windows_bf16", [x, grid, y], size, base)
}

/// [`windows`]' inverse. `base`: `y`'s row 0 in `grid`'s fire-wide rows;
/// `x`'s rows start at the first clip's.
pub fn unwindows(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    grid: impl Into<Placed>,
    size: [u32; 2],
    y: impl Into<Placed>,
    base: u32,
) -> Result<(), Error> {
    const OP: &str = "conv.unwindows";
    moved(
        ctx,
        OP,
        "conv_windows_inverse_bf16",
        [x.into(), grid.into(), y.into()],
        size,
        base,
    )
}

fn moved(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    [x, grid, y]: [Placed; 3],
    size: [u32; 2],
    base: u32,
) -> Result<(), Error> {
    if x.dtype != Dtype::Bf16 || y.dtype != Dtype::Bf16 || x.width != y.width {
        return Err(refuse(
            op,
            format!(
                "rows of one bf16 width move, and were handed {} {:?} into {} {:?}",
                x.width, x.dtype, y.width, y.dtype
            ),
        ));
    }
    let clips = clips_of(op, grid.of)?;
    even_row(op, "row", y.width)?;
    if y.rows == 0 || y.width == 0 {
        return Ok(());
    }
    let (shape, span) = row_grid(y.width / 2, y.rows, GROUP);
    ctx.fire(
        Fire::at(WINDOWS, entry).apply(shape),
        &[
            x.arg(),
            grid.arg(),
            y.arg_mut(),
            y.width.arg(),
            stated(op, clips)?.arg(),
            stated(op, size[0])?.arg(),
            stated(op, size[1])?.arg(),
            y.rows.arg(),
            span.arg(),
            stated(op, base)?.arg(),
            x.at.arg(),
            grid.at.arg(),
            y.at.arg(),
        ],
    )
}
