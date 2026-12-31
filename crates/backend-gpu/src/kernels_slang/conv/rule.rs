//! The clip table a conv-group op lands (`conv.grid`), derived on the
//! device from the one it reads, from `kernels/conv/rule.slang`.

use super::clip_pair;
use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::{Placed, Tensor};
use dtype::Dtype;

const RULE: &str = "conv/rule.slang";

const OP: &str = "conv.grid";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridRule {
    Conv {
        k: [u32; 3],
        stride: [u32; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
    },
    Upsample {
        factor: [u32; 3],
        keep_first_frame: bool,
    },
    Shuffle {
        r: [u32; 3],
        trim_t: u32,
    },
    Unshuffle {
        r: [u32; 3],
    },
    AvgDown {
        factor: [u32; 3],
    },
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Geom {
    kind: i32,
    a: [i32; 3],
    b: [i32; 3],
    c: [i32; 3],
    d: [i32; 3],
    flag: i32,
    clips: i32,
}

fn triple(v: [u32; 3]) -> Result<[i32; 3], Error> {
    Ok([stated(OP, v[0])?, stated(OP, v[1])?, stated(OP, v[2])?])
}

/// `o_grid` the clip table `rule` makes of `grid`'s clips.
pub fn derive_grid(
    ctx: &Ctx<'_>,
    grid: impl Into<Placed>,
    rule: GridRule,
    o_grid: impl Into<Placed>,
    first: u32,
) -> Result<(), Error> {
    let (grid, o_grid): (Placed, Placed) = (grid.into(), o_grid.into());
    let clips = clip_pair(OP, grid.of, o_grid.of)?;
    let geom = match rule {
        GridRule::Conv {
            k,
            stride,
            pad,
            pad_back,
            causal_t,
        } => Geom {
            kind: 0,
            a: triple(k)?,
            b: triple(stride)?,
            c: triple(pad)?,
            d: triple(pad_back)?,
            flag: i32::from(causal_t),
            clips: stated(OP, clips)?,
        },
        GridRule::Upsample {
            factor,
            keep_first_frame,
        } => Geom {
            kind: 1,
            a: triple(factor)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: i32::from(keep_first_frame),
            clips: stated(OP, clips)?,
        },
        GridRule::Shuffle { r, trim_t } => Geom {
            kind: 2,
            a: triple(r)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: stated(OP, trim_t)?,
            clips: stated(OP, clips)?,
        },
        GridRule::Unshuffle { r } => Geom {
            kind: 3,
            a: triple(r)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: 0,
            clips: stated(OP, clips)?,
        },
        GridRule::AvgDown { factor } => Geom {
            kind: 4,
            a: triple(factor)?,
            b: [0; 3],
            c: [0; 3],
            d: [0; 3],
            flag: 0,
            clips: stated(OP, clips)?,
        },
    };
    ctx.fire(
        Fire::at(RULE, "conv_rule").apply(Grid::of([1, 1, 1], [1, 1, 1])),
        &[
            grid.arg(),
            o_grid.arg_mut(),
            geom.kind.arg(),
            geom.a[0].arg(),
            geom.a[1].arg(),
            geom.a[2].arg(),
            geom.b[0].arg(),
            geom.b[1].arg(),
            geom.b[2].arg(),
            geom.c[0].arg(),
            geom.c[1].arg(),
            geom.c[2].arg(),
            geom.d[0].arg(),
            geom.d[1].arg(),
            geom.d[2].arg(),
            geom.flag.arg(),
            geom.clips.arg(),
            stated(OP, first)?.arg(),
            grid.at.arg(),
            o_grid.at.arg(),
        ],
    )
}

const CELLS: &str = "conv/cells.slang";

/// `ops::conv::cells` over `window`'s rows of `positions` and `y` and the
/// `clips` of `tgrid`, each bound whole; `base` is the window's first row in
/// `tgrid`'s fire-wide rows.
#[allow(clippy::too_many_arguments)]
pub fn cells(
    ctx: &Ctx<'_>,
    tgrid: Tensor,
    clips: RowSpan,
    positions: Tensor,
    axis: u32,
    y: Tensor,
    base: u32,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "conv.cells";
    if tgrid.dtype != Dtype::I32
        || tgrid.width != 4
        || positions.dtype != Dtype::I32
        || y.dtype != Dtype::F32
        || y.width != axis.max(2) + 4
    {
        return Err(refuse(
            OP,
            "the token grid is [clips, 4] i32, the positions i32 and the cells max(3, axis + 1) \
             + 3 f32 columns",
        ));
    }
    if window.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(CELLS, "conv_cells_rows").apply(Grid::of([window.rows, 1, 1], [64, 1, 1])),
        &[
            tgrid.arg(),
            positions.arg(),
            y.arg_mut(),
            clips.rows.arg(),
            axis.arg(),
            y.width.arg(),
            window.rows.arg(),
            base.arg(),
            window.row0.arg(),
            clips.row0.arg(),
        ],
    )
}

pub fn group_first(
    ctx: &Ctx<'_>,
    x: Tensor,
    csr: Tensor,
    groups: Tensor,
    lanes: impl Into<Placed>,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "gather.group_first";
    let (lanes, y): (Placed, Placed) = (lanes.into(), y.into());
    if [csr.dtype, groups.dtype, lanes.dtype] != [Dtype::I32; 3]
        || x.dtype != Dtype::F32
        || y.dtype != Dtype::F32
        || y.width != x.width
        || csr.rows == 0
    {
        return Err(refuse(
            OP,
            "the tables are i32 and the rows as many f32 columns as the packed rows",
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(CELLS, "conv_cells_group_first").apply(Grid::of([y.rows, 1, 1], [64, 1, 1])),
        &[
            x.arg(),
            csr.arg(),
            groups.arg(),
            lanes.arg(),
            y.arg_mut(),
            y.width.arg(),
            groups.rows.arg(),
            (csr.rows - 1).arg(),
            y.rows.arg(),
            lanes.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn group_rows(
    ctx: &Ctx<'_>,
    csr: Tensor,
    groups: Tensor,
    lanes: impl Into<Placed>,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "gather.group_rows";
    let (lanes, y): (Placed, Placed) = (lanes.into(), y.into());
    if [csr.dtype, groups.dtype, lanes.dtype] != [Dtype::I32; 3]
        || y.dtype != Dtype::F32
        || y.width != 1
        || csr.rows == 0
    {
        return Err(refuse(
            OP,
            "the tables are i32 and the counts one f32 column",
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    ctx.fire(
        Fire::at(CELLS, "conv_cells_group_rows").apply(Grid::of([y.rows, 1, 1], [64, 1, 1])),
        &[
            csr.arg(),
            groups.arg(),
            lanes.arg(),
            y.arg_mut(),
            groups.rows.arg(),
            (csr.rows - 1).arg(),
            y.rows.arg(),
            lanes.at.arg(),
            y.at.arg(),
        ],
    )
}
