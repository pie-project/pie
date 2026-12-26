//! A frame's plane cut into windows and laid back (`poem_ir::Tiling`): the
//! window-major rows run clip by clip, frame by frame, window by window in
//! raster order, each window's rows in raster order, the plane padded at its
//! bottom and right to whole windows. They start at the first clip's.

use crate::lower::stablehlo::conv::{
    Boxes, add_k, boxes, cmp_k, exclusive, k, lanes_of, locate, movable, place, ravel, rebased,
    take_rows_or_zero, take1, unit_where_invalid, within,
};
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Cmp, Fold, Func, Val};
use crate::lower::stablehlo::tensor::{Landing, Operand};
use dtype::Dtype;

/// The windows of each box: one's extent, how many lie across the plane, and
/// the rows one holds.
struct Tiles {
    wh: Val,
    ww: Val,
    nh: Val,
    nw: Val,
    per: Val,
}

impl Tiles {
    /// Of `size` rows by columns, 0 one window across the whole axis.
    fn of(f: &mut Func, b: &Boxes, size: [u32; 2]) -> Result<Tiles, Error> {
        let mut axis = |n: Val, side: u32| -> Result<(Val, Val), Error> {
            let one = k(f, n, 1);
            let side = if side == 0 {
                f.max(n, one)?
            } else {
                k(f, n, i64::from(side))
            };
            let up = f.add(n, side)?;
            let up = add_k(f, up, -1)?;
            Ok((side, f.div(up, side)?))
        };
        let (wh, nh) = axis(b.h, size[0])?;
        let (ww, nw) = axis(b.w, size[1])?;
        let per = f.mul(wh, ww)?;
        Ok(Tiles {
            wh,
            ww,
            nh,
            nw,
            per,
        })
    }

    /// The windows a box holds, every frame's.
    fn count(&self, f: &mut Func, b: &Boxes) -> Result<Val, Error> {
        let n = f.mul(self.nh, self.nw)?;
        Ok(f.mul(n, b.t)?)
    }
}

/// `x`'s rows on `grid` window-major, a padding row and a row past every
/// clip's zero, and each window's first row, the last one's end repeated to
/// `indptr`'s rows. kernels-cuda `conv::windows`, `conv::window_bounds`.
pub fn windows(
    f: &mut Func,
    x: Operand,
    grid: Operand,
    size: [u32; 2],
    y: Landing,
    indptr: Landing,
    base: u32,
) -> Result<(Val, Val), Error> {
    const OP: &str = "conv.windows";
    movable(OP, x, y)?;
    lanes_of(OP, "input", grid)?;
    if y.width != x.width || indptr.width != 1 || indptr.dtype != Dtype::I32 {
        return Err(refuse(
            OP,
            "a window keeps the channel width, and its bounds are one i32 each",
        ));
    }
    let grid = rebased(f, grid, base)?;
    let b = boxes(f, grid.val)?;
    let tiles = Tiles::of(f, &b, size)?;
    let count = tiles.count(f, &b)?;
    let held = f.mul(count, tiles.per)?;
    let start = exclusive(f, held)?;

    let at = locate(f, start, held, i64::from(y.rows))?;
    let own = b.at(f, at.lane)?;
    let own = unit_where_invalid(f, own, at.valid)?;
    let s = Tiles::of(f, &own, size)?;
    let zero = k(f, at.local, 0);
    let local = f.max(at.local, zero)?;
    let (window, inside) = (f.div(local, s.per)?, f.rem(local, s.per)?);
    let across = f.mul(s.nh, s.nw)?;
    let (t, tile) = (f.div(window, across)?, f.rem(window, across)?);
    let (down, right) = (f.div(tile, s.nw)?, f.rem(tile, s.nw)?);
    let (row, col) = (f.div(inside, s.ww)?, f.rem(inside, s.ww)?);
    let h = f.mul(down, s.wh)?;
    let h = f.add(h, row)?;
    let w = f.mul(right, s.ww)?;
    let w = f.add(w, col)?;
    let (tall, wide) = (within(f, h, own.h)?, within(f, w, own.w)?);
    let read = f.and(tall, wide)?;
    let read = f.and(read, at.valid)?;
    let src = ravel(f, &own, t, h, w)?;
    let rows = take_rows_or_zero(f, x.val, src, read)?;

    // Each bound its window's first row; past the last window, the end.
    let first = exclusive(f, count)?;
    let at = locate(f, first, count, i64::from(indptr.rows))?;
    let per = take1(f, tiles.per, at.lane)?;
    let into = f.mul(at.local, per)?;
    let from = take1(f, start, at.lane)?;
    let bound = f.add(from, into)?;
    let end = f.reduce(held, &[0], Fold::Sum)?;
    let end = f.splat(end, &[i64::from(indptr.rows)])?;
    let bound = f.select(at.valid, bound, end)?;
    let bound = f.reshape(bound, &[i64::from(indptr.rows), 1])?;
    Ok((rows, bound))
}

/// [`windows`]' inverse: each row of `grid`'s boxes from its window-major
/// row, the padding dropped; a row of no clip lands zero, and so does one
/// padded past the rows `x` was carved at. kernels-cuda `conv::unwindows`.
pub fn unwindows(
    f: &mut Func,
    x: Operand,
    grid: Operand,
    size: [u32; 2],
    y: Landing,
    base: u32,
) -> Result<Val, Error> {
    const OP: &str = "conv.unwindows";
    movable(OP, x, y)?;
    lanes_of(OP, "output", grid)?;
    if y.width != x.width {
        return Err(refuse(OP, "a window keeps the channel width"));
    }
    let grid = rebased(f, grid, base)?;
    let b = boxes(f, grid.val)?;
    let tiles = Tiles::of(f, &b, size)?;
    let count = tiles.count(f, &b)?;
    let held = f.mul(count, tiles.per)?;
    let start = exclusive(f, held)?;

    let o = place(f, grid.val, i64::from(y.rows))?;
    let s = Tiles::of(f, &o.b, size)?;
    let (down, row) = (f.div(o.v.h, s.wh)?, f.rem(o.v.h, s.wh)?);
    let (right, col) = (f.div(o.v.w, s.ww)?, f.rem(o.v.w, s.ww)?);
    let window = f.mul(o.v.t, s.nh)?;
    let window = f.add(window, down)?;
    let window = f.mul(window, s.nw)?;
    let window = f.add(window, right)?;
    let inside = f.mul(row, s.ww)?;
    let inside = f.add(inside, col)?;
    let src = f.mul(window, s.per)?;
    let src = f.add(src, inside)?;
    let from = take1(f, start, o.lane)?;
    let src = f.add(src, from)?;
    let landed = cmp_k(f, Cmp::Lt, src, i64::from(x.rows))?;
    let read = f.and(o.valid, landed)?;
    take_rows_or_zero(f, x.val, src, read)
}
