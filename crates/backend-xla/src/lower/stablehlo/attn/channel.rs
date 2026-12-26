//! Attention among the channels of each clip's rows.

use crate::lower::stablehlo::conv::{lanes_of, nonzero, place, rebased, spread};
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Cmp, Elem, Fold, Func, Val};
use crate::lower::stablehlo::tensor::{Landing, Operand, Stored};
use dtype::Dtype;

/// In each group of `head_dim` channels, a channel attends the group's:
/// `softmax(Σ_r q[r, i]·k[r, j] / √n) · v[r, j]`, the sum over the `n` rows
/// of a clip, in f32 with one rounding to the output; a row no clip holds
/// lands zero. kernels-cuda `attn::channel`. The clips are weighed in turn,
/// each over every row of the fire with the others' queries zeroed, so no
/// shape is a clip's.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    f: &mut Func,
    q: Operand,
    k: Operand,
    v: Operand,
    grid: Operand,
    head_dim: u32,
    y: Landing,
    base: u32,
) -> Result<Val, Error> {
    const OP: &str = "attn.channel";
    if q.dtype != Dtype::Bf16 {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: q.dtype,
        });
    }
    for (what, t) in [("key", k.shape()), ("value", v.shape()), ("output", y)] {
        if (t.rows, t.width, t.dtype) != (q.rows, q.width, q.dtype) {
            return Err(refuse(
                OP,
                format!(
                    "the {what} is {}x{} {:?}; the query is {}x{} {:?}, and all four share one shape",
                    t.rows, t.width, t.dtype, q.rows, q.width, q.dtype
                ),
            ));
        }
    }
    nonzero(OP, "a group's channels", head_dim)?;
    nonzero(OP, "rows", q.rows)?;
    if !q.width.is_multiple_of(head_dim) {
        return Err(refuse(
            OP,
            format!(
                "rows of {} channels hold no whole number of groups of {head_dim}",
                q.width
            ),
        ));
    }
    let lanes = i64::from(lanes_of(OP, "input", grid)?);
    let grid = rebased(f, grid, base)?;
    let (rows, c, d) = (i64::from(q.rows), i64::from(q.width), i64::from(head_dim));
    let grouped = [rows, c / d, d];
    let at = place(f, grid.val, rows)?;
    let held = f.slice_axis(grid.val, 1, 0, 3)?;
    let held = f.convert(held, Elem::F32);
    let held = f.reduce(held, &[1], Fold::Prod)?;
    let none = f.like_f(q.val, 0.0);
    let keys = f.reshape(k.val, &grouped)?;
    let values = v.f32(f);
    let values = f.reshape(values, &grouped)?;
    let mut o = f.like_f(q.val, 0.0);
    o = f.convert(o, Elem::F32);
    for lane in 0..lanes {
        let own = f.like_i(at.lane, lane);
        let own = f.compare(Cmp::Eq, at.lane, own)?;
        let own = f.and(own, at.valid)?;
        let own = spread(f, own, &[rows, c], &[0])?;
        let queries = f.select(own, q.val, none)?;
        let queries = f.reshape(queries, &grouped)?;
        let scores = f.dot_general(queries, keys, &[1], &[1], &[0], &[0], Elem::F32)?;
        // (a table's row of no voxels, a padding lane's, holds no row)
        let n = f.slice_axis(held, 0, lane, lane + 1)?;
        let one = f.like_f(n, 1.0);
        let n = f.max(n, one)?;
        let scale = f.rsqrt(n);
        let scale = f.reshape(scale, &[])?;
        let dims = f.dims(scores).to_vec();
        let scale = f.splat(scale, &dims)?;
        let scores = f.mul(scores, scale)?;
        let weights = f.softmax(scores, 2)?;
        let mixed = f.dot_general(values, weights, &[1], &[0], &[2], &[2], Elem::F32)?;
        let mixed = f.transpose(mixed, &[1, 0, 2])?;
        let mixed = f.reshape(mixed, &[rows, c])?;
        o = f.select(own, mixed, o)?;
    }
    Ok(o)
}
