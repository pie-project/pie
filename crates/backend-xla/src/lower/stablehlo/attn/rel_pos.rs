//! Attention among the rows of each clip, scored by relative position too.

use crate::lower::stablehlo::conv::{
    add_k, div_k, lanes_of, mul_k, nonzero, place, rebased, spread, zero_invalid,
};
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Cmp, Elem, Fold, Func, Val};
use crate::lower::stablehlo::tensor::{Landing, Operand, Stored};
use dtype::Dtype;
use poem_ir::Chunks;

/// The dense scores of a query chunk, in bytes.
const SCORE_BUDGET: i64 = 64 << 20;

/// What a row's score of a key adds by their distance.
#[derive(Clone, Copy, Debug)]
pub struct Rel {
    /// `[c, c]` (out, in), the projection of the positions' sinusoids.
    pub proj: Operand,
    /// `[heads, d]` f32 each: `u` on the content's side, `v` on the
    /// position's.
    pub u: Operand,
    pub v: Operand,
    /// The sinusoids' base.
    pub base: f32,
}

/// Row `i` scores key `j` of its clip (of its chunk and the `left` before
/// it) by `sm_scale · ((q_i + u)·k_j + (q_i + v)·R(i − j))` a head, `R(r)`
/// the projection of `r`'s interleaved sinusoid, and answers the softmax's
/// mean of the values, in f32 with one rounding; a row no clip holds lands
/// zero. kernels-cuda `attn/rel_pos.cu`.
///
/// Two rows of a clip lie as far apart in the fire as in the clip, so the
/// positions are projected once for the fire's rows, at every distance, and
/// each query chunk takes its span of them, a diagonal a distance.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    f: &mut Func,
    q: Operand,
    k: Operand,
    v: Operand,
    grid: Operand,
    rel: Rel,
    heads: u32,
    sm_scale: f32,
    chunks: Option<Chunks>,
    y: Landing,
    grid_base: u32,
) -> Result<Val, Error> {
    const OP: &str = "attn.rel_pos";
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
    nonzero(OP, "heads", heads)?;
    nonzero(OP, "rows", q.rows)?;
    let (rows, c, h) = (i64::from(q.rows), i64::from(q.width), i64::from(heads));
    let d = c / h;
    if h * d != c || c % 2 != 0 {
        return Err(refuse(
            OP,
            format!("rows of {c} hold no {h} heads of sine and cosine pairs"),
        ));
    }
    lanes_of(OP, "input", grid)?;
    let grid = rebased(f, grid, grid_base)?;

    // The keys a row reads: its clip's, or its chunks'.
    let p = place(f, grid.val, rows)?;
    let held = f.mul(p.b.h, p.b.w)?;
    let held = f.mul(held, p.b.t)?;
    let (begin, end) = match chunks {
        None => (p.b.off, f.add(p.b.off, held)?),
        Some(Chunks { size, left }) => {
            nonzero(OP, "a chunk's rows", size)?;
            let size = i64::from(size);
            let row = f.iota(Elem::I32, &[rows], 0);
            let at = f.sub(row, p.b.off)?;
            let at = div_k(f, at, size)?;
            let first = add_k(f, at, -i64::from(left))?;
            let zero = f.like_i(first, 0);
            let first = f.max(first, zero)?;
            let first = mul_k(f, first, size)?;
            let last = add_k(f, at, 1)?;
            let last = mul_k(f, last, size)?;
            let last = f.min(last, held)?;
            (f.add(first, p.b.off)?, f.add(last, p.b.off)?)
        }
    };

    // Row `t` of the positions: distance `rows - 1 - t`, projected.
    let span = 2 * rows - 1;
    let freqs: Vec<f64> = (0..c / 2)
        .map(|m| f64::from(1.0 / rel.base.powf((2 * m) as f32 / c as f32)))
        .collect();
    let freqs = f.const_floats(Elem::F32, &freqs, &[c / 2])?;
    let freqs = spread(f, freqs, &[span, c / 2], &[1])?;
    let t = f.iota(Elem::F32, &[span, c / 2], 0);
    let last = f.like_f(t, (rows - 1) as f64);
    let r = f.sub(last, t)?;
    let angle = f.mul(r, freqs)?;
    let (sin, cos) = (f.sin(angle), f.cos(angle));
    let pair = [span, c / 2, 1];
    let (sin, cos) = (f.reshape(sin, &pair)?, f.reshape(cos, &pair)?);
    let waves = f.concat(&[sin, cos], 2)?;
    let waves = f.reshape(waves, &[span, c])?;
    let proj = rel.proj.f32(f);
    let table = f.matmul_nt(waves, proj, Elem::F32)?;

    let qv = q.f32(f);
    let biased = |f: &mut Func, bias: Operand| -> Result<Val, Error> {
        let bias = bias.f32(f);
        let bias = f.reshape(bias, &[c])?;
        let bias = spread(f, bias, &[rows, c], &[1])?;
        let x = f.add(qv, bias)?;
        Ok(f.reshape(x, &[rows, h, d])?)
    };
    let (qu, qp) = (biased(f, rel.u)?, biased(f, rel.v)?);
    let (kv, vv) = (k.f32(f), v.f32(f));
    let kv = f.reshape(kv, &[rows, h, d])?;
    let vv = f.reshape(vv, &[rows, h, d])?;

    let chunk = (SCORE_BUDGET / (rows * h * 4)).clamp(1, rows);
    let mut outs = Vec::new();
    let mut q0 = 0;
    while q0 < rows {
        let n = chunk.min(rows - q0);
        let dims = [h, n, rows];
        let part = f.slice_axis(qu, 0, q0, q0 + n)?;
        let content = f.dot_general(part, kv, &[1], &[1], &[2], &[2], Elem::F32)?;
        // Query `i` of the chunk reads key `j` at the span's row
        // `(n - 1 - i) + j`: read as rows one shorter from its `n - 1`th
        // entry, the diagonals are columns.
        let wide = rows + n - 1;
        let low = rows - q0 - n;
        let near = f.slice_axis(table, 0, low, low + wide)?;
        let near = f.reshape(near, &[wide, h, d])?;
        let part = f.slice_axis(qp, 0, q0, q0 + n)?;
        let mut place = f.dot_general(part, near, &[1], &[1], &[2], &[2], Elem::F32)?;
        if n > 1 {
            place = f.reshape(place, &[h, n * wide])?;
            place = f.slice_axis(place, 1, n - 1, n - 1 + n * (wide - 1))?;
            place = f.reshape(place, &[h, n, wide - 1])?;
            place = f.slice_axis(place, 2, 0, rows)?;
        }
        let s = f.add(content, place)?;
        let s = f.scale(s, f64::from(sm_scale))?;

        let j = f.iota(Elem::I32, &dims, 2);
        let b = f.slice_axis(begin, 0, q0, q0 + n)?;
        let e = f.slice_axis(end, 0, q0, q0 + n)?;
        let b = spread(f, b, &dims, &[1])?;
        let e = spread(f, e, &dims, &[1])?;
        let from = f.compare(Cmp::Ge, j, b)?;
        let to = f.compare(Cmp::Lt, j, e)?;
        let seen = f.and(from, to)?;
        // (a row of no clip may read none: it lands zero below)
        let least = f.like_f(s, f64::from(f32::MIN));
        let s = f.select(seen, s, least)?;
        let m = f.reduce(s, &[2], Fold::Max)?;
        let m = spread(f, m, &dims, &[0, 1])?;
        let z = f.sub(s, m)?;
        let w = f.exp(z);
        let none = f.like_f(w, 0.0);
        let w = f.select(seen, w, none)?;
        let sum = f.reduce(w, &[2], Fold::Sum)?;
        let mixed = f.dot_general(w, vv, &[0], &[1], &[2], &[0], Elem::F32)?;
        let sum = spread(f, sum, &[h, n, d], &[0, 1])?;
        let o = f.div(mixed, sum)?;
        let o = f.transpose(o, &[1, 0, 2])?;
        outs.push(f.reshape(o, &[n, c])?);
        q0 += n;
    }
    let o = f.concat(&outs, 0)?;
    zero_invalid(f, o, p.valid)
}
