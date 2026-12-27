//! An operand of a pointwise binary spread over its `[rows, width]` result.

use crate::lower::stablehlo::Error;
use crate::lower::stablehlo::hlo::{Elem, Func, Val};

/// `v`, an operand of `op` whose result is `[rows, width]`, as f32 over the
/// whole result. `columns`: the operand is declared `[n]`, one value a
/// column (or one in all, `n == 1`), whatever its handle's rows (a load
/// lays a weight's vector as an `[n, 1]` column, which a fire of `n` rows
/// would otherwise read as one value a row). Otherwise its dims tell: the
/// whole result, a value a row (`[rows, 1]`, `[rows]`), a value a column
/// (`[width]`, `[1, width]`), one value, or `g` values a row each over its
/// own `width / g` adjacent columns (`[rows, g]`). `tiled`: a declared
/// vector of `n` columns, `n` a whole part of `width`, is repeated along
/// them (a head's gains over every head).
///
/// # Errors
///
/// An operand none of these spreads, by `op`'s name.
pub fn spread(
    f: &mut Func,
    v: Val,
    rows: i64,
    width: i64,
    columns: Option<i64>,
    tiled: bool,
    op: &'static str,
) -> Result<Val, Error> {
    let v = f.convert(v, Elem::F32);
    let d = f.dims(v).to_vec();
    if let Some(n) = columns {
        return if n == width {
            let s = f.reshape(v, &[width])?;
            f.broadcast(s, &[rows, width], &[1]).map_err(Into::into)
        } else if n == 1 {
            let s = f.reshape(v, &[])?;
            f.splat(s, &[rows, width]).map_err(Into::into)
        } else if tiled && n > 0 && width % n == 0 {
            let s = f.reshape(v, &[n])?;
            let s = f.broadcast(s, &[rows, width / n, n], &[2])?;
            f.reshape(s, &[rows, width]).map_err(Into::into)
        } else {
            Err(Error::Unsupported { op })
        };
    }
    if d == [rows, width] {
        Ok(v)
    } else if d == [rows, 1] {
        let s = f.reshape(v, &[rows])?;
        f.broadcast(s, &[rows, width], &[0]).map_err(Into::into)
    } else if d == [rows] {
        f.broadcast(v, &[rows, width], &[0]).map_err(Into::into)
    } else if d == [width] {
        f.broadcast(v, &[rows, width], &[1]).map_err(Into::into)
    } else if d == [1, width] {
        let s = f.reshape(v, &[width])?;
        f.broadcast(s, &[rows, width], &[1]).map_err(Into::into)
    } else if d == [1] || d == [1, 1] {
        let s = f.reshape(v, &[])?;
        f.splat(s, &[rows, width]).map_err(Into::into)
    } else if d.len() == 2 && d[0] == rows && d[1] > 0 && width % d[1] == 0 {
        let g = d[1];
        let b = f.broadcast(v, &[rows, g, width / g], &[0, 1])?;
        f.reshape(b, &[rows, width]).map_err(Into::into)
    } else {
        Err(Error::Unsupported { op })
    }
}

/// `v`'s first `rows` rows, zeros past those it has.
pub fn first_rows(f: &mut Func, v: Val, rows: i64) -> Result<Val, Error> {
    let held = f.dims(v)[0];
    if held == rows {
        Ok(v)
    } else if held > rows {
        Ok(f.slice_axis(v, 0, 0, rows)?)
    } else {
        let zero = f.const_f(f.elem(v), 0.0, &[]);
        Ok(f.pad(v, zero, &[0, 0], &[rows - held, 0], &[0, 0])?)
    }
}
