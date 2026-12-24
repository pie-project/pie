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
/// own `width / g` adjacent columns (`[rows, g]`).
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
