//! Products over an attention's heads: a mix across them, each output head a
//! weighted sum of the input heads, and a product within each.

use dtype::Dtype;

use crate::lower::stablehlo::check::{elem_of, expect};
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Elem, Func, Val};
use crate::lower::stablehlo::tensor::{Landing, Operand};

/// `y[t, o, :] = Σ_h w[h, o] · act[t, h, :]` (`w[o, h]` where
/// `w_transposed`): `act` `heads` heads of `d`, `w` `heads · n` weights, the
/// answer `n` heads of `d`, summed in f32.
#[allow(clippy::too_many_arguments)]
pub fn mix_heads(
    f: &mut Func,
    act: Operand,
    w: Operand,
    heads: u32,
    n: u32,
    d: u32,
    w_transposed: bool,
    y: Landing,
) -> Result<Val, Error> {
    const OP: &str = "linear.mix_heads";
    let (h64, n64, d64) = (u64::from(heads), u64::from(n), u64::from(d));
    if heads == 0 || n == 0 || d == 0 {
        return Err(refuse(OP, "a mix of no heads, or of empty ones"));
    }
    if u64::from(act.width) != h64 * d64 {
        return Err(refuse(
            OP,
            format!("the {}-wide input is not {heads} heads of {d}", act.width),
        ));
    }
    if w.elements() != h64 * n64 {
        return Err(refuse(
            OP,
            format!(
                "the weight holds {} values, not {heads} by {n}",
                w.elements()
            ),
        ));
    }
    if u64::from(y.width) != n64 * d64 || y.rows != act.rows {
        return Err(refuse(
            OP,
            format!(
                "the answer of {} rows by {} is not {n} heads of {d}",
                y.rows, y.width
            ),
        ));
    }
    let (rows, h, n, d) = (
        i64::from(act.rows),
        i64::from(heads),
        i64::from(n),
        i64::from(d),
    );
    let a = f.convert(act.val, Elem::F32);
    let a = f.reshape(a, &[rows, h, d])?;
    let wv = f.convert(w.val, Elem::F32);
    // `[heads, n]`, the contracted axis first.
    let wv = if w_transposed {
        let wv = f.reshape(wv, &[n, h])?;
        f.transpose(wv, &[1, 0])?
    } else {
        f.reshape(wv, &[h, n])?
    };
    // `[rows, d, n]`, then each output head's `d` contiguous.
    let mixed = f.dot_general(a, wv, &[], &[], &[1], &[0], Elem::F32)?;
    let mixed = f.transpose(mixed, &[0, 2, 1])?;
    let mixed = f.reshape(mixed, &[rows, n * d])?;
    Ok(f.convert(mixed, elem_of(OP, y.dtype)?))
}

/// `y[t, h, o] = Σ_i act[t, h, i] · w[h, o, i]` (`w[h, i, o]` where not
/// `w_transposed`): `act` `heads` heads of `k`, `w` `heads · n · k` weights,
/// the answer `heads` heads of `n`, summed in f32.
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul(
    f: &mut Func,
    act: Operand,
    w: Operand,
    heads: u32,
    k: u32,
    n: u32,
    w_transposed: bool,
    y: Landing,
) -> Result<Val, Error> {
    const OP: &str = "linear.batched_matmul";
    let (h64, k64, n64) = (u64::from(heads), u64::from(k), u64::from(n));
    if heads == 0 || k == 0 || n == 0 {
        return Err(refuse(OP, "a product within no heads, or empty ones"));
    }
    // (a quantized weight's codes are no weights)
    for t in [act, w] {
        expect(OP, t, &[Dtype::Bf16, Dtype::F16, Dtype::F32])?;
    }
    if u64::from(act.width) != h64 * k64
        || w.elements() != h64 * n64 * k64
        || u64::from(y.width) != h64 * n64
        || y.rows != act.rows
    {
        return Err(refuse(
            OP,
            format!(
                "{} rows of {}, a weight of {} and {} rows of {} are not {heads} heads of {k} to \
                 {n}",
                act.rows,
                act.width,
                w.elements(),
                y.rows,
                y.width
            ),
        ));
    }
    let (rows, h, k, n) = (
        i64::from(act.rows),
        i64::from(heads),
        i64::from(k),
        i64::from(n),
    );
    let a = f.convert(act.val, Elem::F32);
    let a = f.reshape(a, &[rows, h, k])?;
    let wv = f.convert(w.val, Elem::F32);
    let (shape, along) = if w_transposed {
        ([h, n, k], 2)
    } else {
        ([h, k, n], 1)
    };
    let wv = f.reshape(wv, &shape)?;
    // `[heads, rows, n]`, then each row's heads side by side.
    let made = f.dot_general(a, wv, &[1], &[0], &[2], &[along], Elem::F32)?;
    let made = f.transpose(made, &[1, 0, 2])?;
    let made = f.reshape(made, &[rows, h * n])?;
    Ok(f.convert(made, elem_of(OP, y.dtype)?))
}
