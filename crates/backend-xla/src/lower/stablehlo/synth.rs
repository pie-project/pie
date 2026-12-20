//! Universal Loop Floor emitter for XLA (StableHLO): lowers any
//! [`poem_loop::Region`] directly into fused StableHLO tensor ops over
//! `[rows, width]`, supporting arbitrary widths (including scalar tails and
//! 262k-wide softcap), `F32`/`Bf16`/`F16` inputs and outputs, `Unary::Erf`,
//! `Unary::Floor`, `Reduce`, `ReduceHeads`, `Column`, `Peer`, and exact
//! intermediate roundings.

use dtype::Dtype;
use poem_loop::{Binary, Elem as IrElem, Literal, Op, Reduce, Region, Shape, Unary};

use crate::lower::stablehlo::check::elem_of;
use crate::lower::stablehlo::error::{Error, refuse};
use crate::lower::stablehlo::hlo::{Cmp, Elem, Fold, Func, GatherDims, Val};

const OP: &str = "elemwise.synth";

/// How each region parameter is supplied to [`emit_region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamForm {
    /// Per-row tensor `[rows, width]`.
    Rows,
    /// Shared 1-row tensor `[width]` or `[1, width]` broadcast across all rows.
    Shared,
    /// Per-row scalar `[rows]` or `[rows, 1]` (or scalar `[]`).
    One,
}

/// Lowers `region` into StableHLO ops inside `f` over `rows` rows of
/// `region.width` columns, returning one StableHLO [`Val`] per region result
/// cast to `out_dtypes[k]`.
pub fn emit_region(
    f: &mut Func,
    region: &Region,
    params: &[(Val, ParamForm)],
    rows: i64,
    out_dtypes: &[Dtype],
) -> Result<Vec<Val>, Error> {
    let types = region
        .types()
        .map_err(|e| refuse(OP, format!("invalid region: {e}")))?;
    if params.len() != region.params.len() {
        return Err(refuse(
            OP,
            format!(
                "expected {} params for region, got {}",
                region.params.len(),
                params.len()
            ),
        ));
    }
    if out_dtypes.len() != region.results.len() {
        return Err(refuse(
            OP,
            format!(
                "expected {} output dtypes for region, got {}",
                region.results.len(),
                out_dtypes.len()
            ),
        ));
    }
    if rows <= 0 {
        return Err(refuse(OP, format!("rows must be positive, got {rows}")));
    }
    let width = i64::from(region.width);

    // Prepare parameter values in F32 with canonical shapes:
    //   Shape::Row     -> [rows, width]
    //   Shape::Scalar  -> [rows, 1]
    //   Shape::Head(h) -> [rows, width / h]
    let mut vals: Vec<Val> = Vec::with_capacity(types.len());
    for (idx, (&(val, form), &shape)) in params.iter().zip(&region.params).enumerate() {
        let v = f.convert(val, Elem::F32);
        let shaped = match (shape, form) {
            (Shape::Row, ParamForm::Rows) => {
                if f.dims(v) == [rows, width] {
                    v
                } else {
                    f.reshape(v, &[rows, width])?
                }
            }
            (Shape::Row, ParamForm::Shared) => {
                let d = f.dims(v).to_vec();
                let row = if d == [width] {
                    v
                } else if d == [1, width] || d == [width, 1] {
                    f.reshape(v, &[width])?
                } else {
                    return Err(refuse(
                        OP,
                        format!("shared param {idx} has dims {d:?}, expected [{width}]"),
                    ));
                };
                f.broadcast(row, &[rows, width], &[1])?
            }
            (Shape::Scalar, ParamForm::One) => {
                let d = f.dims(v).to_vec();
                if d.is_empty() {
                    f.splat(v, &[rows, 1])?
                } else if d == [rows] {
                    f.reshape(v, &[rows, 1])?
                } else if d == [rows, 1] {
                    v
                } else if d == [1] {
                    let s = f.reshape(v, &[])?;
                    f.splat(s, &[rows, 1])?
                } else {
                    return Err(refuse(
                        OP,
                        format!("scalar param {idx} has dims {d:?}, expected [{rows}] or []"),
                    ));
                }
            }
            _ => {
                return Err(refuse(
                    OP,
                    format!("param {idx} form {form:?} mismatches region shape {shape:?}"),
                ));
            }
        };
        vals.push(shaped);
    }

    let n_params = region.params.len() as u32;
    for (at, op) in region.ops.iter().enumerate() {
        let out_id = n_params + at as u32;
        let (out_shape, _out_elem) = types[out_id as usize];
        let v = match *op {
            Op::Const(lit) => match lit {
                Literal::F32(x) => f.const_f(Elem::F32, f64::from(x), &[rows, 1]),
                Literal::Bool(b) => f.const_i(Elem::Pred, i64::from(b), &[rows, 1]),
                Literal::U32(u) => f.const_i(Elem::U32, i64::from(u), &[rows, 1]),
            },
            Op::Spec(_, elem) => match elem {
                poem_loop::Elem::F32 => f.const_f(Elem::F32, 0.0, &[rows, 1]),
                poem_loop::Elem::Bool => f.const_i(Elem::Pred, 0, &[rows, 1]),
                poem_loop::Elem::U32 => f.const_i(Elem::U32, 0, &[rows, 1]),
            },
            Op::Column => f.iota(Elem::U32, &[rows, width], 1),
            Op::Broadcast(a) => promote(
                f,
                vals[a as usize],
                types[a as usize].0,
                Shape::Row,
                rows,
                width,
            )?,
            Op::Unary(u, a) => {
                let x = vals[a as usize];
                match u {
                    Unary::Exp => f.exp(x),
                    Unary::Log => f.log(x),
                    Unary::Recip => {
                        let one = f.like_f(x, 1.0);
                        f.div(one, x)?
                    }
                    Unary::Sin => f.sin(x),
                    Unary::Cos => f.cos(x),
                    Unary::Sqrt => f.sqrt(x),
                    Unary::Rsqrt => f.rsqrt(x),
                    Unary::Tanh => f.tanh(x),
                    Unary::Erf => f.erf(x)?,
                    Unary::Floor => f.floor(x),
                    Unary::Neg => f.neg(x),
                    Unary::Abs => f.abs(x),
                    Unary::Sign => f.sign(x),
                    Unary::Not => f.not(x),
                    // No StableHLO lowering computes an arctangent yet:
                    // refused by name.
                    Unary::Atan => return Err(refuse(OP, "no StableHLO lowering computes atan")),
                }
            }
            Op::Binary(b, a, c) => {
                let lhs = promote(
                    f,
                    vals[a as usize],
                    types[a as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                let rhs = promote(
                    f,
                    vals[c as usize],
                    types[c as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                match b {
                    Binary::Add => f.add(lhs, rhs)?,
                    Binary::Sub => f.sub(lhs, rhs)?,
                    Binary::Mul => f.mul(lhs, rhs)?,
                    Binary::Div => f.div(lhs, rhs)?,
                    Binary::Max => f.max(lhs, rhs)?,
                    Binary::Min => f.min(lhs, rhs)?,
                    Binary::Rem => f.rem(lhs, rhs)?,
                    Binary::Pow => f.pow(lhs, rhs)?,
                    Binary::And => f.and(lhs, rhs)?,
                    Binary::Or => f.or(lhs, rhs)?,
                    Binary::Gt => f.compare(Cmp::Gt, lhs, rhs)?,
                    Binary::Ge => f.compare(Cmp::Ge, lhs, rhs)?,
                    Binary::Eq => f.compare(Cmp::Eq, lhs, rhs)?,
                    Binary::Ne => f.compare(Cmp::Ne, lhs, rhs)?,
                    Binary::Lt => f.compare(Cmp::Lt, lhs, rhs)?,
                    Binary::Le => f.compare(Cmp::Le, lhs, rhs)?,
                }
            }
            Op::Select(cond, a, b) => {
                let p = promote(
                    f,
                    vals[cond as usize],
                    types[cond as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                let lhs = promote(
                    f,
                    vals[a as usize],
                    types[a as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                let rhs = promote(
                    f,
                    vals[b as usize],
                    types[b as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                f.select(p, lhs, rhs)?
            }
            Op::Fma(a, b, c) => {
                let va = promote(
                    f,
                    vals[a as usize],
                    types[a as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                let vb = promote(
                    f,
                    vals[b as usize],
                    types[b as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                let vc = promote(
                    f,
                    vals[c as usize],
                    types[c as usize].0,
                    out_shape,
                    rows,
                    width,
                )?;
                let prod = f.mul(va, vb)?;
                f.add(prod, vc)?
            }
            Op::Cast(a, to) => {
                let x = vals[a as usize];
                let from = types[a as usize].1;
                cast_ir(f, x, from, to)?
            }
            Op::BitUnpack { .. } | Op::MinifloatCast { .. } => {
                return Err(Error::Unsupported {
                    op: "synth.floor_atom",
                });
            }
            Op::Reduce(r, a) => {
                let x = vals[a as usize];
                let red = f.reduce(x, &[1], fold_of(r))?;
                f.reshape(red, &[rows, 1])?
            }
            Op::ReduceHeads(r, a, head_size) => {
                let x = vals[a as usize];
                let heads = width / i64::from(head_size);
                let shaped = f.reshape(x, &[rows, heads, i64::from(head_size)])?;
                f.reduce(shaped, &[2], fold_of(r))?
            }
            Op::Peer(src, at_col)
            | Op::CodebookLut {
                table: src,
                index: at_col,
            } => {
                let table = vals[src as usize];
                let col_idx = f.convert(vals[at_col as usize], Elem::I32);
                let row_idx = f.iota(Elem::I32, &[rows, width], 0);
                let r_exp = f.reshape(row_idx, &[rows, width, 1])?;
                let c_exp = f.reshape(col_idx, &[rows, width, 1])?;
                let coords = f.concat(&[r_exp, c_exp], 2)?;
                f.gather(
                    table,
                    coords,
                    &GatherDims {
                        offset_dims: vec![],
                        collapsed_slice_dims: vec![0, 1],
                        start_index_map: vec![0, 1],
                        index_vector_dim: 2,
                        ..GatherDims::default()
                    },
                    &[1, 1],
                )?
            }
        };

        // Apply intermediate rounding if requested (results round on final cast).
        let v = if !region.results.contains(&out_id)
            && let Some(round_dt) = region.rounding(out_id)
        {
            let narrow = elem_of(OP, round_dt)?;
            let r = f.convert(v, narrow);
            f.convert(r, Elem::F32)
        } else {
            v
        };
        vals.push(v);
    }

    let mut outs = Vec::with_capacity(region.results.len());
    for (&res_id, &out_dt) in region.results.iter().zip(out_dtypes) {
        let v = promote(
            f,
            vals[res_id as usize],
            types[res_id as usize].0,
            Shape::Row,
            rows,
            width,
        )?;
        let target_elem = elem_of(OP, out_dt)?;
        outs.push(f.convert(v, target_elem));
    }
    Ok(outs)
}

fn fold_of(r: Reduce) -> Fold {
    match r {
        Reduce::Sum => Fold::Sum,
        Reduce::Max => Fold::Max,
        Reduce::Min => Fold::Min,
    }
}

fn cast_ir(f: &mut Func, x: Val, from: IrElem, to: IrElem) -> Result<Val, Error> {
    if from == to {
        return Ok(x);
    }
    Ok(match (from, to) {
        (IrElem::Bool, IrElem::F32) => {
            let dims: Vec<i64> = f.dims(x).into();
            let one = f.const_f(Elem::F32, 1.0, &dims);
            let zero = f.const_f(Elem::F32, 0.0, &dims);
            f.select(x, one, zero)?
        }
        (IrElem::Bool, IrElem::U32) => {
            let dims: Vec<i64> = f.dims(x).into();
            let one = f.const_i(Elem::U32, 1, &dims);
            let zero = f.const_i(Elem::U32, 0, &dims);
            f.select(x, one, zero)?
        }
        (IrElem::F32, IrElem::Bool) => {
            let zero = f.like_f(x, 0.0);
            f.compare(Cmp::Ne, x, zero)?
        }
        (IrElem::U32, IrElem::Bool) => {
            let zero = f.like_i(x, 0);
            f.compare(Cmp::Ne, x, zero)?
        }
        (IrElem::F32, IrElem::U32) => f.convert(x, Elem::U32),
        (IrElem::U32, IrElem::F32) => f.convert(x, Elem::F32),
        _ => x,
    })
}

fn promote(
    f: &mut Func,
    v: Val,
    from: Shape,
    to: Shape,
    rows: i64,
    width: i64,
) -> Result<Val, Error> {
    if from == to {
        return Ok(v);
    }
    match (from, to) {
        (Shape::Scalar, Shape::Row) => Ok(f.broadcast(v, &[rows, width], &[0, 1])?),
        (Shape::Scalar, Shape::Head(h)) => {
            let heads = width / i64::from(h);
            Ok(f.broadcast(v, &[rows, heads], &[0, 1])?)
        }
        (Shape::Head(h), Shape::Row) => {
            let heads = width / i64::from(h);
            let exp = f.broadcast(v, &[rows, heads, i64::from(h)], &[0, 1])?;
            Ok(f.reshape(exp, &[rows, width])?)
        }
        _ => Err(refuse(
            OP,
            format!("cannot broadcast shape {from:?} to {to:?}"),
        )),
    }
}

/// Checks whether a [`Region`] can be lowered by [`emit_region`].
pub fn supports(region: &Region, _out_dtypes: &[Dtype]) -> Result<(), Error> {
    region
        .types()
        .map_err(|e| refuse(OP, format!("invalid region: {e}")))?;
    Ok(())
}

/// Computes the canonical hash of a `Region` for StableHLO function naming.
#[must_use]
pub fn region_symbol(region: &Region) -> String {
    format!("pie_synth_{:016x}", region.key())
}
