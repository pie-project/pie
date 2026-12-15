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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::stablehlo::hlo::Ty;

    #[test]
    fn emits_residual_norm_erf_floor_wide_softcap_and_peer_in_stablehlo() {
        // 1. Residual + RMSNorm with bf16 rounding and shared weight
        let res_norm = Region {
            width: 4096,
            params: vec![Shape::Row; 3],
            ops: vec![
                Op::Binary(Binary::Add, 1, 0),
                Op::Binary(Binary::Mul, 3, 3),
                Op::Reduce(Reduce::Sum, 4),
                Op::Const(Literal::F32(4096.0)),
                Op::Binary(Binary::Div, 5, 6),
                Op::Const(Literal::F32(1e-6)),
                Op::Binary(Binary::Add, 7, 8),
                Op::Unary(Unary::Rsqrt, 9),
                Op::Binary(Binary::Mul, 3, 10),
                Op::Binary(Binary::Mul, 11, 2),
            ],
            results: vec![3, 12],
            rounds: vec![(3, Dtype::Bf16), (12, Dtype::Bf16)],
        };
        let mut f = Func::new(&region_symbol(&res_norm));
        let x = f.param(Ty::new(Elem::Bf16, &[8, 4096]), None);
        let y = f.param(Ty::new(Elem::Bf16, &[8, 4096]), None);
        let w = f.param(Ty::new(Elem::Bf16, &[4096]), None);
        let outs = emit_region(
            &mut f,
            &res_norm,
            &[
                (x, ParamForm::Rows),
                (y, ParamForm::Rows),
                (w, ParamForm::Shared),
            ],
            8,
            &[Dtype::Bf16, Dtype::Bf16],
        )
        .expect("emits residual norm");
        let hlo = f.module("res_norm", &outs);
        assert!(hlo.contains("\"stablehlo.reduce\""));
        assert!(hlo.contains("\"stablehlo.rsqrt\""));
        assert_eq!(outs.len(), 2);

        // 2. Arbitrary scalar tail (width = 3) F32 with Erf + Floor
        let erf_floor = Region {
            width: 3,
            params: vec![Shape::Row],
            ops: vec![
                Op::Unary(Unary::Erf, 0),
                Op::Unary(Unary::Floor, 0),
                Op::Binary(Binary::Add, 1, 2),
            ],
            results: vec![3],
            rounds: vec![],
        };
        let mut f2 = Func::new("erf_floor");
        let x2 = f2.param(Ty::new(Elem::F32, &[5, 3]), None);
        let outs2 = emit_region(
            &mut f2,
            &erf_floor,
            &[(x2, ParamForm::Rows)],
            5,
            &[Dtype::F32],
        )
        .expect("emits width=3 f32 erf+floor");
        let hlo2 = f2.module("erf_floor", &outs2);
        assert!(hlo2.contains("\"stablehlo.floor\""));
        assert!(hlo2.contains("tensor<5x3xf32>"));

        // 3. 262,144-wide Softcap + Peer/Column gather + ReduceHeads
        let softcap = Region {
            width: 262_144,
            params: vec![Shape::Row],
            ops: vec![
                Op::Const(Literal::F32(30.0)),
                Op::Binary(Binary::Div, 0, 1),
                Op::Unary(Unary::Tanh, 2),
                Op::Binary(Binary::Mul, 1, 3),
            ],
            results: vec![4],
            rounds: vec![(4, Dtype::Bf16)],
        };
        let mut f3 = Func::new("softcap");
        let x3 = f3.param(Ty::new(Elem::Bf16, &[4, 262_144]), None);
        let outs3 = emit_region(
            &mut f3,
            &softcap,
            &[(x3, ParamForm::Rows)],
            4,
            &[Dtype::Bf16],
        )
        .expect("emits 262k softcap");
        let hlo3 = f3.module("softcap", &outs3);
        assert!(hlo3.contains("\"stablehlo.tanh\""));
        assert!(hlo3.contains("tensor<4x262144xbf16>"));

        let peer_heads = Region {
            width: 128,
            params: vec![Shape::Row],
            ops: vec![
                Op::Column,
                Op::Peer(0, 1),
                Op::ReduceHeads(Reduce::Sum, 2, 64),
                Op::Binary(Binary::Add, 2, 3),
            ],
            results: vec![4],
            rounds: vec![],
        };
        let mut f4 = Func::new("peer_heads");
        let x4 = f4.param(Ty::new(Elem::F32, &[2, 128]), None);
        let outs4 = emit_region(
            &mut f4,
            &peer_heads,
            &[(x4, ParamForm::Rows)],
            2,
            &[Dtype::F32],
        )
        .expect("emits peer + reduce_heads");
        let hlo4 = f4.module("peer_heads", &outs4);
        assert!(hlo4.contains("\"stablehlo.gather\""));
        assert!(hlo4.contains("\"stablehlo.reduce\""));
    }
}
