use crate::handle::Tensor;
use crate::lower::stablehlo::elemwise;
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, RopeForm, ValueId};
use poem_ir::{NormAxis, NormWeight};

use poem_ir::Operands;

use crate::run::Run;

impl DispatchElemwise for Run<'_> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        if self.norm_rope(op)? {
            return Ok(());
        }
        self.elemwise(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    /// `crate::lower::stablehlo::elemwise::rope::normed`: a rope over q and k (where
    /// given) that per-head rms norms landed, turned from the rows those
    /// norms read, from `kernel.norm.rope_from` rows; the norms' results go
    /// unread. `false` (nothing lowered) where the chip or the kernel
    /// declines.
    fn norm_rope(&mut self, op: &Elemwise) -> Result<bool, KernelError> {
        let (q, k, positions, head_dim, theta, rotary_dim, span) = match *op {
            Elemwise::Rope {
                q,
                k: k @ Some(_),
                positions,
                head_dim,
                theta,
                freqs: None,
                turn:
                    poem_ir::Turn::Full {
                        interleaved: false, ..
                    },
                ..
            } => (q, k, positions, head_dim, theta, head_dim, head_dim / 2),
            Elemwise::Rope {
                q,
                k,
                positions,
                head_dim,
                theta,
                freqs: None,
                turn:
                    poem_ir::Turn::Partial {
                        rotary_dim, span, ..
                    },
                ..
            } => (q, k, positions, head_dim, theta, rotary_dim, span),
            _ => return Ok(false),
        };
        let mut planes = Vec::with_capacity(2);
        for v in std::iter::once(q).chain(k) {
            let Some(Some((x, weight, eps, width))) = self.norm_src.get(v.0 as usize).copied()
            else {
                return Ok(false);
            };
            let (NormWeight::Scale(w) | NormWeight::PlusOne(w)) = weight else {
                return Ok(false);
            };
            let (o, x) = (self.tensor(v), self.tensor(x));
            if width != head_dim || o.dtype != dtype::Dtype::Bf16 || o.rows != x.rows {
                return Ok(false);
            }
            let plus_one = matches!(weight, NormWeight::PlusOne(_));
            planes.push((o, x, self.tensor(w), plus_one, eps));
        }
        let p = self.tensor(positions);
        let mut fused = false;
        crate::lower::lower(self.ctx(), |l| {
            let from = l.tuning().norm_rope_from;
            if from == 0 || i64::from(planes[0].0.rows) < from {
                return Ok(());
            }
            let mut xs = Vec::with_capacity(planes.len());
            for &(_, x, w, plus_one, eps) in &planes {
                xs.push(elemwise::rope::Normed {
                    x: l.read(x)?,
                    weight: l.read(w)?,
                    plus_one,
                    eps,
                });
            }
            let positions_v = l.read(p)?;
            let Some(vs) =
                elemwise::rope::normed(l.f(), &xs, positions_v, rotary_dim, head_dim, theta, span)?
            else {
                return Ok(());
            };
            fused = true;
            for (&(o, ..), v) in planes.iter().zip(vs) {
                l.land(o, v)?;
            }
            Ok(())
        })
        .map_err(crate::error::kernel)?;
        Ok(fused)
    }
}

impl Run<'_> {
    /// A modulation plane: with a row→lane map its rows are indexed by the
    /// map's (fire-wide) lane ids, so it is the uncut plane; without one it
    /// rides the rows and is cut to the window like them.
    pub(super) fn per_lane(&self, m: ValueId, lane_of_row: Option<ValueId>) -> Tensor {
        match lane_of_row {
            Some(_) => self.uncut(m),
            None => self.tensor(m),
        }
    }

    fn elemwise(&mut self, op: &Elemwise) -> Result<(), crate::lower::stablehlo::Error> {
        match op {
            // A rotation at its own frequencies (a checkpoint's rope scaling) is
            // served on CUDA.
            Elemwise::Rope { freqs: Some(_), .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
            Elemwise::Sinusoid {
                t,
                dim,
                max_period,
                flip_sin_cos,
                scale,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let t_v = l.read(self.tensor(*t))?;
                let o_y = self.tensor(*y);
                let v = elemwise::act::sinusoid(
                    l.f(),
                    t_v,
                    *dim,
                    *max_period,
                    *flip_sin_cos,
                    *scale,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            Elemwise::RelativeBucketBias {
                embedding,
                max_len,
                num_buckets,
                max_distance,
                bidirectional,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let embedding_v = l.read(self.tensor(*embedding))?;
                let o_y = self.tensor(*y);
                let v = elemwise::act::relative_bucket_bias(
                    l.f(),
                    embedding_v,
                    *max_len,
                    *num_buckets,
                    *max_distance,
                    *bidirectional,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => {
                let x = self.tensor(*x);
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(x)?;
                    let o_o = x;
                    let v = elemwise::act::silu(l.f(), x_v, o_o.landing())?;
                    l.land(o_o, v)
                })
            }
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Gelu { tanh, .. },
                ..
            } => {
                let x = self.tensor(*x);
                if *tanh {
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(x)?;
                        let o_o = x;
                        let v = elemwise::act::gelu_tanh(l.f(), x_v, o_o.landing())?;
                        l.land(o_o, v)
                    })
                } else {
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(x)?;
                        let o_o = x;
                        let v = elemwise::act::gelu_erf(l.f(), x_v, o_o.landing())?;
                        l.land(o_o, v)
                    })
                }
            }
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Tanh,
                ..
            } => {
                let x = self.tensor(*x);
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(x)?;
                    let o_o = x;
                    let v = elemwise::act::tanh(l.f(), x_v, o_o.landing())?;
                    l.land(o_o, v)
                })
            }
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Sqrt,
                ..
            } => {
                let x = self.tensor(*x);
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(x)?;
                    let o_o = x;
                    let v = elemwise::act::sqrt(l.f(), x_v, o_o.landing())?;
                    l.land(o_o, v)
                })
            }
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::{Cmp, Elem};
                let x_v = l.read(self.tensor(*x))?.val;
                let y_v = l.read(self.tensor(*y))?.val;
                let o_z = self.tensor(*z);
                let land = o_z.landing();
                let (rows, width) = (i64::from(land.rows), i64::from(land.width));
                let target_elem = match land.dtype {
                    poem_ir::Dtype::F32 => Elem::F32,
                    poem_ir::Dtype::Bf16 => Elem::Bf16,
                    poem_ir::Dtype::F16 => Elem::F16,
                    poem_ir::Dtype::I32 => Elem::I32,
                    poem_ir::Dtype::U32 => Elem::U32,
                    _ => return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
                };
                let bcast = |f: &mut crate::lower::stablehlo::hlo::Func,
                             v: crate::lower::stablehlo::hlo::Val|
                 -> Result<
                    crate::lower::stablehlo::hlo::Val,
                    crate::lower::stablehlo::Error,
                > {
                    let v = f.convert(v, Elem::F32);
                    let d = f.dims(v).to_vec();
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
                        let rep = width / g;
                        let r = f.reshape(v, &[rows, g, 1])?;
                        let b = f.broadcast(r, &[rows, g, rep], &[0, 1])?;
                        f.reshape(b, &[rows, width]).map_err(Into::into)
                    } else {
                        Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
                    }
                };
                let a = bcast(l.f(), x_v)?;
                let b = bcast(l.f(), y_v)?;
                let res = match binary {
                    poem_ir::BinaryOp::Add => l.f().add(a, b)?,
                    poem_ir::BinaryOp::Sub => l.f().sub(a, b)?,
                    poem_ir::BinaryOp::Mul => l.f().mul(a, b)?,
                    poem_ir::BinaryOp::Div => l.f().div(a, b)?,
                    poem_ir::BinaryOp::Mod => {
                        let q = l.f().div(a, b)?;
                        let fl = l.f().floor(q);
                        let prod = l.f().mul(fl, b)?;
                        l.f().sub(a, prod)?
                    }
                    poem_ir::BinaryOp::Max => l.f().max(a, b)?,
                    poem_ir::BinaryOp::Min => l.f().min(a, b)?,
                    poem_ir::BinaryOp::Pow => l.f().pow(a, b)?,
                    poem_ir::BinaryOp::Gt => {
                        let p = l.f().compare(Cmp::Gt, a, b)?;
                        l.f().convert(p, Elem::F32)
                    }
                    poem_ir::BinaryOp::Ge => {
                        let p = l.f().compare(Cmp::Ge, a, b)?;
                        l.f().convert(p, Elem::F32)
                    }
                    poem_ir::BinaryOp::Eq => {
                        let p = l.f().compare(Cmp::Eq, a, b)?;
                        l.f().convert(p, Elem::F32)
                    }
                    poem_ir::BinaryOp::Ne => {
                        let p = l.f().compare(Cmp::Ne, a, b)?;
                        l.f().convert(p, Elem::F32)
                    }
                    poem_ir::BinaryOp::Lt => {
                        let p = l.f().compare(Cmp::Lt, a, b)?;
                        l.f().convert(p, Elem::F32)
                    }
                    poem_ir::BinaryOp::Le => {
                        let p = l.f().compare(Cmp::Le, a, b)?;
                        l.f().convert(p, Elem::F32)
                    }
                };
                let out = l.f().convert(res, target_elem);
                l.land(o_z, out)
            }),
            Elemwise::Unary { x, op: uop, y } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::Elem;
                let x_op = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let land = o_y.landing();
                let target_elem = match land.dtype {
                    poem_ir::Dtype::F32 => Elem::F32,
                    poem_ir::Dtype::Bf16 => Elem::Bf16,
                    poem_ir::Dtype::F16 => Elem::F16,
                    _ => return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
                };
                let f = l.f();
                let xf = f.convert(x_op.val, Elem::F32);
                let res = match uop {
                    poem_ir::UnaryOp::Exp => f.exp(xf),
                    poem_ir::UnaryOp::Log => f.log(xf),
                    poem_ir::UnaryOp::Recip => {
                        let one = f.like_f(xf, 1.0);
                        f.div(one, xf)?
                    }
                    poem_ir::UnaryOp::Sin => f.sin(xf),
                    poem_ir::UnaryOp::Cos => f.cos(xf),
                    poem_ir::UnaryOp::Sqrt => f.sqrt(xf),
                    poem_ir::UnaryOp::Rsqrt => f.rsqrt(xf),
                    poem_ir::UnaryOp::Tanh => f.tanh(xf),
                    poem_ir::UnaryOp::Erf => f.erf(xf)?,
                    poem_ir::UnaryOp::Floor => f.floor(xf),
                    poem_ir::UnaryOp::Neg => f.neg(xf),
                    poem_ir::UnaryOp::Abs => f.abs(xf),
                    poem_ir::UnaryOp::Sign => f.sign(xf),
                    poem_ir::UnaryOp::Sigmoid => {
                        let neg = f.neg(xf);
                        let e = f.exp(neg);
                        let one = f.like_f(xf, 1.0);
                        let den = f.add(one, e)?;
                        f.div(one, den)?
                    }
                    poem_ir::UnaryOp::Silu => {
                        let neg = f.neg(xf);
                        let e = f.exp(neg);
                        let one = f.like_f(xf, 1.0);
                        let den = f.add(one, e)?;
                        let s = f.div(one, den)?;
                        f.mul(xf, s)?
                    }
                    poem_ir::UnaryOp::Gelu { tanh: true } => {
                        elemwise::act::gelu_tanh(f, x_op, land)?
                    }
                    poem_ir::UnaryOp::Gelu { tanh: false } => {
                        let inv_s2 = f.like_f(xf, core::f64::consts::FRAC_1_SQRT_2);
                        let half = f.like_f(xf, 0.5);
                        let one = f.like_f(xf, 1.0);
                        let sc = f.mul(xf, inv_s2)?;
                        let e = f.erf(sc)?;
                        let p = f.add(one, e)?;
                        let ht = f.mul(half, xf)?;
                        f.mul(ht, p)?
                    }
                };
                let out = f.convert(res, target_elem);
                l.land(o_y, out)
            }),
            Elemwise::Select { cond, a, b, y } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::{Cmp, Elem};
                let c_v = l.read(self.tensor(*cond))?.val;
                let a_v = l.read(self.tensor(*a))?.val;
                let b_v = l.read(self.tensor(*b))?.val;
                let o_y = self.tensor(*y);
                let land = o_y.landing();
                let (rows, width) = (i64::from(land.rows), i64::from(land.width));
                let target_elem = match land.dtype {
                    poem_ir::Dtype::F32 => Elem::F32,
                    poem_ir::Dtype::Bf16 => Elem::Bf16,
                    poem_ir::Dtype::F16 => Elem::F16,
                    _ => return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
                };
                let bcast = |f: &mut crate::lower::stablehlo::hlo::Func,
                             v: crate::lower::stablehlo::hlo::Val|
                 -> Result<
                    crate::lower::stablehlo::hlo::Val,
                    crate::lower::stablehlo::Error,
                > {
                    let v = f.convert(v, Elem::F32);
                    let d = f.dims(v).to_vec();
                    if d == [rows, width] {
                        Ok(v)
                    } else if d == [rows, 1] {
                        let s = f.reshape(v, &[rows])?;
                        f.broadcast(s, &[rows, width], &[0]).map_err(Into::into)
                    } else if d == [rows] {
                        f.broadcast(v, &[rows, width], &[0]).map_err(Into::into)
                    } else if d == [width] {
                        f.broadcast(v, &[rows, width], &[1]).map_err(Into::into)
                    } else if d == [1] || d == [1, 1] {
                        let s = f.reshape(v, &[])?;
                        f.splat(s, &[rows, width]).map_err(Into::into)
                    } else {
                        Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
                    }
                };
                let cf = bcast(l.f(), c_v)?;
                let af = bcast(l.f(), a_v)?;
                let bf = bcast(l.f(), b_v)?;
                let zero = l.f().like_f(cf, 0.0);
                let pred = l.f().compare(Cmp::Ne, cf, zero)?;
                let res = l.f().select(pred, af, bf)?;
                let out = l.f().convert(res, target_elem);
                l.land(o_y, out)
            }),
            Elemwise::Fill {
                like: _,
                width: _,
                value,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::Elem;
                let o_y = self.tensor(*y);
                let land = o_y.landing();
                let target_elem = match land.dtype {
                    poem_ir::Dtype::F32 => Elem::F32,
                    poem_ir::Dtype::Bf16 => Elem::Bf16,
                    poem_ir::Dtype::F16 => Elem::F16,
                    _ => return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
                };
                let v = l.f().const_f(
                    target_elem,
                    f64::from(*value),
                    &[i64::from(land.rows), i64::from(land.width)],
                );
                l.land(o_y, v)
            }),
            Elemwise::Cast { x, y } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::Elem;
                let x_v = l.read(self.tensor(*x))?.val;
                let o_y = self.tensor(*y);
                let target_elem = match o_y.landing().dtype {
                    poem_ir::Dtype::F32 => Elem::F32,
                    poem_ir::Dtype::Bf16 => Elem::Bf16,
                    poem_ir::Dtype::F16 => Elem::F16,
                    poem_ir::Dtype::I32 => Elem::I32,
                    poem_ir::Dtype::U32 => Elem::U32,
                    _ => return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
                };
                let v = l.f().convert(x_v, target_elem);
                l.land(o_y, v)
            }),
            Elemwise::Reduce {
                x,
                op: rop,
                axis,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::{Elem, Fold};
                let x_v = l.read(self.tensor(*x))?.val;
                let o_y = self.tensor(*y);
                let f = l.f();
                let xf = f.convert(x_v, Elem::F32);
                let [rows, width] = *f.dims(xf) else {
                    return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() });
                };
                let fold = match rop {
                    poem_ir::ReduceOp::Sum => Fold::Sum,
                    poem_ir::ReduceOp::Max => Fold::Max,
                    poem_ir::ReduceOp::Min => Fold::Min,
                };
                let res = match axis {
                    poem_ir::ReduceAxis::Row => {
                        let r = f.reduce(xf, &[1], fold)?;
                        f.reshape(r, &[rows, 1])?
                    }
                    poem_ir::ReduceAxis::Head(d) => {
                        let hd = i64::from(*d);
                        let heads = width / hd;
                        let s = f.reshape(xf, &[rows, heads, hd])?;
                        f.reduce(s, &[2], fold)?
                    }
                    poem_ir::ReduceAxis::Stride(s) => {
                        let st = i64::from(*s);
                        let lanes = width / st;
                        let sh = f.reshape(xf, &[rows, lanes, st])?;
                        f.reduce(sh, &[1], fold)?
                    }
                };
                l.land(o_y, res)
            }),
            Elemwise::Iota {
                like: _,
                width: _,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::Elem;
                let o_y = self.tensor(*y);
                let land = o_y.landing();
                let i = l
                    .f()
                    .iota(Elem::I32, &[i64::from(land.rows), i64::from(land.width)], 1);
                let v = l.f().convert(i, Elem::F32);
                l.land(o_y, v)
            }),
            Elemwise::BitUnpack { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
            Elemwise::Peer { x, at, y } => crate::lower::lower(self.ctx(), |l| {
                use crate::lower::stablehlo::hlo::{Elem, GatherDims};
                let x_v = l.read(self.tensor(*x))?.val;
                let at_v = l.read(self.tensor(*at))?.val;
                let o_y = self.tensor(*y);
                let f = l.f();
                let [rows, out_w] = *f.dims(at_v) else {
                    return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() });
                };
                let col_idx = f.convert(at_v, Elem::I32);
                let row_idx = f.iota(Elem::I32, &[rows, out_w], 0);
                let r_exp = f.reshape(row_idx, &[rows, out_w, 1])?;
                let c_exp = f.reshape(col_idx, &[rows, out_w, 1])?;
                let coords = f.concat(&[r_exp, c_exp], 2)?;
                let gathered = f.gather(
                    x_v,
                    coords,
                    &GatherDims {
                        offset_dims: vec![],
                        collapsed_slice_dims: vec![0, 1],
                        start_index_map: vec![0, 1],
                        index_vector_dim: 2,
                        ..GatherDims::default()
                    },
                    &[1, 1],
                )?;
                let target_elem = match o_y.landing().dtype {
                    poem_ir::Dtype::F32 => Elem::F32,
                    poem_ir::Dtype::Bf16 => Elem::Bf16,
                    poem_ir::Dtype::F16 => Elem::F16,
                    _ => return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() }),
                };
                let out = f.convert(gathered, target_elem);
                l.land(o_y, out)
            }),
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form,
                rotary_dim,
                head_dim,
                x_out: _,
            } => {
                let x = self.tensor(*x);
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(x)?;
                    let positions_v = l.read(self.tensor(*positions))?;
                    let o_o = x;
                    let v = elemwise::act::rope_axes(
                        l.f(),
                        x_v,
                        positions_v,
                        *dims,
                        *thetas,
                        match form {
                            RopeForm::Interleaved => elemwise::act::RopeForm::Interleaved,
                            RopeForm::Neox => elemwise::act::RopeForm::Neox,
                            RopeForm::Split => elemwise::act::RopeForm::Split,
                            RopeForm::SplitLadder => elemwise::act::RopeForm::SplitLadder,
                        },
                        *rotary_dim,
                        *head_dim,
                        o_o.landing(),
                    )?;
                    l.land(o_o, v)
                })
            }

            Elemwise::Act {
                scale: Some(s),
                x,
                x_out: _,
                s: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_x = self.tensor(*x);
                let v = elemwise::norm::silu_scaled(l.f(), *s, x_v)?;
                l.land(o_x, v)
            }),
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out: _,
                s: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_x = self.tensor(*x);
                let v = elemwise::norm::mul_scalar(l.f(), *s, x_v)?;
                l.land(o_x, v)
            }),
            Elemwise::Act {
                s: Some(s),
                x,
                x_out: _,
                scale: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let s_v = l.read(self.tensor(*s))?;
                let x_v = l.read(self.tensor(*x))?;
                let o_x = self.tensor(*x);
                let v = elemwise::norm::scale(l.f(), s_v, x_v)?;
                l.land(o_x, v)
            }),
            // The forms no builder makes.
            Elemwise::Act { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }

            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out: _,
                k_out: _,
                turn: poem_ir::Turn::Full { interleaved, .. },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                let o_k = self.tensor(*k);
                let vs = elemwise::rope::full(
                    l.f(),
                    q_v,
                    k_v,
                    positions_v,
                    *head_dim,
                    *theta,
                    *interleaved,
                )?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            }),
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out: _,
                k_out: _,
                turn:
                    poem_ir::Turn::Partial {
                        rotary_dim, span, ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                let o_k = self.tensor(*k);
                let vs = elemwise::rope::partial(
                    l.f(),
                    q_v,
                    k_v,
                    positions_v,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                    *span,
                )?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            }),
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out: _,
                k_out: _,
                turn:
                    poem_ir::Turn::Mrope {
                        sections,
                        form: MropeForm::Interleaved,
                        rotary_dim,
                        ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                let o_k = self.tensor(*k);
                let vs = elemwise::rope_mrope::interleaved(
                    l.f(),
                    q_v,
                    k_v,
                    positions_v,
                    *sections,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                )?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            }),

            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out: _,
                k_out: _,
                turn:
                    poem_ir::Turn::Mrope {
                        sections,
                        form: MropeForm::Split,
                        rotary_dim,
                        ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                let o_k = self.tensor(*k);
                let vs = elemwise::rope_mrope::split(
                    l.f(),
                    q_v,
                    k_v,
                    positions_v,
                    *sections,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                )?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            }),

            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out: _,
                k_out: _,
                turn:
                    poem_ir::Turn::Mrope {
                        sections,
                        form: MropeForm::Blocked,
                        rotary_dim,
                        ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                let o_k = self.tensor(*k);
                let vs = elemwise::rope_mrope::blocked(
                    l.f(),
                    q_v,
                    k_v,
                    positions_v,
                    *sections,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                )?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            }),
            Elemwise::Rope {
                q,
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out: _,
                k: None,
                turn:
                    poem_ir::Turn::Partial {
                        rotary_dim, span, ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                if let Some(v) = elemwise::rope::partial_q(
                    l.f(),
                    q_v,
                    positions_v,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                    *span,
                )? {
                    l.land(o_q, v)?;
                }
                Ok(())
            }),
            Elemwise::Rope {
                q,
                positions,
                head_dim,
                theta,
                q_out: _,
                k: None,
                turn:
                    poem_ir::Turn::Last {
                        rotary_dim,
                        interleaved,
                        inverse,
                        yarn,
                        ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                if let Some(v) = elemwise::rope::partial_last(
                    l.f(),
                    q_v,
                    positions_v,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                    *interleaved,
                    *inverse,
                    yarn.map(|y| elemwise::rope::Yarn {
                        factor: y.factor,
                        beta_fast: y.beta_fast,
                        beta_slow: y.beta_slow,
                        original_max_position: y.original_max_position,
                    }),
                )? {
                    l.land(o_q, v)?;
                }
                Ok(())
            }),
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                q_out: _,
                k_out: _,
                turn:
                    poem_ir::Turn::Yarn {
                        yarn:
                            poem_ir::Yarn {
                                factor,
                                beta_fast,
                                beta_slow,
                                original_max_position,
                                ..
                            },
                        attention_factor,
                        interleaved,
                        ..
                    },
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let q_v = l.read(self.tensor(*q))?;
                let k_v = l.read(self.tensor(*k))?;
                let positions_v = l.read(self.tensor(*positions))?;
                let o_q = self.tensor(*q);
                let o_k = self.tensor(*k);
                let vs = elemwise::rope::yarn(
                    l.f(),
                    q_v,
                    k_v,
                    positions_v,
                    *head_dim,
                    *theta,
                    *factor,
                    *beta_fast,
                    *beta_slow,
                    *attention_factor,
                    *original_max_position,
                    *interleaved,
                )?;
                if let Some(v) = vs[0] {
                    l.land(o_q, v)?;
                }
                if let Some(v) = vs[1] {
                    l.land(o_k, v)?;
                }
                Ok(())
            }),

            // The pairs no builder makes.
            Elemwise::Rope { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
        }
    }

    pub(super) fn rmsnorm_op(
        &mut self,
        m: &poem_ir::RmsnormMatch,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        if let (weight @ (NormWeight::Scale(_) | NormWeight::PlusOne(_)), NormAxis::Head(head_dim)) =
            (m.weight, m.axis)
            && let Some(n) = self.norm_src.get_mut(m.y.0 as usize)
        {
            *n = Some((m.x, weight, m.eps, head_dim));
        }
        match (m.weight, m.axis) {
            (NormWeight::Scale(weight), NormAxis::Row) => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(m.x))?;
                let t = l.tuning();
                let dot = self.dot_out.get(m.x.0 as usize).copied().unwrap_or(false);
                let x_v = norm_landed(l.f(), x_v, dot, t.norm_land_from, t.norm_land_below);
                let weight_v = l.read(self.tensor(weight))?;
                let o_y = self.tensor(m.y);
                let v = elemwise::norm::rmsnorm(l.f(), x_v, weight_v, m.eps)?;
                let v = rows_landed(
                    l.f(),
                    v,
                    o_y.rows,
                    o_y.width,
                    !dot,
                    t.norm_land_from,
                    t.norm_land_below,
                );
                l.land(o_y, v)
            }),
            (NormWeight::Scale(weight), NormAxis::Head(head_dim)) => {
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.tensor(m.x))?;
                    let weight_v = l.read(self.tensor(weight))?;
                    let o_y = self.tensor(m.y);
                    let v =
                        elemwise::norm::rmsnorm_per_head(l.f(), x_v, weight_v, head_dim, m.eps)?;
                    l.land(o_y, v)
                })
            }
            (NormWeight::PlusOne(weight), NormAxis::Row) => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(m.x))?;
                let t = l.tuning();
                let dot = self.dot_out.get(m.x.0 as usize).copied().unwrap_or(false);
                let x_v = norm_landed(l.f(), x_v, dot, t.norm_land_from, t.norm_land_below);
                let weight_v = l.read(self.tensor(weight))?;
                let o_y = self.tensor(m.y);
                let v = elemwise::norm::rmsnorm_plus_one(l.f(), x_v, weight_v, m.eps)?;
                let v = rows_landed(
                    l.f(),
                    v,
                    o_y.rows,
                    o_y.width,
                    !dot,
                    t.norm_land_from,
                    t.norm_land_below,
                );
                l.land(o_y, v)
            }),
            (NormWeight::PlusOne(weight), NormAxis::Head(head_dim)) => {
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.tensor(m.x))?;
                    let weight_v = l.read(self.tensor(weight))?;
                    let o_y = self.tensor(m.y);
                    let v = elemwise::norm::rmsnorm_per_head_plus_one(
                        l.f(),
                        x_v,
                        weight_v,
                        head_dim,
                        m.eps,
                    )?;
                    l.land(o_y, v)
                })
            }
            (NormWeight::None, NormAxis::Head(head_dim)) => crate::lower::lower(self.ctx(), |l| {
                let x_t = self.tensor(m.x);
                let x_v = l.read(x_t)?;
                let o_y = self.tensor(m.y);
                let v = match l.sums(x_t) {
                    Some(s) => {
                        elemwise::norm::rmsnorm_no_scale_from_sums(l.f(), x_v, s, head_dim, m.eps)?
                    }
                    None => elemwise::norm::rmsnorm_no_scale(l.f(), x_v, head_dim, m.eps)?,
                };
                l.land(o_y, v)
            }),
            (NormWeight::PlusOne(weight), NormAxis::Group(group)) => {
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.tensor(m.x))?;
                    let weight_v = l.read(self.tensor(weight))?;
                    let o_y = self.tensor(m.y);
                    let v = elemwise::norm::rmsnorm_grouped_plus_one(
                        l.f(),
                        x_v,
                        weight_v,
                        group,
                        m.eps,
                    )?;
                    l.land(o_y, v)
                })
            }
            _ => Err(crate::lower::stablehlo::Error::Unsupported {
                op: "fused.rmsnorm",
            }),
        }
    }

    pub(super) fn layernorm_op(
        &self,
        m: &poem_ir::LayernormMatch,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        match (m.weight, m.bias) {
            (Some(weight), Some(bias)) => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(m.x))?;
                let weight_v = l.read(self.tensor(weight))?;
                let bias_v = l.read(self.tensor(bias))?;
                let o_y = self.tensor(m.y);
                let v = elemwise::norm::layernorm(l.f(), x_v, weight_v, bias_v, m.eps)?;
                l.land(o_y, v)
            }),
            (None, None) => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(m.x))?;
                let o_y = self.tensor(m.y);
                let v = elemwise::norm::layernorm_no_scale(l.f(), x_v, m.eps, o_y.landing())?;
                l.land(o_y, v)
            }),
            _ => Err(crate::lower::stablehlo::Error::Unsupported {
                op: "elemwise.layernorm",
            }),
        }
    }

    pub(super) fn norm_gate_op(
        &self,
        m: &poem_ir::NormGateMatch,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        if m.res.is_some() != m.gate.is_some() {
            return Err(crate::lower::stablehlo::Error::Unsupported {
                op: "elemwise.norm_gate",
            });
        }
        crate::lower::lower(self.ctx(), |l| {
            let x_v = l.read(self.tensor(m.x))?;
            let scale_v = match m.scale {
                Some(s) => Some(l.read(self.tensor(s))?),
                None => None,
            };
            let res_v = match (m.res, m.gate) {
                (Some(r), Some(g)) => Some((l.read(self.tensor(r))?, l.read(self.tensor(g))?)),
                _ => None,
            };
            let next_v = match m.next {
                Some(n) => Some((l.read(self.tensor(n.weight))?, n.eps, n.plus_one)),
                None => None,
            };
            let o_y = self.tensor(m.y);
            let (v, z) = elemwise::norm::norm_gate(
                l.f(),
                x_v,
                scale_v,
                res_v,
                m.eps,
                m.temperature,
                next_v,
                o_y.landing(),
            )?;
            l.land(o_y, v)?;
            if let (Some(n), Some(z)) = (m.next, z) {
                l.land(self.tensor(n.y), z)?;
            }
            Ok(())
        })
    }

    pub(super) fn rmsnorm_gated_op(
        &self,
        m: &poem_ir::RmsnormGatedMatch,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        let sigmoid = matches!(m.act, poem_ir::GateActivation::Sigmoid);
        let Some(weight) = m.weight else {
            return crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(m.x))?;
                let gate_v = l.read(self.tensor(m.gate))?;
                let o_y = self.tensor(m.y);
                let v = elemwise::norm::rmsnorm_gated_unscaled(
                    l.f(),
                    x_v,
                    gate_v,
                    m.head_dim,
                    m.eps,
                    sigmoid,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            });
        };
        let x_t = self.tensor(m.x);
        if sigmoid
            && x_t.dtype == poem_ir::Dtype::F32
            && m.head_dim > 0
            && x_t.width.is_multiple_of(m.head_dim)
        {
            return crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(x_t)?;
                let gate_v = l.read(self.tensor(m.gate))?;
                let weight_v = l.read(self.tensor(weight))?;
                let o_y = self.tensor(m.y);
                let v = elemwise::norm::rmsnorm_gated_by(
                    l.f(),
                    x_v,
                    gate_v,
                    weight_v,
                    x_t.width / m.head_dim,
                    m.eps,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            });
        }
        crate::lower::lower(self.ctx(), |l| {
            let x_v = l.read(x_t)?;
            let gate_v = l.read(self.tensor(m.gate))?;
            let weight_v = l.read(self.tensor(weight))?;
            let o_y = self.tensor(m.y);
            let v = elemwise::norm::rmsnorm_gated(
                l.f(),
                x_v,
                gate_v,
                weight_v,
                m.head_dim,
                m.eps,
                sigmoid,
                o_y.landing(),
            )?;
            l.land(o_y, v)
        })
    }

    pub(super) fn res_blend_op(
        &self,
        m: &poem_ir::ResBlendMatch,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        let y = self.tensor(m.y);
        let blocks = self.stacked_blocks(&m.blocks, y)?;
        crate::lower::lower(self.ctx(), |l| {
            let blocks_v = blocks
                .iter()
                .map(|t| l.read(*t))
                .collect::<Result<Vec<_>, _>>()?;
            let prefix_v = l.read(self.tensor(m.prefix))?;
            let weight_v = l.read(self.tensor(m.weight))?;
            let proj_v = l.read(self.tensor(m.proj))?;
            let v = elemwise::norm::res_blend(
                l.f(),
                prefix_v,
                &blocks_v,
                weight_v,
                m.eps,
                proj_v,
                y.landing(),
            )?;
            l.land(y, v)
        })
    }
}

impl Run<'_> {
    /// The candidate blocks, each its own handle: the XLA entry reads them
    /// one by one, so they need not be stacked planes.
    fn stacked_blocks(
        &self,
        blocks: &[poem_ir::ValueId],
        y: Tensor,
    ) -> Result<Vec<Tensor>, crate::lower::stablehlo::Error> {
        let _ = y;
        Ok(blocks.iter().map(|b| self.tensor(*b)).collect())
    }
}

/// Rows this wide and more land around a row norm (`kernel.norm.land_from`):
/// narrower ones lost the pass a landing costs (Gemma-4-E2B's 1536-wide pf
/// 0.3%).
const LAND_WIDTH: u32 = 3072;

/// Whether a row norm of `rows` rows `width` wide lands its rows around it.
fn lands(rows: u32, width: u32, from: i64, below: i64) -> bool {
    let rows = i64::from(rows);
    width >= LAND_WIDTH && from > 0 && rows >= from && (below == 0 || rows < below)
}

/// A dense gemm's rows a row norm reads, behind a barrier where [`lands`]:
/// XLA fuses the norm's sum of squares into no dot that produced them.
fn norm_landed(
    f: &mut crate::lower::stablehlo::hlo::Func,
    x: crate::lower::stablehlo::Operand,
    dot: bool,
    from: i64,
    below: i64,
) -> crate::lower::stablehlo::Operand {
    if !dot || !lands(x.rows, x.width, from, below) {
        return x;
    }
    crate::lower::stablehlo::Operand {
        val: f.barrier(x.val),
        ..x
    }
}

/// A row norm's own rows (`when`: it read no gemm's), in bf16 behind a
/// barrier where [`lands`]: XLA fuses the norm into no dot that reads them
/// (Gemma-4-12B cut's 1664-row fire 56.9 -> 56.5 ms).
fn rows_landed(
    f: &mut crate::lower::stablehlo::hlo::Func,
    v: crate::lower::stablehlo::hlo::Val,
    rows: u32,
    width: u32,
    when: bool,
    from: i64,
    below: i64,
) -> crate::lower::stablehlo::hlo::Val {
    if !when || !lands(rows, width, from, below) {
        return v;
    }
    let v = f.convert(v, crate::lower::stablehlo::hlo::Elem::Bf16);
    f.barrier(v)
}
