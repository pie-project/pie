use crate::kernels_slang::{Error, Tensor};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, Operands};
use poem_ir::{NormAxis, NormWeight};

use crate::backend::GpuApi;
use crate::run::Run;

impl<B: GpuApi> DispatchElemwise for Run<'_, B> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        if matches!(op, Elemwise::Peer { .. }) {
            return self.elemwise(op).map_err(crate::error::kernel);
        }
        self.op_in_runs(op, |run| run.elemwise(op))
    }
}

#[allow(clippy::cast_precision_loss)]
fn yarn_ramp_bounds(
    dim: u32,
    theta: f32,
    beta_fast: f32,
    beta_slow: f32,
    original_max_position: u32,
) -> (f32, f32) {
    let ln_theta = theta.ln();
    let corr_dim = |rot: f32| -> f32 {
        dim as f32 * (original_max_position as f32 / (rot * core::f32::consts::TAU)).ln()
            / (2.0 * ln_theta)
    };
    let low_dim = corr_dim(beta_fast).floor().max(0.0);
    let high_dim = corr_dim(beta_slow)
        .ceil()
        .min((dim / 2) as f32 - 1.0)
        .max(low_dim);
    (low_dim, high_dim)
}

impl<B: GpuApi> Run<'_, B> {
    fn try_elemwise_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
    ) -> Result<bool, crate::kernels_slang::Error> {
        let is_vulkan = matches!(
            self.ctx.target(),
            crate::kernels_slang::encode::Target::Spirv
        );
        let packs = crate::plugins::builtin_packs(is_vulkan);
        if !packs.has_primitive(op) {
            return Ok(false);
        }
        let call = poem_ir::BoundCall {
            symbol: op.to_owned(),
            alt: 0,
            ins: ins.into(),
            outs: outs.into(),
            attrs: attrs.into(),
        };
        packs.try_dispatch_primitive(self, &call, 0).map_err(|e| {
            crate::kernels_slang::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_elemwise_rope(
        &mut self,
        q: poem_ir::ValueId,
        k: Option<poem_ir::ValueId>,
        positions: poem_ir::ValueId,
        mode: &'static str,
        head_dim: u32,
        rotary_dim: u32,
        span: u32,
        theta: f32,
        interleaved: bool,
        inverse: bool,
        sections: [u32; 3],
        factor: f32,
        low_dim: f32,
        high_dim: f32,
        attention_factor: f32,
    ) -> Result<bool, crate::kernels_slang::Error> {
        self.try_elemwise_primitive(
            "elemwise.rope",
            vec![Some(q), k, Some(positions)],
            vec![Some(q), k],
            vec![
                poem_ir::BoundAttr::Str(mode.to_owned()),
                poem_ir::BoundAttr::U32(head_dim),
                poem_ir::BoundAttr::U32(rotary_dim),
                poem_ir::BoundAttr::U32(span),
                poem_ir::BoundAttr::F32(theta),
                poem_ir::BoundAttr::Bool(interleaved),
                poem_ir::BoundAttr::Bool(inverse),
                poem_ir::BoundAttr::U32(sections[0]),
                poem_ir::BoundAttr::U32(sections[1]),
                poem_ir::BoundAttr::U32(sections[2]),
                poem_ir::BoundAttr::F32(factor),
                poem_ir::BoundAttr::F32(low_dim),
                poem_ir::BoundAttr::F32(high_dim),
                poem_ir::BoundAttr::F32(attention_factor),
                poem_ir::BoundAttr::Bool(true),
            ],
        )
    }

    fn elemwise(&mut self, op: &Elemwise) -> Result<(), crate::kernels_slang::Error> {
        match op {
            // A rotation at its own frequencies (a checkpoint's rope scaling).
            Elemwise::Rope {
                q,
                k,
                positions,
                head_dim,
                freqs: Some(freqs),
                turn,
                ..
            } => {
                let (span, interleaved, sections) = match turn {
                    poem_ir::Turn::Full { interleaved, .. } => (*head_dim / 2, *interleaved, None),
                    poem_ir::Turn::Partial { span, .. } => (*span, false, None),
                    poem_ir::Turn::Mrope {
                        sections,
                        form: MropeForm::Interleaved,
                        rotary_dim,
                        ..
                    } if k.is_some() => (*rotary_dim / 2, false, Some(*sections)),
                    _ => return Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),
                };
                let (positions_t, pos0, _) = self.rowed(*positions);
                let turned: Vec<poem_ir::ValueId> = std::iter::once(*q).chain(*k).collect();
                for x in turned {
                    let ([x_t], window) = self.windowed([x]);
                    crate::kernels_slang::elemwise::rope::table(
                        self.ctx,
                        x_t,
                        positions_t,
                        window,
                        pos0,
                        *head_dim,
                        span,
                        interleaved,
                        sections,
                        &freqs.inv_freq,
                        freqs.mscale,
                    )?;
                }
                Ok(())
            }
            Elemwise::Unary { x, op: uop, y } => {
                let xt = self.tensor(*x);
                let yt = self.tensor(*y);
                let (name, code) = match uop {
                    poem_ir::UnaryOp::Exp => ("exp", 0u32),
                    poem_ir::UnaryOp::Log => ("log", 1),
                    poem_ir::UnaryOp::Recip => ("recip", 2),
                    poem_ir::UnaryOp::Sin => ("sin", 3),
                    poem_ir::UnaryOp::Cos => ("cos", 4),
                    poem_ir::UnaryOp::Sqrt => ("sqrt", 5),
                    poem_ir::UnaryOp::Rsqrt => ("rsqrt", 6),
                    poem_ir::UnaryOp::Tanh => ("tanh", 7),
                    poem_ir::UnaryOp::Erf => ("erf", 8),
                    poem_ir::UnaryOp::Floor => ("floor", 9),
                    poem_ir::UnaryOp::Neg => ("neg", 10),
                    poem_ir::UnaryOp::Abs => ("abs", 11),
                    poem_ir::UnaryOp::Sign => ("sign", 12),
                    poem_ir::UnaryOp::Sigmoid => ("sigmoid", 13),
                    poem_ir::UnaryOp::Silu => ("silu", 14),
                    poem_ir::UnaryOp::Gelu { tanh: false } => ("gelu", 15),
                    poem_ir::UnaryOp::Gelu { tanh: true } => ("gelu_tanh", 16),
                    // No Slang kernel computes an arctangent yet: refused
                    // by name.
                    poem_ir::UnaryOp::Atan => {
                        return Err(crate::kernels_slang::Error::Unsupported { op: op.name() });
                    }
                };
                if self.try_elemwise_primitive(
                    "elemwise.unary",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Str(name.to_owned()),
                        poem_ir::BoundAttr::U32(1),
                        poem_ir::BoundAttr::Bool(xt.buf == yt.buf),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::pointwise::unary_op(self.ctx, code, xt, yt)
            }
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let xt = self.tensor(*x);
                let yt = self.tensor(*y);
                let zt = self.tensor(*z);
                let is_const_row = |id: poem_ir::ValueId| -> bool {
                    self.values().get(id.0 as usize).is_some_and(|decl| {
                        matches!(decl.def, poem_ir::Def::Weight(_))
                            || matches!(
                                &decl.ty,
                                poem_ir::Ty::Tensor { shape, .. }
                                    if matches!(
                                        shape.as_slice(),
                                        [poem_ir::Dim::Const(_)]
                                            | [poem_ir::Dim::Const(1), poem_ir::Dim::Const(_)]
                                    )
                            )
                    })
                };
                let x_is_w = is_const_row(*x);
                let y_is_w = is_const_row(*y);
                let (xr, xw) = if x_is_w {
                    (1, xt.rows.saturating_mul(xt.width))
                } else {
                    (xt.rows, xt.width)
                };
                let (yr, yw) = if y_is_w {
                    (1, yt.rows.saturating_mul(yt.width))
                } else {
                    (yt.rows, yt.width)
                };
                if matches!(binary, poem_ir::BinaryOp::Mul)
                    && yr == 1
                    && yw == 1
                    && xr == zt.rows
                    && xw == zt.width
                    && xt.dtype == poem_ir::Dtype::Bf16
                    && yt.dtype == poem_ir::Dtype::Bf16
                    && zt.dtype == poem_ir::Dtype::Bf16
                {
                    self.copy_into(xt, zt)?;
                    return crate::kernels_slang::elemwise::pointwise::scale(self.ctx, yt, zt);
                }
                let (name, code) = match binary {
                    poem_ir::BinaryOp::Add => ("add", 0u32),
                    poem_ir::BinaryOp::Sub => ("sub", 1),
                    poem_ir::BinaryOp::Mul => ("mul", 2),
                    poem_ir::BinaryOp::Div => ("div", 3),
                    poem_ir::BinaryOp::Mod => ("mod", 4),
                    poem_ir::BinaryOp::Max => ("max", 5),
                    poem_ir::BinaryOp::Min => ("min", 6),
                    poem_ir::BinaryOp::Pow => ("pow", 7),
                    poem_ir::BinaryOp::Gt => ("gt", 8),
                    poem_ir::BinaryOp::Ge => ("ge", 9),
                    poem_ir::BinaryOp::Eq => ("eq", 10),
                    poem_ir::BinaryOp::Ne => ("ne", 11),
                    poem_ir::BinaryOp::Lt => ("lt", 12),
                    poem_ir::BinaryOp::Le => ("le", 13),
                };
                let same = xt == yt && xr == yr && xw == yw && x_is_w == y_is_w;
                if self.try_elemwise_primitive(
                    "elemwise.binary",
                    vec![Some(*x), Some(*y)],
                    vec![Some(*z)],
                    vec![
                        poem_ir::BoundAttr::Str(name.to_owned()),
                        poem_ir::BoundAttr::Bool(same),
                        poem_ir::BoundAttr::Bool(x_is_w),
                        poem_ir::BoundAttr::Bool(y_is_w),
                        poem_ir::BoundAttr::U32(xr),
                        poem_ir::BoundAttr::U32(xw),
                        poem_ir::BoundAttr::U32(yr),
                        poem_ir::BoundAttr::U32(yw),
                    ],
                )? {
                    return Ok(());
                }
                let same_shape_dtype = xt.dtype == zt.dtype
                    && yt.dtype == zt.dtype
                    && xr == zt.rows
                    && xw == zt.width
                    && yr == zt.rows
                    && yw == zt.width;
                if same_shape_dtype
                    && let Some(bop) = match binary {
                        poem_ir::BinaryOp::Add => {
                            Some(crate::kernels_slang::elemwise::pointwise::BinaryOp::Add)
                        }
                        poem_ir::BinaryOp::Mul => {
                            Some(crate::kernels_slang::elemwise::pointwise::BinaryOp::Mul)
                        }
                        poem_ir::BinaryOp::Div => {
                            Some(crate::kernels_slang::elemwise::pointwise::BinaryOp::Div)
                        }
                        poem_ir::BinaryOp::Mod => {
                            Some(crate::kernels_slang::elemwise::pointwise::BinaryOp::Mod)
                        }
                        _ => None,
                    }
                {
                    return crate::kernels_slang::elemwise::pointwise::binary(
                        self.ctx, bop, xt, yt, zt,
                    );
                }
                crate::kernels_slang::elemwise::pointwise::binary_broadcast(
                    self.ctx, code, xt, xr, xw, x_is_w, yt, yr, yw, y_is_w, zt,
                )
            }
            Elemwise::Cast { x, y } => {
                let (src, dst) = (self.tensor(*x), self.tensor(*y));
                // A same-element cast the planner seated over its input is already
                // done (see `copy_into`).
                if src.dtype == dst.dtype && self.handles().same_place(src.buf, dst.buf) {
                    return Ok(());
                }
                // The bf16 side of an f32 and bf16 cast as it binds by halves:
                // a window that starts mid-word (a one-wide value past an odd
                // row) from the word below, which the manifest's kernels,
                // bound by whole words, do not take.
                let halves = match (src.dtype, dst.dtype) {
                    (poem_ir::Dtype::F32, poem_ir::Dtype::Bf16) => Some(self.halves(*y, dst)),
                    (poem_ir::Dtype::Bf16, poem_ir::Dtype::F32) => Some(self.halves(*x, src)),
                    _ => None,
                };
                let ctx = self.ctx;
                let fires_halves = |run: &Self, (side, lead): (Tensor, u32)| {
                    if src.dtype == poem_ir::Dtype::F32 {
                        crate::kernels_slang::elemwise::pointwise::cast_f32_to_bf16(
                            run.ctx, src, side, lead,
                        )
                    } else {
                        crate::kernels_slang::elemwise::pointwise::cast_bf16_to_f32(
                            run.ctx, side, dst, lead,
                        )
                    }
                };
                // The load names either way: a fire's window picks one.
                if let (Some(names), Some(halved)) = (ctx.naming(), halves) {
                    names.fork();
                    let named = self.try_elemwise_primitive(
                        "elemwise.cast",
                        vec![Some(*x)],
                        vec![Some(*y)],
                        vec![poem_ir::BoundAttr::Bool(true)],
                    );
                    names.or();
                    let halved = fires_halves(self, halved);
                    names.join();
                    named?;
                    return halved;
                }
                if let Some(halved @ (_, 1)) = halves {
                    return fires_halves(self, halved);
                }
                if self.try_elemwise_primitive(
                    "elemwise.cast",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(true)],
                )? {
                    return Ok(());
                }
                if let Some(halved) = halves {
                    return fires_halves(self, halved);
                }
                match (src.dtype, dst.dtype) {
                    (a, b) if a == b => self.copy_into(src, dst),
                    (poem_ir::Dtype::I32, poem_ir::Dtype::F32) => {
                        crate::kernels_slang::elemwise::pointwise::cast_i32_to_f32(
                            self.ctx, src, dst,
                        )
                    }
                    (poem_ir::Dtype::F32, poem_ir::Dtype::I32) => {
                        crate::kernels_slang::elemwise::pointwise::cast_f32_to_i32(
                            self.ctx, src, dst,
                        )
                    }
                    _ => Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),
                }
            }
            Elemwise::Select { cond, a, b, y } => {
                let ct = self.tensor(*cond);
                let at = self.tensor(*a);
                let bt = self.tensor(*b);
                let yt = self.tensor(*y);
                let a_eq_c = at == ct;
                let b_eq_c = bt == ct;
                let b_eq_a = !b_eq_c && bt == at;
                if self.try_elemwise_primitive(
                    "elemwise.select",
                    vec![Some(*cond), Some(*a), Some(*b)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Bool(a_eq_c),
                        poem_ir::BoundAttr::Bool(b_eq_c),
                        poem_ir::BoundAttr::Bool(b_eq_a),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::pointwise::select_broadcast(
                    self.ctx, ct, at, bt, yt,
                )
            }
            Elemwise::Reduce {
                x,
                op: rop,
                axis,
                y,
            } => {
                let (op_code, op_name) = match rop {
                    poem_ir::ReduceOp::Sum => (0u32, "sum"),
                    poem_ir::ReduceOp::Max => (1, "max"),
                    poem_ir::ReduceOp::Min => (2, "min"),
                };
                let (axis_kind, axis_param) = match axis {
                    poem_ir::ReduceAxis::Row => (0u32, 0u32),
                    poem_ir::ReduceAxis::Head(d) => (1, *d),
                    poem_ir::ReduceAxis::Stride(s) => (2, *s),
                };
                if self.try_elemwise_primitive(
                    "elemwise.reduce",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Str(op_name.to_owned()),
                        poem_ir::BoundAttr::U32(axis_kind),
                        poem_ir::BoundAttr::U32(axis_param),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::pointwise::reduce_axis(
                    self.ctx,
                    op_code,
                    axis_kind,
                    axis_param,
                    self.tensor(*x),
                    self.tensor(*y),
                )
            }
            Elemwise::Fill {
                like,
                width,
                value,
                y,
            } => {
                if self.try_elemwise_primitive(
                    "elemwise.fill",
                    vec![Some(*like)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*width),
                        poem_ir::BoundAttr::F32(*value),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::pointwise::fill(self.ctx, *value, self.tensor(*y))
            }
            Elemwise::Iota { like, width, y } => {
                if self.try_elemwise_primitive(
                    "elemwise.iota",
                    vec![Some(*like)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::U32(*width)],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::pointwise::iota(self.ctx, self.tensor(*y))
            }
            Elemwise::Peer { x, at, y } => {
                if self.try_elemwise_primitive(
                    "elemwise.peer",
                    vec![Some(*x), Some(*at)],
                    vec![Some(*y)],
                    vec![],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::pointwise::peer_gather(
                    self.ctx,
                    self.tensor(*x),
                    self.tensor(*at),
                    self.tensor(*y),
                )
            }
            Elemwise::BitUnpack { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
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
                let ([x_t], window) = self.windowed([*x]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                if window.row0 == 0 && pos0 == 0 {
                    let form_u32 = match form {
                        poem_ir::RopeForm::Interleaved => 0u32,
                        poem_ir::RopeForm::Neox => 1,
                        poem_ir::RopeForm::Split => 2,
                        poem_ir::RopeForm::SplitLadder => 3,
                        poem_ir::RopeForm::InterleavedTiled => {
                            return Err(crate::kernels_slang::Error::Unsupported {
                                op: "elemwise.rope_axes",
                            });
                        }
                    };
                    if self.try_elemwise_primitive(
                        "elemwise.rope_axes",
                        vec![Some(*x), Some(*positions)],
                        vec![Some(*x)],
                        vec![
                            poem_ir::BoundAttr::U32(dims[0]),
                            poem_ir::BoundAttr::U32(dims[1]),
                            poem_ir::BoundAttr::U32(dims[2]),
                            poem_ir::BoundAttr::U32(dims[3]),
                            poem_ir::BoundAttr::F32(thetas[0]),
                            poem_ir::BoundAttr::F32(thetas[1]),
                            poem_ir::BoundAttr::F32(thetas[2]),
                            poem_ir::BoundAttr::F32(thetas[3]),
                            poem_ir::BoundAttr::U32(form_u32),
                            poem_ir::BoundAttr::U32(*rotary_dim),
                            poem_ir::BoundAttr::U32(*head_dim),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                crate::kernels_slang::elemwise::rope::axes(
                    self.ctx,
                    x_t,
                    positions_t,
                    window,
                    pos0,
                    *dims,
                    *thetas,
                    match form {
                        poem_ir::RopeForm::Interleaved => {
                            crate::kernels_slang::elemwise::rope::RopeForm::Interleaved
                        }
                        poem_ir::RopeForm::Neox => {
                            crate::kernels_slang::elemwise::rope::RopeForm::Neox
                        }
                        poem_ir::RopeForm::Split => {
                            crate::kernels_slang::elemwise::rope::RopeForm::Split
                        }
                        poem_ir::RopeForm::SplitLadder => {
                            crate::kernels_slang::elemwise::rope::RopeForm::SplitLadder
                        }
                        poem_ir::RopeForm::InterleavedTiled => {
                            return Err(crate::kernels_slang::Error::Unsupported {
                                op: "elemwise.rope_axes",
                            });
                        }
                    },
                    *rotary_dim,
                    *head_dim,
                )
            }
            Elemwise::RelativeBucketBias {
                embedding,
                max_len,
                num_buckets,
                max_distance,
                bidirectional,
                y,
            } => crate::kernels_slang::elemwise::posenc::relative_bucket_bias(
                self.ctx,
                self.tensor(*embedding),
                *max_len,
                *num_buckets,
                *max_distance,
                *bidirectional,
                self.tensor(*y),
            ),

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
            } => {
                let ([q_t, k_t], window) = self.windowed([*q, *k]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                if window.row0 == 0
                    && pos0 == 0
                    && self.try_elemwise_rope(
                        *q,
                        Some(*k),
                        *positions,
                        "full",
                        *head_dim,
                        *head_dim,
                        *head_dim / 2,
                        *theta,
                        *interleaved,
                        false,
                        [0, 0, 0],
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                    )?
                {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::rope::full(
                    self.ctx,
                    q_t,
                    k_t,
                    positions_t,
                    window,
                    pos0,
                    *head_dim,
                    *theta,
                    *interleaved,
                )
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
                turn:
                    poem_ir::Turn::Partial {
                        rotary_dim, span, ..
                    },
                ..
            } => {
                let ([q_t, k_t], window) = self.windowed([*q, *k]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                if window.row0 == 0
                    && pos0 == 0
                    && self.try_elemwise_rope(
                        *q,
                        Some(*k),
                        *positions,
                        "partial",
                        *head_dim,
                        *rotary_dim,
                        *span,
                        *theta,
                        false,
                        false,
                        [0, 0, 0],
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                    )?
                {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::rope::partial(
                    self.ctx,
                    q_t,
                    k_t,
                    positions_t,
                    window,
                    pos0,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                    *span,
                )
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
                turn:
                    poem_ir::Turn::Mrope {
                        sections,
                        form,
                        rotary_dim,
                        ..
                    },
                ..
            } => {
                use crate::kernels_slang::elemwise::rope;
                let f = match form {
                    MropeForm::Interleaved => rope::mrope_interleaved,
                    MropeForm::Blocked => rope::mrope_blocked,
                    MropeForm::Split => rope::mrope_split,
                    MropeForm::Sections => rope::mrope_sections,
                };
                let mode = match form {
                    MropeForm::Interleaved => "mrope_interleaved",
                    MropeForm::Blocked => "mrope_blocked",
                    MropeForm::Split => "mrope_split",
                    MropeForm::Sections => "mrope_sections",
                };
                let ([q_t, k_t], window) = self.windowed([*q, *k]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                if window.row0 == 0
                    && pos0 == 0
                    && self.try_elemwise_rope(
                        *q,
                        Some(*k),
                        *positions,
                        mode,
                        *head_dim,
                        *rotary_dim,
                        *rotary_dim / 2,
                        *theta,
                        false,
                        false,
                        *sections,
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                    )?
                {
                    return Ok(());
                }
                f(
                    self.ctx,
                    q_t,
                    k_t,
                    positions_t,
                    window,
                    pos0,
                    *sections,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                )
            }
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
            } => {
                let ([q_t], window) = self.windowed([*q]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                if window.row0 == 0
                    && pos0 == 0
                    && self.try_elemwise_rope(
                        *q,
                        None,
                        *positions,
                        "partial",
                        *head_dim,
                        *rotary_dim,
                        *span,
                        *theta,
                        false,
                        false,
                        [0, 0, 0],
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                    )?
                {
                    return Ok(());
                }
                crate::kernels_slang::elemwise::rope::partial_q(
                    self.ctx,
                    q_t,
                    positions_t,
                    window,
                    pos0,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                    *span,
                )
            }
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
            } => {
                let ([q_t], window) = self.windowed([*q]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                let ramp_ok = yarn.is_none_or(|y| y.original_max_position > 0);
                if window.row0 == 0 && pos0 == 0 && ramp_ok {
                    let (factor, low_dim, high_dim) = match yarn {
                        Some(y) => {
                            let (lo, hi) = yarn_ramp_bounds(
                                *rotary_dim,
                                *theta,
                                y.beta_fast,
                                y.beta_slow,
                                y.original_max_position,
                            );
                            (y.factor, lo, hi)
                        }
                        None => (1.0, 0.0, 0.0),
                    };
                    if self.try_elemwise_rope(
                        *q,
                        None,
                        *positions,
                        "last",
                        *head_dim,
                        *rotary_dim,
                        *rotary_dim / 2,
                        *theta,
                        *interleaved,
                        *inverse,
                        [0, 0, 0],
                        factor,
                        low_dim,
                        high_dim,
                        1.0,
                    )? {
                        return Ok(());
                    }
                }
                crate::kernels_slang::elemwise::rope::partial_last(
                    self.ctx,
                    q_t,
                    positions_t,
                    window,
                    pos0,
                    *rotary_dim,
                    *head_dim,
                    *theta,
                    *interleaved,
                    *inverse,
                    yarn.map(|y| crate::kernels_slang::elemwise::rope::Yarn {
                        factor: y.factor,
                        beta_fast: y.beta_fast,
                        beta_slow: y.beta_slow,
                        original_max_position: y.original_max_position,
                    }),
                )
            }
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
            } => {
                let ([q_t, k_t], window) = self.windowed([*q, *k]);
                let (positions_t, pos0, _) = self.rowed(*positions);
                if window.row0 == 0 && pos0 == 0 && *original_max_position > 0 && *head_dim > 0 {
                    let (low_dim, high_dim) = yarn_ramp_bounds(
                        *head_dim,
                        *theta,
                        *beta_fast,
                        *beta_slow,
                        *original_max_position,
                    );
                    if self.try_elemwise_rope(
                        *q,
                        Some(*k),
                        *positions,
                        "yarn",
                        *head_dim,
                        *head_dim,
                        *head_dim / 2,
                        *theta,
                        *interleaved,
                        false,
                        [0, 0, 0],
                        *factor,
                        low_dim,
                        high_dim,
                        *attention_factor,
                    )? {
                        return Ok(());
                    }
                }
                crate::kernels_slang::elemwise::rope::yarn(
                    self.ctx,
                    q_t,
                    k_t,
                    positions_t,
                    window,
                    pos0,
                    *head_dim,
                    *theta,
                    *factor,
                    *beta_fast,
                    *beta_slow,
                    *attention_factor,
                    *original_max_position,
                    *interleaved,
                )
            }

            // The pairs no builder makes.
            Elemwise::Rope { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
        }
    }

    pub(super) fn rmsnorm_op(
        &self,
        m: &poem_ir::RmsnormMatch,
    ) -> Result<(), crate::kernels_slang::Error> {
        let ([x, y], window) = self.windowed([m.x, m.y]);
        match (m.weight, m.axis) {
            (NormWeight::Scale(weight), NormAxis::Row) => {
                crate::kernels_slang::elemwise::norm::rmsnorm(
                    self.ctx,
                    x,
                    self.tensor(weight),
                    m.eps,
                    y,
                    window,
                )
            }
            (NormWeight::Scale(weight), NormAxis::Head(head_dim)) => {
                crate::kernels_slang::elemwise::norm::rmsnorm_per_head(
                    self.ctx,
                    x,
                    self.tensor(weight),
                    head_dim,
                    m.eps,
                    y,
                    window,
                )
            }
            (NormWeight::PlusOne(weight), NormAxis::Row) => {
                crate::kernels_slang::elemwise::norm::rmsnorm_plus_one(
                    self.ctx,
                    x,
                    self.tensor(weight),
                    m.eps,
                    y,
                    window,
                )
            }
            (NormWeight::PlusOne(weight), NormAxis::Head(head_dim)) => {
                crate::kernels_slang::elemwise::norm::rmsnorm_per_head_plus_one(
                    self.ctx,
                    x,
                    self.tensor(weight),
                    head_dim,
                    m.eps,
                    y,
                    window,
                )
            }
            (NormWeight::None, NormAxis::Head(head_dim)) => {
                crate::kernels_slang::elemwise::norm::rmsnorm_no_scale(
                    self.ctx, x, head_dim, m.eps, y, window,
                )
            }
            (NormWeight::PlusOne(weight), NormAxis::Group(group)) => {
                crate::kernels_slang::elemwise::norm::rmsnorm_grouped_plus_one(
                    self.ctx,
                    x,
                    self.tensor(weight),
                    group,
                    m.eps,
                    y,
                    window,
                )
            }
            _ => Err(crate::kernels_slang::Error::Unsupported {
                op: "fused.rmsnorm",
            }),
        }
    }

    pub(super) fn layernorm_op(
        &self,
        m: &poem_ir::LayernormMatch,
    ) -> Result<(), crate::kernels_slang::Error> {
        let ([x, y], window) = self.windowed([m.x, m.y]);
        match (m.weight, m.bias) {
            (Some(weight), Some(bias)) => crate::kernels_slang::elemwise::norm::layernorm(
                self.ctx,
                x,
                self.tensor(weight),
                self.tensor(bias),
                m.eps,
                y,
                window,
            ),
            (None, None) => crate::kernels_slang::elemwise::norm::layernorm_no_scale(
                self.ctx, x, m.eps, y, window,
            ),
            _ => Err(crate::kernels_slang::Error::Unsupported {
                op: "elemwise.layernorm",
            }),
        }
    }

    pub(super) fn rmsnorm_gated_op(
        &self,
        m: &poem_ir::RmsnormGatedMatch,
    ) -> Result<(), crate::kernels_slang::Error> {
        let Some(weight) = m.weight else {
            return Err(crate::kernels_slang::Error::Unsupported {
                op: "elemwise.rmsnorm_gated",
            });
        };
        let x = self.attended(m.x);
        if matches!(m.act, poem_ir::GateActivation::Sigmoid)
            && x.dtype == poem_ir::Dtype::F32
            && m.head_dim > 0
            && x.width.is_multiple_of(m.head_dim)
        {
            return crate::kernels_slang::elemwise::norm::rmsnorm_gated_by(
                self.ctx,
                x,
                self.attended(m.gate),
                self.tensor(weight),
                x.width / m.head_dim,
                m.eps,
                self.attended(m.y),
                self.row_span(),
            );
        }
        crate::kernels_slang::elemwise::norm::rmsnorm_gated(
            self.ctx,
            x,
            self.attended(m.gate),
            self.tensor(weight),
            m.head_dim,
            m.eps,
            matches!(m.act, poem_ir::GateActivation::Sigmoid),
            self.attended(m.y),
            self.row_span(),
        )
    }

    pub(super) fn res_blend_op(
        &self,
        m: &poem_ir::ResBlendMatch,
    ) -> Result<(), crate::kernels_slang::Error> {
        let (y, prefix) = (self.tensor(m.y), self.tensor(m.prefix));
        let (weight, proj) = (self.tensor(m.weight), self.tensor(m.proj));
        let blocks: Vec<Tensor> = m.blocks.iter().map(|b| self.tensor(*b)).collect();
        let stacked = |blocks: &[Tensor]| {
            crate::kernels_slang::elemwise::norm::res_blend(
                self.ctx, prefix, blocks, weight, m.eps, proj, y,
            )
        };
        let scattered = || {
            let width = y.width + crate::kernels_slang::elemwise::blend::HEAD;
            let run = self
                .blend_run(y.rows, width)
                .ok_or_else(|| Error::Backend {
                    op: "elemwise.res_blend",
                    detail: format!(
                        "the load reserved no room for a blend of {} rows of {}",
                        y.rows, y.width
                    ),
                })?;
            let mut cands = blocks.clone();
            cands.push(prefix);
            crate::kernels_slang::elemwise::blend::scattered(
                self.ctx, &cands, weight, m.eps, proj, run, y,
            )
        };
        if blocks.len() < 2 {
            return stacked(&blocks);
        }
        // Where the blocks lie is each rung's own: a naming sink is told both.
        if let Some(names) = self.ctx.naming() {
            names.fork();
            stacked(&blocks)?;
            names.or();
            scattered()?;
            names.join();
            return Ok(());
        }
        match self.stacked_blocks(&blocks, y)? {
            Some(blocks) => stacked(&blocks),
            None => scattered(),
        }
    }
}

impl<B: GpuApi> Run<'_, B> {
    /// `blocks` as one stack of planes `y`'s size from the first's row 0;
    /// `None` where they do not lie so.
    fn stacked_blocks(&self, blocks: &[Tensor], y: Tensor) -> Result<Option<Vec<Tensor>>, Error> {
        const OP: &str = "elemwise.res_blend";
        let at = |block: &Tensor| {
            self.address(block.buf).ok_or(Error::Backend {
                op: OP,
                detail: "a candidate block has no minted handle".to_string(),
            })
        };
        let plane = u64::from(y.rows) * u64::from(y.width) * y.dtype.bytes_ceil();
        let mut want = at(&blocks[0])?;
        for block in blocks {
            if at(block)? != want {
                return Ok(None);
            }
            want.1 += plane;
        }
        let stack = (self.handles())
            .cut(blocks[0].buf, 0, plane * blocks.len() as u64)
            .map_err(|fault| Error::Backend {
                op: OP,
                detail: fault.to_string(),
            })?;
        let mut out = blocks.to_vec();
        out[0] = Tensor::new(stack, y.rows, y.width, y.dtype);
        Ok(Some(out))
    }
}
