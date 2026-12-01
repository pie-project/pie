use crate::kernels_metal::{Tensor, elemwise};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, Operands, RopeForm, ValueId};
use poem_ir::{NormAxis, NormWeight};

use crate::run::Run;

impl DispatchElemwise for Run<'_> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        self.elemwise(op).map_err(crate::error::kernel)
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

impl Run<'_> {
    fn try_elemwise_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<ValueId>>,
        outs: Vec<Option<ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
    ) -> Result<bool, crate::kernels_metal::Error> {
        let packs = crate::plugins::builtin_packs();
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
        packs
            .try_dispatch_primitive(self, &call, 0)
            .map_err(|e| crate::kernels_metal::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_elemwise_rope(
        &mut self,
        q: ValueId,
        k: Option<ValueId>,
        positions: ValueId,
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
    ) -> Result<bool, crate::kernels_metal::Error> {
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

    pub(super) fn residual_add_rmsnorm(
        &mut self,
        x: ValueId,
        y: ValueId,
        weight: ValueId,
        plus_one: bool,
        eps: f32,
        out: ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        // The normed rows' projections on the register tile read
        // their input table as this norm lays it.
        if let Some((table, counters)) = self.producer_table(out)? {
            return elemwise::norm::residual_add_rmsnorm_table(
                self.ctx(),
                self.tensor(x)?,
                self.tensor(y)?,
                self.tensor(weight)?,
                plus_one,
                eps,
                self.tensor(out)?,
                table,
                counters,
            );
        }
        elemwise::norm::residual_add_rmsnorm(
            self.ctx(),
            self.tensor(x)?,
            self.tensor(y)?,
            self.tensor(weight)?,
            plus_one,
            eps,
            self.tensor(out)?,
        )
    }

    fn elemwise(&mut self, op: &Elemwise) -> Result<(), crate::kernels_metal::Error> {
        match op {
            // A rotation at its own frequencies (a checkpoint's rope scaling) is
            // served on CUDA.
            Elemwise::Rope { freqs: Some(_), .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
            Elemwise::Unary { x, op: uop, y } => {
                let op_name = match uop {
                    poem_ir::UnaryOp::Silu => Some("silu"),
                    poem_ir::UnaryOp::Gelu { tanh: true } => Some("gelu_tanh"),
                    poem_ir::UnaryOp::Gelu { tanh: false } => Some("gelu"),
                    poem_ir::UnaryOp::Tanh => Some("tanh"),
                    poem_ir::UnaryOp::Sqrt => Some("sqrt"),
                    poem_ir::UnaryOp::Abs => Some("abs"),
                    _ => None,
                };
                if let Some(name) = op_name
                    && self.try_elemwise_primitive(
                        "elemwise.unary",
                        vec![Some(*x)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Str(name.to_owned()),
                            poem_ir::BoundAttr::U32(1),
                        ],
                    )?
                {
                    return Ok(());
                }
                let xt = self.tensor(*x)?;
                let yt = self.tensor(*y)?;
                match uop {
                    poem_ir::UnaryOp::Silu => elemwise::pointwise::silu(self.ctx(), xt, yt),
                    poem_ir::UnaryOp::Gelu { tanh: true } => {
                        elemwise::pointwise::gelu_tanh(self.ctx(), xt, yt)
                    }
                    poem_ir::UnaryOp::Gelu { tanh: false } => {
                        elemwise::pointwise::gelu(self.ctx(), xt, yt)
                    }
                    poem_ir::UnaryOp::Tanh => elemwise::pointwise::tanh(self.ctx(), xt, yt),
                    poem_ir::UnaryOp::Sqrt => elemwise::pointwise::sqrt(self.ctx(), xt, yt),
                    poem_ir::UnaryOp::Abs => elemwise::pointwise::abs(self.ctx(), xt, yt),
                    _ => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
                }
            }
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let op_name = match binary {
                    poem_ir::BinaryOp::Add => Some("add"),
                    poem_ir::BinaryOp::Mul => Some("mul"),
                    poem_ir::BinaryOp::Div => Some("div"),
                    poem_ir::BinaryOp::Mod => Some("mod"),
                    _ => None,
                };
                if let Some(name) = op_name
                    && self.try_elemwise_primitive(
                        "elemwise.binary",
                        vec![Some(*x), Some(*y)],
                        vec![Some(*z)],
                        vec![poem_ir::BoundAttr::Str(name.to_owned())],
                    )?
                {
                    return Ok(());
                }
                let xt = self.tensor(*x)?;
                let yt = self.tensor(*y)?;
                let zt = self.tensor(*z)?;
                let same_shape_dtype = xt.dtype == zt.dtype
                    && yt.dtype == zt.dtype
                    && xt.rows == zt.rows
                    && xt.width == zt.width
                    && yt.rows == zt.rows
                    && yt.width == zt.width;
                if matches!(binary, poem_ir::BinaryOp::Mul) && !same_shape_dtype {
                    if yt.rows == 1
                        && yt.width == 1
                        && xt.rows == zt.rows
                        && xt.width == zt.width
                        && xt.dtype == yt.dtype
                        && xt.dtype == zt.dtype
                    {
                        return elemwise::pointwise::scale_out(self.ctx(), yt, xt, zt);
                    }
                    if yt.width == 1
                        && (yt.rows == 1 || yt.rows == zt.rows)
                        && yt.dtype == poem_ir::Dtype::F32
                        && zt.dtype == poem_ir::Dtype::F32
                        && xt.rows == zt.rows
                        && xt.width == zt.width
                    {
                        return elemwise::pointwise::mul_scalar_row(self.ctx(), xt, yt, zt);
                    }
                    return Err(crate::kernels_metal::Error::Unsupported { op: op.name() });
                }
                let f = match binary {
                    poem_ir::BinaryOp::Add => elemwise::pointwise::add,
                    poem_ir::BinaryOp::Mul => elemwise::pointwise::mul,
                    poem_ir::BinaryOp::Div => elemwise::pointwise::div,
                    poem_ir::BinaryOp::Mod => elemwise::pointwise::modulo,
                    _ => return Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
                };
                f(self.ctx(), xt, yt, zt)
            }
            Elemwise::Cast { x, y } => {
                if self.try_elemwise_primitive(
                    "elemwise.cast",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::Bool(true)],
                )? {
                    return Ok(());
                }
                let src = self.tensor(*x)?;
                let dst = self.tensor(*y)?;
                if src.dtype == dst.dtype {
                    crate::kernels_metal::gather::concat_cols(self.ctx(), &[src], dst)
                } else if src.dtype == poem_ir::Dtype::F32 && dst.dtype == poem_ir::Dtype::Bf16 {
                    elemwise::pointwise::cast_f32_to_bf16(self.ctx(), src, dst)
                } else if src.dtype == poem_ir::Dtype::Bf16 && dst.dtype == poem_ir::Dtype::F32 {
                    elemwise::pointwise::cast_bf16_to_f32(self.ctx(), src, dst)
                } else {
                    Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
                }
            }
            Elemwise::Fill { value, y, .. } => {
                elemwise::pointwise::fill(self.ctx(), *value, self.tensor(*y)?)
            }
            Elemwise::Select { .. }
            | Elemwise::Reduce { .. }
            | Elemwise::Iota { .. }
            | Elemwise::Peer { .. }
            | Elemwise::BitUnpack { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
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
                let form_u32 = match form {
                    RopeForm::Interleaved => 0u32,
                    RopeForm::Neox => 1,
                    RopeForm::Split => 2,
                    RopeForm::SplitLadder => 3,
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
                elemwise::rope_axes::rope_axes(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*positions)?,
                    *dims,
                    *thetas,
                    match form {
                        RopeForm::Interleaved => elemwise::rope_axes::RopeForm::Interleaved,
                        RopeForm::Neox => elemwise::rope_axes::RopeForm::Neox,
                        RopeForm::Split => elemwise::rope_axes::RopeForm::Split,
                        RopeForm::SplitLadder => elemwise::rope_axes::RopeForm::SplitLadder,
                    },
                    *rotary_dim,
                    *head_dim,
                    self.tensor(*x)?,
                )
            }
            Elemwise::RelativeBucketBias {
                embedding,
                max_len,
                num_buckets,
                max_distance,
                bidirectional,
                y,
            } => elemwise::pointwise::relative_bucket_bias(
                self.ctx(),
                self.tensor(*embedding)?,
                *max_len,
                *num_buckets,
                *max_distance,
                *bidirectional,
                self.tensor(*y)?,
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
                if self.try_elemwise_rope(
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
                )? {
                    return Ok(());
                }
                elemwise::rope::full(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*positions)?,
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
                if self.try_elemwise_rope(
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
                )? {
                    return Ok(());
                }
                elemwise::rope::partial(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*positions)?,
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
                        form: MropeForm::Interleaved,
                        rotary_dim,
                        ..
                    },
                ..
            } => {
                if self.try_elemwise_rope(
                    *q,
                    Some(*k),
                    *positions,
                    "mrope_interleaved",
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
                )? {
                    return Ok(());
                }
                elemwise::rope_mrope::interleaved(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*positions)?,
                    *sections,
                    *rotary_dim,
                    *head_dim,
                    *theta,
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
                        form: MropeForm::Split,
                        rotary_dim,
                        ..
                    },
                ..
            } => {
                if self.try_elemwise_rope(
                    *q,
                    Some(*k),
                    *positions,
                    "mrope_split",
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
                )? {
                    return Ok(());
                }
                elemwise::rope_mrope::split(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*positions)?,
                    *sections,
                    *rotary_dim,
                    *head_dim,
                    *theta,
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
                        form: MropeForm::Blocked,
                        rotary_dim,
                        ..
                    },
                ..
            } => {
                if self.try_elemwise_rope(
                    *q,
                    Some(*k),
                    *positions,
                    "mrope_blocked",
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
                )? {
                    return Ok(());
                }
                elemwise::rope_mrope::blocked(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*positions)?,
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
                if self.try_elemwise_rope(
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
                )? {
                    return Ok(());
                }
                elemwise::rope::partial_q(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*positions)?,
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
                let ramp_ok = yarn.is_none_or(|y| y.original_max_position > 0);
                if ramp_ok {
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
                elemwise::rope::partial_last(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*positions)?,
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
                if *original_max_position > 0 && *head_dim > 0 {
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
                elemwise::rope::yarn(
                    self.ctx(),
                    self.tensor(*q)?,
                    self.tensor(*k)?,
                    self.tensor(*positions)?,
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
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
        }
    }

    pub(super) fn rmsnorm_op(
        &mut self,
        m: &poem_ir::RmsnormMatch,
    ) -> Result<(), crate::kernels_metal::Error> {
        match (m.weight, m.axis) {
            (NormWeight::Scale(weight), NormAxis::Row) => {
                match (self.tensor(m.x)?.width == self.tensor(m.y)?.width)
                    .then(|| self.producer_table(m.y))
                    .transpose()?
                    .flatten()
                {
                    Some((table, counters)) => elemwise::norm::rmsnorm_table(
                        self.ctx(),
                        self.tensor(m.x)?,
                        self.tensor(weight)?,
                        false,
                        m.eps,
                        self.tensor(m.y)?,
                        table,
                        counters,
                    ),
                    None => elemwise::norm::rmsnorm(
                        self.ctx(),
                        self.tensor(m.x)?,
                        self.tensor(weight)?,
                        m.eps,
                        self.tensor(m.y)?,
                    ),
                }
            }
            (NormWeight::Scale(weight), NormAxis::Head(head_dim)) => {
                elemwise::norm::rmsnorm_per_head(
                    self.ctx(),
                    self.tensor(m.x)?,
                    self.tensor(weight)?,
                    head_dim,
                    m.eps,
                    self.tensor(m.y)?,
                )
            }
            (NormWeight::PlusOne(weight), NormAxis::Row) => {
                match (self.tensor(m.x)?.width == self.tensor(m.y)?.width)
                    .then(|| self.producer_table(m.y))
                    .transpose()?
                    .flatten()
                {
                    Some((table, counters)) => elemwise::norm::rmsnorm_table(
                        self.ctx(),
                        self.tensor(m.x)?,
                        self.tensor(weight)?,
                        true,
                        m.eps,
                        self.tensor(m.y)?,
                        table,
                        counters,
                    ),
                    None => elemwise::norm::rmsnorm_plus_one(
                        self.ctx(),
                        self.tensor(m.x)?,
                        self.tensor(weight)?,
                        m.eps,
                        self.tensor(m.y)?,
                    ),
                }
            }
            (NormWeight::PlusOne(_), NormAxis::Head(_)) if self.landed_ahead(m.y) => Ok(()),
            (NormWeight::PlusOne(weight), NormAxis::Head(head_dim)) => {
                match self.norm_pair(m.x, m.y, head_dim, m.eps) {
                    Some((x2, weight2, y2)) => {
                        elemwise::norm::rmsnorm_per_head_plus_one_pair(
                            self.ctx(),
                            self.tensor(m.x)?,
                            self.tensor(weight)?,
                            self.tensor(m.y)?,
                            self.tensor(x2)?,
                            self.tensor(weight2)?,
                            self.tensor(y2)?,
                            head_dim,
                            m.eps,
                        )?;
                        self.land_ahead([Some(y2), None, None])?;
                        Ok(())
                    }
                    None => elemwise::norm::rmsnorm_per_head_plus_one(
                        self.ctx(),
                        self.tensor(m.x)?,
                        self.tensor(weight)?,
                        head_dim,
                        m.eps,
                        self.tensor(m.y)?,
                    ),
                }
            }
            (NormWeight::None, NormAxis::Head(head_dim)) => elemwise::norm::rmsnorm_no_scale(
                self.ctx(),
                self.tensor(m.x)?,
                head_dim,
                m.eps,
                self.tensor(m.y)?,
            ),
            (NormWeight::PlusOne(weight), NormAxis::Group(group)) => {
                elemwise::norm::rmsnorm_grouped_plus_one(
                    self.ctx(),
                    self.tensor(m.x)?,
                    self.tensor(weight)?,
                    group,
                    m.eps,
                    self.tensor(m.y)?,
                )
            }
            _ => Err(crate::kernels_metal::Error::Unsupported {
                op: "fused.rmsnorm",
            }),
        }
    }

    pub(super) fn layernorm_op(
        &self,
        m: &poem_ir::LayernormMatch,
    ) -> Result<(), crate::kernels_metal::Error> {
        match (m.weight, m.bias) {
            (Some(weight), Some(bias)) => elemwise::norm::layernorm(
                self.ctx(),
                self.tensor(m.x)?,
                self.tensor(weight)?,
                self.tensor(bias)?,
                m.eps,
                self.tensor(m.y)?,
            ),
            (None, None) => elemwise::norm::layernorm_no_scale(
                self.ctx(),
                self.tensor(m.x)?,
                m.eps,
                self.tensor(m.y)?,
            ),
            _ => Err(crate::kernels_metal::Error::Unsupported {
                op: "elemwise.layernorm",
            }),
        }
    }

    pub(super) fn norm_gate_op(
        &self,
        m: &poem_ir::NormGateMatch,
    ) -> Result<(), crate::kernels_metal::Error> {
        elemwise::norm::norm_gate(
            self.ctx(),
            self.tensor(m.x)?,
            m.scale.map(|s| self.tensor(s)).transpose()?,
            m.res.map(|r| self.tensor(r)).transpose()?,
            m.gate.map(|g| self.tensor(g)).transpose()?,
            m.eps,
            m.temperature,
            m.next
                .map(|n| -> crate::run::Ran<_> {
                    Ok(elemwise::norm::Next {
                        weight: self.tensor(n.weight)?,
                        eps: n.eps,
                        plus_one: n.plus_one,
                        y: self.tensor(n.y)?,
                    })
                })
                .transpose()?,
            self.tensor(m.y)?,
        )
    }

    pub(super) fn rmsnorm_gated_op(
        &self,
        m: &poem_ir::RmsnormGatedMatch,
    ) -> Result<(), crate::kernels_metal::Error> {
        let sigmoid = matches!(m.act, poem_ir::GateActivation::Sigmoid);
        let Some(weight) = m.weight else {
            return elemwise::norm::rmsnorm_gated(
                self.ctx(),
                self.tensor(m.x)?,
                self.tensor(m.gate)?,
                None,
                m.head_dim,
                m.eps,
                sigmoid,
                self.tensor(m.y)?,
            );
        };
        let xt = self.tensor(m.x)?;
        if sigmoid
            && xt.dtype == poem_ir::Dtype::F32
            && m.head_dim > 0
            && xt.width.is_multiple_of(m.head_dim)
        {
            return elemwise::norm::rmsnorm_gated_by(
                self.ctx(),
                xt,
                self.tensor(m.gate)?,
                self.tensor(weight)?,
                xt.width / m.head_dim,
                m.eps,
                self.tensor(m.y)?,
            );
        }
        let laid = (!sigmoid && xt.dtype == poem_ir::Dtype::F32 && m.head_dim.is_multiple_of(32))
            .then(|| self.producer_table(self.merged_into(m.y).unwrap_or(m.y)))
            .transpose()?
            .flatten();
        match laid {
            Some((table, counters)) => elemwise::norm::rmsnorm_gated_table(
                self.ctx(),
                xt,
                self.tensor(m.gate)?,
                self.tensor(weight)?,
                m.head_dim,
                m.eps,
                self.tensor(m.y)?,
                table,
                counters,
            ),
            None => elemwise::norm::rmsnorm_gated(
                self.ctx(),
                xt,
                self.tensor(m.gate)?,
                Some(self.tensor(weight)?),
                m.head_dim,
                m.eps,
                sigmoid,
                self.tensor(m.y)?,
            ),
        }
    }

    pub(super) fn res_blend_op(
        &self,
        m: &poem_ir::ResBlendMatch,
    ) -> Result<(), crate::kernels_metal::Error> {
        let planes = m
            .blocks
            .iter()
            .map(|b| self.tensor(*b))
            .collect::<crate::run::Ran<Vec<Tensor>>>()?;
        let Some(first) = planes.first().copied() else {
            return Err(crate::kernels_metal::Error::Backend {
                op: "elemwise.res_blend",
                detail: "a blend of no candidate blocks".to_string(),
            });
        };
        let elem =
            u64::from(first.width) * poem_compiler::arena::elem_bytes(first.dtype).unwrap_or(2);
        let plane_bytes = u64::from(first.rows) * elem;
        let mut want = self.handles().get(first.buf).map(|row| row.offset());
        for plane in &planes {
            let at = self.handles().get(plane.buf).map(|row| row.offset());
            if at != want || plane.rows != first.rows || plane.width != first.width {
                return elemwise::norm::res_blend_scattered(
                    self.ctx(),
                    self.tensor(m.prefix)?,
                    &planes,
                    self.tensor(m.weight)?,
                    m.eps,
                    self.tensor(m.proj)?,
                    self.tensor(m.y)?,
                );
            }
            want = want.map(|at| at + plane_bytes);
        }
        let stacked = Tensor::new(
            first.buf,
            first
                .rows
                .saturating_mul(u32::try_from(planes.len()).unwrap_or(u32::MAX)),
            first.width,
            first.dtype,
        );
        elemwise::norm::res_blend(
            self.ctx(),
            self.tensor(m.prefix)?,
            stacked,
            u32::try_from(planes.len()).unwrap_or(u32::MAX),
            self.tensor(m.weight)?,
            m.eps,
            self.tensor(m.proj)?,
            self.tensor(m.y)?,
        )
    }
}
