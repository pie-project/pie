use crate::kernels_slang::{Error, Tensor};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, Operands};
use poem_ir::{NormAxis, NormWeight};

use crate::backend::GpuApi;
use crate::run::Run;

impl<B: GpuApi> DispatchElemwise for Run<'_, B> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        self.elemwise(op).map_err(crate::error::kernel)
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn elemwise(&mut self, op: &Elemwise) -> Result<(), crate::kernels_slang::Error> {
        match op {
            // A rotation at its own frequencies (a checkpoint's rope scaling) is
            // served on CUDA.
            Elemwise::Rope { freqs: Some(_), .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
            Elemwise::Sinusoid {
                t,
                dim,
                max_period,
                flip_sin_cos,
                scale,
                y,
            } => crate::kernels_slang::elemwise::posenc::sinusoid(
                self.ctx,
                self.tensor(*t),
                *dim,
                *max_period,
                *flip_sin_cos,
                *scale,
                self.tensor(*y),
            ),
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => crate::kernels_slang::elemwise::pointwise::silu(self.ctx, self.tensor(*x)),
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Tanh,
                ..
            } => crate::kernels_slang::elemwise::pointwise::tanh(self.ctx, self.tensor(*x)),
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let bop = match binary {
                    poem_ir::BinaryOp::Add => {
                        crate::kernels_slang::elemwise::pointwise::BinaryOp::Add
                    }
                    poem_ir::BinaryOp::Mul => {
                        crate::kernels_slang::elemwise::pointwise::BinaryOp::Mul
                    }
                    poem_ir::BinaryOp::Div => {
                        crate::kernels_slang::elemwise::pointwise::BinaryOp::Div
                    }
                    poem_ir::BinaryOp::Mod => {
                        crate::kernels_slang::elemwise::pointwise::BinaryOp::Mod
                    }
                    _ => return Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),
                };
                crate::kernels_slang::elemwise::pointwise::binary(
                    self.ctx,
                    bop,
                    self.tensor(*x),
                    self.tensor(*y),
                    self.tensor(*z),
                )
            }
            Elemwise::Cast { x, y } => {
                let src = self.tensor(*x);
                let dst = self.tensor(*y);
                if src.dtype == dst.dtype {
                    crate::kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                } else if src.dtype == poem_ir::Dtype::F32 && dst.dtype == poem_ir::Dtype::Bf16 {
                    crate::kernels_slang::elemwise::pointwise::cast_f32_to_bf16(self.ctx, src, dst)
                } else {
                    Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
                }
            }
            Elemwise::Unary { .. }
            | Elemwise::Select { .. }
            | Elemwise::Fill { .. }
            | Elemwise::Reduce { .. }
            | Elemwise::Iota { .. }
            | Elemwise::Peer { .. }
            | Elemwise::BitUnpack { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Sqrt,
                ..
            } => crate::kernels_slang::elemwise::pointwise::sqrt(self.ctx, self.tensor(*x)),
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
                let ([x], window) = self.windowed([*x]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::axes(
                    self.ctx,
                    x,
                    positions,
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
                    },
                    *rotary_dim,
                    *head_dim,
                )
            }
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Gelu { tanh },
                ..
            } => crate::kernels_slang::elemwise::pointwise::gelu(self.ctx, self.tensor(*x), *tanh),
            Elemwise::RelativeBucketBias { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out: _,
                s: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => crate::kernels_slang::elemwise::pointwise::silu_scaled(
                self.ctx,
                *s,
                self.tensor(*x),
            ),
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out: _,
                s: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => {
                crate::kernels_slang::elemwise::pointwise::mul_scalar(self.ctx, *s, self.tensor(*x))
            }
            Elemwise::Act {
                s: Some(s),
                x,
                x_out: _,
                scale: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => crate::kernels_slang::elemwise::pointwise::scale(
                self.ctx,
                self.tensor(*s),
                self.tensor(*x),
            ),
            // The forms no builder makes.
            Elemwise::Act { .. } => Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),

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
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::full(
                    self.ctx,
                    q,
                    k,
                    positions,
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
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::partial(
                    self.ctx,
                    q,
                    k,
                    positions,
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
                        form: MropeForm::Interleaved,
                        rotary_dim,
                        ..
                    },
                ..
            } => {
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::mrope_interleaved(
                    self.ctx,
                    q,
                    k,
                    positions,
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
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::mrope_split(
                    self.ctx,
                    q,
                    k,
                    positions,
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
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::mrope_blocked(
                    self.ctx,
                    q,
                    k,
                    positions,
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
                let ([q], window) = self.windowed([*q]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::partial_q(
                    self.ctx,
                    q,
                    positions,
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
                let ([q], window) = self.windowed([*q]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::partial_last(
                    self.ctx,
                    q,
                    positions,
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
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                crate::kernels_slang::elemwise::rope::yarn(
                    self.ctx,
                    q,
                    k,
                    positions,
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
        let y = self.tensor(m.y);
        let blocks: Vec<_> = self.stacked_blocks(&m.blocks, y)?;
        crate::kernels_slang::elemwise::norm::res_blend(
            self.ctx,
            self.tensor(m.prefix),
            &blocks,
            self.tensor(m.weight),
            m.eps,
            self.tensor(m.proj),
            y,
        )
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn stacked_blocks(
        &self,
        blocks: &[poem_ir::ValueId],
        y: Tensor,
    ) -> Result<Vec<Tensor>, crate::kernels_slang::Error> {
        const OP: &str = "elemwise.res_blend";
        let mut out: Vec<Tensor> = blocks.iter().map(|b| self.tensor(*b)).collect();
        let Some(first) = out.first().copied() else {
            return Ok(out);
        };
        let plane = u64::from(y.rows) * u64::from(y.width) * y.dtype.bytes_ceil();
        let mut want = self.address(first.buf).ok_or(Error::Backend {
            op: OP,
            detail: "the first candidate block has no minted handle".to_string(),
        })?;
        for block in &out {
            let at = self.address(block.buf).ok_or(Error::Backend {
                op: OP,
                detail: "a candidate block has no minted handle".to_string(),
            })?;
            if at != want {
                return Err(Error::Backend {
                    op: OP,
                    detail: "the candidate blocks do not land as stacked planes; the shader \
                             walks `blocks[(j * rows + t) * hidden]` and cannot gather \
                             scattered slots"
                        .to_string(),
                });
            }
            want.1 += plane;
        }
        let span = plane * out.len() as u64;
        let stack = self
            .handles()
            .cut(first.buf, 0, span)
            .map_err(|fault| Error::Backend {
                op: OP,
                detail: fault.to_string(),
            })?;
        out[0] = Tensor::new(stack, y.rows, y.width, y.dtype);
        Ok(out)
    }
}
