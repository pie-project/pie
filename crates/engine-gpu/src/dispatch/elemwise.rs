use kernels_slang::{Error, Tensor};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, Operands};
use poem_ir::{NormAxis, NormWeight, ResidualGate};

use crate::backend::Backend;
use crate::run::Run;

impl<B: Backend> DispatchElemwise for Run<'_, B> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        self.elemwise(op).map_err(crate::error::kernel)
    }
}

impl<B: Backend> Run<'_, B> {
    fn elemwise(&mut self, op: &Elemwise) -> Result<(), kernels_slang::Error> {
        match op {
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::Scale(weight),
                eps,
                y,
                axis: NormAxis::Row,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::rmsnorm(
                    self.ctx,
                    x,
                    self.tensor(*weight),
                    *eps,
                    y,
                    window,
                )
            }
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::Scale(weight),
                axis: NormAxis::Head(head_dim),
                eps,
                y,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::rmsnorm_per_head(
                    self.ctx,
                    x,
                    self.tensor(*weight),
                    *head_dim,
                    *eps,
                    y,
                    window,
                )
            }
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::PlusOne(weight),
                eps,
                y,
                axis: NormAxis::Row,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::rmsnorm_plus_one(
                    self.ctx,
                    x,
                    self.tensor(*weight),
                    *eps,
                    y,
                    window,
                )
            }
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::PlusOne(weight),
                axis: NormAxis::Head(head_dim),
                eps,
                y,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::rmsnorm_per_head_plus_one(
                    self.ctx,
                    x,
                    self.tensor(*weight),
                    *head_dim,
                    *eps,
                    y,
                    window,
                )
            }
            // A row norm the tensor-parallel ranks split is served on CUDA.
            Elemwise::SumSquares { .. } | Elemwise::RmsnormBy { .. } => {
                Err(kernels_slang::Error::Unsupported { op: op.name() })
            }
            // Muse Spark's post-norm gate is served on CUDA.
            Elemwise::NormGate { .. } => Err(kernels_slang::Error::Unsupported {
                op: "elemwise.norm_gate",
            }),
            // A rotation at its own frequencies (a checkpoint's rope scaling) is
            // served on CUDA.
            Elemwise::Rope { freqs: Some(_), .. } => {
                Err(kernels_slang::Error::Unsupported { op: op.name() })
            }
            Elemwise::Rmsnorm {
                x,
                axis: NormAxis::Head(head_dim),
                eps,
                y,
                weight: NormWeight::None,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::rmsnorm_no_scale(
                    self.ctx, x, *head_dim, *eps, y, window,
                )
            }

            Elemwise::Layernorm {
                x,
                weight: Some(weight),
                bias: Some(bias),
                eps,
                y,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::layernorm(
                    self.ctx,
                    x,
                    self.tensor(*weight),
                    self.tensor(*bias),
                    *eps,
                    y,
                    window,
                )
            }

            Elemwise::Clamp {
                x,
                x_out: _,
                lo: None,
                hi: None,
                bounds: poem_ir::Bounds::Fixed { lo, hi, .. },
                ..
            } => kernels_slang::elemwise::pointwise::clamp(self.ctx, *lo, *hi, self.tensor(*x)),

            Elemwise::Clamp {
                x,
                lo: Some(lo),
                hi: Some(hi),
                x_out: _,
                bounds: poem_ir::Bounds::Learned,
                ..
            } => kernels_slang::elemwise::pointwise::clamp_learned(
                self.ctx,
                self.tensor(*lo),
                self.tensor(*hi),
                self.tensor(*x),
            ),

            // The forms no builder makes.
            Elemwise::Clamp { .. } => Err(kernels_slang::Error::Unsupported { op: op.name() }),
            Elemwise::Layernorm {
                x,
                eps,
                y,
                weight: None,
                bias: None,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::layernorm_no_scale(self.ctx, x, *eps, y, window)
            }
            Elemwise::Modulate {
                x,
                m,
                lane_of_row,
                form,
                y,
            } => kernels_slang::elemwise::modulate::modulate(
                self.ctx,
                match form {
                    poem_ir::ModulateForm::ScaleShift => {
                        kernels_slang::elemwise::modulate::Form::ScaleShift
                    }
                    poem_ir::ModulateForm::Scale => kernels_slang::elemwise::modulate::Form::Scale,
                    poem_ir::ModulateForm::TanhGate => {
                        kernels_slang::elemwise::modulate::Form::TanhGate
                    }
                },
                self.tensor(*x),
                match lane_of_row {
                    Some(_) => self.uncut(*m),
                    None => self.tensor(*m),
                },
                lane_of_row.map(|lanes| self.tensor(lanes)),
                self.tensor(*y),
            ),
            Elemwise::ResidualAdd {
                x: y,
                gate: Some(ResidualGate { g, lane_of_row }),
                y: r,
                y_out: _,
            } => kernels_slang::elemwise::modulate::gated_residual_add(
                self.ctx,
                self.tensor(*r),
                match lane_of_row {
                    Some(_) => self.uncut(*g),
                    None => self.tensor(*g),
                },
                self.tensor(*y),
                lane_of_row.map(|lanes| self.tensor(lanes)),
            ),
            Elemwise::Softcap { x, cap, x_out: _ } => {
                kernels_slang::attn::merge::logit_softcap(self.ctx, self.tensor(*x), *cap)
            }
            Elemwise::Sinusoid {
                t,
                dim,
                max_period,
                flip_sin_cos,
                scale,
                y,
            } => kernels_slang::elemwise::posenc::sinusoid(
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
            } => kernels_slang::elemwise::pointwise::silu(self.ctx, self.tensor(*x)),
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Tanh,
                ..
            } => kernels_slang::elemwise::pointwise::tanh(self.ctx, self.tensor(*x)),
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let bop = match binary {
                    poem_ir::BinaryOp::Add => kernels_slang::elemwise::pointwise::BinaryOp::Add,
                    poem_ir::BinaryOp::Mul => kernels_slang::elemwise::pointwise::BinaryOp::Mul,
                    poem_ir::BinaryOp::Div => kernels_slang::elemwise::pointwise::BinaryOp::Div,
                    poem_ir::BinaryOp::Mod => kernels_slang::elemwise::pointwise::BinaryOp::Mod,
                    _ => return Err(kernels_slang::Error::Unsupported { op: op.name() }),
                };
                kernels_slang::elemwise::pointwise::binary(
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
                    kernels_slang::gather::rows::concat_cols(self.ctx, &[src], dst)
                } else if src.dtype == poem_ir::Dtype::F32 && dst.dtype == poem_ir::Dtype::Bf16 {
                    kernels_slang::elemwise::pointwise::cast_f32_to_bf16(self.ctx, src, dst)
                } else {
                    Err(kernels_slang::Error::Unsupported { op: op.name() })
                }
            }
            Elemwise::Unary { .. }
            | Elemwise::Select { .. }
            | Elemwise::Fill { .. }
            | Elemwise::Reduce { .. }
            | Elemwise::Iota { .. }
            | Elemwise::Peer { .. } => Err(kernels_slang::Error::Unsupported { op: op.name() }),
            Elemwise::Act {
                x,
                x_out: _,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Sqrt,
                ..
            } => kernels_slang::elemwise::pointwise::sqrt(self.ctx, self.tensor(*x)),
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
                kernels_slang::elemwise::rope::axes(
                    self.ctx,
                    x,
                    positions,
                    window,
                    pos0,
                    *dims,
                    *thetas,
                    match form {
                        poem_ir::RopeForm::Interleaved => {
                            kernels_slang::elemwise::rope::RopeForm::Interleaved
                        }
                        poem_ir::RopeForm::Neox => kernels_slang::elemwise::rope::RopeForm::Neox,
                        poem_ir::RopeForm::Split => kernels_slang::elemwise::rope::RopeForm::Split,
                        poem_ir::RopeForm::SplitLadder => {
                            kernels_slang::elemwise::rope::RopeForm::SplitLadder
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
            } => kernels_slang::elemwise::pointwise::gelu(self.ctx, self.tensor(*x), *tanh),
            Elemwise::Snake {
                x,
                alpha,
                beta,
                x_out: _,
            } => kernels_slang::elemwise::pointwise::snake(
                self.ctx,
                self.tensor(*x),
                self.tensor(*alpha),
                self.tensor(*beta),
            ),
            Elemwise::RelativeBucketBias { .. }
            | Elemwise::Hadamard { .. }
            | Elemwise::GateSigmoidMul { heads: Some(_), .. } => {
                Err(kernels_slang::Error::Unsupported { op: op.name() })
            }

            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::PlusOne(weight),
                axis: NormAxis::Group(group),
                eps,
                y,
            } => {
                let ([x, y], window) = self.windowed([*x, *y]);
                kernels_slang::elemwise::norm::rmsnorm_grouped_plus_one(
                    self.ctx,
                    x,
                    self.tensor(*weight),
                    *group,
                    *eps,
                    y,
                    window,
                )
            }
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out: _,
                s: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => kernels_slang::elemwise::pointwise::silu_scaled(self.ctx, *s, self.tensor(*x)),
            Elemwise::HcMix {
                gates,
                normed,
                streams,
                y,
            } => kernels_slang::elemwise::hc::mix(
                self.ctx,
                self.tensor(*gates),
                self.tensor(*normed),
                *streams,
                self.tensor(*y),
            ),
            Elemwise::HcInject {
                o,
                gates,
                streams,
                hyper,
                hyper_out: _,
            } => kernels_slang::elemwise::hc::inject(
                self.ctx,
                self.tensor(*o),
                self.tensor(*gates),
                *streams,
                self.tensor(*hyper),
            ),
            Elemwise::PleGate {
                key,
                query,
                value,
                streams,
                y,
            } => kernels_slang::elemwise::hc::ple_gate(
                self.ctx,
                self.tensor(*key),
                self.tensor(*query),
                self.tensor(*value),
                *streams,
                self.tensor(*y),
            ),

            // A scaleless gated norm runs on CUDA alone (Muse Spark's).
            Elemwise::RmsnormGated { weight: None, .. } => {
                Err(kernels_slang::Error::Unsupported { op: op.name() })
            }
            Elemwise::RmsnormGated {
                x,
                gate,
                weight: Some(weight),
                head_dim,
                eps,
                act,
                y,
            } => kernels_slang::elemwise::norm::rmsnorm_gated(
                self.ctx,
                self.attended(*x),
                self.attended(*gate),
                self.tensor(*weight),
                *head_dim,
                *eps,
                matches!(act, poem_ir::GateActivation::Sigmoid),
                self.attended(*y),
                self.row_span(),
            ),
            Elemwise::RmsnormGatedBy {
                x,
                gate,
                weight,
                heads,
                eps,
                y,
            } => kernels_slang::elemwise::norm::rmsnorm_gated_by(
                self.ctx,
                self.attended(*x),
                self.attended(*gate),
                self.tensor(*weight),
                *heads,
                *eps,
                self.attended(*y),
                self.row_span(),
            ),
            Elemwise::ResidualAdd {
                x,
                gate: None,
                y,
                y_out: _,
            } => kernels_slang::elemwise::pointwise::residual_add(
                self.ctx,
                self.tensor(*x),
                self.tensor(*y),
            ),
            Elemwise::AddBias {
                bias,
                out,
                out_out: _,
            } => kernels_slang::elemwise::pointwise::add_bias(
                self.ctx,
                self.tensor(*bias),
                self.tensor(*out),
            ),

            Elemwise::Standardize {
                x,
                bias,
                scale,
                x_out: _,
            } => kernels_slang::elemwise::norm::standardize(
                self.ctx,
                self.tensor(*bias),
                self.tensor(*scale),
                self.tensor(*x),
            ),
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out: _,
                s: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => kernels_slang::elemwise::pointwise::mul_scalar(self.ctx, *s, self.tensor(*x)),
            Elemwise::Act {
                s: Some(s),
                x,
                x_out: _,
                scale: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => kernels_slang::elemwise::pointwise::scale(
                self.ctx,
                self.tensor(*s),
                self.tensor(*x),
            ),
            // The forms no builder makes.
            Elemwise::Act { .. } => Err(kernels_slang::Error::Unsupported { op: op.name() }),
            Elemwise::ResBlend {
                prefix,
                blocks,
                weight,
                eps,
                proj,
                y,
            } => {
                let y = self.tensor(*y);
                let blocks: Vec<_> = self.stacked_blocks(blocks, y)?;
                kernels_slang::elemwise::norm::res_blend(
                    self.ctx,
                    self.tensor(*prefix),
                    &blocks,
                    self.tensor(*weight),
                    *eps,
                    self.tensor(*proj),
                    y,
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
                turn: poem_ir::Turn::Full { interleaved, .. },
                ..
            } => {
                let ([q, k], window) = self.windowed([*q, *k]);
                let (positions, pos0, _) = self.rowed(*positions);
                kernels_slang::elemwise::rope::full(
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
                kernels_slang::elemwise::rope::partial(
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
                kernels_slang::elemwise::rope::mrope_interleaved(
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
                kernels_slang::elemwise::rope::mrope_split(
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
                kernels_slang::elemwise::rope::mrope_blocked(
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
                kernels_slang::elemwise::rope::partial_q(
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
                kernels_slang::elemwise::rope::partial_last(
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
                    yarn.map(|y| kernels_slang::elemwise::rope::Yarn {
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
                kernels_slang::elemwise::rope::yarn(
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
            Elemwise::Rope { .. } => Err(kernels_slang::Error::Unsupported { op: op.name() }),
            Elemwise::GateSigmoidMul {
                x,
                gate,
                heads: None,
                x_out: _,
            } => kernels_slang::elemwise::pointwise::sigmoid_mul(
                self.ctx,
                self.tensor(*gate),
                self.tensor(*x),
            ),

            Elemwise::HcRmsnormF32 { streams, eps, y } => kernels_slang::elemwise::hc::rmsnorm_f32(
                self.ctx,
                self.tensor(*streams),
                *eps,
                self.tensor(*y),
            ),
            Elemwise::HcProject {
                normed,
                weight,
                stream_count,
                mixes,
            } => kernels_slang::elemwise::hc_project::project(
                self.ctx,
                self.tensor(*normed),
                self.tensor(*weight),
                *stream_count,
                self.tensor(*mixes),
            ),
            // The independent form (no combine) is landed on CUDA alone.
            Elemwise::HcGates { comb: false, .. } => {
                Err(kernels_slang::Error::Unsupported { op: op.name() })
            }
            Elemwise::HcGates {
                normed,
                streams,
                scale,
                base,
                stream_count,
                gate_eps,
                alpha,
                sinkhorn,
                comb: true,
                x,
                post_mix,
                comb_mix,
            } => kernels_slang::elemwise::hc::gates(
                self.ctx,
                self.tensor(*normed),
                self.tensor(*streams),
                self.tensor(*scale),
                self.tensor(*base),
                *stream_count,
                *gate_eps,
                *alpha,
                *sinkhorn,
                self.tensor(*x),
                self.tensor(*post_mix),
                self.tensor(*comb_mix),
            ),
            Elemwise::HcCollapse {
                mixes,
                streams,
                scale,
                base,
                stream_count,
                hc_eps,
                y,
            } => kernels_slang::elemwise::hc::collapse(
                self.ctx,
                self.tensor(*mixes),
                self.tensor(*streams),
                self.tensor(*scale),
                self.tensor(*base),
                *stream_count,
                *hc_eps,
                self.tensor(*y),
            ),
            Elemwise::HcFold {
                x,
                streams,
                post_mix,
                comb_mix,
                y,
            } => kernels_slang::elemwise::hc::fold(
                self.ctx,
                self.tensor(*x),
                self.tensor(*streams),
                self.tensor(*post_mix),
                self.tensor(*comb_mix),
                self.tensor(*y),
            ),
            // A weight and axis no builder pairs.
            Elemwise::Rmsnorm { .. } | Elemwise::Layernorm { .. } => {
                Err(kernels_slang::Error::Unsupported { op: op.name() })
            }
        }
    }
}

impl<B: Backend> Run<'_, B> {
    fn stacked_blocks(
        &self,
        blocks: &[poem_ir::ValueId],
        y: Tensor,
    ) -> Result<Vec<Tensor>, kernels_slang::Error> {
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
