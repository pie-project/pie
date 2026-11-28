use kernels_cuda::{Tensor, elemwise};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, ModulateForm, MropeForm, Operands, RopeForm};
use poem_ir::{GateHeads, NormAxis, NormWeight, ResidualGate};

use crate::run::Run;

impl DispatchElemwise for Run<'_> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        let mut outputs = Vec::new();
        op.outputs(&mut outputs);
        let lanes = outputs.first().is_some_and(|out| self.lane_shaped(*out));
        if lanes {
            self.unseated(|| self.elemwise(op))
        } else {
            self.elemwise(op)
        }
        .map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    /// Resolves the target tensor for an in-place primitive op (`src -> dst`).
    ///
    /// When the arena aliased `dst` onto `src` (`src.ptr == dst.ptr`), returns
    /// `dst` with zero overhead. When a laminar `Cover` realization forbade
    /// aliasing (e.g., `fused.residual_add_rmsnorm_matmul` keeping `y_out`
    /// distinct from `y`) and later declined to primitive fallback, copies
    /// `src` into `dst` on the stream first so the in-place primitive writes
    /// into `dst` without clobbering `src` or leaving `dst` unwritten.
    pub(crate) fn inplace_target(
        &self,
        op: &'static str,
        src: poem_ir::ValueId,
        dst: poem_ir::ValueId,
    ) -> Result<Tensor, kernels_cuda::Error> {
        let s = self.tensor(src);
        let d = self.tensor(dst);
        if s.ptr != d.ptr {
            let row_bytes = s
                .dtype
                .row_bytes(s.width)
                .ok_or(kernels_cuda::Error::Unsupported { op })?
                as usize;
            let bytes = (s.rows as usize) * row_bytes;
            crate::device::alloc::copy_d2d(self.ctx().stream(), d.ptr, s.ptr, bytes).map_err(
                |e| kernels_cuda::Error::Backend {
                    op,
                    detail: format!("inplace copy_d2d failed: {e}"),
                },
            )?;
        }
        Ok(d)
    }

    fn modulate(
        &self,
        form: ModulateForm,
        x: Tensor,
        m: Tensor,
        lane_of_row: Option<Tensor>,
        y: &mut Tensor,
    ) -> Result<(), kernels_cuda::Error> {
        match form {
            ModulateForm::ScaleShift => {
                elemwise::modulate::scale_shift(self.ctx(), x, m, lane_of_row, y)
            }
            ModulateForm::Scale => elemwise::modulate::scale(self.ctx(), x, m, lane_of_row, y),
            ModulateForm::TanhGate => {
                elemwise::modulate::tanh_gate(self.ctx(), x, m, lane_of_row, y)
            }
        }
    }

    /// A rotation at its own frequencies (a checkpoint's rope scaling): `k`
    /// absent turns q alone; `pairs` is the head width, the pairs' span,
    /// whether they interleave and an interleaved M-RoPE's sections.
    #[cfg(not(feature = "rocm"))]
    fn rope_table(
        &self,
        op: &'static str,
        q: (poem_ir::ValueId, poem_ir::ValueId),
        k: Option<(poem_ir::ValueId, poem_ir::ValueId)>,
        positions: poem_ir::ValueId,
        pairs: (u32, u32, bool, Option<[u32; 3]>),
        freqs: &poem_ir::RopeFreqs,
    ) -> Result<(), kernels_cuda::Error> {
        let (head_dim, span, interleaved, sections) = pairs;
        let mut q = self.inplace_target(op, q.0, q.1)?;
        let mut k = match k {
            Some((k_in, k_out)) => self.inplace_target(op, k_in, k_out)?,
            None => Tensor::new(q.ptr, q.rows, 0, q.dtype),
        };
        elemwise::rope::rope(
            self.ctx(),
            op,
            &mut q,
            &mut k,
            self.tensor(positions),
            elemwise::rope::Pairs {
                head_dim,
                span,
                interleaved,
                sections,
            },
            elemwise::rope::Freqs {
                inv_freq: &freqs.inv_freq,
                mscale: freqs.mscale,
            },
        )
    }

    /// ROCm turns no stated table yet.
    #[cfg(feature = "rocm")]
    fn rope_table(
        &self,
        op: &'static str,
        _q: (poem_ir::ValueId, poem_ir::ValueId),
        _k: Option<(poem_ir::ValueId, poem_ir::ValueId)>,
        _positions: poem_ir::ValueId,
        _pairs: (u32, u32, bool, Option<[u32; 3]>),
        _freqs: &poem_ir::RopeFreqs,
    ) -> Result<(), kernels_cuda::Error> {
        Err(kernels_cuda::Error::Unsupported { op })
    }

    pub(super) fn elemwise(&self, op: &Elemwise) -> Result<(), kernels_cuda::Error> {
        match op {
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::Scale(weight),
                eps,
                y,
                axis: NormAxis::Row,
            } => elemwise::norm::rmsnorm(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*weight),
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::Scale(weight),
                axis: NormAxis::Head(head_dim),
                eps,
                y,
            } => elemwise::norm::rmsnorm_per_head(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*weight),
                *head_dim,
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::PlusOne(weight),
                eps,
                y,
                axis: NormAxis::Row,
            } => elemwise::norm::rmsnorm_plus_one(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*weight),
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::PlusOne(weight),
                axis: NormAxis::Head(head_dim),
                eps,
                y,
            } => elemwise::norm::rmsnorm_per_head_plus_one(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*weight),
                *head_dim,
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Rmsnorm {
                x,
                axis: NormAxis::Head(head_dim),
                eps,
                y,
                weight: NormWeight::None,
            } => elemwise::norm::rmsnorm_no_scale(
                self.ctx(),
                self.tensor(*x),
                *head_dim,
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::SumSquares { x, ss } => {
                elemwise::norm::sum_squares(self.ctx(), self.tensor(*x), &mut self.tensor(*ss))
            }
            Elemwise::RmsnormBy {
                x,
                ss,
                weight,
                width,
                eps,
                y,
            } => {
                let (weight, plus_one) = match weight {
                    NormWeight::None => (None, false),
                    NormWeight::Scale(w) => (Some(self.tensor(*w)), false),
                    NormWeight::PlusOne(w) => (Some(self.tensor(*w)), true),
                };
                elemwise::norm::rmsnorm_by(
                    self.ctx(),
                    self.tensor(*x),
                    self.tensor(*ss),
                    weight,
                    plus_one,
                    *width,
                    *eps,
                    &mut self.tensor(*y),
                )
            }
            Elemwise::NormGate {
                x,
                scale,
                res,
                gate,
                eps,
                temperature,
                next,
                y,
            } => elemwise::modulate::norm_gate(
                self.ctx(),
                self.tensor(*x),
                scale.map(|s| self.tensor(s)),
                res.map(|r| self.tensor(r)),
                gate.map(|g| self.tensor(g)),
                *eps,
                *temperature,
                self.plane_fan(*y),
                next.map(|n| elemwise::norm::Next {
                    weight: self.tensor(n.weight),
                    eps: n.eps,
                    plus_one: n.plus_one,
                    y: self.tensor(n.y),
                }),
                &mut self.tensor(*y),
            ),
            Elemwise::Layernorm {
                x,
                eps,
                y,
                weight: None,
                bias: None,
            } => elemwise::norm::layernorm_no_scale(
                self.ctx(),
                self.tensor(*x),
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Layernorm {
                x,
                weight: Some(weight),
                bias: Some(bias),
                eps,
                y,
            } => elemwise::norm::layernorm(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*weight),
                self.tensor(*bias),
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Clamp {
                x,
                x_out,
                lo: None,
                hi: None,
                bounds: poem_ir::Bounds::Fixed { lo, hi, .. },
                ..
            } => {
                let mut dst = self.inplace_target("elemwise.clamp", *x, *x_out)?;
                elemwise::pointwise::clamp(self.ctx(), *lo, *hi, &mut dst)
            }
            Elemwise::Clamp {
                x,
                lo: Some(lo),
                hi: Some(hi),
                x_out,
                bounds: poem_ir::Bounds::Learned,
                ..
            } => {
                let mut dst = self.inplace_target("elemwise.clamp", *x, *x_out)?;
                elemwise::pointwise::clamp_learned(
                    self.ctx(),
                    self.tensor(*lo),
                    self.tensor(*hi),
                    &mut dst,
                )
            }
            // The forms no builder makes.
            Elemwise::Clamp { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::RmsnormGated {
                x,
                gate,
                weight,
                head_dim,
                eps,
                act,
                y,
            } => elemwise::norm::rmsnorm_gated(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*gate),
                weight.map(|w| self.tensor(w)),
                *head_dim,
                *eps,
                matches!(act, poem_ir::GateActivation::Sigmoid),
                &mut self.tensor(*y),
            ),
            Elemwise::RmsnormGatedBy {
                x,
                gate,
                weight,
                heads,
                eps,
                y,
            } => elemwise::norm::rmsnorm_gated_by(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*gate),
                self.tensor(*weight),
                *heads,
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::ResidualAdd {
                x,
                gate: None,
                y,
                y_out,
            } => {
                let mut dst = self.inplace_target("elemwise.residual_add", *y, *y_out)?;
                elemwise::pointwise::residual_add(self.ctx(), self.tensor(*x), &mut dst)
            }
            Elemwise::AddBias {
                bias,
                out,
                out_out,
            } => {
                let mut dst = self.inplace_target("elemwise.add_bias", *out, *out_out)?;
                elemwise::pointwise::add_bias(self.ctx(), self.tensor(*bias), &mut dst)
            }
            Elemwise::Standardize {
                x,
                bias,
                scale,
                x_out,
            } => {
                let mut dst = self.inplace_target("elemwise.standardize", *x, *x_out)?;
                elemwise::norm::standardize(
                    self.ctx(),
                    self.tensor(*bias),
                    self.tensor(*scale),
                    &mut dst,
                )
            }
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out,
                s: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => {
                let mut dst = self.inplace_target("elemwise.act", *x, *x_out)?;
                elemwise::pointwise::mul_scalar(self.ctx(), *s, &mut dst)
            }
            Elemwise::Act {
                s: Some(s),
                x,
                x_out,
                scale: None,
                act: poem_ir::ActFn::Identity,
                ..
            } => {
                let mut dst = self.inplace_target("elemwise.act", *x, *x_out)?;
                elemwise::pointwise::scale(self.ctx(), self.tensor(*s), &mut dst)
            }
            Elemwise::ResBlend {
                prefix,
                blocks,
                weight,
                eps,
                proj,
                y,
            } => {
                let blocks: Vec<Tensor> = blocks.iter().map(|b| self.tensor(*b)).collect();
                elemwise::modulate::res_blend(
                    self.ctx(),
                    self.tensor(*prefix),
                    &blocks,
                    self.tensor(*weight),
                    *eps,
                    self.tensor(*proj),
                    &mut self.tensor(*y),
                )
            }
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                freqs: Some(freqs),
                q_out,
                k_out,
                turn: poem_ir::Turn::Full { interleaved, .. },
                ..
            } => self.rope_table(
                "elemwise.rope",
                (*q, *q_out),
                Some((*k, k_out.unwrap_or(*k))),
                *positions,
                (*head_dim, *head_dim / 2, *interleaved, None),
                freqs,
            ),
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                freqs: Some(freqs),
                q_out,
                k_out,
                turn: poem_ir::Turn::Partial { span, .. },
                ..
            } => self.rope_table(
                "elemwise.rope",
                (*q, *q_out),
                Some((*k, k_out.unwrap_or(*k))),
                *positions,
                (*head_dim, *span, false, None),
                freqs,
            ),
            Elemwise::Rope {
                q,
                positions,
                head_dim,
                freqs: Some(freqs),
                q_out,
                k: None,
                turn: poem_ir::Turn::Partial { span, .. },
                ..
            } => self.rope_table(
                "elemwise.rope",
                (*q, *q_out),
                None,
                *positions,
                (*head_dim, *span, false, None),
                freqs,
            ),
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                freqs: Some(freqs),
                q_out,
                k_out,
                turn:
                    poem_ir::Turn::Mrope {
                        sections,
                        form: MropeForm::Interleaved,
                        rotary_dim,
                        ..
                    },
                ..
            } => self.rope_table(
                "elemwise.rope",
                (*q, *q_out),
                Some((*k, k_out.unwrap_or(*k))),
                *positions,
                (*head_dim, *rotary_dim / 2, false, Some(*sections)),
                freqs,
            ),
            Elemwise::Rope {
                freqs: Some(_),
                k: Some(_),
                turn: poem_ir::Turn::Mrope { .. },
                ..
            } => Err(kernels_cuda::Error::Unsupported {
                op: "elemwise.rope",
            }),
            Elemwise::Rope {
                q,
                k: Some(k),
                positions,
                head_dim,
                theta,
                freqs: None,
                q_out,
                k_out,
                turn: poem_ir::Turn::Full { interleaved, .. },
                ..
            } => {
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                let mut k_dst =
                    self.inplace_target("elemwise.rope", *k, k_out.unwrap_or(*k))?;
                elemwise::rope::full(
                    self.ctx(),
                    &mut q_dst,
                    &mut k_dst,
                    self.tensor(*positions),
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
                q_out,
                k_out,
                turn:
                    poem_ir::Turn::Partial {
                        rotary_dim, span, ..
                    },
                ..
            } => {
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                let mut k_dst =
                    self.inplace_target("elemwise.rope", *k, k_out.unwrap_or(*k))?;
                elemwise::rope::partial(
                    self.ctx(),
                    &mut q_dst,
                    &mut k_dst,
                    self.tensor(*positions),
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
                q_out,
                k_out,
                turn:
                    poem_ir::Turn::Mrope {
                        sections,
                        form,
                        rotary_dim,
                        ..
                    },
                ..
            } => {
                let f = match form {
                    MropeForm::Interleaved => elemwise::rope::interleaved,
                    MropeForm::Blocked => elemwise::rope::blocked,
                    #[cfg(feature = "rocm")]
                    MropeForm::Split => elemwise::rope::split,
                    #[cfg(not(feature = "rocm"))]
                    MropeForm::Split => {
                        return Err(kernels_cuda::Error::Unsupported {
                            op: "elemwise.rope",
                        });
                    }
                };
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                let mut k_dst =
                    self.inplace_target("elemwise.rope", *k, k_out.unwrap_or(*k))?;
                f(
                    self.ctx(),
                    &mut q_dst,
                    &mut k_dst,
                    self.tensor(*positions),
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
                q_out,
                k: None,
                turn:
                    poem_ir::Turn::Partial {
                        rotary_dim, span, ..
                    },
                ..
            } => {
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                elemwise::rope::partial_q(
                    self.ctx(),
                    &mut q_dst,
                    self.tensor(*positions),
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
                q_out,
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
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                elemwise::rope::partial_last(
                    self.ctx(),
                    &mut q_dst,
                    self.tensor(*positions),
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
                q_out,
                k_out,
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
                use elemwise::rope;
                let r = rope::YarnRope {
                    head_dim: *head_dim,
                    theta: *theta,
                    yarn: rope::Yarn {
                        factor: *factor,
                        beta_fast: *beta_fast,
                        beta_slow: *beta_slow,
                        original_max_position: *original_max_position,
                    },
                    attention_factor: *attention_factor,
                    interleaved: *interleaved,
                };
                let positions = self.tensor(*positions);
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                let mut k_dst =
                    self.inplace_target("elemwise.rope", *k, k_out.unwrap_or(*k))?;
                rope::yarn(self.ctx(), &mut q_dst, &mut k_dst, positions, r)
            }
            // The pairs no builder makes.
            Elemwise::Rope { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::GateSigmoidMul {
                x,
                gate,
                heads: None,
                x_out,
            } => {
                let fan = self.plane_fan(*x);
                let mut dst = self.inplace_target("elemwise.gate_sigmoid_mul", *x, *x_out)?;
                elemwise::gate::sigmoid_mul(self.ctx(), self.tensor(*gate), fan, &mut dst)
            }
            Elemwise::GateSigmoidMul {
                x,
                gate,
                heads: Some(GateHeads { head_dim, scale }),
                x_out,
            } => {
                let mut dst = self.inplace_target("elemwise.gate_sigmoid_mul", *x, *x_out)?;
                elemwise::gate::sigmoid_mul_heads(
                    self.ctx(),
                    self.tensor(*gate),
                    *head_dim,
                    *scale,
                    &mut dst,
                )
            }
            Elemwise::Rmsnorm {
                x,
                weight: NormWeight::PlusOne(weight),
                axis: NormAxis::Group(group),
                eps,
                y,
            } => elemwise::norm::rmsnorm_grouped_plus_one(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*weight),
                *group,
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::Act {
                scale: Some(s),
                x,
                x_out,
                s: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => {
                let mut dst = self.inplace_target("elemwise.act", *x, *x_out)?;
                elemwise::pointwise::silu_scaled(self.ctx(), *s, &mut dst)
            }
            Elemwise::HcMix {
                gates,
                normed,
                streams,
                y,
            } => elemwise::hc::mix(
                self.ctx(),
                self.tensor(*gates),
                self.tensor(*normed),
                *streams,
                &mut self.tensor(*y),
            ),
            Elemwise::HcInject {
                o,
                gates,
                streams,
                hyper,
                hyper_out,
            } => {
                let mut dst = self.inplace_target("elemwise.hc_inject", *hyper, *hyper_out)?;
                elemwise::hc::inject(
                    self.ctx(),
                    self.tensor(*o),
                    self.tensor(*gates),
                    *streams,
                    &mut dst,
                )
            }
            Elemwise::Modulate {
                x,
                m,
                lane_of_row,
                form,
                y,
            } => self.modulate(
                *form,
                self.tensor(*x),
                self.tensor(*m),
                lane_of_row.map(|lanes| self.tensor(lanes)),
                &mut self.tensor(*y),
            ),
            Elemwise::ResidualAdd {
                x: y,
                gate: Some(ResidualGate { g, lane_of_row }),
                y: r,
                y_out,
            } => elemwise::modulate::gated_residual_add(
                self.ctx(),
                self.tensor(*r),
                self.tensor(*g),
                self.tensor(*y),
                lane_of_row.map(|lanes| self.tensor(lanes)),
                &mut self.tensor(*y_out),
            ),
            Elemwise::Softcap { x, cap, x_out } => {
                let mut dst = self.inplace_target("elemwise.softcap", *x, *x_out)?;
                kernels_cuda::attn::merge::logit_softcap(self.ctx(), &mut dst, *cap)
            }
            Elemwise::Sinusoid {
                t,
                dim,
                max_period,
                flip_sin_cos,
                scale,
                y,
            } => elemwise::posenc::sinusoid(
                self.ctx(),
                self.tensor(*t),
                *dim,
                *max_period,
                *flip_sin_cos,
                *scale,
                &mut self.tensor(*y),
            ),
            Elemwise::RelativeBucketBias {
                embedding,
                max_len,
                num_buckets,
                max_distance,
                bidirectional,
                y,
            } => elemwise::posenc::relative_bucket_bias(
                self.ctx(),
                self.tensor(*embedding),
                *max_len,
                *num_buckets,
                *max_distance,
                *bidirectional,
                &mut self.tensor(*y),
            ),
            Elemwise::Act {
                x,
                x_out,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Silu,
                ..
            } => elemwise::pointwise::silu(self.ctx(), self.tensor(*x), &mut self.tensor(*x_out)),
            Elemwise::Act {
                x,
                x_out,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Gelu { tanh, .. },
                ..
            } if *tanh => {
                let fan = self.plane_fan(*x_out);
                kernels_cuda::linear::glu::gelu_tanh(
                    self.ctx(),
                    self.tensor(*x),
                    fan,
                    &mut self.tensor(*x_out),
                )
            }
            #[cfg(not(feature = "rocm"))]
            Elemwise::Act {
                x,
                x_out,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Gelu { .. },
                ..
            } => elemwise::pointwise::gelu(self.ctx(), self.tensor(*x), &mut self.tensor(*x_out)),
            #[cfg(not(feature = "rocm"))]
            Elemwise::Snake {
                x,
                alpha,
                beta,
                x_out,
            } => {
                let mut dst = self.inplace_target("elemwise.snake", *x, *x_out)?;
                elemwise::pointwise::snake(
                    self.ctx(),
                    self.tensor(*alpha),
                    self.tensor(*beta),
                    &mut dst,
                )
            }
            Elemwise::Act {
                x,
                x_out,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Tanh,
                ..
            } => elemwise::pointwise::tanh(self.ctx(), self.tensor(*x), &mut self.tensor(*x_out)),
            Elemwise::Act {
                x,
                x_out,
                s: None,
                scale: None,
                act: poem_ir::ActFn::Sqrt,
                ..
            } => elemwise::pointwise::sqrt(self.ctx(), self.tensor(*x), &mut self.tensor(*x_out)),
            // The forms no builder makes.
            Elemwise::Act { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            #[cfg(feature = "rocm")]
            Elemwise::Snake { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::Hadamard { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let f = match binary {
                    poem_ir::BinaryOp::Add => elemwise::pointwise::add,
                    poem_ir::BinaryOp::Mul => elemwise::pointwise::mul,
                    poem_ir::BinaryOp::Div => elemwise::pointwise::div,
                    poem_ir::BinaryOp::Mod => elemwise::pointwise::modulo,
                    _ => return Err(kernels_cuda::Error::Unsupported { op: op.name() }),
                };
                f(
                    self.ctx(),
                    self.tensor(*x),
                    self.tensor(*y),
                    &mut self.tensor(*z),
                )
            }
            Elemwise::Cast { x, y } => {
                let src = self.tensor(*x);
                let mut dst = self.tensor(*y);
                if src.dtype == dst.dtype {
                    kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                } else if src.dtype == poem_ir::Dtype::F32
                    && matches!(dst.dtype, poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16)
                {
                    kernels_cuda::linear::cast::cast_fp32_to(self.ctx(), src, &mut dst)
                } else {
                    Err(kernels_cuda::Error::Unsupported { op: op.name() })
                }
            }
            Elemwise::Unary { .. }
            | Elemwise::Select { .. }
            | Elemwise::Fill { .. }
            | Elemwise::Reduce { .. }
            | Elemwise::Iota { .. }
            | Elemwise::Peer { .. } => Err(kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form,
                rotary_dim,
                head_dim,
                x_out,
            } => elemwise::rope::rope_axes(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*positions),
                *dims,
                *thetas,
                match form {
                    RopeForm::Interleaved => elemwise::rope::RopeForm::Interleaved,
                    RopeForm::Neox => elemwise::rope::RopeForm::Neox,
                    RopeForm::Split => elemwise::rope::RopeForm::Split,
                    RopeForm::SplitLadder => elemwise::rope::RopeForm::SplitLadder,
                },
                *rotary_dim,
                *head_dim,
                &mut self.tensor(*x_out),
            ),
            Elemwise::PleGate {
                key,
                query,
                value,
                streams,
                y,
            } => elemwise::hc::ple_gate(
                self.ctx(),
                self.tensor(*key),
                self.tensor(*query),
                self.tensor(*value),
                *streams,
                &mut self.tensor(*y),
            ),
            Elemwise::HcRmsnormF32 { streams, eps, y } => elemwise::hc::rmsnorm_f32(
                self.ctx(),
                self.tensor(*streams),
                *eps,
                &mut self.tensor(*y),
            ),
            Elemwise::HcProject {
                normed,
                weight,
                stream_count,
                mixes,
            } => elemwise::hc_project::project(
                self.ctx(),
                self.tensor(*normed),
                self.tensor(*weight),
                *stream_count,
                &mut self.tensor(*mixes),
            ),
            Elemwise::HcGates {
                normed,
                streams,
                scale,
                base,
                stream_count,
                gate_eps,
                alpha,
                sinkhorn,
                comb,
                x,
                post_mix,
                comb_mix,
            } => elemwise::hc::gates(
                self.ctx(),
                self.tensor(*normed),
                self.tensor(*streams),
                self.tensor(*scale),
                self.tensor(*base),
                *stream_count,
                *gate_eps,
                *alpha,
                *sinkhorn,
                *comb,
                &mut self.tensor(*x),
                &mut self.tensor(*post_mix),
                &mut self.tensor(*comb_mix),
            ),
            Elemwise::HcCollapse {
                mixes,
                streams,
                scale,
                base,
                stream_count,
                hc_eps,
                y,
            } => elemwise::hc::collapse(
                self.ctx(),
                self.tensor(*mixes),
                self.tensor(*streams),
                self.tensor(*scale),
                self.tensor(*base),
                *stream_count,
                *hc_eps,
                &mut self.tensor(*y),
            ),
            Elemwise::HcFold {
                x,
                streams,
                post_mix,
                comb_mix,
                y,
            } => elemwise::hc::fold(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*streams),
                self.tensor(*post_mix),
                self.tensor(*comb_mix),
                &mut self.tensor(*y),
            ),
            // A weight and axis no builder pairs.
            Elemwise::Rmsnorm { .. } | Elemwise::Layernorm { .. } => {
                Err(kernels_cuda::Error::Unsupported { op: op.name() })
            }
        }
    }
}
