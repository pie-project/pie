use crate::kernels_cuda::{Tensor, elemwise};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, Operands, RopeForm};
use poem_ir::{NormAxis, NormWeight};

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
    ) -> Result<Tensor, crate::kernels_cuda::Error> {
        let s = self.tensor(src);
        let d = self.tensor(dst);
        if s.ptr != d.ptr {
            let row_bytes = s
                .dtype
                .row_bytes(s.width)
                .ok_or(crate::kernels_cuda::Error::Unsupported { op })?
                as usize;
            let bytes = (s.rows as usize) * row_bytes;
            crate::device::alloc::copy_d2d(self.ctx().stream(), d.ptr, s.ptr, bytes).map_err(
                |e| crate::kernels_cuda::Error::Backend {
                    op,
                    detail: format!("inplace copy_d2d failed: {e}"),
                },
            )?;
        }
        Ok(d)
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
    ) -> Result<(), crate::kernels_cuda::Error> {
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
    ) -> Result<(), crate::kernels_cuda::Error> {
        Err(crate::kernels_cuda::Error::Unsupported { op })
    }

    pub(super) fn elemwise(&self, op: &Elemwise) -> Result<(), crate::kernels_cuda::Error> {
        match op {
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
            } => Err(crate::kernels_cuda::Error::Unsupported {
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
                        return Err(crate::kernels_cuda::Error::Unsupported {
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
            Elemwise::Rope { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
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
                crate::kernels_cuda::linear::glu::gelu_tanh(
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
            Elemwise::Act { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let xt = self.tensor(*x);
                let yt = self.tensor(*y);
                let mut zt = self.tensor(*z);
                let same_shape_dtype = xt.dtype == yt.dtype
                    && xt.dtype == zt.dtype
                    && xt.rows == zt.rows
                    && xt.width == zt.width
                    && yt.rows == zt.rows
                    && yt.width == zt.width;
                match binary {
                    poem_ir::BinaryOp::Add if same_shape_dtype => {
                        elemwise::pointwise::add(self.ctx(), xt, yt, &mut zt)
                    }
                    poem_ir::BinaryOp::Mul if same_shape_dtype => {
                        elemwise::pointwise::mul(self.ctx(), xt, yt, &mut zt)
                    }
                    poem_ir::BinaryOp::Div if same_shape_dtype => {
                        elemwise::pointwise::div(self.ctx(), xt, yt, &mut zt)
                    }
                    poem_ir::BinaryOp::Mod if same_shape_dtype => {
                        elemwise::pointwise::modulo(self.ctx(), xt, yt, &mut zt)
                    }
                    _ => {
                        let x_is_w = matches!(
                            self.values().get(x.0 as usize).map(|v| &v.def),
                            Some(poem_ir::Def::Weight(_))
                        );
                        let y_is_w = matches!(
                            self.values().get(y.0 as usize).map(|v| &v.def),
                            Some(poem_ir::Def::Weight(_))
                        );
                        crate::floor::dispatch_binary(
                            self.ctx(),
                            xt,
                            x_is_w,
                            yt,
                            y_is_w,
                            zt,
                            *binary,
                        )
                    }
                }
            }
            Elemwise::Cast { x, y } => {
                let src = self.tensor(*x);
                let mut dst = self.tensor(*y);
                if src.dtype == dst.dtype {
                    crate::kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst)
                } else if src.dtype == poem_ir::Dtype::F32
                    && matches!(dst.dtype, poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16)
                {
                    crate::kernels_cuda::linear::cast::cast_fp32_to(self.ctx(), src, &mut dst)
                } else {
                    crate::floor::dispatch_cast(self.ctx(), src, dst)
                }
            }
            Elemwise::Unary { x, op, y } => {
                crate::floor::dispatch_unary(self.ctx(), self.tensor(*x), self.tensor(*y), *op)
            }
            Elemwise::Select { cond, a, b, y } => {
                let is_w = |id: poem_ir::ValueId| {
                    matches!(
                        self.values().get(id.0 as usize).map(|v| &v.def),
                        Some(poem_ir::Def::Weight(_))
                    )
                };
                crate::floor::dispatch_select(
                    self.ctx(),
                    self.tensor(*cond),
                    is_w(*cond),
                    self.tensor(*a),
                    is_w(*a),
                    self.tensor(*b),
                    is_w(*b),
                    self.tensor(*y),
                )
            }
            Elemwise::Fill { value, y, .. } => {
                crate::floor::dispatch_fill(self.ctx(), self.tensor(*y), *value)
            }
            Elemwise::Reduce { x, op, axis, y } => crate::floor::dispatch_reduce(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*y),
                *op,
                *axis,
            ),
            Elemwise::Iota { y, .. } => crate::floor::dispatch_iota(self.ctx(), self.tensor(*y)),
            Elemwise::Peer { x, at, y } => crate::floor::dispatch_peer(
                self.ctx(),
                self.tensor(*x),
                self.tensor(*at),
                self.tensor(*y),
            ),
            Elemwise::BitUnpack { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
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
        }
    }

    pub(super) fn rmsnorm_op(&self, m: &poem_ir::RmsnormMatch) -> Result<(), crate::kernels_cuda::Error> {
        match (m.weight, m.axis) {
            (NormWeight::Scale(weight), NormAxis::Row) => elemwise::norm::rmsnorm(
                self.ctx(),
                self.tensor(m.x),
                self.tensor(weight),
                m.eps,
                &mut self.tensor(m.y),
            ),
            (NormWeight::Scale(weight), NormAxis::Head(head_dim)) => {
                elemwise::norm::rmsnorm_per_head(
                    self.ctx(),
                    self.tensor(m.x),
                    self.tensor(weight),
                    head_dim,
                    m.eps,
                    &mut self.tensor(m.y),
                )
            }
            (NormWeight::PlusOne(weight), NormAxis::Row) => elemwise::norm::rmsnorm_plus_one(
                self.ctx(),
                self.tensor(m.x),
                self.tensor(weight),
                m.eps,
                &mut self.tensor(m.y),
            ),
            (NormWeight::PlusOne(weight), NormAxis::Head(head_dim)) => {
                elemwise::norm::rmsnorm_per_head_plus_one(
                    self.ctx(),
                    self.tensor(m.x),
                    self.tensor(weight),
                    head_dim,
                    m.eps,
                    &mut self.tensor(m.y),
                )
            }
            (NormWeight::None, NormAxis::Head(head_dim)) => elemwise::norm::rmsnorm_no_scale(
                self.ctx(),
                self.tensor(m.x),
                head_dim,
                m.eps,
                &mut self.tensor(m.y),
            ),
            (NormWeight::PlusOne(weight), NormAxis::Group(group)) => {
                elemwise::norm::rmsnorm_grouped_plus_one(
                    self.ctx(),
                    self.tensor(m.x),
                    self.tensor(weight),
                    group,
                    m.eps,
                    &mut self.tensor(m.y),
                )
            }
            _ => Err(crate::kernels_cuda::Error::Unsupported {
                op: "fused.rmsnorm",
            }),
        }
    }

    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    pub(super) fn layernorm_op(
        &self,
        m: &poem_ir::LayernormMatch,
    ) -> Result<(), crate::kernels_cuda::Error> {
        match (m.weight, m.bias) {
            (None, None) => elemwise::norm::layernorm_no_scale(
                self.ctx(),
                self.tensor(m.x),
                m.eps,
                &mut self.tensor(m.y),
            ),
            (Some(weight), Some(bias)) => elemwise::norm::layernorm(
                self.ctx(),
                self.tensor(m.x),
                self.tensor(weight),
                self.tensor(bias),
                m.eps,
                &mut self.tensor(m.y),
            ),
            _ => Err(crate::kernels_cuda::Error::Unsupported {
                op: "elemwise.layernorm",
            }),
        }
    }

    pub(super) fn norm_gate_op(
        &self,
        m: &poem_ir::NormGateMatch,
    ) -> Result<(), crate::kernels_cuda::Error> {
        elemwise::modulate::norm_gate(
            self.ctx(),
            self.tensor(m.x),
            m.scale.map(|s| self.tensor(s)),
            m.res.map(|r| self.tensor(r)),
            m.gate.map(|g| self.tensor(g)),
            m.eps,
            m.temperature,
            self.plane_fan(m.y),
            m.next.map(|n| elemwise::norm::Next {
                weight: self.tensor(n.weight),
                eps: n.eps,
                plus_one: n.plus_one,
                y: self.tensor(n.y),
            }),
            &mut self.tensor(m.y),
        )
    }

    #[cfg_attr(not(feature = "rocm"), allow(dead_code))]
    pub(super) fn rmsnorm_gated_op(
        &self,
        m: &poem_ir::RmsnormGatedMatch,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let x = self.tensor(m.x);
        if let Some(w) = m.weight
            && matches!(m.act, poem_ir::GateActivation::Sigmoid)
            && x.dtype == poem_ir::Dtype::F32
            && m.head_dim > 0
            && m.head_dim.is_multiple_of(32)
            && m.head_dim <= 256
            && x.width.is_multiple_of(m.head_dim)
        {
            return elemwise::norm::rmsnorm_gated_by(
                self.ctx(),
                x,
                self.tensor(m.gate),
                self.tensor(w),
                x.width / m.head_dim,
                m.eps,
                &mut self.tensor(m.y),
            );
        }
        elemwise::norm::rmsnorm_gated(
            self.ctx(),
            x,
            self.tensor(m.gate),
            m.weight.map(|w| self.tensor(w)),
            m.head_dim,
            m.eps,
            matches!(m.act, poem_ir::GateActivation::Sigmoid),
            &mut self.tensor(m.y),
        )
    }

    pub(super) fn res_blend_op(
        &self,
        m: &poem_ir::ResBlendMatch,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let blocks: Vec<Tensor> = m.blocks.iter().map(|b| self.tensor(*b)).collect();
        elemwise::modulate::res_blend(
            self.ctx(),
            self.tensor(m.prefix),
            &blocks,
            self.tensor(m.weight),
            m.eps,
            self.tensor(m.proj),
            &mut self.tensor(m.y),
        )
    }
}
