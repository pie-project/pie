use crate::kernels_cuda::{Tensor, elemwise};
use poem_exec::{DispatchElemwise, KernelError};
use poem_ir::{Elemwise, MropeForm, Operands, RopeForm};

use crate::run::Run;

impl DispatchElemwise for Run<'_> {
    fn dispatch(&mut self, op: &Elemwise) -> Result<(), KernelError> {
        let mut outputs = Vec::new();
        op.outputs(&mut outputs);
        let lanes = outputs
            .first()
            .is_some_and(|out| self.unwindowed_shaped(*out));
        let res = if lanes {
            let held = match self.ctx().stage() {
                crate::kernels_cuda::ArgValue::Ptr(at) => at,
                _ => 0,
            };
            self.ctx().disarm_stage();
            let out = self.elemwise(op, true);
            if held != 0 {
                self.ctx().arm_stage(held);
            }
            out
        } else {
            self.elemwise(op, false)
        };
        res.map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_elemwise_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        unwindowed: bool,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let Some(packs) = self.loaded_packs() else {
            return Ok(false);
        };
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
            .try_dispatch_primitive(
                self,
                &call,
                crate::plugins::PrimitiveMeta {
                    unwindowed,
                    ..Default::default()
                },
            )
            .map_err(|e| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_elemwise_rope(
        &mut self,
        q_out: poem_ir::ValueId,
        k_out: Option<poem_ir::ValueId>,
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
        aligned16: bool,
        unwindowed: bool,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        self.try_elemwise_primitive(
            "elemwise.rope",
            vec![Some(q_out), k_out, Some(positions)],
            vec![Some(q_out), k_out],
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
                poem_ir::BoundAttr::Bool(aligned16),
            ],
            unwindowed,
        )
    }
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

    pub(super) fn elemwise(
        &mut self,
        op: &Elemwise,
        unwindowed: bool,
    ) -> Result<(), crate::kernels_cuda::Error> {
        match op {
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
                let k_out_id = k_out.unwrap_or(*k);
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut k_dst = self.inplace_target("elemwise.rope", *k, k_out_id)?;
                if self.try_elemwise_rope(
                    *q_out,
                    Some(k_out_id),
                    *positions,
                    "full",
                    *head_dim,
                    0,
                    0,
                    *theta,
                    *interleaved,
                    false,
                    [0, 0, 0],
                    1.0,
                    0.0,
                    0.0,
                    1.0,
                    false,
                    unwindowed,
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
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
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    })
                }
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
                let k_out_id = k_out.unwrap_or(*k);
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut k_dst = self.inplace_target("elemwise.rope", *k, k_out_id)?;
                if self.try_elemwise_rope(
                    *q_out,
                    Some(k_out_id),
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
                    false,
                    unwindowed,
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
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
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    })
                }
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
                #[cfg(feature = "rocm")]
                let f = match form {
                    MropeForm::Interleaved => elemwise::rope::interleaved,
                    MropeForm::Blocked => elemwise::rope::blocked,
                    MropeForm::Split => elemwise::rope::split,
                };
                #[cfg(not(feature = "rocm"))]
                if matches!(form, MropeForm::Split) {
                    return Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    });
                }
                let k_out_id = k_out.unwrap_or(*k);
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut k_dst = self.inplace_target("elemwise.rope", *k, k_out_id)?;
                {
                    let mode = match form {
                        MropeForm::Interleaved => "mrope_interleaved",
                        MropeForm::Blocked => "mrope_blocked",
                        MropeForm::Split => "mrope_split",
                    };
                    if self.try_elemwise_rope(
                        *q_out,
                        Some(k_out_id),
                        *positions,
                        mode,
                        *head_dim,
                        *rotary_dim,
                        0,
                        *theta,
                        false,
                        false,
                        *sections,
                        1.0,
                        0.0,
                        0.0,
                        1.0,
                        false,
                        unwindowed,
                    )? {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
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
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    })
                }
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
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                if self.try_elemwise_rope(
                    *q_out,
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
                    false,
                    unwindowed,
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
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
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    })
                }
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
                #[cfg_attr(not(feature = "rocm"), allow(unused_mut))]
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                {
                    let yarn_params = match yarn {
                        Some(y)
                            if y.original_max_position > 0
                                && i32::try_from(*rotary_dim).is_ok()
                                && i32::try_from(y.original_max_position).is_ok() =>
                        {
                            let (low_dim, high_dim) = elemwise::rope::ramp_bounds(
                                *rotary_dim as i32,
                                *theta,
                                y.beta_fast,
                                y.beta_slow,
                                y.original_max_position as i32,
                            );
                            Some((y.factor, low_dim, high_dim))
                        }
                        Some(_) => None,
                        None => Some((1.0_f32, 0.0_f32, 0.0_f32)),
                    };
                    if let Some((factor, low_dim, high_dim)) = yarn_params
                        && self.try_elemwise_rope(
                            *q_out,
                            None,
                            *positions,
                            "last",
                            *head_dim,
                            *rotary_dim,
                            0,
                            *theta,
                            *interleaved,
                            *inverse,
                            [0, 0, 0],
                            factor,
                            low_dim,
                            high_dim,
                            1.0,
                            (q_dst.ptr & 15) == 0,
                            unwindowed,
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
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
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    })
                }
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
                let k_out_id = k_out.unwrap_or(*k);
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut q_dst = self.inplace_target("elemwise.rope", *q, *q_out)?;
                #[cfg_attr(not(feature = "rocm"), allow(unused_variables, unused_mut))]
                let mut k_dst = self.inplace_target("elemwise.rope", *k, k_out_id)?;
                if *original_max_position > 0
                    && i32::try_from(*head_dim).is_ok()
                    && i32::try_from(*original_max_position).is_ok()
                {
                    let (low_dim, high_dim) = rope::ramp_bounds(
                        *head_dim as i32,
                        *theta,
                        *beta_fast,
                        *beta_slow,
                        *original_max_position as i32,
                    );
                    if self.try_elemwise_rope(
                        *q_out,
                        Some(k_out_id),
                        *positions,
                        "yarn",
                        *head_dim,
                        0,
                        0,
                        *theta,
                        *interleaved,
                        false,
                        [0, 0, 0],
                        *factor,
                        low_dim,
                        high_dim,
                        *attention_factor,
                        false,
                        unwindowed,
                    )? {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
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
                    rope::yarn(self.ctx(), &mut q_dst, &mut k_dst, positions, r)
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope",
                    })
                }
            }
            // The pairs no builder makes.
            Elemwise::Rope { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
            Elemwise::RelativeBucketBias {
                embedding,
                max_len,
                num_buckets,
                max_distance,
                bidirectional,
                y,
            } => {
                {
                    let directional_buckets = if *bidirectional {
                        *num_buckets / 2
                    } else {
                        *num_buckets
                    };
                    let max_exact = directional_buckets / 2;
                    let ratio = if max_exact > 0 {
                        f64::from(*max_distance) / f64::from(max_exact)
                    } else {
                        f64::NAN
                    };
                    if ratio.is_finite()
                        && ratio > 1.0
                        && self.try_elemwise_primitive(
                            "elemwise.relative_bucket_bias",
                            vec![Some(*embedding)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(*max_len),
                                poem_ir::BoundAttr::U32(*num_buckets),
                                poem_ir::BoundAttr::Bool(*bidirectional),
                                poem_ir::BoundAttr::F32(ratio.ln() as f32),
                            ],
                            unwindowed,
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    elemwise::posenc::relative_bucket_bias(
                        self.ctx(),
                        self.tensor(*embedding),
                        *max_len,
                        *num_buckets,
                        *max_distance,
                        *bidirectional,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.relative_bucket_bias",
                    })
                }
            }
            Elemwise::Binary {
                x,
                y,
                z,
                op: binary,
            } => {
                let xt = self.tensor(*x);
                let yt = self.tensor(*y);
                #[cfg_attr(not(feature = "rocm"), allow(unused_mut))]
                let mut zt = self.tensor(*z);
                let same_shape_dtype = xt.dtype == yt.dtype
                    && xt.dtype == zt.dtype
                    && xt.rows == zt.rows
                    && xt.width == zt.width
                    && yt.rows == zt.rows
                    && yt.width == zt.width;
                if same_shape_dtype {
                    let op_name = match binary {
                        poem_ir::BinaryOp::Add => Some("add"),
                        poem_ir::BinaryOp::Mul => Some("mul"),
                        poem_ir::BinaryOp::Div => Some("div"),
                        poem_ir::BinaryOp::Mod => Some("mod"),
                        _ => None,
                    };
                    if let Some(op_name) = op_name
                        && self.try_elemwise_primitive(
                            "elemwise.binary",
                            vec![Some(*x), Some(*y)],
                            vec![Some(*z)],
                            vec![poem_ir::BoundAttr::Str(op_name.to_owned())],
                            unwindowed,
                        )?
                    {
                        return Ok(());
                    }
                }
                match binary {
                    #[cfg(feature = "rocm")]
                    poem_ir::BinaryOp::Add if same_shape_dtype => {
                        elemwise::pointwise::add(self.ctx(), xt, yt, &mut zt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::BinaryOp::Mul if same_shape_dtype => {
                        elemwise::pointwise::mul(self.ctx(), xt, yt, &mut zt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::BinaryOp::Div if same_shape_dtype => {
                        elemwise::pointwise::div(self.ctx(), xt, yt, &mut zt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::BinaryOp::Mod if same_shape_dtype => {
                        elemwise::pointwise::modulo(self.ctx(), xt, yt, &mut zt)
                    }
                    _ => dispatch_floor_binary_with_decls(
                        self.ctx(),
                        self.values(),
                        (*x, xt),
                        (*y, yt),
                        zt,
                        *binary,
                    ),
                }
            }
            Elemwise::Cast { x, y } => {
                let src = self.tensor(*x);
                #[cfg_attr(not(feature = "rocm"), allow(unused_mut))]
                let mut dst = self.tensor(*y);
                {
                    let aligned16 = (src.ptr & 15) == 0 && (dst.ptr & 15) == 0;
                    if self.try_elemwise_primitive(
                        "elemwise.cast",
                        vec![Some(*x)],
                        vec![Some(*y)],
                        vec![poem_ir::BoundAttr::Bool(aligned16)],
                        unwindowed,
                    )? {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                if src.dtype == dst.dtype {
                    return crate::kernels_cuda::gather::concat_cols(self.ctx(), &[src], &mut dst);
                } else if src.dtype == poem_ir::Dtype::F32
                    && matches!(dst.dtype, poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16)
                {
                    return crate::kernels_cuda::linear::cast::cast_fp32_to(
                        self.ctx(),
                        src,
                        &mut dst,
                    );
                }
                crate::floor::dispatch_cast(self.ctx(), src, dst)
            }
            Elemwise::Unary { x, op, y } => {
                let xt = self.tensor(*x);
                #[cfg_attr(not(feature = "rocm"), allow(unused_mut))]
                let mut yt = self.tensor(*y);
                let fast_dt = xt.dtype == yt.dtype
                    && matches!(
                        xt.dtype,
                        poem_ir::Dtype::Bf16 | poem_ir::Dtype::F16 | poem_ir::Dtype::F32
                    );
                if fast_dt {
                    let op_name = match op {
                        poem_ir::UnaryOp::Silu => Some("silu"),
                        poem_ir::UnaryOp::Gelu { tanh: true } => Some("gelu_tanh"),
                        poem_ir::UnaryOp::Gelu { tanh: false } => Some("gelu_erf"),
                        poem_ir::UnaryOp::Tanh => Some("tanh"),
                        poem_ir::UnaryOp::Sqrt => Some("sqrt"),
                        _ => None,
                    };
                    if let Some(op_name) = op_name {
                        let fan = if matches!(op, poem_ir::UnaryOp::Gelu { tanh: true }) {
                            self.plane_fan(*y)
                        } else {
                            1
                        };
                        if self.try_elemwise_primitive(
                            "elemwise.unary",
                            vec![Some(*x)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::Str(op_name.to_owned()),
                                poem_ir::BoundAttr::U32(fan),
                            ],
                            unwindowed,
                        )? {
                            return Ok(());
                        }
                    }
                }
                match op {
                    #[cfg(feature = "rocm")]
                    poem_ir::UnaryOp::Silu if fast_dt => {
                        elemwise::pointwise::silu(self.ctx(), xt, &mut yt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::UnaryOp::Gelu { tanh: true } if fast_dt => {
                        let fan = self.plane_fan(*y);
                        crate::kernels_cuda::linear::glu::gelu_tanh(self.ctx(), xt, fan, &mut yt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::UnaryOp::Gelu { tanh: false } if fast_dt => {
                        elemwise::pointwise::gelu(self.ctx(), xt, &mut yt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::UnaryOp::Tanh if fast_dt => {
                        elemwise::pointwise::tanh(self.ctx(), xt, &mut yt)
                    }
                    #[cfg(feature = "rocm")]
                    poem_ir::UnaryOp::Sqrt if fast_dt => {
                        elemwise::pointwise::sqrt(self.ctx(), xt, &mut yt)
                    }
                    _ => crate::floor::dispatch_unary(self.ctx(), xt, yt, *op),
                }
            }
            Elemwise::Select { cond, a, b, y } => {
                let cond_t = self.tensor(*cond);
                let a_t = self.tensor(*a);
                let b_t = self.tensor(*b);
                let y_t = self.tensor(*y);
                crate::floor::dispatch_select(
                    self.ctx(),
                    cond_t,
                    is_weight_bcast(self.values(), *cond, cond_t, y_t.width),
                    a_t,
                    is_weight_bcast(self.values(), *a, a_t, y_t.width),
                    b_t,
                    is_weight_bcast(self.values(), *b, b_t, y_t.width),
                    y_t,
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
            Elemwise::BitUnpack { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
            Elemwise::RopeAxes {
                x,
                positions,
                dims,
                thetas,
                form,
                rotary_dim,
                head_dim,
                x_out,
            } => {
                {
                    let form_id = match form {
                        RopeForm::Interleaved => 0u32,
                        RopeForm::Neox => 1u32,
                        RopeForm::Split => 2u32,
                        RopeForm::SplitLadder => 3u32,
                    };
                    if self.try_elemwise_primitive(
                        "elemwise.rope_axes",
                        vec![Some(*x), Some(*positions)],
                        vec![Some(*x_out)],
                        vec![
                            poem_ir::BoundAttr::U32(dims[0]),
                            poem_ir::BoundAttr::U32(dims[1]),
                            poem_ir::BoundAttr::U32(dims[2]),
                            poem_ir::BoundAttr::U32(dims[3]),
                            poem_ir::BoundAttr::F32(thetas[0]),
                            poem_ir::BoundAttr::F32(thetas[1]),
                            poem_ir::BoundAttr::F32(thetas[2]),
                            poem_ir::BoundAttr::F32(thetas[3]),
                            poem_ir::BoundAttr::U32(form_id),
                            poem_ir::BoundAttr::U32(*rotary_dim),
                            poem_ir::BoundAttr::U32(*head_dim),
                        ],
                        unwindowed,
                    )? {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    elemwise::rope::rope_axes(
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
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "elemwise.rope_axes",
                    })
                }
            }
        }
    }
}

/// Decides whether operand `id` (tensor `t`) requires weight-style column
/// broadcasting (`c % in_cols`) in Layer-0 floor binary/select ops:
/// - `Def::Weight(_)` always broadcasts (weights are laid out `(rows=C, width=1)`).
/// - 1D `[Dim::Const(_)]` intermediates (laid out `(rows=1, width=C)` by
///   `poem_compiler::arena::rect`, e.g. `weight.cast(dtype.f32)` in `rmsnorm_gated`)
///   only broadcast/tile when their width differs from `out_cols`, so equal-width
///   ops between two 1D intermediates (`Sub`/`Pow`/`Max`) stay elementwise.
pub(crate) fn is_weight_bcast(
    values: &[poem_ir::ValueDecl],
    id: poem_ir::ValueId,
    t: Tensor,
    out_cols: u32,
) -> bool {
    let Some(decl) = values.get(id.0 as usize) else {
        return false;
    };
    match &decl.def {
        poem_ir::Def::Weight(_) => true,
        _ => {
            t.rows == 1
                && t.width > 1
                && t.width != out_cols
                && matches!(
                    &decl.ty,
                    poem_ir::Ty::Tensor { shape, .. }
                        if matches!(shape.as_slice(), [poem_ir::Dim::Const(_)])
                )
        }
    }
}

fn dispatch_floor_binary_with_decls(
    ctx: &crate::kernels_cuda::Ctx,
    values: &[poem_ir::ValueDecl],
    (x_id, xt): (poem_ir::ValueId, Tensor),
    (y_id, yt): (poem_ir::ValueId, Tensor),
    zt: Tensor,
    binary: poem_ir::BinaryOp,
) -> Result<(), crate::kernels_cuda::Error> {
    let x_is_w = is_weight_bcast(values, x_id, xt, zt.width);
    let y_is_w = is_weight_bcast(values, y_id, yt, zt.width);
    crate::floor::dispatch_binary(ctx, xt, x_is_w, yt, y_is_w, zt, binary)
}

#[cfg(all(test, feature = "cuda", not(feature = "rocm")))]
mod tests {
    use super::*;
    use poem_ir::{Def, Dim, Dtype, Ty, ValueDecl, ValueId};

    #[test]
    fn is_weight_bcast_dispatch_path_handles_1d_intermediates_and_per_head_tiling() {
        if !crate::device::ctx::present() {
            return;
        }
        let dev = crate::device::ctx::Context::bind(0, None).expect("bind cuda device");

        // Value 0: 1D [Const(8)] intermediate (Def::Op, laid out rows=1, width=8)
        // Value 1: 1D [Const(8)] intermediate (Def::Op, laid out rows=1, width=8)
        // Value 2: 2D [Tokens, Const(8)] activation (Def::Op, rows=2, width=8)
        // Value 3: 1D [Const(4)] per-head cast intermediate (Def::Op, rows=1, width=4)
        // Value 4: 1D [Const(8)] weight (Def::Weight, rows=8, width=1)
        let values = vec![
            ValueDecl {
                ty: Ty::Tensor {
                    dtype: Dtype::F32,
                    shape: vec![Dim::Const(8)],
                },
                def: Def::Op(0),
            },
            ValueDecl {
                ty: Ty::Tensor {
                    dtype: Dtype::F32,
                    shape: vec![Dim::Const(8)],
                },
                def: Def::Op(1),
            },
            ValueDecl {
                ty: Ty::Tensor {
                    dtype: Dtype::F32,
                    shape: vec![Dim::Tokens, Dim::Const(8)],
                },
                def: Def::Op(2),
            },
            ValueDecl {
                ty: Ty::Tensor {
                    dtype: Dtype::F32,
                    shape: vec![Dim::Const(4)],
                },
                def: Def::Op(3),
            },
            ValueDecl {
                ty: Ty::Tensor {
                    dtype: Dtype::F32,
                    shape: vec![Dim::Const(8)],
                },
                def: Def::Weight(0),
            },
        ];

        let f32_to_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let bytes_to_f32 = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let a1 = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let b1 = vec![1.0f32, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0];
        let act = (1..=16).map(|i| i as f32).collect::<Vec<_>>();
        let w_head = vec![1.5f32, 2.5, 3.5, 4.5];
        let w_full = vec![10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];

        let mut a1_buf = crate::device::alloc::Buffer::zeroed(a1.len() * 4).unwrap();
        let mut b1_buf = crate::device::alloc::Buffer::zeroed(b1.len() * 4).unwrap();
        let mut act_buf = crate::device::alloc::Buffer::zeroed(act.len() * 4).unwrap();
        let mut wh_buf = crate::device::alloc::Buffer::zeroed(w_head.len() * 4).unwrap();
        let mut wf_buf = crate::device::alloc::Buffer::zeroed(w_full.len() * 4).unwrap();
        let out1_buf = crate::device::alloc::Buffer::zeroed(a1.len() * 4).unwrap();
        let out2_buf = crate::device::alloc::Buffer::zeroed(act.len() * 4).unwrap();
        a1_buf.write(0, &f32_to_bytes(&a1)).unwrap();
        b1_buf.write(0, &f32_to_bytes(&b1)).unwrap();
        act_buf.write(0, &f32_to_bytes(&act)).unwrap();
        wh_buf.write(0, &f32_to_bytes(&w_head)).unwrap();
        wf_buf.write(0, &f32_to_bytes(&w_full)).unwrap();

        let a1_t = Tensor::new(a1_buf.ptr(), 1, 8, Dtype::F32);
        let b1_t = Tensor::new(b1_buf.ptr(), 1, 8, Dtype::F32);
        let act_t = Tensor::new(act_buf.ptr(), 2, 8, Dtype::F32);
        let wh_t = Tensor::new(wh_buf.ptr(), 1, 4, Dtype::F32);
        let wf_t = Tensor::new(wf_buf.ptr(), 8, 1, Dtype::F32);
        let out1_t = Tensor::new(out1_buf.ptr(), 1, 8, Dtype::F32);
        let out2_t = Tensor::new(out2_buf.ptr(), 2, 8, Dtype::F32);

        // 1) Equal-width 1D [Const(8)] intermediates must NOT trigger weight bcast
        //    (pre-6fb6a350a returned true and collapsed every column to element 0!).
        assert!(!is_weight_bcast(&values, ValueId(0), a1_t, 8));
        assert!(!is_weight_bcast(&values, ValueId(1), b1_t, 8));
        let mut out1_bytes = vec![0u8; 8 * 4];
        for (op, expected) in [
            (
                poem_ir::BinaryOp::Sub,
                a1.iter().zip(&b1).map(|(x, y)| x - y).collect::<Vec<_>>(),
            ),
            (
                poem_ir::BinaryOp::Pow,
                a1.iter().zip(&b1).map(|(x, y)| x.powf(*y)).collect::<Vec<_>>(),
            ),
            (
                poem_ir::BinaryOp::Max,
                a1.iter().zip(&b1).map(|(x, y)| x.max(*y)).collect::<Vec<_>>(),
            ),
        ] {
            dispatch_floor_binary_with_decls(
                dev.ctx(),
                &values,
                (ValueId(0), a1_t),
                (ValueId(1), b1_t),
                out1_t,
                op,
            )
            .expect("1D intermediate op through dispatch_floor_binary_with_decls");
            crate::device::ctx::sync(dev.stream()).unwrap();
            out1_buf.read(0, &mut out1_bytes).unwrap();
            let got = bytes_to_f32(&out1_bytes);
            for (c, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (g - e).abs() <= e.abs() * 1e-5 + 1e-4,
                    "1D {op:?} col {c} mismatch through real is_weight_bcast dispatch: got={g} exp={e}"
                );
            }
        }

        // 2) Per-head 1D [Const(4)] cast intermediate (rows=1, width=4) against 2D [2, 8]
        //    MUST trigger weight bcast (rmsnorm_gated per-head tiling).
        assert!(is_weight_bcast(&values, ValueId(3), wh_t, 8));
        dispatch_floor_binary_with_decls(
            dev.ctx(),
            &values,
            (ValueId(2), act_t),
            (ValueId(3), wh_t),
            out2_t,
            poem_ir::BinaryOp::Mul,
        )
        .expect("per-head 1D cast intermediate tiling");
        crate::device::ctx::sync(dev.stream()).unwrap();
        let mut out2_bytes = vec![0u8; 16 * 4];
        out2_buf.read(0, &mut out2_bytes).unwrap();
        let got_head = bytes_to_f32(&out2_bytes);
        let exp_head: Vec<f32> = (0..16).map(|i| act[i] * w_head[i % 4]).collect();
        assert_eq!(got_head, exp_head, "per-head 1D cast intermediate tiling mismatch");

        // 3) True Def::Weight (rows=8, width=1) against 2D [2, 8] MUST trigger weight bcast.
        assert!(is_weight_bcast(&values, ValueId(4), wf_t, 8));
        dispatch_floor_binary_with_decls(
            dev.ctx(),
            &values,
            (ValueId(2), act_t),
            (ValueId(4), wf_t),
            out2_t,
            poem_ir::BinaryOp::Add,
        )
        .expect("Def::Weight per-channel broadcast");
        crate::device::ctx::sync(dev.stream()).unwrap();
        out2_buf.read(0, &mut out2_bytes).unwrap();
        let got_w = bytes_to_f32(&out2_bytes);
        let exp_w: Vec<f32> = (0..16).map(|i| act[i] + w_full[i % 8]).collect();
        assert_eq!(got_w, exp_w, "Def::Weight per-channel broadcast mismatch");
    }
}
