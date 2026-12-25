use crate::kernels_cuda::RaggedTensor;
use crate::run::{Run, one_token};
use poem_exec::{DispatchSsm, KernelError};
use poem_ir::Ssm;
use poem_ir::ValueId;

impl DispatchSsm for Run<'_> {
    fn dispatch(&mut self, op: &Ssm) -> Result<(), KernelError> {
        self.ssm(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_ssm_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<ValueId>>,
        outs: Vec<Option<ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        meta: crate::plugins::PrimitiveMeta,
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
            .try_dispatch_primitive(self, &call, meta)
            .map_err(|e| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }

    fn plain_state(pool: &crate::kernels_cuda::RecurrentPool) -> bool {
        pool.write_state_mask.is_absent()
            && pool.commit_len.is_absent()
            && pool.begin_at.is_absent()
            && pool.snapshots.count == 0
    }

    #[allow(clippy::too_many_arguments)]
    fn try_causal_conv1d_primitive(
        &mut self,
        x: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        state: ValueId,
        conv_width: u32,
        dilation: u32,
        epilogue: poem_ir::ConvOut,
        chunked: bool,
        lanes: u32,
        pool: &crate::kernels_cuda::RecurrentPool,
        y: ValueId,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        if !Self::plain_state(pool) || pool.conv_slab.dtype != dtype::Dtype::Bf16 {
            return Ok(false);
        }
        let xt = self.tensor(x);
        let wt = self.tensor(weight);
        let yt = self.tensor(y);
        if xt.width == 0 {
            return Ok(false);
        }
        let vec8_ok = pool
            .rows(
                "ssm.causal_conv1d",
                pool.conv_slab,
                pool.conv_stride,
                xt.width,
            )
            .ok()
            .is_some_and(|r| r.keeps(8) && r.atoms().is_multiple_of(8))
            && [xt.ptr, yt.ptr, wt.ptr, pool.conv_slab.ptr]
                .iter()
                .all(|p| p % 16 == 0)
            && (chunked || bias.is_none_or(|b| self.tensor(b).ptr.is_multiple_of(16)));
        self.try_ssm_primitive(
            "ssm.causal_conv1d",
            vec![Some(x), Some(weight), bias, Some(state)],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::U32(conv_width),
                poem_ir::BoundAttr::U32(dilation),
                poem_ir::BoundAttr::Bool(epilogue == poem_ir::ConvOut::Residual),
                poem_ir::BoundAttr::Bool(chunked),
                poem_ir::BoundAttr::U32(lanes),
                poem_ir::BoundAttr::U32(xt.width),
                poem_ir::BoundAttr::Bool(pool.write_state),
                poem_ir::BoundAttr::Bool(vec8_ok),
                poem_ir::BoundAttr::Bool(epilogue == poem_ir::ConvOut::Plain),
            ],
            crate::plugins::PrimitiveMeta {
                state_cache: Some(state),
                ragged_slot: chunked.then_some(x),
                ..Default::default()
            },
        )
    }

    fn ssm(&mut self, op: &Ssm) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Ssm::CausalConv1d {
                x,
                weight,
                bias,
                state,
                coeff: None,
                conv_width,
                dilation,
                epilogue: poem_ir::ConvOut::Silu,
                y,
            } => {
                if self.is_step_window() {
                    if self.rs_buffered(*x) {
                        return self.conv1d_carried(
                            *x,
                            *weight,
                            *bias,
                            *state,
                            *conv_width,
                            *dilation,
                            poem_ir::ConvOut::Silu,
                            *y,
                        );
                    }
                    let pool = one_token(self.recurrent_absolute(*state));
                    if self.try_causal_conv1d_primitive(
                        *x,
                        *weight,
                        *bias,
                        *state,
                        *conv_width,
                        *dilation,
                        poem_ir::ConvOut::Silu,
                        false,
                        0,
                        &pool,
                        *y,
                    )? {
                        return Ok(());
                    }
                    return crate::kernels_cuda::ssm::causal_conv1d(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*weight),
                        bias.map(|b| self.tensor(b)),
                        &pool,
                        *conv_width,
                        *dilation,
                        &mut self.tensor(*y),
                    );
                }
                if self.rs_extended() {
                    return self.conv1d_extended(
                        "ssm.causal_conv1d",
                        *x,
                        *weight,
                        *bias,
                        *state,
                        *conv_width,
                        *dilation,
                        poem_ir::ConvOut::Silu,
                        *y,
                    );
                }
                self.rs_move("ssm.causal_conv1d", *x, self.tensor(*x))?;
                let tail = self.recurrent_tail_absolute(*state);
                if tail.is_none() {
                    let r_lanes = self.ragged_lanes(*x);
                    let r_q = self.ragged_q(*x);
                    if r_lanes.indptr.ptr == r_q.indptr.ptr
                        && r_lanes.indptr.dtype == dtype::Dtype::I32
                        && let Some(lanes) = r_lanes.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let pool = self.recurrent_absolute(*state);
                        if self.try_causal_conv1d_primitive(
                            *x,
                            *weight,
                            *bias,
                            *state,
                            *conv_width,
                            *dilation,
                            poem_ir::ConvOut::Silu,
                            true,
                            lanes,
                            &pool,
                            *y,
                        )? {
                            return Ok(());
                        }
                    }
                }
                crate::kernels_cuda::ssm::causal_conv1d_chunked(
                    self.ctx(),
                    self.ragged_lanes(*x),
                    self.tensor(*weight),
                    bias.map(|b| self.tensor(b)),
                    &self.recurrent_absolute(*state),
                    *conv_width,
                    *dilation,
                    poem_ir::ConvOut::Silu,
                    &mut self.tensor(*y),
                )?;
                let Some(tail) = tail else { return Ok(()) };
                crate::kernels_cuda::ssm::causal_conv1d_chunked(
                    self.ctx(),
                    self.ragged_lanes(*x),
                    self.tensor(*weight),
                    bias.map(|b| self.tensor(b)),
                    &tail,
                    *conv_width,
                    *dilation,
                    poem_ir::ConvOut::Silu,
                    &mut self.tensor(*y),
                )
            }
            // A conv with each row's own taps (Inkling 2's dynamic conv).
            Ssm::CausalConv1d {
                x,
                weight,
                bias: None,
                state,
                coeff: Some(coeff),
                conv_width,
                dilation: 1,
                epilogue: epilogue @ (poem_ir::ConvOut::Residual | poem_ir::ConvOut::Plain),
                y,
            } => {
                let adds_input = *epilogue == poem_ir::ConvOut::Residual;
                if self.is_step_window() {
                    return crate::kernels_cuda::ssm::short_conv_own(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*weight),
                        self.tensor(*coeff),
                        &one_token(self.recurrent_absolute(*state)),
                        *conv_width,
                        adds_input,
                        &mut self.tensor(*y),
                    );
                }
                self.rs_move("ssm.causal_conv1d", *x, self.tensor(*x))?;
                let tail = self.recurrent_tail_absolute(*state);
                crate::kernels_cuda::ssm::short_conv_own_chunked(
                    self.ctx(),
                    self.ragged_lanes(*x),
                    self.tensor(*weight),
                    self.tensor(*coeff),
                    &self.recurrent_absolute(*state),
                    *conv_width,
                    adds_input,
                    &mut self.tensor(*y),
                )?;
                let Some(tail) = tail else { return Ok(()) };
                crate::kernels_cuda::ssm::short_conv_own_chunked(
                    self.ctx(),
                    self.ragged_lanes(*x),
                    self.tensor(*weight),
                    self.tensor(*coeff),
                    &tail,
                    *conv_width,
                    adds_input,
                    &mut self.tensor(*y),
                )
            }
            Ssm::CausalConv1d {
                x,
                weight,
                bias: None,
                state,
                coeff: None,
                conv_width,
                dilation: 1,
                epilogue: epilogue @ (poem_ir::ConvOut::Residual | poem_ir::ConvOut::Plain),
                y,
            } => {
                let adds_input = *epilogue == poem_ir::ConvOut::Residual;
                // In a load that keeps an rs buffer it is a lone conv of it
                // (`poem_compiler::rs::buffered_convs`).
                if self.rs_buffered(*x) && self.is_step_window() {
                    return self.conv1d_carried(
                        *x,
                        *weight,
                        None,
                        *state,
                        *conv_width,
                        1,
                        *epilogue,
                        *y,
                    );
                }
                if self.rs_buffered(*x) && self.rs_extended() {
                    return self.conv1d_extended(
                        "ssm.causal_conv1d",
                        *x,
                        *weight,
                        None,
                        *state,
                        *conv_width,
                        1,
                        *epilogue,
                        *y,
                    );
                }
                if self.is_step_window() {
                    let pool = one_token(self.recurrent_absolute(*state));
                    if self.try_causal_conv1d_primitive(
                        *x,
                        *weight,
                        None,
                        *state,
                        *conv_width,
                        1,
                        *epilogue,
                        false,
                        0,
                        &pool,
                        *y,
                    )? {
                        return Ok(());
                    }
                    return crate::kernels_cuda::ssm::short_conv(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*weight),
                        &pool,
                        *conv_width,
                        adds_input,
                        &mut self.tensor(*y),
                    );
                }
                self.rs_move("ssm.causal_conv1d", *x, self.tensor(*x))?;
                let tail = self.recurrent_tail_absolute(*state);
                if tail.is_none() {
                    let r_lanes = self.ragged_lanes(*x);
                    let r_q = self.ragged_q(*x);
                    if r_lanes.indptr.ptr == r_q.indptr.ptr
                        && r_lanes.indptr.dtype == dtype::Dtype::I32
                        && let Some(lanes) = r_lanes.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let pool = self.recurrent_absolute(*state);
                        if self.try_causal_conv1d_primitive(
                            *x,
                            *weight,
                            None,
                            *state,
                            *conv_width,
                            1,
                            *epilogue,
                            true,
                            lanes,
                            &pool,
                            *y,
                        )? {
                            return Ok(());
                        }
                    }
                }
                crate::kernels_cuda::ssm::short_conv_chunked(
                    self.ctx(),
                    self.ragged_lanes(*x),
                    self.tensor(*weight),
                    &self.recurrent_absolute(*state),
                    *conv_width,
                    adds_input,
                    &mut self.tensor(*y),
                )?;
                let Some(tail) = tail else { return Ok(()) };
                crate::kernels_cuda::ssm::short_conv_chunked(
                    self.ctx(),
                    self.ragged_lanes(*x),
                    self.tensor(*weight),
                    &tail,
                    *conv_width,
                    adds_input,
                    &mut self.tensor(*y),
                )
            }
            Ssm::CausalConv1d { .. } => Err(crate::kernels_cuda::Error::Unsupported {
                op: "ssm.causal_conv1d",
            }),
            Ssm::GatedDelta {
                qkv,
                gates,
                state,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                householder,
                y,
                ..
            } if *householder > 1 => self.gated_delta_product(
                *qkv,
                *gates,
                *state,
                (*k_heads, *v_heads, *k_dim, *v_dim, *householder),
                *y,
            ),
            Ssm::GatedDelta {
                qkv,
                z,
                gates,
                state,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                y,
                ..
            } => {
                if self.is_step_window() {
                    if self.rs_buffering() {
                        let gated = self
                            .rs_step_gates(*gates)
                            .then(|| self.gdn_gated(*gates))
                            .flatten()
                            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                                op: "ssm.gated_delta",
                                detail: format!(
                                    "a buffering fire's decode step whose gates (value {}) no \
                                     buffered gate prep forms: its carried rows would go unread",
                                    gates.0
                                ),
                            })?;
                        return self.gated_delta_carried(
                            *qkv, *gates, gated, *state, *k_heads, *v_heads, *k_dim, *v_dim, *y,
                        );
                    }
                    let pool = one_token(self.recurrent_absolute(*state));
                    if Self::plain_state(&pool)
                        && pool.slab.dtype == dtype::Dtype::Bf16
                        && *k_dim > 0
                        && *v_heads > 0
                    {
                        let qkv_t = self.tensor(*qkv);
                        let yt = self.tensor(*y);
                        let fused_ok = pool
                            .rows(
                                "ssm.gated_delta",
                                pool.slab,
                                pool.slot_stride_elems,
                                *v_heads,
                            )
                            .ok()
                            .is_some_and(|r| r.keeps(8))
                            && [qkv_t.ptr, yt.ptr, pool.slab.ptr]
                                .iter()
                                .all(|p| p % 16 == 0);
                        #[allow(clippy::cast_precision_loss)]
                        let q_scale = (*k_dim as f32).sqrt().recip();
                        if self.try_ssm_primitive(
                            "ssm.gated_delta",
                            vec![Some(*qkv), Some(*gates), Some(*state)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(*k_heads),
                                poem_ir::BoundAttr::U32(*v_heads),
                                poem_ir::BoundAttr::U32(*k_dim),
                                poem_ir::BoundAttr::U32(*v_dim),
                                poem_ir::BoundAttr::F32(q_scale),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::Bool(pool.write_state),
                                poem_ir::BoundAttr::Bool(pool.fused_decay),
                                poem_ir::BoundAttr::Bool(fused_ok),
                                poem_ir::BoundAttr::Bool(false),
                            ],
                            crate::plugins::PrimitiveMeta {
                                state_cache: Some(*state),
                                ..Default::default()
                            },
                        )? {
                            return Ok(());
                        }
                    }
                    return crate::kernels_cuda::ssm::gated_delta(
                        self.ctx(),
                        self.tensor(*qkv),
                        self.tensor(*z),
                        self.tensor(*gates),
                        &pool,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        &mut self.tensor(*y),
                    );
                }
                if self.rs_extended() {
                    return self.gated_delta_extended(
                        "ssm.gated_delta",
                        *qkv,
                        *z,
                        *gates,
                        *state,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        *y,
                    );
                }
                if let Some((ba, _, _)) = self.gdn_gated(*gates) {
                    self.rs_move("ssm.gated_delta", ba, self.tensor(ba))?;
                }
                let tail = self.recurrent_tail_absolute(*state);
                if tail.is_none() && self.rs_planes().is_none() && *k_dim > 0 && *v_heads > 0 {
                    let r_lanes = self.ragged_lanes(*qkv);
                    let r_q = self.ragged_q(*qkv);
                    if r_lanes.indptr.ptr == r_q.indptr.ptr
                        && r_lanes.indptr.dtype == dtype::Dtype::I32
                        && let Some(lanes) = r_lanes.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let pool = self.recurrent_absolute(*state);
                        if Self::plain_state(&pool) && pool.slab.dtype == dtype::Dtype::Bf16 {
                            let qkv_t = self.tensor(*qkv);
                            let yt = self.tensor(*y);
                            let fla_aligned = pool.slot_stride_elems > 0
                                && pool
                                    .rows(
                                        "ssm.gated_delta",
                                        pool.slab,
                                        pool.slot_stride_elems,
                                        *v_heads,
                                    )
                                    .ok()
                                    .is_some_and(|r| r.keeps(8))
                                && [qkv_t.ptr, yt.ptr, pool.slab.ptr]
                                    .iter()
                                    .all(|p| p % 16 == 0);
                            #[allow(clippy::cast_precision_loss)]
                            let q_scale = (*k_dim as f32).sqrt().recip();
                            if self.try_ssm_primitive(
                                "ssm.gated_delta",
                                vec![Some(*qkv), Some(*gates), Some(*state)],
                                vec![Some(*y)],
                                vec![
                                    poem_ir::BoundAttr::U32(*k_heads),
                                    poem_ir::BoundAttr::U32(*v_heads),
                                    poem_ir::BoundAttr::U32(*k_dim),
                                    poem_ir::BoundAttr::U32(*v_dim),
                                    poem_ir::BoundAttr::F32(q_scale),
                                    poem_ir::BoundAttr::Bool(true),
                                    poem_ir::BoundAttr::U32(lanes),
                                    poem_ir::BoundAttr::Bool(pool.write_state),
                                    poem_ir::BoundAttr::Bool(pool.fused_decay),
                                    poem_ir::BoundAttr::Bool(false),
                                    poem_ir::BoundAttr::Bool(fla_aligned),
                                ],
                                crate::plugins::PrimitiveMeta {
                                    state_cache: Some(*state),
                                    ragged_slot: Some(*qkv),
                                    ..Default::default()
                                },
                            )? {
                                return Ok(());
                            }
                        }
                    }
                }
                let mut y_t = self.tensor(*y);
                self.gated_delta_chunked_with_tail(
                    self.ctx(),
                    self.ragged_lanes(*qkv),
                    self.tensor(*z),
                    self.tensor(*gates),
                    *state,
                    *k_heads,
                    *v_heads,
                    *k_dim,
                    *v_dim,
                    &mut y_t,
                )?;
                self.gated_delta_tail(
                    self.tensor(*qkv),
                    self.tensor(*gates),
                    *gates,
                    false,
                    *state,
                    (*k_heads, *v_heads, *k_dim, *v_dim),
                    *y,
                )?;
                Ok(())
            }
            Ssm::Kda {
                mixed,
                f,
                b,
                dt_bias,
                a_log,
                state,
                heads,
                head_dim,
                norm_eps,
                gate_floor,
                y,
            } => {
                if self.is_step_window() {
                    if self.rs_buffered(*f) {
                        return self.kda_carried(
                            *mixed,
                            [*f, *b],
                            *dt_bias,
                            *a_log,
                            *state,
                            *heads,
                            *head_dim,
                            *norm_eps,
                            *gate_floor,
                            *y,
                        );
                    }
                    // The kernel reads a lane's state at its lane in the fire
                    // under a stage, as every state op's does.
                    let pool = one_token(self.recurrent_absolute(*state));
                    if Self::plain_state(&pool)
                        && pool.slab.dtype == dtype::Dtype::F32
                        && self.try_ssm_primitive(
                            "ssm.kda",
                            vec![
                                Some(*mixed),
                                Some(*f),
                                Some(*b),
                                Some(*dt_bias),
                                Some(*a_log),
                                Some(*state),
                            ],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*head_dim),
                                poem_ir::BoundAttr::F32(*norm_eps),
                                poem_ir::BoundAttr::F32(*gate_floor),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::Bool(pool.write_state),
                            ],
                            crate::plugins::PrimitiveMeta {
                                state_cache: Some(*state),
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                    return crate::kernels_cuda::ssm::kda(
                        self.ctx(),
                        self.tensor(*mixed),
                        self.tensor(*f),
                        self.tensor(*b),
                        self.tensor(*dt_bias),
                        self.tensor(*a_log),
                        &pool,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        &mut self.tensor(*y),
                    );
                }
                if self.rs_extended() {
                    return self.kda_extended(
                        "ssm.kda",
                        *mixed,
                        *f,
                        *b,
                        *dt_bias,
                        *a_log,
                        *state,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        *y,
                    );
                }
                self.rs_move("ssm.kda", *f, self.tensor(*f))?;
                self.rs_move("ssm.kda", *b, self.tensor(*b))?;
                let tail = self.recurrent_tail_absolute(*state);
                if tail.is_none() && self.rs_planes().is_none() {
                    let r_lanes = self.ragged_lanes(*mixed);
                    let r_q = self.ragged_q(*mixed);
                    if r_lanes.indptr.ptr == r_q.indptr.ptr
                        && r_lanes.indptr.dtype == dtype::Dtype::I32
                        && let Some(lanes) = r_lanes.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let pool = self.recurrent_absolute(*state);
                        if Self::plain_state(&pool)
                            && pool.slab.dtype == dtype::Dtype::F32
                            && self.try_ssm_primitive(
                                "ssm.kda",
                                vec![
                                    Some(*mixed),
                                    Some(*f),
                                    Some(*b),
                                    Some(*dt_bias),
                                    Some(*a_log),
                                    Some(*state),
                                ],
                                vec![Some(*y)],
                                vec![
                                    poem_ir::BoundAttr::U32(*heads),
                                    poem_ir::BoundAttr::U32(*head_dim),
                                    poem_ir::BoundAttr::F32(*norm_eps),
                                    poem_ir::BoundAttr::F32(*gate_floor),
                                    poem_ir::BoundAttr::Bool(true),
                                    poem_ir::BoundAttr::U32(lanes),
                                    poem_ir::BoundAttr::Bool(pool.write_state),
                                ],
                                crate::plugins::PrimitiveMeta {
                                    state_cache: Some(*state),
                                    ragged_slot: Some(*mixed),
                                    ..Default::default()
                                },
                            )?
                        {
                            return Ok(());
                        }
                    }
                }
                crate::kernels_cuda::ssm::kda_chunked(
                    self.ctx(),
                    self.ragged_lanes(*mixed),
                    self.tensor(*f),
                    self.tensor(*b),
                    self.tensor(*dt_bias),
                    self.tensor(*a_log),
                    &self.recurrent_absolute(*state),
                    *heads,
                    *head_dim,
                    *norm_eps,
                    *gate_floor,
                    &mut self.tensor(*y),
                )?;
                if let Some(tail) = tail {
                    crate::kernels_cuda::ssm::kda_chunked(
                        self.ctx(),
                        self.ragged_lanes(*mixed),
                        self.tensor(*f),
                        self.tensor(*b),
                        self.tensor(*dt_bias),
                        self.tensor(*a_log),
                        &tail,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        &mut self.tensor(*y),
                    )?;
                }
                self.kda_tail(
                    [self.tensor(*mixed), self.tensor(*f), self.tensor(*b)],
                    false,
                    [*mixed, *f, *b, *y],
                    *dt_bias,
                    *a_log,
                    *state,
                    (*heads, *head_dim, *norm_eps, *gate_floor),
                )?;
                Ok(())
            }
            Ssm::Mamba2 {
                xbc,
                dt,
                z,
                a_log,
                dt_bias,
                d,
                norm,
                eps,
                state,
                heads,
                groups,
                state_dim,
                y,
            } => {
                let chunked = !self.is_step_window();
                let m = crate::kernels_cuda::ssm::Mamba2 {
                    a_log: self.tensor(*a_log),
                    dt_bias: self.tensor(*dt_bias),
                    d: self.tensor(*d),
                    norm: self.tensor(*norm),
                    eps: *eps,
                    heads: *heads,
                    groups: *groups,
                };
                if !chunked && self.rs_buffered(*dt) {
                    return self.mamba2_carried(*xbc, *dt, *z, m, *state, *state_dim, *y);
                }
                if chunked && self.rs_extended() {
                    return self.mamba2_extended(
                        "ssm.mamba2",
                        *xbc,
                        *dt,
                        *z,
                        m,
                        *state,
                        *state_dim,
                        *y,
                    );
                }
                self.rs_move("ssm.mamba2", *dt, self.tensor(*dt))?;
                let dt_id = *dt;
                let (dt_t, z_t) = (self.tensor(*dt), self.tensor(*z));
                if !chunked {
                    let pool = one_token(self.recurrent_absolute(*state));
                    if Self::plain_state(&pool)
                        && pool.slab.dtype == dtype::Dtype::F32
                        && self.try_ssm_primitive(
                            "ssm.mamba2",
                            vec![
                                Some(*xbc),
                                Some(*dt),
                                Some(*z),
                                Some(*a_log),
                                Some(*dt_bias),
                                Some(*d),
                                Some(*norm),
                                Some(*state),
                            ],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(*heads),
                                poem_ir::BoundAttr::U32(*groups),
                                poem_ir::BoundAttr::U32(*state_dim),
                                poem_ir::BoundAttr::F32(*eps),
                                poem_ir::BoundAttr::Bool(false),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::Bool(pool.write_state),
                            ],
                            crate::plugins::PrimitiveMeta {
                                state_cache: Some(*state),
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                    return crate::kernels_cuda::ssm::mamba2(
                        self.ctx(),
                        self.tensor(*xbc),
                        dt_t,
                        z_t,
                        m,
                        &pool,
                        *state_dim,
                        &mut self.tensor(*y),
                    );
                }
                if self.recurrent_tail_absolute(*state).is_none() && self.rs_planes().is_none() {
                    let r_lanes = self.ragged_lanes(*xbc);
                    let r_q = self.ragged_q(*xbc);
                    if r_lanes.indptr.ptr == r_q.indptr.ptr
                        && r_lanes.indptr.dtype == dtype::Dtype::I32
                        && let Some(lanes) = r_lanes.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let pool = self.recurrent_absolute(*state);
                        if Self::plain_state(&pool)
                            && pool.slab.dtype == dtype::Dtype::F32
                            && self.try_ssm_primitive(
                                "ssm.mamba2",
                                vec![
                                    Some(*xbc),
                                    Some(*dt),
                                    Some(*z),
                                    Some(*a_log),
                                    Some(*dt_bias),
                                    Some(*d),
                                    Some(*norm),
                                    Some(*state),
                                ],
                                vec![Some(*y)],
                                vec![
                                    poem_ir::BoundAttr::U32(*heads),
                                    poem_ir::BoundAttr::U32(*groups),
                                    poem_ir::BoundAttr::U32(*state_dim),
                                    poem_ir::BoundAttr::F32(*eps),
                                    poem_ir::BoundAttr::Bool(true),
                                    poem_ir::BoundAttr::U32(lanes),
                                    poem_ir::BoundAttr::Bool(pool.write_state),
                                ],
                                crate::plugins::PrimitiveMeta {
                                    state_cache: Some(*state),
                                    ragged_slot: Some(*xbc),
                                    ..Default::default()
                                },
                            )?
                        {
                            return Ok(());
                        }
                    }
                }
                crate::kernels_cuda::ssm::mamba2_chunked(
                    self.ctx(),
                    self.ragged_lanes(*xbc),
                    dt_t,
                    z_t,
                    m,
                    &self.recurrent_absolute(*state),
                    self.recurrent_tail_absolute(*state).as_ref(),
                    *state_dim,
                    &mut self.tensor(*y),
                )?;
                self.mamba2_tail(
                    self.tensor(*xbc),
                    false,
                    [*xbc, dt_id],
                    m,
                    *state,
                    *state_dim,
                )?;
                Ok(())
            }
            Ssm::DynConv {
                x,
                coeff,
                base,
                side,
                taps,
                group,
                y,
            } => {
                {
                    let r_win = self.ragged(*x);
                    if r_win.indptr.dtype == dtype::Dtype::I32
                        && let Some(lanes) = r_win.indptr.rows.checked_sub(1)
                        && lanes > 0
                        && self.try_ssm_primitive(
                            "ssm.dyn_conv",
                            vec![Some(*x), Some(*coeff), Some(*base)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(*side),
                                poem_ir::BoundAttr::U32(*taps),
                                poem_ir::BoundAttr::U32(*group),
                                poem_ir::BoundAttr::U32(lanes),
                            ],
                            crate::plugins::PrimitiveMeta {
                                ragged_slot: Some(*x),
                                ragged_indptr_ptr: r_win.indptr.ptr,
                                ..Default::default()
                            },
                        )?
                    {
                        return Ok(());
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::ssm::dyn_conv(
                        self.ctx(),
                        self.ragged(*x),
                        self.tensor(*coeff),
                        self.tensor(*base),
                        *side,
                        *taps,
                        *group,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported { op: "ssm.dyn_conv" })
                }
            }
        }
    }
}

impl Run<'_> {
    /// The gate prep `gates` comes from: its `[b | a]`, `dt_bias` and
    /// `A_log`.
    fn gdn_gated(&self, gates: ValueId) -> Option<(ValueId, ValueId, ValueId)> {
        poem_ir::gdn_gates_of_slices(self.nodes(), self.values(), gates)
            .map(|(_, m)| (m.ba, m.dt_bias, m.a_log))
    }

    /// A gated-delta layer's buffered planes, as its kernels read them: the
    /// rows' `[b | a]` (a gated delta product's gates themselves, `ba`
    /// then naming them), keys and corrected values.
    pub(crate) fn gdn_planes(
        &self,
        op: &'static str,
        ba: ValueId,
        y: ValueId,
    ) -> Result<Vec<crate::store::rs::Plane>, crate::kernels_cuda::Error> {
        let corrected = self
            .rs_planes()
            .and_then(|planes| planes.corrected(y))
            .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!(
                    "the recurrence landing value {} keeps no corrected rows in its buffer, so \
                     a buffered row's step cannot be read back",
                    y.0
                ),
            })?;
        Ok(vec![self.rs_plane(op, ba)?, corrected.k, corrected.u])
    }

    /// The rows a chunked gated-delta step of a buffering fire lands past its
    /// lanes' commits, made ready for a later decode: their corrected values
    /// and keys into their buffer, from `qkv` and `gates` (the fire's own
    /// rows, or with `ext` its extended run's).
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_tail(
        &self,
        qkv: crate::kernels_cuda::Tensor,
        gates_rows: crate::kernels_cuda::Tensor,
        gates: ValueId,
        ext: bool,
        state: ValueId,
        (k_heads, v_heads, k_dim, v_dim): (u32, u32, u32, u32),
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.gated_delta_chunked";
        if self.rs_planes().is_none() {
            return Ok(());
        }
        let Some((ba, dt_bias, a_log)) = self.gdn_gated(gates) else {
            return Err(crate::kernels_cuda::Error::Backend {
                op: OP,
                detail: "a buffering fire's chunked recurrence whose gates no gate prep forms"
                    .to_string(),
            });
        };
        let pool = self.recurrent_absolute(state);
        let carry = self.rs_carry(OP, &self.gdn_planes(OP, ba, y)?, &pool)?;
        crate::kernels_cuda::ssm::gated_delta_tail(
            self.ctx(),
            qkv,
            gates_rows,
            self.tensor(dt_bias),
            self.tensor(a_log),
            &pool,
            self.rs_qo_indptr(),
            ext,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            &carry,
        )
    }

    /// The fire's beam group folds, every
    /// recurrent layer's, launched on the fire's stream ahead of its body: a
    /// fold reads only the rows earlier fires kept in their buffer, never
    /// this fire's, so each layer's state is folded before any of the
    /// fire's steps reads it, by stream order alone. Each layer's state once,
    /// whichever of its decode ops names it.
    pub(crate) fn fold_groups_ahead(&self) -> Result<(), crate::kernels_cuda::Error> {
        use poem_ir::Operation;
        let mut folded: Vec<ValueId> = Vec::new();
        let mut first = |state: ValueId| {
            let new = !folded.contains(&state);
            if new {
                folded.push(state);
            }
            new
        };
        for node in self.nodes() {
            // A regime split's twins name the same state; the fold reads the
            // twin this fire runs (the one whose values hold arena slots),
            // not the first one laid.
            if !self.runs_node(node) {
                continue;
            }
            match &node.op {
                Operation::Ssm(Ssm::CausalConv1d {
                    x,
                    state,
                    coeff: None,
                    conv_width,
                    dilation,
                    ..
                }) if self.rs_buffered(*x) && first(*state) => {
                    self.conv1d_group_fold(*x, *state, *conv_width, *dilation)?;
                }
                Operation::Gather(poem_ir::Gather::NgramIds { state, mults, .. })
                    if first(*state) =>
                {
                    self.ngram_group_fold(*state, mults.len())?;
                }
                Operation::Ssm(Ssm::GatedDelta {
                    gates,
                    state,
                    k_heads,
                    v_heads,
                    k_dim,
                    v_dim,
                    householder,
                    y,
                    ..
                }) if *householder > 1 && first(*state) => {
                    self.gated_delta_product_group_fold(
                        *gates,
                        *state,
                        (*k_heads, *v_heads, *k_dim, *v_dim, *householder),
                        *y,
                    )?;
                }
                Operation::Ssm(Ssm::GatedDelta {
                    gates,
                    state,
                    k_heads,
                    v_heads,
                    k_dim,
                    v_dim,
                    y,
                    ..
                }) if first(*state) => {
                    let gated = self.gdn_gated(*gates).ok_or_else(|| {
                        crate::kernels_cuda::Error::Backend {
                            op: "ssm.gated_delta",
                            detail: format!(
                                "a beam group's fold over a step whose gates (value {}) no gate \
                             prep forms, so its rows' gates cannot be read back",
                                gates.0
                            ),
                        }
                    })?;
                    self.gated_delta_group_fold(
                        gated,
                        *state,
                        (*k_heads, *v_heads, *k_dim, *v_dim),
                        *y,
                    )?;
                }
                Operation::Ssm(Ssm::Kda {
                    mixed,
                    f,
                    b,
                    dt_bias,
                    a_log,
                    state,
                    heads,
                    head_dim,
                    norm_eps,
                    gate_floor,
                    y,
                }) if first(*state) => {
                    const OP: &str = "ssm.kda";
                    let planes = self.rs_step_planes(OP, &[*f, *b], *mixed, Some(*y))?;
                    if let Some((carry, folds, groups)) = self.rs_group_folds(OP, &planes)? {
                        crate::kernels_cuda::ssm::kda_fold(
                            self.ctx(),
                            &one_token(self.recurrent_whole(*state)),
                            *heads,
                            *head_dim,
                            *norm_eps,
                            *gate_floor,
                            self.tensor(*dt_bias),
                            self.tensor(*a_log),
                            &carry,
                            folds,
                            groups,
                        )?;
                    }
                }
                Operation::Ssm(Ssm::Mamba2 {
                    xbc,
                    dt,
                    a_log,
                    dt_bias,
                    d,
                    norm,
                    eps,
                    state,
                    heads,
                    groups,
                    ..
                }) if first(*state) => {
                    const OP: &str = "ssm.mamba2";
                    let m = crate::kernels_cuda::ssm::Mamba2 {
                        a_log: self.tensor(*a_log),
                        dt_bias: self.tensor(*dt_bias),
                        d: self.tensor(*d),
                        norm: self.tensor(*norm),
                        eps: *eps,
                        heads: *heads,
                        groups: *groups,
                    };
                    let planes = self.rs_step_planes(OP, &[*dt], *xbc, None)?;
                    if let Some((carry, folds, count)) = self.rs_group_folds(OP, &planes)? {
                        crate::kernels_cuda::ssm::mamba2_fold(
                            self.ctx(),
                            &one_token(self.recurrent_whole(*state)),
                            m,
                            &carry,
                            folds,
                            count,
                        )?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The beam groups' folds of an n-gram window before the step reads it.
    fn ngram_group_fold(
        &self,
        state: ValueId,
        ngram: usize,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "gather.ngram_ids";
        let planes: Vec<_> = self.rs_window(OP, state)?.into_iter().collect();
        let Some((carry, folds, groups)) = self.rs_group_folds(OP, &planes)? else {
            return Ok(());
        };
        crate::kernels_cuda::gather::ngram_ids_fold(
            self.ctx(),
            &one_token(self.recurrent_whole(state)),
            u32::try_from(ngram).unwrap_or(u32::MAX).saturating_sub(1),
            &carry,
            folds,
            groups,
        )
    }

    /// The beam groups' conv window folds before the layer's step.
    pub(crate) fn conv1d_group_fold(
        &self,
        x: ValueId,
        state: ValueId,
        conv_width: u32,
        dilation: u32,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.causal_conv1d";
        let Some((carry, folds, groups)) = self.rs_group_folds(OP, &[self.rs_plane(OP, x)?])?
        else {
            return Ok(());
        };
        crate::kernels_cuda::ssm::conv1d_fold(
            self.ctx(),
            &one_token(self.recurrent_whole(state)),
            self.tensor(x).width,
            conv_width,
            dilation,
            &carry,
            folds,
            groups,
        )
    }

    /// The gated delta product (`householder` updates a row): a decode
    /// step's lanes a row each (a buffering fire's folding the rows each
    /// carries first), a prompt's lanes their rows in order, an extended
    /// run's lanes their carried rows then their own. Its buffered planes
    /// are the rows' gates, keys and corrected values.
    fn gated_delta_product(
        &self,
        qkv: ValueId,
        gates: ValueId,
        state: ValueId,
        dims: (u32, u32, u32, u32, u32),
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.gated_delta";
        let pool = self.recurrent_absolute(state);
        let carry = |pool: &crate::kernels_cuda::RecurrentPool| {
            if self.rs_planes().is_some() {
                self.rs_carry(OP, &self.gdn_planes(OP, gates, y)?, pool)
            } else {
                Ok(crate::kernels_cuda::ssm::Carry::NONE)
            }
        };
        if self.is_step_window() {
            let carry = carry(&pool)?;
            return crate::kernels_cuda::ssm::gated_delta_product(
                self.ctx(),
                self.tensor(qkv),
                self.tensor(gates),
                &pool,
                None,
                dims,
                &mut self.tensor(y),
                &carry,
                false,
            );
        }
        if self.rs_extended() {
            self.rs_begin();
            let qkv_ext = self.rs_ext_of(OP, qkv)?;
            let gates_ext = self.rs_extend(OP, gates, true)?;
            let csr = self.rs_ext_csr(OP)?;
            let mut y_ext = self.rs_out(OP, y)?;
            let carry = carry(&pool)?;
            crate::kernels_cuda::ssm::gated_delta_product(
                self.rs_ext_ctx(OP)?,
                qkv_ext,
                gates_ext,
                &pool,
                Some(csr),
                dims,
                &mut y_ext,
                &carry,
                true,
            )?;
            self.rs_land(OP, y_ext, y)?;
            self.rs_layer_done();
            return Ok(());
        }
        // The rows' gates land in their lanes' buffers; a lane cut at its
        // commit (`recurrent_tail_absolute`) is stepped whole, its state
        // stored at the cut.
        self.rs_move(OP, gates, self.tensor(gates))?;
        let carry = carry(&pool)?;
        let lanes = self.ragged_lanes(qkv);
        crate::kernels_cuda::ssm::gated_delta_product(
            self.ctx(),
            lanes.data,
            self.tensor(gates),
            &pool,
            Some(lanes.indptr),
            dims,
            &mut self.tensor(y),
            &carry,
            false,
        )
    }

    /// The beam groups' folds of a gated delta product's state before the
    /// layer's step.
    fn gated_delta_product_group_fold(
        &self,
        gates: ValueId,
        state: ValueId,
        dims: (u32, u32, u32, u32, u32),
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.gated_delta";
        let Some((carry, folds, groups)) =
            self.rs_group_folds(OP, &self.gdn_planes(OP, gates, y)?)?
        else {
            return Ok(());
        };
        crate::kernels_cuda::ssm::gated_delta_product_fold(
            self.ctx(),
            &one_token(self.recurrent_whole(state)),
            dims,
            &carry,
            folds,
            groups,
        )
    }

    /// The beam groups' gated-delta folds before the layer's step.
    pub(crate) fn gated_delta_group_fold(
        &self,
        (ba, dt_bias, a_log): (ValueId, ValueId, ValueId),
        state: ValueId,
        (k_heads, v_heads, k_dim, v_dim): (u32, u32, u32, u32),
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.gated_delta";
        let Some((carry, folds, groups)) = self.rs_group_folds(OP, &self.gdn_planes(OP, ba, y)?)?
        else {
            return Ok(());
        };
        crate::kernels_cuda::ssm::gated_delta_fold(
            self.ctx(),
            &one_token(self.recurrent_whole(state)),
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            self.tensor(dt_bias),
            self.tensor(a_log),
            &carry,
            folds,
            groups,
        )
    }

    /// A decode conv of a buffering fire: each lane's own row reads its
    /// window from the committed cells and its last carried rows
    /// ([`crate::kernels_cuda::ssm::Carry`]), and lands in its buffer the channels
    /// its recurrence reads a buffered row by (a gated-delta or KDA layer's
    /// keys, a Mamba-2 layer's `x | B`); a lone conv's outputs nothing
    /// reads.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_carried(
        &self,
        x: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        state: ValueId,
        conv_width: u32,
        dilation: u32,
        epilogue: poem_ir::ConvOut,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.causal_conv1d";
        let pool = self.recurrent_absolute(state);
        let x_plane = self.rs_plane(OP, x)?;
        let (planes, keys) = match self.rs_planes().and_then(|planes| planes.keys_of(y)) {
            Some((k_plane, k_off, k_len)) => (vec![x_plane, k_plane], Some((k_off, k_len))),
            None if self.rs_lone(x) => (vec![x_plane], None),
            None => {
                return Err(crate::kernels_cuda::Error::Backend {
                    op: OP,
                    detail: format!(
                        "the decode conv landing value {} feeds a recurrence that keeps none \
                         of its channels in its buffer, so a later step cannot read the row",
                        y.0
                    ),
                });
            }
        };
        let carry = self.rs_carry(OP, &planes, &pool)?;
        crate::kernels_cuda::ssm::causal_conv1d_carried(
            self.ctx(),
            self.tensor(x),
            self.tensor(weight),
            bias.map(|b| self.tensor(b)),
            &one_token(pool),
            conv_width,
            dilation,
            epilogue,
            &mut self.tensor(y),
            &carry,
            keys,
        )
    }

    /// A gated-delta decode step of a buffering fire, over each lane's
    /// buffered rows then its own: the rows' gates, keys and corrected values
    /// from their buffer, read as a linear attention.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_carried(
        &self,
        qkv: ValueId,
        gates: ValueId,
        (ba, dt_bias, a_log): (ValueId, ValueId, ValueId),
        state: ValueId,
        k_heads: u32,
        v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.gated_delta";
        let _ = (dt_bias, a_log);
        let pool = self.recurrent_absolute(state);
        let _ = qkv;
        let carry = self.rs_carry(OP, &self.gdn_planes(OP, ba, y)?, &pool)?;
        crate::kernels_cuda::ssm::gated_delta_carried(
            self.ctx(),
            self.tensor(qkv),
            self.tensor(gates),
            &one_token(pool),
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            &mut self.tensor(y),
            crate::kernels_cuda::ssm::GdnGated {
                ba: self.tensor(ba),
                dt_bias: self.tensor(dt_bias),
                a_log: self.tensor(a_log),
            },
            &carry,
        )
    }

    /// The buffered planes a KDA or Mamba-2 layer's kernels read: the
    /// planes of `reads` (its read values), then the conv output `conv_y`'s
    /// kept channels and, where the recurrence landing `y` keeps them, its
    /// corrected values.
    fn rs_step_planes(
        &self,
        op: &'static str,
        reads: &[ValueId],
        conv_y: ValueId,
        y: Option<ValueId>,
    ) -> Result<Vec<crate::store::rs::Plane>, crate::kernels_cuda::Error> {
        let missing = |what: &str, id: ValueId| crate::kernels_cuda::Error::Backend {
            op,
            detail: format!(
                "value {} keeps no {what} in its buffer, so a buffered row's step cannot be \
                 read back",
                id.0
            ),
        };
        let mut planes = reads
            .iter()
            .map(|&id| self.rs_plane(op, id))
            .collect::<Result<Vec<_>, _>>()?;
        let kept = self
            .rs_planes()
            .and_then(|planes| planes.keys_of(conv_y))
            .ok_or_else(|| missing("convolved channels", conv_y))?;
        planes.push(kept.0);
        if let Some(y) = y {
            let corrected = self
                .rs_planes()
                .and_then(|planes| planes.corrected(y))
                .ok_or_else(|| missing("corrected values", y))?;
            planes.push(corrected.u);
        }
        Ok(planes)
    }

    /// A KDA decode step of a buffering fire, over each lane's carried rows
    /// then its own: their forget and beta rows, keys and corrected values
    /// from their buffer, read as a linear attention.
    #[allow(clippy::too_many_arguments)]
    fn kda_carried(
        &self,
        mixed: ValueId,
        [f, b]: [ValueId; 2],
        dt_bias: ValueId,
        a_log: ValueId,
        state: ValueId,
        heads: u32,
        head_dim: u32,
        norm_eps: f32,
        gate_floor: f32,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.kda";
        let pool = self.recurrent_absolute(state);
        let planes = self.rs_step_planes(OP, &[f, b], mixed, Some(y))?;
        let carry = self.rs_carry(OP, &planes, &pool)?;
        crate::kernels_cuda::ssm::kda_carried(
            self.ctx(),
            self.tensor(mixed),
            self.tensor(f),
            self.tensor(b),
            self.tensor(dt_bias),
            self.tensor(a_log),
            &one_token(pool),
            heads,
            head_dim,
            norm_eps,
            gate_floor,
            &mut self.tensor(y),
            &carry,
        )
    }

    /// The rows a chunked KDA step of a buffering fire lands past its lanes'
    /// commits, made ready for a later decode: their keys and corrected
    /// values into their buffer, from `mixed`, `f` and `b` (the fire's own
    /// rows, or with `ext` its extended run's).
    #[allow(clippy::too_many_arguments)]
    fn kda_tail(
        &self,
        rows: [crate::kernels_cuda::Tensor; 3],
        ext: bool,
        [mixed, f, b, y]: [ValueId; 4],
        dt_bias: ValueId,
        a_log: ValueId,
        state: ValueId,
        (heads, head_dim, norm_eps, gate_floor): (u32, u32, f32, f32),
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.kda_chunked";
        if self.rs_planes().is_none() {
            return Ok(());
        }
        let pool = self.recurrent_absolute(state);
        let carry = self.rs_carry(
            OP,
            &self.rs_step_planes(OP, &[f, b], mixed, Some(y))?,
            &pool,
        )?;
        let [mixed_rows, f_rows, b_rows] = rows;
        crate::kernels_cuda::ssm::kda_tail(
            self.ctx(),
            mixed_rows,
            f_rows,
            b_rows,
            self.tensor(dt_bias),
            self.tensor(a_log),
            &pool,
            self.rs_qo_indptr(),
            ext,
            heads,
            head_dim,
            norm_eps,
            gate_floor,
            &carry,
        )
    }

    /// A Mamba-2 decode step of a buffering fire, over each lane's carried
    /// rows then its own: their step sizes and convolved `x | B` from their
    /// buffer, read as a linear attention.
    #[allow(clippy::too_many_arguments)]
    fn mamba2_carried(
        &self,
        xbc: ValueId,
        dt: ValueId,
        z: ValueId,
        m: crate::kernels_cuda::ssm::Mamba2,
        state: ValueId,
        state_dim: u32,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.mamba2";
        let pool = self.recurrent_absolute(state);
        let planes = self.rs_step_planes(OP, &[dt], xbc, None)?;
        let carry = self.rs_carry(OP, &planes, &pool)?;
        crate::kernels_cuda::ssm::mamba2_carried(
            self.ctx(),
            self.tensor(xbc),
            self.tensor(dt),
            self.tensor(z),
            m,
            &one_token(pool),
            state_dim,
            &mut self.tensor(y),
            &carry,
        )
    }

    /// The rows a chunked Mamba-2 step of a buffering fire lands past its
    /// lanes' commits, made ready for a later decode: their convolved
    /// `x | B` into their buffer, from `xbc_rows` (the fire's own rows, or
    /// with `ext` its extended run's).
    fn mamba2_tail(
        &self,
        xbc_rows: crate::kernels_cuda::Tensor,
        ext: bool,
        [xbc, dt]: [ValueId; 2],
        m: crate::kernels_cuda::ssm::Mamba2,
        state: ValueId,
        state_dim: u32,
    ) -> Result<(), crate::kernels_cuda::Error> {
        const OP: &str = "ssm.mamba2_chunked";
        if self.rs_planes().is_none() {
            return Ok(());
        }
        let pool = self.recurrent_absolute(state);
        let carry = self.rs_carry(OP, &self.rs_step_planes(OP, &[dt], xbc, None)?, &pool)?;
        crate::kernels_cuda::ssm::mamba2_tail(
            self.ctx(),
            xbc_rows,
            m,
            &pool,
            self.rs_qo_indptr(),
            ext,
            state_dim,
            &carry,
        )
    }

    /// ROCm's KDA decode step reads no buffered rows as a linear attention
    /// yet (its kernels re-step them from a carried scratch the buffer no
    /// longer lays): a buffering fire over a KDA layer is refused by name.
    ///
    /// ROCm's Mamba-2 decode step, as [`Run::kda_carried`]'s: unported.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_extended(
        &self,
        op: &'static str,
        x: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        state: ValueId,
        conv_width: u32,
        dilation: u32,
        epilogue: poem_ir::ConvOut,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let bias = bias.map(|b| self.tensor(b));
        self.rs_begin();
        // A conv no recurrence reads is a layer of its own.
        let lone = self.rs_lone(x);
        if lone {
            self.rs_begin_lone();
        }
        let x_ext = self.rs_extend(op, x, true)?;
        let csr = self.rs_ext_csr(op)?;
        let mut y_ext = self.rs_out(op, y)?;
        let tail = self.recurrent_tail_absolute(state);
        crate::kernels_cuda::ssm::causal_conv1d_chunked(
            self.rs_ext_ctx(op)?,
            RaggedTensor {
                data: x_ext,
                indptr: csr,
            },
            self.tensor(weight),
            bias,
            &self.recurrent_absolute(state),
            conv_width,
            dilation,
            epilogue,
            &mut y_ext,
        )?;
        if let Some(tail) = tail {
            crate::kernels_cuda::ssm::causal_conv1d_chunked(
                self.rs_ext_ctx(op)?,
                RaggedTensor {
                    data: x_ext,
                    indptr: csr,
                },
                self.tensor(weight),
                bias,
                &tail,
                conv_width,
                dilation,
                epilogue,
                &mut y_ext,
            )?;
        }
        self.rs_land(op, y_ext, y)?;
        if lone {
            self.rs_layer_done();
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gated_delta_extended(
        &self,
        op: &'static str,
        qkv: ValueId,
        z: ValueId,
        gates: ValueId,
        state: ValueId,
        k_heads: u32,
        v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        self.rs_begin();
        let qkv_ext = self.rs_ext_of(op, qkv)?;
        let gates_ext = match self.rs_ext_of(op, gates) {
            Ok(t) => t,
            Err(_) => {
                let (ba, dt_bias, a_log) =
                    self.gdn_gated(gates)
                        .ok_or_else(|| crate::kernels_cuda::Error::Backend {
                            op,
                            detail: format!(
                                "value {} was not landed extended and has no gdn_gates prep",
                                gates.0
                            ),
                        })?;
                let ba_ext = self.rs_extend(op, ba, true)?;
                let mut out = self.rs_out(op, gates)?;
                crate::kernels_cuda::ssm::gdn_gates(
                    self.rs_ext_ctx(op)?,
                    ba_ext,
                    self.tensor(dt_bias),
                    self.tensor(a_log),
                    &mut out,
                )?;
                out
            }
        };
        // `gated_delta_chunked` ignores `z`; avoid launching a dead `rs_ext_gather` per layer.
        let z_t = self.tensor(z);
        let csr = self.rs_ext_csr(op)?;
        let mut y_ext = self.rs_out(op, y)?;
        self.gated_delta_chunked_with_tail(
            self.rs_ext_ctx(op)?,
            RaggedTensor {
                data: qkv_ext,
                indptr: csr,
            },
            z_t,
            gates_ext,
            state,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            &mut y_ext,
        )?;
        self.gated_delta_tail(
            qkv_ext,
            gates_ext,
            gates,
            true,
            state,
            (k_heads, v_heads, k_dim, v_dim),
            y,
        )?;
        self.rs_land(op, y_ext, y)?;
        self.rs_layer_done();
        Ok(())
    }

    /// Runs `gated_delta_chunked` for both non-extended verify/replay and
    /// extended replay paths. Forces `fused_decay = true` (matching
    /// `gdn_step_carried`'s single-round FP32 state update and reduction order)
    /// for buffered/verify/replay passes (`rs_planes`, `commit_len`, `begin_at`,
    /// or short verify rows `<= 8`), leaving long plain prefills untouched.
    #[allow(clippy::too_many_arguments)]
    fn gated_delta_chunked_with_tail(
        &self,
        ctx: &crate::kernels_cuda::jit::Ctx,
        qkv: RaggedTensor,
        z: crate::kernels_cuda::Tensor,
        gates: crate::kernels_cuda::Tensor,
        state: ValueId,
        k_heads: u32,
        v_heads: u32,
        k_dim: u32,
        v_dim: u32,
        y: &mut crate::kernels_cuda::Tensor,
    ) -> Result<(), crate::kernels_cuda::Error> {
        let mut pool = self.recurrent_absolute(state);
        let tail_opt = self.recurrent_tail_absolute(state);
        let match_carried = self.rs_planes().is_some()
            || !pool.commit_len.is_absent()
            || !pool.begin_at.is_absent()
            || tail_opt.is_some()
            || y.rows <= 8;
        if match_carried {
            pool.fused_decay = true;
        }
        let tail = tail_opt.map(|mut t| {
            if match_carried {
                t.fused_decay = true;
            }
            t
        });
        // ROCm has no chunked gated-delta kernel.
        #[cfg(feature = "rocm")]
        {
            let _ = (
                ctx, qkv, z, gates, pool, tail, k_heads, v_heads, k_dim, v_dim, y,
            );
            Err(crate::kernels_cuda::Error::Unsupported {
                op: "ssm.gated_delta_chunked",
            })
        }
        #[cfg(not(feature = "rocm"))]
        crate::kernels_cuda::ssm::gated_delta_chunked_with_tail(
            ctx,
            qkv,
            z,
            gates,
            &pool,
            tail.as_ref(),
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            y,
        )
    }

    /// A Mamba-2 layer over extended rows: the conv landed `xbc`'s
    /// ([`Run::rs_ext_of`]), the step sizes replay from the buffer, the gate
    /// reads only the rows the fire lands.
    #[allow(clippy::too_many_arguments)]
    fn mamba2_extended(
        &self,
        op: &'static str,
        xbc: ValueId,
        dt: ValueId,
        z: ValueId,
        m: crate::kernels_cuda::ssm::Mamba2,
        state: ValueId,
        state_dim: u32,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        self.rs_begin();
        let xbc_ext = self.rs_ext_of(op, xbc)?;
        let dt_ext = self.rs_extend(op, dt, true)?;
        let z_ext = self.rs_extend(op, z, false)?;
        let csr = self.rs_ext_csr(op)?;
        let mut y_ext = self.rs_out(op, y)?;
        crate::kernels_cuda::ssm::mamba2_chunked(
            self.rs_ext_ctx(op)?,
            RaggedTensor {
                data: xbc_ext,
                indptr: csr,
            },
            dt_ext,
            z_ext,
            m,
            &self.recurrent_absolute(state),
            self.recurrent_tail_absolute(state).as_ref(),
            state_dim,
            &mut y_ext,
        )?;
        self.mamba2_tail(xbc_ext, true, [xbc, dt], m, state, state_dim)?;
        self.rs_land(op, y_ext, y)?;
        self.rs_layer_done();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_extended(
        &self,
        op: &'static str,
        mixed: ValueId,
        f: ValueId,
        b: ValueId,
        dt_bias: ValueId,
        a_log: ValueId,
        state: ValueId,
        heads: u32,
        head_dim: u32,
        norm_eps: f32,
        gate_floor: f32,
        y: ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        self.rs_begin();
        let mixed_ext = self.rs_ext_of(op, mixed)?;
        let f_ext = self.rs_extend(op, f, true)?;
        let b_ext = self.rs_extend(op, b, true)?;
        let csr = self.rs_ext_csr(op)?;
        let mut y_ext = self.rs_out(op, y)?;
        let tail = self.recurrent_tail_absolute(state);
        crate::kernels_cuda::ssm::kda_chunked(
            self.rs_ext_ctx(op)?,
            RaggedTensor {
                data: mixed_ext,
                indptr: csr,
            },
            f_ext,
            b_ext,
            self.tensor(dt_bias),
            self.tensor(a_log),
            &self.recurrent_absolute(state),
            heads,
            head_dim,
            norm_eps,
            gate_floor,
            &mut y_ext,
        )?;
        if let Some(tail) = tail {
            crate::kernels_cuda::ssm::kda_chunked(
                self.rs_ext_ctx(op)?,
                RaggedTensor {
                    data: mixed_ext,
                    indptr: csr,
                },
                f_ext,
                b_ext,
                self.tensor(dt_bias),
                self.tensor(a_log),
                &tail,
                heads,
                head_dim,
                norm_eps,
                gate_floor,
                &mut y_ext,
            )?;
        }
        self.kda_tail(
            [mixed_ext, f_ext, b_ext],
            true,
            [mixed, f, b, y],
            dt_bias,
            a_log,
            state,
            (heads, head_dim, norm_eps, gate_floor),
        )?;
        self.rs_land(op, y_ext, y)?;
        self.rs_layer_done();
        Ok(())
    }
}

/// The group folds a fire over `trace`'s recurrent steps can launch ahead
/// of its body ([`Run::fold_groups_ahead`]), each kind once: a load makes
/// their kernels before ready, since no arming fire carries a beam group's
/// fold.
pub(crate) fn group_folds(trace: &poem_ir::Trace) -> Vec<crate::kernels_cuda::ssm::FoldKernel> {
    use crate::kernels_cuda::ssm::FoldKernel;
    use poem_ir::Operation;
    let mut folds = Vec::new();
    let mut add = |fold: FoldKernel| {
        if !folds.contains(&fold) {
            folds.push(fold);
        }
    };
    if poem_compiler::rs::buffered_convs(trace, true)
        .next()
        .is_some()
    {
        add(FoldKernel::Conv1d);
    }
    for node in &trace.nodes {
        match &node.op {
            Operation::Gather(poem_ir::Gather::NgramIds { .. }) => add(FoldKernel::NgramIds),
            Operation::Ssm(Ssm::GatedDelta {
                state, householder, ..
            }) if *householder > 1 => {
                // A state row is a byte slab in the trace; its elements are
                // the row's dtype, the one the fold reads.
                let dtype = match trace.values.get(state.0 as usize) {
                    Some(poem_ir::ValueDecl {
                        def: poem_ir::Def::Cache(row),
                        ..
                    }) => match trace.caches.get(*row as usize) {
                        Some(poem_ir::CacheRow::State { dtype, .. }) => Some(*dtype),
                        _ => None,
                    },
                    Some(poem_ir::ValueDecl {
                        ty: poem_ir::Ty::Tensor { dtype, .. },
                        ..
                    }) => Some(*dtype),
                    _ => None,
                };
                if let Some(state) = dtype {
                    add(FoldKernel::GatedDeltaProduct { state });
                }
            }
            Operation::Ssm(Ssm::GatedDelta { .. }) => add(FoldKernel::GatedDelta),
            Operation::Ssm(Ssm::Kda { head_dim, .. }) => add(FoldKernel::Kda {
                head_dim: *head_dim,
            }),
            Operation::Ssm(Ssm::Mamba2 { z, heads, .. }) => {
                let head_dim = trace
                    .values
                    .get(z.0 as usize)
                    .and_then(|v| v.ty.static_width())
                    .and_then(|w| u32::try_from(w).ok())
                    .filter(|_| *heads > 0)
                    .map_or(64, |w| w / *heads);
                add(FoldKernel::Mamba2 { head_dim });
            }
            _ => {}
        }
    }
    folds
}
