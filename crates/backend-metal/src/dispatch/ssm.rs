use crate::kernels_metal::ssm;
use crate::run::Run;
use poem_exec::{DispatchSsm, KernelError};
use poem_ir::{Operands, Ssm};

impl DispatchSsm for Run<'_> {
    fn dispatch(&mut self, op: &Ssm) -> Result<(), KernelError> {
        self.ssm(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_ssm_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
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
        packs.try_dispatch_primitive(self, &call, 0).map_err(|e| {
            crate::kernels_metal::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    fn ssm_lanes(&self) -> Result<u32, crate::kernels_metal::Error> {
        Ok(self.qo_indptr()?.rows.saturating_sub(1))
    }

    /// Whether this fire buffers `x`, a recurrence input, in the rs list:
    /// a conv whose output no deferred recurrence reads commits as it runs.
    fn rs_buffers(&self, x: poem_ir::ValueId) -> bool {
        self.rs_seat()
            .is_some_and(|seat| seat.layout.in_of.contains_key(&x.0))
    }

    fn ssm(&mut self, op: &Ssm) -> Result<(), crate::kernels_metal::Error> {
        match op {
            // The gated delta product (several updates a row): a buffering
            // fire's extended rows, or the plain fire's decode step or
            // prompt.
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
            } if *householder > 1 => {
                let dims = (*k_heads, *v_heads, *k_dim, *v_dim, *householder);
                if let Some(seat) = self.rs_seat() {
                    return self
                        .gated_delta_product_committed(&seat, *qkv, *gates, *state, dims, *y);
                }
                let snaps = self.rs_snapshots(*state)?;
                let indptr = if self.is_step_window() && snaps.is_none() {
                    None
                } else {
                    Some(self.qo_indptr()?)
                };
                ssm::gated_delta_product(
                    self.ctx(),
                    self.tensor(*qkv)?,
                    indptr,
                    self.tensor(*gates)?,
                    &self.recurrent(*state)?,
                    dims,
                    self.tensor(*y)?,
                    snaps,
                )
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
                let snaps = self.rs_snapshots(*state)?;
                let seat = self.rs_seat();
                if snaps.is_none() && seat.is_none() {
                    let chunked = !self.is_step_window();
                    let lanes = if chunked { self.ssm_lanes()? } else { 0 };
                    if self.try_ssm_primitive(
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
                            poem_ir::BoundAttr::Bool(chunked),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::Bool(true),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                let m = ssm::Mamba2 {
                    a_log: self.tensor(*a_log)?,
                    dt_bias: self.tensor(*dt_bias)?,
                    d: self.tensor(*d)?,
                    norm: self.tensor(*norm)?,
                    eps: *eps,
                    heads: *heads,
                    groups: *groups,
                };
                if let Some(seat) = seat {
                    return self.mamba2_committed(
                        &seat,
                        (*xbc, *dt),
                        self.tensor(*z)?,
                        m,
                        (*state, *state_dim),
                        self.tensor(*y)?,
                    );
                }
                let (dt, z, y) = (self.tensor(*dt), self.tensor(*z), self.tensor(*y));
                if self.is_step_window() && snaps.is_none() {
                    return ssm::mamba2(
                        self.ctx(),
                        self.tensor(*xbc)?,
                        dt?,
                        z?,
                        m,
                        &self.recurrent(*state)?,
                        *state_dim,
                        y?,
                    );
                }
                ssm::mamba2_chunked(
                    self.ctx(),
                    self.ragged(*xbc)?,
                    dt?,
                    z?,
                    m,
                    &self.recurrent(*state)?,
                    *state_dim,
                    y?,
                    snaps,
                )
            }
            Ssm::CausalConv1d {
                x,
                weight,
                bias,
                state,
                coeff: None,
                conv_width,
                dilation,
                epilogue,
                y,
                ..
            } if self.rs_buffers(*x) => {
                let seat = self.rs_seat().expect("guarded");
                let conv = crate::rs::Convolved {
                    x: *x,
                    weight: self.tensor(*weight)?,
                    bias: bias.map(|bias| self.tensor(bias)).transpose()?,
                    state: *state,
                    conv_width: *conv_width,
                    dilation: *dilation,
                    epilogue: *epilogue,
                };
                self.rs_convolve(&seat, &conv, *y).map(|_| ())
            }
            Ssm::GatedDelta {
                qkv,
                z: _,
                gates,
                state,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                y,
                ..
            } if self.rs_seat().is_some() => {
                const OP: &str = "ssm.gated_delta_committed";
                let seat = self.rs_seat().expect("guarded");
                let ext_qkv = self.rs_ext_of(OP, &seat, *qkv)?;
                let prepped = seat.prepped.borrow_mut().remove(&gates.0);
                if let Some((ba, dt_bias, a_log)) = prepped
                    && ssm::gated_delta_verify_fits(*k_dim, *v_dim)
                {
                    let paged = seat.paged(self.handles(), ba);
                    let ba = match paged {
                        Some(_) => self.tensor(ba)?,
                        None => self.rs_extend(OP, &seat, ba)?,
                    };
                    // The corrected planes (keys, u) each own row lands:
                    // through the page table, or into the planes' scratch at
                    // its own row and scattered into the buffer after.
                    let in_of = |id: poem_ir::ValueId| seat.layout.in_of.get(&id.0).copied();
                    let planes = in_of(*qkv).zip(in_of(*y)).zip(in_of(*gates));
                    let corrected = match (planes, paged) {
                        (None, _) => None,
                        (Some(_), Some(_)) => seat
                            .paged(self.handles(), *qkv)
                            .zip(seat.paged(self.handles(), *y))
                            .zip(seat.paged(self.handles(), *gates))
                            .map(|((keys, u), scalars)| ssm::Corrected {
                                keys: keys.slab,
                                key_row_bytes: keys.row_bytes,
                                u: u.slab,
                                u_row_bytes: u.row_bytes,
                                scalars: scalars.slab,
                                scalars_row_bytes: scalars.row_bytes,
                            }),
                        (Some(((kp, up), sp)), None) => Some(ssm::Corrected {
                            keys: seat.plane(kp),
                            key_row_bytes: plane_row_bytes(&seat, kp, OP)?,
                            u: seat.plane(up),
                            u_row_bytes: plane_row_bytes(&seat, up, OP)?,
                            scalars: seat.plane(sp),
                            scalars_row_bytes: plane_row_bytes(&seat, sp, OP)?,
                        }),
                    };
                    // The beam groups' folds first:
                    // each group's state takes the rows its beams share
                    // before any of its lanes reads it.
                    if let Some(folds) = seat.folds {
                        let (Some(ba_paged), Some(corrected)) = (paged, corrected) else {
                            return Err(crate::kernels_metal::Error::Backend {
                                op: OP,
                                detail: "a beam group folds its shared rows before the step, and \
                                      the scan reads its rows through no page table and \
                                      corrected planes: a group fold reads them there"
                                    .to_string(),
                            });
                        };
                        ssm::gated_delta_group_fold(
                            self.ctx(),
                            folds,
                            self.window_lanes()?,
                            self.rs_committed(&seat, *state)?.slots,
                            (a_log, dt_bias),
                            ba_paged,
                            corrected,
                            &self.recurrent(*state)?,
                            (*k_heads, *v_heads, *k_dim, *v_dim),
                        )?;
                    }
                    // A decode window (a row of its own every lane, few
                    // carried) reads its carried rows as a linear attention.
                    if let (Some(ba_paged), Some(corrected)) = (paged, corrected)
                        && self.rs_snapshots(*state)?.is_none()
                        && self.carried_window(&seat)?
                    {
                        return self.rs_carried(
                            &seat,
                            ext_qkv,
                            *state,
                            &ssm::VerifyGates {
                                ba,
                                dt_bias,
                                a_log,
                                gates: self.tensor(*gates)?,
                            },
                            (ba_paged, corrected),
                            (*k_heads, *v_heads, *k_dim, *v_dim),
                            self.tensor(*y)?,
                        );
                    }
                    let scattered = planes.filter(|_| paged.is_none());
                    let landed = ssm::gated_delta_verify(
                        self.ctx(),
                        ext_qkv,
                        self.qo_indptr()?,
                        &self.rs_committed(&seat, *state)?,
                        &ssm::VerifyGates {
                            ba,
                            dt_bias,
                            a_log,
                            gates: self.tensor(*gates)?,
                        },
                        paged,
                        corrected,
                        &self.recurrent(*state)?,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        self.tensor(*y)?,
                        self.rs_snapshots(*state)?,
                    );
                    if let (Ok(()), Some(((kp, up), sp))) = (&landed, scattered) {
                        self.rs_scatter(OP, &seat, kp, seat.plane(kp))?;
                        self.rs_scatter(OP, &seat, up, seat.plane(up))?;
                        self.rs_scatter(OP, &seat, sp, seat.plane(sp))?;
                    }
                    landed?;
                    // A compact fire's decode lanes beside wider ones read
                    // their carried rows from their buffers as a decode
                    // window's do (the verify scan passed them over).
                    if let (Some(ba_paged), Some(corrected)) = (paged, corrected)
                        && self.window_has_compact_decode(&seat)
                    {
                        self.rs_carried(
                            &seat,
                            ext_qkv,
                            *state,
                            &ssm::VerifyGates {
                                ba,
                                dt_bias,
                                a_log,
                                gates: self.tensor(*gates)?,
                            },
                            (ba_paged, corrected),
                            (*k_heads, *v_heads, *k_dim, *v_dim),
                            self.tensor(*y)?,
                        )?;
                    }
                    return Ok(());
                }
                // Heads the verify scan does not stage take the gate prep
                // the verify scan would have folded in.
                if let Some(prep) = prepped {
                    self.rs_prep(&seat, prep, *gates)?;
                }
                let ext_gates = self.rs_ext_of(OP, &seat, *gates)?;
                let ext_y = self.rs_out(OP, &seat, *y)?;
                let dims = (*k_heads, *v_heads, *k_dim, *v_dim);
                let form = ssm::CommittedForm::of(self.tuning(), dims);
                let work = form.reads_work().then(|| seat.work());
                for group in self.work_groups(&seat, form.reads_work())? {
                    ssm::gated_delta_committed_landing(
                        self.ctx(),
                        self.tuning(),
                        form,
                        self.rows_on(ext_qkv, group.ext_rows)?,
                        group.indptr,
                        &group.committed(self.rs_committed(&seat, *state)?),
                        self.rows_on(ext_gates, group.ext_rows)?,
                        &self.recurrent(*state)?,
                        work,
                        dims,
                        self.rows_on(ext_y, group.ext_rows)?,
                        group.snapshots(self.rs_snapshots(*state)?),
                    )?;
                }
                self.rs_land(OP, &seat, ext_y, *y)
            }
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                coeff: None,
                conv_width,
                dilation,
                epilogue: poem_ir::ConvOut::Silu,
                y,
                bias,
            } => {
                let snaps = self.rs_snapshots(*state)?;
                if snaps.is_none() {
                    let chunked = !self.is_step_window();
                    let lanes = if chunked { self.ssm_lanes()? } else { 0 };
                    let x_w = self.tensor(*x)?.width;
                    if self.try_ssm_primitive(
                        "ssm.causal_conv1d",
                        vec![Some(*x), Some(*weight), *bias, None, Some(*state)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*conv_width),
                            poem_ir::BoundAttr::U32(*dilation),
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(chunked),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::U32(x_w),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(false),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                if self.is_step_window() && snaps.is_none() {
                    ssm::causal_conv1d(
                        self.ctx(),
                        self.tensor(*x)?,
                        self.tensor(*weight)?,
                        bias.map(|b| self.tensor(b)).transpose()?,
                        &self.recurrent(*state)?,
                        *conv_width,
                        *dilation,
                        self.tensor(*y)?,
                    )
                } else {
                    ssm::causal_conv1d_chunked_landing(
                        self.ctx(),
                        self.ragged(*x)?,
                        self.tensor(*weight)?,
                        bias.map(|b| self.tensor(b)).transpose()?,
                        &self.recurrent(*state)?,
                        *conv_width,
                        *dilation,
                        self.tensor(*y)?,
                        snaps,
                    )
                }
            }
            Ssm::CausalConv1d {
                x,
                weight,
                bias: None,
                state,
                coeff,
                conv_width,
                dilation: 1,
                epilogue: epilogue @ (poem_ir::ConvOut::Residual | poem_ir::ConvOut::Plain),
                y,
            } => {
                let adds_input = *epilogue == poem_ir::ConvOut::Residual;
                let snaps = self.rs_snapshots(*state)?;
                if snaps.is_none() {
                    let chunked = !self.is_step_window();
                    let lanes = if chunked { self.ssm_lanes()? } else { 0 };
                    let x_w = self.tensor(*x)?.width;
                    if self.try_ssm_primitive(
                        "ssm.causal_conv1d",
                        vec![Some(*x), Some(*weight), None, *coeff, Some(*state)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*conv_width),
                            poem_ir::BoundAttr::U32(1),
                            poem_ir::BoundAttr::Bool(adds_input),
                            poem_ir::BoundAttr::Bool(chunked),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::U32(x_w),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(!adds_input),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                let coeff = coeff.map(|k| self.tensor(k)).transpose()?;
                if self.is_step_window() && snaps.is_none() {
                    ssm::short_conv(
                        self.ctx(),
                        self.tensor(*x)?,
                        self.tensor(*weight)?,
                        coeff,
                        &self.recurrent(*state)?,
                        *conv_width,
                        adds_input,
                        self.tensor(*y)?,
                    )
                } else {
                    ssm::short_conv_chunked(
                        self.ctx(),
                        self.ragged(*x)?,
                        self.tensor(*weight)?,
                        coeff,
                        &self.recurrent(*state)?,
                        *conv_width,
                        adds_input,
                        self.tensor(*y)?,
                        snaps,
                    )
                }
            }
            Ssm::CausalConv1d { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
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
                // The convolved rows' projections on the register tile read
                // their input table as the convolution lays it.
                let producer = self.producer_table(*y)?;
                if producer.is_none() {
                    let lanes = self.ssm_lanes()?;
                    if self.try_ssm_primitive(
                        "ssm.dyn_conv",
                        vec![Some(*x), Some(*coeff), Some(*base)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*side),
                            poem_ir::BoundAttr::U32(*taps),
                            poem_ir::BoundAttr::U32(*group),
                            poem_ir::BoundAttr::U32(lanes),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                let (x, coeff, base, out) = (
                    self.ragged(*x),
                    self.tensor(*coeff),
                    self.tensor(*base),
                    self.tensor(*y),
                );
                match producer {
                    Some((table, counters)) => ssm::dyn_conv::block_dyn_conv_table(
                        self.ctx(),
                        x?,
                        coeff?,
                        base?,
                        *side,
                        *taps,
                        *group,
                        out?,
                        table,
                        counters,
                    ),
                    None => ssm::dyn_conv::block_dyn_conv(
                        self.ctx(),
                        x?,
                        coeff?,
                        base?,
                        *side,
                        *taps,
                        *group,
                        out?,
                    ),
                }
            }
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
                let snaps = self.rs_snapshots(*state)?;
                if snaps.is_none() {
                    let chunked = !self.is_step_window();
                    let lanes = if chunked { self.ssm_lanes()? } else { 0 };
                    let qkv_rows = self.tensor(*qkv)?.rows;
                    if !ssm::gated_delta_uses_fast_scan(
                        self.tuning(),
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        qkv_rows,
                        lanes,
                        chunked,
                    ) && self.try_ssm_primitive(
                        "ssm.gated_delta",
                        vec![Some(*qkv), Some(*gates), Some(*state)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*k_heads),
                            poem_ir::BoundAttr::U32(*v_heads),
                            poem_ir::BoundAttr::U32(*k_dim),
                            poem_ir::BoundAttr::U32(*v_dim),
                            poem_ir::BoundAttr::F32(1.0 / (*k_dim as f32).sqrt()),
                            poem_ir::BoundAttr::Bool(chunked),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(true),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                if self.is_step_window() && snaps.is_none() {
                    ssm::gated_delta(
                        self.ctx(),
                        self.tuning(),
                        self.tensor(*qkv)?,
                        self.tensor(*z)?,
                        self.tensor(*gates)?,
                        &self.recurrent(*state)?,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        self.tensor(*y)?,
                    )
                } else {
                    ssm::gated_delta_chunked_landing(
                        self.ctx(),
                        self.tuning(),
                        self.ragged(*qkv)?,
                        self.tensor(*z)?,
                        self.tensor(*gates)?,
                        &self.recurrent(*state)?,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        self.tensor(*y)?,
                        snaps,
                    )
                }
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
            } if self.rs_seat().is_some() => {
                const OP: &str = "ssm.kda_committed";
                let seat = self.rs_seat().expect("guarded");
                let ext_mixed = self.rs_ext_of(OP, &seat, *mixed)?;
                let ext_f = self.rs_extend(OP, &seat, *f)?;
                let ext_b = self.rs_extend(OP, &seat, *b)?;
                // The beam groups' folds first: each group's state takes the
                // rows its beams share before any of its lanes reads it.
                if let Some(folds) = seat.folds {
                    let paged = |id: poem_ir::ValueId| {
                        seat.paged(self.handles(), id).ok_or_else(|| {
                            crate::kernels_metal::Error::Backend {
                                op: OP,
                                detail: "a beam group folds rows it reads through no page table"
                                    .to_string(),
                            }
                        })
                    };
                    ssm::kda_group_fold(
                        self.ctx(),
                        folds,
                        self.window_lanes()?,
                        self.rs_committed(&seat, *state)?.slots,
                        [paged(*f)?, paged(*mixed)?, paged(*y)?],
                        self.tensor(*dt_bias)?,
                        self.tensor(*a_log)?,
                        &self.recurrent(*state)?,
                        (*heads, *head_dim),
                        *norm_eps,
                        *gate_floor,
                    )?;
                }
                let plane = |id: poem_ir::ValueId| {
                    seat.layout.in_of.get(&id.0).copied().ok_or_else(|| {
                        crate::kernels_metal::Error::Backend {
                            op: OP,
                            detail: format!(
                                "value {} keeps no plane in this load's rs buffer",
                                id.0
                            ),
                        }
                    })
                };
                let (keys_plane, u_plane) = (plane(*mixed)?, plane(*y)?);
                let planes = ssm::ProductPlanes {
                    keys: seat.plane(keys_plane),
                    u: seat.plane(u_plane),
                };
                let ext_y = self.rs_out(OP, &seat, *y)?;
                // Its kernel holds each lane's state in the work area.
                let work = seat.work();
                for group in self.work_groups(&seat, true)? {
                    ssm::kda_committed(
                        self.ctx(),
                        self.rows_on(ext_mixed, group.ext_rows)?,
                        group.indptr,
                        &group.committed(self.rs_committed(&seat, *state)?),
                        self.rows_on(ext_f, group.ext_rows)?,
                        self.rows_on(ext_b, group.ext_rows)?,
                        self.tensor(*dt_bias)?,
                        self.tensor(*a_log)?,
                        &self.recurrent(*state)?,
                        work,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        self.rows_on(ext_y, group.ext_rows)?,
                        planes,
                    )?;
                }
                self.rs_scatter(OP, &seat, keys_plane, planes.keys)?;
                self.rs_scatter(OP, &seat, u_plane, planes.u)?;
                self.rs_land(OP, &seat, ext_y, *y)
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
                let chunked = !self.is_step_window();
                let lanes = if chunked { self.ssm_lanes()? } else { 0 };
                if self.try_ssm_primitive(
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
                        poem_ir::BoundAttr::Bool(chunked),
                        poem_ir::BoundAttr::U32(lanes),
                        poem_ir::BoundAttr::Bool(true),
                    ],
                )? {
                    return Ok(());
                }
                if self.is_step_window() {
                    ssm::kda_step(
                        self.ctx(),
                        self.tensor(*mixed)?,
                        self.tensor(*f)?,
                        self.tensor(*b)?,
                        self.tensor(*dt_bias)?,
                        self.tensor(*a_log)?,
                        &self.recurrent(*state)?,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        self.tensor(*y)?,
                    )
                } else {
                    ssm::kda_chunked(
                        self.ctx(),
                        self.ragged(*mixed)?,
                        self.tensor(*f)?,
                        self.tensor(*b)?,
                        self.tensor(*dt_bias)?,
                        self.tensor(*a_log)?,
                        &self.recurrent(*state)?,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        self.tensor(*y)?,
                    )
                }
            }
        }
    }
}

/// A buffered plane's bytes a token, as the kernels take it.
fn plane_row_bytes(
    seat: &crate::rs::Seat,
    plane: usize,
    op: &'static str,
) -> Result<u32, crate::kernels_metal::Error> {
    u32::try_from(seat.layout.planes[plane].row_bytes).map_err(|_| {
        crate::kernels_metal::Error::Backend {
            op,
            detail: "a buffered plane's row is past a u32 of bytes".to_string(),
        }
    })
}

impl crate::run::Run<'_> {
    /// The gated delta product (several updates a row) of a buffering fire:
    /// the beam groups' folds first, from their rows' buffered gates, keys
    /// and `u`; then each lane's carried rows (re-stepped from the conv's
    /// extended rows and their buffered gates) and its own, the state
    /// committed at each lane's commit; the own rows' keys and `u` scattered
    /// into their buffer, their outputs landed.
    fn gated_delta_product_committed(
        &self,
        seat: &crate::rs::Seat,
        qkv: poem_ir::ValueId,
        gates: poem_ir::ValueId,
        state: poem_ir::ValueId,
        dims: (u32, u32, u32, u32, u32),
        y: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_metal::Error> {
        const OP: &str = "ssm.gated_delta_committed";
        let missing = |what: &str, id: poem_ir::ValueId| crate::kernels_metal::Error::Backend {
            op: OP,
            detail: format!(
                "the gated delta product's {what} (value {}) keep no plane in this load's rs \
                 buffer, so a buffered row cannot be read back",
                id.0
            ),
        };
        let in_of = |id: poem_ir::ValueId| seat.layout.in_of.get(&id.0).copied();
        let keys_plane = in_of(qkv).ok_or_else(|| missing("keys", qkv))?;
        let u_plane = in_of(y).ok_or_else(|| missing("corrected values", y))?;
        let ext_qkv = self.rs_ext_of(OP, seat, qkv)?;
        let ext_gates = self.rs_extend(OP, seat, gates)?;
        // The beam groups' folds first: each group's state takes the rows
        // its beams share before any of its lanes reads it.
        if let Some(folds) = seat.folds {
            let paged = |id| seat.paged(self.handles(), id);
            let (Some(g), Some(k), Some(u)) = (paged(gates), paged(qkv), paged(y)) else {
                return Err(crate::kernels_metal::Error::Backend {
                    op: OP,
                    detail: "a beam group folds its shared rows before the step, and the \
                             product reads its rows through no page table: a group fold reads \
                             them there"
                        .to_string(),
                });
            };
            ssm::gated_delta_product_group_fold(
                self.ctx(),
                folds,
                self.window_lanes()?,
                self.rs_committed(seat, state)?.slots,
                [g, k, u],
                &self.recurrent(state)?,
                dims,
            )?;
        }
        let ext_y = self.rs_out(OP, seat, y)?;
        let planes = ssm::ProductPlanes {
            keys: seat.plane(keys_plane),
            u: seat.plane(u_plane),
        };
        ssm::gated_delta_product_committed(
            self.ctx(),
            ext_qkv,
            self.qo_indptr()?,
            &self.rs_committed(seat, state)?,
            ext_gates,
            &self.recurrent(state)?,
            dims,
            ext_y,
            planes,
            self.rs_snapshots(state)?,
        )?;
        self.rs_scatter(OP, seat, keys_plane, planes.keys)?;
        self.rs_scatter(OP, seat, u_plane, planes.u)?;
        self.rs_land(OP, seat, ext_y, y)
    }

    /// Mamba-2 over a buffering fire's extended rows: each lane's carried
    /// rows re-stepped from their convolved input and buffered step sizes
    /// ahead of its own.
    fn mamba2_committed(
        &self,
        seat: &crate::rs::Seat,
        (xbc, dt): (poem_ir::ValueId, poem_ir::ValueId),
        z: crate::kernels_metal::Tensor,
        m: ssm::Mamba2,
        (state, state_dim): (poem_ir::ValueId, u32),
        y: crate::kernels_metal::Tensor,
    ) -> Result<(), crate::kernels_metal::Error> {
        const OP: &str = "ssm.mamba2_committed";
        let failed = |detail: String| crate::kernels_metal::Error::Backend { op: OP, detail };
        let plane = seat.layout.in_of.get(&xbc.0).copied().ok_or_else(|| {
            failed(format!(
                "value {} keeps no plane in this load's rs buffer",
                xbc.0
            ))
        })?;
        let ext_xbc = self.rs_ext_of(OP, seat, xbc)?;
        let ext_dt = self.rs_extend(OP, seat, dt)?;
        // The beam groups' folds first: each group's state takes the rows
        // its beams share before any of its lanes reads it.
        if let Some(folds) = seat.folds {
            let paged = |id| {
                seat.paged(self.handles(), id).ok_or_else(|| {
                    failed("a beam group folds rows it reads through no page table".to_string())
                })
            };
            ssm::mamba2_group_fold(
                self.ctx(),
                folds,
                self.window_lanes()?,
                self.rs_committed(seat, state)?.slots,
                [paged(xbc)?, paged(dt)?],
                m,
                &self.recurrent(state)?,
                y.width.checked_div(m.heads).unwrap_or(0),
            )?;
        }
        let xb = seat.plane(plane);
        ssm::mamba2_committed(
            self.ctx(),
            ext_xbc,
            self.qo_indptr()?,
            &self.rs_committed(seat, state)?,
            ext_dt,
            z,
            m,
            &self.recurrent(state)?,
            state_dim,
            y,
            xb,
            self.rs_snapshots(state)?,
        )?;
        self.rs_scatter(OP, seat, plane, xb)
    }

    /// The carried scan ([`ssm::gated_delta_carried`]) over the window's
    /// lanes: in the groups the seat's work area holds where it reads the
    /// area ([`Self::work_groups`]), else in one launch.
    #[allow(clippy::too_many_arguments)]
    fn rs_carried(
        &self,
        seat: &crate::rs::Seat,
        ext_qkv: crate::kernels_metal::Tensor,
        state: poem_ir::ValueId,
        gates: &ssm::VerifyGates,
        (ba_paged, corrected): (ssm::Paged, ssm::Corrected),
        (k_heads, v_heads, k_dim, v_dim): (u32, u32, u32, u32),
        y: crate::kernels_metal::Tensor,
    ) -> Result<(), crate::kernels_metal::Error> {
        let table = self.dots_table(seat, k_heads)?;
        let lanes = self.window_lanes()?.1;
        let form = ssm::CarriedForm::of(self.tuning(), lanes, k_heads, v_heads, table);
        let work = form.reads_work().then(|| seat.work());
        for group in self.work_groups(seat, form.reads_work())? {
            ssm::gated_delta_carried(
                self.ctx(),
                self.rows_on(ext_qkv, group.ext_rows)?,
                group.indptr,
                &group.committed(self.rs_committed(seat, state)?),
                gates,
                ba_paged,
                corrected,
                &self.recurrent(state)?,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                y,
                table,
                form,
                work,
            )?;
        }
        Ok(())
    }

    /// The per-head table a carried window's scan reads (`ssm::DotsTable`),
    /// in the seat's work area.
    pub(crate) fn dots_table(
        &self,
        seat: &crate::rs::Seat,
        k_heads: u32,
    ) -> Result<ssm::DotsTable, crate::kernels_metal::Error> {
        let lane0 = self.window()?.span.lane_offset as usize;
        let lanes = self.qo_indptr_host()?.len().saturating_sub(1);
        let max_rep = seat
            .lanes
            .iter()
            .skip(lane0)
            .take(lanes)
            .map(|plan| plan.replay)
            .max()
            .unwrap_or(0);
        // The table holds as many rows as the seat's work area gives a lane
        // and key head; a lane carrying more (a beam whose lineages stay
        // apart, a long run-ahead) is served all the same: the scan makes
        // each chunk's reductions itself (`ssm::DotsTable::fits`).
        let rows = u32::try_from(seat.layout.work_elems * 4 / 16 / u64::from(k_heads.max(1)))
            .unwrap_or(u32::MAX);
        Ok(ssm::DotsTable { rows, max_rep })
    }

    /// Whether a lane of this window takes fewer extended rows than it
    /// carries: a compact fire's decode lane, which the carried scan reads.
    pub(crate) fn window_has_compact_decode(&self, seat: &crate::rs::Seat) -> bool {
        let Ok((lane0, lanes)) = self.window_lanes() else {
            return false;
        };
        (lane0..lane0.saturating_add(lanes)).any(|lane| {
            let lane = lane as usize;
            match (seat.ext_replay.get(lane), seat.lanes.get(lane)) {
                (Some(&ext), Some(plan)) => ext < plan.replay,
                _ => false,
            }
        })
    }

    /// This window's first lane and its lane count: the lanes its
    /// recurrent ops run.
    pub(crate) fn window_lanes(&self) -> crate::run::Ran<(u32, u32)> {
        let lanes = self.qo_indptr_host()?.len().saturating_sub(1);
        Ok((
            self.window()?.span.lane_offset,
            u32::try_from(lanes).unwrap_or(u32::MAX),
        ))
    }

    /// Whether this window's lanes each run one row of their own over their
    /// carried rows (any number of them): a decode step the carried scan
    /// serves.
    pub(crate) fn carried_window(&self, seat: &crate::rs::Seat) -> crate::run::Ran<bool> {
        let indptr = self.qo_indptr_host()?;
        let lane0 = self.window()?.span.lane_offset as usize;
        Ok(indptr
            .windows(2)
            .enumerate()
            .all(|(r, pair)| pair[1] - pair[0] == 1 && seat.lanes.get(lane0 + r).is_some()))
    }
}
