use crate::backend::{Buffer as _, GpuApi, Tactics as _};
use crate::kernels_slang::ssm::{
    StatePool, conv1d, dyn_conv, gdn_prep, gdn_recurrent, kda, mamba2,
};
use crate::run::Run;
use poem_exec::{DispatchSsm, KernelError};
use poem_ir::{Operands, Ssm, ValueId};

impl<B: GpuApi> DispatchSsm for Run<'_, B> {
    fn dispatch(&mut self, op: &Ssm) -> Result<(), KernelError> {
        self.ssm(op).map_err(crate::error::kernel)
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn try_ssm_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<ValueId>>,
        outs: Vec<Option<ValueId>>,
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

    pub(super) fn state_pool(&self, id: ValueId) -> StatePool {
        let pool = self.recurrent(id);
        StatePool {
            bank: pool.state,
            slots: pool.slots,
            pool: pool.pool,
            origin: pool.origin,
            slot_stride: pool.slot_stride,
            pieces: pool.pieces,
            piece_first: pool.piece_first,
            piece_atoms: pool.piece_atoms,
            snapshots: self.rs_snapshots(),
        }
    }

    /// A committed scan's dispatches over the window's lanes, as many lanes
    /// each as the work plane holds: each one's CSR from its first lane,
    /// its lanes' tables and snapshots from it, and the extended row its
    /// first lane's rows start at (the rows the lanes before it replay
    /// ahead of theirs).
    fn committed_batches(
        &self,
        seat: &crate::rs::Seat,
        state: ValueId,
    ) -> Vec<(
        crate::kernels_slang::ssm::Csr,
        crate::kernels_slang::ssm::Committed,
        StatePool,
        u32,
    )> {
        let csr = self.csr();
        let committed = self.rs_committed(seat);
        let batch = seat.work.rows.max(1);
        let mut out = Vec::new();
        let (mut first, mut row0) = (0u32, 0u32);
        while first < csr.lanes {
            let lanes = batch.min(csr.lanes - first);
            out.push((
                crate::kernels_slang::ssm::Csr {
                    at: csr.at + first,
                    lanes,
                    ..csr
                },
                crate::kernels_slang::ssm::Committed {
                    lane0: committed.lane0 + first,
                    ..committed
                },
                {
                    let pool = self.state_pool(state);
                    StatePool {
                        snapshots: pool.snapshots.map(|snaps| {
                            crate::kernels_slang::ssm::Snapshots {
                                lane0: snaps.lane0 + first,
                                ..snaps
                            }
                        }),
                        ..pool
                    }
                },
                row0,
            ));
            for lane in first..first + lanes {
                row0 += seat
                    .lanes
                    .get((committed.lane0 + lane) as usize)
                    .map_or(0, |plan| plan.replay);
            }
            first += lanes;
        }
        out
    }

    fn slang_of(&self, id: ValueId) -> crate::kernels_slang::Tensor {
        self.tensor(id)
    }

    /// The seat of a buffering fire whose window carries its lanes' buffered
    /// rows in its decode steps' own kernels.
    fn rs_carrying(&self) -> Option<std::sync::Arc<crate::rs::Seat>> {
        self.rs_seat()
            .filter(|seat| seat.carries(self.window().span.lane_offset))
    }

    /// The seat of a buffering fire whose window replays its lanes'
    /// buffered rows through the extended run.
    fn rs_extending(&self) -> Option<std::sync::Arc<crate::rs::Seat>> {
        self.rs_seat()
            .filter(|seat| !seat.carries(self.window().span.lane_offset))
    }

    /// The state cache row value `id` reads.
    fn state_cache(
        &self,
        op: &'static str,
        id: ValueId,
    ) -> Result<u32, crate::kernels_slang::Error> {
        match self.values().get(id.0 as usize).map(|decl| &decl.def) {
            Some(poem_ir::Def::Cache(row)) => Ok(*row),
            _ => Err(crate::kernels_slang::Error::Backend {
                op,
                detail: format!(
                    "value {} is read as a recurrent state and is no cache row",
                    id.0
                ),
            }),
        }
    }

    /// The staged rs table and plane `role` of the recurrence keeping
    /// `state`, as this window's decode step reads them.
    fn carried(
        &self,
        op: &'static str,
        seat: &crate::rs::Seat,
        state: ValueId,
        role: crate::rs::Role,
    ) -> Result<
        (
            crate::kernels_slang::ssm::Carry,
            crate::kernels_slang::ssm::CarryPlane,
        ),
        crate::kernels_slang::Error,
    > {
        let fault = |fault: crate::error::Fault| crate::kernels_slang::Error::Backend {
            op,
            detail: fault.to_string(),
        };
        let pool = self.state_pool(state);
        // One pool, whatever handles each was bound under.
        let same = |a: u32, b: u32| {
            a == b
                || match (self.handles().get(a), self.handles().get(b)) {
                    (Some(a), Some(b)) => {
                        a.buffer().slab_id() == b.buffer().slab_id() && a.offset() == b.offset()
                    }
                    _ => false,
                }
        };
        if pool.pool.words != seat.pool.words
            || !pool
                .pool
                .bufs
                .iter()
                .zip(&seat.pool.bufs)
                .all(|(&a, &b)| same(a, b))
        {
            return Err(crate::kernels_slang::Error::Backend {
                op,
                detail: "the state and the rs list lie in different pools, and a carried step \
                         addresses both by the state's"
                    .to_string(),
            });
        }
        let carry = seat.carry(self.window().span.lane_offset).map_err(fault)?;
        let plane = seat
            .carry_plane(self.state_cache(op, state)?, role)
            .map_err(fault)?;
        Ok((carry, plane))
    }

    /// A beam group's folds (`BEAM-PAGE-LISTS.md` §11.3) of the recurrence
    /// a carried step of `op` reads, ahead of it: `fold(count, carry)` over
    /// the fire's folds where it stages any. A naming walk names the fold
    /// twin as a way the host may go before the step.
    fn group_folds(
        &self,
        op: &'static str,
        seat: &crate::rs::Seat,
        fold: impl FnOnce(
            u32,
            &crate::kernels_slang::ssm::Carry,
        ) -> Result<(), crate::kernels_slang::Error>,
    ) -> Result<(), crate::kernels_slang::Error> {
        let fault = |fault: crate::error::Fault| crate::kernels_slang::Error::Backend {
            op,
            detail: fault.to_string(),
        };
        if let Some(naming) = self.ctx.naming() {
            // Either way: no fold, or one before the step.
            let carry = seat.carry(self.window().span.lane_offset).map_err(fault)?;
            naming.fork();
            naming.or();
            let named = fold(1, &carry);
            naming.join();
            return named;
        }
        let Some(folds) = seat.folds else {
            return Ok(());
        };
        // A window runs the folds of the groups whose first lane it holds,
        // ahead of its step: each group's once a fire.
        let span = self.window().span;
        let window = span.lane_offset..span.lane_offset + span.lanes;
        let from = seat.fold_lanes.partition_point(|&lane| lane < window.start);
        let to = seat.fold_lanes.partition_point(|&lane| lane < window.end);
        if to <= from {
            return Ok(());
        }
        let carry = seat
            .fold_carry(&folds, u32::try_from(from).unwrap_or(u32::MAX))
            .map_err(fault)?;
        fold(u32::try_from(to - from).unwrap_or(u32::MAX), &carry)
    }

    /// The gate prep `gates` comes from: its `[b | a]`, `dt_bias` and
    /// `A_log`.
    fn gdn_gated(
        &self,
        op: &'static str,
        gates: ValueId,
    ) -> Result<gdn_recurrent::Gated, crate::kernels_slang::Error> {
        match poem_ir::gdn_gates_of_slices(self.nodes(), self.values(), gates) {
            Some((_, m)) => Ok(gdn_recurrent::Gated {
                ba: self.attended(m.ba),
                dt_bias: self.slang_of(m.dt_bias),
                a_log: self.slang_of(m.a_log),
            }),
            None => Err(crate::kernels_slang::Error::Backend {
                op,
                detail: format!(
                    "the gates value {} no gate prep forms, which a carried step forms its \
                     buffered rows' gates as",
                    gates.0
                ),
            }),
        }
    }

    /// The gates a committed delta scan reads over its extended rows, formed
    /// here from the gate prep `gates` comes from: its `[b | a]` extended by
    /// the lane's buffered rows (the Ba plane, which this extension also
    /// lays the fire's own rows in), as the carried step forms its buffered
    /// rows' gates. `fused.gdn_gates` writes the fire's own rows only,
    /// whichever kernel runs it; no op lands the gates extended.
    fn committed_gates(
        &self,
        op: &'static str,
        seat: &crate::rs::Seat,
        gates: ValueId,
    ) -> Result<crate::kernels_slang::Tensor, crate::kernels_slang::Error> {
        let Some((_, m)) = poem_ir::gdn_gates_of_slices(self.nodes(), self.values(), gates) else {
            return Err(crate::kernels_slang::Error::Backend {
                op,
                detail: format!(
                    "the gates value {} no gate prep forms, which a committed scan forms over its extended rows",
                    gates.0
                ),
            });
        };
        let ext_ba = self.rs_extend(op, seat, m.ba)?;
        let ext_gates = self.rs_out(op, seat, gates)?;
        gdn_prep::gdn_prep(
            self.ctx,
            ext_ba,
            self.slang_of(m.dt_bias),
            self.slang_of(m.a_log),
            ext_gates,
            crate::kernels_slang::ssm::RowSpan::whole(ext_ba),
        )?;
        Ok(ext_gates)
    }

    pub(super) fn gdn_gates_op(
        &mut self,
        ba: ValueId,
        dt_bias: ValueId,
        a_log: ValueId,
        gates: ValueId,
    ) -> Result<(), crate::kernels_slang::Error> {
        gdn_prep::gdn_prep(
            self.ctx,
            self.attended(ba),
            self.slang_of(dt_bias),
            self.slang_of(a_log),
            self.attended(gates),
            self.row_span(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_gates(
        &self,
        f: crate::kernels_slang::Tensor,
        b: crate::kernels_slang::Tensor,
        dt_bias: ValueId,
        a_log: ValueId,
        heads: u32,
        head_dim: u32,
        norm_eps: f32,
        gate_floor: f32,
    ) -> kda::Gates {
        kda::Gates {
            f,
            b,
            dt_bias: self.slang_of(dt_bias),
            a_log: self.slang_of(a_log),
            heads,
            head_dim,
            norm_eps,
            gate_floor,
        }
    }

    fn ssm(&mut self, op: &Ssm) -> Result<(), crate::kernels_slang::Error> {
        let ctx = self.ctx;
        match op {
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
            } if self.rs_extending().is_some() => {
                const OP: &str = "ssm.mamba2_committed";
                let seat = self.rs_extending().expect("guarded");
                mamba2::mamba2_committed(
                    ctx,
                    mamba2::Rows {
                        xbc: self.rs_ext_of(OP, &seat, *xbc)?,
                        dt: self.rs_extend(OP, &seat, *dt)?,
                        z: self.attended(*z),
                    },
                    self.csr(),
                    &self.rs_committed(&seat),
                    mamba2::Mamba2 {
                        a_log: self.slang_of(*a_log),
                        dt_bias: self.slang_of(*dt_bias),
                        d: self.slang_of(*d),
                        norm: self.slang_of(*norm),
                        eps: *eps,
                        heads: *heads,
                        groups: *groups,
                    },
                    &self.state_pool(*state),
                    *state_dim,
                    self.attended(*y),
                    self.row_span(),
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
            } => mamba2::mamba2(
                ctx,
                mamba2::Rows {
                    xbc: self.attended(*xbc),
                    dt: self.attended(*dt),
                    z: self.attended(*z),
                },
                (!self.is_step_window()).then(|| self.csr()),
                mamba2::Mamba2 {
                    a_log: self.slang_of(*a_log),
                    dt_bias: self.slang_of(*dt_bias),
                    d: self.slang_of(*d),
                    norm: self.slang_of(*norm),
                    eps: *eps,
                    heads: *heads,
                    groups: *groups,
                },
                &self.state_pool(*state),
                *state_dim,
                self.attended(*y),
                self.row_span(),
            ),
            Ssm::DynConv {
                x,
                coeff,
                base,
                side,
                taps,
                group,
                y,
            } => {
                let ([x, coeff, y], span) = self.windowed([*x, *coeff, *y]);
                dyn_conv::dyn_conv(
                    ctx,
                    x,
                    self.csr(),
                    coeff,
                    self.tensor(*base),
                    *side,
                    *taps,
                    *group,
                    y,
                    span,
                )
            }
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                conv_width,
                dilation,
                epilogue,
                y,
                ..
            } if self.is_step_window()
                && self
                    .rs_carrying()
                    .is_some_and(|seat| seat.layout.out_of.contains_key(&y.0)) =>
            {
                // A decode conv the rs buffer covers, in a window that
                // carries: the own row's window from the committed history
                // and the lane's last buffered rows where they lie.
                const OP: &str = "ssm.causal_conv1d_carried";
                let seat = self.rs_carrying().expect("guarded");
                let (carry, plane) = self.carried(OP, &seat, *state, crate::rs::Role::ConvX)?;
                // A beam group's fold (§11.3), ahead of the step that reads
                // the history: the window's first launch names it whether a
                // fire folds or not (a naming walk), a fire runs it where it
                // stages one.
                self.group_folds(OP, &seat, |folds, fold_carry| {
                    conv1d::conv1d_carried_fold(
                        ctx,
                        self.attended(*x),
                        self.slang_of(*weight),
                        &self.state_pool(*state),
                        fold_carry,
                        plane,
                        *conv_width,
                        *dilation,
                        self.attended(*y),
                        folds,
                    )
                })?;
                conv1d::conv1d_carried(
                    ctx,
                    self.attended(*x),
                    self.slang_of(*weight),
                    bias.map(|bias| self.tensor(bias)),
                    &self.state_pool(*state),
                    &carry,
                    plane,
                    *conv_width,
                    *dilation,
                    *epilogue,
                    self.attended(*y),
                    self.row_span(),
                )
            }
            Ssm::CausalConv1d { .. } | Ssm::GatedDelta { .. } | Ssm::Kda { .. }
                if self.rs_carrying().is_some() && !self.is_step_window() =>
            {
                Err(crate::kernels_slang::Error::Backend {
                    op: op.name(),
                    detail: "a window whose decode steps carry its lanes' buffered rows runs a \
                             chunked recurrence, which reads them extended"
                        .to_string(),
                })
            }
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                conv_width,
                dilation,
                epilogue,
                y,
                ..
            } if self
                .rs_extending()
                .is_some_and(|seat| seat.layout.out_of.contains_key(&y.0)) =>
            {
                // A conv the rs buffer covers (`poem_compiler::rs::
                // buffered_convs`), whether it feeds a recurrence or none
                // (Qwen4's PLE conv): its input rows extend by the lane's
                // buffered ones, the kernel walks them over the state's
                // `(w - 1) * dilation + 1` rows and commits as of the fold.
                const OP: &str = "ssm.causal_conv1d_committed";
                let seat = self.rs_extending().expect("guarded");
                let ext_x = self.rs_extend(OP, &seat, *x)?;
                let ext_y = self.rs_out(OP, &seat, *y)?;
                conv1d::conv1d_committed(
                    ctx,
                    ext_x,
                    self.csr(),
                    &self.rs_committed(&seat),
                    self.slang_of(*weight),
                    bias.map(|bias| self.tensor(bias)),
                    &self.state_pool(*state),
                    *conv_width,
                    *dilation,
                    *epilogue,
                    ext_y,
                )?;
                self.rs_land(OP, &seat, ext_y, *y)
            }
            Ssm::GatedDelta {
                qkv,
                gates,
                state,
                k_heads,
                v_heads,
                k_dim,
                v_dim,
                y,
                ..
            } if self.rs_carrying().is_some() => {
                // A decode step in a window that carries: the lane's
                // buffered rows read where they lie, as a linear attention
                // from its committed state.
                const OP: &str = "ssm.gated_delta_carried";
                let seat = self.rs_carrying().expect("guarded");
                let (carry, ba) = self.carried(OP, &seat, *state, crate::rs::Role::Ba)?;
                let (_, keys) = self.carried(OP, &seat, *state, crate::rs::Role::Keys)?;
                let (_, u) = self.carried(OP, &seat, *state, crate::rs::Role::U)?;
                self.group_folds(OP, &seat, |folds, fold_carry| {
                    gdn_recurrent::gated_delta_carried_fold(
                        ctx,
                        self.tuning().recurrent(),
                        self.attended(*qkv),
                        self.gdn_gated(OP, *gates)?,
                        &self.state_pool(*state),
                        fold_carry,
                        [ba, keys, u],
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        self.attended(*y),
                        folds,
                    )
                })?;
                gdn_recurrent::gated_delta_carried(
                    ctx,
                    self.tuning().recurrent(),
                    self.attended(*qkv),
                    self.gdn_gated(OP, *gates)?,
                    &self.state_pool(*state),
                    &carry,
                    [ba, keys, u],
                    *k_heads,
                    *v_heads,
                    *k_dim,
                    *v_dim,
                    self.attended(*y),
                    self.row_span(),
                )
            }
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
            } if self.rs_extending().is_some() => {
                const OP: &str = "ssm.gated_delta_committed";
                let seat = self.rs_extending().expect("guarded");
                let (carry, keys) = self.carried(OP, &seat, *state, crate::rs::Role::Keys)?;
                let (_, u) = self.carried(OP, &seat, *state, crate::rs::Role::U)?;
                let ext_qkv = self.rs_ext_of(OP, &seat, *qkv)?;
                // A product's rows keep their gates themselves; one update's
                // are formed again from the prep's.
                let ext_gates = if *householder > 1 {
                    self.rs_extend(OP, &seat, *gates)?
                } else {
                    self.committed_gates(OP, &seat, *gates)?
                };
                let ext_y = self.rs_out(OP, &seat, *y)?;
                for (csr, committed, pool, row0) in self.committed_batches(&seat, *state) {
                    gdn_recurrent::gated_delta_committed(
                        ctx,
                        self.tuning().recurrent(),
                        ext_qkv,
                        csr,
                        &committed,
                        ext_gates,
                        &pool,
                        seat.work,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        *householder,
                        ext_y,
                        row0,
                        &carry,
                        [keys, u],
                    )?;
                }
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
            } if self.rs_extending().is_some() => {
                const OP: &str = "ssm.kda_committed";
                let seat = self.rs_extending().expect("guarded");
                let ext_mixed = self.rs_ext_of(OP, &seat, *mixed)?;
                let ext_f = self.rs_extend(OP, &seat, *f)?;
                let ext_b = self.rs_extend(OP, &seat, *b)?;
                let ext_y = self.rs_out(OP, &seat, *y)?;
                let gates = self.kda_gates(
                    ext_f,
                    ext_b,
                    *dt_bias,
                    *a_log,
                    *heads,
                    *head_dim,
                    *norm_eps,
                    *gate_floor,
                );
                for (csr, committed, pool, row0) in self.committed_batches(&seat, *state) {
                    kda::kda_committed(
                        ctx,
                        self.tuning().recurrent().tier,
                        ext_mixed,
                        csr,
                        &committed,
                        &gates,
                        &pool,
                        seat.work,
                        ext_y,
                        row0,
                    )?;
                }
                self.rs_land(OP, &seat, ext_y, *y)
            }
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                coeff,
                conv_width,
                dilation,
                epilogue,
                y,
                ..
            } => {
                let is_step = self.is_step_window();
                let own = coeff.map(|coeff| self.attended(coeff));
                if own.is_none() && bias.is_none() && (is_step || self.rs_snapshots().is_none()) {
                    let (lanes, csr_at) = if is_step {
                        (0u32, 0u32)
                    } else {
                        let csr = self.csr();
                        (csr.lanes, csr.at)
                    };
                    if self.try_ssm_primitive(
                        "ssm.causal_conv1d",
                        vec![Some(*x), Some(*weight), Some(*state)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*conv_width),
                            poem_ir::BoundAttr::U32(*dilation),
                            poem_ir::BoundAttr::Bool(*epilogue == poem_ir::ConvOut::Residual),
                            poem_ir::BoundAttr::Bool(!is_step),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::U32(csr_at),
                            poem_ir::BoundAttr::Bool(*epilogue == poem_ir::ConvOut::Plain),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                if is_step {
                    conv1d::conv1d(
                        ctx,
                        self.attended(*x),
                        self.slang_of(*weight),
                        bias.map(|bias| self.tensor(bias)),
                        own,
                        &self.state_pool(*state),
                        *conv_width,
                        *dilation,
                        *epilogue,
                        self.attended(*y),
                        self.row_span(),
                    )
                } else {
                    conv1d::conv1d_chunked(
                        ctx,
                        self.attended(*x),
                        self.csr(),
                        self.slang_of(*weight),
                        bias.map(|bias| self.tensor(bias)),
                        own,
                        &self.state_pool(*state),
                        *conv_width,
                        *dilation,
                        *epilogue,
                        self.attended(*y),
                        self.row0(),
                    )
                }
            }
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
            } => {
                let is_step = self.is_step_window();
                if *householder == 1 && (is_step || self.rs_snapshots().is_none()) {
                    let (lanes, csr_at) = if is_step {
                        (0u32, 0u32)
                    } else {
                        let csr = self.csr();
                        (csr.lanes, csr.at)
                    };
                    if self.try_ssm_primitive(
                        "ssm.gated_delta",
                        vec![Some(*qkv), Some(*gates), Some(*state)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(*k_heads),
                            poem_ir::BoundAttr::U32(*v_heads),
                            poem_ir::BoundAttr::U32(*k_dim),
                            poem_ir::BoundAttr::U32(*v_dim),
                            poem_ir::BoundAttr::Bool(!is_step),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::U32(csr_at),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                if is_step {
                    gdn_recurrent::gated_delta(
                        ctx,
                        self.tuning().recurrent(),
                        self.attended(*qkv),
                        self.attended(*gates),
                        &self.state_pool(*state),
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        *householder,
                        self.attended(*y),
                        self.row_span(),
                    )
                } else {
                    gdn_recurrent::gated_delta_chunked(
                        ctx,
                        self.tuning().recurrent(),
                        self.attended(*qkv),
                        self.csr(),
                        self.attended(*gates),
                        &self.state_pool(*state),
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        *householder,
                        self.attended(*y),
                        self.row_span(),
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
            } => {
                let is_step = self.is_step_window();
                if is_step || self.rs_snapshots().is_none() {
                    let (lanes, csr_at) = if is_step {
                        (0u32, 0u32)
                    } else {
                        let csr = self.csr();
                        (csr.lanes, csr.at)
                    };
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
                            poem_ir::BoundAttr::Bool(!is_step),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::U32(csr_at),
                        ],
                    )? {
                        return Ok(());
                    }
                }
                let gates = self.kda_gates(
                    self.attended(*f),
                    self.attended(*b),
                    *dt_bias,
                    *a_log,
                    *heads,
                    *head_dim,
                    *norm_eps,
                    *gate_floor,
                );
                if is_step {
                    kda::kda(
                        ctx,
                        self.tuning().recurrent().tier,
                        self.attended(*mixed),
                        &gates,
                        &self.state_pool(*state),
                        self.attended(*y),
                        self.row_span(),
                    )
                } else {
                    kda::kda_chunked(
                        ctx,
                        self.tuning().recurrent().tier,
                        self.attended(*mixed),
                        self.csr(),
                        &gates,
                        &self.state_pool(*state),
                        self.attended(*y),
                        self.row0(),
                    )
                }
            }
        }
    }
}
