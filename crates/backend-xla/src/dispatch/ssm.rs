use crate::handle::Committed;
use crate::handle::{RecurrentPool, Tensor};
use crate::lower::stablehlo::ssm;
use crate::lower::stablehlo::tensor::Operand;
use crate::lower::{Lower, lower};
use crate::run::Run;
use poem_exec::{DispatchSsm, KernelError};
use poem_ir::{Operands, Ssm};

impl DispatchSsm for Run<'_> {
    fn dispatch(&mut self, op: &Ssm) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        self.ssm(op).map_err(crate::error::kernel)
    }
}

/// The conv kernels roll the conv bank in place: a pool naming two banks
/// for it is refused.
fn conv_bank(op: &'static str, pool: &RecurrentPool) -> Result<(), crate::lower::stablehlo::Error> {
    if pool.conv_state.buf != pool.new_conv_state.buf {
        return Err(crate::lower::stablehlo::Error::Backend {
            op,
            detail: "this plane rolls the conv state in place, and the pool names two banks"
                .to_string(),
        });
    }
    Ok(())
}

/// A rollback seat's tables, read replay, commit, slots.
fn read_seat(
    l: &mut Lower<'_, '_>,
    seat: &Committed,
    map: crate::lower::stablehlo::tensor::PageMap,
) -> Result<crate::lower::stablehlo::lanes::Committed<Operand>, crate::lower::stablehlo::Error> {
    Ok(crate::lower::stablehlo::lanes::Committed {
        replay: l.read(seat.replay)?,
        commit: l.read(seat.commit)?,
        slots: l.read_slots(seat.slots, map)?,
        lane0: seat.lane0,
    })
}

impl Run<'_> {
    fn ssm(&mut self, op: &Ssm) -> Result<(), crate::lower::stablehlo::Error> {
        match op {
            Ssm::Mamba2 {
                xbc,
                dt,
                z,
                state,
                y,
                ..
            } if self.rs_seat().is_some() => {
                const OP: &str = "ssm.mamba2_committed";
                let seat = self.rs_seat().expect("guarded");
                let ext_xbc = self.rs_ext_of(OP, &seat, *xbc)?;
                let ext_dt = self.rs_extend(OP, &seat, *dt)?;
                let ext_z = self.rs_extend(OP, &seat, *z)?;
                let ext_y = self.rs_out(OP, &seat, *y)?;
                let pool = self.recurrent(*state);
                let committed = self.rs_committed(&seat, *state);
                lower(self.ctx(), |l| {
                    let xbc = l.read(ext_xbc)?;
                    let dt = l.read(ext_dt)?;
                    let z = l.read(ext_z)?;
                    let m = self.mamba2_banks(l, op)?;
                    let slab = l.read(pool.state)?;
                    let indptr = l.read(self.qo_indptr())?;
                    let seat = read_seat(l, &committed, pool.map)?;
                    let tuning = l.tuning();
                    let (yv, next) = ssm::mamba2_committed(
                        l.f(),
                        xbc,
                        indptr,
                        seat,
                        dt,
                        z,
                        m,
                        slab,
                        ext_y.landing(),
                        tuning,
                    )?;
                    l.land(ext_y, yv)?;
                    l.land(pool.state, next)
                })?;
                self.rs_land(OP, &seat, ext_y, *y)
            }
            Ssm::Mamba2 {
                xbc,
                dt,
                z,
                state,
                y,
                ..
            } => {
                let pool = self.recurrent(*state);
                let y = self.tensor(*y);
                if self.is_step_window() {
                    lower(self.ctx(), |l| {
                        let xbc = l.read(self.tensor(*xbc))?;
                        let dt = l.read(self.tensor(*dt))?;
                        let z = l.read(self.tensor(*z))?;
                        let m = self.mamba2_banks(l, op)?;
                        let slab = l.read(pool.state)?;
                        let slots = l.slots(&pool)?;
                        let tuning = l.tuning();
                        let (yv, next) =
                            ssm::mamba2(l.f(), xbc, dt, z, m, slab, slots, y.landing(), tuning)?;
                        l.land(y, yv)?;
                        l.land(pool.state, next)
                    })
                } else {
                    let xbc = self.ragged(*xbc);
                    lower(self.ctx(), |l| {
                        let data = l.read(xbc.data)?;
                        let dt = l.read(self.tensor(*dt))?;
                        let z = l.read(self.tensor(*z))?;
                        let m = self.mamba2_banks(l, op)?;
                        let slab = l.read(pool.state)?;
                        let indptr = l.read(xbc.indptr)?;
                        let slots = l.slots(&pool)?;
                        let tuning = l.tuning();
                        let (yv, next) = ssm::mamba2_chunked(
                            l.f(),
                            crate::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                            dt,
                            z,
                            m,
                            slab,
                            slots,
                            y.landing(),
                            tuning,
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.state, next)
                    })
                }
            }
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                coeff: None,
                conv_width,
                dilation,
                epilogue,
                y,
            } if self
                .rs_seat()
                .is_some_and(|seat| seat.layout.out_of.contains_key(&y.0)) =>
            {
                const OP: &str = "ssm.causal_conv1d_committed";
                let seat = self.rs_seat().expect("guarded");
                let ext_x = self.rs_extend(OP, &seat, *x)?;
                let ext_y = self.rs_out(OP, &seat, *y)?;
                let pool = self.recurrent(*state);
                conv_bank(OP, &pool)?;
                let committed = self.rs_committed(&seat, *state);
                lower(self.ctx(), |l| {
                    let xv = l.read(ext_x)?;
                    let w = l.read(self.tensor(*weight))?;
                    let bias = bias.map(|b| l.read(self.tensor(b))).transpose()?;
                    let bank = l.read(pool.conv_state)?;
                    let indptr = l.read(self.qo_indptr())?;
                    let seat = read_seat(l, &committed, pool.map)?;
                    let (yv, next) = ssm::causal_conv1d_committed(
                        l.f(),
                        xv,
                        indptr,
                        seat,
                        w,
                        bias,
                        bank,
                        *conv_width,
                        *dilation,
                        *epilogue,
                        ext_y.landing(),
                    )?;
                    l.land(ext_y, yv)?;
                    l.land(pool.new_conv_state, next)
                })?;
                self.rs_land(OP, &seat, ext_y, *y)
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
                householder,
                y,
                ..
            } if self.rs_seat().is_some() => {
                const OP: &str = "ssm.gated_delta_committed";
                let seat = self.rs_seat().expect("guarded");

                let ext_qkv = self.rs_ext_of(OP, &seat, *qkv)?;
                // A product's gates are buffered as they are; a single
                // update's come of the buffered projection.
                let ext_gates = if *householder > 1 {
                    self.rs_extend(OP, &seat, *gates)?
                } else {
                    self.rs_ext_of(OP, &seat, *gates)?
                };
                let ext_y = self.rs_out(OP, &seat, *y)?;
                let pool = self.recurrent(*state);
                let committed = self.rs_committed(&seat, *state);
                lower(self.ctx(), |l| {
                    let qkv = l.read(ext_qkv)?;
                    let gates = l.read(ext_gates)?;
                    let slab = l.read(pool.state)?;
                    let indptr = l.read(self.qo_indptr())?;
                    let seat = read_seat(l, &committed, pool.map)?;
                    let tuning = l.tuning();
                    let (yv, next) = ssm::gated_delta_committed(
                        l.f(),
                        qkv,
                        indptr,
                        seat,
                        gates,
                        slab,
                        *k_heads,
                        *v_heads,
                        *k_dim,
                        *v_dim,
                        *householder,
                        ext_y.landing(),
                        tuning,
                    )?;
                    l.land(ext_y, yv)?;
                    l.land(pool.state, next)
                })?;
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
            } if self.rs_seat().is_some() => {
                const OP: &str = "ssm.kda_committed";
                let seat = self.rs_seat().expect("guarded");
                let ext_mixed = self.rs_ext_of(OP, &seat, *mixed)?;
                let ext_f = self.rs_extend(OP, &seat, *f)?;
                let ext_b = self.rs_extend(OP, &seat, *b)?;
                let ext_y = self.rs_out(OP, &seat, *y)?;
                let pool = self.recurrent(*state);
                let committed = self.rs_committed(&seat, *state);
                lower(self.ctx(), |l| {
                    let mixed = l.read(ext_mixed)?;
                    let forget = l.read(ext_f)?;
                    let beta = l.read(ext_b)?;
                    let dt_bias = l.read(self.tensor(*dt_bias))?;
                    let a_log = l.read(self.tensor(*a_log))?;
                    let slab = l.read(pool.state)?;
                    let indptr = l.read(self.qo_indptr())?;
                    let seat = read_seat(l, &committed, pool.map)?;
                    let tuning = l.tuning();
                    let (yv, next) = ssm::kda_committed(
                        l.f(),
                        mixed,
                        indptr,
                        seat,
                        forget,
                        beta,
                        dt_bias,
                        a_log,
                        slab,
                        *heads,
                        *head_dim,
                        *norm_eps,
                        *gate_floor,
                        ext_y.landing(),
                        tuning,
                    )?;
                    l.land(ext_y, yv)?;
                    l.land(pool.state, next)
                })?;
                self.rs_land(OP, &seat, ext_y, *y)
            }
            Ssm::CausalConv1d {
                x,
                weight,
                state,
                bias,
                coeff: None,
                conv_width,
                dilation,
                epilogue: poem_ir::ConvOut::Silu,
                y,
            } => {
                let pool = self.recurrent(*state);
                let y = self.tensor(*y);
                if self.is_step_window() {
                    conv_bank("ssm.causal_conv1d", &pool)?;
                    lower(self.ctx(), |l| {
                        let xv = l.read(self.tensor(*x))?;
                        let w = l.read(self.tensor(*weight))?;
                        let bias = bias.map(|b| l.read(self.tensor(b))).transpose()?;
                        let bank = l.read(pool.conv_state)?;
                        let slots = l.slots(&pool)?;
                        let (yv, next) = ssm::causal_conv1d(
                            l.f(),
                            xv,
                            w,
                            bias,
                            bank,
                            slots,
                            *conv_width,
                            *dilation,
                            y.landing(),
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.new_conv_state, next)
                    })
                } else {
                    conv_bank("ssm.causal_conv1d_chunked", &pool)?;
                    let x = self.ragged(*x);
                    lower(self.ctx(), |l| {
                        let data = l.read(x.data)?;
                        let w = l.read(self.tensor(*weight))?;
                        let bias = bias.map(|b| l.read(self.tensor(b))).transpose()?;
                        let bank = l.read(pool.conv_state)?;
                        let indptr = l.read(x.indptr)?;
                        let slots = l.slots(&pool)?;
                        let (yv, next) = ssm::causal_conv1d_chunked(
                            l.f(),
                            crate::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                            w,
                            bias,
                            bank,
                            slots,
                            *conv_width,
                            *dilation,
                            y.landing(),
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.new_conv_state, next)
                    })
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
                let pool = self.recurrent(*state);
                let y = self.tensor(*y);
                if self.is_step_window() {
                    lower(self.ctx(), |l| {
                        let qkv = l.read(self.tensor(*qkv))?;
                        let gates = l.read(self.tensor(*gates))?;
                        let slab = l.read(pool.state)?;
                        let slots = l.slots(&pool)?;
                        let tuning = l.tuning();
                        let (yv, next) = ssm::gated_delta(
                            l.f(),
                            qkv,
                            gates,
                            slab,
                            slots,
                            *k_heads,
                            *v_heads,
                            *k_dim,
                            *v_dim,
                            *householder,
                            y.landing(),
                            tuning,
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.state, next)
                    })
                } else {
                    let qkv = self.ragged(*qkv);
                    lower(self.ctx(), |l| {
                        let data = l.read(qkv.data)?;
                        let gates = l.read(self.tensor(*gates))?;
                        let slab = l.read(pool.state)?;
                        let indptr = l.read(qkv.indptr)?;
                        let slots = l.slots(&pool)?;
                        let tuning = l.tuning();
                        let (yv, next) = ssm::gated_delta_chunked(
                            l.f(),
                            crate::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                            gates,
                            slab,
                            slots,
                            *k_heads,
                            *v_heads,
                            *k_dim,
                            *v_dim,
                            *householder,
                            y.landing(),
                            tuning,
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.state, next)
                    })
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
                let pool = self.recurrent(*state);
                let y = self.tensor(*y);
                if self.is_step_window() {
                    lower(self.ctx(), |l| {
                        let mixed = l.read(self.tensor(*mixed))?;
                        let forget = l.read(self.tensor(*f))?;
                        let beta = l.read(self.tensor(*b))?;
                        let dt_bias = l.read(self.tensor(*dt_bias))?;
                        let a_log = l.read(self.tensor(*a_log))?;
                        let slab = l.read(pool.state)?;
                        let slots = l.slots(&pool)?;
                        let tuning = l.tuning();
                        let (yv, next) = ssm::kda_step(
                            l.f(),
                            mixed,
                            forget,
                            beta,
                            dt_bias,
                            a_log,
                            slab,
                            slots,
                            *heads,
                            *head_dim,
                            *norm_eps,
                            *gate_floor,
                            y.landing(),
                            tuning,
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.state, next)
                    })
                } else {
                    let mixed = self.ragged(*mixed);
                    lower(self.ctx(), |l| {
                        let data = l.read(mixed.data)?;
                        let forget = l.read(self.tensor(*f))?;
                        let beta = l.read(self.tensor(*b))?;
                        let dt_bias = l.read(self.tensor(*dt_bias))?;
                        let a_log = l.read(self.tensor(*a_log))?;
                        let slab = l.read(pool.state)?;
                        let indptr = l.read(mixed.indptr)?;
                        let slots = l.slots(&pool)?;
                        let tuning = l.tuning();
                        let (yv, next) = ssm::kda_chunked(
                            l.f(),
                            crate::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                            forget,
                            beta,
                            dt_bias,
                            a_log,
                            slab,
                            slots,
                            *heads,
                            *head_dim,
                            *norm_eps,
                            *gate_floor,
                            y.landing(),
                            tuning,
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.state, next)
                    })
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
                let pool = self.recurrent(*state);
                let y = self.tensor(*y);
                if self.is_step_window() {
                    conv_bank("ssm.short_conv", &pool)?;
                    lower(self.ctx(), |l| {
                        let xv = l.read(self.tensor(*x))?;
                        let w = l.read(self.tensor(*weight))?;
                        let own = coeff.map(|c| l.read(self.tensor(c))).transpose()?;
                        let bank = l.read(pool.conv_state)?;
                        let slots = l.slots(&pool)?;
                        let (yv, next) = ssm::short_conv(
                            l.f(),
                            xv,
                            w,
                            own,
                            bank,
                            slots,
                            *conv_width,
                            adds_input,
                            y.landing(),
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.new_conv_state, next)
                    })
                } else {
                    conv_bank("ssm.short_conv_chunked", &pool)?;
                    let x = self.ragged(*x);
                    lower(self.ctx(), |l| {
                        let data = l.read(x.data)?;
                        let w = l.read(self.tensor(*weight))?;
                        let own = coeff.map(|c| l.read(self.tensor(c))).transpose()?;
                        let bank = l.read(pool.conv_state)?;
                        let indptr = l.read(x.indptr)?;
                        let slots = l.slots(&pool)?;
                        let (yv, next) = ssm::short_conv_chunked(
                            l.f(),
                            crate::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                            w,
                            own,
                            bank,
                            slots,
                            *conv_width,
                            adds_input,
                            y.landing(),
                        )?;
                        l.land(y, yv)?;
                        l.land(pool.new_conv_state, next)
                    })
                }
            }
            Ssm::CausalConv1d { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
            Ssm::DynConv {
                x,
                coeff,
                base,
                side,
                taps,
                group,
                y,
            } => lower(self.ctx(), |l| {
                let x_v = l.ragged(self.ragged(*x))?;
                let coeff_v = l.read(self.tensor(*coeff))?;
                let base_v = l.read(self.tensor(*base))?;
                let o_y = self.tensor(*y);
                let v = ssm::dyn_conv::block_dyn_conv(
                    l.f(),
                    x_v,
                    coeff_v,
                    base_v,
                    *side,
                    *taps,
                    *group,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
        }
    }

    /// A Mamba-2 statement's per-head banks and gated group norm, read.
    fn mamba2_banks(
        &self,
        l: &mut Lower<'_, '_>,
        op: &Ssm,
    ) -> Result<ssm::Mamba2, crate::lower::stablehlo::Error> {
        let Ssm::Mamba2 {
            a_log,
            dt_bias,
            d,
            norm,
            eps,
            heads,
            groups,
            state_dim,
            ..
        } = op
        else {
            return Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() });
        };
        Ok(ssm::Mamba2 {
            a_log: l.read(self.tensor(*a_log))?,
            dt_bias: l.read(self.tensor(*dt_bias))?,
            d: l.read(self.tensor(*d))?,
            norm: l.read(self.tensor(*norm))?,
            eps: *eps,
            heads: *heads,
            groups: *groups,
            state_dim: *state_dim,
        })
    }

    /// `[b | a]` into `gates`.
    pub(super) fn gdn_prep(
        &self,
        ba: Tensor,
        dt_bias: poem_ir::ValueId,
        a_log: poem_ir::ValueId,
        gates: Tensor,
    ) -> Result<(), crate::lower::stablehlo::Error> {
        lower(self.ctx(), |l| {
            let ba = l.read(ba)?;
            let dt_bias = l.read(self.tensor(dt_bias))?;
            let a_log = l.read(self.tensor(a_log))?;
            let v = ssm::gdn_prep(l.f(), ba, dt_bias, a_log, gates.landing())?;
            l.land(gates, v)
        })
    }
}
