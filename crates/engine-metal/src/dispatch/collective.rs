use crate::kernels_metal::collective;
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

fn tensor_bytes(t: crate::kernels_metal::Tensor) -> Result<usize, crate::kernels_metal::Error> {
    let elem = poem_compiler::arena::elem_bytes(t.dtype).ok_or_else(|| {
        crate::kernels_metal::Error::Backend {
            op: "collective",
            detail: format!("unsupported collective dtype {:?}", t.dtype),
        }
    })? as usize;
    Ok((t.rows as usize)
        .saturating_mul(t.width as usize)
        .saturating_mul(elem))
}

impl Run<'_> {
    /// The slots of the group's next exchange, as `dtype`: every rank's, and
    /// this rank's own.
    #[cfg(target_vendor = "apple")]
    fn tp_slots(
        &self,
        group: &crate::tp::TpGroup,
        parity: u64,
        dtype: poem_ir::Dtype,
    ) -> Result<collective::TpSlots, crate::kernels_metal::Error> {
        let backend = |e: crate::error::Fault| crate::kernels_metal::Error::Backend {
            op: "collective.tp_slots",
            detail: e.to_string(),
        };
        let elem = poem_compiler::arena::elem_bytes(dtype).ok_or_else(|| {
            crate::kernels_metal::Error::Backend {
                op: "collective.tp_slots",
                detail: format!("dtype {dtype:?}"),
            }
        })?;
        let stride = u32::try_from(group.slot_bytes() / elem).unwrap_or(u32::MAX);
        let base = group.parity_offset(parity);
        let all = self
            .handles()
            .bind(
                group.data(),
                base,
                u64::from(group.world()) * group.slot_bytes(),
            )
            .map_err(backend)?;
        let own = self
            .handles()
            .bind(
                group.data(),
                base + u64::from(group.rank()) * group.slot_bytes(),
                group.slot_bytes(),
            )
            .map_err(backend)?;
        Ok(collective::TpSlots {
            slots: crate::kernels_metal::Tensor::new(all, group.world(), stride, dtype),
            own: crate::kernels_metal::Tensor::new(own, 1, stride, dtype),
            world: group.world(),
            stride,
        })
    }

    /// A tensor-parallel collective as GPU-ordered exchanges through the
    /// group (see `crate::tp`): this rank's operand into its slot, the split,
    /// then every rank's slots reduced or gathered, in rank order; no host
    /// step between. An operand wider than a slot goes in row chunks, one
    /// exchange each: every rank holds the same shapes, so every rank runs
    /// the same exchanges.
    #[cfg(target_vendor = "apple")]
    fn tp_collective(
        &self,
        group: &crate::tp::TpGroup,
        op: &Collective,
    ) -> Result<(), crate::kernels_metal::Error> {
        let refuse = |detail: String| crate::kernels_metal::Error::Backend {
            op: "collective.tp",
            detail,
        };
        let exchange =
            |x: crate::kernels_metal::Tensor| -> Result<collective::TpSlots, crate::kernels_metal::Error> {
                let (seq, parity) = group.begin().map_err(|e| crate::kernels_metal::Error::Backend {
                    op: "collective.exchange",
                    detail: e.to_string(),
                })?;
                let slots = self.tp_slots(group, parity, x.dtype)?;
                collective::tp_publish(self.ctx(), x, slots)?;
                self.ctx().exchange(seq)?;
                Ok(slots)
            };
        // The rows of `t` one slot holds.
        let rows_per =
            |t: crate::kernels_metal::Tensor| -> Result<u32, crate::kernels_metal::Error> {
                let elem = poem_compiler::arena::elem_bytes(t.dtype).unwrap_or(4);
                let per = group.slot_bytes() / (u64::from(t.width.max(1)) * elem);
                if per == 0 {
                    return Err(refuse(format!(
                        "a {}-wide {:?} row is past a {}-byte slot",
                        t.width,
                        t.dtype,
                        group.slot_bytes()
                    )));
                }
                Ok(u32::try_from(per).unwrap_or(u32::MAX))
            };
        match op {
            Collective::AllReduce { buf, .. } => {
                let t = self.tensor(*buf)?;
                let per = rows_per(t)?;
                let mut at = 0;
                while at < t.rows.max(1) {
                    let part = self.slice(t, at, per)?;
                    let slots = exchange(part)?;
                    collective::tp_sum(self.ctx(), slots, 0, part)?;
                    at += per;
                }
                Ok(())
            }
            Collective::AllGather { x, y, .. } => {
                let (tx, ty) = (self.tensor(*x)?, self.tensor(*y)?);
                let total = tx.rows.saturating_mul(tx.width);
                // A column-split value (as many rows, `world` times as wide)
                // gathers row by row; anything else, rank after rank.
                let by_rows =
                    ty.rows == tx.rows && ty.width == tx.width.saturating_mul(group.world());
                let per = rows_per(tx)?;
                let mut at = 0;
                while at < tx.rows.max(1) {
                    let part = self.slice(tx, at, per)?;
                    let slots = exchange(part)?;
                    if by_rows {
                        collective::tp_gather_rows(self.ctx(), slots, part.rows, tx.width, at, ty)?;
                    } else {
                        let n = part.rows.saturating_mul(part.width);
                        collective::tp_gather(
                            self.ctx(),
                            slots,
                            n,
                            total,
                            at.saturating_mul(tx.width),
                            ty,
                        )?;
                    }
                    at += per;
                }
                Ok(())
            }
            Collective::ReduceScatter { x, y, .. } => {
                let (tx, ty) = (self.tensor(*x)?, self.tensor(*y)?);
                // Each rank's share comes off every rank's whole operand: one
                // exchange holds it, or it is refused by name.
                if rows_per(tx)? < tx.rows {
                    return Err(refuse(format!(
                        "a reduce-scatter of {} x {} {:?} is past one {}-byte slot",
                        tx.rows,
                        tx.width,
                        tx.dtype,
                        group.slot_bytes()
                    )));
                }
                let slots = exchange(tx)?;
                let share = ty.rows.saturating_mul(ty.width);
                collective::tp_sum(self.ctx(), slots, group.rank().saturating_mul(share), ty)
            }
            _ => Err(crate::kernels_metal::Error::Unsupported {
                op: "collective.tp",
            }),
        }
    }

    /// A dry walk's collective: the exchange kernels fired over the operand
    /// itself as a one-rank group, so their pipelines are built before ready
    /// (the frame is dropped; nothing runs). An operand a walked shape lays
    /// no slot for builds nothing there; another shape's builds them.
    #[cfg(target_vendor = "apple")]
    fn tp_collective_dry(&self, op: &Collective) -> Result<(), crate::kernels_metal::Error> {
        let one = |t: crate::kernels_metal::Tensor| collective::TpSlots {
            slots: t,
            own: t,
            world: 1,
            stride: t.rows.saturating_mul(t.width),
        };
        let (x, y) = match op {
            Collective::AllReduce { buf, .. } => (*buf, *buf),
            Collective::AllGather { x, y, .. } | Collective::ReduceScatter { x, y, .. } => (*x, *y),
            _ => return Ok(()),
        };
        let (Ok(tx), Ok(ty)) = (self.tensor(x), self.tensor(y)) else {
            return Ok(());
        };
        collective::tp_publish(self.ctx(), tx, one(tx))?;
        match op {
            Collective::AllGather { .. } => {
                let n = tx.rows.saturating_mul(tx.width);
                collective::tp_gather(self.ctx(), one(tx), n, n, 0, ty)?;
                collective::tp_gather_rows(self.ctx(), one(tx), tx.rows, tx.width, 0, ty)?;
            }
            _ => collective::tp_sum(self.ctx(), one(tx), 0, ty)?,
        }
        // The overlay's token broadcast moves u32 rows (the engine's
        // `tp_overlay`): built here too, over a one-element view.
        let ids = crate::kernels_metal::Tensor::new(tx.buf, 1, 1, poem_ir::Dtype::U32);
        collective::tp_take(self.ctx(), ids, 1, ids)
    }

    fn collective(&mut self, op: &Collective) -> Result<(), crate::kernels_metal::Error> {
        #[cfg(target_vendor = "apple")]
        if matches!(
            op,
            Collective::AllReduce { .. }
                | Collective::AllGather { .. }
                | Collective::ReduceScatter { .. }
        ) {
            if let Some(group) = self.tp() {
                return self.tp_collective(group, op);
            }
            if self.is_dry() {
                return self.tp_collective_dry(op);
            }
        }
        match op {
            Collective::AllReduce { buf, comm, .. } => {
                if self.is_dry() {
                    return Ok(());
                }
                if let Some(hc) = self.host_comm()
                    && hc.has_channel(*comm)
                {
                    let t = self.tensor(*buf)?;
                    let nbytes = tensor_bytes(t)?;
                    if nbytes == 0 {
                        return Ok(());
                    }
                    self.ctx().sync_for_host()?;
                    let raw = self.handles().read(t.buf, nbytes as u64).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    let mut vals = comm::decode_bytes_to_f32(t.dtype, &raw).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    hc.all_reduce_f32(*comm, comm::ReduceOp::Sum, &mut vals)
                        .map_err(|e| crate::kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        })?;
                    let mut out = vec![0u8; nbytes];
                    comm::encode_f32_to_bytes(t.dtype, &vals, &mut out).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(t.buf, &out).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    });
                }
                collective::all_reduce(self.ctx(), self.tensor(*buf)?)
            }
            Collective::AllGather { x, y, comm } => {
                if self.is_dry() {
                    return Ok(());
                }
                if let Some(hc) = self.host_comm()
                    && hc.has_channel(*comm)
                {
                    let tx = self.tensor(*x)?;
                    let ty = self.tensor(*y)?;
                    let x_bytes = tensor_bytes(tx)?;
                    let y_bytes = tensor_bytes(ty)?;
                    if y_bytes == 0 {
                        return Ok(());
                    }
                    self.ctx().sync_for_host()?;
                    let send = self.handles().read(tx.buf, x_bytes as u64).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    let mut recv = vec![0u8; y_bytes];
                    hc.all_gather_bytes(*comm, &send, &mut recv).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(ty.buf, &recv).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    });
                }
                collective::all_gather(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::ReduceScatter { x, y, comm } => {
                if self.is_dry() {
                    return Ok(());
                }
                if let Some(hc) = self.host_comm()
                    && hc.has_channel(*comm)
                {
                    let tx = self.tensor(*x)?;
                    let ty = self.tensor(*y)?;
                    let x_bytes = tensor_bytes(tx)?;
                    let y_bytes = tensor_bytes(ty)?;
                    if y_bytes == 0 {
                        return Ok(());
                    }
                    self.ctx().sync_for_host()?;
                    let raw = self.handles().read(tx.buf, x_bytes as u64).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    let send_vals = comm::decode_bytes_to_f32(tx.dtype, &raw).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    let recv_elems = (ty.rows as usize).saturating_mul(ty.width as usize);
                    let mut recv_vals = vec![0.0f32; recv_elems];
                    hc.reduce_scatter_f32(*comm, comm::ReduceOp::Sum, &send_vals, &mut recv_vals)
                        .map_err(|e| crate::kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        })?;
                    let mut out = vec![0u8; y_bytes];
                    comm::encode_f32_to_bytes(ty.dtype, &recv_vals, &mut out).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(ty.buf, &out).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    });
                }
                collective::reduce_scatter(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::Send { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(crate::kernels_metal::Error::Unsupported { op: "send" })
                }
            }
            Collective::Recv { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(crate::kernels_metal::Error::Unsupported { op: "recv" })
                }
            }
            Collective::Dispatch { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: "dispatch" })
            }
            Collective::Combine { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: "combine" })
            }
        }
    }
}
