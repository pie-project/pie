use kernels_metal::collective;
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

fn tensor_bytes(t: kernels_metal::Tensor) -> Result<usize, kernels_metal::Error> {
    let elem = poem_compiler::arena::elem_bytes(t.dtype).ok_or_else(|| {
        kernels_metal::Error::Backend {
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
    ) -> Result<collective::TpSlots, kernels_metal::Error> {
        let backend = |e: crate::error::Fault| kernels_metal::Error::Backend {
            op: "collective.tp_slots",
            detail: e.to_string(),
        };
        let elem = poem_compiler::arena::elem_bytes(dtype).ok_or_else(|| kernels_metal::Error::Backend {
            op: "collective.tp_slots",
            detail: format!("dtype {dtype:?}"),
        })?;
        let stride = u32::try_from(group.slot_bytes() / elem).unwrap_or(u32::MAX);
        let base = group.parity_offset(parity);
        let all = self
            .handles()
            .bind(group.data(), base, u64::from(group.world()) * group.slot_bytes())
            .map_err(backend)?;
        let own = self
            .handles()
            .bind(group.data(), base + u64::from(group.rank()) * group.slot_bytes(), group.slot_bytes())
            .map_err(backend)?;
        Ok(collective::TpSlots {
            slots: kernels_metal::Tensor::new(all, group.world(), stride, dtype),
            own: kernels_metal::Tensor::new(own, 1, stride, dtype),
            world: group.world(),
            stride,
        })
    }

    /// A tensor-parallel collective as one GPU-ordered exchange through the
    /// group (see `crate::tp`): this rank's operand into its slot, the split,
    /// then every rank's slots reduced or gathered, in rank order. No host
    /// step between.
    #[cfg(target_vendor = "apple")]
    fn tp_collective(&self, group: &crate::tp::TpGroup, op: &Collective) -> Result<(), kernels_metal::Error> {
        let exchange = |x: kernels_metal::Tensor| -> Result<collective::TpSlots, kernels_metal::Error> {
            let (seq, parity) = group.begin().map_err(|e| kernels_metal::Error::Backend {
                op: "collective.exchange",
                detail: e.to_string(),
            })?;
            let slots = self.tp_slots(group, parity, x.dtype)?;
            collective::tp_publish(self.ctx(), x, slots)?;
            self.ctx().exchange(seq)?;
            Ok(slots)
        };
        match op {
            Collective::AllReduce { buf, .. } => {
                let t = self.tensor(*buf)?;
                let slots = exchange(t)?;
                collective::tp_sum(self.ctx(), slots, 0, t)
            }
            Collective::AllGather { x, y, .. } => {
                let (tx, ty) = (self.tensor(*x)?, self.tensor(*y)?);
                let slots = exchange(tx)?;
                collective::tp_gather(self.ctx(), slots, tx.rows.saturating_mul(tx.width), ty)
            }
            Collective::ReduceScatter { x, y, .. } => {
                let (tx, ty) = (self.tensor(*x)?, self.tensor(*y)?);
                let slots = exchange(tx)?;
                let share = ty.rows.saturating_mul(ty.width);
                collective::tp_sum(self.ctx(), slots, group.rank().saturating_mul(share), ty)
            }
            _ => Err(kernels_metal::Error::Unsupported { op: "collective.tp" }),
        }
    }

    /// A dry walk's collective: the exchange kernels fired over the operand
    /// itself as a one-rank group, so their pipelines are built before ready
    /// (the frame is dropped; nothing runs).
    #[cfg(target_vendor = "apple")]
    fn tp_collective_dry(&self, op: &Collective) -> Result<(), kernels_metal::Error> {
        let one = |t: kernels_metal::Tensor| collective::TpSlots {
            slots: t,
            own: t,
            world: 1,
            stride: t.rows.saturating_mul(t.width),
        };
        match op {
            Collective::AllReduce { buf, .. } => {
                let t = self.tensor(*buf)?;
                collective::tp_publish(self.ctx(), t, one(t))?;
                collective::tp_sum(self.ctx(), one(t), 0, t)
            }
            Collective::AllGather { x, y, .. } => {
                let (tx, ty) = (self.tensor(*x)?, self.tensor(*y)?);
                collective::tp_publish(self.ctx(), tx, one(tx))?;
                collective::tp_gather(self.ctx(), one(tx), tx.rows.saturating_mul(tx.width), ty)
            }
            Collective::ReduceScatter { x, y, .. } => {
                let (tx, ty) = (self.tensor(*x)?, self.tensor(*y)?);
                collective::tp_publish(self.ctx(), tx, one(tx))?;
                collective::tp_sum(self.ctx(), one(tx), 0, ty)
            }
            _ => Ok(()),
        }
    }

    fn collective(&mut self, op: &Collective) -> Result<(), kernels_metal::Error> {
        #[cfg(target_vendor = "apple")]
        if matches!(
            op,
            Collective::AllReduce { .. } | Collective::AllGather { .. } | Collective::ReduceScatter { .. }
        ) {
            if let Some(group) = self.tp() {
                return self.tp_collective(group, op);
            }
            if self.is_dry() && self.host_comm().is_none() {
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
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    let mut vals = comm::decode_bytes_to_f32(t.dtype, &raw).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    hc.all_reduce_f32(*comm, comm::ReduceOp::Sum, &mut vals)
                        .map_err(|e| kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        })?;
                    let mut out = vec![0u8; nbytes];
                    comm::encode_f32_to_bytes(t.dtype, &vals, &mut out).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(t.buf, &out).map_err(|e| {
                        kernels_metal::Error::Backend {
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
                        kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    let mut recv = vec![0u8; y_bytes];
                    hc.all_gather_bytes(*comm, &send, &mut recv).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(ty.buf, &recv).map_err(|e| {
                        kernels_metal::Error::Backend {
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
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    let send_vals = comm::decode_bytes_to_f32(tx.dtype, &raw).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    let recv_elems = (ty.rows as usize).saturating_mul(ty.width as usize);
                    let mut recv_vals = vec![0.0f32; recv_elems];
                    hc.reduce_scatter_f32(*comm, comm::ReduceOp::Sum, &send_vals, &mut recv_vals)
                        .map_err(|e| kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        })?;
                    let mut out = vec![0u8; y_bytes];
                    comm::encode_f32_to_bytes(ty.dtype, &recv_vals, &mut out).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(ty.buf, &out).map_err(|e| {
                        kernels_metal::Error::Backend {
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
                    Err(kernels_metal::Error::Unsupported { op: "send" })
                }
            }
            Collective::Recv { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(kernels_metal::Error::Unsupported { op: "recv" })
                }
            }
            Collective::Dispatch { .. } => {
                Err(kernels_metal::Error::Unsupported { op: "dispatch" })
            }
            Collective::Combine { .. } => Err(kernels_metal::Error::Unsupported { op: "combine" }),
        }
    }
}
