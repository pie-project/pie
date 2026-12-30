#[cfg(target_vendor = "apple")]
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
                self.host_collective_dry(op)?;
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
                    if let Some(hc) = self.host_landing() {
                        let (comm, dtype) = (*comm, t.dtype);
                        return self.host_landed_collective(
                            "collective.all_reduce",
                            (t, nbytes),
                            (t, nbytes),
                            Box::new(move |input, output| {
                                let mut vals = comm::decode_bytes_to_f32(dtype, input)
                                    .map_err(|e| e.to_string())?;
                                hc.all_reduce_exact(comm, comm::ReduceOp::Sum, &mut vals, dtype)
                                    .map_err(|e| format!("collective.all_reduce: {e}"))?;
                                comm::encode_f32_to_bytes(dtype, &vals, output)
                                    .map_err(|e| e.to_string())
                            }),
                        );
                    }
                    let raw = self.host_read("collective.all_reduce", t, nbytes)?;
                    let mut vals = comm::decode_bytes_to_f32(t.dtype, &raw).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    hc.all_reduce_exact(*comm, comm::ReduceOp::Sum, &mut vals, t.dtype)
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
                    return self.host_write("collective.all_reduce", t, &out);
                }
                Err(crate::kernels_metal::Error::Unsupported {
                    op: "collective.all_reduce",
                })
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
                    if let Some(hc) = self.host_landing() {
                        let comm = *comm;
                        let (rows, x_w, y_rows, y_w) = (tx.rows, tx.width, ty.rows, ty.width);
                        return self.host_landed_collective(
                            "collective.all_gather",
                            (tx, x_bytes),
                            (ty, y_bytes),
                            Box::new(move |input, output| {
                                hc.all_gather_bytes(comm, input, output)
                                    .map_err(|e| format!("collective.all_gather: {e}"))?;
                                let world = y_w.checked_div(x_w).unwrap_or(1) as usize;
                                if y_rows == rows
                                    && world > 1
                                    && y_w as usize == x_w as usize * world
                                {
                                    let row = x_bytes / (rows.max(1) as usize);
                                    let got = output.to_vec();
                                    for (rank, part) in got.chunks_exact(x_bytes).enumerate() {
                                        for (r, src) in part.chunks_exact(row).enumerate() {
                                            let at = r * row * world + rank * row;
                                            output[at..at + row].copy_from_slice(src);
                                        }
                                    }
                                }
                                Ok(())
                            }),
                        );
                    }
                    let send = self.host_read("collective.all_gather", tx, x_bytes)?;
                    let mut recv = vec![0u8; y_bytes];
                    hc.all_gather_bytes(*comm, &send, &mut recv).map_err(|e| {
                        crate::kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    // `all_gather_bytes` lands rank after rank. A column-split
                    // value (as many rows, `world` times as wide) gathers row
                    // by row, as the GPU-ordered path's `tp_gather_rows` does.
                    let world = ty.width.checked_div(tx.width).unwrap_or(1) as usize;
                    if ty.rows == tx.rows
                        && world > 1
                        && ty.width as usize == tx.width as usize * world
                    {
                        let row = x_bytes / (tx.rows.max(1) as usize);
                        let mut laid = vec![0u8; y_bytes];
                        for (rank, part) in recv.chunks_exact(x_bytes).enumerate() {
                            for (r, src) in part.chunks_exact(row).enumerate() {
                                let at = r * row * world + rank * row;
                                laid[at..at + row].copy_from_slice(src);
                            }
                        }
                        recv = laid;
                    }
                    return self.host_write("collective.all_gather", ty, &recv);
                }
                Err(crate::kernels_metal::Error::Unsupported {
                    op: "collective.all_gather",
                })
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
                    if let Some(hc) = self.host_landing() {
                        let (comm, x_dtype, y_dtype) = (*comm, tx.dtype, ty.dtype);
                        let recv_elems = (ty.rows as usize).saturating_mul(ty.width as usize);
                        return self.host_landed_collective(
                            "collective.reduce_scatter",
                            (tx, x_bytes),
                            (ty, y_bytes),
                            Box::new(move |input, output| {
                                let send = comm::decode_bytes_to_f32(x_dtype, input)
                                    .map_err(|e| e.to_string())?;
                                let mut recv = vec![0.0f32; recv_elems];
                                hc.reduce_scatter_f32(comm, comm::ReduceOp::Sum, &send, &mut recv)
                                    .map_err(|e| format!("collective.reduce_scatter: {e}"))?;
                                comm::encode_f32_to_bytes(y_dtype, &recv, output)
                                    .map_err(|e| e.to_string())
                            }),
                        );
                    }
                    let raw = self.host_read("collective.reduce_scatter", tx, x_bytes)?;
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
                    return self.host_write("collective.reduce_scatter", ty, &out);
                }
                Err(crate::kernels_metal::Error::Unsupported {
                    op: "collective.reduce_scatter",
                })
            }
            Collective::Send { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(crate::kernels_metal::Error::Unsupported {
                        op: "collective.send",
                    })
                }
            }
            Collective::Recv { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(crate::kernels_metal::Error::Unsupported {
                        op: "collective.recv",
                    })
                }
            }
            Collective::Dispatch { .. } => Err(crate::kernels_metal::Error::Unsupported {
                op: "collective.dispatch",
            }),
            Collective::Combine { .. } => Err(crate::kernels_metal::Error::Unsupported {
                op: "collective.combine",
            }),
        }
    }
}

/// The host half of a host-bridged collective.
type HostWork = crate::device::host_service::Exchange;

impl Run<'_> {
    /// The bridge a host-bridged collective's exchange runs on off this
    /// thread, where this walk lands host collectives in the buffer.
    fn host_landing(&self) -> Option<std::sync::Arc<comm::HostBridge>> {
        self.host_staging_device()?;
        self.host_comm_shared()
    }

    /// A host-bridged collective whose result lands in the buffer
    /// ([`crate::device::host_service`]): `x` staged and published past a
    /// fence, the GPU held at an await on the landed word while the service
    /// runs `work` over the staged bytes, the result taken system-coherent
    /// and placed in `y`. What is encoded so far is committed, and the walk
    /// goes on without waiting for any of it.
    fn host_landed_collective(
        &self,
        op: &'static str,
        (x, x_bytes): (crate::kernels_metal::Tensor, usize),
        (y, y_bytes): (crate::kernels_metal::Tensor, usize),
        work: HostWork,
    ) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::Tensor;
        use crate::kernels_metal::encode::{Arg as _, Fire, Grid};
        use ::dtype::Dtype::U32;
        let fault = |detail: String| crate::kernels_metal::Error::Backend { op, detail };
        let device = self
            .host_staging_device()
            .ok_or_else(|| fault("no shared staging".to_string()))?;
        if let Some(why) = device.host_service_fault() {
            return Err(fault(format!("an earlier host exchange failed: {why}")));
        }
        // The buffer this commits would wait on the queue: the fills the GPU
        // awaits land first.
        if self.ctx().queue_full() {
            self.drain_fills(true)?;
        }
        self.note_host_bridged();
        let regions =
            self.host_staged_regions(&[x_bytes as u64, y_bytes as u64, y_bytes as u64])?;
        let [(send, send_at), (recv, recv_at), (out, _)] = regions[..] else {
            return Err(fault("staging regions".to_string()));
        };
        let (fence_buf, fence_at, fence_value) =
            device.host_fence().map_err(|e| fault(e.to_string()))?;
        let fence_word = self
            .handles()
            .bind(fence_buf, 0, fence_buf.bytes())
            .map_err(|e| fault(e.to_string()))?;
        self.stage_and_fence(
            x,
            Tensor::new(send, x.rows, x.width, x.dtype),
            x_bytes,
            fence_word,
            fence_value,
        )?;
        let (landed_buf, landed_at, landed_value) =
            device.host_landed().map_err(|e| fault(e.to_string()))?;
        let landed = Tensor::new(
            self.handles()
                .bind(landed_buf, 0, landed_buf.bytes())
                .map_err(|e| fault(e.to_string()))?,
            1,
            1,
            U32,
        );
        // The job goes to the service before the await is encoded: an
        // encode that runs each dispatch as it fires (the kernel profile)
        // waits on the await at once.
        let ended = self.ctx().watch_open()?;
        let host = |at: std::ptr::NonNull<u32>| crate::device::host_service::HostPtr(at.cast());
        device
            .host_service()
            .map_err(|e| fault(e.to_string()))?
            .submit(crate::device::host_service::Job {
                fence: (host(fence_at), fence_value),
                landed: (host(landed_at), landed_value),
                send: (send_at, x_bytes),
                recv: (recv_at, y_bytes),
                ended,
                work,
            });
        let fenced = Tensor::new(fence_word, 1, 1, U32);
        // A result of whole words is awaited, taken and placed in one launch.
        let taken = u32::try_from(y_bytes / 4).unwrap_or(u32::MAX);
        if y_bytes.is_multiple_of(4) && taken > 0 {
            self.ctx().fire(
                Fire::at("tp/exchange.metal", "host_await_take")
                    .apply(Grid::of([taken, 1, 1], [256.min(taken), 1, 1])),
                &[
                    fenced.arg(),
                    landed.arg_mut(),
                    landed_value.arg(),
                    Tensor::new(recv, 1, taken, U32).arg(),
                    Tensor::new(y.buf, 1, taken, U32).arg_mut(),
                    taken.arg(),
                ],
            )?;
            return self.ctx().commit_ahead();
        }
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_await").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[fenced.arg(), landed.arg_mut(), landed_value.arg()],
        )?;
        let words = u32::try_from(y_bytes.div_ceil(4))
            .unwrap_or(u32::MAX)
            .max(1);
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_take")
                .apply(Grid::of([words, 1, 1], [256.min(words), 1, 1])),
            &[
                Tensor::new(recv, 1, words, U32).arg(),
                Tensor::new(out, 1, words, U32).arg_mut(),
                words.arg(),
                landed.arg(),
            ],
        )?;
        crate::kernels_metal::gather::concat_cols(
            self.ctx(),
            &[Tensor::new(out, y.rows, y.width, y.dtype)],
            y,
        )?;
        self.ctx().commit_ahead()
    }

    /// A dry walk's landed collective: the await and take kernels a live
    /// one fires, built over `t` (the dry frame runs nothing).
    #[cfg(target_vendor = "apple")]
    fn host_landed_dry(
        &self,
        t: crate::kernels_metal::Tensor,
    ) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::encode::{Arg as _, Fire, Grid};
        if self.host_staging_device().is_none() {
            return Ok(());
        }
        let w = crate::kernels_metal::Tensor::new(t.buf, 1, 1, ::dtype::Dtype::U32);
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_await").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[w.arg(), w.arg_mut(), 0u32.arg()],
        )?;
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_take").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[w.arg(), w.arg_mut(), 1u32.arg(), w.arg()],
        )?;
        self.stage_and_fence_dry(w)?;
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_await_take").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[
                w.arg(),
                w.arg_mut(),
                0u32.arg(),
                w.arg(),
                w.arg_mut(),
                1u32.arg(),
            ],
        )
    }
}

impl Run<'_> {
    /// The host bytes of `t` for a host-bridged collective, the device
    /// drained first: read in place where its buffer is shared, else blitted
    /// through the shell's shared staging (an arena slot is private).
    pub(super) fn host_read(
        &self,
        op: &'static str,
        t: crate::kernels_metal::Tensor,
        nbytes: usize,
    ) -> Result<Vec<u8>, crate::kernels_metal::Error> {
        let backend = |e: crate::error::Fault| crate::kernels_metal::Error::Backend {
            op,
            detail: e.to_string(),
        };
        self.note_host_bridged();
        if self.handles().is_private(t.buf) {
            let staged = crate::kernels_metal::Tensor::new(
                self.host_staged(nbytes as u64)?,
                t.rows,
                t.width,
                t.dtype,
            );
            crate::kernels_metal::gather::concat_cols(self.ctx(), &[t], staged)?;
            self.sync_to_read(staged, nbytes)?;
            return self
                .handles()
                .read(staged.buf, nbytes as u64)
                .map_err(backend);
        }
        self.sync_to_read(t, nbytes)?;
        self.handles().read(t.buf, nbytes as u64).map_err(backend)
    }

    /// Commits what is fired so far and waits until the host may read
    /// `nbytes` of `t`: through a fence kernel the GPU runs after making
    /// those bytes system-coherent, where this walk stages host collectives;
    /// else through the buffer's completion.
    fn sync_to_read(
        &self,
        t: crate::kernels_metal::Tensor,
        nbytes: usize,
    ) -> Result<(), crate::kernels_metal::Error> {
        // A held fill's await sits ahead of this read in the queue.
        self.drain_fills(true)?;
        let Some(device) = self.host_staging_device() else {
            return self.ctx().sync_for_host();
        };
        let fault = |e: crate::error::Fault| crate::kernels_metal::Error::Backend {
            op: "collective.host_fence",
            detail: e.to_string(),
        };
        let (word, at, value) = device.host_fence().map_err(fault)?;
        let word = self.handles().bind(word, 0, word.bytes()).map_err(fault)?;
        self.fire_host_fence(t, nbytes, word, value)?;
        self.ctx().sync_for_host_until(at, value)
    }

    /// Stages `x` (`bytes` of it) in the host staging `staged` and publishes
    /// `value` to the word `word` binds past it: whole words copied through a
    /// coherent store in one launch, else placed and then rewritten coherent.
    pub(super) fn stage_and_fence(
        &self,
        x: crate::kernels_metal::Tensor,
        staged: crate::kernels_metal::Tensor,
        bytes: usize,
        word: u32,
        value: u32,
    ) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::Tensor;
        use crate::kernels_metal::encode::{Arg as _, Fire, Grid};
        use ::dtype::Dtype::U32;
        let words = u32::try_from(bytes / 4).unwrap_or(u32::MAX);
        if !bytes.is_multiple_of(4) || words == 0 {
            crate::kernels_metal::gather::concat_cols(self.ctx(), &[x], staged)?;
            return self.fire_host_fence(
                Tensor::new(staged.buf, 1, 1, U32),
                bytes.next_multiple_of(4),
                word,
                value,
            );
        }
        let to = Tensor::new(staged.buf, 1, words, U32);
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_stage")
                .apply(Grid::of([words, 1, 1], [256.min(words), 1, 1])),
            &[
                Tensor::new(x.buf, 1, words, U32).arg(),
                to.arg_mut(),
                words.arg(),
            ],
        )?;
        let w = Tensor::new(word, 1, 1, U32);
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_fence").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[to.arg(), w.arg_mut(), value.arg()],
        )
    }

    /// A dry walk's [`Self::stage_and_fence`]: its launches over the word `w`.
    pub(super) fn stage_and_fence_dry(
        &self,
        w: crate::kernels_metal::Tensor,
    ) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::encode::{Arg as _, Fire, Grid};
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_stage").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[w.arg(), w.arg_mut(), 1u32.arg()],
        )?;
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_fence").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[w.arg(), w.arg_mut(), 0u32.arg()],
        )
    }

    /// Fires the host-read fence over `nbytes` of `t`: its words rewritten
    /// system-coherent, then `value` published to the word `word` binds.
    pub(super) fn fire_host_fence(
        &self,
        t: crate::kernels_metal::Tensor,
        nbytes: usize,
        word: u32,
        value: u32,
    ) -> Result<(), crate::kernels_metal::Error> {
        use crate::kernels_metal::encode::{Arg as _, Fire, Grid};
        let words = u32::try_from(nbytes / 4).unwrap_or(u32::MAX);
        let x = crate::kernels_metal::Tensor::new(t.buf, 1, words.max(1), ::dtype::Dtype::U32);
        if words > 0 {
            self.ctx().fire(
                Fire::at("tp/exchange.metal", "host_coherent")
                    .apply(Grid::of([words, 1, 1], [256.min(words), 1, 1])),
                &[x.arg_mut(), words.arg()],
            )?;
        }
        let w = crate::kernels_metal::Tensor::new(word, 1, 1, ::dtype::Dtype::U32);
        self.ctx().fire(
            Fire::at("tp/exchange.metal", "host_fence").apply(Grid::of([1, 1, 1], [1, 1, 1])),
            &[x.arg(), w.arg_mut(), value.arg()],
        )
    }

    /// A dry walk's host read of `t`: builds the fence kernels a live one
    /// fires (over `t` alone, its own word: a dry frame's bytes are scratch).
    pub(super) fn host_read_dry(
        &self,
        t: crate::kernels_metal::Tensor,
    ) -> Result<(), crate::kernels_metal::Error> {
        if self.host_staging_device().is_none() {
            return Ok(());
        }
        self.fire_host_fence(t, 4, t.buf, 0)
    }

    /// Lands a host-bridged collective's result `bytes` in `t`: in place
    /// where its buffer is shared, else through the shell's shared staging
    /// and a blit back into the private slot.
    fn host_write(
        &self,
        op: &'static str,
        t: crate::kernels_metal::Tensor,
        bytes: &[u8],
    ) -> Result<(), crate::kernels_metal::Error> {
        let backend = |e: crate::error::Fault| crate::kernels_metal::Error::Backend {
            op,
            detail: e.to_string(),
        };
        if self.handles().is_private(t.buf) {
            let staged = crate::kernels_metal::Tensor::new(
                self.host_staged(bytes.len() as u64)?,
                t.rows,
                t.width,
                t.dtype,
            );
            self.handles().write(staged.buf, bytes).map_err(backend)?;
            return crate::kernels_metal::gather::concat_cols(self.ctx(), &[staged], t);
        }
        self.handles().write(t.buf, bytes).map_err(backend)
    }
}

impl Run<'_> {
    /// A dry walk's host-bridged collective: the blits a live one stages a
    /// private operand through (`host_read` / `host_write`) built before
    /// ready, over the operands themselves (the dry frame runs nothing).
    #[cfg(target_vendor = "apple")]
    fn host_collective_dry(&self, op: &Collective) -> Result<(), crate::kernels_metal::Error> {
        let comm = match op {
            Collective::AllReduce { comm, .. }
            | Collective::AllGather { comm, .. }
            | Collective::ReduceScatter { comm, .. } => *comm,
            _ => return Ok(()),
        };
        if !self.host_comm().is_some_and(|hc| hc.has_channel(comm)) {
            return Ok(());
        }
        let (x, y) = match op {
            Collective::AllReduce { buf, .. } => (*buf, *buf),
            Collective::AllGather { x, y, .. } | Collective::ReduceScatter { x, y, .. } => (*x, *y),
            _ => return Ok(()),
        };
        for v in [x, y] {
            if let Ok(t) = self.tensor(v) {
                crate::kernels_metal::gather::concat_cols(self.ctx(), &[t], t)?;
                self.host_read_dry(t)?;
                self.host_landed_dry(t)?;
            }
        }
        Ok(())
    }
}
