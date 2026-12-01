use crate::kernels_cuda::collective::{self, Landing, Tokens};
use crate::kernels_cuda::{Error, Tensor};
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

fn backend(op: &'static str, detail: impl ToString) -> Error {
    Error::Backend {
        op,
        detail: detail.to_string(),
    }
}

impl Run<'_> {
    /// Returns the active [`comm::GpuComm`] if `comm` is backed by a GPU
    /// transport (`CudaIpc` or `Nccl`) and the current walk should emit GPU
    /// ops (`Live`, or `CaptureOnly` while recording a CUDA Graph). Returns
    /// `Ok(None)` when `comm` is a GPU channel in non-capturing arming warmup
    /// (clean no-op), or `Err(())` when `comm` is not a GPU transport channel.
    fn gpu_comm_for(
        &self,
        comm: poem_ir::CommId,
    ) -> std::result::Result<Option<&comm::GpuComm>, ()> {
        match self.gpu_comm() {
            crate::run::GpuCommMode::Disabled => Err(()),
            crate::run::GpuCommMode::CaptureOnly(gc) if gc.has_channel(comm) => {
                if crate::device::graph::is_capturing(self.ctx().stream()) {
                    Ok(Some(gc))
                } else {
                    Ok(None)
                }
            }
            crate::run::GpuCommMode::Live(gc) if gc.has_channel(comm) => Ok(Some(gc)),
            _ => Err(()),
        }
    }

    /// Whether `id` is a capturing lane's row (`Dim::Capturing`), which no
    /// arena value holds.
    fn capture_row(&self, id: poem_ir::ValueId) -> bool {
        matches!(
            &self.values()[id.0 as usize].ty,
            poem_ir::Ty::Tensor { shape, .. } if shape.first() == Some(&poem_ir::Dim::Capturing)
        )
    }

    fn collective(&mut self, op: &Collective) -> Result<(), Error> {
        match op {
            Collective::AllReduce { buf, comm, .. } if self.capture_row(*buf) => {
                if crate::sizing::active() {
                    return Ok(());
                }
                let Ok(rows) = self.capture_rows("collective.all_reduce") else {
                    return Ok(());
                };
                let Some((staged, intermediate)) = self.bindings().score_staged else {
                    return Err(backend(
                        "collective.all_reduce",
                        "TP score capture all_reduce requires a staged score buffer",
                    ));
                };
                let span = self.window().span();
                if span.lanes == 0 || rows.context == 0 {
                    return Ok(());
                }
                let elements = (span.lanes as usize).saturating_mul(rows.context as usize);
                let byte_off = (span.lane_offset as u64)
                    .saturating_mul(rows.context as u64)
                    .saturating_mul(size_of::<f32>() as u64);
                let stage_ptr = staged + byte_off;
                if !intermediate {
                    crate::kernels_cuda::attn::score::gather(
                        self.ctx(),
                        rows,
                        staged,
                        span.lane_offset,
                        span.lanes,
                    )?;
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    if let Some(gc) = maybe_gc {
                        gc.all_reduce(
                            *comm,
                            comm::ReduceOp::Sum,
                            poem_ir::Dtype::F32,
                            stage_ptr,
                            elements,
                            self.ctx().stream() as usize as u64,
                        )
                        .map_err(|e| backend("collective.all_reduce", e))?;
                    }
                    if !intermediate {
                        crate::kernels_cuda::attn::score::scatter(
                            self.ctx(),
                            rows,
                            staged,
                            span.lane_offset,
                            span.lanes,
                        )?;
                    }
                    return Ok(());
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => Ok(()),
                    crate::run::HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let nbytes = elements.saturating_mul(size_of::<f32>());
                        let mut raw = vec![0u8; nbytes];
                        crate::device::alloc::copy_d2h_on(self.ctx().stream(), stage_ptr, &mut raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        let mut vals = comm::decode_bytes_to_f32(poem_ir::Dtype::F32, &raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        hc.all_reduce_f32(*comm, comm::ReduceOp::Sum, &mut vals)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        comm::encode_f32_to_bytes(poem_ir::Dtype::F32, &vals, &mut raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        crate::device::alloc::copy_h2d_on(self.ctx().stream(), stage_ptr, &raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        if !intermediate {
                            crate::kernels_cuda::attn::score::scatter(
                                self.ctx(),
                                rows,
                                staged,
                                span.lane_offset,
                                span.lanes,
                            )?;
                        }
                        Ok(())
                    }
                    _ => {
                        let mut staged_tensor = Tensor {
                            ptr: stage_ptr,
                            rows: span.lanes,
                            width: rows.context,
                            dtype: poem_ir::Dtype::F32,
                        };
                        collective::all_reduce(self.ctx(), &mut staged_tensor)?;
                        if !intermediate {
                            crate::kernels_cuda::attn::score::scatter(
                                self.ctx(),
                                rows,
                                staged,
                                span.lane_offset,
                                span.lanes,
                            )?;
                        }
                        Ok(())
                    }
                }
            }
            Collective::AllReduce { buf, buf_out, comm } => {
                #[cfg(feature = "rocm")]
                let _ = buf_out;
                if crate::sizing::active() {
                    return Ok(());
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    let Some(gc) = maybe_gc else {
                        return Ok(());
                    };
                    let t = self.tensor(*buf);
                    let elements = (t.rows as usize).saturating_mul(t.width as usize);
                    gc.all_reduce(
                        *comm,
                        comm::ReduceOp::Sum,
                        t.dtype,
                        t.ptr,
                        elements,
                        self.ctx().stream() as usize as u64,
                    )
                    .map_err(|e| backend("collective.all_reduce", e))?;
                    return Ok(());
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => return Ok(()),
                    crate::run::HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let live_rows = self.window().span().rows;
                        let mut t = self.tensor(*buf);
                        t.rows = t.rows.min(live_rows);
                        let nbytes = tensor_bytes(t)?;
                        let mut raw = vec![0u8; nbytes];
                        crate::device::alloc::copy_d2h_on(self.ctx().stream(), t.ptr, &mut raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        let mut vals = comm::decode_bytes_to_f32(t.dtype, &raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        hc.all_reduce_f32(*comm, comm::ReduceOp::Sum, &mut vals)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        comm::encode_f32_to_bytes(t.dtype, &vals, &mut raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        crate::device::alloc::copy_h2d_on(self.ctx().stream(), t.ptr, &raw)
                            .map_err(|e| backend("collective.all_reduce", e))?;
                        return Ok(());
                    }
                    _ => {}
                }
                #[cfg(not(feature = "rocm"))]
                if let Some(peers) = self.ctx().peers()
                    && peers.world >= 2
                    && let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("collective.all_reduce")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "collective.all_reduce".to_owned(),
                        alt: 0,
                        ins: vec![Some(*buf), None, None, None].into(),
                        outs: vec![Some(*buf_out)].into(),
                        attrs: vec![
                            poem_ir::BoundAttr::U32(peers.world),
                            poem_ir::BoundAttr::Bool(true),
                        ]
                        .into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta::default(),
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(backend("collective.all_reduce", e));
                        }
                    }
                }
                collective::all_reduce(self.ctx(), &mut self.tensor(*buf))
            }
            Collective::AllGather { x, y, comm } => {
                if crate::sizing::active() {
                    return Ok(());
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    let Some(gc) = maybe_gc else {
                        return Ok(());
                    };
                    let src = self.tensor(*x);
                    let dst = self.tensor(*y);
                    let send_elements = (src.rows as usize).saturating_mul(src.width as usize);
                    gc.all_gather(
                        *comm,
                        src.dtype,
                        src.ptr,
                        dst.ptr,
                        send_elements,
                        src.rows,
                        src.width,
                        self.ctx().stream() as usize as u64,
                    )
                    .map_err(|e| backend("collective.all_gather", e))?;
                    return Ok(());
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => return Ok(()),
                    crate::run::HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let src = self.tensor(*x);
                        let dst = self.tensor(*y);
                        let src_bytes = tensor_bytes(src)?;
                        let dst_bytes = tensor_bytes(dst)?;
                        let mut send = vec![0u8; src_bytes];
                        let mut gathered = vec![0u8; dst_bytes];
                        crate::device::alloc::copy_d2h_on(self.ctx().stream(), src.ptr, &mut send)
                            .map_err(|e| backend("collective.all_gather", e))?;
                        hc.all_gather_bytes(*comm, &send, &mut gathered)
                            .map_err(|e| backend("collective.all_gather", e))?;
                        let payload = if src.rows > 1
                            && dst.rows == src.rows
                            && src.width > 0
                            && dst.width.is_multiple_of(src.width)
                        {
                            let world = (dst.width / src.width) as usize;
                            let rows = src.rows as usize;
                            let row_bytes = src_bytes / rows;
                            let mut out = vec![0u8; dst_bytes];
                            for r in 0..rows {
                                for w in 0..world {
                                    let s = (w * rows + r) * row_bytes;
                                    let d = (r * world + w) * row_bytes;
                                    out[d..d + row_bytes]
                                        .copy_from_slice(&gathered[s..s + row_bytes]);
                                }
                            }
                            out
                        } else {
                            gathered
                        };
                        crate::device::alloc::copy_h2d_on(self.ctx().stream(), dst.ptr, &payload)
                            .map_err(|e| backend("collective.all_gather", e))?;
                        return Ok(());
                    }
                    _ => {}
                }
                collective::all_gather(self.ctx(), self.tensor(*x), &mut self.tensor(*y))
            }
            Collective::ReduceScatter { x, y, comm } => {
                if crate::sizing::active() {
                    return Ok(());
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    let Some(gc) = maybe_gc else {
                        return Ok(());
                    };
                    let src = self.tensor(*x);
                    let dst = self.tensor(*y);
                    let recv_elements = (dst.rows as usize).saturating_mul(dst.width as usize);
                    gc.reduce_scatter(
                        *comm,
                        comm::ReduceOp::Sum,
                        src.dtype,
                        src.ptr,
                        dst.ptr,
                        recv_elements,
                        self.ctx().stream() as usize as u64,
                    )
                    .map_err(|e| backend("collective.reduce_scatter", e))?;
                    return Ok(());
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => return Ok(()),
                    crate::run::HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let src = self.tensor(*x);
                        let dst = self.tensor(*y);
                        let mut send_raw = vec![0u8; tensor_bytes(src)?];
                        let mut recv_raw = vec![0u8; tensor_bytes(dst)?];
                        crate::device::alloc::copy_d2h_on(
                            self.ctx().stream(),
                            src.ptr,
                            &mut send_raw,
                        )
                        .map_err(|e| backend("collective.reduce_scatter", e))?;
                        let send_f32 = comm::decode_bytes_to_f32(src.dtype, &send_raw)
                            .map_err(|e| backend("collective.reduce_scatter", e))?;
                        let recv_elems = (dst.rows as usize).saturating_mul(dst.width as usize);
                        let mut recv_f32 = vec![0.0f32; recv_elems];
                        hc.reduce_scatter_f32(*comm, comm::ReduceOp::Sum, &send_f32, &mut recv_f32)
                            .map_err(|e| backend("collective.reduce_scatter", e))?;
                        comm::encode_f32_to_bytes(dst.dtype, &recv_f32, &mut recv_raw)
                            .map_err(|e| backend("collective.reduce_scatter", e))?;
                        crate::device::alloc::copy_h2d_on(self.ctx().stream(), dst.ptr, &recv_raw)
                            .map_err(|e| backend("collective.reduce_scatter", e))?;
                        return Ok(());
                    }
                    _ => {}
                }
                collective::reduce_scatter(self.ctx(), self.tensor(*x), &mut self.tensor(*y))
            }
            Collective::Send { x, comm, tag, .. } if self.capture_row(*x) => {
                if crate::sizing::active() {
                    return Ok(());
                }
                let Ok(rows) = self.capture_rows("collective.send") else {
                    return Ok(());
                };
                let Some((staged, intermediate)) = self.bindings().score_staged else {
                    return Err(backend(
                        "collective.send",
                        "cross-PP score capture send requires a staged score buffer",
                    ));
                };
                let span = self.window().span();
                if span.lanes == 0 || rows.context == 0 {
                    return Ok(());
                }
                let row_bytes = (rows.context as usize).saturating_mul(size_of::<f32>());
                let byte_off = (span.lane_offset as u64).saturating_mul(row_bytes as u64);
                let nbytes = (span.lanes as usize).saturating_mul(row_bytes);
                let stage_ptr = staged + byte_off;
                if !intermediate {
                    crate::kernels_cuda::attn::score::gather(
                        self.ctx(),
                        rows,
                        staged,
                        span.lane_offset,
                        span.lanes,
                    )?;
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    let Some(gc) = maybe_gc else {
                        return Ok(());
                    };
                    return gc
                        .send_pp(
                            *comm,
                            *tag,
                            stage_ptr,
                            nbytes,
                            self.ctx().stream() as usize as u64,
                        )
                        .map_err(|e| backend("collective.send", e));
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => Ok(()),
                    crate::run::HostCommMode::Disabled => Err(backend(
                        "collective.send",
                        "cross-PP score capture send requires a configured GPU or host comm channel",
                    )),
                    crate::run::HostCommMode::Live(hc) => {
                        let mut raw = vec![0u8; nbytes];
                        crate::device::alloc::copy_d2h_on(self.ctx().stream(), stage_ptr, &mut raw)
                            .map_err(|e| backend("collective.send", e))?;
                        hc.send_bytes(*comm, *tag, &raw)
                            .map_err(|e| backend("collective.send", e))
                    }
                }
            }
            Collective::Send { x, comm, tag, .. } => {
                if crate::sizing::active() {
                    return Ok(());
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    let Some(gc) = maybe_gc else {
                        return Ok(());
                    };
                    let t = self.tensor(*x);
                    let nbytes = tensor_bytes(t)?;
                    return gc
                        .send_pp(
                            *comm,
                            *tag,
                            t.ptr,
                            nbytes,
                            self.ctx().stream() as usize as u64,
                        )
                        .map_err(|e| backend("collective.send", e));
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => Ok(()),
                    crate::run::HostCommMode::Disabled => Err(backend(
                        "collective.send",
                        "pipeline P2P send requires a configured GPU or host comm channel",
                    )),
                    crate::run::HostCommMode::Live(hc) => {
                        let live_rows = self.window().span().rows;
                        let mut t = self.tensor(*x);
                        t.rows = t.rows.min(live_rows);
                        let nbytes = tensor_bytes(t)?;
                        let mut raw = vec![0u8; nbytes];
                        crate::device::alloc::copy_d2h_on(self.ctx().stream(), t.ptr, &mut raw)
                            .map_err(|e| backend("collective.send", e))?;
                        hc.send_bytes(*comm, *tag, &raw)
                            .map_err(|e| backend("collective.send", e))
                    }
                }
            }
            Collective::Recv { y, comm, tag, .. } if self.capture_row(*y) => {
                if crate::sizing::active() {
                    return Ok(());
                }
                let Ok(rows) = self.capture_rows("collective.recv") else {
                    return Ok(());
                };
                let Some((staged, intermediate)) = self.bindings().score_staged else {
                    return Err(backend(
                        "collective.recv",
                        "cross-PP score capture recv requires a staged score buffer",
                    ));
                };
                let span = self.window().span();
                if span.lanes == 0 || rows.context == 0 {
                    return Ok(());
                }
                let row_bytes = (rows.context as usize).saturating_mul(size_of::<f32>());
                let byte_off = (span.lane_offset as u64).saturating_mul(row_bytes as u64);
                let nbytes = (span.lanes as usize).saturating_mul(row_bytes);
                let stage_ptr = staged + byte_off;
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    if let Some(gc) = maybe_gc {
                        gc.recv_pp(
                            *comm,
                            *tag,
                            stage_ptr,
                            nbytes,
                            self.ctx().stream() as usize as u64,
                        )
                        .map_err(|e| backend("collective.recv", e))?;
                        // On a multi-rank TP receiving stage (`local_rank > 1`), only
                        // TP rank 0 (`local_rank == 1`) seeds the received prior-stage
                        // score sum; non-zero TP ranks zero their local capture buffer
                        // asynchronously so downstream `AllReduce(Sum)` never multiplies
                        // prior stages.
                        if gc.channel(*comm).is_some_and(|ch| ch.local_rank > 1) {
                            crate::device::alloc::zero_span_on(
                                self.ctx().stream(),
                                stage_ptr,
                                nbytes,
                            )
                            .map_err(|e| backend("collective.recv", e))?;
                        }
                    }
                    // Run scatter even on CaptureOnly warmup (keys_at is 0 -> no-op) so
                    // the CUfunction is pre-loaded before CUDA Graph capture begins.
                    if !intermediate {
                        crate::kernels_cuda::attn::score::scatter(
                            self.ctx(),
                            rows,
                            staged,
                            span.lane_offset,
                            span.lanes,
                        )?;
                    }
                    return Ok(());
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => Ok(()),
                    crate::run::HostCommMode::Disabled => Err(backend(
                        "collective.recv",
                        "cross-PP score capture recv requires a configured GPU or host comm channel",
                    )),
                    crate::run::HostCommMode::Live(hc) => {
                        let mut raw = hc
                            .recv_bytes(*comm, *tag)
                            .map_err(|e| backend("collective.recv", e))?;
                        if raw.len() != nbytes {
                            return Err(backend(
                                "collective.recv",
                                format!(
                                    "cross-PP score recv byte size mismatch on {comm:?}: expected {nbytes}, got {}",
                                    raw.len()
                                ),
                            ));
                        }
                        // On a multi-rank TP receiving stage (`local_rank > 1`), only
                        // TP rank 0 (`local_rank == 1`) seeds the received prior-stage
                        // score sum; non-zero TP ranks zero their local capture buffer
                        // so downstream `AllReduce(Sum)` never multiplies prior stages.
                        if hc.channel(*comm).is_some_and(|ch| ch.local_rank > 1) {
                            raw.fill(0);
                        }
                        crate::device::alloc::copy_h2d_on(self.ctx().stream(), stage_ptr, &raw)
                            .map_err(|e| backend("collective.recv", e))?;
                        if !intermediate {
                            crate::kernels_cuda::attn::score::scatter(
                                self.ctx(),
                                rows,
                                staged,
                                span.lane_offset,
                                span.lanes,
                            )?;
                        }
                        Ok(())
                    }
                }
            }
            Collective::Recv { y, comm, tag, .. } => {
                if crate::sizing::active() {
                    return Ok(());
                }
                if let Ok(maybe_gc) = self.gpu_comm_for(*comm) {
                    let Some(gc) = maybe_gc else {
                        return Ok(());
                    };
                    let t = self.tensor(*y);
                    let nbytes = tensor_bytes(t)?;
                    return gc
                        .recv_pp(
                            *comm,
                            *tag,
                            t.ptr,
                            nbytes,
                            self.ctx().stream() as usize as u64,
                        )
                        .map_err(|e| backend("collective.recv", e));
                }
                match self.host_comm() {
                    crate::run::HostCommMode::DryNoOp => Ok(()),
                    crate::run::HostCommMode::Disabled => Err(backend(
                        "collective.recv",
                        "pipeline P2P recv requires a configured GPU or host comm channel",
                    )),
                    crate::run::HostCommMode::Live(hc) => {
                        let live_rows = self.window().span().rows;
                        let mut t = self.tensor(*y);
                        t.rows = t.rows.min(live_rows);
                        let expected = tensor_bytes(t)?;
                        let raw = hc
                            .recv_bytes(*comm, *tag)
                            .map_err(|e| backend("collective.recv", e))?;
                        if raw.len() != expected {
                            return Err(backend(
                                "collective.recv",
                                format!(
                                    "P2P recv byte size mismatch on {comm:?}: expected {expected} ({}x{} {:?}), got {}",
                                    t.rows,
                                    t.width,
                                    t.dtype,
                                    raw.len()
                                ),
                            ));
                        }
                        crate::device::alloc::copy_h2d_on(self.ctx().stream(), t.ptr, &raw)
                            .map_err(|e| backend("collective.recv", e))
                    }
                }
            }
            Collective::Dispatch {
                x,
                routes,
                weights,
                top_k,
                layer,
                rows,
                local,
                row_weights,
                origin,
                counts,
                ..
            } => {
                const OP: &str = "collective.dispatch";
                // A size-only walk (`crate::sizing`) moves nothing, and a
                // dispatch takes no slab: its landing is the group's seats,
                // which a rank staged ahead of its group has yet to join.
                if crate::sizing::active() {
                    return Ok(());
                }
                let ep = self
                    .ep_rank()
                    .ok_or_else(|| backend(OP, "this rank is in no expert-parallel group"))?;
                let place = ep
                    .placement(*layer)
                    .ok_or_else(|| backend(OP, format!("no placement for layer {layer}")))?;
                let x = self.tensor(*x);
                let step = self.bucket();
                if x.rows > step {
                    return Err(backend(
                        OP,
                        format!("{} rows past the step's bucket of {step}", x.rows),
                    ));
                }
                let tokens = Tokens {
                    x,
                    routes: self.tensor(*routes),
                    weights: weights.map(|w| self.tensor(w)),
                    step,
                };
                let landing: Vec<Landing> = ep
                    .wires
                    .iter()
                    .map(|w| w.landing(step, *top_k, x.width, x.dtype, weights.is_some()))
                    .collect();
                let own = landing[ep.rank as usize];
                seated(OP, own.rows, self.tensor(*rows))?;
                seated(OP, own.local, self.tensor(*local))?;
                seated(OP, own.origin, self.tensor(*origin))?;
                if let (Some(on), Some(value)) = (own.row_weights, *row_weights) {
                    seated(OP, on, self.tensor(value))?;
                }
                let mut counts = self.tensor(*counts);
                let stream = self.ctx().stream();
                fence(OP, ep, stream)?;
                collective::dispatch(
                    self.ctx(),
                    &ep.wire().ep,
                    place,
                    tokens,
                    &landing,
                    &mut counts,
                )?;
                fence(OP, ep, stream)
            }
            Collective::Combine {
                y,
                origin,
                local,
                top_k,
                routed,
                ..
            } => {
                const OP: &str = "collective.combine";
                // As a dispatch: a size-only walk moves nothing, and the
                // combine's buffers are the group's seats.
                if crate::sizing::active() {
                    return Ok(());
                }
                let ep = self
                    .ep_rank()
                    .ok_or_else(|| backend(OP, "this rank is in no expert-parallel group"))?;
                let y = self.tensor(*y);
                let local = self.tensor(*local);
                let step = self.bucket();
                let landing = Landing {
                    rows: Tensor::ABSENT,
                    local,
                    row_weights: None,
                    origin: self.tensor(*origin),
                };
                let back: Vec<Tensor> = ep
                    .wires
                    .iter()
                    .map(|w| w.routed(step, *top_k, y.width, y.dtype))
                    .collect();
                seated(OP, back[ep.rank as usize], self.tensor(*routed))?;
                let stream = self.ctx().stream();
                fence(OP, ep, stream)?;
                collective::combine(self.ctx(), &ep.wire().ep, &landing, y, &back)?;
                fence(OP, ep, stream)
            }
        }
    }
}

/// A quiet point on each side of a collective while the group fences them
/// (`EpRank::fence`, as it arms).
fn fence(
    op: &'static str,
    ep: &crate::ep::EpRank,
    stream: *mut core::ffi::c_void,
) -> Result<(), Error> {
    ep.fence(stream).map_err(|why| backend(op, why))
}

/// Byte size of a dense CUDA activation tensor (`rows * width * elem_bytes`).
fn tensor_bytes(t: Tensor) -> Result<usize, Error> {
    let elem = poem_compiler::arena::elem_bytes(t.dtype).ok_or_else(|| {
        backend(
            "collective",
            format!("unsupported tensor dtype {:?} for collective", t.dtype),
        )
    })? as usize;
    (t.rows as usize)
        .checked_mul(t.width as usize)
        .and_then(|n| n.checked_mul(elem))
        .ok_or_else(|| backend("collective", "tensor byte size overflow"))
}

/// Refuses an IR value the fire did not seat on the EP buffer its peers
/// write (`ep::Seats`): its readers would read rows nobody wrote.
fn seated(op: &'static str, on: Tensor, value: Tensor) -> Result<(), Error> {
    if value.ptr == on.ptr && value.rows <= on.rows {
        Ok(())
    } else {
        Err(backend(
            op,
            "an IR value not seated on its expert-parallel buffer",
        ))
    }
}
