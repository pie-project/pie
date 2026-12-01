//! GPU-to-GPU collective and P2P transport layer ([`GpuComm`]):
//! - `CudaIpc` / `Nccl`: NVIDIA same-node IPC & NCCL collectives/P2P (`feature = "cuda"`).
//! - `HipIpc` / `Rccl`: AMD ROCm same-node HIP IPC & RCCL collectives/P2P (`feature = "rocm"`).

#![allow(unsafe_code)]

#[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
#[path = "gpu_rocm.rs"]
mod rocm_impl;

use std::collections::BTreeMap;

use poem_ir::{CommId, Dtype};

use crate::{CommChannelConfig, CommConfig, CommError, CommResult, CommTransportKind, ReduceOp};

/// Device pointer represented as a `Send + Sync`-safe `u64` address.
pub type DevicePtr = u64;

/// Opaque CUDA/HIP/GPU stream handle represented as a `Send + Sync`-safe `u64`.
pub type StreamHandle = u64;

enum GpuChannel {
    #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
    CudaIpc(cuda_impl::CudaIpcTransport),
    #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
    Nccl(cuda_impl::NcclTransport),
    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    HipIpc(rocm_impl::HipIpcTransport),
    #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
    Rccl(rocm_impl::RcclTransport),
    /// Passive non-zero TP rank on a sending PP stage: rank 0 already sends
    /// the replicated boundary activation to Stage `s + 1`, so this rank is a
    /// zero-work, zero-host-sync no-op on `send_pp`.
    #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
    Passive,
}

#[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
macro_rules! dispatch_channel {
    ($ch:expr, $t:ident => $body:expr) => {
        match $ch {
            #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
            GpuChannel::CudaIpc($t) => $body,
            #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
            GpuChannel::Nccl($t) => $body,
            #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
            GpuChannel::HipIpc($t) => $body,
            #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
            GpuChannel::Rccl($t) => $body,
            GpuChannel::Passive => Err(CommError::InvalidConfig(
                "collective operation called on passive PpEdge sender channel".into(),
            )),
        }
    };
}

/// Per-`CommId` GPU transport router owning closed `CudaIpc` / `Nccl` / `HipIpc` / `Rccl` channels.
pub struct GpuComm {
    channels: BTreeMap<CommId, (CommChannelConfig, GpuChannel)>,
}

impl std::fmt::Debug for GpuComm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let summary: Vec<_> = self
            .channels
            .iter()
            .map(|(&id, (c, _))| (id, c.transport))
            .collect();
        f.debug_struct("GpuComm")
            .field("channels", &summary)
            .finish()
    }
}

impl GpuComm {
    #[must_use]
    pub fn empty() -> Self {
        Self {
            channels: BTreeMap::new(),
        }
    }

    /// Opens all `CudaIpc`, `Nccl`, `HipIpc`, and `Rccl` channels declared in `config` on `device_ordinal`.
    pub fn open(
        config: &CommConfig,
        auth_token: Option<String>,
        device_ordinal: i32,
    ) -> CommResult<Self> {
        let gpu_channels: Vec<_> = config
            .channels
            .iter()
            .filter(|ch| {
                matches!(
                    ch.transport,
                    CommTransportKind::CudaIpc
                        | CommTransportKind::Nccl
                        | CommTransportKind::HipIpc
                        | CommTransportKind::Rccl
                )
            })
            .collect();
        if gpu_channels.is_empty() {
            return Ok(Self::empty());
        }
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            let mut channels = BTreeMap::new();
            for ch in gpu_channels {
                if matches!(ch.kind, crate::CommGroupKind::PpEdge { .. })
                    && (ch.world_size == 0 || ch.peers.is_empty())
                {
                    channels.insert(ch.id, (ch.clone(), GpuChannel::Passive));
                    continue;
                }
                let chan = match ch.transport {
                    #[cfg(feature = "cuda")]
                    CommTransportKind::CudaIpc => {
                        GpuChannel::CudaIpc(cuda_impl::CudaIpcTransport::open(
                            ch,
                            auth_token.as_deref(),
                            device_ordinal,
                        )?)
                    }
                    #[cfg(feature = "cuda")]
                    CommTransportKind::Nccl => GpuChannel::Nccl(cuda_impl::NcclTransport::open(
                        ch,
                        auth_token.as_deref(),
                        device_ordinal,
                    )?),
                    #[cfg(not(feature = "cuda"))]
                    CommTransportKind::CudaIpc | CommTransportKind::Nccl => {
                        return Err(CommError::Unsupported(
                            "CudaIpc/Nccl GPU transport requires building `comm` with feature `cuda`".into(),
                        ));
                    }
                    #[cfg(feature = "rocm")]
                    CommTransportKind::HipIpc => {
                        GpuChannel::HipIpc(rocm_impl::HipIpcTransport::open(
                            ch,
                            auth_token.as_deref(),
                            device_ordinal,
                        )?)
                    }
                    #[cfg(feature = "rocm")]
                    CommTransportKind::Rccl => GpuChannel::Rccl(rocm_impl::RcclTransport::open(
                        ch,
                        auth_token.as_deref(),
                        device_ordinal,
                    )?),
                    #[cfg(not(feature = "rocm"))]
                    CommTransportKind::HipIpc | CommTransportKind::Rccl => {
                        return Err(CommError::Unsupported(
                            "HipIpc/Rccl GPU transport requires building `comm` with feature `rocm`".into(),
                        ));
                    }
                    _ => unreachable!(),
                };
                channels.insert(ch.id, (ch.clone(), chan));
            }
            Ok(Self { channels })
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (auth_token, device_ordinal);
            Err(CommError::Unsupported(
                "GPU transport requires building `comm` with feature `cuda` or `rocm` on native targets".into(),
            ))
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    #[must_use]
    pub fn has_channel(&self, comm: CommId) -> bool {
        self.channels.contains_key(&comm)
    }

    /// Returns a human-readable reason if any underlying GPU IPC channel has
    /// observed a peer disconnect/abort and unblocked its waiting streams.
    /// Zero-lock single atomic load on the healthy fast path.
    #[must_use]
    pub fn abort_reason(&self) -> Option<String> {
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        for (_, ch) in self.channels.values() {
            if let GpuChannel::CudaIpc(t) = ch
                && let Some(reason) = t.abort_reason()
            {
                return Some(reason);
            }
        }
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        for (_, ch) in self.channels.values() {
            if let GpuChannel::HipIpc(t) = ch
                && let Some(reason) = t.abort_reason()
            {
                return Some(reason);
            }
        }
        None
    }

    /// Fails every same-node IPC channel on this rank: the pinned abort
    /// word each one's wait kernel polls is raised (one CPU store, no
    /// driver call), so a wait queued on a stream for a peer that will
    /// never answer is released, the stream drains, and teardown does not
    /// hang on it; every operation after refuses with `reason`. The
    /// NCCL / RCCL channels are left as they are. Idempotent.
    pub fn abort(&self, reason: &str) {
        let _ = reason;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        for (_, ch) in self.channels.values() {
            match ch {
                #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
                GpuChannel::CudaIpc(t) => t.abort(reason),
                #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
                GpuChannel::HipIpc(t) => t.abort(reason),
                _ => {}
            }
        }
    }

    #[must_use]
    pub fn transport_kind(&self) -> CommTransportKind {
        self.channels
            .values()
            .next()
            .map_or(CommTransportKind::CudaIpc, |(cfg, _)| cfg.transport)
    }

    #[must_use]
    pub fn channel(&self, comm: CommId) -> Option<&CommChannelConfig> {
        self.channels.get(&comm).map(|(cfg, _)| cfg)
    }

    #[must_use]
    pub fn channel_of_kind(&self, kind: crate::CommGroupKind) -> Option<&CommChannelConfig> {
        self.channels
            .values()
            .find(|(c, _)| c.kind == kind)
            .map(|(c, _)| c)
    }

    pub fn rank(&self, comm: CommId) -> CommResult<u32> {
        Ok(self.get(comm)?.0.local_rank)
    }

    pub fn world_size(&self, comm: CommId) -> CommResult<u32> {
        Ok(self.get(comm)?.0.world_size)
    }

    fn get(&self, comm: CommId) -> CommResult<(&CommChannelConfig, &GpuChannel)> {
        self.channels
            .get(&comm)
            .map(|(cfg, c)| (cfg, c))
            .ok_or(CommError::UnknownChannel(comm))
    }

    fn peer_rank_for(ch: &CommChannelConfig, pp_default: u32) -> CommResult<u32> {
        match ch.kind {
            crate::CommGroupKind::PpEdge { .. } => Ok(pp_default),
            _ => ch
                .peers
                .first()
                .map(|p| p.rank)
                .ok_or_else(|| CommError::InvalidConfig(format!("no peer rank on {:?}", ch.id))),
        }
    }

    pub fn all_reduce(
        &self,
        comm: CommId,
        op: ReduceOp,
        dtype: Dtype,
        ptr: DevicePtr,
        elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            dispatch_channel!(ch, t => t.all_reduce(op, dtype, ptr, elements, stream))
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (op, dtype, ptr, elements, stream);
            match *ch {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn all_gather(
        &self,
        comm: CommId,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        send_elements: usize,
        rows: u32,
        width: u32,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            dispatch_channel!(ch, t => t.all_gather(dtype, send_ptr, recv_ptr, send_elements, rows, width, stream))
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (
                dtype,
                send_ptr,
                recv_ptr,
                send_elements,
                rows,
                width,
                stream,
            );
            match *ch {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reduce_scatter(
        &self,
        comm: CommId,
        op: ReduceOp,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        recv_elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            dispatch_channel!(ch, t => t.reduce_scatter(op, dtype, send_ptr, recv_ptr, recv_elements, stream))
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (op, dtype, send_ptr, recv_ptr, recv_elements, stream);
            match *ch {}
        }
    }

    pub fn broadcast(
        &self,
        comm: CommId,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            dispatch_channel!(ch, t => t.broadcast(root, ptr, bytes, stream))
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (root, ptr, bytes, stream);
            match *ch {}
        }
    }

    pub fn send(
        &self,
        comm: CommId,
        dst_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            dispatch_channel!(ch, t => t.send(dst_rank, tag, ptr, bytes, stream))
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (dst_rank, tag, ptr, bytes, stream);
            match *ch {}
        }
    }

    pub fn recv(
        &self,
        comm: CommId,
        src_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
        {
            dispatch_channel!(ch, t => t.recv(src_rank, tag, ptr, bytes, stream))
        }
        #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
        {
            let _ = (src_rank, tag, ptr, bytes, stream);
            match *ch {}
        }
    }

    pub fn send_pp(
        &self,
        comm: CommId,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (cfg, ch) = self.get(comm)?;
        if matches!(cfg.kind, crate::CommGroupKind::PpEdge { .. })
            && (cfg.world_size == 0 || cfg.peers.is_empty())
        {
            return Ok(());
        }
        if cfg.world_size > 2 {
            #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
            {
                return dispatch_channel!(ch, t => t.broadcast_stage(0, ptr, bytes, stream));
            }
            #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
            {
                let _ = (tag, ptr, bytes, stream);
                match *ch {}
            }
        }
        let dst_rank = Self::peer_rank_for(cfg, 1)?;
        self.send(comm, dst_rank, tag, ptr, bytes, stream)
    }

    pub fn recv_pp(
        &self,
        comm: CommId,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (cfg, ch) = self.get(comm)?;
        if cfg.world_size > 2 {
            #[cfg(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32")))]
            {
                return dispatch_channel!(ch, t => t.broadcast_stage(0, ptr, bytes, stream));
            }
            #[cfg(not(all(any(feature = "cuda", feature = "rocm"), not(target_arch = "wasm32"))))]
            {
                let _ = (tag, ptr, bytes, stream);
                match *ch {}
            }
        }
        let src_rank = Self::peer_rank_for(cfg, 0)?;
        self.recv(comm, src_rank, tag, ptr, bytes, stream)
    }

    pub fn broadcast_overlay(
        &self,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let comm_id = self
            .channel_of_kind(crate::CommGroupKind::OverlayFeedback)
            .map(|cfg| cfg.id)
            .ok_or_else(|| {
                CommError::InvalidConfig("no OverlayFeedback GPU channel configured".into())
            })?;
        self.broadcast(comm_id, root, ptr, bytes, stream)
    }

    /// Runs local D2D copies directly on `stream` outside any NCCL/RCCL group.
    pub fn copy_d2d_batch(
        &self,
        copies: &[(DevicePtr, DevicePtr, usize)],
        stream: StreamHandle,
    ) -> CommResult<()> {
        let is_rocm = matches!(
            self.transport_kind(),
            CommTransportKind::HipIpc | CommTransportKind::Rccl
        );
        #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
        if is_rocm {
            for &(src_ptr, dst_ptr, bytes) in copies {
                if bytes > 0 && src_ptr != dst_ptr {
                    rocm_impl::memcpy_d2d_async(dst_ptr, src_ptr, bytes, stream)?;
                }
            }
            return Ok(());
        }
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        if !is_rocm {
            for &(src_ptr, dst_ptr, bytes) in copies {
                if bytes > 0 && src_ptr != dst_ptr {
                    cuda_impl::memcpy_d2d_async(dst_ptr, src_ptr, bytes, stream)?;
                }
            }
            return Ok(());
        }
        let _ = (stream, is_rocm);
        if copies.iter().any(|&(s, d, b)| b > 0 && s != d) {
            return Err(CommError::Unsupported(
                "local GPU D2D copy requires feature `cuda` or `rocm`".into(),
            ));
        }
        Ok(())
    }

    /// Executes GPU expert slot moves on `comm` and `stream`.
    /// `batched == true`: conflict-free simultaneous P2P (local copies outside NCCL/RCCL group,
    /// cross-rank moves batched in one `ncclGroupStart`/`End`).
    /// `batched == false`: sequential `SPARE_SLOT`-ordered moves (each move strictly ordered).
    pub fn exchange_expert_slots(
        &self,
        comm: CommId,
        moves: &[(u32, u32, DevicePtr, DevicePtr, usize)],
        batched: bool,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (ch, _) = self.get(comm)?;
        let my_rank = ch.local_rank;
        let transport = ch.transport;

        let with_comm_group = |f: &mut dyn FnMut() -> CommResult<()>| -> CommResult<()> {
            #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
            if transport == CommTransportKind::Nccl {
                cuda_impl::nccl_group_start()?;
                let r = f();
                let end = cuda_impl::nccl_group_end();
                r?;
                return end;
            }
            #[cfg(all(feature = "rocm", not(target_arch = "wasm32")))]
            if transport == CommTransportKind::Rccl {
                rocm_impl::rccl_group_start()?;
                let r = f();
                let end = rocm_impl::rccl_group_end();
                r?;
                return end;
            }
            let _ = transport;
            f()
        };

        let issue_p2p =
            |idx: usize, src: u32, dst: u32, sptr: DevicePtr, dptr: DevicePtr, bytes: usize| {
                let tag = u32::try_from(idx).unwrap_or(u32::MAX);
                if src == my_rank {
                    self.send(comm, dst, tag, sptr, bytes, stream)
                } else if dst == my_rank {
                    self.recv(comm, src, tag, dptr, bytes, stream)
                } else {
                    Ok(())
                }
            };

        if !batched {
            for (idx, &(src, dst, sptr, dptr, bytes)) in moves.iter().enumerate() {
                if bytes == 0 {
                    continue;
                }
                if src == my_rank && dst == my_rank {
                    self.copy_d2d_batch(&[(sptr, dptr, bytes)], stream)?;
                } else if src == my_rank || dst == my_rank {
                    with_comm_group(&mut || issue_p2p(idx, src, dst, sptr, dptr, bytes))?;
                }
            }
            return Ok(());
        }

        for &(src, dst, sptr, dptr, bytes) in moves {
            if bytes > 0 && src == my_rank && dst == my_rank {
                self.copy_d2d_batch(&[(sptr, dptr, bytes)], stream)?;
            }
        }
        with_comm_group(&mut || {
            for (idx, &(src, dst, sptr, dptr, bytes)) in moves.iter().enumerate() {
                if bytes > 0 && !(src == my_rank && dst == my_rank) {
                    issue_p2p(idx, src, dst, sptr, dptr, bytes)?;
                }
            }
            Ok(())
        })
    }
}

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
mod cuda_impl {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use std::ffi::CString;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    use cudarc::driver::sys as dr;
    use cudarc::nccl::sys as nccl;
    use cudarc::runtime::sys as rt;
    use poem_ir::Dtype;

    use super::{DevicePtr, StreamHandle};
    use crate::bridge::parse_transport_addr;
    use crate::handshake::CommHandshake;
    use crate::host::{FaultWatcherCloser, HostClient};
    use crate::{
        CollectiveBackend, CommAuth, CommChannelConfig, CommError, CommResult, CommTransportKind,
        ReduceOp,
    };

    const MAX_IPC_RANKS: usize = 8;
    const STAGE_BYTES: usize = 16 * 1024 * 1024;
    const OVERLAY_BYTES: usize = 64 * 1024;
    const FLAG_STRIDE: usize = 128;
    const CTRL_BYTES: usize = 4 * MAX_IPC_RANKS * FLAG_STRIDE;
    const PEER_TABLE_BYTES: usize = MAX_IPC_RANKS * 8;
    const TOTAL_SLAB_BYTES: usize = STAGE_BYTES + OVERLAY_BYTES + CTRL_BYTES + PEER_TABLE_BYTES;

    const OFF_OVERLAY: u64 = STAGE_BYTES as u64;
    const OFF_READY: u64 = (STAGE_BYTES + OVERLAY_BYTES) as u64;
    const OFF_DONE: u64 = OFF_READY + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;
    const OFF_OV_READY: u64 = OFF_DONE + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;
    const OFF_OV_DONE: u64 = OFF_OV_READY + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;
    const OFF_PEERS: u64 = OFF_OV_DONE + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;

    /// Generates the 3 specialized looped PTX 7.0 reduction kernels (`f32`, `bf16` with NaN
    /// preservation, and `f16`) from one shared template (zero runtime branch overhead).
    fn build_reduce_ptx() -> String {
        fn kernel(
            name: &str,
            shift: u32,
            extra_regs: &str,
            load0: &str,
            load1: &str,
            store: &str,
        ) -> String {
            format!(
                r#".visible .entry {name}(
    .param .u64 p_dst, .param .u64 p_peers, .param .u64 p_off,
    .param .u32 p_world, .param .u32 p_op, .param .u64 p_n
) {{
    .reg .pred %p<6>; .reg .u32 %r<12>; .reg .u64 %rd<7>; .reg .f32 %f<2>; {extra_regs}
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2; cvt.u64.u32 %rd0, %r3;
    ld.param.u64 %rd1, [p_n]; setp.ge.u64 %p0, %rd0, %rd1; @%p0 bra DONE;
    shl.b64 %rd2, %rd0, {shift};
    ld.param.u64 %rd3, [p_peers]; ld.param.u64 %rd4, [p_off]; add.u64 %rd4, %rd4, %rd2;
    ld.param.u32 %r4, [p_world]; ld.param.u32 %r5, [p_op];
    setp.eq.u32 %p1, %r5, 0; setp.eq.u32 %p2, %r5, 1; setp.eq.u32 %p3, %r5, 2;
    ld.global.u64 %rd5, [%rd3]; add.u64 %rd5, %rd5, %rd4;
    {load0}
    mov.u32 %r6, 1;
LOOP:
    setp.ge.u32 %p4, %r6, %r4; @%p4 bra STORE;
    mul.wide.u32 %rd6, %r6, 8; add.u64 %rd6, %rd3, %rd6;
    ld.global.u64 %rd5, [%rd6]; add.u64 %rd5, %rd5, %rd4;
    {load1}
    @%p1 add.f32 %f0, %f0, %f1; @%p2 max.f32 %f0, %f0, %f1; @%p3 min.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1; bra LOOP;
STORE:
    {store}
DONE:
    ret;
}}
"#
            )
        }
        let f32_k = kernel(
            "pie_ipc_reduce_f32",
            2,
            "",
            "ld.global.f32 %f0, [%rd5];",
            "ld.global.f32 %f1, [%rd5];",
            "ld.param.u64 %rd5, [p_dst]; add.u64 %rd5, %rd5, %rd2; st.global.f32 [%rd5], %f0;",
        );
        let bf16_k = kernel(
            "pie_ipc_reduce_bf16",
            1,
            ".reg .u16 %h<3>;",
            "ld.global.u16 %h0, [%rd5]; cvt.u32.u16 %r7, %h0; shl.b32 %r7, %r7, 16; mov.b32 %f0, %r7;",
            "ld.global.u16 %h1, [%rd5]; cvt.u32.u16 %r7, %h1; shl.b32 %r7, %r7, 16; mov.b32 %f1, %r7;",
            "mov.b32 %r7, %f0; and.b32 %r10, %r7, 0x7fffffff; setp.gt.u32 %p5, %r10, 0x7f800000; \
             @%p5 bra IS_NAN; shr.b32 %r8, %r7, 16; and.b32 %r8, %r8, 1; add.u32 %r9, %r7, 32767; \
             add.u32 %r9, %r9, %r8; shr.b32 %r9, %r9, 16; bra WRITE; \
             IS_NAN: shr.b32 %r9, %r7, 16; or.b32 %r9, %r9, 0x0040; \
             WRITE: cvt.u16.u32 %h2, %r9; ld.param.u64 %rd5, [p_dst]; add.u64 %rd5, %rd5, %rd2; st.global.u16 [%rd5], %h2;",
        );
        let f16_k = kernel(
            "pie_ipc_reduce_f16",
            1,
            ".reg .b16 %h<3>;",
            "ld.global.b16 %h0, [%rd5]; cvt.f32.f16 %f0, %h0;",
            "ld.global.b16 %h1, [%rd5]; cvt.f32.f16 %f1, %h1;",
            "cvt.rn.f16.f32 %h2, %f0; ld.param.u64 %rd5, [p_dst]; add.u64 %rd5, %rd5, %rd2; st.global.b16 [%rd5], %h2;",
        );
        // Single-thread wait-and-clear kernel polling the local IPC peer flag
        // (`p_flag`) AND a host-mapped pinned abort word (`p_abort`).
        // Fast path: when `p_flag != 0` already, performs zero PCIe reads.
        // Fault path: `pie-ipc-watch` performs a single CPU atomic store to
        // `p_abort` with zero CUDA driver calls, avoiding WDDM/driver context-lock
        // deadlocks when the fire thread is blocked inside `cuGraphLaunch`.
        let wait_k = r#".visible .entry pie_ipc_wait_flag(
    .param .u64 p_flag, .param .u64 p_abort
) {
    .reg .pred %p<2>; .reg .u32 %r<3>; .reg .u64 %rd<2>;
    ld.param.u64 %rd0, [p_flag];
    ld.param.u64 %rd1, [p_abort];
WAIT_LOOP:
    ld.acquire.sys.global.u32 %r0, [%rd0];
    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra CLEAR;
    ld.acquire.sys.global.u32 %r1, [%rd1];
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra DONE;
    nanosleep.u32 128;
    bra WAIT_LOOP;
CLEAR:
    mov.u32 %r2, 0;
    st.release.sys.global.u32 [%rd0], %r2;
DONE:
    ret;
}
"#;
        format!(".version 7.0\n.target sm_70\n.address_size 64\n{f32_k}{bf16_k}{f16_k}{wait_k}")
    }

    fn rt_ok(call: &'static str, code: rt::cudaError_t) -> CommResult<()> {
        if code == rt::cudaError::cudaSuccess {
            Ok(())
        } else {
            Err(CommError::Transport(format!(
                "{call} failed with cudaError {}",
                code as i32
            )))
        }
    }

    fn dr_ok(call: &'static str, code: dr::CUresult) -> CommResult<()> {
        if code == dr::CUresult::CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CommError::Transport(format!(
                "{call} failed with CUresult {}",
                code as i32
            )))
        }
    }

    fn nccl_ok(call: &'static str, code: nccl::ncclResult_t) -> CommResult<()> {
        if code == nccl::ncclResult_t::ncclSuccess {
            Ok(())
        } else {
            Err(CommError::Transport(format!(
                "{call} failed with ncclResult {}",
                code as i32
            )))
        }
    }

    struct DeviceGuard(Option<i32>);

    impl DeviceGuard {
        fn push(ordinal: i32) -> CommResult<Self> {
            let mut prev: c_int = -1;
            // SAFETY: querying and setting thread-local CUDA device ordinal.
            let saved = unsafe {
                (rt::cudaGetDevice(&raw mut prev) == rt::cudaError::cudaSuccess).then_some(prev)
            };
            // SAFETY: binding requested CUDA device ordinal.
            rt_ok("cudaSetDevice", unsafe { rt::cudaSetDevice(ordinal) })?;
            Ok(Self(saved))
        }

        fn push_best_effort(ordinal: i32) -> Self {
            let mut prev: c_int = -1;
            // SAFETY: best-effort save/restore inside `Drop`.
            let saved = unsafe {
                let s = (rt::cudaGetDevice(&raw mut prev) == rt::cudaError::cudaSuccess)
                    .then_some(prev);
                let _ = rt::cudaSetDevice(ordinal);
                s
            };
            Self(saved)
        }
    }

    impl Drop for DeviceGuard {
        fn drop(&mut self) {
            if let Some(prev) = self.0 {
                // SAFETY: restoring previous thread-local CUDA device.
                unsafe {
                    let _ = rt::cudaSetDevice(prev);
                }
            }
        }
    }

    pub(super) fn nccl_group_start() -> CommResult<()> {
        // SAFETY: standard NCCL group batching call.
        nccl_ok("ncclGroupStart", unsafe { nccl::ncclGroupStart() })
    }

    pub(super) fn nccl_group_end() -> CommResult<()> {
        // SAFETY: pairs with `nccl_group_start`.
        nccl_ok("ncclGroupEnd", unsafe { nccl::ncclGroupEnd() })
    }

    pub(super) fn memcpy_d2d_async(
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: caller provides live device addresses valid for `bytes` on `stream`.
        rt_ok("cudaMemcpyAsync(D2D)", unsafe {
            rt::cudaMemcpyAsync(
                dst as usize as *mut c_void,
                src as usize as *const c_void,
                bytes,
                rt::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                stream as usize as rt::cudaStream_t,
            )
        })
    }

    fn memcpy_2d_d2d_async(
        dst: DevicePtr,
        dpitch: usize,
        src: DevicePtr,
        spitch: usize,
        width_bytes: usize,
        height: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        // SAFETY: caller provides valid 2D device spans and stream.
        rt_ok("cudaMemcpy2DAsync(D2D)", unsafe {
            rt::cudaMemcpy2DAsync(
                dst as usize as *mut c_void,
                dpitch,
                src as usize as *const c_void,
                spitch,
                width_bytes,
                height,
                rt::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                stream as usize as rt::cudaStream_t,
            )
        })
    }

    fn stream_write_u32(stream: StreamHandle, addr: u64, val: u32) -> CommResult<()> {
        // SAFETY: `addr` points to a 4-byte aligned flag word in a live IPC slab.
        dr_ok("cuStreamWriteValue32_v2", unsafe {
            dr::cuStreamWriteValue32_v2(
                stream as usize as dr::CUstream,
                addr,
                val,
                dr::CUstreamWriteValue_flags_enum::CU_STREAM_WRITE_VALUE_DEFAULT as c_uint,
            )
        })
    }

    fn connect_bootstrap(
        ch: &CommChannelConfig,
        auth_token: Option<&str>,
    ) -> CommResult<HostClient> {
        let peer = ch.peers.first().ok_or_else(|| {
            CommError::InvalidConfig(format!(
                "GPU channel {:?} has no bootstrap coordinator endpoint",
                ch.id
            ))
        })?;
        let addr = parse_transport_addr(CommTransportKind::Tcp, &peer.address)?;
        let mut hs = CommHandshake::new(ch.id, ch.local_rank, ch.world_size);
        if let CommAuth::SharedSecret { token_id } = &ch.auth {
            let secret = auth_token.ok_or_else(|| {
                CommError::Auth(format!(
                    "GPU channel {:?} requires shared secret `{token_id}`",
                    ch.id
                ))
            })?;
            hs.credential = Some(secret.to_string());
        }
        HostClient::connect(&addr, hs)
    }

    fn dtype_bytes(dtype: Dtype) -> CommResult<usize> {
        match dtype {
            Dtype::F32 | Dtype::I32 | Dtype::U32 => Ok(4),
            Dtype::Bf16 | Dtype::F16 | Dtype::I16 | Dtype::U16 => Ok(2),
            Dtype::U8 | Dtype::I8 | Dtype::E4m3 | Dtype::E5m2 | Dtype::E8m0 => Ok(1),
            other => Err(CommError::Unsupported(format!(
                "unsupported GPU collective dtype {other:?}"
            ))),
        }
    }

    struct IpcAbortState {
        aborted: AtomicBool,
        stopped: AtomicBool,
        reason: Mutex<Option<String>>,
    }

    impl IpcAbortState {
        fn new() -> Self {
            Self {
                aborted: AtomicBool::new(false),
                stopped: AtomicBool::new(false),
                reason: Mutex::new(None),
            }
        }

        fn reason(&self) -> Option<String> {
            if !self.aborted.load(Ordering::Acquire) {
                return None;
            }
            Some(
                self.reason
                    .lock()
                    .ok()
                    .and_then(|g| g.clone())
                    .unwrap_or_else(|| "CUDA IPC peer aborted".into()),
            )
        }
    }

    pub(super) struct CudaIpcTransport {
        rank: u32,
        world: u32,
        device_ordinal: i32,
        local_ptr: *mut c_void,
        abort_host_ptr: *mut c_void,
        abort_dev_ptr: u64,
        peer_ptrs: [u64; MAX_IPC_RANKS],
        module: dr::CUmodule,
        fn_reduce_f32: dr::CUfunction,
        fn_reduce_bf16: dr::CUfunction,
        fn_reduce_f16: dr::CUfunction,
        fn_wait_flag: dr::CUfunction,
        abort_state: Arc<IpcAbortState>,
        watch_closer: Option<FaultWatcherCloser>,
        watch_thread: Option<std::thread::JoinHandle<()>>,
        fault_after_ready: bool,
    }

    // SAFETY: device pointers, IPC handles, and loaded CUmodule/CUfunction handles are
    // immutable after `open`; caller drives each stream serially.
    unsafe impl Send for CudaIpcTransport {}
    // SAFETY: see above.
    unsafe impl Sync for CudaIpcTransport {}

    impl Drop for CudaIpcTransport {
        fn drop(&mut self) {
            self.abort_state.stopped.store(true, Ordering::Release);
            if !self.abort_host_ptr.is_null() {
                // SAFETY: `abort_host_ptr` is a 64-byte host-mapped pinned allocation;
                // release any GPU waiter before teardown without calling CUDA driver APIs.
                unsafe {
                    let word = &*(self.abort_host_ptr.cast::<AtomicU32>());
                    word.store(1, Ordering::Release);
                }
            }
            if let Some(closer) = self.watch_closer.take() {
                closer.close();
            }
            if let Some(handle) = self.watch_thread.take() {
                let _ = handle.join();
            }
            let _dev = DeviceGuard::push_best_effort(self.device_ordinal);
            // SAFETY: best-effort cleanup of resources owned by this transport;
            // the watcher thread has already exited above before `cudaFreeHost`.
            unsafe {
                for (r, &ptr) in self.peer_ptrs.iter().take(self.world as usize).enumerate() {
                    if r as u32 != self.rank && ptr != 0 {
                        let _ = rt::cudaIpcCloseMemHandle(ptr as usize as *mut c_void);
                    }
                }
                if !self.local_ptr.is_null() {
                    let _ = rt::cudaFree(self.local_ptr);
                }
                if !self.abort_host_ptr.is_null() {
                    let _ = rt::cudaFreeHost(self.abort_host_ptr);
                }
                if !self.module.is_null() {
                    let _ = dr::cuModuleUnload(self.module);
                }
            }
        }
    }

    impl CudaIpcTransport {
        pub(super) fn abort_reason(&self) -> Option<String> {
            self.abort_state.reason()
        }

        /// Fails this channel on this rank: the pinned abort word every
        /// `pie_ipc_wait_flag` polls is raised (one CPU store), and every
        /// operation after refuses with `reason`. Idempotent.
        pub(super) fn abort(&self, reason: &str) {
            if let Ok(mut g) = self.abort_state.reason.lock()
                && g.is_none()
            {
                *g = Some(reason.to_string());
            }
            self.abort_state.aborted.store(true, Ordering::Release);
            if !self.abort_host_ptr.is_null() {
                // SAFETY: `abort_host_ptr` is the transport's 64-byte host-mapped
                // pinned word, live until it drops.
                unsafe {
                    (*self.abort_host_ptr.cast::<AtomicU32>()).store(1, Ordering::Release);
                }
            }
        }

        fn check_aborted(&self) -> CommResult<()> {
            if let Some(reason) = self.abort_reason() {
                return Err(CommError::Disconnected(reason));
            }
            Ok(())
        }

        pub(super) fn open(
            ch: &CommChannelConfig,
            auth_token: Option<&str>,
            device_ordinal: i32,
        ) -> CommResult<Self> {
            let (world, rank) = (ch.world_size, ch.local_rank);
            if world == 0 || (world as usize) > MAX_IPC_RANKS || rank >= world {
                return Err(CommError::InvalidConfig(format!(
                    "CudaIpcTransport invalid rank {rank} / world {world} (max {MAX_IPC_RANKS})"
                )));
            }
            let _dev = DeviceGuard::push(device_ordinal)?;
            let fault_after_ready = std::env::var("PIE_TEST_IPC_FAULT_AFTER_READY_RANK")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                == Some(rank);
            let mut this = Self {
                rank,
                world,
                device_ordinal,
                local_ptr: core::ptr::null_mut(),
                abort_host_ptr: core::ptr::null_mut(),
                abort_dev_ptr: 0,
                peer_ptrs: [0u64; MAX_IPC_RANKS],
                module: core::ptr::null_mut(),
                fn_reduce_f32: core::ptr::null_mut(),
                fn_reduce_bf16: core::ptr::null_mut(),
                fn_reduce_f16: core::ptr::null_mut(),
                fn_wait_flag: core::ptr::null_mut(),
                abort_state: Arc::new(IpcAbortState::new()),
                watch_closer: None,
                watch_thread: None,
                fault_after_ready,
            };

            // SAFETY: allocating zeroed IPC device slab, host-mapped pinned abort word,
            // exporting IPC handle, and loading PTX module.
            let mem_handle = unsafe {
                rt_ok(
                    "cudaMalloc(ipc_slab)",
                    rt::cudaMalloc(&raw mut this.local_ptr, TOTAL_SLAB_BYTES),
                )?;
                rt_ok(
                    "cudaMemset(ipc_slab)",
                    rt::cudaMemset(this.local_ptr, 0, TOTAL_SLAB_BYTES),
                )?;
                rt_ok(
                    "cudaHostAlloc(ipc_abort)",
                    rt::cudaHostAlloc(&raw mut this.abort_host_ptr, 64, rt::cudaHostAllocMapped),
                )?;
                core::ptr::write_bytes(this.abort_host_ptr, 0, 64);
                let mut abort_dev_raw: *mut c_void = core::ptr::null_mut();
                rt_ok(
                    "cudaHostGetDevicePointer(ipc_abort)",
                    rt::cudaHostGetDevicePointer(&raw mut abort_dev_raw, this.abort_host_ptr, 0),
                )?;
                this.abort_dev_ptr = abort_dev_raw as usize as u64;
                rt_ok(
                    "cudaDeviceSynchronize(ipc_init)",
                    rt::cudaDeviceSynchronize(),
                )?;
                let mut mem_handle = rt::cudaIpcMemHandle_t { reserved: [0; 64] };
                rt_ok(
                    "cudaIpcGetMemHandle",
                    rt::cudaIpcGetMemHandle(&raw mut mem_handle, this.local_ptr),
                )?;
                let ptx = CString::new(build_reduce_ptx())
                    .map_err(|e| CommError::Transport(format!("ptx cstring: {e}")))?;
                dr_ok(
                    "cuModuleLoadData(ipc_reduce)",
                    dr::cuModuleLoadData(&raw mut this.module, ptx.as_ptr().cast()),
                )?;
                for (name, dst) in [
                    ("pie_ipc_reduce_f32", &raw mut this.fn_reduce_f32),
                    ("pie_ipc_reduce_bf16", &raw mut this.fn_reduce_bf16),
                    ("pie_ipc_reduce_f16", &raw mut this.fn_reduce_f16),
                    ("pie_ipc_wait_flag", &raw mut this.fn_wait_flag),
                ] {
                    let cname = CString::new(name).unwrap();
                    dr_ok(
                        "cuModuleGetFunction",
                        dr::cuModuleGetFunction(dst, this.module, cname.as_ptr()),
                    )?;
                }
                mem_handle
            };

            this.peer_ptrs[rank as usize] = this.local_ptr as usize as u64;
            if world > 1 {
                let send_bytes: [u8; 64] = mem_handle.reserved.map(|b| b as u8);
                let client = connect_bootstrap(ch, auth_token)?;
                let mut gathered = vec![0u8; 64 * world as usize];
                client.all_gather_bytes(ch.id, &send_bytes, &mut gathered)?;
                for r in 0..world as usize {
                    if r as u32 == rank {
                        continue;
                    }
                    let mut pmh = rt::cudaIpcMemHandle_t { reserved: [0; 64] };
                    for (dst, &src) in pmh.reserved.iter_mut().zip(&gathered[r * 64..(r + 1) * 64])
                    {
                        *dst = src as c_char;
                    }
                    // SAFETY: opening peer IPC handle exchanged over authenticated bootstrap.
                    unsafe {
                        let mut pptr: *mut c_void = core::ptr::null_mut();
                        rt_ok(
                            "cudaIpcOpenMemHandle",
                            rt::cudaIpcOpenMemHandle(
                                &raw mut pptr,
                                pmh,
                                rt::cudaIpcMemLazyEnablePeerAccess,
                            ),
                        )?;
                        this.peer_ptrs[r] = pptr as usize as u64;
                    }
                }
                client.barrier(ch.id)?;
                // Keep the coordinator connection open as a persistent peer-fault watcher
                // (works identically over TCP and UDS). On sibling EOF or coordinator abort,
                // flip the host-mapped pinned abort word with a single CPU atomic store —
                // ZERO CUDA driver calls — so waiting `pie_ipc_wait_flag` kernels exit even
                // if the fire thread holds the WDDM/driver context lock inside `cuGraphLaunch`.
                let (reader, closer) = client.into_fault_watcher()?;
                let abort_state = Arc::clone(&this.abort_state);
                let abort_host_addr = this.abort_host_ptr as usize;
                let handle = std::thread::Builder::new()
                    .name(format!("pie-ipc-watch-r{rank}"))
                    .spawn(move || {
                        let reason = reader.wait_for_fault();
                        if abort_state.stopped.load(Ordering::Acquire) {
                            return;
                        }
                        if let Ok(mut g) = abort_state.reason.lock() {
                            *g = Some(reason);
                        }
                        abort_state.aborted.store(true, Ordering::Release);
                        // SAFETY: `abort_host_addr` is a 4-byte aligned host-mapped pinned word
                        // kept alive until `watch_thread.join()` completes in `Drop`.
                        unsafe {
                            let word = &*(abort_host_addr as *const AtomicU32);
                            word.store(1, Ordering::Release);
                        }
                    })
                    .map_err(|e| CommError::Transport(format!("spawn pie-ipc-watch: {e}")))?;
                this.watch_closer = Some(closer);
                this.watch_thread = Some(handle);
            }

            // SAFETY: `local_ptr + OFF_PEERS` holds `PEER_TABLE_BYTES = 64` bytes.
            unsafe {
                rt_ok(
                    "cudaMemcpy(peer_table)",
                    rt::cudaMemcpy(
                        (this.peer_ptrs[rank as usize] + OFF_PEERS) as usize as *mut c_void,
                        this.peer_ptrs.as_ptr().cast(),
                        PEER_TABLE_BYTES,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    ),
                )?;
            }
            Ok(this)
        }

        fn flag_addr(&self, owner: u32, base_off: u64, slot: u32) -> u64 {
            self.peer_ptrs[owner as usize] + base_off + u64::from(slot) * (FLAG_STRIDE as u64)
        }

        fn launch_wait_and_clear(&self, flag_addr: u64, stream: StreamHandle) -> CommResult<()> {
            let mut flag_a = flag_addr;
            let mut abort_a = self.abort_dev_ptr;
            let mut params: [*mut c_void; 2] =
                [(&raw mut flag_a).cast(), (&raw mut abort_a).cast()];
            // SAFETY: both kernel parameters match `pie_ipc_wait_flag(u64, u64)` and live through launch.
            dr_ok("cuLaunchKernel(pie_ipc_wait_flag)", unsafe {
                dr::cuLaunchKernel(
                    self.fn_wait_flag,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    stream as usize as dr::CUstream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            })
        }

        fn barrier_phase(&self, off: u64, stream: StreamHandle) -> CommResult<()> {
            self.check_aborted()?;
            for p in 0..self.world {
                if p != self.rank {
                    stream_write_u32(stream, self.flag_addr(p, off, self.rank), 1)?;
                }
            }
            if self.fault_after_ready && off == OFF_READY {
                // Test-only fault hook: flush the ready write to the peer's slab so the peer
                // advances into waiting on `OFF_DONE`, then hard-exit without Drop.
                // SAFETY: `stream` is the caller's live CUDA stream.
                unsafe {
                    let _ = rt::cudaStreamSynchronize(stream as usize as rt::cudaStream_t);
                }
                std::process::exit(99);
            }
            for p in 0..self.world {
                if p != self.rank {
                    let my_flag = self.flag_addr(self.rank, off, p);
                    self.launch_wait_and_clear(my_flag, stream)?;
                }
            }
            Ok(())
        }

        fn launch_reduce(
            &self,
            dtype: Dtype,
            op: ReduceOp,
            dst: u64,
            peer_off: u64,
            n: u64,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if n == 0 {
                return Ok(());
            }
            let func = match dtype {
                Dtype::F32 => self.fn_reduce_f32,
                Dtype::Bf16 => self.fn_reduce_bf16,
                Dtype::F16 => self.fn_reduce_f16,
                other => {
                    return Err(CommError::Unsupported(format!(
                        "CudaIpcTransport reduce unsupported dtype {other:?}"
                    )));
                }
            };
            let (mut dst_a, mut peers_a, mut off_a) = (
                dst,
                self.peer_ptrs[self.rank as usize] + OFF_PEERS,
                peer_off,
            );
            let (mut world_a, mut op_a, mut n_a) = (
                self.world,
                match op {
                    ReduceOp::Sum => 0u32,
                    ReduceOp::Max => 1,
                    ReduceOp::Min => 2,
                },
                n,
            );
            let mut params: [*mut c_void; 6] = [
                (&raw mut dst_a).cast(),
                (&raw mut peers_a).cast(),
                (&raw mut off_a).cast(),
                (&raw mut world_a).cast(),
                (&raw mut op_a).cast(),
                (&raw mut n_a).cast(),
            ];
            let threads = 256u32;
            let blocks = u32::try_from(n.div_ceil(u64::from(threads))).unwrap_or(u32::MAX);
            // SAFETY: all 6 kernel parameters match the PTX signature and live through launch.
            dr_ok("cuLaunchKernel(pie_ipc_reduce)", unsafe {
                dr::cuLaunchKernel(
                    func,
                    blocks,
                    1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    stream as usize as dr::CUstream,
                    params.as_mut_ptr(),
                    core::ptr::null_mut(),
                )
            })
        }

        pub(super) fn all_reduce(
            &self,
            op: ReduceOp,
            dtype: Dtype,
            ptr: DevicePtr,
            elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if self.world <= 1 || elements == 0 {
                return Ok(());
            }
            let elem_bytes = dtype_bytes(dtype)?;
            let max_chunk_elems = STAGE_BYTES / elem_bytes;
            let mut off = 0usize;
            while off < elements {
                let n = (elements - off).min(max_chunk_elems);
                let byte_off = (off * elem_bytes) as u64;
                memcpy_d2d_async(
                    self.peer_ptrs[self.rank as usize],
                    ptr + byte_off,
                    n * elem_bytes,
                    stream,
                )?;
                self.barrier_phase(OFF_READY, stream)?;
                self.launch_reduce(dtype, op, ptr + byte_off, 0, n as u64, stream)?;
                self.barrier_phase(OFF_DONE, stream)?;
                off += n;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn all_gather(
            &self,
            dtype: Dtype,
            send_ptr: DevicePtr,
            recv_ptr: DevicePtr,
            send_elements: usize,
            rows: u32,
            width: u32,
            stream: StreamHandle,
        ) -> CommResult<()> {
            let elem_bytes = dtype_bytes(dtype)?;
            let send_bytes = send_elements * elem_bytes;
            if send_bytes == 0 {
                return Ok(());
            }
            if self.world <= 1 {
                if send_ptr != recv_ptr {
                    memcpy_d2d_async(recv_ptr, send_ptr, send_bytes, stream)?;
                }
                return Ok(());
            }
            if rows > 1 && width > 0 {
                let row_bytes = (width as usize) * elem_bytes;
                if row_bytes > STAGE_BYTES {
                    return Err(CommError::SizeMismatch {
                        expected: STAGE_BYTES as u64,
                        actual: row_bytes as u64,
                    });
                }
                let (max_chunk_rows, total_rows, dpitch) = (
                    STAGE_BYTES / row_bytes,
                    rows as usize,
                    row_bytes * self.world as usize,
                );
                let mut row_off = 0usize;
                while row_off < total_rows {
                    let chunk_rows = (total_rows - row_off).min(max_chunk_rows);
                    memcpy_d2d_async(
                        self.peer_ptrs[self.rank as usize],
                        send_ptr + (row_off * row_bytes) as u64,
                        chunk_rows * row_bytes,
                        stream,
                    )?;
                    self.barrier_phase(OFF_READY, stream)?;
                    for (k, &peer_ptr) in
                        self.peer_ptrs.iter().enumerate().take(self.world as usize)
                    {
                        memcpy_2d_d2d_async(
                            recv_ptr + (row_off * dpitch + k * row_bytes) as u64,
                            dpitch,
                            peer_ptr,
                            row_bytes,
                            row_bytes,
                            chunk_rows,
                            stream,
                        )?;
                    }
                    self.barrier_phase(OFF_DONE, stream)?;
                    row_off += chunk_rows;
                }
            } else {
                let mut off = 0usize;
                while off < send_bytes {
                    let chunk = (send_bytes - off).min(STAGE_BYTES);
                    memcpy_d2d_async(
                        self.peer_ptrs[self.rank as usize],
                        send_ptr + off as u64,
                        chunk,
                        stream,
                    )?;
                    self.barrier_phase(OFF_READY, stream)?;
                    for (k, &peer_ptr) in
                        self.peer_ptrs.iter().enumerate().take(self.world as usize)
                    {
                        memcpy_d2d_async(
                            recv_ptr + (k * send_bytes + off) as u64,
                            peer_ptr,
                            chunk,
                            stream,
                        )?;
                    }
                    self.barrier_phase(OFF_DONE, stream)?;
                    off += chunk;
                }
            }
            Ok(())
        }

        pub(super) fn reduce_scatter(
            &self,
            op: ReduceOp,
            dtype: Dtype,
            send_ptr: DevicePtr,
            recv_ptr: DevicePtr,
            recv_elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            let elem_bytes = dtype_bytes(dtype)?;
            if recv_elements == 0 {
                return Ok(());
            }
            if self.world <= 1 {
                if send_ptr != recv_ptr {
                    memcpy_d2d_async(recv_ptr, send_ptr, recv_elements * elem_bytes, stream)?;
                }
                return Ok(());
            }
            let total_bytes = recv_elements * (self.world as usize) * elem_bytes;
            if total_bytes <= STAGE_BYTES {
                memcpy_d2d_async(
                    self.peer_ptrs[self.rank as usize],
                    send_ptr,
                    total_bytes,
                    stream,
                )?;
                self.barrier_phase(OFF_READY, stream)?;
                let shard_off = (self.rank as usize * recv_elements * elem_bytes) as u64;
                self.launch_reduce(dtype, op, recv_ptr, shard_off, recv_elements as u64, stream)?;
                self.barrier_phase(OFF_DONE, stream)?;
            } else {
                let max_chunk = STAGE_BYTES / elem_bytes;
                for target in 0..self.world {
                    let target_base = (target as usize * recv_elements * elem_bytes) as u64;
                    let mut off = 0usize;
                    while off < recv_elements {
                        let n = (recv_elements - off).min(max_chunk);
                        let off_bytes = (off * elem_bytes) as u64;
                        memcpy_d2d_async(
                            self.peer_ptrs[self.rank as usize],
                            send_ptr + target_base + off_bytes,
                            n * elem_bytes,
                            stream,
                        )?;
                        self.barrier_phase(OFF_READY, stream)?;
                        if self.rank == target {
                            self.launch_reduce(
                                dtype,
                                op,
                                recv_ptr + off_bytes,
                                0,
                                n as u64,
                                stream,
                            )?;
                        }
                        self.barrier_phase(OFF_DONE, stream)?;
                        off += n;
                    }
                }
            }
            Ok(())
        }

        pub(super) fn broadcast(
            &self,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_aborted()?;
            if root >= self.world {
                return Err(CommError::RankOutOfRange {
                    rank: root,
                    world: self.world,
                });
            }
            if self.world <= 1 || bytes == 0 {
                return Ok(());
            }
            let mut off = 0usize;
            while off < bytes {
                let chunk = (bytes - off).min(OVERLAY_BYTES);
                if self.rank == root {
                    memcpy_d2d_async(
                        self.peer_ptrs[root as usize] + OFF_OVERLAY,
                        ptr + off as u64,
                        chunk,
                        stream,
                    )?;
                    for p in 0..self.world {
                        if p != root {
                            stream_write_u32(stream, self.flag_addr(p, OFF_OV_READY, root), 1)?;
                        }
                    }
                    for p in 0..self.world {
                        if p != root {
                            let done = self.flag_addr(root, OFF_OV_DONE, p);
                            self.launch_wait_and_clear(done, stream)?;
                        }
                    }
                } else {
                    let ready = self.flag_addr(self.rank, OFF_OV_READY, root);
                    self.launch_wait_and_clear(ready, stream)?;
                    memcpy_d2d_async(
                        ptr + off as u64,
                        self.peer_ptrs[root as usize] + OFF_OVERLAY,
                        chunk,
                        stream,
                    )?;
                    stream_write_u32(stream, self.flag_addr(root, OFF_OV_DONE, self.rank), 1)?;
                }
                off += chunk;
            }
            Ok(())
        }

        /// Broadcasts `bytes` from `root` to all peers using the 16 MiB
        /// `STAGE_BYTES` slab (for 1-to-N `PpEdge` activation fan-out, zero
        /// host sync, CUDA Graph capturable).
        pub(super) fn broadcast_stage(
            &self,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_aborted()?;
            if root >= self.world {
                return Err(CommError::RankOutOfRange {
                    rank: root,
                    world: self.world,
                });
            }
            if self.world <= 1 || bytes == 0 {
                return Ok(());
            }
            let mut off = 0usize;
            while off < bytes {
                let chunk = (bytes - off).min(STAGE_BYTES);
                if self.rank == root {
                    memcpy_d2d_async(
                        self.peer_ptrs[root as usize],
                        ptr + off as u64,
                        chunk,
                        stream,
                    )?;
                    for p in 0..self.world {
                        if p != root {
                            stream_write_u32(stream, self.flag_addr(p, OFF_READY, root), 1)?;
                        }
                    }
                    for p in 0..self.world {
                        if p != root {
                            let done = self.flag_addr(root, OFF_DONE, p);
                            self.launch_wait_and_clear(done, stream)?;
                        }
                    }
                } else {
                    let ready = self.flag_addr(self.rank, OFF_READY, root);
                    self.launch_wait_and_clear(ready, stream)?;
                    memcpy_d2d_async(
                        ptr + off as u64,
                        self.peer_ptrs[root as usize],
                        chunk,
                        stream,
                    )?;
                    stream_write_u32(stream, self.flag_addr(root, OFF_DONE, self.rank), 1)?;
                }
                off += chunk;
            }
            Ok(())
        }

        pub(super) fn send(
            &self,
            dst_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_aborted()?;
            if dst_rank >= self.world {
                return Err(CommError::RankOutOfRange {
                    rank: dst_rank,
                    world: self.world,
                });
            }
            if bytes == 0 || dst_rank == self.rank {
                return Ok(());
            }
            let mut off = 0usize;
            while off < bytes {
                let chunk = (bytes - off).min(STAGE_BYTES);
                memcpy_d2d_async(
                    self.peer_ptrs[self.rank as usize],
                    ptr + off as u64,
                    chunk,
                    stream,
                )?;
                stream_write_u32(stream, self.flag_addr(dst_rank, OFF_READY, self.rank), 1)?;
                let done = self.flag_addr(self.rank, OFF_DONE, dst_rank);
                self.launch_wait_and_clear(done, stream)?;
                off += chunk;
            }
            Ok(())
        }

        pub(super) fn recv(
            &self,
            src_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_aborted()?;
            if src_rank >= self.world {
                return Err(CommError::RankOutOfRange {
                    rank: src_rank,
                    world: self.world,
                });
            }
            if bytes == 0 || src_rank == self.rank {
                return Ok(());
            }
            let mut off = 0usize;
            while off < bytes {
                let chunk = (bytes - off).min(STAGE_BYTES);
                let ready = self.flag_addr(self.rank, OFF_READY, src_rank);
                self.launch_wait_and_clear(ready, stream)?;
                memcpy_d2d_async(
                    ptr + off as u64,
                    self.peer_ptrs[src_rank as usize],
                    chunk,
                    stream,
                )?;
                stream_write_u32(stream, self.flag_addr(src_rank, OFF_DONE, self.rank), 1)?;
                off += chunk;
            }
            Ok(())
        }
    }

    fn nccl_dtype(dtype: Dtype) -> CommResult<nccl::ncclDataType_t> {
        match dtype {
            Dtype::F32 => Ok(nccl::ncclDataType_t::ncclFloat32),
            Dtype::Bf16 => Ok(nccl::ncclDataType_t::ncclBfloat16),
            Dtype::F16 => Ok(nccl::ncclDataType_t::ncclFloat16),
            Dtype::I32 => Ok(nccl::ncclDataType_t::ncclInt32),
            Dtype::U32 => Ok(nccl::ncclDataType_t::ncclUint32),
            Dtype::U8 => Ok(nccl::ncclDataType_t::ncclUint8),
            Dtype::I8 => Ok(nccl::ncclDataType_t::ncclInt8),
            other => Err(CommError::Unsupported(format!(
                "NcclTransport unsupported dtype {other:?}"
            ))),
        }
    }

    fn nccl_red_op(op: ReduceOp) -> nccl::ncclRedOp_t {
        match op {
            ReduceOp::Sum => nccl::ncclRedOp_t::ncclSum,
            ReduceOp::Max => nccl::ncclRedOp_t::ncclMax,
            ReduceOp::Min => nccl::ncclRedOp_t::ncclMin,
        }
    }

    pub(super) struct NcclTransport {
        world: u32,
        device_ordinal: i32,
        raw: nccl::ncclComm_t,
        gather_stage: Mutex<Option<usize>>,
    }

    // SAFETY: `ncclComm_t` is driven serially on the shard's lane thread.
    unsafe impl Send for NcclTransport {}
    // SAFETY: `raw` is immutable after `open`; `gather_stage` is mutex-guarded.
    unsafe impl Sync for NcclTransport {}

    impl Drop for NcclTransport {
        fn drop(&mut self) {
            let _dev = DeviceGuard::push_best_effort(self.device_ordinal);
            // SAFETY: best-effort cleanup of NCCL comm and optional staging buffer.
            unsafe {
                if let Ok(mut g) = self.gather_stage.lock()
                    && let Some(ptr) = g.take()
                {
                    let _ = rt::cudaFree(ptr as *mut c_void);
                }
                if !self.raw.is_null() {
                    let _ = nccl::ncclCommDestroy(self.raw);
                }
            }
        }
    }

    impl NcclTransport {
        pub(super) fn open(
            ch: &CommChannelConfig,
            auth_token: Option<&str>,
            device_ordinal: i32,
        ) -> CommResult<Self> {
            let (world, rank) = (ch.world_size, ch.local_rank);
            if world == 0 || rank >= world {
                return Err(CommError::InvalidConfig(format!(
                    "NcclTransport invalid rank {rank} / world {world}"
                )));
            }
            let _dev = DeviceGuard::push(device_ordinal)?;
            let mut my_uid = [0u8; 128];
            if rank == 0 {
                let mut uid = nccl::ncclUniqueId { internal: [0; 128] };
                // SAFETY: live out-parameter.
                nccl_ok("ncclGetUniqueId", unsafe {
                    nccl::ncclGetUniqueId(&raw mut uid)
                })?;
                my_uid = uid.internal.map(|b| b as u8);
            }
            let root_uid = if world == 1 {
                my_uid
            } else {
                let client = connect_bootstrap(ch, auth_token)?;
                let mut gathered = vec![0u8; 128 * world as usize];
                client.all_gather_bytes(ch.id, &my_uid, &mut gathered)?;
                let mut u = [0u8; 128];
                u.copy_from_slice(&gathered[..128]);
                u
            };
            let uid = nccl::ncclUniqueId {
                internal: root_uid.map(|b| b as c_char),
            };
            let mut raw: nccl::ncclComm_t = core::ptr::null_mut();
            // SAFETY: valid `uid`, `world`, and `rank` on the bound CUDA device.
            nccl_ok("ncclCommInitRank", unsafe {
                nccl::ncclCommInitRank(&raw mut raw, world as c_int, uid, rank as c_int)
            })?;
            Ok(Self {
                world,
                device_ordinal,
                raw,
                gather_stage: Mutex::new(None),
            })
        }

        fn ensure_gather_stage(&self) -> CommResult<*mut c_void> {
            let mut guard = self.gather_stage.lock().unwrap();
            if let Some(ptr) = *guard {
                return Ok(ptr as *mut c_void);
            }
            let _dev = DeviceGuard::push(self.device_ordinal)?;
            let mut ptr: *mut c_void = core::ptr::null_mut();
            // SAFETY: allocating reusable staging buffer on `self.device_ordinal`.
            rt_ok("cudaMalloc(nccl_gather_stage)", unsafe {
                rt::cudaMalloc(&raw mut ptr, STAGE_BYTES)
            })?;
            *guard = Some(ptr as usize);
            Ok(ptr)
        }

        pub(super) fn all_reduce(
            &self,
            op: ReduceOp,
            dtype: Dtype,
            ptr: DevicePtr,
            elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if elements == 0 {
                return Ok(());
            }
            let dt = nccl_dtype(dtype)?;
            // SAFETY: valid NCCL communicator, live device pointer, and stream.
            nccl_ok("ncclAllReduce", unsafe {
                nccl::ncclAllReduce(
                    ptr as usize as *const c_void,
                    ptr as usize as *mut c_void,
                    elements,
                    dt,
                    nccl_red_op(op),
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn all_gather(
            &self,
            dtype: Dtype,
            send_ptr: DevicePtr,
            recv_ptr: DevicePtr,
            send_elements: usize,
            rows: u32,
            width: u32,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if send_elements == 0 {
                return Ok(());
            }
            let dt = nccl_dtype(dtype)?;
            if rows <= 1 || self.world <= 1 {
                // SAFETY: valid NCCL communicator and device buffers.
                return nccl_ok("ncclAllGather", unsafe {
                    nccl::ncclAllGather(
                        send_ptr as usize as *const c_void,
                        recv_ptr as usize as *mut c_void,
                        send_elements,
                        dt,
                        self.raw,
                        stream as usize as nccl::cudaStream_t,
                    )
                });
            }
            let row_bytes = (width as usize) * dtype_bytes(dtype)?;
            let dpitch = row_bytes * (self.world as usize);
            if dpitch > STAGE_BYTES {
                return Err(CommError::SizeMismatch {
                    expected: STAGE_BYTES as u64,
                    actual: dpitch as u64,
                });
            }
            let stage_ptr = self.ensure_gather_stage()?;
            let (stage_base, max_chunk_rows, total_rows) = (
                stage_ptr as usize as u64,
                STAGE_BYTES / dpitch,
                rows as usize,
            );
            let mut row_off = 0usize;
            while row_off < total_rows {
                let chunk_rows = (total_rows - row_off).min(max_chunk_rows);
                let chunk_shard_bytes = chunk_rows * row_bytes;
                // SAFETY: `stage_ptr` holds `STAGE_BYTES >= chunk_rows * dpitch`.
                nccl_ok("ncclAllGather(multi-row)", unsafe {
                    nccl::ncclAllGather(
                        (send_ptr + (row_off * row_bytes) as u64) as usize as *const c_void,
                        stage_ptr,
                        chunk_rows * width as usize,
                        dt,
                        self.raw,
                        stream as usize as nccl::cudaStream_t,
                    )
                })?;
                for k in 0..self.world as usize {
                    memcpy_2d_d2d_async(
                        recv_ptr + (row_off * dpitch + k * row_bytes) as u64,
                        dpitch,
                        stage_base + (k * chunk_shard_bytes) as u64,
                        row_bytes,
                        row_bytes,
                        chunk_rows,
                        stream,
                    )?;
                }
                row_off += chunk_rows;
            }
            Ok(())
        }

        pub(super) fn reduce_scatter(
            &self,
            op: ReduceOp,
            dtype: Dtype,
            send_ptr: DevicePtr,
            recv_ptr: DevicePtr,
            recv_elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if recv_elements == 0 {
                return Ok(());
            }
            let dt = nccl_dtype(dtype)?;
            // SAFETY: valid NCCL communicator and device buffers.
            nccl_ok("ncclReduceScatter", unsafe {
                nccl::ncclReduceScatter(
                    send_ptr as usize as *const c_void,
                    recv_ptr as usize as *mut c_void,
                    recv_elements,
                    dt,
                    nccl_red_op(op),
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            })
        }

        pub(super) fn broadcast(
            &self,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: valid NCCL communicator and device buffer.
            nccl_ok("ncclBroadcast", unsafe {
                nccl::ncclBroadcast(
                    ptr as usize as *const c_void,
                    ptr as usize as *mut c_void,
                    bytes,
                    nccl::ncclDataType_t::ncclUint8,
                    root as c_int,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            })
        }

        pub(super) fn broadcast_stage(
            &self,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.broadcast(root, ptr, bytes, stream)
        }

        pub(super) fn send(
            &self,
            dst_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: valid NCCL communicator and device buffer.
            nccl_ok("ncclSend", unsafe {
                nccl::ncclSend(
                    ptr as usize as *const c_void,
                    bytes,
                    nccl::ncclDataType_t::ncclUint8,
                    dst_rank as c_int,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            })
        }

        pub(super) fn recv(
            &self,
            src_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: valid NCCL communicator and device buffer.
            nccl_ok("ncclRecv", unsafe {
                nccl::ncclRecv(
                    ptr as usize as *mut c_void,
                    bytes,
                    nccl::ncclDataType_t::ncclUint8,
                    src_rank as c_int,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            })
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::{CommGroupKind, GpuComm};
        use poem_ir::CommId;

        struct TestCtx {
            ptr: *mut c_void,
            stream: rt::cudaStream_t,
        }
        impl TestCtx {
            fn new(bytes: usize) -> Self {
                let (mut ptr, mut stream) = (core::ptr::null_mut(), core::ptr::null_mut());
                // SAFETY: allocating test-owned device buffer and non-blocking stream.
                unsafe {
                    rt_ok("cudaMalloc", rt::cudaMalloc(&raw mut ptr, bytes)).unwrap();
                    rt_ok(
                        "cudaStreamCreateWithFlags",
                        rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
                    )
                    .unwrap();
                }
                Self { ptr, stream }
            }
            fn copy_h2d<T>(&self, dst: *mut c_void, src: &[T]) {
                // SAFETY: valid host slice and device destination.
                unsafe {
                    rt_ok(
                        "H2D",
                        rt::cudaMemcpy(
                            dst,
                            src.as_ptr().cast(),
                            size_of_val(src),
                            rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                        ),
                    )
                    .unwrap();
                }
            }
            fn sync_and_d2h<T>(&self, dst: &mut [T]) {
                // SAFETY: valid stream, device source, and host destination.
                unsafe {
                    rt_ok("sync", rt::cudaStreamSynchronize(self.stream)).unwrap();
                    rt_ok(
                        "D2H",
                        rt::cudaMemcpy(
                            dst.as_mut_ptr().cast(),
                            self.ptr,
                            size_of_val(dst),
                            rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                        ),
                    )
                    .unwrap();
                }
            }
        }
        impl Drop for TestCtx {
            fn drop(&mut self) {
                // SAFETY: freeing test-owned stream and buffer.
                unsafe {
                    let _ = rt::cudaStreamDestroy(self.stream);
                    let _ = rt::cudaFree(self.ptr);
                }
            }
        }

        fn world1_cfg(transport: CommTransportKind) -> CommChannelConfig {
            CommChannelConfig {
                id: CommId::DEFAULT_TP,
                kind: CommGroupKind::Tp,
                transport,
                world_size: 1,
                local_rank: 0,
                peers: Vec::new(),
                auth: CommAuth::None,
                topology: crate::CommTopology::Star,
                listen_addr: None,
            }
        }

        #[test]
        fn nccl_transport_world1_smoke_all_reduce_and_broadcast() {
            let comm = GpuComm::open(
                &crate::CommConfig {
                    channels: vec![world1_cfg(CommTransportKind::Nccl)],
                    overlay_root: None,
                },
                None,
                0,
            )
            .unwrap();
            assert_eq!(comm.transport_kind(), CommTransportKind::Nccl);
            assert_eq!(
                (
                    comm.rank(CommId::DEFAULT_TP).unwrap(),
                    comm.world_size(CommId::DEFAULT_TP).unwrap()
                ),
                (0, 1)
            );
            let ctx = TestCtx::new(16);
            let host_in = [1.5f32, -2.25, 3.75, 4.0];
            ctx.copy_h2d(ctx.ptr, &host_in);
            comm.all_reduce(
                CommId::DEFAULT_TP,
                ReduceOp::Sum,
                Dtype::F32,
                ctx.ptr as usize as u64,
                4,
                ctx.stream as usize as u64,
            )
            .unwrap();
            comm.broadcast(
                CommId::DEFAULT_TP,
                0,
                ctx.ptr as usize as u64,
                16,
                ctx.stream as usize as u64,
            )
            .unwrap();
            let mut host_out = [0.0f32; 4];
            ctx.sync_and_d2h(&mut host_out);
            assert_eq!(host_out, host_in);
        }

        #[test]
        fn cuda_ipc_transport_world1_looped_ptx_reduces_f32_bf16_nan_and_f16() {
            let ipc =
                CudaIpcTransport::open(&world1_cfg(CommTransportKind::CudaIpc), None, 0).unwrap();
            let ctx = TestCtx::new(64);
            let host_f32 = [1.5f32, -2.5, 3.0, 4.25];
            ctx.copy_h2d(ipc.local_ptr, &host_f32);
            ipc.launch_reduce(
                Dtype::F32,
                ReduceOp::Sum,
                ctx.ptr as usize as u64,
                0,
                4,
                ctx.stream as usize as u64,
            )
            .unwrap();
            let mut out_f32 = [0.0f32; 4];
            ctx.sync_and_d2h(&mut out_f32);
            assert_eq!(out_f32, host_f32);

            let host_bf16: [u16; 4] = [0x3f80, 0xc000, 0x7fc1, 0x4040];
            ctx.copy_h2d(ipc.local_ptr, &host_bf16);
            ipc.launch_reduce(
                Dtype::Bf16,
                ReduceOp::Sum,
                ctx.ptr as usize as u64,
                0,
                4,
                ctx.stream as usize as u64,
            )
            .unwrap();
            let mut out_bf16 = [0u16; 4];
            ctx.sync_and_d2h(&mut out_bf16);
            assert_eq!(
                (out_bf16[0], out_bf16[1], out_bf16[3]),
                (host_bf16[0], host_bf16[1], host_bf16[3])
            );
            assert!(
                (out_bf16[2] & 0x7fff) > 0x7f80,
                "bf16 NaN corrupted: {:#x}",
                out_bf16[2]
            );
        }

        #[test]
        fn cuda_ipc_all_gather_rejects_oversized_row_without_overflow() {
            let mut ipc =
                CudaIpcTransport::open(&world1_cfg(CommTransportKind::CudaIpc), None, 0).unwrap();
            ipc.world = 2;
            let oversized = ((STAGE_BYTES / 4) + 1) as u32;
            let err = ipc.all_gather(Dtype::F32, 0, 0, oversized as usize * 2, 2, oversized, 0);
            ipc.world = 1;
            assert!(matches!(err, Err(CommError::SizeMismatch { .. })));
        }
    }
}
