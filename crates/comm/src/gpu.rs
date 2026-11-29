//! GPU-to-GPU collective and P2P transport layer ([`GpuTransport`]):
//!
//! - [`CudaIpcTransport`]: same-node cross-process GPU-to-GPU D2D via
//!   `cudaIpcGetMemHandle`/`cudaIpcOpenMemHandle` + hardware stream memops
//!   (`cuStreamWriteValue32_v2` / `cuStreamWaitValue32_v2`) + looped PTX
//!   elementwise reduction kernels (`f32`, `bf16` with NaN preservation, `f16`).
//!   100% capturable inside CUDA Graphs with zero host syncs per step.
//! - [`NcclTransport`]: multi-GPU NCCL transport behind the identical
//!   [`GpuTransport`] trait (`ncclAllReduce`, `ncclAllGather`, `ncclReduceScatter`,
//!   `ncclBroadcast`, `ncclSend`/`ncclRecv`).
//! - [`GpuComm`]: per-`CommId` router owning closed `GpuChannel` variants without
//!   dynamic dispatch or dual paths.

#![allow(unsafe_code)]

use std::collections::BTreeMap;

use poem_ir::{CommId, Dtype};

use crate::{CommChannelConfig, CommConfig, CommError, CommResult, CommTransportKind, ReduceOp};

/// Device pointer represented as a `Send + Sync`-safe `u64` address.
pub type DevicePtr = u64;

/// Opaque CUDA/GPU stream handle represented as a `Send + Sync`-safe `u64`.
pub type StreamHandle = u64;

/// Unified GPU-to-GPU collective, broadcast, and P2P transport contract.
pub trait GpuTransport: Send + Sync {
    fn transport_kind(&self) -> CommTransportKind;
    fn has_channel(&self, comm: CommId) -> bool;
    fn rank(&self, comm: CommId) -> CommResult<u32>;
    fn world_size(&self, comm: CommId) -> CommResult<u32>;

    fn all_reduce(
        &self,
        comm: CommId,
        op: ReduceOp,
        dtype: Dtype,
        ptr: DevicePtr,
        elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn all_gather(
        &self,
        comm: CommId,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        send_elements: usize,
        rows: u32,
        width: u32,
        stream: StreamHandle,
    ) -> CommResult<()>;

    #[allow(clippy::too_many_arguments)]
    fn reduce_scatter(
        &self,
        comm: CommId,
        op: ReduceOp,
        dtype: Dtype,
        send_ptr: DevicePtr,
        recv_ptr: DevicePtr,
        recv_elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    fn broadcast(
        &self,
        comm: CommId,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    fn send(
        &self,
        comm: CommId,
        dst_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    fn recv(
        &self,
        comm: CommId,
        src_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;
}

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
enum GpuChannel {
    CudaIpc(cuda_impl::CudaIpcTransport),
    Nccl(cuda_impl::NcclTransport),
}

#[cfg(not(all(feature = "cuda", not(target_arch = "wasm32"))))]
enum GpuChannel {}

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
macro_rules! dispatch_channel {
    ($ch:expr, $t:ident => $body:expr) => {
        match $ch {
            GpuChannel::CudaIpc($t) => $body,
            GpuChannel::Nccl($t) => $body,
        }
    };
}

/// Per-`CommId` GPU transport table routing `CudaIpc` and `Nccl` channels through
/// [`GpuTransport`].
pub struct GpuComm {
    channels: BTreeMap<CommId, (CommChannelConfig, GpuChannel)>,
}

impl std::fmt::Debug for GpuComm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let summary: Vec<(CommId, CommTransportKind)> = self
            .channels
            .iter()
            .map(|(&id, (cfg, _))| (id, cfg.transport))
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

    /// Opens all `CudaIpc` and `Nccl` channels declared in `config` on `device_ordinal`.
    pub fn open(
        config: &CommConfig,
        auth_token: Option<String>,
        device_ordinal: i32,
    ) -> CommResult<Self> {
        let gpu_channels: Vec<&CommChannelConfig> = config
            .channels
            .iter()
            .filter(|ch| {
                matches!(
                    ch.transport,
                    CommTransportKind::CudaIpc | CommTransportKind::Nccl
                )
            })
            .collect();
        if gpu_channels.is_empty() {
            return Ok(Self::empty());
        }

        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        {
            let mut channels = BTreeMap::new();
            for ch in gpu_channels {
                let chan = match ch.transport {
                    CommTransportKind::CudaIpc => GpuChannel::CudaIpc(
                        cuda_impl::CudaIpcTransport::open(ch, auth_token.as_deref(), device_ordinal)?,
                    ),
                    CommTransportKind::Nccl => GpuChannel::Nccl(cuda_impl::NcclTransport::open(
                        ch,
                        auth_token.as_deref(),
                        device_ordinal,
                    )?),
                    _ => unreachable!(),
                };
                channels.insert(ch.id, (ch.clone(), chan));
            }
            Ok(Self { channels })
        }

        #[cfg(not(all(feature = "cuda", not(target_arch = "wasm32"))))]
        {
            let _ = (auth_token, device_ordinal);
            Err(CommError::Unsupported(
                "CudaIpc/Nccl GPU transport requires building `comm` with feature `cuda` on native targets"
                    .into(),
            ))
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    #[must_use]
    pub fn channel(&self, comm: CommId) -> Option<&CommChannelConfig> {
        self.channels.get(&comm).map(|(cfg, _)| cfg)
    }

    #[must_use]
    pub fn channel_of_kind(&self, kind: crate::CommGroupKind) -> Option<&CommChannelConfig> {
        self.channels
            .values()
            .find(|(cfg, _)| cfg.kind == kind)
            .map(|(cfg, _)| cfg)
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

    pub fn send_pp(
        &self,
        comm: CommId,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (ch, _) = self.get(comm)?;
        let dst_rank = Self::peer_rank_for(ch, 1)?;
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
        let (ch, _) = self.get(comm)?;
        let src_rank = Self::peer_rank_for(ch, 0)?;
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

    /// Runs local D2D copies directly on `stream` outside any NCCL group.
    pub fn copy_d2d_batch(
        &self,
        copies: &[(DevicePtr, DevicePtr, usize)],
        stream: StreamHandle,
    ) -> CommResult<()> {
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        {
            for &(src_ptr, dst_ptr, bytes) in copies {
                if bytes > 0 && src_ptr != dst_ptr {
                    cuda_impl::memcpy_d2d_async(dst_ptr, src_ptr, bytes, stream)?;
                }
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cuda", not(target_arch = "wasm32"))))]
        {
            let _ = stream;
            if copies.iter().any(|&(s, d, b)| b > 0 && s != d) {
                return Err(CommError::Unsupported(
                    "local GPU D2D copy requires building `comm` with feature `cuda`".into(),
                ));
            }
            Ok(())
        }
    }

    /// Executes GPU expert slot moves on `comm` and `stream`.
    ///
    /// - `batched == true`: all moves are conflict-free simultaneous P2P exchanges
    ///   (local self-copies execute outside NCCL groups; cross-rank sends/recvs batch
    ///   in one `ncclGroupStart`/`ncclGroupEnd`).
    /// - `batched == false`: sequential `SPARE_SLOT`-ordered moves — each move executes
    ///   strictly in order (local D2D outside NCCL, each cross-rank move in its own
    ///   ordered NCCL group) so multi-hop `SPARE_SLOT` transfers never race or read stale data.
    pub fn exchange_expert_slots(
        &self,
        comm: CommId,
        moves: &[(u32, u32, DevicePtr, DevicePtr, usize)],
        batched: bool,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (ch, _) = self.get(comm)?;
        let my_rank = ch.local_rank;
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        let is_nccl = ch.transport == CommTransportKind::Nccl;

        if !batched {
            for (idx, &(src_rank, dst_rank, src_ptr, dst_ptr, bytes)) in moves.iter().enumerate() {
                if bytes == 0 {
                    continue;
                }
                let tag = u32::try_from(idx).unwrap_or(u32::MAX);
                if src_rank == my_rank && dst_rank == my_rank {
                    self.copy_d2d_batch(&[(src_ptr, dst_ptr, bytes)], stream)?;
                } else if src_rank == my_rank || dst_rank == my_rank {
                    #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
                    if is_nccl {
                        cuda_impl::nccl_group_start()?;
                    }
                    let res = if src_rank == my_rank {
                        self.send(comm, dst_rank, tag, src_ptr, bytes, stream)
                    } else {
                        self.recv(comm, src_rank, tag, dst_ptr, bytes, stream)
                    };
                    #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
                    if is_nccl {
                        let end = cuda_impl::nccl_group_end();
                        res?;
                        end?;
                        continue;
                    }
                    res?;
                }
            }
            return Ok(());
        }

        // Conflict-free simultaneous batch: run local copies outside NCCL group,
        // then issue all cross-rank P2P sends/recvs together.
        for &(src_rank, dst_rank, src_ptr, dst_ptr, bytes) in moves {
            if bytes > 0 && src_rank == my_rank && dst_rank == my_rank {
                self.copy_d2d_batch(&[(src_ptr, dst_ptr, bytes)], stream)?;
            }
        }
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        if is_nccl {
            cuda_impl::nccl_group_start()?;
        }
        let res = (|| -> CommResult<()> {
            for (idx, &(src_rank, dst_rank, src_ptr, dst_ptr, bytes)) in moves.iter().enumerate() {
                if bytes == 0 || (src_rank == my_rank && dst_rank == my_rank) {
                    continue;
                }
                let tag = u32::try_from(idx).unwrap_or(u32::MAX);
                if src_rank == my_rank {
                    self.send(comm, dst_rank, tag, src_ptr, bytes, stream)?;
                } else if dst_rank == my_rank {
                    self.recv(comm, src_rank, tag, dst_ptr, bytes, stream)?;
                }
            }
            Ok(())
        })();
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        if is_nccl {
            let end = cuda_impl::nccl_group_end();
            res?;
            return end;
        }
        res
    }
}

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
impl GpuTransport for GpuComm {
    fn transport_kind(&self) -> CommTransportKind {
        self.channels
            .values()
            .next()
            .map_or(CommTransportKind::CudaIpc, |(cfg, _)| cfg.transport)
    }

    fn has_channel(&self, comm: CommId) -> bool {
        self.channels.contains_key(&comm)
    }

    fn rank(&self, comm: CommId) -> CommResult<u32> {
        let (cfg, _) = self.get(comm)?;
        Ok(cfg.local_rank)
    }

    fn world_size(&self, comm: CommId) -> CommResult<u32> {
        let (cfg, _) = self.get(comm)?;
        Ok(cfg.world_size)
    }

    fn all_reduce(
        &self,
        comm: CommId,
        op: ReduceOp,
        dtype: Dtype,
        ptr: DevicePtr,
        elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        dispatch_channel!(ch, t => t.all_reduce(comm, op, dtype, ptr, elements, stream))
    }

    fn all_gather(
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
        dispatch_channel!(ch, t => t.all_gather(comm, dtype, send_ptr, recv_ptr, send_elements, rows, width, stream))
    }

    fn reduce_scatter(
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
        dispatch_channel!(ch, t => t.reduce_scatter(comm, op, dtype, send_ptr, recv_ptr, recv_elements, stream))
    }

    fn broadcast(
        &self,
        comm: CommId,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        dispatch_channel!(ch, t => t.broadcast(comm, root, ptr, bytes, stream))
    }

    fn send(
        &self,
        comm: CommId,
        dst_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        dispatch_channel!(ch, t => t.send(comm, dst_rank, tag, ptr, bytes, stream))
    }

    fn recv(
        &self,
        comm: CommId,
        src_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, ch) = self.get(comm)?;
        dispatch_channel!(ch, t => t.recv(comm, src_rank, tag, ptr, bytes, stream))
    }
}

#[cfg(not(all(feature = "cuda", not(target_arch = "wasm32"))))]
impl GpuTransport for GpuComm {
    fn transport_kind(&self) -> CommTransportKind {
        CommTransportKind::CudaIpc
    }
    fn has_channel(&self, comm: CommId) -> bool {
        self.channels.contains_key(&comm)
    }
    fn rank(&self, comm: CommId) -> CommResult<u32> {
        Err(CommError::UnknownChannel(comm))
    }
    fn world_size(&self, comm: CommId) -> CommResult<u32> {
        Err(CommError::UnknownChannel(comm))
    }
    fn all_reduce(
        &self,
        comm: CommId,
        _: ReduceOp,
        _: Dtype,
        _: DevicePtr,
        _: usize,
        _: StreamHandle,
    ) -> CommResult<()> {
        Err(CommError::UnknownChannel(comm))
    }
    fn all_gather(
        &self,
        comm: CommId,
        _: Dtype,
        _: DevicePtr,
        _: DevicePtr,
        _: usize,
        _: u32,
        _: u32,
        _: StreamHandle,
    ) -> CommResult<()> {
        Err(CommError::UnknownChannel(comm))
    }
    fn reduce_scatter(
        &self,
        comm: CommId,
        _: ReduceOp,
        _: Dtype,
        _: DevicePtr,
        _: DevicePtr,
        _: usize,
        _: StreamHandle,
    ) -> CommResult<()> {
        Err(CommError::UnknownChannel(comm))
    }
    fn broadcast(&self, comm: CommId, _: u32, _: DevicePtr, _: usize, _: StreamHandle) -> CommResult<()> {
        Err(CommError::UnknownChannel(comm))
    }
    fn send(&self, comm: CommId, _: u32, _: u32, _: DevicePtr, _: usize, _: StreamHandle) -> CommResult<()> {
        Err(CommError::UnknownChannel(comm))
    }
    fn recv(&self, comm: CommId, _: u32, _: u32, _: DevicePtr, _: usize, _: StreamHandle) -> CommResult<()> {
        Err(CommError::UnknownChannel(comm))
    }
}

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
pub use cuda_impl::{CudaIpcTransport, NcclTransport};

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
mod cuda_impl {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use std::ffi::CString;
    use std::sync::Mutex;

    use cudarc::driver::sys as dr;
    use cudarc::nccl::sys as nccl;
    use cudarc::runtime::sys as rt;
    use poem_ir::{CommId, Dtype};

    use super::{DevicePtr, GpuTransport, StreamHandle};
    use crate::bridge::parse_transport_addr;
    use crate::handshake::CommHandshake;
    use crate::host::HostClient;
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

    /// Looped PTX 7.0 elementwise reduction kernels for `CudaIpcTransport` (`f32`, `bf16`
    /// with NaN preservation, and `f16`). Reads peer base pointers from `p_peers` in device
    /// memory; zero SM spin-wait (`op`: `0 = Sum`, `1 = Max`, `2 = Min`).
    const IPC_REDUCE_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry pie_ipc_reduce_f32(
    .param .u64 p_dst,
    .param .u64 p_peers,
    .param .u64 p_off,
    .param .u32 p_world,
    .param .u32 p_op,
    .param .u64 p_n
) {
    .reg .pred %p<5>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3;
    ld.param.u64 %rd1, [p_n];
    setp.ge.u64 %p0, %rd0, %rd1;
    @%p0 bra DONE;

    shl.b64 %rd2, %rd0, 2;
    ld.param.u64 %rd3, [p_peers];
    ld.param.u64 %rd4, [p_off];
    add.u64 %rd4, %rd4, %rd2;
    ld.param.u32 %r4, [p_world];
    ld.param.u32 %r5, [p_op];
    setp.eq.u32 %p1, %r5, 0;
    setp.eq.u32 %p2, %r5, 1;
    setp.eq.u32 %p3, %r5, 2;

    ld.global.u64 %rd5, [%rd3];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.f32 %f0, [%rd5];
    mov.u32 %r6, 1;
LOOP:
    setp.ge.u32 %p4, %r6, %r4;
    @%p4 bra STORE;
    mul.wide.u32 %rd6, %r6, 8;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.u64 %rd5, [%rd6];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.f32 %f1, [%rd5];
    @%p1 add.f32 %f0, %f0, %f1;
    @%p2 max.f32 %f0, %f0, %f1;
    @%p3 min.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    ld.param.u64 %rd5, [p_dst];
    add.u64 %rd5, %rd5, %rd2;
    st.global.f32 [%rd5], %f0;
DONE:
    ret;
}

.visible .entry pie_ipc_reduce_bf16(
    .param .u64 p_dst,
    .param .u64 p_peers,
    .param .u64 p_off,
    .param .u32 p_world,
    .param .u32 p_op,
    .param .u64 p_n
) {
    .reg .pred %p<6>;
    .reg .u16 %h<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3;
    ld.param.u64 %rd1, [p_n];
    setp.ge.u64 %p0, %rd0, %rd1;
    @%p0 bra DONE;

    shl.b64 %rd2, %rd0, 1;
    ld.param.u64 %rd3, [p_peers];
    ld.param.u64 %rd4, [p_off];
    add.u64 %rd4, %rd4, %rd2;
    ld.param.u32 %r4, [p_world];
    ld.param.u32 %r5, [p_op];
    setp.eq.u32 %p1, %r5, 0;
    setp.eq.u32 %p2, %r5, 1;
    setp.eq.u32 %p3, %r5, 2;

    ld.global.u64 %rd5, [%rd3];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.u16 %h0, [%rd5];
    cvt.u32.u16 %r7, %h0;
    shl.b32 %r7, %r7, 16;
    mov.b32 %f0, %r7;
    mov.u32 %r6, 1;
LOOP:
    setp.ge.u32 %p4, %r6, %r4;
    @%p4 bra STORE;
    mul.wide.u32 %rd6, %r6, 8;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.u64 %rd5, [%rd6];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.u16 %h1, [%rd5];
    cvt.u32.u16 %r7, %h1;
    shl.b32 %r7, %r7, 16;
    mov.b32 %f1, %r7;
    @%p1 add.f32 %f0, %f0, %f1;
    @%p2 max.f32 %f0, %f0, %f1;
    @%p3 min.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    // Round-to-nearest-even f32 -> bf16 with NaN preservation.
    mov.b32 %r7, %f0;
    and.b32 %r10, %r7, 0x7fffffff;
    setp.gt.u32 %p5, %r10, 0x7f800000;
    @%p5 bra IS_NAN;
    shr.b32 %r8, %r7, 16;
    and.b32 %r8, %r8, 1;
    add.u32 %r9, %r7, 32767;
    add.u32 %r9, %r9, %r8;
    shr.b32 %r9, %r9, 16;
    bra WRITE;
IS_NAN:
    shr.b32 %r9, %r7, 16;
    or.b32 %r9, %r9, 0x0040;
WRITE:
    cvt.u16.u32 %h2, %r9;
    ld.param.u64 %rd5, [p_dst];
    add.u64 %rd5, %rd5, %rd2;
    st.global.u16 [%rd5], %h2;
DONE:
    ret;
}

.visible .entry pie_ipc_reduce_f16(
    .param .u64 p_dst,
    .param .u64 p_peers,
    .param .u64 p_off,
    .param .u32 p_world,
    .param .u32 p_op,
    .param .u64 p_n
) {
    .reg .pred %p<5>;
    .reg .b16 %h<3>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3;
    ld.param.u64 %rd1, [p_n];
    setp.ge.u64 %p0, %rd0, %rd1;
    @%p0 bra DONE;

    shl.b64 %rd2, %rd0, 1;
    ld.param.u64 %rd3, [p_peers];
    ld.param.u64 %rd4, [p_off];
    add.u64 %rd4, %rd4, %rd2;
    ld.param.u32 %r4, [p_world];
    ld.param.u32 %r5, [p_op];
    setp.eq.u32 %p1, %r5, 0;
    setp.eq.u32 %p2, %r5, 1;
    setp.eq.u32 %p3, %r5, 2;

    ld.global.u64 %rd5, [%rd3];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.b16 %h0, [%rd5];
    cvt.f32.f16 %f0, %h0;
    mov.u32 %r6, 1;
LOOP:
    setp.ge.u32 %p4, %r6, %r4;
    @%p4 bra STORE;
    mul.wide.u32 %rd6, %r6, 8;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.u64 %rd5, [%rd6];
    add.u64 %rd5, %rd5, %rd4;
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f1, %h1;
    @%p1 add.f32 %f0, %f0, %f1;
    @%p2 max.f32 %f0, %f0, %f1;
    @%p3 min.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    cvt.rn.f16.f32 %h2, %f0;
    ld.param.u64 %rd5, [p_dst];
    add.u64 %rd5, %rd5, %rd2;
    st.global.b16 [%rd5], %h2;
DONE:
    ret;
}
"#;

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

    /// Saves the thread's active CUDA device and restores it on drop.
    struct DeviceGuard {
        prev: Option<i32>,
    }

    impl DeviceGuard {
        fn push(ordinal: i32) -> CommResult<Self> {
            let mut prev: c_int = -1;
            // SAFETY: querying and setting thread-local CUDA device ordinal.
            let prev = unsafe {
                if rt::cudaGetDevice(&raw mut prev) == rt::cudaError::cudaSuccess {
                    Some(prev)
                } else {
                    None
                }
            };
            // SAFETY: binding requested CUDA device ordinal.
            rt_ok("cudaSetDevice", unsafe { rt::cudaSetDevice(ordinal) })?;
            Ok(Self { prev })
        }

        fn push_best_effort(ordinal: i32) -> Self {
            let mut prev: c_int = -1;
            // SAFETY: best-effort save/restore inside `Drop`.
            let prev = unsafe {
                let saved = if rt::cudaGetDevice(&raw mut prev) == rt::cudaError::cudaSuccess {
                    Some(prev)
                } else {
                    None
                };
                let _ = rt::cudaSetDevice(ordinal);
                saved
            };
            Self { prev }
        }
    }

    impl Drop for DeviceGuard {
        fn drop(&mut self) {
            if let Some(prev) = self.prev {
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
        let code = unsafe {
            rt::cudaMemcpyAsync(
                dst as usize as *mut c_void,
                src as usize as *const c_void,
                bytes,
                rt::cudaMemcpyKind::cudaMemcpyDeviceToDevice,
                stream as usize as rt::cudaStream_t,
            )
        };
        rt_ok("cudaMemcpyAsync(D2D)", code)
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
        let code = unsafe {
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
        };
        rt_ok("cudaMemcpy2DAsync(D2D)", code)
    }

    fn stream_write_u32(stream: StreamHandle, addr: u64, val: u32) -> CommResult<()> {
        // SAFETY: `addr` points to a 4-byte aligned flag word in a live IPC slab.
        let code = unsafe {
            dr::cuStreamWriteValue32_v2(
                stream as usize as dr::CUstream,
                addr,
                val,
                dr::CUstreamWriteValue_flags_enum::CU_STREAM_WRITE_VALUE_DEFAULT as c_uint,
            )
        };
        dr_ok("cuStreamWriteValue32_v2", code)
    }

    fn stream_wait_u32_eq(stream: StreamHandle, addr: u64, val: u32) -> CommResult<()> {
        // SAFETY: `addr` points to a 4-byte aligned flag word in a live IPC slab.
        let code = unsafe {
            dr::cuStreamWaitValue32_v2(
                stream as usize as dr::CUstream,
                addr,
                val,
                dr::CUstreamWaitValue_flags_enum::CU_STREAM_WAIT_VALUE_EQ as c_uint,
            )
        };
        dr_ok("cuStreamWaitValue32_v2", code)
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
                    "GPU channel {:?} requires shared secret `{token_id}`, but no auth token was supplied",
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

    fn op_code(op: ReduceOp) -> u32 {
        match op {
            ReduceOp::Sum => 0,
            ReduceOp::Max => 1,
            ReduceOp::Min => 2,
        }
    }

    /// Same-node cross-process GPU-to-GPU transport built on `cudaIpcGetMemHandle` /
    /// `cudaIpcOpenMemHandle` + hardware `cuStreamWriteValue32_v2` / `cuStreamWaitValue32_v2`.
    pub struct CudaIpcTransport {
        comm: CommId,
        rank: u32,
        world: u32,
        device_ordinal: i32,
        local_ptr: *mut c_void,
        peer_ptrs: [u64; MAX_IPC_RANKS],
        module: dr::CUmodule,
        fn_reduce_f32: dr::CUfunction,
        fn_reduce_bf16: dr::CUfunction,
        fn_reduce_f16: dr::CUfunction,
    }

    // SAFETY: device pointers, IPC handles, and loaded CUmodule/CUfunction handles are
    // immutable after `open`; caller drives each stream serially.
    unsafe impl Send for CudaIpcTransport {}
    // SAFETY: see above.
    unsafe impl Sync for CudaIpcTransport {}

    impl Drop for CudaIpcTransport {
        fn drop(&mut self) {
            let _dev = DeviceGuard::push_best_effort(self.device_ordinal);
            // SAFETY: best-effort cleanup of resources owned by this transport.
            unsafe {
                for (r, &ptr) in self.peer_ptrs.iter().take(self.world as usize).enumerate() {
                    if r as u32 != self.rank && ptr != 0 {
                        let _ = rt::cudaIpcCloseMemHandle(ptr as usize as *mut c_void);
                    }
                }
                if !self.local_ptr.is_null() {
                    let _ = rt::cudaFree(self.local_ptr);
                }
                if !self.module.is_null() {
                    let _ = dr::cuModuleUnload(self.module);
                }
            }
        }
    }

    impl CudaIpcTransport {
        /// Opens a [`CudaIpcTransport`] channel on `device_ordinal`, exchanging
        /// 64-byte CUDA IPC memory handles once over the bootstrap coordinator.
        pub fn open(
            ch: &CommChannelConfig,
            auth_token: Option<&str>,
            device_ordinal: i32,
        ) -> CommResult<Self> {
            let world = ch.world_size;
            let rank = ch.local_rank;
            if world == 0 || (world as usize) > MAX_IPC_RANKS || rank >= world {
                return Err(CommError::InvalidConfig(format!(
                    "CudaIpcTransport invalid rank {rank} / world {world} (max {MAX_IPC_RANKS})"
                )));
            }
            let _dev = DeviceGuard::push(device_ordinal)?;

            // Construct early so Drop always cleans up partial allocations on any `?` error.
            let mut this = Self {
                comm: ch.id,
                rank,
                world,
                device_ordinal,
                local_ptr: core::ptr::null_mut(),
                peer_ptrs: [0u64; MAX_IPC_RANKS],
                module: core::ptr::null_mut(),
                fn_reduce_f32: core::ptr::null_mut(),
                fn_reduce_bf16: core::ptr::null_mut(),
                fn_reduce_f16: core::ptr::null_mut(),
            };

            // SAFETY: allocating zeroed IPC device slab, exporting handle, and loading PTX module.
            let mem_handle = unsafe {
                rt_ok(
                    "cudaMalloc(ipc_slab)",
                    rt::cudaMalloc(&raw mut this.local_ptr, TOTAL_SLAB_BYTES),
                )?;
                rt_ok(
                    "cudaMemset(ipc_slab)",
                    rt::cudaMemset(this.local_ptr, 0, TOTAL_SLAB_BYTES),
                )?;
                rt_ok("cudaDeviceSynchronize(ipc_init)", rt::cudaDeviceSynchronize())?;

                let mut mem_handle = rt::cudaIpcMemHandle_t { reserved: [0; 64] };
                rt_ok(
                    "cudaIpcGetMemHandle",
                    rt::cudaIpcGetMemHandle(&raw mut mem_handle, this.local_ptr),
                )?;

                let ptx = CString::new(IPC_REDUCE_PTX)
                    .map_err(|e| CommError::Transport(format!("ptx cstring: {e}")))?;
                dr_ok(
                    "cuModuleLoadData(ipc_reduce)",
                    dr::cuModuleLoadData(&raw mut this.module, ptx.as_ptr().cast()),
                )?;
                for (name, dst) in [
                    ("pie_ipc_reduce_f32", &raw mut this.fn_reduce_f32),
                    ("pie_ipc_reduce_bf16", &raw mut this.fn_reduce_bf16),
                    ("pie_ipc_reduce_f16", &raw mut this.fn_reduce_f16),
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
                    for (dst, &src) in pmh.reserved.iter_mut().zip(&gathered[r * 64..(r + 1) * 64]) {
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
            }

            // Upload the immutable 8-entry peer base pointer table into our local slab.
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

        fn check_comm(&self, comm: CommId) -> CommResult<()> {
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            Ok(())
        }

        fn flag_addr(&self, owner: u32, base_off: u64, slot: u32) -> u64 {
            self.peer_ptrs[owner as usize] + base_off + (slot as u64) * (FLAG_STRIDE as u64)
        }

        fn barrier_phase(&self, off: u64, stream: StreamHandle) -> CommResult<()> {
            for p in 0..self.world {
                if p != self.rank {
                    stream_write_u32(stream, self.flag_addr(p, off, self.rank), 1)?;
                }
            }
            for p in 0..self.world {
                if p != self.rank {
                    let my_flag = self.flag_addr(self.rank, off, p);
                    stream_wait_u32_eq(stream, my_flag, 1)?;
                    stream_write_u32(stream, my_flag, 0)?;
                }
            }
            Ok(())
        }

        fn launch_reduce(
            &self,
            dtype: Dtype,
            op: ReduceOp,
            dst: u64,
            peer_offset_bytes: u64,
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
            let mut dst_arg = dst;
            let mut peers_arg = self.peer_ptrs[self.rank as usize] + OFF_PEERS;
            let mut off_arg = peer_offset_bytes;
            let mut world_arg = self.world;
            let mut op_arg = op_code(op);
            let mut n_arg = n;
            let mut params: [*mut c_void; 6] = [
                (&raw mut dst_arg).cast(),
                (&raw mut peers_arg).cast(),
                (&raw mut off_arg).cast(),
                (&raw mut world_arg).cast(),
                (&raw mut op_arg).cast(),
                (&raw mut n_arg).cast(),
            ];
            let threads = 256u32;
            let blocks = u32::try_from(n.div_ceil(u64::from(threads))).unwrap_or(u32::MAX);
            // SAFETY: all 6 kernel parameters match the PTX signature and live through launch.
            let code = unsafe {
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
            };
            dr_ok("cuLaunchKernel(pie_ipc_reduce)", code)
        }
    }

    impl GpuTransport for CudaIpcTransport {
        fn transport_kind(&self) -> CommTransportKind {
            CommTransportKind::CudaIpc
        }

        fn has_channel(&self, comm: CommId) -> bool {
            self.comm == comm
        }

        fn rank(&self, comm: CommId) -> CommResult<u32> {
            self.check_comm(comm)?;
            Ok(self.rank)
        }

        fn world_size(&self, comm: CommId) -> CommResult<u32> {
            self.check_comm(comm)?;
            Ok(self.world)
        }

        fn all_reduce(
            &self,
            comm: CommId,
            op: ReduceOp,
            dtype: Dtype,
            ptr: DevicePtr,
            elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
            if self.world <= 1 || elements == 0 {
                return Ok(());
            }
            let elem_bytes = dtype_bytes(dtype)?;
            let max_chunk_elems = STAGE_BYTES / elem_bytes;
            let mut offset_elems = 0usize;
            while offset_elems < elements {
                let chunk_elems = (elements - offset_elems).min(max_chunk_elems);
                let chunk_bytes = chunk_elems * elem_bytes;
                let byte_off = (offset_elems * elem_bytes) as u64;
                memcpy_d2d_async(
                    self.peer_ptrs[self.rank as usize],
                    ptr + byte_off,
                    chunk_bytes,
                    stream,
                )?;
                self.barrier_phase(OFF_READY, stream)?;
                self.launch_reduce(dtype, op, ptr + byte_off, 0, chunk_elems as u64, stream)?;
                self.barrier_phase(OFF_DONE, stream)?;
                offset_elems += chunk_elems;
            }
            Ok(())
        }

        fn all_gather(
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
            self.check_comm(comm)?;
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
                let max_chunk_rows = STAGE_BYTES / row_bytes;
                let total_rows = rows as usize;
                let dpitch = row_bytes * (self.world as usize);
                let mut row_off = 0usize;
                while row_off < total_rows {
                    let chunk_rows = (total_rows - row_off).min(max_chunk_rows);
                    let chunk_bytes = chunk_rows * row_bytes;
                    memcpy_d2d_async(
                        self.peer_ptrs[self.rank as usize],
                        send_ptr + (row_off * row_bytes) as u64,
                        chunk_bytes,
                        stream,
                    )?;
                    self.barrier_phase(OFF_READY, stream)?;
                    for (k, &peer_ptr) in self.peer_ptrs.iter().enumerate().take(self.world as usize)
                    {
                        let dst = recv_ptr + (row_off * dpitch + k * row_bytes) as u64;
                        memcpy_2d_d2d_async(
                            dst,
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
                    for (k, &peer_ptr) in self.peer_ptrs.iter().enumerate().take(self.world as usize)
                    {
                        let dst = recv_ptr + (k * send_bytes + off) as u64;
                        memcpy_d2d_async(dst, peer_ptr, chunk, stream)?;
                    }
                    self.barrier_phase(OFF_DONE, stream)?;
                    off += chunk;
                }
            }
            Ok(())
        }

        fn reduce_scatter(
            &self,
            comm: CommId,
            op: ReduceOp,
            dtype: Dtype,
            send_ptr: DevicePtr,
            recv_ptr: DevicePtr,
            recv_elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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
                memcpy_d2d_async(self.peer_ptrs[self.rank as usize], send_ptr, total_bytes, stream)?;
                self.barrier_phase(OFF_READY, stream)?;
                let shard_off = (self.rank as usize * recv_elements * elem_bytes) as u64;
                self.launch_reduce(dtype, op, recv_ptr, shard_off, recv_elements as u64, stream)?;
                self.barrier_phase(OFF_DONE, stream)?;
            } else {
                let max_chunk_elems = STAGE_BYTES / elem_bytes;
                for target in 0..self.world {
                    let target_base = (target as usize * recv_elements * elem_bytes) as u64;
                    let mut off_elems = 0usize;
                    while off_elems < recv_elements {
                        let chunk_elems = (recv_elements - off_elems).min(max_chunk_elems);
                        let chunk_bytes = chunk_elems * elem_bytes;
                        let off_bytes = (off_elems * elem_bytes) as u64;
                        memcpy_d2d_async(
                            self.peer_ptrs[self.rank as usize],
                            send_ptr + target_base + off_bytes,
                            chunk_bytes,
                            stream,
                        )?;
                        self.barrier_phase(OFF_READY, stream)?;
                        if self.rank == target {
                            self.launch_reduce(
                                dtype,
                                op,
                                recv_ptr + off_bytes,
                                0,
                                chunk_elems as u64,
                                stream,
                            )?;
                        }
                        self.barrier_phase(OFF_DONE, stream)?;
                        off_elems += chunk_elems;
                    }
                }
            }
            Ok(())
        }

        fn broadcast(
            &self,
            comm: CommId,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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
                            stream_wait_u32_eq(stream, done, 1)?;
                            stream_write_u32(stream, done, 0)?;
                        }
                    }
                } else {
                    let ready = self.flag_addr(self.rank, OFF_OV_READY, root);
                    stream_wait_u32_eq(stream, ready, 1)?;
                    stream_write_u32(stream, ready, 0)?;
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

        fn send(
            &self,
            comm: CommId,
            dst_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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
                stream_wait_u32_eq(stream, done, 1)?;
                stream_write_u32(stream, done, 0)?;
                off += chunk;
            }
            Ok(())
        }

        fn recv(
            &self,
            comm: CommId,
            src_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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
                stream_wait_u32_eq(stream, ready, 1)?;
                stream_write_u32(stream, ready, 0)?;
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

    /// Multi-GPU NCCL transport implementing [`GpuTransport`].
    pub struct NcclTransport {
        comm: CommId,
        rank: u32,
        world: u32,
        device_ordinal: i32,
        raw: nccl::ncclComm_t,
        /// Lazily allocated staging buffer for multi-row width-concat `AllGather`.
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
        /// Opens an [`NcclTransport`] on `device_ordinal`, exchanging the 128-byte
        /// `ncclUniqueId` via the channel's bootstrap coordinator when `world > 1`.
        pub fn open(
            ch: &CommChannelConfig,
            auth_token: Option<&str>,
            device_ordinal: i32,
        ) -> CommResult<Self> {
            let world = ch.world_size;
            let rank = ch.local_rank;
            if world == 0 || rank >= world {
                return Err(CommError::InvalidConfig(format!(
                    "NcclTransport invalid rank {rank} / world {world}"
                )));
            }
            let _dev = DeviceGuard::push(device_ordinal)?;

            let unique_bytes = if world == 1 {
                let mut uid = nccl::ncclUniqueId { internal: [0; 128] };
                // SAFETY: live out-parameter.
                nccl_ok("ncclGetUniqueId", unsafe {
                    nccl::ncclGetUniqueId(&raw mut uid)
                })?;
                uid.internal.map(|b| b as u8)
            } else {
                let mut my_uid = [0u8; 128];
                if rank == 0 {
                    let mut uid = nccl::ncclUniqueId { internal: [0; 128] };
                    // SAFETY: live out-parameter.
                    nccl_ok("ncclGetUniqueId", unsafe {
                        nccl::ncclGetUniqueId(&raw mut uid)
                    })?;
                    my_uid = uid.internal.map(|b| b as u8);
                }
                let client = connect_bootstrap(ch, auth_token)?;
                let mut gathered = vec![0u8; 128 * world as usize];
                client.all_gather_bytes(ch.id, &my_uid, &mut gathered)?;
                let mut root_uid = [0u8; 128];
                root_uid.copy_from_slice(&gathered[..128]);
                root_uid
            };

            let uid = nccl::ncclUniqueId {
                internal: unique_bytes.map(|b| b as c_char),
            };
            let mut raw: nccl::ncclComm_t = core::ptr::null_mut();
            // SAFETY: valid `uid`, `world`, and `rank` on the bound CUDA device.
            nccl_ok("ncclCommInitRank", unsafe {
                nccl::ncclCommInitRank(&raw mut raw, world as c_int, uid, rank as c_int)
            })?;

            Ok(Self {
                comm: ch.id,
                rank,
                world,
                device_ordinal,
                raw,
                gather_stage: Mutex::new(None),
            })
        }

        fn check_comm(&self, comm: CommId) -> CommResult<()> {
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            Ok(())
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
    }

    impl GpuTransport for NcclTransport {
        fn transport_kind(&self) -> CommTransportKind {
            CommTransportKind::Nccl
        }

        fn has_channel(&self, comm: CommId) -> bool {
            self.comm == comm
        }

        fn rank(&self, comm: CommId) -> CommResult<u32> {
            self.check_comm(comm)?;
            Ok(self.rank)
        }

        fn world_size(&self, comm: CommId) -> CommResult<u32> {
            self.check_comm(comm)?;
            Ok(self.world)
        }

        fn all_reduce(
            &self,
            comm: CommId,
            op: ReduceOp,
            dtype: Dtype,
            ptr: DevicePtr,
            elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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

        fn all_gather(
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
            self.check_comm(comm)?;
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
            let elem_bytes = dtype_bytes(dtype)?;
            let row_bytes = (width as usize) * elem_bytes;
            let dpitch = row_bytes * (self.world as usize);
            if dpitch > STAGE_BYTES {
                return Err(CommError::SizeMismatch {
                    expected: STAGE_BYTES as u64,
                    actual: dpitch as u64,
                });
            }
            let stage_ptr = self.ensure_gather_stage()?;
            let stage_base = stage_ptr as usize as u64;
            let max_chunk_rows = STAGE_BYTES / dpitch;
            let total_rows = rows as usize;
            let mut row_off = 0usize;
            while row_off < total_rows {
                let chunk_rows = (total_rows - row_off).min(max_chunk_rows);
                let chunk_elems = chunk_rows * (width as usize);
                let chunk_shard_bytes = chunk_rows * row_bytes;
                let src_off = (row_off * row_bytes) as u64;
                // SAFETY: `stage_ptr` holds `STAGE_BYTES >= chunk_rows * dpitch`.
                nccl_ok("ncclAllGather(multi-row)", unsafe {
                    nccl::ncclAllGather(
                        (send_ptr + src_off) as usize as *const c_void,
                        stage_ptr,
                        chunk_elems,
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

        fn reduce_scatter(
            &self,
            comm: CommId,
            op: ReduceOp,
            dtype: Dtype,
            send_ptr: DevicePtr,
            recv_ptr: DevicePtr,
            recv_elements: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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

        fn broadcast(
            &self,
            comm: CommId,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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

        fn send(
            &self,
            comm: CommId,
            dst_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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

        fn recv(
            &self,
            comm: CommId,
            src_rank: u32,
            _tag: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            self.check_comm(comm)?;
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
        use crate::CommGroupKind;

        #[test]
        fn nccl_transport_world1_smoke_all_reduce_and_broadcast() {
            let cfg = CommChannelConfig {
                id: CommId::DEFAULT_TP,
                kind: CommGroupKind::Tp,
                transport: CommTransportKind::Nccl,
                world_size: 1,
                local_rank: 0,
                peers: Vec::new(),
                auth: CommAuth::None,
            };
            let nccl = NcclTransport::open(&cfg, None, 0).expect("nccl world=1 open");
            assert_eq!(nccl.transport_kind(), CommTransportKind::Nccl);
            assert_eq!(nccl.rank(CommId::DEFAULT_TP).unwrap(), 0);
            assert_eq!(nccl.world_size(CommId::DEFAULT_TP).unwrap(), 1);

            let mut dev_ptr: *mut c_void = core::ptr::null_mut();
            let mut stream: rt::cudaStream_t = core::ptr::null_mut();
            let host_in = [1.5f32, -2.25, 3.75, 4.0];
            let mut host_out = [0.0f32; 4];
            // SAFETY: allocating test-owned 16-byte device buffer and stream.
            unsafe {
                rt_ok("cudaMalloc", rt::cudaMalloc(&raw mut dev_ptr, 16)).unwrap();
                rt_ok(
                    "cudaMemcpy(H2D)",
                    rt::cudaMemcpy(
                        dev_ptr,
                        host_in.as_ptr().cast(),
                        16,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    ),
                )
                .unwrap();
                rt_ok(
                    "cudaStreamCreateWithFlags",
                    rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
                )
                .unwrap();
            }

            nccl.all_reduce(
                CommId::DEFAULT_TP,
                ReduceOp::Sum,
                Dtype::F32,
                dev_ptr as usize as u64,
                4,
                stream as usize as u64,
            )
            .expect("nccl world=1 all_reduce");
            nccl.broadcast(
                CommId::DEFAULT_TP,
                0,
                dev_ptr as usize as u64,
                16,
                stream as usize as u64,
            )
            .expect("nccl world=1 broadcast");

            // SAFETY: syncing stream, reading back test buffer, and freeing test resources.
            unsafe {
                rt_ok("cudaStreamSynchronize", rt::cudaStreamSynchronize(stream)).unwrap();
                rt_ok(
                    "cudaMemcpy(D2H)",
                    rt::cudaMemcpy(
                        host_out.as_mut_ptr().cast(),
                        dev_ptr,
                        16,
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    ),
                )
                .unwrap();
                let _ = rt::cudaStreamDestroy(stream);
                let _ = rt::cudaFree(dev_ptr);
            }
            assert_eq!(host_out, host_in);
        }

        #[test]
        fn cuda_ipc_transport_world1_looped_ptx_reduces_f32_bf16_nan_and_f16() {
            let cfg = CommChannelConfig {
                id: CommId::DEFAULT_TP,
                kind: CommGroupKind::Tp,
                transport: CommTransportKind::CudaIpc,
                world_size: 1,
                local_rank: 0,
                peers: Vec::new(),
                auth: CommAuth::None,
            };
            let ipc = CudaIpcTransport::open(&cfg, None, 0).expect("cuda_ipc world=1 open");
            assert_eq!(ipc.transport_kind(), CommTransportKind::CudaIpc);

            let mut dev_ptr: *mut c_void = core::ptr::null_mut();
            let mut stream: rt::cudaStream_t = core::ptr::null_mut();
            let host_f32 = [1.5f32, -2.5, 3.0, 4.25];
            let mut out_f32 = [0.0f32; 4];
            let host_bf16: [u16; 4] = [0x3f80, 0xc000, 0x7fc1, 0x4040]; // 1.0, -2.0, qNaN, 3.0
            let mut out_bf16 = [0u16; 4];
            // SAFETY: allocating test-owned 64-byte device buffer, running PTX kernel, and freeing.
            unsafe {
                rt_ok("cudaMalloc", rt::cudaMalloc(&raw mut dev_ptr, 64)).unwrap();
                rt_ok(
                    "cudaStreamCreateWithFlags",
                    rt::cudaStreamCreateWithFlags(&raw mut stream, rt::cudaStreamNonBlocking),
                )
                .unwrap();
                // f32 reduce
                rt_ok(
                    "cudaMemcpy",
                    rt::cudaMemcpy(
                        ipc.local_ptr,
                        host_f32.as_ptr().cast(),
                        16,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    ),
                )
                .unwrap();
                ipc.launch_reduce(
                    Dtype::F32,
                    ReduceOp::Sum,
                    dev_ptr as usize as u64,
                    0,
                    4,
                    stream as usize as u64,
                )
                .unwrap();
                rt_ok("cudaStreamSynchronize", rt::cudaStreamSynchronize(stream)).unwrap();
                rt_ok(
                    "cudaMemcpy",
                    rt::cudaMemcpy(
                        out_f32.as_mut_ptr().cast(),
                        dev_ptr,
                        16,
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    ),
                )
                .unwrap();
                assert_eq!(out_f32, host_f32);

                // bf16 reduce preserves qNaN payload
                rt_ok(
                    "cudaMemcpy",
                    rt::cudaMemcpy(
                        ipc.local_ptr,
                        host_bf16.as_ptr().cast(),
                        8,
                        rt::cudaMemcpyKind::cudaMemcpyHostToDevice,
                    ),
                )
                .unwrap();
                ipc.launch_reduce(
                    Dtype::Bf16,
                    ReduceOp::Sum,
                    dev_ptr as usize as u64,
                    0,
                    4,
                    stream as usize as u64,
                )
                .unwrap();
                rt_ok("cudaStreamSynchronize", rt::cudaStreamSynchronize(stream)).unwrap();
                rt_ok(
                    "cudaMemcpy",
                    rt::cudaMemcpy(
                        out_bf16.as_mut_ptr().cast(),
                        dev_ptr,
                        8,
                        rt::cudaMemcpyKind::cudaMemcpyDeviceToHost,
                    ),
                )
                .unwrap();
                assert_eq!(out_bf16[0], host_bf16[0]);
                assert_eq!(out_bf16[1], host_bf16[1]);
                assert!((out_bf16[2] & 0x7fff) > 0x7f80, "bf16 NaN corrupted: {:#x}", out_bf16[2]);
                assert_eq!(out_bf16[3], host_bf16[3]);

                let _ = rt::cudaStreamDestroy(stream);
                let _ = rt::cudaFree(dev_ptr);
            }
        }

        #[test]
        fn cuda_ipc_all_gather_rejects_oversized_row_without_overflow() {
            let cfg = CommChannelConfig {
                id: CommId::DEFAULT_TP,
                kind: CommGroupKind::Tp,
                transport: CommTransportKind::CudaIpc,
                world_size: 1,
                local_rank: 0,
                peers: Vec::new(),
                auth: CommAuth::None,
            };
            let mut ipc = CudaIpcTransport::open(&cfg, None, 0).expect("open");
            // Simulate multi-rank row_bytes > STAGE_BYTES check without touching device memory.
            ipc.world = 2;
            let oversized_width = ((STAGE_BYTES / 4) + 1) as u32;
            let err = ipc.all_gather(
                CommId::DEFAULT_TP,
                Dtype::F32,
                0,
                0,
                oversized_width as usize * 2,
                2,
                oversized_width,
                0,
            );
            ipc.world = 1; // restore before Drop so peer_ptrs[1] (0) is untouched
            assert!(matches!(err, Err(CommError::SizeMismatch { .. })));
        }
    }
}
