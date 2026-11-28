//! GPU-to-GPU collective and P2P transport layer ([`GpuTransport`]):
//!
//! - [`CudaIpcTransport`]: same-node cross-process GPU-to-GPU D2D via
//!   `cudaIpcGetMemHandle`/`cudaIpcOpenMemHandle` + `cuStreamWriteValue32_v2` /
//!   `cuStreamWaitValue32_v2` hardware command-processor memops + lightweight PTX
//!   elementwise reduction kernels. 100% capturable inside CUDA Graphs with zero
//!   host syncs per step, zero SM spin-wait deadlock (works across two OS processes
//!   sharing a single GPU as well as multi-GPU on one node).
//! - [`NcclTransport`]: multi-GPU NCCL transport behind the identical
//!   [`GpuTransport`] trait (`ncclAllReduce`, `ncclAllGather`, `ncclReduceScatter`,
//!   `ncclBroadcast`, `ncclSend`/`ncclRecv` inside `ncclGroupStart`/`ncclGroupEnd`).
//! - [`GpuComm`]: per-`CommId` router selecting [`CudaIpcTransport`] or
//!   [`NcclTransport`] from [`CommConfig`] without any dual paths.

#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use poem_ir::{CommId, Dtype};

use crate::{CommChannelConfig, CommConfig, CommError, CommResult, CommTransportKind, ReduceOp};

/// Device pointer represented as a `Send + Sync`-safe `u64` address.
pub type DevicePtr = u64;

/// Opaque CUDA/GPU stream handle represented as a `Send + Sync`-safe `u64`.
pub type StreamHandle = u64;

/// Unified GPU-to-GPU collective, broadcast, and P2P transport contract.
///
/// Implemented by both `CudaIpcTransport` (same-node IPC D2D) and
/// `NcclTransport` (multi-GPU NCCL) so `engine-cuda` and `comm::rebalance`
/// execute through a single uniform trait with zero host syncs on the serving
/// graph replay path.
pub trait GpuTransport: Send + Sync {
    /// Underlying transport kind (`CudaIpc` or `Nccl`).
    fn transport_kind(&self) -> CommTransportKind;

    /// Returns true if `comm` is registered on this transport.
    fn has_channel(&self, comm: CommId) -> bool;

    /// Returns this process's local rank within `comm`.
    fn rank(&self, comm: CommId) -> CommResult<u32>;

    /// Returns the world size of `comm`.
    fn world_size(&self, comm: CommId) -> CommResult<u32>;

    /// In-place D2D `AllReduce` on `stream` over `elements` of `dtype` at `ptr`.
    fn all_reduce(
        &self,
        comm: CommId,
        op: ReduceOp,
        dtype: Dtype,
        ptr: DevicePtr,
        elements: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    /// D2D `AllGather` on `stream` from `send_ptr` (`send_elements`) into `recv_ptr`
    /// (`world * send_elements`). When `rows > 1`, concatenates shards along the
    /// column (`width`) axis directly in device memory.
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

    /// D2D `ReduceScatter` on `stream` from `send_ptr` (`world * recv_elements`)
    /// into `recv_ptr` (`recv_elements`).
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

    /// D2D `Broadcast` of `bytes` from `root` to all ranks on `comm` on `stream`.
    /// Used inside captured CUDA Graphs for `ControlPlan::Overlay`
    /// (`StepControl[wave_slot]`) with zero host syncs.
    fn broadcast(
        &self,
        comm: CommId,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    /// Point-to-point D2D `Send` of `bytes` from `ptr` to `dst_rank` on `stream`.
    fn send(
        &self,
        comm: CommId,
        dst_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    /// Point-to-point D2D `Recv` of `bytes` into `ptr` from `src_rank` on `stream`.
    fn recv(
        &self,
        comm: CommId,
        src_rank: u32,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()>;

    /// Number of host synchronizations performed by this transport since creation
    /// or last [`Self::reset_host_sync_count`]. Must remain `0` during serving graph
    /// replay.
    fn host_sync_count(&self) -> u64;

    /// Resets the host synchronization counter to `0`.
    fn reset_host_sync_count(&self);
}

/// Per-`CommId` GPU transport table routing `CudaIpc` and `Nccl` channels through
/// the unified [`GpuTransport`] trait.
pub struct GpuComm {
    channels: BTreeMap<CommId, (CommChannelConfig, Arc<dyn GpuTransport>)>,
    host_syncs: AtomicU64,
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
    /// Creates an empty [`GpuComm`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            channels: BTreeMap::new(),
            host_syncs: AtomicU64::new(0),
        }
    }

    /// Opens all `CudaIpc` and `Nccl` channels declared in `config` on `device_ordinal`.
    ///
    /// Performs one-time IPC handle / `ncclUniqueId` exchange over each channel's
    /// bootstrap coordinator before returning, so all device pointers and communicators
    /// are ready for CUDA Graph capture with zero subsequent host syncs.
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
                let transport: Arc<dyn GpuTransport> = match ch.transport {
                    CommTransportKind::CudaIpc => Arc::new(cuda_impl::CudaIpcTransport::open(
                        ch,
                        auth_token.as_deref(),
                        device_ordinal,
                    )?),
                    CommTransportKind::Nccl => Arc::new(cuda_impl::NcclTransport::open(
                        ch,
                        auth_token.as_deref(),
                        device_ordinal,
                    )?),
                    _ => unreachable!(),
                };
                channels.insert(ch.id, (ch.clone(), transport));
            }
            Ok(Self {
                channels,
                host_syncs: AtomicU64::new(0),
            })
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

    /// Registers an already-opened [`GpuTransport`] for `cfg` (used in unit/integration tests).
    pub fn insert(&mut self, cfg: CommChannelConfig, transport: Arc<dyn GpuTransport>) {
        self.channels.insert(cfg.id, (cfg, transport));
    }

    /// True if no GPU transport channels are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// Returns the [`CommChannelConfig`] for `comm`, if present.
    #[must_use]
    pub fn channel(&self, comm: CommId) -> Option<&CommChannelConfig> {
        self.channels.get(&comm).map(|(cfg, _)| cfg)
    }

    /// Returns the first channel of the requested [`crate::CommGroupKind`], if any.
    #[must_use]
    pub fn channel_of_kind(&self, kind: crate::CommGroupKind) -> Option<&CommChannelConfig> {
        self.channels
            .values()
            .find(|(cfg, _)| cfg.kind == kind)
            .map(|(cfg, _)| cfg)
    }

    fn get(&self, comm: CommId) -> CommResult<(&CommChannelConfig, &Arc<dyn GpuTransport>)> {
        self.channels
            .get(&comm)
            .map(|(cfg, t)| (cfg, t))
            .ok_or(CommError::UnknownChannel(comm))
    }

    /// Convenience PP-edge send deriving `dst_rank` from channel metadata.
    pub fn send_pp(
        &self,
        comm: CommId,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (ch, t) = self.get(comm)?;
        let dst_rank = match ch.kind {
            crate::CommGroupKind::PpEdge { .. } => 1,
            _ => ch
                .peers
                .first()
                .map(|p| p.rank)
                .ok_or_else(|| CommError::InvalidConfig(format!("no peer rank on {comm:?}")))?,
        };
        t.send(comm, dst_rank, tag, ptr, bytes, stream)
    }

    /// Convenience PP-edge recv deriving `src_rank` from channel metadata.
    pub fn recv_pp(
        &self,
        comm: CommId,
        tag: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (ch, t) = self.get(comm)?;
        let src_rank = match ch.kind {
            crate::CommGroupKind::PpEdge { .. } => 0,
            _ => ch
                .peers
                .first()
                .map(|p| p.rank)
                .ok_or_else(|| CommError::InvalidConfig(format!("no peer rank on {comm:?}")))?,
        };
        t.recv(comm, src_rank, tag, ptr, bytes, stream)
    }

    /// Convenience overlay broadcast on the `CommGroupKind::OverlayFeedback` channel.
    pub fn broadcast_overlay(
        &self,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (comm_id, t) = self
            .channels
            .iter()
            .find(|(_, (cfg, _))| cfg.kind == crate::CommGroupKind::OverlayFeedback)
            .map(|(&id, (_, t))| (id, t))
            .ok_or_else(|| {
                CommError::InvalidConfig("no OverlayFeedback GPU channel configured".into())
            })?;
        t.broadcast(comm_id, root, ptr, bytes, stream)
    }

    /// Executes an ordered list of GPU expert slot moves (for [`crate::rebalance::RebalancePlan`])
    /// over `comm` on `stream`. Every rank executes the exact same move sequence so
    /// P2P sends and receives match cleanly without deadlock on both `CudaIpc` and `Nccl`.
    pub fn exchange_expert_slots(
        &self,
        comm: CommId,
        moves: &[(u32, u32, DevicePtr, DevicePtr, usize)],
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (ch, t) = self.get(comm)?;
        let my_rank = ch.local_rank;
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        let is_nccl = t.transport_kind() == CommTransportKind::Nccl;
        #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
        if is_nccl {
            cuda_impl::nccl_group_start()?;
        }
        let res = (|| -> CommResult<()> {
            for (idx, &(src_rank, dst_rank, src_ptr, dst_ptr, bytes)) in moves.iter().enumerate() {
                if bytes == 0 {
                    continue;
                }
                let tag = u32::try_from(idx).unwrap_or(u32::MAX);
                if src_rank == my_rank && dst_rank == my_rank {
                    #[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
                    {
                        if src_ptr != dst_ptr {
                            cuda_impl::memcpy_d2d_async(dst_ptr, src_ptr, bytes, stream)?;
                        }
                    }
                    #[cfg(not(all(feature = "cuda", not(target_arch = "wasm32"))))]
                    {
                        let _ = (src_ptr, dst_ptr);
                    }
                } else if src_rank == my_rank {
                    t.send(comm, dst_rank, tag, src_ptr, bytes, stream)?;
                } else if dst_rank == my_rank {
                    t.recv(comm, src_rank, tag, dst_ptr, bytes, stream)?;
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
        let (_, t) = self.get(comm)?;
        t.rank(comm)
    }

    fn world_size(&self, comm: CommId) -> CommResult<u32> {
        let (_, t) = self.get(comm)?;
        t.world_size(comm)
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
        let (_, t) = self.get(comm)?;
        t.all_reduce(comm, op, dtype, ptr, elements, stream)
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
        let (_, t) = self.get(comm)?;
        t.all_gather(comm, dtype, send_ptr, recv_ptr, send_elements, rows, width, stream)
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
        let (_, t) = self.get(comm)?;
        t.reduce_scatter(comm, op, dtype, send_ptr, recv_ptr, recv_elements, stream)
    }

    fn broadcast(
        &self,
        comm: CommId,
        root: u32,
        ptr: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> CommResult<()> {
        let (_, t) = self.get(comm)?;
        t.broadcast(comm, root, ptr, bytes, stream)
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
        let (_, t) = self.get(comm)?;
        t.send(comm, dst_rank, tag, ptr, bytes, stream)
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
        let (_, t) = self.get(comm)?;
        t.recv(comm, src_rank, tag, ptr, bytes, stream)
    }

    fn host_sync_count(&self) -> u64 {
        let child_syncs: u64 = self
            .channels
            .values()
            .map(|(_, t)| t.host_sync_count())
            .sum();
        self.host_syncs.load(Ordering::Relaxed) + child_syncs
    }

    fn reset_host_sync_count(&self) {
        self.host_syncs.store(0, Ordering::Relaxed);
        for (_, t) in self.channels.values() {
            t.reset_host_sync_count();
        }
    }
}

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
pub use cuda_impl::{CudaIpcTransport, NcclTransport};

#[cfg(all(feature = "cuda", not(target_arch = "wasm32")))]
mod cuda_impl {
    use core::ffi::{c_char, c_int, c_uint, c_void};
    use std::ffi::CString;
    use std::sync::atomic::{AtomicU64, Ordering};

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

    /// Maximum ranks supported by the fixed-slot IPC control block.
    const MAX_IPC_RANKS: usize = 8;
    /// Per-rank staging slab for D2D collectives & P2P (16 MiB, chunked if larger).
    const STAGE_BYTES: usize = 16 * 1024 * 1024;
    /// Per-rank dedicated `ControlPlan::Overlay` broadcast buffer (64 KiB).
    const OVERLAY_BYTES: usize = 64 * 1024;
    /// Cache-line stride per hardware wait/write flag word (128 bytes).
    const FLAG_STRIDE: usize = 128;
    /// Control block size: 4 arrays × 8 ranks × 128 bytes = 4096 bytes.
    const CTRL_BYTES: usize = 4 * MAX_IPC_RANKS * FLAG_STRIDE;
    const TOTAL_SLAB_BYTES: usize = STAGE_BYTES + OVERLAY_BYTES + CTRL_BYTES;

    const OFF_OVERLAY: u64 = STAGE_BYTES as u64;
    const OFF_READY: u64 = (STAGE_BYTES + OVERLAY_BYTES) as u64;
    const OFF_DONE: u64 = OFF_READY + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;
    const OFF_OV_READY: u64 = OFF_DONE + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;
    const OFF_OV_DONE: u64 = OFF_OV_READY + (MAX_IPC_RANKS * FLAG_STRIDE) as u64;

    /// Minimal PTX 7.0 elementwise reduction kernels for `CudaIpcTransport`.
    ///
    /// Pure memory-bandwidth kernels with ZERO SM spin-wait: all cross-rank
    /// synchronization happens via hardware command-processor `cuStreamWriteValue32_v2` /
    /// `cuStreamWaitValue32_v2` memops, making the entire collective 100% CUDA Graph
    /// capturable and deadlock-free even across two OS processes sharing one GPU.
    ///
    /// `op`: `0 = Sum`, `1 = Max`, `2 = Min`.
    const IPC_REDUCE_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64

.visible .entry pie_ipc_reduce_f32(
    .param .u64 p_dst,
    .param .u64 p0,
    .param .u64 p1,
    .param .u64 p2,
    .param .u64 p3,
    .param .u64 p4,
    .param .u64 p5,
    .param .u64 p6,
    .param .u64 p7,
    .param .u32 p_world,
    .param .u32 p_op,
    .param .u64 p_n
) {
    .reg .pred %p<12>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3;
    ld.param.u64 %rd1, [p_n];
    setp.ge.u64 %p0, %rd0, %rd1;
    @%p0 bra DONE;

    shl.b64 %rd2, %rd0, 2;
    ld.param.u32 %r4, [p_world];
    ld.param.u32 %r5, [p_op];

    ld.param.u64 %rd3, [p0];
    add.u64 %rd3, %rd3, %rd2;
    ld.global.f32 %f0, [%rd3];

    setp.gt.u32 %p1, %r4, 1;
    @!%p1 bra STORE;
    ld.param.u64 %rd4, [p1];
    add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f1, [%rd4];
    setp.eq.u32 %p9, %r5, 0;
    @%p9 add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p10, %r5, 1;
    @%p10 max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p11, %r5, 2;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p2, %r4, 2;
    @!%p2 bra STORE;
    ld.param.u64 %rd5, [p2];
    add.u64 %rd5, %rd5, %rd2;
    ld.global.f32 %f1, [%rd5];
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p3, %r4, 3;
    @!%p3 bra STORE;
    ld.param.u64 %rd6, [p3];
    add.u64 %rd6, %rd6, %rd2;
    ld.global.f32 %f1, [%rd6];
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p4, %r4, 4;
    @!%p4 bra STORE;
    ld.param.u64 %rd7, [p4];
    add.u64 %rd7, %rd7, %rd2;
    ld.global.f32 %f1, [%rd7];
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p5, %r4, 5;
    @!%p5 bra STORE;
    ld.param.u64 %rd8, [p5];
    add.u64 %rd8, %rd8, %rd2;
    ld.global.f32 %f1, [%rd8];
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p6, %r4, 6;
    @!%p6 bra STORE;
    ld.param.u64 %rd9, [p6];
    add.u64 %rd9, %rd9, %rd2;
    ld.global.f32 %f1, [%rd9];
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p7, %r4, 7;
    @!%p7 bra STORE;
    ld.param.u64 %rd10, [p7];
    add.u64 %rd10, %rd10, %rd2;
    ld.global.f32 %f1, [%rd10];
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

STORE:
    ld.param.u64 %rd11, [p_dst];
    add.u64 %rd11, %rd11, %rd2;
    st.global.f32 [%rd11], %f0;
DONE:
    ret;
}

.visible .entry pie_ipc_reduce_bf16(
    .param .u64 p_dst,
    .param .u64 p0,
    .param .u64 p1,
    .param .u64 p2,
    .param .u64 p3,
    .param .u64 p4,
    .param .u64 p5,
    .param .u64 p6,
    .param .u64 p7,
    .param .u32 p_world,
    .param .u32 p_op,
    .param .u64 p_n
) {
    .reg .pred %p<12>;
    .reg .u16 %h<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    cvt.u64.u32 %rd0, %r3;
    ld.param.u64 %rd1, [p_n];
    setp.ge.u64 %p0, %rd0, %rd1;
    @%p0 bra DONE;

    shl.b64 %rd2, %rd0, 1;
    ld.param.u32 %r4, [p_world];
    ld.param.u32 %r5, [p_op];

    ld.param.u64 %rd3, [p0];
    add.u64 %rd3, %rd3, %rd2;
    ld.global.u16 %h0, [%rd3];
    cvt.u32.u16 %r6, %h0;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f0, %r6;

    setp.gt.u32 %p1, %r4, 1;
    @!%p1 bra STORE;
    ld.param.u64 %rd4, [p1];
    add.u64 %rd4, %rd4, %rd2;
    ld.global.u16 %h1, [%rd4];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    setp.eq.u32 %p9, %r5, 0;
    @%p9 add.f32 %f0, %f0, %f1;
    setp.eq.u32 %p10, %r5, 1;
    @%p10 max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p11, %r5, 2;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p2, %r4, 2;
    @!%p2 bra STORE;
    ld.param.u64 %rd5, [p2];
    add.u64 %rd5, %rd5, %rd2;
    ld.global.u16 %h1, [%rd5];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p3, %r4, 3;
    @!%p3 bra STORE;
    ld.param.u64 %rd6, [p3];
    add.u64 %rd6, %rd6, %rd2;
    ld.global.u16 %h1, [%rd6];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p4, %r4, 4;
    @!%p4 bra STORE;
    ld.param.u64 %rd7, [p4];
    add.u64 %rd7, %rd7, %rd2;
    ld.global.u16 %h1, [%rd7];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p5, %r4, 5;
    @!%p5 bra STORE;
    ld.param.u64 %rd8, [p5];
    add.u64 %rd8, %rd8, %rd2;
    ld.global.u16 %h1, [%rd8];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p6, %r4, 6;
    @!%p6 bra STORE;
    ld.param.u64 %rd9, [p6];
    add.u64 %rd9, %rd9, %rd2;
    ld.global.u16 %h1, [%rd9];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

    setp.gt.u32 %p7, %r4, 7;
    @!%p7 bra STORE;
    ld.param.u64 %rd10, [p7];
    add.u64 %rd10, %rd10, %rd2;
    ld.global.u16 %h1, [%rd10];
    cvt.u32.u16 %r6, %h1;
    shl.b32 %r6, %r6, 16;
    mov.b32 %f1, %r6;
    @%p9 add.f32 %f0, %f0, %f1;
    @%p10 max.f32 %f0, %f0, %f1;
    @%p11 min.f32 %f0, %f0, %f1;

STORE:
    // Round-to-nearest-even f32 -> bf16
    mov.b32 %r7, %f0;
    shr.b32 %r8, %r7, 16;
    and.b32 %r8, %r8, 1;
    add.u32 %r9, %r7, 32767;
    add.u32 %r9, %r9, %r8;
    shr.b32 %r9, %r9, 16;
    cvt.u16.u32 %h2, %r9;
    ld.param.u64 %rd11, [p_dst];
    add.u64 %rd11, %rd11, %rd2;
    st.global.u16 [%rd11], %h2;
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
        // SAFETY: `addr` points to a 4-byte aligned, 128-byte padded flag word in
        // a live IPC-mapped device slab; `stream` is a live CUDA stream (or capturing).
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
        // SAFETY: `addr` points to a 4-byte aligned, 128-byte padded flag word in
        // a live IPC-mapped device slab; `stream` is a live CUDA stream (or capturing).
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
        // Bootstrap address may be unix:// or ip:port regardless of GPU data transport.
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
        local_event: rt::cudaEvent_t,
        /// Device base pointers of every rank's IPC slab (`0..world`).
        peer_ptrs: [u64; MAX_IPC_RANKS],
        /// Opened peer IPC events (non-null for `r != rank`, closed on drop).
        peer_events: Vec<rt::cudaEvent_t>,
        /// Loaded PTX module & reduction kernels.
        module: dr::CUmodule,
        fn_reduce_f32: dr::CUfunction,
        fn_reduce_bf16: dr::CUfunction,
        host_syncs: AtomicU64,
    }

    // SAFETY: device pointers, IPC handles, and loaded CUmodule/CUfunction handles are
    // immutable after `open`; CUDA driver/runtime calls on caller-provided streams are
    // thread-safe when the caller's stream is driven serially.
    unsafe impl Send for CudaIpcTransport {}
    // SAFETY: see above; mutable state is solely an `AtomicU64`.
    unsafe impl Sync for CudaIpcTransport {}

    impl Drop for CudaIpcTransport {
        fn drop(&mut self) {
            // SAFETY: best-effort cleanup of resources owned by this transport.
            unsafe {
                let _ = rt::cudaSetDevice(self.device_ordinal);
                for (r, &ptr) in self.peer_ptrs.iter().take(self.world as usize).enumerate() {
                    if r as u32 != self.rank && ptr != 0 {
                        let _ = rt::cudaIpcCloseMemHandle(ptr as usize as *mut c_void);
                    }
                }
                for &ev in &self.peer_events {
                    if !ev.is_null() {
                        let _ = rt::cudaEventDestroy(ev);
                    }
                }
                if !self.local_event.is_null() {
                    let _ = rt::cudaEventDestroy(self.local_event);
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
        /// 64-byte CUDA IPC memory and event handles once over the bootstrap coordinator.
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

            // SAFETY: bind device and allocate/zero local IPC slab + IPC event.
            let (local_ptr, local_event, mem_handle, ev_handle, module, fn_f32, fn_bf16) = unsafe {
                rt_ok("cudaSetDevice", rt::cudaSetDevice(device_ordinal))?;
                let mut local_ptr: *mut c_void = core::ptr::null_mut();
                rt_ok("cudaMalloc(ipc_slab)", rt::cudaMalloc(&raw mut local_ptr, TOTAL_SLAB_BYTES))?;
                rt_ok("cudaMemset(ipc_slab)", rt::cudaMemset(local_ptr, 0, TOTAL_SLAB_BYTES))?;
                rt_ok("cudaDeviceSynchronize(ipc_init)", rt::cudaDeviceSynchronize())?;

                let mut mem_handle = rt::cudaIpcMemHandle_t { reserved: [0; 64] };
                rt_ok(
                    "cudaIpcGetMemHandle",
                    rt::cudaIpcGetMemHandle(&raw mut mem_handle, local_ptr),
                )?;

                let mut local_event: rt::cudaEvent_t = core::ptr::null_mut();
                let ev_flags = rt::cudaEventDisableTiming | rt::cudaEventInterprocess;
                rt_ok(
                    "cudaEventCreateWithFlags(ipc)",
                    rt::cudaEventCreateWithFlags(&raw mut local_event, ev_flags),
                )?;
                let mut ev_handle = rt::cudaIpcEventHandle_t { reserved: [0; 64] };
                rt_ok(
                    "cudaIpcGetEventHandle",
                    rt::cudaIpcGetEventHandle(&raw mut ev_handle, local_event),
                )?;

                let ptx = CString::new(IPC_REDUCE_PTX)
                    .map_err(|e| CommError::Transport(format!("ptx cstring: {e}")))?;
                let mut module: dr::CUmodule = core::ptr::null_mut();
                dr_ok(
                    "cuModuleLoadData(ipc_reduce)",
                    dr::cuModuleLoadData(&raw mut module, ptx.as_ptr().cast()),
                )?;
                let name_f32 = CString::new("pie_ipc_reduce_f32").unwrap();
                let name_bf16 = CString::new("pie_ipc_reduce_bf16").unwrap();
                let mut fn_f32: dr::CUfunction = core::ptr::null_mut();
                let mut fn_bf16: dr::CUfunction = core::ptr::null_mut();
                dr_ok(
                    "cuModuleGetFunction(pie_ipc_reduce_f32)",
                    dr::cuModuleGetFunction(&raw mut fn_f32, module, name_f32.as_ptr()),
                )?;
                dr_ok(
                    "cuModuleGetFunction(pie_ipc_reduce_bf16)",
                    dr::cuModuleGetFunction(&raw mut fn_bf16, module, name_bf16.as_ptr()),
                )?;
                (local_ptr, local_event, mem_handle, ev_handle, module, fn_f32, fn_bf16)
            };

            let mut peer_ptrs = [0u64; MAX_IPC_RANKS];
            let mut peer_events = Vec::new();
            peer_ptrs[rank as usize] = local_ptr as usize as u64;

            if world > 1 {
                let mut send_bytes = [0u8; 128];
                for (i, &b) in mem_handle.reserved.iter().enumerate() {
                    send_bytes[i] = b as u8;
                }
                for (i, &b) in ev_handle.reserved.iter().enumerate() {
                    send_bytes[64 + i] = b as u8;
                }
                let client = connect_bootstrap(ch, auth_token)?;
                let mut gathered = vec![0u8; 128 * world as usize];
                client.all_gather_bytes(ch.id, &send_bytes, &mut gathered)?;

                for r in 0..world as usize {
                    if r as u32 == rank {
                        continue;
                    }
                    let slice = &gathered[r * 128..(r + 1) * 128];
                    let mut pmh = rt::cudaIpcMemHandle_t { reserved: [0; 64] };
                    for i in 0..64 {
                        pmh.reserved[i] = slice[i] as c_char;
                    }
                    let mut peh = rt::cudaIpcEventHandle_t { reserved: [0; 64] };
                    for i in 0..64 {
                        peh.reserved[i] = slice[64 + i] as c_char;
                    }
                    // SAFETY: opening peer IPC handles exchanged over authenticated bootstrap.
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
                        peer_ptrs[r] = pptr as usize as u64;
                        let mut pev: rt::cudaEvent_t = core::ptr::null_mut();
                        rt_ok(
                            "cudaIpcOpenEventHandle",
                            rt::cudaIpcOpenEventHandle(&raw mut pev, peh),
                        )?;
                        peer_events.push(pev);
                    }
                }
                // Ensure every rank has opened all IPC handles before any rank starts capturing/firing.
                client.barrier(ch.id)?;
            }

            Ok(Self {
                comm: ch.id,
                rank,
                world,
                device_ordinal,
                local_ptr,
                local_event,
                peer_ptrs,
                peer_events,
                module,
                fn_reduce_f32: fn_f32,
                fn_reduce_bf16: fn_bf16,
                host_syncs: AtomicU64::new(0),
            })
        }

        fn flag_addr(&self, owner: u32, base_off: u64, slot: u32) -> u64 {
            self.peer_ptrs[owner as usize] + base_off + (slot as u64) * (FLAG_STRIDE as u64)
        }

        fn barrier_ready(&self, stream: StreamHandle) -> CommResult<()> {
            for p in 0..self.world {
                if p != self.rank {
                    stream_write_u32(stream, self.flag_addr(p, OFF_READY, self.rank), 1)?;
                }
            }
            for p in 0..self.world {
                if p != self.rank {
                    let my_flag = self.flag_addr(self.rank, OFF_READY, p);
                    stream_wait_u32_eq(stream, my_flag, 1)?;
                    stream_write_u32(stream, my_flag, 0)?;
                }
            }
            Ok(())
        }

        fn barrier_done(&self, stream: StreamHandle) -> CommResult<()> {
            for p in 0..self.world {
                if p != self.rank {
                    stream_write_u32(stream, self.flag_addr(p, OFF_DONE, self.rank), 1)?;
                }
            }
            for p in 0..self.world {
                if p != self.rank {
                    let my_flag = self.flag_addr(self.rank, OFF_DONE, p);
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
                other => {
                    return Err(CommError::Unsupported(format!(
                        "CudaIpcTransport reduce unsupported dtype {other:?}"
                    )));
                }
            };
            let mut p0 = self.peer_ptrs[0].wrapping_add(peer_offset_bytes);
            let mut p1 = self.peer_ptrs[1].wrapping_add(peer_offset_bytes);
            let mut p2 = self.peer_ptrs[2].wrapping_add(peer_offset_bytes);
            let mut p3 = self.peer_ptrs[3].wrapping_add(peer_offset_bytes);
            let mut p4 = self.peer_ptrs[4].wrapping_add(peer_offset_bytes);
            let mut p5 = self.peer_ptrs[5].wrapping_add(peer_offset_bytes);
            let mut p6 = self.peer_ptrs[6].wrapping_add(peer_offset_bytes);
            let mut p7 = self.peer_ptrs[7].wrapping_add(peer_offset_bytes);
            let mut dst_arg = dst;
            let mut world_arg = self.world;
            let mut op_arg = op_code(op);
            let mut n_arg = n;
            let mut params: [*mut c_void; 12] = [
                (&raw mut dst_arg).cast(),
                (&raw mut p0).cast(),
                (&raw mut p1).cast(),
                (&raw mut p2).cast(),
                (&raw mut p3).cast(),
                (&raw mut p4).cast(),
                (&raw mut p5).cast(),
                (&raw mut p6).cast(),
                (&raw mut p7).cast(),
                (&raw mut world_arg).cast(),
                (&raw mut op_arg).cast(),
                (&raw mut n_arg).cast(),
            ];
            let threads = 256u32;
            let blocks = u32::try_from(n.div_ceil(u64::from(threads))).unwrap_or(u32::MAX);
            // SAFETY: all 12 kernel parameter pointers match the PTX signature and live
            // through `cuLaunchKernel`, which copies the parameter block before returning.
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            Ok(self.rank)
        }

        fn world_size(&self, comm: CommId) -> CommResult<u32> {
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
                self.barrier_ready(stream)?;
                self.launch_reduce(dtype, op, ptr + byte_off, 0, chunk_elems as u64, stream)?;
                self.barrier_done(stream)?;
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
                let max_chunk_rows = (STAGE_BYTES / row_bytes).max(1);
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
                    self.barrier_ready(stream)?;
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
                    self.barrier_done(stream)?;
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
                    self.barrier_ready(stream)?;
                    for (k, &peer_ptr) in self.peer_ptrs.iter().enumerate().take(self.world as usize)
                    {
                        let dst = recv_ptr + (k * send_bytes + off) as u64;
                        memcpy_d2d_async(dst, peer_ptr, chunk, stream)?;
                    }
                    self.barrier_done(stream)?;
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
            let total_elems = recv_elements * (self.world as usize);
            let total_bytes = total_elems * elem_bytes;
            if total_bytes <= STAGE_BYTES {
                memcpy_d2d_async(self.peer_ptrs[self.rank as usize], send_ptr, total_bytes, stream)?;
                self.barrier_ready(stream)?;
                let shard_off = (self.rank as usize * recv_elements * elem_bytes) as u64;
                self.launch_reduce(dtype, op, recv_ptr, shard_off, recv_elements as u64, stream)?;
                self.barrier_done(stream)?;
            } else {
                // Chunked reduce-scatter per target rank slice.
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
                        self.barrier_ready(stream)?;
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
                        self.barrier_done(stream)?;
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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

        fn host_sync_count(&self) -> u64 {
            self.host_syncs.load(Ordering::Relaxed)
        }

        fn reset_host_sync_count(&self) {
            self.host_syncs.store(0, Ordering::Relaxed);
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

    /// Multi-GPU NCCL transport implementing the identical [`GpuTransport`] trait.
    pub struct NcclTransport {
        comm: CommId,
        rank: u32,
        world: u32,
        device_ordinal: i32,
        raw: nccl::ncclComm_t,
        /// Reusable staging buffer for multi-row width-concat `AllGather` (allocated once).
        gather_stage: *mut c_void,
        host_syncs: AtomicU64,
    }

    // SAFETY: `ncclComm_t` is used serially from the shard's single lane thread.
    unsafe impl Send for NcclTransport {}
    // SAFETY: immutable handles after `open`; counter is atomic.
    unsafe impl Sync for NcclTransport {}

    impl Drop for NcclTransport {
        fn drop(&mut self) {
            // SAFETY: best-effort cleanup of NCCL comm and staging buffer.
            unsafe {
                let _ = rt::cudaSetDevice(self.device_ordinal);
                if !self.gather_stage.is_null() {
                    let _ = rt::cudaFree(self.gather_stage);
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
            // SAFETY: set CUDA device before calling NCCL init.
            unsafe {
                rt_ok("cudaSetDevice", rt::cudaSetDevice(device_ordinal))?;
            }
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

            let mut gather_stage: *mut c_void = core::ptr::null_mut();
            // SAFETY: allocate small reusable staging buffer for multi-row AllGather.
            unsafe {
                rt_ok(
                    "cudaMalloc(nccl_gather_stage)",
                    rt::cudaMalloc(&raw mut gather_stage, STAGE_BYTES),
                )?;
            }

            Ok(Self {
                comm: ch.id,
                rank,
                world,
                device_ordinal,
                raw,
                gather_stage,
                host_syncs: AtomicU64::new(0),
            })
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            Ok(self.rank)
        }

        fn world_size(&self, comm: CommId) -> CommResult<u32> {
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            if elements == 0 {
                return Ok(());
            }
            let dt = nccl_dtype(dtype)?;
            // SAFETY: valid NCCL communicator, live device pointer, and stream.
            let code = unsafe {
                nccl::ncclAllReduce(
                    ptr as usize as *const c_void,
                    ptr as usize as *mut c_void,
                    elements,
                    dt,
                    nccl_red_op(op),
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            };
            nccl_ok("ncclAllReduce", code)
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            if send_elements == 0 {
                return Ok(());
            }
            let dt = nccl_dtype(dtype)?;
            if rows <= 1 || self.world <= 1 {
                // SAFETY: valid NCCL communicator and device buffers.
                let code = unsafe {
                    nccl::ncclAllGather(
                        send_ptr as usize as *const c_void,
                        recv_ptr as usize as *mut c_void,
                        send_elements,
                        dt,
                        self.raw,
                        stream as usize as nccl::cudaStream_t,
                    )
                };
                return nccl_ok("ncclAllGather", code);
            }
            let elem_bytes = dtype_bytes(dtype)?;
            let row_bytes = (width as usize) * elem_bytes;
            let total_bytes = send_elements * elem_bytes * (self.world as usize);
            if total_bytes > STAGE_BYTES {
                return Err(CommError::SizeMismatch {
                    expected: STAGE_BYTES as u64,
                    actual: total_bytes as u64,
                });
            }
            // SAFETY: `self.gather_stage` holds `STAGE_BYTES >= total_bytes`.
            let code = unsafe {
                nccl::ncclAllGather(
                    send_ptr as usize as *const c_void,
                    self.gather_stage,
                    send_elements,
                    dt,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            };
            nccl_ok("ncclAllGather(multi-row)", code)?;
            let shard_bytes = send_elements * elem_bytes;
            let dpitch = row_bytes * (self.world as usize);
            let stage_base = self.gather_stage as usize as u64;
            for k in 0..self.world as usize {
                memcpy_2d_d2d_async(
                    recv_ptr + (k * row_bytes) as u64,
                    dpitch,
                    stage_base + (k * shard_bytes) as u64,
                    row_bytes,
                    row_bytes,
                    rows as usize,
                    stream,
                )?;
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            if recv_elements == 0 {
                return Ok(());
            }
            let dt = nccl_dtype(dtype)?;
            // SAFETY: valid NCCL communicator and device buffers.
            let code = unsafe {
                nccl::ncclReduceScatter(
                    send_ptr as usize as *const c_void,
                    recv_ptr as usize as *mut c_void,
                    recv_elements,
                    dt,
                    nccl_red_op(op),
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            };
            nccl_ok("ncclReduceScatter", code)
        }

        fn broadcast(
            &self,
            comm: CommId,
            root: u32,
            ptr: DevicePtr,
            bytes: usize,
            stream: StreamHandle,
        ) -> CommResult<()> {
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: valid NCCL communicator and device buffer.
            let code = unsafe {
                nccl::ncclBroadcast(
                    ptr as usize as *const c_void,
                    ptr as usize as *mut c_void,
                    bytes,
                    nccl::ncclDataType_t::ncclUint8,
                    root as c_int,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            };
            nccl_ok("ncclBroadcast", code)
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: valid NCCL communicator and device buffer.
            let code = unsafe {
                nccl::ncclSend(
                    ptr as usize as *const c_void,
                    bytes,
                    nccl::ncclDataType_t::ncclUint8,
                    dst_rank as c_int,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            };
            nccl_ok("ncclSend", code)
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
            if self.comm != comm {
                return Err(CommError::UnknownChannel(comm));
            }
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: valid NCCL communicator and device buffer.
            let code = unsafe {
                nccl::ncclRecv(
                    ptr as usize as *mut c_void,
                    bytes,
                    nccl::ncclDataType_t::ncclUint8,
                    src_rank as c_int,
                    self.raw,
                    stream as usize as nccl::cudaStream_t,
                )
            };
            nccl_ok("ncclRecv", code)
        }

        fn host_sync_count(&self) -> u64 {
            self.host_syncs.load(Ordering::Relaxed)
        }

        fn reset_host_sync_count(&self) {
            self.host_syncs.store(0, Ordering::Relaxed);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::CommGroupKind;

        #[test]
        fn nccl_transport_world1_smoke_all_reduce_broadcast_and_zero_host_sync() {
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
            // SAFETY: test-owned 16-byte device buffer and non-blocking stream.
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

            nccl.reset_host_sync_count();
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
            assert_eq!(
                nccl.host_sync_count(),
                0,
                "NCCL collectives must perform zero host syncs"
            );

            // SAFETY: read back result after stream synchronize and free test resources.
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
        fn cuda_ipc_transport_world1_ptx_module_loads_and_reduces() {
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
            assert_eq!(ipc.host_sync_count(), 0);
            // Exercise PTX reduce kernel directly on 4 f32 + 4 bf16 values.
            let mut dev_ptr: *mut c_void = core::ptr::null_mut();
            let mut stream: rt::cudaStream_t = core::ptr::null_mut();
            let host_in = [1.0f32, 2.5, -3.0, 4.25];
            let mut host_out = [0.0f32; 4];
            // SAFETY: test-owned buffer and stream.
            unsafe {
                rt_ok("cudaMalloc", rt::cudaMalloc(&raw mut dev_ptr, 16)).unwrap();
                rt_ok(
                    "cudaMemcpy(H2D)",
                    rt::cudaMemcpy(
                        ipc.local_ptr,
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
            ipc.launch_reduce(
                Dtype::F32,
                ReduceOp::Sum,
                dev_ptr as usize as u64,
                0,
                4,
                stream as usize as u64,
            )
            .expect("launch pie_ipc_reduce_f32");
            // SAFETY: sync and readback.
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
    }
}
