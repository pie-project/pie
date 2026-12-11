//! `crates/comm`: Collective, P2P, host-collective, stage-scoped EP rendezvous,
//! GPU-to-GPU (`CudaIpc` / `Nccl`, gated behind the optional `cuda` feature),
//! and MoE rebalance contracts (Rev 7 §2.3, §3.4).
//!
//! Strictly acyclic leaf crate: `wasm32-unknown-unknown`-clean by default.

#[cfg(not(target_arch = "wasm32"))]
pub mod bridge;
#[cfg(all(unix, not(target_arch = "wasm32")))]
pub mod fd_ipc;
pub mod gpu;
pub mod handshake;
#[cfg(not(target_arch = "wasm32"))]
pub mod host;
#[cfg(all(unix, not(target_arch = "wasm32")))]
pub mod metal_tp;
#[cfg(not(target_arch = "wasm32"))]
pub mod p2p;
pub mod rebalance;
pub mod rendezvous;
#[cfg(not(target_arch = "wasm32"))]
pub mod tb_rdma;
#[cfg(not(target_arch = "wasm32"))]
pub mod wait;
// (a headless peer shard's abort timer: a thread and a clock the tab has not)
#[cfg(not(target_arch = "wasm32"))]
pub mod watchdog;

use std::collections::HashSet;

use poem_ir::CommId;
use serde::{Deserialize, Serialize};

#[cfg(not(target_arch = "wasm32"))]
pub use bridge::{
    HostBridge, decode_bytes_to_f32, encode_f32_to_bytes, format_transport_addr,
    parse_transport_addr,
};
pub use gpu::GpuComm;
pub use handshake::{COMM_PROTOCOL_VERSION, CommHandshake, HandshakePolicy, verify_handshake};
#[cfg(not(target_arch = "wasm32"))]
pub use host::{HostClient, HostCoordinator, TransportAddr};
#[cfg(not(target_arch = "wasm32"))]
pub use p2p::{LinkTransport, P2pMesh};
pub use rebalance::{
    ExpertExchanger, ExpertMove, ExpertPlane, GpuExpertExchanger, RebalancePlan, SPARE_SLOT,
};
pub use rendezvous::{EpRendezvousClient, EpRendezvousConfig, RendezvousDecision, StageRendezvous};
#[cfg(not(target_arch = "wasm32"))]
pub use tb_rdma::{
    DeviceBudgetRegistry, ExternalStaging, TbRdmaChannel, TbRdmaOptions, TbRdmaTrunkLink,
};
#[cfg(not(target_arch = "wasm32"))]
pub use wait::{PeerWait, abort_peer_waits};
#[cfg(not(target_arch = "wasm32"))]
pub use watchdog::{AbortWatchdog, hard_exit};

/// Errors returned by collective, P2P, rendezvous, and rebalance operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum CommError {
    #[error("unknown communicator {0:?}")]
    UnknownChannel(CommId),
    #[error("rank {rank} is out of range for world size {world}")]
    RankOutOfRange { rank: u32, world: u32 },
    #[error("buffer size mismatch: expected {expected} bytes, got {actual}")]
    SizeMismatch { expected: u64, actual: u64 },
    #[error("invalid communicator configuration: {0}")]
    InvalidConfig(String),
    #[error("transport error: {0}")]
    Transport(String),
    #[error("authentication error: {0}")]
    Auth(String),
    #[error("peer disconnected: {0}")]
    Disconnected(String),
    #[error("communicator timed out: {0}")]
    Timeout(String),
    #[error("unsupported collective operation: {0}")]
    Unsupported(String),
}

pub type CommResult<T> = std::result::Result<T, CommError>;

/// Role of a logical communicator channel in the 4D parallelism mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommGroupKind {
    /// Intra-stage tensor-parallel collective group (`TP`).
    Tp,
    /// Point-to-point pipeline edge (`Stage src_stage -> Stage dst_stage`).
    PpEdge { src_stage: u32, dst_stage: u32 },
    /// Stage-scoped expert-parallel group (`EP` across DP-Attention ranks).
    Ep { stage: u32 },
    /// Device-resident `Stage P-1 -> Stage 0` control/token feedback channel
    /// backing `ControlPlan::Overlay`.
    OverlayFeedback,
    /// Host-side lightweight coordination channel (EP rendezvous, rebalance, quorum).
    HostCollective,
}

/// Transport backing a communicator channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommTransportKind {
    /// Deterministic in-process channel (used by `backend-cpu` and loopback tests).
    InProcess,
    /// NVIDIA NCCL / NVLink / InfiniBand.
    Nccl,
    /// Same-node CUDA IPC (`cudaIpcGetMemHandle`/`OpenMemHandle` + hardware stream memops)
    /// for zero-host-sync GPU-to-GPU collectives/P2P across OS processes (including 1-GPU).
    CudaIpc,
    /// AMD RCCL.
    Rccl,
    /// Same-node AMD HIP IPC (`hipIpcGetMemHandle`/`OpenMemHandle` + hardware stream memops)
    /// for zero-host-sync GPU-to-GPU collectives/P2P across OS processes.
    HipIpc,
    /// Same-node Vulkan external-memory/semaphore FD IPC (`VK_KHR_external_memory_fd` +
    /// `VK_KHR_external_semaphore_fd` over UDS `SCM_RIGHTS`) for D2D collectives/P2P.
    VkIpc,
    /// Same-node Apple Silicon Metal collective: one POSIX shared-memory slab
    /// every rank's GPU maps, ordered by `MTLSharedEvent`s
    /// (`backend_metal::tp`), bootstrapped by [`metal_tp::bootstrap`] over the
    /// channel's UDS coordinator.
    MetalShm,
    /// NIXL RDMA / GPUDirect P2P transfer.
    Nixl,
    /// macOS Thunderbolt 5 RDMA over UC verbs (`/usr/lib/librdma.dylib`,
    /// LID-only per-link L2 segments, `RDMA_WRITE_WITH_IMM` + TCP OOB bootstrap).
    TbRdma,
    /// TCP / QUIC socket fallback for cross-node or heterogeneous PP edges.
    Tcp,
    /// Local POSIX shared memory / IPC ring.
    Shm,
}

/// Collective / P2P link topology for a logical communicator channel.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommTopology {
    /// Legacy single-hub [`HostCoordinator`] star relay (default for backwards compat).
    #[default]
    Star,
    /// Direct 1-hop peer-to-peer mesh where every rank connects to every other rank
    /// (lowest latency for 2–4 node clusters, e.g. 3-Mac triangle or 4-Mac full mesh).
    FullMesh,
    /// Bandwidth-optimal ring where each rank connects only to its immediate
    /// predecessor and successor (2 ports/host, scales to 5+ nodes without cross-ring routing).
    Ring {
        /// Optional explicit rank ring order (defaults to `0..world_size` when empty).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        order: Vec<u32>,
    },
    /// Pipeline bridge: Stage `s` rank 0 sends once over a direct P2P edge to
    /// Stage `s+1` rank 0, which broadcasts locally inside Stage `s+1`'s `COMM_TP` group.
    BridgeBroadcast,
}

const fn default_link_weight() -> u16 {
    1
}

/// One physical network or RDMA link between two ranks (multiple entries on a
/// [`PeerEndpoint`] form a multi-trunk bundle for striped transfers).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LinkEndpoint {
    /// Target TCP socket address (`ip:port`) on this link's L2 segment
    /// (also carries out-of-band QP/LID/rkey bootstrap and recovery for `TbRdma`).
    pub address: String,
    /// Optional local bind IP to pin traffic onto a specific physical interface/cable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_bind: Option<String>,
    /// Optional local RDMA verbs device name (e.g. `"rdma_en1"` paired with `en1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdma_device: Option<String>,
    /// Relative striping weight for asymmetric multi-trunk bundles (`>= 1`).
    #[serde(default = "default_link_weight")]
    pub weight: u16,
}

impl LinkEndpoint {
    #[must_use]
    pub fn tcp(address: impl Into<String>) -> Self {
        Self {
            address: address.into(),
            local_bind: None,
            rdma_device: None,
            weight: 1,
        }
    }
}

/// Out-of-band bootstrap descriptor for one macOS TB5 RDMA UC-QP peer link
/// (`rdma_enX` -> single peer on its L2 segment, LID-only addressing).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TbRdmaPeerEntry {
    pub peer_rank: u32,
    pub local_rdma_dev: String,
    pub remote_lid: u16,
    pub remote_qpn: u32,
    pub remote_psn: u32,
}

/// Optional authentication parameters for cross-node communicators.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommAuth {
    #[default]
    None,
    /// Pre-shared cluster secret identifier (secret material never rides wire JSON).
    SharedSecret { token_id: String },
    /// Mutual TLS peer certificate fingerprint.
    Mtls { cert_fingerprint: String },
}

/// Addressable peer endpoint participating in a communicator channel.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PeerEndpoint {
    pub rank: u32,
    pub node_id: String,
    pub address: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_ordinal: Option<u32>,
    /// Optional multi-trunk physical links to this peer. When empty, `address`
    /// is used as a single trunk.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trunks: Vec<LinkEndpoint>,
}

impl PeerEndpoint {
    /// Returns the effective list of physical trunks for dialing this peer.
    #[must_use]
    pub fn effective_trunks(&self) -> Vec<LinkEndpoint> {
        if self.trunks.is_empty() {
            vec![LinkEndpoint::tcp(self.address.clone())]
        } else {
            self.trunks.clone()
        }
    }
}

/// Configuration for one logical communicator identified by [`CommId`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommChannelConfig {
    pub id: CommId,
    pub kind: CommGroupKind,
    pub transport: CommTransportKind,
    pub world_size: u32,
    pub local_rank: u32,
    #[serde(default)]
    pub peers: Vec<PeerEndpoint>,
    #[serde(default)]
    pub auth: CommAuth,
    /// Link topology (`Star` default for backwards compatibility; `FullMesh`,
    /// `Ring`, or `BridgeBroadcast` for direct peer-to-peer / multi-trunk fabrics).
    #[serde(default)]
    pub topology: CommTopology,
    /// Local bind address (`ip:port`, e.g. `0.0.0.0:19100`) for accepting
    /// direct peer connections under non-`Star` topologies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listen_addr: Option<String>,
}

impl CommChannelConfig {
    /// Validates basic structural invariants (`world_size > 0`, `local_rank < world_size`,
    /// unique peer ranks within `0..world_size`, valid ring order and trunk weights).
    pub fn validate(&self) -> CommResult<()> {
        if self.world_size == 0 {
            return Err(CommError::InvalidConfig(format!(
                "channel {:?} has world_size == 0",
                self.id
            )));
        }
        if self.local_rank >= self.world_size {
            return Err(CommError::RankOutOfRange {
                rank: self.local_rank,
                world: self.world_size,
            });
        }
        let mut seen_ranks = HashSet::new();
        for peer in &self.peers {
            if peer.rank >= self.world_size {
                return Err(CommError::RankOutOfRange {
                    rank: peer.rank,
                    world: self.world_size,
                });
            }
            if !seen_ranks.insert(peer.rank) {
                return Err(CommError::InvalidConfig(format!(
                    "channel {:?} lists duplicate peer rank {}",
                    self.id, peer.rank
                )));
            }
            for trunk in &peer.trunks {
                if trunk.weight == 0 {
                    return Err(CommError::InvalidConfig(format!(
                        "channel {:?} peer {} has zero-weight trunk `{}`",
                        self.id, peer.rank, trunk.address
                    )));
                }
            }
        }
        if let CommTopology::Ring { order } = &self.topology
            && !order.is_empty()
        {
            if order.len() != self.world_size as usize {
                return Err(CommError::InvalidConfig(format!(
                    "channel {:?} ring order length {} != world_size {}",
                    self.id,
                    order.len(),
                    self.world_size
                )));
            }
            let mut ring_seen = HashSet::new();
            for &r in order {
                if r >= self.world_size || !ring_seen.insert(r) {
                    return Err(CommError::InvalidConfig(format!(
                        "channel {:?} ring order contains invalid or duplicate rank {r}",
                        self.id
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Full communicator table delivered to a shard during `Open(ShardLoadPlan)`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommConfig {
    #[serde(default)]
    pub channels: Vec<CommChannelConfig>,
    /// Optional explicit root rank for the [`CommGroupKind::OverlayFeedback`]
    /// channel (required for non-uniform per-stage `TP x PP` where the Eta
    /// owner's global rank differs from `pp_size.saturating_sub(1) * tp_size`).
    #[serde(default)]
    pub overlay_root: Option<u32>,
}

impl CommConfig {
    /// Looks up a channel configuration by its [`CommId`].
    #[must_use]
    pub fn channel(&self, id: CommId) -> Option<&CommChannelConfig> {
        self.channels.iter().find(|c| c.id == id)
    }

    /// Validates that every channel has a unique [`CommId`] and satisfies
    /// [`CommChannelConfig::validate`].
    pub fn validate(&self) -> CommResult<()> {
        let mut ids = HashSet::new();
        for ch in &self.channels {
            if !ids.insert(ch.id) {
                return Err(CommError::InvalidConfig(format!(
                    "duplicate CommId {:?}",
                    ch.id
                )));
            }
            ch.validate()?;
        }
        Ok(())
    }
}

/// Elementwise reduction operator for collective `AllReduce` / `ReduceScatter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
}

/// Device/shard-side collective and point-to-point backend contract keyed by [`CommId`].
///
/// Implementations wrap in-process channels (`backend-cpu`), NCCL/RCCL
/// (`backend-cuda`), NIXL RDMA, or TCP/SHM links for cross-node/heterogeneous PP.
pub trait CollectiveBackend: Send + Sync {
    /// Returns the local rank within `comm`.
    fn rank(&self, comm: CommId) -> CommResult<u32>;

    /// Returns the world size of `comm`.
    fn world_size(&self, comm: CommId) -> CommResult<u32>;

    /// In-place `AllReduce` over a serialized/host-staged slice (used by CPU /
    /// host-mediated transports; GPU backends also bind device buffers internally).
    fn all_reduce_f32(&self, comm: CommId, op: ReduceOp, buf: &mut [f32]) -> CommResult<()>;

    /// `AllGather` of fixed-size per-rank byte payloads into `out` (`world * send.len()`).
    fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()>;

    /// `ReduceScatter` over `f32` slices (`send.len() == world * recv.len()`).
    fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()>;

    /// Point-to-point `Send` of `payload` to `dst_rank` on `comm` with matching `tag`.
    fn send_bytes(&self, comm: CommId, dst_rank: u32, tag: u32, payload: &[u8]) -> CommResult<()>;

    /// Point-to-point `Recv` into `dst` from `src_rank` on `comm` with matching `tag`.
    fn recv_bytes(&self, comm: CommId, src_rank: u32, tag: u32, dst: &mut [u8]) -> CommResult<()>;

    /// Synchronizes all participants on `comm`.
    fn barrier(&self, comm: CommId) -> CommResult<()>;
}

/// Lightweight host-side collective contract for control-plane coordination
/// (stage-scoped EP rendezvous, bucket agreement, MoE load snapshots).
pub trait HostCollective: Send + Sync {
    fn all_reduce_u64(&self, comm: CommId, op: ReduceOp, value: u64) -> CommResult<u64>;
    fn all_gather_u64(&self, comm: CommId, value: u64) -> CommResult<Vec<u64>>;
    fn barrier(&self, comm: CommId) -> CommResult<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comm_config_validates_and_roundtrips() {
        let cfg = CommConfig {
            channels: vec![
                CommChannelConfig {
                    id: CommId::DEFAULT_TP,
                    kind: CommGroupKind::Tp,
                    transport: CommTransportKind::Nccl,
                    world_size: 2,
                    local_rank: 0,
                    peers: vec![
                        PeerEndpoint {
                            rank: 0,
                            node_id: "node-a".into(),
                            address: "10.0.0.1:5000".into(),
                            device_ordinal: Some(0),
                            trunks: Vec::new(),
                        },
                        PeerEndpoint {
                            rank: 1,
                            node_id: "node-a".into(),
                            address: "10.0.0.1:5001".into(),
                            device_ordinal: Some(1),
                            trunks: Vec::new(),
                        },
                    ],
                    auth: CommAuth::SharedSecret {
                        token_id: "cluster-k1".into(),
                    },
                    topology: crate::CommTopology::Star,
                    listen_addr: None,
                },
                CommChannelConfig {
                    id: CommId(1),
                    kind: CommGroupKind::PpEdge {
                        src_stage: 0,
                        dst_stage: 1,
                    },
                    transport: CommTransportKind::Tcp,
                    world_size: 2,
                    local_rank: 0,
                    peers: Vec::new(),
                    auth: CommAuth::None,
                    topology: crate::CommTopology::Star,
                    listen_addr: None,
                },
            ],
            overlay_root: None,
        };
        cfg.validate().expect("valid comm config");
        assert!(cfg.channel(CommId(1)).is_some());
        assert!(cfg.channel(CommId(99)).is_none());

        let json = serde_json::to_string(&cfg).unwrap();
        let back: CommConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
    }

    #[test]
    fn comm_config_rejects_duplicate_ids_and_bad_ranks() {
        let bad_rank = CommConfig {
            channels: vec![CommChannelConfig {
                id: CommId(0),
                kind: CommGroupKind::Tp,
                transport: CommTransportKind::InProcess,
                world_size: 2,
                local_rank: 2,
                peers: Vec::new(),
                auth: CommAuth::None,
                topology: crate::CommTopology::Star,
                listen_addr: None,
            }],
            overlay_root: None,
        };
        assert!(matches!(
            bad_rank.validate(),
            Err(CommError::RankOutOfRange { rank: 2, world: 2 })
        ));

        let dup_id = CommConfig {
            channels: vec![
                CommChannelConfig {
                    id: CommId(5),
                    kind: CommGroupKind::Tp,
                    transport: CommTransportKind::InProcess,
                    world_size: 1,
                    local_rank: 0,
                    peers: Vec::new(),
                    auth: CommAuth::None,
                    topology: crate::CommTopology::Star,
                    listen_addr: None,
                },
                CommChannelConfig {
                    id: CommId(5),
                    kind: CommGroupKind::OverlayFeedback,
                    transport: CommTransportKind::InProcess,
                    world_size: 1,
                    local_rank: 0,
                    peers: Vec::new(),
                    auth: CommAuth::None,
                    topology: crate::CommTopology::Star,
                    listen_addr: None,
                },
            ],
            overlay_root: None,
        };
        assert!(matches!(
            dup_id.validate(),
            Err(CommError::InvalidConfig(_))
        ));
    }
}
