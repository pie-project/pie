//! Lazy-connecting host-bridged communicator table ([`HostBridge`]) shared by
//! GPU backends (`backend-cuda`, `backend-gpu`, `backend-metal`) for cross-process
//! remote/heterogeneous PP P2P and host-mediated collectives.

use std::collections::BTreeMap;
use std::net::SocketAddr;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use poem_ir::CommId;

use crate::handshake::CommHandshake;
use crate::host::{HostClient, TransportAddr};
use crate::p2p::P2pMesh;
use crate::wait::PeerWait;
use crate::{
    CollectiveBackend, CommAuth, CommChannelConfig, CommConfig, CommError, CommGroupKind,
    CommResult, CommTopology, CommTransportKind, ReduceOp,
};

/// Parses a `PeerEndpoint::address` string into a [`TransportAddr`].
pub fn parse_transport_addr(
    transport: CommTransportKind,
    address: &str,
) -> CommResult<TransportAddr> {
    #[cfg(unix)]
    if let Some(rest) = address.strip_prefix("unix://") {
        let sock = rest.split_once('?').map_or(rest, |(s, _)| s);
        return Ok(TransportAddr::Uds(PathBuf::from(sock)));
    }
    if matches!(transport, CommTransportKind::Shm) {
        #[cfg(unix)]
        return Ok(TransportAddr::Uds(PathBuf::from(address)));
        #[cfg(not(unix))]
        return Err(CommError::Unsupported("UDS transport requires unix".into()));
    }
    let sock: SocketAddr = address
        .parse()
        .map_err(|e| CommError::InvalidConfig(format!("invalid tcp address `{address}`: {e}")))?;
    Ok(TransportAddr::Tcp(sock))
}

/// Formats a [`TransportAddr`] as a `PeerEndpoint::address` string.
#[must_use]
pub fn format_transport_addr(addr: &TransportAddr) -> String {
    match addr {
        TransportAddr::Tcp(sock) => sock.to_string(),
        #[cfg(unix)]
        TransportAddr::Uds(socket_path) => format!("unix://{}", socket_path.display()),
    }
}

enum BridgeChannel {
    Star(Arc<HostClient>),
    P2p(Arc<P2pMesh>),
}

/// Lazy-connecting registry of cross-process [`HostClient`] / [`P2pMesh`]
/// communicators keyed by [`CommId`].
pub struct HostBridge {
    channels: BTreeMap<CommId, CommChannelConfig>,
    auth_token: Option<String>,
    clients: Mutex<BTreeMap<CommId, BridgeChannel>>,
    aborted: Mutex<Option<String>>,
    /// Ends a connect still waiting for a peer, on this bridge's abort or the
    /// process's (`crate::abort_peer_waits`).
    wait: Arc<PeerWait>,
}

impl std::fmt::Debug for HostBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostBridge")
            .field("channels", &self.channels.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl HostBridge {
    #[must_use]
    pub fn new(config: &CommConfig, auth_token: Option<String>) -> Self {
        let channels = config
            .channels
            .iter()
            .filter(|ch| {
                matches!(
                    ch.transport,
                    CommTransportKind::Tcp | CommTransportKind::Shm | CommTransportKind::TbRdma
                )
            })
            .map(|ch| (ch.id, ch.clone()))
            .collect();
        Self {
            channels,
            auth_token,
            clients: Mutex::new(BTreeMap::new()),
            aborted: Mutex::new(None),
            wait: PeerWait::new(),
        }
    }

    /// [`Self::new`] with its direct peer-to-peer channels connected
    /// ([`Self::connect_p2p`]): what a rank builds when it is configured, so
    /// it reports ready with every edge up.
    pub fn open(config: &CommConfig, auth_token: Option<String>) -> CommResult<Self> {
        let bridge = Self::new(config, auth_token);
        bridge.connect_p2p()?;
        Ok(bridge)
    }

    /// Opens every direct peer-to-peer channel now (`FullMesh`, `Ring`,
    /// `BridgeBroadcast`), all at once so no two ranks wait on each other's
    /// channels in opposite orders. Called before the rank reports ready:
    /// ready then means every edge is connected, and no first connect is
    /// left for the first fire. A peer not up yet is waited for without a
    /// deadline; only [`Self::abort`] or the process's
    /// [`crate::abort_peer_waits`] ends the wait, as `Disconnected`.
    pub fn connect_p2p(&self) -> CommResult<()> {
        let comms: Vec<CommId> = self
            .channels
            .values()
            .filter(|ch| {
                matches!(
                    ch.topology,
                    CommTopology::FullMesh
                        | CommTopology::Ring { .. }
                        | CommTopology::BridgeBroadcast
                )
            })
            .map(|ch| ch.id)
            .collect();
        // The edge that failed first is the cause; the others' failures may
        // be only the abort it sent them.
        let first: Mutex<Option<CommError>> = Mutex::new(None);
        std::thread::scope(|s| {
            for &comm in &comms {
                let first = &first;
                s.spawn(move || {
                    if let Err(e) = self.connect_or_get(comm) {
                        let mut first = first.lock().unwrap();
                        if first.is_none() {
                            // One edge failing fails the rank: end its other waits.
                            self.wait
                                .abort(&format!("channel {comm:?} failed to connect: {e}"));
                            *first = Some(e);
                        }
                    }
                });
            }
        });
        first.into_inner().unwrap().map_or(Ok(()), Err)
    }

    /// Fails every communicator this rank holds, at once and on both ends:
    /// called when the rank faults out of a step, so peers mid-collective
    /// with it error out instead of waiting on a healthy link. Channels not
    /// yet connected refuse to connect afterwards. Idempotent.
    pub fn abort(&self, reason: &str) {
        {
            let mut aborted = self.aborted.lock().unwrap();
            if aborted.is_some() {
                return;
            }
            *aborted = Some(reason.to_string());
        }
        self.wait.abort(reason);
        for ch in self.clients.lock().unwrap().values() {
            match ch {
                BridgeChannel::P2p(mesh) => mesh.abort(reason),
                BridgeChannel::Star(client) => client.abort(),
            }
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
    #[must_use]
    pub fn channel(&self, comm: CommId) -> Option<&CommChannelConfig> {
        self.channels.get(&comm)
    }

    #[must_use]
    pub fn channel_of_kind(&self, kind: crate::CommGroupKind) -> Option<&CommChannelConfig> {
        self.channels.values().find(|c| c.kind == kind)
    }

    pub fn broadcast_bytes(&self, comm: CommId, root: u32, buf: &mut [u8]) -> CommResult<()> {
        let cfg = self
            .channels
            .get(&comm)
            .ok_or(CommError::UnknownChannel(comm))?;
        let world = cfg.world_size as usize;
        if world <= 1 || buf.is_empty() {
            return Ok(());
        }
        if root as usize >= world {
            return Err(CommError::RankOutOfRange {
                rank: root,
                world: cfg.world_size,
            });
        }
        match self.connect_or_get(comm)?.1 {
            BridgeChannel::P2p(mesh) => mesh.broadcast_bytes(comm, root, buf),
            BridgeChannel::Star(_) => {
                let mut gathered = vec![0u8; buf.len() * world];
                self.all_gather_bytes(comm, buf, &mut gathered)?;
                let start = (root as usize) * buf.len();
                buf.copy_from_slice(&gathered[start..start + buf.len()]);
                Ok(())
            }
        }
    }

    fn connect_or_get(&self, comm: CommId) -> CommResult<(&CommChannelConfig, BridgeChannel)> {
        let ch = self
            .channels
            .get(&comm)
            .ok_or(CommError::UnknownChannel(comm))?;
        if let Some(reason) = self.aborted.lock().unwrap().as_ref() {
            return Err(CommError::Disconnected(format!(
                "host bridge aborted: {reason}"
            )));
        }
        {
            let guard = self.clients.lock().unwrap();
            if let Some(existing) = guard.get(&comm) {
                return Ok((
                    ch,
                    match existing {
                        BridgeChannel::Star(c) => BridgeChannel::Star(Arc::clone(c)),
                        BridgeChannel::P2p(m) => BridgeChannel::P2p(Arc::clone(m)),
                    },
                ));
            }
        }
        let connected = match &ch.topology {
            CommTopology::Star => {
                let peer = ch.peers.first().ok_or_else(|| {
                    CommError::InvalidConfig(format!(
                        "host-bridged channel {comm:?} has no coordinator peer endpoint"
                    ))
                })?;
                let addr = parse_transport_addr(ch.transport, &peer.address)?;
                let mut hs = CommHandshake::new(ch.id, ch.local_rank, ch.world_size);
                if let CommAuth::SharedSecret { token_id } = &ch.auth {
                    let secret = self.auth_token.as_deref().ok_or_else(|| {
                        CommError::Auth(format!(
                            "channel {comm:?} requires shared secret `{token_id}`"
                        ))
                    })?;
                    hs.credential = Some(secret.to_string());
                }
                BridgeChannel::Star(Arc::new(HostClient::connect(&addr, hs)?))
            }
            CommTopology::FullMesh | CommTopology::Ring { .. } | CommTopology::BridgeBroadcast => {
                let mesh = P2pMesh::connect_waiting(ch, self.auth_token.as_deref(), &self.wait)?;
                BridgeChannel::P2p(Arc::new(mesh))
            }
        };
        let mut guard = self.clients.lock().unwrap();
        // An abort that landed while this connect was finishing reaches it too.
        if let Some(reason) = self.aborted.lock().unwrap().as_ref() {
            match &connected {
                BridgeChannel::P2p(mesh) => mesh.abort(reason),
                BridgeChannel::Star(client) => client.abort(),
            }
            return Err(CommError::Disconnected(format!(
                "host bridge aborted: {reason}"
            )));
        }
        let entry = guard.entry(comm).or_insert_with(|| match &connected {
            BridgeChannel::Star(c) => BridgeChannel::Star(Arc::clone(c)),
            BridgeChannel::P2p(m) => BridgeChannel::P2p(Arc::clone(m)),
        });
        Ok((
            ch,
            match entry {
                BridgeChannel::Star(c) => BridgeChannel::Star(Arc::clone(c)),
                BridgeChannel::P2p(m) => BridgeChannel::P2p(Arc::clone(m)),
            },
        ))
    }

    fn peer_rank(ch: &CommChannelConfig, pp_default: u32) -> CommResult<u32> {
        match ch.kind {
            CommGroupKind::PpEdge { .. } => Ok(pp_default),
            _ => ch
                .peers
                .first()
                .map(|p| p.rank)
                .ok_or_else(|| CommError::InvalidConfig(format!("no peer rank on {:?}", ch.id))),
        }
    }

    pub fn send_bytes(&self, comm: CommId, tag: u32, data: &[u8]) -> CommResult<()> {
        let ch = self
            .channels
            .get(&comm)
            .ok_or(CommError::UnknownChannel(comm))?;
        // Passive non-zero TP rank on a sending PP stage: rank 0 already sends
        // the replicated boundary tensor to Stage s+1, so other ranks are no-ops.
        if matches!(ch.kind, CommGroupKind::PpEdge { .. }) && ch.peers.is_empty() {
            return Ok(());
        }
        let (ch, chan) = self.connect_or_get(comm)?;
        match chan {
            BridgeChannel::Star(client) => {
                if matches!(ch.kind, CommGroupKind::PpEdge { .. }) && ch.world_size > 2 {
                    for dst_rank in 1..ch.world_size {
                        client.send_bytes(comm, dst_rank, tag, data)?;
                    }
                    return Ok(());
                }
                client.send_bytes(comm, Self::peer_rank(ch, 1)?, tag, data)
            }
            BridgeChannel::P2p(mesh) => {
                if matches!(ch.kind, CommGroupKind::PpEdge { .. })
                    && ch.topology != CommTopology::BridgeBroadcast
                    && ch.world_size > 2
                {
                    for dst_rank in 1..ch.world_size {
                        mesh.send_bytes(comm, dst_rank, tag, data)?;
                    }
                    return Ok(());
                }
                mesh.send_bytes(comm, Self::peer_rank(ch, 1)?, tag, data)
            }
        }
    }

    pub fn recv_bytes(&self, comm: CommId, tag: u32) -> CommResult<Vec<u8>> {
        let ch = self
            .channels
            .get(&comm)
            .ok_or(CommError::UnknownChannel(comm))?;
        // BridgeBroadcast on receiving Stage s+1:
        // - rank 0 (`!peers.is_empty()`) receives 1x over the PP bridge and broadcasts
        //   locally across Stage s+1's `COMM_TP` group.
        // - rank t > 0 (`peers.is_empty()`) receives from Stage s+1's local `COMM_TP`
        //   broadcast without touching the cross-island bridge link.
        if matches!(ch.kind, CommGroupKind::PpEdge { .. })
            && ch.topology == CommTopology::BridgeBroadcast
        {
            if ch.peers.is_empty() {
                let mut len_buf = [0u8; 8];
                self.broadcast_bytes(CommId::DEFAULT_TP, 0, &mut len_buf)?;
                let len = u64::from_le_bytes(len_buf) as usize;
                let mut payload = vec![0u8; len];
                if len > 0 {
                    self.broadcast_bytes(CommId::DEFAULT_TP, 0, &mut payload)?;
                }
                return Ok(payload);
            }
            let (ch, chan) = self.connect_or_get(comm)?;
            let src = Self::peer_rank(ch, 0)?;
            let mut payload = match chan {
                BridgeChannel::Star(client) => client.recv_bytes_vec(comm, src, tag)?,
                BridgeChannel::P2p(mesh) => mesh.recv_bytes_vec(comm, src, tag)?,
            };
            if self.has_channel(CommId::DEFAULT_TP) {
                let mut len_buf = (payload.len() as u64).to_le_bytes();
                self.broadcast_bytes(CommId::DEFAULT_TP, 0, &mut len_buf)?;
                if !payload.is_empty() {
                    self.broadcast_bytes(CommId::DEFAULT_TP, 0, &mut payload)?;
                }
            }
            return Ok(payload);
        }

        let (ch, chan) = self.connect_or_get(comm)?;
        let src = Self::peer_rank(ch, 0)?;
        match chan {
            BridgeChannel::Star(client) => client.recv_bytes_vec(comm, src, tag),
            BridgeChannel::P2p(mesh) => mesh.recv_bytes_vec(comm, src, tag),
        }
    }

    pub fn all_reduce_f32(&self, comm: CommId, op: ReduceOp, buf: &mut [f32]) -> CommResult<()> {
        match self.connect_or_get(comm)?.1 {
            BridgeChannel::Star(client) => client.all_reduce_f32(comm, op, buf),
            BridgeChannel::P2p(mesh) => mesh.all_reduce_f32(comm, op, buf),
        }
    }

    /// [`HostBridge::all_reduce_f32`] over values every one of which is exact
    /// in `wire`, sent as `wire` where the exchange carries them as they are
    /// ([`crate::p2p::P2pMesh::all_reduce_exact`]); the sum is the same.
    pub fn all_reduce_exact(
        &self,
        comm: CommId,
        op: ReduceOp,
        buf: &mut [f32],
        wire: poem_ir::Dtype,
    ) -> CommResult<()> {
        match self.connect_or_get(comm)?.1 {
            BridgeChannel::Star(client) => client.all_reduce_f32(comm, op, buf),
            BridgeChannel::P2p(mesh) => mesh.all_reduce_exact(comm, op, buf, wire),
        }
    }

    pub fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        match self.connect_or_get(comm)?.1 {
            BridgeChannel::Star(client) => client.all_gather_bytes(comm, send, recv),
            BridgeChannel::P2p(mesh) => mesh.all_gather_bytes(comm, send, recv),
        }
    }

    pub fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()> {
        match self.connect_or_get(comm)?.1 {
            BridgeChannel::Star(client) => client.reduce_scatter_f32(comm, op, send, recv),
            BridgeChannel::P2p(mesh) => mesh.reduce_scatter_f32(comm, op, send, recv),
        }
    }
}

/// Converts raw little-endian tensor bytes (`F32` or `Bf16`) to `Vec<f32>`.
pub fn decode_bytes_to_f32(dtype: poem_ir::Dtype, bytes: &[u8]) -> CommResult<Vec<f32>> {
    match dtype {
        poem_ir::Dtype::F32 if bytes.len().is_multiple_of(4) => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        poem_ir::Dtype::Bf16 if bytes.len().is_multiple_of(2) => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect()),
        poem_ir::Dtype::F32 | poem_ir::Dtype::Bf16 => Err(CommError::Transport(format!(
            "{dtype:?} byte length {} misaligned",
            bytes.len()
        ))),
        other => Err(CommError::Unsupported(format!(
            "host-bridged all_reduce unsupported dtype {other:?}"
        ))),
    }
}

/// Encodes `vals` (`f32`) back into raw little-endian tensor bytes (`F32` or `Bf16` with RNE).
pub fn encode_f32_to_bytes(dtype: poem_ir::Dtype, vals: &[f32], out: &mut [u8]) -> CommResult<()> {
    let elem = match dtype {
        poem_ir::Dtype::F32 => 4,
        poem_ir::Dtype::Bf16 => 2,
        other => {
            return Err(CommError::Unsupported(format!(
                "host-bridged all_reduce unsupported dtype {other:?}"
            )));
        }
    };
    if out.len() != vals.len() * elem {
        return Err(CommError::SizeMismatch {
            expected: (vals.len() * elem) as u64,
            actual: out.len() as u64,
        });
    }
    match dtype {
        poem_ir::Dtype::F32 => {
            for (dst, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(vals) {
                *dst = v.to_le_bytes();
            }
        }
        poem_ir::Dtype::Bf16 => {
            for (dst, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(vals) {
                let bits = v.to_bits();
                let bf16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
                };
                *dst = bf16.to_le_bytes();
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddr};

    use super::*;
    use crate::{HandshakePolicy, HostCoordinator, PeerEndpoint};

    #[test]
    fn pp_edge_fanout_and_passive_sender_work_for_hetero_tp() {
        let comm = CommId(100);
        // 1 -> 2 fan-out: Stage 0 rank 0 sends to Stage 1 ranks 0 & 1 (local_ranks 1, 2).
        let coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            HandshakePolicy::open_loopback(comm, 3),
            None,
        )
        .expect("bind pp fan-out coord");
        let addr = format_transport_addr(coord.addr());

        let mk_bridge = |local_rank: u32, world_size: u32, peers: Vec<PeerEndpoint>| {
            HostBridge::new(
                &CommConfig {
                    channels: vec![CommChannelConfig {
                        id: comm,
                        kind: CommGroupKind::PpEdge {
                            src_stage: 0,
                            dst_stage: 1,
                        },
                        transport: CommTransportKind::Tcp,
                        world_size,
                        local_rank,
                        peers,
                        auth: CommAuth::None,
                        topology: CommTopology::Star,
                        listen_addr: None,
                    }],
                    overlay_root: None,
                },
                None,
            )
        };

        let mk_peer = |rank: u32, address: String| PeerEndpoint {
            rank,
            node_id: "local".into(),
            address,
            device_ordinal: None,
            trunks: Vec::new(),
        };
        let sender = mk_bridge(
            0,
            3,
            vec![mk_peer(1, addr.clone()), mk_peer(2, addr.clone())],
        );
        // Passive non-zero TP rank on Stage 0 has no peers and must no-op cleanly.
        let passive_sender = mk_bridge(0, 0, Vec::new());
        let recv0 = mk_bridge(1, 3, vec![mk_peer(0, addr.clone())]);
        let recv1 = mk_bridge(2, 3, vec![mk_peer(0, addr)]);

        let payload = b"hetero-tp-pp-residual-payload";
        passive_sender
            .send_bytes(comm, 7, payload)
            .expect("passive sender must no-op without connecting");

        let t_send = std::thread::spawn(move || (sender.send_bytes(comm, 7, payload), sender));
        let t_r0 = std::thread::spawn(move || (recv0.recv_bytes(comm, 7), recv0));
        let t_r1 = std::thread::spawn(move || (recv1.recv_bytes(comm, 7), recv1));

        let (s_res, _sender) = t_send.join().unwrap();
        let (r0_res, _recv0) = t_r0.join().unwrap();
        let (r1_res, _recv1) = t_r1.join().unwrap();
        s_res.expect("fan-out send");
        assert_eq!(r0_res.expect("recv0"), payload);
        assert_eq!(r1_res.expect("recv1"), payload);
    }

    #[test]
    fn bridge_broadcast_3x3_triangle_crosses_bridge_once_with_no_star_hub() {
        use std::net::TcpListener;

        let free = || {
            TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
                .unwrap()
                .local_addr()
                .unwrap()
                .to_string()
        };
        let pp_comm = CommId(100);
        let tp_comm = CommId::DEFAULT_TP;

        // Stage 0 (M1) -> Stage 1 (M4) single multi-trunk bridge (2 trunks),
        // then Stage 1 (M4, M5, M6) broadcasts locally over a 3-node FullMesh COMM_TP.
        let bridge_m4_addr = free();
        let s1_tp_addrs = [free(), free(), free()];

        let mk_peer = |rank: u32, address: String, trunks: Vec<crate::LinkEndpoint>| PeerEndpoint {
            rank,
            node_id: format!("m{rank}"),
            address,
            device_ordinal: None,
            trunks,
        };

        let s0_r0 = HostBridge::new(
            &CommConfig {
                channels: vec![CommChannelConfig {
                    id: pp_comm,
                    kind: CommGroupKind::PpEdge {
                        src_stage: 0,
                        dst_stage: 1,
                    },
                    transport: CommTransportKind::Tcp,
                    world_size: 2,
                    local_rank: 0,
                    peers: vec![mk_peer(
                        1,
                        bridge_m4_addr.clone(),
                        vec![
                            crate::LinkEndpoint::tcp(bridge_m4_addr.clone()),
                            crate::LinkEndpoint::tcp(bridge_m4_addr.clone()),
                        ],
                    )],
                    auth: CommAuth::None,
                    topology: CommTopology::BridgeBroadcast,
                    listen_addr: None,
                }],
                overlay_root: None,
            },
            None,
        );

        let s1_bridges: Vec<HostBridge> = (0..3u32)
            .map(|r| {
                let tp_peers = (0..3u32)
                    .filter(|&p| p != r)
                    .map(|p| mk_peer(p, s1_tp_addrs[p as usize].clone(), Vec::new()))
                    .collect();
                let pp_channel = if r == 0 {
                    CommChannelConfig {
                        id: pp_comm,
                        kind: CommGroupKind::PpEdge {
                            src_stage: 0,
                            dst_stage: 1,
                        },
                        transport: CommTransportKind::Tcp,
                        world_size: 2,
                        local_rank: 1,
                        peers: vec![mk_peer(
                            0,
                            "0.0.0.0:0".into(),
                            vec![
                                crate::LinkEndpoint::tcp("0.0.0.0:0"),
                                crate::LinkEndpoint::tcp("0.0.0.0:0"),
                            ],
                        )],
                        auth: CommAuth::None,
                        topology: CommTopology::BridgeBroadcast,
                        listen_addr: Some(bridge_m4_addr.clone()),
                    }
                } else {
                    // Non-zero Stage 1 ranks have empty PP peers: they receive purely
                    // via Stage 1's local COMM_TP broadcast!
                    CommChannelConfig {
                        id: pp_comm,
                        kind: CommGroupKind::PpEdge {
                            src_stage: 0,
                            dst_stage: 1,
                        },
                        transport: CommTransportKind::Tcp,
                        world_size: 2,
                        local_rank: 1,
                        peers: Vec::new(),
                        auth: CommAuth::None,
                        topology: CommTopology::BridgeBroadcast,
                        listen_addr: None,
                    }
                };
                HostBridge::new(
                    &CommConfig {
                        channels: vec![
                            CommChannelConfig {
                                id: tp_comm,
                                kind: CommGroupKind::Tp,
                                transport: CommTransportKind::Tcp,
                                world_size: 3,
                                local_rank: r,
                                peers: tp_peers,
                                auth: CommAuth::None,
                                topology: CommTopology::FullMesh,
                                listen_addr: Some(s1_tp_addrs[r as usize].clone()),
                            },
                            pp_channel,
                        ],
                        overlay_root: None,
                    },
                    None,
                )
            })
            .collect();

        // Large > 64 KiB payload to exercise 2-trunk bridge striping + local triangle broadcast.
        let payload: Vec<u8> = (0..(96 * 1024 + 13))
            .map(|i| ((i * 19) % 251) as u8)
            .collect();
        let received: Vec<Vec<u8>> = std::thread::scope(|s| {
            let send_h = s.spawn(|| s0_r0.send_bytes(pp_comm, 42, &payload).unwrap());
            let recv_hs: Vec<_> = s1_bridges
                .iter()
                .map(|b| s.spawn(move || b.recv_bytes(pp_comm, 42).unwrap()))
                .collect();
            send_h.join().unwrap();
            recv_hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (r, got) in received.iter().enumerate() {
            assert_eq!(got, &payload, "Stage 1 rank {r} bridge-broadcast mismatch");
        }
    }
}
