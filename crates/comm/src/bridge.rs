//! Lazy-connecting host-bridged communicator table ([`HostBridge`]) shared by
//! GPU backends (`engine-cuda`, `engine-gpu`, `engine-metal`) for cross-process
//! remote/heterogeneous PP P2P and host-mediated collectives.

use std::collections::BTreeMap;
use std::net::SocketAddr;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use poem_ir::CommId;

use crate::handshake::CommHandshake;
use crate::host::{HostClient, TransportAddr};
use crate::{
    CollectiveBackend, CommAuth, CommChannelConfig, CommConfig, CommError, CommGroupKind,
    CommResult, CommTransportKind, ReduceOp,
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

/// Lazy-connecting registry of cross-process [`HostClient`]s keyed by [`CommId`].
pub struct HostBridge {
    channels: BTreeMap<CommId, CommChannelConfig>,
    auth_token: Option<String>,
    clients: Mutex<BTreeMap<CommId, Arc<HostClient>>>,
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
                    CommTransportKind::Tcp | CommTransportKind::Shm
                )
            })
            .map(|ch| (ch.id, ch.clone()))
            .collect();
        Self {
            channels,
            auth_token,
            clients: Mutex::new(BTreeMap::new()),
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
        let mut gathered = vec![0u8; buf.len() * world];
        self.all_gather_bytes(comm, buf, &mut gathered)?;
        let start = (root as usize) * buf.len();
        buf.copy_from_slice(&gathered[start..start + buf.len()]);
        Ok(())
    }

    fn connect_or_get(&self, comm: CommId) -> CommResult<(&CommChannelConfig, Arc<HostClient>)> {
        let ch = self
            .channels
            .get(&comm)
            .ok_or(CommError::UnknownChannel(comm))?;
        let mut guard = self.clients.lock().unwrap();
        if let Some(client) = guard.get(&comm) {
            return Ok((ch, Arc::clone(client)));
        }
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
        let client = Arc::new(HostClient::connect(&addr, hs)?);
        guard.insert(comm, Arc::clone(&client));
        Ok((ch, client))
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
        // Passive non-zero TP rank on a sending PP stage: rank 0 already fans out
        // the replicated boundary tensor to Stage s+1, so other ranks are no-ops.
        if matches!(ch.kind, CommGroupKind::PpEdge { .. }) && ch.peers.is_empty() {
            return Ok(());
        }
        let (ch, client) = self.connect_or_get(comm)?;
        if matches!(ch.kind, CommGroupKind::PpEdge { .. }) && ch.world_size > 2 {
            for dst_rank in 1..ch.world_size {
                client.send_bytes(comm, dst_rank, tag, data)?;
            }
            return Ok(());
        }
        client.send_bytes(comm, Self::peer_rank(ch, 1)?, tag, data)
    }

    pub fn recv_bytes(&self, comm: CommId, tag: u32) -> CommResult<Vec<u8>> {
        let (ch, client) = self.connect_or_get(comm)?;
        client.recv_bytes_vec(comm, Self::peer_rank(ch, 0)?, tag)
    }

    pub fn all_reduce_f32(&self, comm: CommId, op: ReduceOp, buf: &mut [f32]) -> CommResult<()> {
        self.connect_or_get(comm)?.1.all_reduce_f32(comm, op, buf)
    }

    pub fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        self.connect_or_get(comm)?
            .1
            .all_gather_bytes(comm, send, recv)
    }

    pub fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()> {
        self.connect_or_get(comm)?
            .1
            .reduce_scatter_f32(comm, op, send, recv)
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
                    }],
                },
                None,
            )
        };

        let mk_peer = |rank: u32, address: String| PeerEndpoint {
            rank,
            node_id: "local".into(),
            address,
            device_ordinal: None,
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
}
