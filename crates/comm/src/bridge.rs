//! Lazy-connecting host-bridged communicator table ([`HostBridge`]) shared by
//! GPU backends (`engine-cuda`, `engine-gpu`) for cross-process TCP PP P2P and
//! UDS+SHM multi-process TP collectives.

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
///
/// Supported forms:
/// - `unix://<socket_path>` or `unix://<socket_path>?shm=<shm_dir>` (Unix only)
/// - `<ip>:<port>` (TCP socket address)
pub fn parse_transport_addr(
    transport: CommTransportKind,
    address: &str,
) -> CommResult<TransportAddr> {
    #[cfg(unix)]
    if let Some(rest) = address.strip_prefix("unix://") {
        let (sock, shm) = match rest.split_once("?shm=") {
            Some((s, d)) => (s, Some(PathBuf::from(d))),
            None => (rest, None),
        };
        return Ok(TransportAddr::Uds {
            socket_path: PathBuf::from(sock),
            shm_dir: shm,
        });
    }
    if matches!(transport, CommTransportKind::Shm) {
        #[cfg(unix)]
        {
            return Ok(TransportAddr::Uds {
                socket_path: PathBuf::from(address),
                shm_dir: None,
            });
        }
        #[cfg(not(unix))]
        {
            return Err(CommError::Unsupported(
                "UDS+SHM transport requires unix".into(),
            ));
        }
    }
    let sock: SocketAddr = address
        .parse()
        .map_err(|e| CommError::InvalidConfig(format!("invalid tcp address `{address}`: {e}")))?;
    Ok(TransportAddr::Tcp(sock))
}

/// Formats a [`TransportAddr`] as a `PeerEndpoint::address` string understood by
/// [`parse_transport_addr`].
#[must_use]
pub fn format_transport_addr(addr: &TransportAddr) -> String {
    match addr {
        TransportAddr::Tcp(sock) => sock.to_string(),
        #[cfg(unix)]
        TransportAddr::Uds {
            socket_path,
            shm_dir,
        } => match shm_dir {
            Some(dir) => format!("unix://{}?shm={}", socket_path.display(), dir.display()),
            None => format!("unix://{}", socket_path.display()),
        },
    }
}

/// Lazy-connecting registry of cross-process [`HostClient`]s keyed by [`CommId`].
///
/// Connecting lazily on the first live collective ensures `ShardGroup::open` can
/// load heterogeneous shards (e.g., CUDA + Vulkan) sequentially or asynchronously
/// without deadlocking while one shard compiles pipelines or loads weights.
pub struct HostBridge {
    channels: BTreeMap<CommId, CommChannelConfig>,
    auth_token: Option<String>,
    clients: Mutex<BTreeMap<CommId, Arc<Mutex<HostClient>>>>,
}

impl std::fmt::Debug for HostBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostBridge")
            .field("channels", &self.channels.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl HostBridge {
    /// Creates a new [`HostBridge`] for all host-bridged (`Tcp` / `Shm`) channels in `config`.
    #[must_use]
    pub fn new(config: &CommConfig, auth_token: Option<String>) -> Self {
        let mut channels = BTreeMap::new();
        for ch in &config.channels {
            if matches!(
                ch.transport,
                CommTransportKind::Tcp | CommTransportKind::Shm
            ) {
                channels.insert(ch.id, ch.clone());
            }
        }
        Self {
            channels,
            auth_token,
            clients: Mutex::new(BTreeMap::new()),
        }
    }

    /// True if any host-bridged `Tcp` or `Shm` channel is configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.channels.is_empty()
    }

    /// True if `comm` is registered as a host-bridged channel.
    #[must_use]
    pub fn has_channel(&self, comm: CommId) -> bool {
        self.channels.contains_key(&comm)
    }

    /// Returns the configured [`CommChannelConfig`] for `comm`, if present.
    #[must_use]
    pub fn channel(&self, comm: CommId) -> Option<&CommChannelConfig> {
        self.channels.get(&comm)
    }

    fn connect_or_get(&self, comm: CommId) -> CommResult<(&CommChannelConfig, Arc<Mutex<HostClient>>)> {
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
                    "channel {comm:?} requires shared secret `{token_id}`, but no auth token was supplied"
                ))
            })?;
            hs.credential = Some(secret.to_string());
        }
        let client = Arc::new(Mutex::new(HostClient::connect(&addr, hs)?));
        guard.insert(comm, Arc::clone(&client));
        Ok((ch, client))
    }

    /// Point-to-point send of raw tensor bytes on `comm` (PP edge).
    pub fn send_bytes(&self, comm: CommId, tag: u32, data: &[u8]) -> CommResult<()> {
        let (ch, client) = self.connect_or_get(comm)?;
        let dst_rank = match ch.kind {
            CommGroupKind::PpEdge { .. } => 1,
            _ => ch
                .peers
                .first()
                .map(|p| p.rank)
                .ok_or_else(|| CommError::InvalidConfig(format!("no peer rank on {comm:?}")))?,
        };
        let guard = client.lock().unwrap();
        guard.send_bytes(comm, dst_rank, tag, data)
    }

    /// Point-to-point receive of raw tensor bytes on `comm` (PP edge).
    pub fn recv_bytes(&self, comm: CommId, tag: u32) -> CommResult<Vec<u8>> {
        let (ch, client) = self.connect_or_get(comm)?;
        let src_rank = match ch.kind {
            CommGroupKind::PpEdge { .. } => 0,
            _ => ch
                .peers
                .first()
                .map(|p| p.rank)
                .ok_or_else(|| CommError::InvalidConfig(format!("no peer rank on {comm:?}")))?,
        };
        let guard = client.lock().unwrap();
        guard.recv_bytes_vec(comm, src_rank, tag)
    }

    /// In-place f32 AllReduce across all ranks on `comm`.
    pub fn all_reduce_f32(&self, comm: CommId, op: ReduceOp, buf: &mut [f32]) -> CommResult<()> {
        let (_, client) = self.connect_or_get(comm)?;
        let guard = client.lock().unwrap();
        guard.all_reduce_f32(comm, op, buf)
    }

    /// AllGather of raw equal-sized byte buffers across all ranks on `comm`.
    pub fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        let (_, client) = self.connect_or_get(comm)?;
        let guard = client.lock().unwrap();
        guard.all_gather_bytes(comm, send, recv)
    }

    /// ReduceScatter of f32 elements across all ranks on `comm`.
    pub fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()> {
        let (_, client) = self.connect_or_get(comm)?;
        let guard = client.lock().unwrap();
        guard.reduce_scatter_f32(comm, op, send, recv)
    }
}

/// Converts raw little-endian tensor bytes (`F32` or `Bf16`) to `Vec<f32>`.
pub fn decode_bytes_to_f32(dtype: poem_ir::Dtype, bytes: &[u8]) -> CommResult<Vec<f32>> {
    match dtype {
        poem_ir::Dtype::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(CommError::Transport(format!(
                    "f32 byte length {} not multiple of 4",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        poem_ir::Dtype::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(CommError::Transport(format!(
                    "bf16 byte length {} not multiple of 2",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect())
        }
        other => Err(CommError::Unsupported(format!(
            "host-bridged all_reduce unsupported dtype {other:?}"
        ))),
    }
}

/// Encodes `vals` (`f32`) back into raw little-endian tensor bytes (`F32` or `Bf16` with RNE).
pub fn encode_f32_to_bytes(dtype: poem_ir::Dtype, vals: &[f32], out: &mut [u8]) -> CommResult<()> {
    match dtype {
        poem_ir::Dtype::F32 => {
            if out.len() != vals.len() * 4 {
                return Err(CommError::SizeMismatch {
                    expected: (vals.len() * 4) as u64,
                    actual: out.len() as u64,
                });
            }
            for (dst, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(vals) {
                *dst = v.to_le_bytes();
            }
            Ok(())
        }
        poem_ir::Dtype::Bf16 => {
            if out.len() != vals.len() * 2 {
                return Err(CommError::SizeMismatch {
                    expected: (vals.len() * 2) as u64,
                    actual: out.len() as u64,
                });
            }
            for (dst, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(vals) {
                let bits = v.to_bits();
                let bf16 = if (bits & 0x7fff_ffff) > 0x7f80_0000 {
                    // Preserve NaN payload cleanly
                    ((bits >> 16) as u16) | 0x0040
                } else {
                    let lsb = (bits >> 16) & 1;
                    let rounded = bits.wrapping_add(0x7fff + lsb);
                    (rounded >> 16) as u16
                };
                *dst = bf16.to_le_bytes();
            }
            Ok(())
        }
        other => Err(CommError::Unsupported(format!(
            "host-bridged all_reduce unsupported dtype {other:?}"
        ))),
    }
}
