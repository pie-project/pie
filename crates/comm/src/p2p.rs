//! Direct peer-to-peer collective & P2P transport (`FullMesh`, `Ring`,
//! `BridgeBroadcast`, and `MultiTrunk` striping) built over a pluggable
//! [`LinkTransport`] trait.
//!
//! - Phase 2 ships [`TcpTrunkLink`] (multi-trunk striped TCP with `TCP_NODELAY`,
//!   optional `local_bind`, and full-duplex `exchange`).
//! - Phase 3 (`CommTransportKind::TbRdma`) plugs macOS Thunderbolt 5 UC verbs
//!   directly into the same [`LinkTransport`] abstraction without altering any
//!   collective algorithm or engine caller.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use poem_ir::{CommId, Dtype};
use serde::{Deserialize, Serialize};

use crate::tb_rdma::{self, DeviceBudgetRegistry, TbRdmaOptions, VerbsDriver};
use crate::wait::{PeerWait, WaitLog};
use crate::{
    CollectiveBackend, CommAuth, CommChannelConfig, CommError, CommResult, CommTopology,
    CommTransportKind, LinkEndpoint, PeerEndpoint, ReduceOp,
};

/// Minimum payload size (bytes) at which multi-trunk links stripe across all
/// parallel cables. Matches measured TB5 bandwidth knee (`64 KiB` -> `50 Gb/s`/link,
/// `142.7 Gb/s` aggregate across 2 links).
pub const MULTI_TRUNK_THRESHOLD: usize = 64 * 1024;

/// Payload threshold (bytes) below which `FullMesh` uses 1-hop direct
/// all-to-all reduce instead of 2-phase reduce-scatter + all-gather.
const FULL_MESH_SMALL_BYTES: usize = 64 * 1024;

/// Payload threshold (bytes) below which `Ring` uses compact ring gather+reduce
/// rather than chunked reduce-scatter + all-gather.
const RING_SMALL_BYTES: usize = 16 * 1024;

const MAX_P2P_FRAME_BYTES: usize = 256 * 1024 * 1024;

const TAG_ALLREDUCE: u32 = 0x7000_0001;
const TAG_ALLGATHER: u32 = 0x7000_0002;
const TAG_REDUCE_SCATTER: u32 = 0x7000_0003;
const TAG_BROADCAST: u32 = 0x7000_0004;
const TAG_BARRIER: u32 = 0x7000_0005;

/// Pluggable per-peer bidirectional link transport (single cable or multi-trunk
/// bundle). Implemented by [`TcpTrunkLink`] (Phase 2) and designed for
/// `TbRdmaLink` (Phase 3, macOS TB5 UC verbs).
pub trait LinkTransport: Send + Sync {
    /// Number of underlying physical trunks bundled in this peer link (`>= 1`).
    fn trunk_count(&self) -> usize;

    /// Sends a fixed-size slice (receiver knows `buf.len()` in advance).
    fn send_fixed(&self, tag: u32, buf: &[u8]) -> CommResult<()>;

    /// Receives a fixed-size slice matching [`Self::send_fixed`].
    fn recv_fixed(&self, tag: u32, buf: &mut [u8]) -> CommResult<()>;

    /// Simultaneous full-duplex fixed-size exchange with the same peer.
    fn exchange_fixed(&self, tag: u32, send: &[u8], recv: &mut [u8]) -> CommResult<()>;

    /// Sends a dynamically-sized message (receiver does not know length ahead of time).
    fn send_framed(&self, tag: u32, buf: &[u8]) -> CommResult<()>;

    /// Receives a dynamically-sized message matching [`Self::send_framed`].
    fn recv_framed(&self, tag: u32) -> CommResult<Vec<u8>>;

    /// Fails this link at once on both ends: every local waiter and the peer's
    /// waiters return an error instead of waiting on a collective the faulted
    /// side will never finish. Idempotent.
    fn abort(&self, reason: &str);
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct P2pHello {
    comm_id: u32,
    sender_rank: u32,
    world_size: u32,
    trunk_idx: u16,
    trunk_count: u16,
    weight: u16,
    credential: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct P2pHelloAck {
    ok: bool,
    error: Option<String>,
}

struct TrunkChannel {
    writer: Mutex<TcpStream>,
    reader: Mutex<TcpStream>,
    /// Lock-free handle for [`LinkTransport::abort`].
    shutdown: TcpStream,
    weight: u16,
}

impl TrunkChannel {
    fn from_stream(stream: TcpStream, weight: u16) -> CommResult<Self> {
        let _ = stream.set_nodelay(true);
        // No waiter gives up on a timer: a slow live peer (a long prefill) is
        // waited for; a dead one surfaces as EOF/reset, as a keepalive
        // failure on a silent host, or as an explicit `abort`.
        let _ = stream.set_read_timeout(None);
        let _ = stream.set_write_timeout(None);
        #[cfg(unix)]
        crate::fd_ipc::enable_tcp_keepalive(&stream);
        let clone = || {
            stream
                .try_clone()
                .map_err(|e| CommError::Transport(format!("clone p2p tcp stream: {e}")))
        };
        let reader = clone()?;
        let shutdown = clone()?;
        Ok(Self {
            writer: Mutex::new(stream),
            reader: Mutex::new(reader),
            shutdown,
            weight: weight.max(1),
        })
    }

    fn write_chunk(&self, tag: u32, total_len: u32, data: &[u8]) -> CommResult<()> {
        let mut hdr = [0u8; 12];
        hdr[0..4].copy_from_slice(&tag.to_le_bytes());
        hdr[4..8].copy_from_slice(&total_len.to_le_bytes());
        hdr[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        let mut w = self.writer.lock().unwrap();
        w.write_all(&hdr)
            .map_err(|e| CommError::Transport(format!("p2p write hdr: {e}")))?;
        if !data.is_empty() {
            w.write_all(data)
                .map_err(|e| CommError::Transport(format!("p2p write payload: {e}")))?;
        }
        Ok(())
    }

    fn read_chunk_into(&self, expected_tag: u32, dst: &mut [u8]) -> CommResult<u32> {
        let mut hdr = [0u8; 12];
        let mut r = self.reader.lock().unwrap();
        r.read_exact(&mut hdr)
            .map_err(|e| CommError::Disconnected(format!("p2p read hdr: {e}")))?;
        let tag = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let total_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let chunk_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if tag != expected_tag {
            return Err(CommError::Transport(format!(
                "p2p tag mismatch: expected {expected_tag:#x}, got {tag:#x}"
            )));
        }
        if chunk_len != dst.len() {
            return Err(CommError::SizeMismatch {
                expected: dst.len() as u64,
                actual: chunk_len as u64,
            });
        }
        if !dst.is_empty() {
            r.read_exact(dst)
                .map_err(|e| CommError::Disconnected(format!("p2p read payload: {e}")))?;
        }
        Ok(total_len)
    }

    fn read_header_and_first_slice(&self, expected_tag: u32) -> CommResult<(usize, Vec<u8>)> {
        let mut hdr = [0u8; 12];
        let mut r = self.reader.lock().unwrap();
        r.read_exact(&mut hdr)
            .map_err(|e| CommError::Disconnected(format!("p2p read framed hdr: {e}")))?;
        let tag = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let total_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let chunk_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if tag != expected_tag {
            return Err(CommError::Transport(format!(
                "p2p framed tag mismatch: expected {expected_tag:#x}, got {tag:#x}"
            )));
        }
        if total_len > MAX_P2P_FRAME_BYTES || chunk_len > total_len {
            return Err(CommError::Transport(format!(
                "p2p framed payload invalid: total={total_len}, chunk={chunk_len}"
            )));
        }
        let mut first = vec![0u8; chunk_len];
        if chunk_len > 0 {
            r.read_exact(&mut first)
                .map_err(|e| CommError::Disconnected(format!("p2p read framed payload: {e}")))?;
        }
        Ok((total_len, first))
    }
}

/// Multi-trunk TCP link transport implementing [`LinkTransport`].
pub struct TcpTrunkLink {
    trunks: Vec<TrunkChannel>,
}

impl TcpTrunkLink {
    fn weights(&self) -> Vec<u16> {
        self.trunks.iter().map(|t| t.weight).collect()
    }
}

/// Deterministically partitions `total_len` bytes across `weights.len()` trunks
/// proportionally to `weights` (every byte covered exactly once, zero gaps).
#[must_use]
pub fn partition_weighted_ranges(total_len: usize, weights: &[u16]) -> Vec<(usize, usize)> {
    let k = weights.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![(0, total_len)];
    }
    let sum_w: usize = weights.iter().map(|&w| usize::from(w.max(1))).sum();
    let mut out = Vec::with_capacity(k);
    let mut offset = 0usize;
    for (idx, &w) in weights.iter().enumerate() {
        let end = if idx + 1 == k {
            total_len
        } else {
            let share = (total_len * usize::from(w.max(1))) / sum_w;
            (offset + share).min(total_len)
        };
        out.push((offset, end));
        offset = end;
    }
    out
}

impl LinkTransport for TcpTrunkLink {
    fn trunk_count(&self) -> usize {
        self.trunks.len()
    }

    fn abort(&self, _reason: &str) {
        // `shutdown` needs no lock, so it also wakes a reader or writer that
        // holds its trunk's mutex; the peer sees EOF on every trunk.
        for t in &self.trunks {
            let _ = t.shutdown.shutdown(std::net::Shutdown::Both);
        }
    }

    fn send_fixed(&self, tag: u32, buf: &[u8]) -> CommResult<()> {
        let total = u32::try_from(buf.len())
            .map_err(|_| CommError::Transport("p2p payload exceeds u32".into()))?;
        if self.trunks.len() <= 1 || buf.len() < MULTI_TRUNK_THRESHOLD {
            return self.trunks[0].write_chunk(tag, total, buf);
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(buf.len(), &weights);
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .trunks
                .iter()
                .zip(ranges)
                .map(|(trunk, (lo, hi))| {
                    let slice = &buf[lo..hi];
                    scope.spawn(move || trunk.write_chunk(tag, total, slice))
                })
                .collect();
            for h in handles {
                h.join().map_err(|_| {
                    CommError::Transport("p2p multi-trunk send thread panicked".into())
                })??;
            }
            Ok(())
        })
    }

    fn recv_fixed(&self, tag: u32, buf: &mut [u8]) -> CommResult<()> {
        if self.trunks.len() <= 1 || buf.len() < MULTI_TRUNK_THRESHOLD {
            let _ = self.trunks[0].read_chunk_into(tag, buf)?;
            return Ok(());
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(buf.len(), &weights);
        let mut rem: &mut [u8] = buf;
        let mut slices: Vec<&mut [u8]> = Vec::with_capacity(ranges.len());
        let mut prev_end = 0usize;
        for (lo, hi) in ranges {
            debug_assert_eq!(lo, prev_end);
            let (head, tail) = rem.split_at_mut(hi - lo);
            slices.push(head);
            rem = tail;
            prev_end = hi;
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .trunks
                .iter()
                .zip(slices)
                .map(|(trunk, dst)| {
                    scope.spawn(move || trunk.read_chunk_into(tag, dst).map(|_| ()))
                })
                .collect();
            for h in handles {
                h.join().map_err(|_| {
                    CommError::Transport("p2p multi-trunk recv thread panicked".into())
                })??;
            }
            Ok(())
        })
    }

    fn exchange_fixed(&self, tag: u32, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        std::thread::scope(|scope| {
            let s_handle = scope.spawn(|| self.send_fixed(tag, send));
            let r_res = self.recv_fixed(tag, recv);
            let s_res = s_handle
                .join()
                .map_err(|_| CommError::Transport("p2p exchange send thread panicked".into()))?;
            s_res?;
            r_res
        })
    }

    fn send_framed(&self, tag: u32, buf: &[u8]) -> CommResult<()> {
        self.send_fixed(tag, buf)
    }

    fn recv_framed(&self, tag: u32) -> CommResult<Vec<u8>> {
        let (total_len, first) = self.trunks[0].read_header_and_first_slice(tag)?;
        if first.len() == total_len {
            return Ok(first);
        }
        let weights = self.weights();
        let ranges = partition_weighted_ranges(total_len, &weights);
        if ranges.len() != self.trunks.len() || ranges[0].1 != first.len() {
            return Err(CommError::Transport(format!(
                "p2p multi-trunk framed layout mismatch: first={}, expected={}",
                first.len(),
                ranges.first().map_or(0, |r| r.1)
            )));
        }
        let mut out = vec![0u8; total_len];
        out[..first.len()].copy_from_slice(&first);
        let mut rem: &mut [u8] = &mut out[first.len()..];
        let mut tail_slices: Vec<&mut [u8]> = Vec::with_capacity(ranges.len() - 1);
        for &(lo, hi) in &ranges[1..] {
            let (head, tail) = rem.split_at_mut(hi - lo);
            tail_slices.push(head);
            rem = tail;
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = self.trunks[1..]
                .iter()
                .zip(tail_slices)
                .map(|(trunk, dst)| {
                    scope.spawn(move || trunk.read_chunk_into(tag, dst).map(|_| ()))
                })
                .collect();
            for h in handles {
                h.join().map_err(|_| {
                    CommError::Transport("p2p multi-trunk framed recv panicked".into())
                })??;
            }
            Ok(())
        })?;
        Ok(out)
    }
}

fn send_msg<T: Serialize>(stream: &mut TcpStream, msg: &T) -> CommResult<()> {
    let bytes = rmp_serde::to_vec(msg)
        .map_err(|e| CommError::Transport(format!("encode p2p hello: {e}")))?;
    let len = u32::try_from(bytes.len())
        .map_err(|_| CommError::Transport("p2p hello too large".into()))?;
    stream
        .write_all(&len.to_le_bytes())
        .and_then(|()| stream.write_all(&bytes))
        .map_err(|e| CommError::Transport(format!("write p2p hello: {e}")))
}

fn recv_msg<T: for<'de> Deserialize<'de>>(stream: &mut TcpStream) -> CommResult<T> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .map_err(|e| CommError::Disconnected(format!("read p2p hello len: {e}")))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 64 * 1024 {
        return Err(CommError::Transport(format!("p2p hello too large: {len}")));
    }
    let mut buf = vec![0u8; len];
    stream
        .read_exact(&mut buf)
        .map_err(|e| CommError::Disconnected(format!("read p2p hello body: {e}")))?;
    rmp_serde::from_slice(&buf).map_err(|e| CommError::Transport(format!("decode p2p hello: {e}")))
}

/// Dials `target` until it answers: a peer not listening yet (refused,
/// unreachable while its link comes up) is retried with backoff for as long
/// as it takes. Only `wait`'s abort ends the dial, as `Disconnected`.
fn connect_with_retry(
    target: SocketAddr,
    wait: &PeerWait,
    what: impl Fn() -> String,
) -> CommResult<TcpStream> {
    let mut backoff = Duration::from_millis(5);
    let mut log = WaitLog::new();
    loop {
        match TcpStream::connect_timeout(&target, Duration::from_secs(2)) {
            Ok(stream) => return Ok(stream),
            Err(e) => {
                if let Some(reason) = wait.aborted() {
                    return Err(CommError::Disconnected(format!(
                        "{} stopped (last: {e}): {reason}",
                        what()
                    )));
                }
                log.tick(|| format!("{} (last: {e})", what()));
                std::thread::sleep(backoff);
                backoff = (backoff * 2).min(Duration::from_millis(100));
            }
        }
    }
}

fn ct_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut diff = ab.len() ^ bb.len();
    for i in 0..ab.len().max(bb.len()) {
        diff |= usize::from(ab.get(i).copied().unwrap_or(0) ^ bb.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

fn ring_order_for(world_size: u32, topology: &CommTopology) -> Vec<u32> {
    match topology {
        CommTopology::Ring { order } if !order.is_empty() => order.clone(),
        _ => (0..world_size).collect(),
    }
}

fn required_peer_ranks(cfg: &CommChannelConfig) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    if cfg.world_size <= 1 {
        return set;
    }
    match &cfg.topology {
        CommTopology::Ring { .. } => {
            let order = ring_order_for(cfg.world_size, &cfg.topology);
            if let Some(pos) = order.iter().position(|&r| r == cfg.local_rank) {
                let w = order.len();
                let next = order[(pos + 1) % w];
                let prev = order[(pos + w - 1) % w];
                if next != cfg.local_rank {
                    set.insert(next);
                }
                if prev != cfg.local_rank {
                    set.insert(prev);
                }
            }
        }
        CommTopology::FullMesh | CommTopology::BridgeBroadcast | CommTopology::Star => {
            for p in &cfg.peers {
                if p.rank != cfg.local_rank {
                    set.insert(p.rank);
                }
            }
        }
    }
    set
}

/// Direct peer-to-peer collective & P2P communicator (`FullMesh`, `Ring`,
/// `BridgeBroadcast`, and `MultiTrunk` striping).
pub struct P2pMesh {
    comm_id: CommId,
    local_rank: u32,
    world_size: u32,
    topology: CommTopology,
    ring_order: Vec<u32>,
    links: BTreeMap<u32, Arc<dyn LinkTransport>>,
    aborted: std::sync::atomic::AtomicBool,
}

impl P2pMesh {
    /// [`CollectiveBackend::all_reduce_f32`] over values every one of which
    /// is exact in `wire` (a tensor held in it, widened): the exchanges that
    /// carry them as they are send them as `wire`, and the sum, taken in f32
    /// in rank order as ever, is the same to the bit. Partial sums (the
    /// reduce-scatter's) are not, and go as f32.
    pub fn all_reduce_exact(
        &self,
        comm: CommId,
        op: ReduceOp,
        buf: &mut [f32],
        wire: Dtype,
    ) -> CommResult<()> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        if self.world_size <= 1 || buf.is_empty() {
            return Ok(());
        }
        match &self.topology {
            CommTopology::Ring { .. } => self.all_reduce_ring(op, buf, wire),
            _ => self.all_reduce_full_mesh(op, buf, wire),
        }
    }

    /// Fails every link of this mesh at once (see [`LinkTransport::abort`]):
    /// called when this rank faults out of a step, so peers mid-collective
    /// with it error out instead of waiting on a healthy link. Idempotent.
    pub fn abort(&self, reason: &str) {
        if self.aborted.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        for link in self.links.values() {
            link.abort(reason);
        }
    }

    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Builds a [`P2pMesh`] directly from pre-connected [`LinkTransport`]s (used by
    /// unit tests and custom transport drivers such as mock UC TB5 RDMA).
    pub fn from_links(
        comm_id: CommId,
        local_rank: u32,
        world_size: u32,
        topology: CommTopology,
        links: BTreeMap<u32, Arc<dyn LinkTransport>>,
    ) -> CommResult<Self> {
        if world_size == 0 || local_rank >= world_size {
            return Err(CommError::RankOutOfRange {
                rank: local_rank,
                world: world_size,
            });
        }
        Ok(Self {
            comm_id,
            local_rank,
            world_size,
            ring_order: ring_order_for(world_size, &topology),
            topology,
            links,
            aborted: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Connects directly to all topology-required peers (no central star hub).
    ///
    /// Tie-break rule: for each required edge `(a, b)` with `a < b`, rank `a`
    /// dials all trunks of rank `b`, while rank `b` accepts them on
    /// `cfg.listen_addr`. Dialing and accepting run concurrently so every
    /// topology (including wrap-around ring edges `(0, W-1)`) bootstraps
    /// without deadlocks. When `cfg.transport == CommTransportKind::TbRdma`,
    /// each authenticated TCP trunk upgrades in place to macOS TB5 UC verbs.
    pub fn connect(cfg: &CommChannelConfig, auth_token: Option<&str>) -> CommResult<Self> {
        Self::connect_waiting(cfg, auth_token, &PeerWait::unregistered())
    }

    /// [`Self::connect`] whose wait for peers not up yet ends only on `wait`'s
    /// abort: no wall-clock deadline (see [`crate::wait`]).
    pub fn connect_waiting(
        cfg: &CommChannelConfig,
        auth_token: Option<&str>,
        wait: &PeerWait,
    ) -> CommResult<Self> {
        Self::connect_with_rdma_driver_waiting(
            cfg,
            auth_token,
            tb_rdma::platform_driver(),
            Arc::clone(DeviceBudgetRegistry::global()),
            TbRdmaOptions::default(),
            wait,
        )
    }

    /// Connects directly to all topology-required peers using an explicit
    /// [`VerbsDriver`] + [`DeviceBudgetRegistry`] when `cfg.transport == CommTransportKind::TbRdma`.
    pub fn connect_with_rdma_driver(
        cfg: &CommChannelConfig,
        auth_token: Option<&str>,
        rdma_driver: Arc<dyn VerbsDriver>,
        rdma_budget: Arc<DeviceBudgetRegistry>,
        rdma_opts: TbRdmaOptions,
    ) -> CommResult<Self> {
        Self::connect_with_rdma_driver_waiting(
            cfg,
            auth_token,
            rdma_driver,
            rdma_budget,
            rdma_opts,
            &PeerWait::unregistered(),
        )
    }

    /// [`Self::connect_with_rdma_driver`] whose wait for peers not up yet
    /// ends only on `wait`'s abort.
    pub fn connect_with_rdma_driver_waiting(
        cfg: &CommChannelConfig,
        auth_token: Option<&str>,
        rdma_driver: Arc<dyn VerbsDriver>,
        rdma_budget: Arc<DeviceBudgetRegistry>,
        rdma_opts: TbRdmaOptions,
        wait: &PeerWait,
    ) -> CommResult<Self> {
        cfg.validate()?;
        let required = required_peer_ranks(cfg);
        let peer_map: BTreeMap<u32, &PeerEndpoint> =
            cfg.peers.iter().map(|p| (p.rank, p)).collect();

        let mut dial_peers: Vec<(u32, Vec<LinkEndpoint>)> = Vec::new();
        let mut accept_expected: BTreeMap<u32, usize> = BTreeMap::new();

        for &pr in &required {
            let pe = peer_map.get(&pr).ok_or_else(|| {
                CommError::InvalidConfig(format!(
                    "p2p channel {:?} rank {} missing PeerEndpoint for required peer {}",
                    cfg.id, cfg.local_rank, pr
                ))
            })?;
            let trunks = pe.effective_trunks();
            if cfg.local_rank < pr {
                dial_peers.push((pr, trunks));
            } else {
                accept_expected.insert(pr, trunks.len());
            }
        }

        let credential = match &cfg.auth {
            CommAuth::None => None,
            CommAuth::SharedSecret { token_id } => {
                let secret = auth_token.ok_or_else(|| {
                    CommError::Auth(format!(
                        "p2p channel {:?} requires shared secret `{token_id}`",
                        cfg.id
                    ))
                })?;
                Some(secret.to_string())
            }
            CommAuth::Mtls { .. } => auth_token.map(str::to_string),
        };

        let listener = if !accept_expected.is_empty() {
            let bind_str = cfg.listen_addr.as_deref().ok_or_else(|| {
                CommError::InvalidConfig(format!(
                    "p2p channel {:?} rank {} expects incoming peers {:?} but has no listen_addr",
                    cfg.id,
                    cfg.local_rank,
                    accept_expected.keys().collect::<Vec<_>>()
                ))
            })?;
            let bind_addr: SocketAddr = bind_str.parse().map_err(|e| {
                CommError::InvalidConfig(format!(
                    "p2p channel {:?} invalid listen_addr `{bind_str}`: {e}",
                    cfg.id
                ))
            })?;
            let l = TcpListener::bind(bind_addr).map_err(|e| {
                CommError::Transport(format!("p2p bind {bind_addr} for {:?}: {e}", cfg.id))
            })?;
            l.set_nonblocking(true)
                .map_err(|e| CommError::Transport(format!("set_nonblocking p2p listener: {e}")))?;
            Some(l)
        } else {
            None
        };

        let mut raw_peer_trunks: BTreeMap<u32, Vec<(TcpStream, u16)>> = BTreeMap::new();
        let total_accept_trunks: usize = accept_expected.values().sum();
        let comm_id = cfg.id;
        let local_rank = cfg.local_rank;
        let world_size = cfg.world_size;

        std::thread::scope(|scope| -> CommResult<()> {
            let accept_handle = listener.map(|listener| {
                let cred_ref = credential.as_deref();
                let expected_ref = &accept_expected;
                scope.spawn(move || -> CommResult<BTreeMap<u32, Vec<(TcpStream, u16)>>> {
                    let mut log = WaitLog::new();
                    let mut collected: BTreeMap<u32, Vec<Option<(TcpStream, u16)>>> = expected_ref
                        .iter()
                        .map(|(&pr, &cnt)| (pr, (0..cnt).map(|_| None).collect()))
                        .collect();
                    let mut accepted = 0usize;
                    while accepted < total_accept_trunks {
                        match listener.accept() {
                            Ok((mut stream, _)) => {
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                                let hello: P2pHello = recv_msg(&mut stream)?;
                                let valid_comm = hello.comm_id == comm_id.0
                                    && hello.world_size == world_size;
                                let valid_auth = match cred_ref {
                                    None => true,
                                    Some(expected_tok) => hello
                                        .credential
                                        .as_deref()
                                        .is_some_and(|got| ct_eq(got, expected_tok)),
                                };
                                if !valid_comm || !valid_auth {
                                    let reason = if !valid_auth {
                                        "p2p shared secret mismatch".to_string()
                                    } else {
                                        format!(
                                            "p2p comm/world mismatch: got ({}, {})",
                                            hello.comm_id, hello.world_size
                                        )
                                    };
                                    let _ = send_msg(
                                        &mut stream,
                                        &P2pHelloAck {
                                            ok: false,
                                            error: Some(reason.clone()),
                                        },
                                    );
                                    return Err(CommError::Auth(reason));
                                }
                                let Some(slots) = collected.get_mut(&hello.sender_rank) else {
                                    let reason = format!(
                                        "unexpected p2p peer rank {} on {:?}",
                                        hello.sender_rank, comm_id
                                    );
                                    let _ = send_msg(
                                        &mut stream,
                                        &P2pHelloAck {
                                            ok: false,
                                            error: Some(reason.clone()),
                                        },
                                    );
                                    return Err(CommError::InvalidConfig(reason));
                                };
                                let t_idx = usize::from(hello.trunk_idx);
                                if t_idx >= slots.len() || slots[t_idx].is_some() {
                                    let reason = format!(
                                        "invalid/duplicate trunk {t_idx} from peer {}",
                                        hello.sender_rank
                                    );
                                    let _ = send_msg(
                                        &mut stream,
                                        &P2pHelloAck {
                                            ok: false,
                                            error: Some(reason.clone()),
                                        },
                                    );
                                    return Err(CommError::InvalidConfig(reason));
                                }
                                send_msg(&mut stream, &P2pHelloAck { ok: true, error: None })?;
                                slots[t_idx] = Some((stream, hello.weight.max(1)));
                                accepted += 1;
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                let missing = || {
                                    collected
                                        .iter()
                                        .filter(|(_, slots)| slots.iter().any(Option::is_none))
                                        .map(|(pr, _)| pr.to_string())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                };
                                if let Some(reason) = wait.aborted() {
                                    return Err(CommError::Disconnected(format!(
                                        "p2p rank {local_rank} of {comm_id:?} stopped waiting for incoming rank(s) {} ({accepted}/{total_accept_trunks} trunks): {reason}",
                                        missing()
                                    )));
                                }
                                log.tick(|| {
                                    format!(
                                        "p2p rank {local_rank} of {comm_id:?} awaits rank(s) {} dialing in ({accepted}/{total_accept_trunks} trunks)",
                                        missing()
                                    )
                                });
                                std::thread::sleep(Duration::from_millis(2));
                            }
                            Err(e) => {
                                return Err(CommError::Transport(format!("p2p accept: {e}")));
                            }
                        }
                    }
                    let mut out = BTreeMap::new();
                    for (pr, slots) in collected {
                        let trunks: Vec<(TcpStream, u16)> =
                            slots.into_iter().map(Option::unwrap).collect();
                        out.insert(pr, trunks);
                    }
                    Ok(out)
                })
            });

            let dial_handles: Vec<_> = dial_peers
                .into_iter()
                .map(|(pr, trunks)| {
                    let cred = credential.clone();
                    scope.spawn(move || -> CommResult<(u32, Vec<(TcpStream, u16)>)> {
                        let trunk_count = trunks.len() as u16;
                        let mut streams = Vec::with_capacity(trunks.len());
                        for (idx, link) in trunks.into_iter().enumerate() {
                            let target: SocketAddr = link.address.parse().map_err(|e| {
                                CommError::InvalidConfig(format!(
                                    "p2p peer {pr} invalid address `{}`: {e}",
                                    link.address
                                ))
                            })?;
                            let mut stream = connect_with_retry(target, wait, || {
                                format!("p2p rank {local_rank} of {comm_id:?} dialing rank {pr} at {target}")
                            })?;
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                            let hello = P2pHello {
                                comm_id: comm_id.0,
                                sender_rank: local_rank,
                                world_size,
                                trunk_idx: idx as u16,
                                trunk_count,
                                weight: link.weight.max(1),
                                credential: cred.clone(),
                            };
                            send_msg(&mut stream, &hello)?;
                            let ack: P2pHelloAck = recv_msg(&mut stream)?;
                            if !ack.ok {
                                return Err(CommError::Auth(
                                    ack.error.unwrap_or_else(|| "p2p handshake rejected".into()),
                                ));
                            }
                            streams.push((stream, link.weight.max(1)));
                        }
                        Ok((pr, streams))
                    })
                })
                .collect();

            for h in dial_handles {
                let (pr, streams) = h
                    .join()
                    .map_err(|_| CommError::Transport("p2p dial thread panicked".into()))??;
                raw_peer_trunks.insert(pr, streams);
            }
            if let Some(ah) = accept_handle {
                let accepted_map = ah
                    .join()
                    .map_err(|_| CommError::Transport("p2p accept thread panicked".into()))??;
                for (pr, streams) in accepted_map {
                    raw_peer_trunks.insert(pr, streams);
                }
            }
            Ok(())
        })?;

        let mut links: BTreeMap<u32, Arc<dyn LinkTransport>> = BTreeMap::new();
        if cfg.transport == CommTransportKind::TbRdma {
            // Upgrade every peer's authenticated TCP trunks concurrently to macOS TB5 UC RDMA.
            let upgraded: Vec<(u32, Arc<dyn LinkTransport>)> =
                std::thread::scope(|scope| -> CommResult<Vec<_>> {
                    let hs: Vec<_> = raw_peer_trunks
                        .into_iter()
                        .map(|(pr, streams)| {
                            let peer_trunks = peer_map[&pr].effective_trunks();
                            let dev_streams: Vec<(TcpStream, String, u16)> = streams
                                .into_iter()
                                .enumerate()
                                .map(|(idx, (s, w))| {
                                    let dev = peer_trunks
                                        .get(idx)
                                        .and_then(|t| t.rdma_device.clone())
                                        .unwrap_or_default();
                                    (s, dev, w)
                                })
                                .collect();
                            let drv = Arc::clone(&rdma_driver);
                            let bdg = Arc::clone(&rdma_budget);
                            let opts = rdma_opts.clone();
                            scope.spawn(move || -> CommResult<(u32, Arc<dyn LinkTransport>)> {
                                let link = tb_rdma::connect_trunks_over_tcp(
                                    &drv,
                                    &bdg,
                                    pr,
                                    dev_streams,
                                    &opts,
                                )?;
                                Ok((pr, link))
                            })
                        })
                        .collect();
                    let mut out = Vec::with_capacity(hs.len());
                    for h in hs {
                        out.push(h.join().map_err(|_| {
                            CommError::Transport("p2p tb_rdma upgrade thread panicked".into())
                        })??);
                    }
                    Ok(out)
                })?;
            for (pr, link) in upgraded {
                links.insert(pr, link);
            }
        } else {
            for (pr, streams) in raw_peer_trunks {
                let mut channels = Vec::with_capacity(streams.len());
                for (stream, weight) in streams {
                    channels.push(TrunkChannel::from_stream(stream, weight)?);
                }
                links.insert(pr, Arc::new(TcpTrunkLink { trunks: channels }));
            }
        }

        Ok(Self {
            comm_id,
            local_rank,
            world_size,
            ring_order: ring_order_for(world_size, &cfg.topology),
            topology: cfg.topology.clone(),
            links,
            aborted: std::sync::atomic::AtomicBool::new(false),
        })
    }

    #[must_use]
    pub fn connected_peers(&self) -> Vec<u32> {
        self.links.keys().copied().collect()
    }

    fn link_for(&self, peer_rank: u32) -> CommResult<&Arc<dyn LinkTransport>> {
        self.links.get(&peer_rank).ok_or_else(|| {
            CommError::InvalidConfig(format!(
                "p2p channel {:?} rank {} has no direct link to peer {peer_rank}",
                self.comm_id, self.local_rank
            ))
        })
    }

    fn ring_neighbors(&self) -> CommResult<(usize, u32, u32)> {
        let pos = self
            .ring_order
            .iter()
            .position(|&r| r == self.local_rank)
            .ok_or(CommError::RankOutOfRange {
                rank: self.local_rank,
                world: self.world_size,
            })?;
        let w = self.ring_order.len();
        Ok((
            pos,
            self.ring_order[(pos + 1) % w],
            self.ring_order[(pos + w - 1) % w],
        ))
    }

    /// Receives a variable-length framed message directly from `src_rank`.
    pub fn recv_bytes_vec(&self, comm: CommId, src_rank: u32, tag: u32) -> CommResult<Vec<u8>> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        self.link_for(src_rank)?.recv_framed(tag)
    }

    /// Broadcasts `buf` from `root` to all ranks using the topology's native
    /// direct pattern (1-hop parallel fan-out for `FullMesh`, pipelined ring
    /// forward for `Ring`).
    pub fn broadcast_bytes(&self, comm: CommId, root: u32, buf: &mut [u8]) -> CommResult<()> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        if self.world_size <= 1 || buf.is_empty() {
            return Ok(());
        }
        if root >= self.world_size {
            return Err(CommError::RankOutOfRange {
                rank: root,
                world: self.world_size,
            });
        }
        match &self.topology {
            CommTopology::Ring { .. } => {
                let (pos, next, prev) = self.ring_neighbors()?;
                let root_pos = self.ring_order.iter().position(|&r| r == root).ok_or(
                    CommError::RankOutOfRange {
                        rank: root,
                        world: self.world_size,
                    },
                )?;
                let w = self.ring_order.len();
                let dist = (pos + w - root_pos) % w;
                if dist == 0 {
                    self.link_for(next)?.send_fixed(TAG_BROADCAST, buf)?;
                } else {
                    self.link_for(prev)?.recv_fixed(TAG_BROADCAST, buf)?;
                    if dist + 1 < w {
                        self.link_for(next)?.send_fixed(TAG_BROADCAST, buf)?;
                    }
                }
                Ok(())
            }
            _ => {
                if self.local_rank == root {
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = self
                            .links
                            .values()
                            .map(|link| {
                                let l = Arc::clone(link);
                                let slice: &[u8] = buf;
                                scope.spawn(move || l.send_fixed(TAG_BROADCAST, slice))
                            })
                            .collect();
                        for h in handles {
                            h.join().map_err(|_| {
                                CommError::Transport("p2p broadcast send panicked".into())
                            })??;
                        }
                        Ok(())
                    })
                } else {
                    self.link_for(root)?.recv_fixed(TAG_BROADCAST, buf)
                }
            }
        }
    }

    fn all_reduce_full_mesh(&self, op: ReduceOp, buf: &mut [f32], wire: Dtype) -> CommResult<()> {
        let w = self.world_size as usize;
        let bytes_len = buf.len() * 4;
        if bytes_len <= FULL_MESH_SMALL_BYTES || buf.len() < w {
            // 1-hop Direct All-to-All Reduce (lowest latency for decode b=1).
            let my_bytes = to_wire(wire, buf)?;
            let bytes_len = my_bytes.len();
            let mut peer_bufs: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
            std::thread::scope(|scope| -> CommResult<()> {
                let handles: Vec<_> = self
                    .links
                    .iter()
                    .map(|(&pr, link)| {
                        let l = Arc::clone(link);
                        let send = &my_bytes;
                        scope.spawn(move || -> CommResult<(u32, Vec<u8>)> {
                            let mut recv = vec![0u8; bytes_len];
                            l.exchange_fixed(TAG_ALLREDUCE, send, &mut recv)?;
                            Ok((pr, recv))
                        })
                    })
                    .collect();
                for h in handles {
                    let (pr, data) = h.join().map_err(|_| {
                        CommError::Transport("p2p full-mesh allreduce panicked".into())
                    })??;
                    peer_bufs.insert(pr, data);
                }
                Ok(())
            })?;
            // Reduce in canonical rank order 0..W for bitwise determinism across ranks.
            let mut acc = vec![0.0f32; buf.len()];
            let mut first = true;
            for r in 0..self.world_size {
                if r == self.local_rank {
                    apply_reduce_slice(&mut acc, buf, op, &mut first);
                } else if let Some(raw) = peer_bufs.get(&r) {
                    let vals = from_wire(wire, raw)?;
                    apply_reduce_slice(&mut acc, &vals, op, &mut first);
                }
            }
            buf.copy_from_slice(&acc);
            return Ok(());
        }

        // Bandwidth-optimal Direct Reduce-Scatter + Direct All-Gather.
        let ranges: Vec<(usize, usize)> = (0..w).map(|r| slice_range(buf.len(), r, w)).collect();
        let my_range = ranges[self.local_rank as usize];
        let my_len = my_range.1 - my_range.0;
        let mut peer_slices: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        std::thread::scope(|scope| -> CommResult<()> {
            let handles: Vec<_> = self
                .links
                .iter()
                .map(|(&pr, link)| {
                    let l = Arc::clone(link);
                    let (p_lo, p_hi) = ranges[pr as usize];
                    let send = f32_to_bytes(&buf[p_lo..p_hi]);
                    scope.spawn(move || -> CommResult<(u32, Vec<u8>)> {
                        let mut recv = vec![0u8; my_len * 4];
                        l.exchange_fixed(TAG_REDUCE_SCATTER, &send, &mut recv)?;
                        Ok((pr, recv))
                    })
                })
                .collect();
            for h in handles {
                let (pr, data) = h.join().map_err(|_| {
                    CommError::Transport("p2p full-mesh reduce_scatter panicked".into())
                })??;
                peer_slices.insert(pr, data);
            }
            Ok(())
        })?;
        let mut my_reduced = vec![0.0f32; my_len];
        let mut first = true;
        for r in 0..self.world_size {
            if r == self.local_rank {
                apply_reduce_slice(
                    &mut my_reduced,
                    &buf[my_range.0..my_range.1],
                    op,
                    &mut first,
                );
            } else if let Some(raw) = peer_slices.get(&r) {
                let vals = bytes_to_f32(raw);
                apply_reduce_slice(&mut my_reduced, &vals, op, &mut first);
            }
        }
        buf[my_range.0..my_range.1].copy_from_slice(&my_reduced);
        let my_reduced_bytes = f32_to_bytes(&my_reduced);
        let mut gathered: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        std::thread::scope(|scope| -> CommResult<()> {
            let handles: Vec<_> = self
                .links
                .iter()
                .map(|(&pr, link)| {
                    let l = Arc::clone(link);
                    let (p_lo, p_hi) = ranges[pr as usize];
                    let send = &my_reduced_bytes;
                    scope.spawn(move || -> CommResult<(u32, Vec<u8>)> {
                        let mut recv = vec![0u8; (p_hi - p_lo) * 4];
                        l.exchange_fixed(TAG_ALLGATHER, send, &mut recv)?;
                        Ok((pr, recv))
                    })
                })
                .collect();
            for h in handles {
                let (pr, data) = h.join().map_err(|_| {
                    CommError::Transport("p2p full-mesh allgather panicked".into())
                })??;
                gathered.insert(pr, data);
            }
            Ok(())
        })?;
        for (pr, raw) in gathered {
            let (p_lo, p_hi) = ranges[pr as usize];
            buf[p_lo..p_hi].copy_from_slice(&bytes_to_f32(&raw));
        }
        Ok(())
    }

    fn all_reduce_ring(&self, op: ReduceOp, buf: &mut [f32], wire: Dtype) -> CommResult<()> {
        let w = self.ring_order.len();
        let (pos, next, prev) = self.ring_neighbors()?;
        let next_link = self.link_for(next)?;
        let prev_link = self.link_for(prev)?;

        // Two ranks send each other the same bytes either way, and the
        // compact exchange does it in one step where the reduce-scatter and
        // all-gather take two: at W = 2 it is never the slower.
        if w == 2 || buf.len() < w || buf.len() * 4 < RING_SMALL_BYTES {
            // Compact ring exchange: circulate every rank's full buffer around the ring
            // (W-1 hops), then reduce in canonical rank order 0..W for bitwise identity.
            let mut by_rank: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
            by_rank.insert(self.local_rank, buf.to_vec());
            let mut cur_send = to_wire(wire, buf)?;
            let mut cur_recv = vec![0u8; cur_send.len()];
            for step in 0..(w - 1) {
                let tag = TAG_ALLREDUCE.wrapping_add(step as u32);
                ring_step_exchange(next_link, prev_link, tag, &cur_send, &mut cur_recv)?;
                let origin_rank = self.ring_order[(pos + w - 1 - step) % w];
                by_rank.insert(origin_rank, from_wire(wire, &cur_recv)?);
                std::mem::swap(&mut cur_send, &mut cur_recv);
            }
            let mut acc = vec![0.0f32; buf.len()];
            let mut first = true;
            for r in 0..self.world_size {
                if let Some(vals) = by_rank.get(&r) {
                    apply_reduce_slice(&mut acc, vals, op, &mut first);
                }
            }
            buf.copy_from_slice(&acc);
            return Ok(());
        }

        // Bandwidth-optimal Ring Reduce-Scatter (W-1 steps) + Ring All-Gather (W-1 steps).
        let ranges: Vec<(usize, usize)> = (0..w).map(|c| slice_range(buf.len(), c, w)).collect();

        // Phase 1: Reduce-Scatter.
        for step in 0..(w - 1) {
            let send_c = (pos + w - step) % w;
            let recv_c = (pos + w - step - 1) % w;
            let (s_lo, s_hi) = ranges[send_c];
            let (r_lo, r_hi) = ranges[recv_c];
            let send_bytes = f32_to_bytes(&buf[s_lo..s_hi]);
            let mut recv_bytes = vec![0u8; (r_hi - r_lo) * 4];
            let tag = TAG_REDUCE_SCATTER.wrapping_add(step as u32);
            ring_step_exchange(next_link, prev_link, tag, &send_bytes, &mut recv_bytes)?;
            let incoming = bytes_to_f32(&recv_bytes);
            let mut first = false;
            apply_reduce_slice(&mut buf[r_lo..r_hi], &incoming, op, &mut first);
        }

        // Phase 2: All-Gather.
        for step in 0..(w - 1) {
            let send_c = (pos + 1 + w - step) % w;
            let recv_c = (pos + w - step) % w;
            let (s_lo, s_hi) = ranges[send_c];
            let (r_lo, r_hi) = ranges[recv_c];
            let send_bytes = f32_to_bytes(&buf[s_lo..s_hi]);
            let mut recv_bytes = vec![0u8; (r_hi - r_lo) * 4];
            let tag = TAG_ALLGATHER.wrapping_add(step as u32);
            ring_step_exchange(next_link, prev_link, tag, &send_bytes, &mut recv_bytes)?;
            buf[r_lo..r_hi].copy_from_slice(&bytes_to_f32(&recv_bytes));
        }
        Ok(())
    }
}

fn ring_step_exchange(
    next_link: &Arc<dyn LinkTransport>,
    prev_link: &Arc<dyn LinkTransport>,
    tag: u32,
    send: &[u8],
    recv: &mut [u8],
) -> CommResult<()> {
    if Arc::ptr_eq(next_link, prev_link) {
        // W == 2 ring: next and prev are the same peer link.
        return next_link.exchange_fixed(tag, send, recv);
    }
    std::thread::scope(|scope| {
        let s_handle = scope.spawn(|| next_link.send_fixed(tag, send));
        let r_res = prev_link.recv_fixed(tag, recv);
        let s_res = s_handle
            .join()
            .map_err(|_| CommError::Transport("p2p ring send thread panicked".into()))?;
        s_res?;
        r_res
    })
}

fn slice_range(total: usize, idx: usize, parts: usize) -> (usize, usize) {
    let base = total / parts;
    let rem = total % parts;
    let lo = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (lo, lo + len)
}

fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// `vals` as `wire` sends them: every value exact in `wire` (an all-reduce of
/// a tensor held in it), so narrowing loses nothing.
fn to_wire(wire: Dtype, vals: &[f32]) -> CommResult<Vec<u8>> {
    if wire == Dtype::F32 {
        return Ok(f32_to_bytes(vals));
    }
    let elem = if wire == Dtype::Bf16 { 2 } else { 4 };
    let mut out = vec![0u8; vals.len() * elem];
    crate::encode_f32_to_bytes(wire, vals, &mut out)?;
    Ok(out)
}

/// The values a peer sent as `wire` ([`to_wire`]).
fn from_wire(wire: Dtype, raw: &[u8]) -> CommResult<Vec<f32>> {
    if wire == Dtype::F32 {
        return Ok(bytes_to_f32(raw));
    }
    crate::decode_bytes_to_f32(wire, raw)
}

fn bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn apply_reduce_slice(dst: &mut [f32], src: &[f32], op: ReduceOp, first: &mut bool) {
    if *first {
        dst.copy_from_slice(src);
        *first = false;
        return;
    }
    match op {
        ReduceOp::Sum => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
        ReduceOp::Max => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = d.max(s);
            }
        }
        ReduceOp::Min => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = d.min(s);
            }
        }
    }
}

impl CollectiveBackend for P2pMesh {
    fn rank(&self, comm: CommId) -> CommResult<u32> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        Ok(self.local_rank)
    }

    fn world_size(&self, comm: CommId) -> CommResult<u32> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        Ok(self.world_size)
    }

    fn all_reduce_f32(&self, comm: CommId, op: ReduceOp, buf: &mut [f32]) -> CommResult<()> {
        self.all_reduce_exact(comm, op, buf, Dtype::F32)
    }

    fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        let w = self.world_size as usize;
        let expected = send.len() * w;
        if recv.len() != expected {
            return Err(CommError::SizeMismatch {
                expected: expected as u64,
                actual: recv.len() as u64,
            });
        }
        let chunk = send.len();
        let my_off = (self.local_rank as usize) * chunk;
        recv[my_off..my_off + chunk].copy_from_slice(send);
        if w <= 1 || chunk == 0 {
            return Ok(());
        }
        match &self.topology {
            CommTopology::Ring { .. } => {
                let (pos, next, prev) = self.ring_neighbors()?;
                let next_link = self.link_for(next)?;
                let prev_link = self.link_for(prev)?;
                let mut tmp = vec![0u8; chunk];
                for step in 0..(w - 1) {
                    let send_rank = self.ring_order[(pos + w - step) % w] as usize;
                    let recv_rank = self.ring_order[(pos + w - 1 - step) % w] as usize;
                    let s_off = send_rank * chunk;
                    let tag = TAG_ALLGATHER.wrapping_add(step as u32);
                    ring_step_exchange(
                        next_link,
                        prev_link,
                        tag,
                        &recv[s_off..s_off + chunk],
                        &mut tmp,
                    )?;
                    let r_off = recv_rank * chunk;
                    recv[r_off..r_off + chunk].copy_from_slice(&tmp);
                }
                Ok(())
            }
            _ => {
                let mut peer_data: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
                std::thread::scope(|scope| -> CommResult<()> {
                    let handles: Vec<_> = self
                        .links
                        .iter()
                        .map(|(&pr, link)| {
                            let l = Arc::clone(link);
                            scope.spawn(move || -> CommResult<(u32, Vec<u8>)> {
                                let mut buf = vec![0u8; chunk];
                                l.exchange_fixed(TAG_ALLGATHER, send, &mut buf)?;
                                Ok((pr, buf))
                            })
                        })
                        .collect();
                    for h in handles {
                        let (pr, data) = h.join().map_err(|_| {
                            CommError::Transport("p2p full-mesh allgather panicked".into())
                        })??;
                        peer_data.insert(pr, data);
                    }
                    Ok(())
                })?;
                for (pr, data) in peer_data {
                    let off = (pr as usize) * chunk;
                    recv[off..off + chunk].copy_from_slice(&data);
                }
                Ok(())
            }
        }
    }

    fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        let w = self.world_size as usize;
        let expected = recv.len() * w;
        if send.len() != expected {
            return Err(CommError::SizeMismatch {
                expected: expected as u64,
                actual: send.len() as u64,
            });
        }
        let mut full = send.to_vec();
        self.all_reduce_f32(comm, op, &mut full)?;
        let chunk = recv.len();
        let off = (self.local_rank as usize) * chunk;
        recv.copy_from_slice(&full[off..off + chunk]);
        Ok(())
    }

    fn send_bytes(&self, comm: CommId, dst_rank: u32, tag: u32, payload: &[u8]) -> CommResult<()> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        self.link_for(dst_rank)?.send_framed(tag, payload)
    }

    fn recv_bytes(&self, comm: CommId, src_rank: u32, tag: u32, dst: &mut [u8]) -> CommResult<()> {
        if comm != self.comm_id {
            return Err(CommError::UnknownChannel(comm));
        }
        let data = self.link_for(src_rank)?.recv_framed(tag)?;
        if data.len() != dst.len() {
            return Err(CommError::SizeMismatch {
                expected: dst.len() as u64,
                actual: data.len() as u64,
            });
        }
        dst.copy_from_slice(&data);
        Ok(())
    }

    fn barrier(&self, comm: CommId) -> CommResult<()> {
        let mut token = [1.0f32; 1];
        let _ = TAG_BARRIER;
        self.all_reduce_f32(comm, ReduceOp::Sum, &mut token)
    }
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, TcpListener};

    use super::*;
    use crate::{CommGroupKind, CommTransportKind};
    use std::time::Instant;

    fn free_loopback_addr() -> String {
        let l = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        l.local_addr().unwrap().to_string()
    }

    fn build_mesh_cfgs(
        comm_id: CommId,
        world: u32,
        topology: CommTopology,
        trunks_per_peer: usize,
        auth: CommAuth,
    ) -> Vec<CommChannelConfig> {
        let addrs: Vec<String> = (0..world).map(|_| free_loopback_addr()).collect();
        (0..world)
            .map(|rank| {
                let peers = (0..world)
                    .filter(|&r| r != rank)
                    .map(|r| {
                        let trunks: Vec<LinkEndpoint> = (0..trunks_per_peer)
                            .map(|t| LinkEndpoint {
                                address: addrs[r as usize].clone(),
                                local_bind: None,
                                rdma_device: None,
                                weight: (t as u16) + 1,
                            })
                            .collect();
                        PeerEndpoint {
                            rank: r,
                            node_id: format!("node-{r}"),
                            address: addrs[r as usize].clone(),
                            device_ordinal: None,
                            trunks,
                        }
                    })
                    .collect();
                CommChannelConfig {
                    id: comm_id,
                    kind: CommGroupKind::Tp,
                    transport: CommTransportKind::Tcp,
                    world_size: world,
                    local_rank: rank,
                    peers,
                    auth: auth.clone(),
                    topology: topology.clone(),
                    listen_addr: Some(addrs[rank as usize].clone()),
                }
            })
            .collect()
    }

    /// One side of each edge comes up 30 s after the other started waiting,
    /// twice the 15 s the dial and accept used to give up at: a late
    /// listener (the dialer retries refused connects) and a late dialer (the
    /// listener keeps accepting). Both meshes form.
    #[test]
    fn a_peer_up_30s_late_is_waited_for_not_failed() {
        let late = Duration::from_secs(30);
        let listener_late =
            build_mesh_cfgs(CommId(70), 2, CommTopology::FullMesh, 2, CommAuth::None);
        let dialer_late = build_mesh_cfgs(CommId(71), 2, CommTopology::FullMesh, 2, CommAuth::None);
        let started = Instant::now();
        let meshes: Vec<CommResult<P2pMesh>> = std::thread::scope(|s| {
            let hs = [
                s.spawn(|| P2pMesh::connect(&listener_late[0], None)),
                s.spawn(|| {
                    std::thread::sleep(late);
                    P2pMesh::connect(&listener_late[1], None)
                }),
                s.spawn(|| {
                    std::thread::sleep(late);
                    P2pMesh::connect(&dialer_late[0], None)
                }),
                s.spawn(|| P2pMesh::connect(&dialer_late[1], None)),
            ];
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(started.elapsed() >= late);
        for (i, m) in meshes.into_iter().enumerate() {
            let m = m.unwrap_or_else(|e| panic!("mesh {i} failed: {e}"));
            assert_eq!(m.connected_peers(), vec![u32::from(i % 2 == 0)]);
        }
    }

    /// A peer that never comes (it died before listening or dialing): the
    /// wait ends on news of its death, with a named error, not a timeout.
    #[test]
    fn a_wait_on_a_dead_peer_ends_on_its_abort_as_disconnected() {
        for side in [0usize, 1] {
            let cfgs = build_mesh_cfgs(
                CommId(72 + side as u32),
                2,
                CommTopology::FullMesh,
                1,
                CommAuth::None,
            );
            let wait = PeerWait::unregistered();
            let started = Instant::now();
            let res = std::thread::scope(|s| {
                let h = s.spawn(|| P2pMesh::connect_waiting(&cfgs[side], None, &wait));
                std::thread::sleep(Duration::from_secs(2));
                wait.abort("peer shard 1 exited");
                h.join().unwrap()
            });
            let err = res.err().expect("the wait must fail once its peer is gone");
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "{:?}",
                started.elapsed()
            );
            assert!(
                matches!(&err, CommError::Disconnected(why) if why.contains("peer shard 1 exited")),
                "side {side}: {err}"
            );
        }
    }

    /// Ranks 0 and 1 enter collectives rank 2 never joins; rank 2 aborts its
    /// mesh instead (a rank faulting out of a step). Both waiters must fail
    /// fast on a healthy TCP link, with no read timeout to rescue them.
    #[test]
    fn a_rank_aborting_mid_collective_fails_its_peers_fast_over_tcp() {
        let comm = CommId(0);
        for topo in [
            CommTopology::FullMesh,
            CommTopology::Ring { order: Vec::new() },
        ] {
            let cfgs = build_mesh_cfgs(comm, 3, topo.clone(), 1, CommAuth::None);
            let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
                let hs: Vec<_> = cfgs
                    .iter()
                    .map(|c| s.spawn(move || P2pMesh::connect(c, None).unwrap()))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let (aborted_at, waits) = std::thread::scope(|s| {
                let hs: Vec<_> = meshes[..2]
                    .iter()
                    .enumerate()
                    .map(|(r, m)| {
                        s.spawn(move || {
                            let mut buf = vec![r as f32; 4096];
                            let res = m.all_reduce_f32(comm, ReduceOp::Sum, &mut buf);
                            // As in a shard: a rank whose step fails aborts its
                            // own mesh too, so the failure cascades (ring
                            // neighbours of the faulted rank wait on this one).
                            if res.is_err() {
                                m.abort("peer step failed");
                            }
                            (res, Instant::now())
                        })
                    })
                    .collect();
                std::thread::sleep(Duration::from_millis(200));
                let at = Instant::now();
                meshes[2].abort("rank 2 fire failed");
                meshes[2].abort("again"); // idempotent
                let out: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
                (at, out)
            });
            assert!(meshes[2].is_aborted());
            for (r, (res, done)) in waits.into_iter().enumerate() {
                assert!(res.is_err(), "{topo:?}: rank {r} must fail, got {res:?}");
                let after = done.saturating_duration_since(aborted_at);
                assert!(
                    after < Duration::from_secs(2),
                    "{topo:?}: rank {r} took {after:?}"
                );
            }
        }
    }

    #[test]
    fn exact_allreduce_sends_bf16_and_sums_as_f32() {
        let comm = CommId(0);
        let topologies = [
            CommTopology::FullMesh,
            CommTopology::Ring {
                order: vec![0, 1, 2],
            },
        ];
        for topology in topologies {
            let cfgs = build_mesh_cfgs(comm, 3, topology, 1, CommAuth::None);
            let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
                let hs: Vec<_> = cfgs
                    .iter()
                    .map(|c| s.spawn(move || P2pMesh::connect(c, None).unwrap()))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            // Values exact in bf16 whose f32 sum is not.
            let rank_vals = |r: usize| -> Vec<f32> {
                (0..300)
                    .map(|i| {
                        f32::from_bits(
                            (0x3f80_0000u32 + ((i * 131 + r * 977) as u32 % 0x7f) * 0x1_0000)
                                & 0xffff_0000,
                        )
                    })
                    .collect()
            };
            let run = |wire: Dtype| -> Vec<Vec<f32>> {
                std::thread::scope(|s| {
                    let hs: Vec<_> = meshes
                        .iter()
                        .enumerate()
                        .map(|(r, m)| {
                            s.spawn(move || {
                                let mut buf = rank_vals(r);
                                m.all_reduce_exact(comm, ReduceOp::Sum, &mut buf, wire)
                                    .unwrap();
                                buf
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                })
            };
            let wide = run(Dtype::F32);
            let narrow = run(Dtype::Bf16);
            let bits = |v: &Vec<Vec<f32>>| -> Vec<Vec<u32>> {
                v.iter()
                    .map(|r| r.iter().map(|x| x.to_bits()).collect())
                    .collect()
            };
            assert_eq!(bits(&wide), bits(&narrow));
        }
    }

    #[test]
    fn full_mesh_small_and_large_allreduce_allgather_broadcast() {
        let comm = CommId(0);
        for world in [2u32, 3, 4] {
            let cfgs = build_mesh_cfgs(comm, world, CommTopology::FullMesh, 1, CommAuth::None);
            let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
                let hs: Vec<_> = cfgs
                    .iter()
                    .map(|c| s.spawn(move || P2pMesh::connect(c, None).unwrap()))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for m in &meshes {
                assert_eq!(m.connected_peers().len(), (world - 1) as usize);
            }

            // Small decode-sized (256 f32 = 1 KiB) + large prefill-sized (20_003 f32 > 64 KiB, non-divisible).
            for len in [256usize, 20_003] {
                let results: Vec<Vec<f32>> = std::thread::scope(|s| {
                    let hs: Vec<_> = meshes
                        .iter()
                        .enumerate()
                        .map(|(r, m)| {
                            s.spawn(move || {
                                let mut buf: Vec<f32> = (0..len)
                                    .map(|i| (r as f32 + 1.0) * 0.25 + (i % 7) as f32)
                                    .collect();
                                m.all_reduce_f32(comm, ReduceOp::Sum, &mut buf).unwrap();
                                buf
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let expected_scale: f32 = (1..=world).map(|r| r as f32 * 0.25).sum();
                for (i, &v) in results[0].iter().enumerate() {
                    let expected = expected_scale + (world as f32) * ((i % 7) as f32);
                    assert!(
                        (v - expected).abs() < 1e-4,
                        "world={world} len={len} i={i}: {v} vs {expected}"
                    );
                }
                for r in 1..results.len() {
                    assert_eq!(
                        results[r], results[0],
                        "full-mesh must be bitwise identical across ranks"
                    );
                }
            }

            // AllGather + Broadcast.
            let gathered: Vec<Vec<u8>> = std::thread::scope(|s| {
                let hs: Vec<_> = meshes
                    .iter()
                    .enumerate()
                    .map(|(r, m)| {
                        s.spawn(move || {
                            let send = vec![(r as u8) + 10; 137];
                            let mut recv = vec![0u8; 137 * world as usize];
                            m.all_gather_bytes(comm, &send, &mut recv).unwrap();
                            recv
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for g in &gathered {
                for r in 0..world as usize {
                    assert!(
                        g[r * 137..(r + 1) * 137]
                            .iter()
                            .all(|&b| b == (r as u8) + 10)
                    );
                }
            }
        }
    }

    #[test]
    fn ring_topology_connects_only_neighbors_and_matches_oracle() {
        let comm = CommId(0);
        // 6-node ring (e.g. 6 Macs with 2 TB5 ports each) with custom order.
        let order = vec![0, 2, 4, 5, 3, 1];
        let cfgs = build_mesh_cfgs(
            comm,
            6,
            CommTopology::Ring {
                order: order.clone(),
            },
            1,
            CommAuth::SharedSecret {
                token_id: "ring-tok".into(),
            },
        );
        let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
            let hs: Vec<_> = cfgs
                .iter()
                .map(|c| s.spawn(move || P2pMesh::connect(c, Some("ring-secret-42")).unwrap()))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // Every node in a 6-node ring MUST open ONLY 2 direct neighbor links (not 5!).
        for m in &meshes {
            assert_eq!(
                m.connected_peers().len(),
                2,
                "6-node ring rank {} opened {:?} instead of 2 neighbors",
                m.local_rank,
                m.connected_peers()
            );
        }

        // Test both small (<16 KiB) and large (>64 KiB, non-multiple of 6) ring AllReduce.
        for len in [128usize, 24_577] {
            let results: Vec<Vec<f32>> = std::thread::scope(|s| {
                let hs: Vec<_> = meshes
                    .iter()
                    .enumerate()
                    .map(|(r, m)| {
                        s.spawn(move || {
                            let mut buf: Vec<f32> = (0..len)
                                .map(|i| (r as f32 + 1.0) * 0.5 + (i % 5) as f32)
                                .collect();
                            m.all_reduce_f32(comm, ReduceOp::Sum, &mut buf).unwrap();
                            buf
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (i, &v) in results[0].iter().enumerate() {
                let expected = 10.5 + 6.0 * ((i % 5) as f32);
                assert!(
                    (v - expected).abs() < 1e-3,
                    "ring len={len} i={i}: {v} vs {expected}"
                );
            }
            for r in 1..6 {
                assert_eq!(
                    results[r], results[0],
                    "ring allreduce must match across all 6 ranks"
                );
            }
        }

        // Ring Broadcast from rank 4.
        let bcast: Vec<Vec<u8>> = std::thread::scope(|s| {
            let hs: Vec<_> = meshes
                .iter()
                .enumerate()
                .map(|(r, m)| {
                    s.spawn(move || {
                        let mut buf = if r == 4 {
                            (0..512).map(|i| (i % 251) as u8).collect()
                        } else {
                            vec![0u8; 512]
                        };
                        m.broadcast_bytes(comm, 4, &mut buf).unwrap();
                        buf
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for r in 0..6 {
            assert_eq!(bcast[r], bcast[4]);
        }
    }

    #[test]
    fn multi_trunk_striping_transfers_large_payloads_bitwise_exact() {
        let comm = CommId(100);
        // 2 ranks connected by 3 weighted trunks (weights 1, 2, 3) striping a 256 KiB payload.
        let cfgs = build_mesh_cfgs(comm, 2, CommTopology::FullMesh, 3, CommAuth::None);
        let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
            let hs: Vec<_> = cfgs
                .iter()
                .map(|c| s.spawn(move || P2pMesh::connect(c, None).unwrap()))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(meshes[0].link_for(1).unwrap().trunk_count(), 3);

        // Framed P2P (PP activation > 64 KiB) across 3 striped trunks.
        let payload: Vec<u8> = (0..(256 * 1024 + 17))
            .map(|i| ((i * 31) % 251) as u8)
            .collect();
        let recv = std::thread::scope(|s| {
            let h = s.spawn(|| meshes[0].send_bytes(comm, 1, 77, &payload).unwrap());
            let got = meshes[1].recv_bytes_vec(comm, 0, 77).unwrap();
            h.join().unwrap();
            got
        });
        assert_eq!(recv, payload);

        // Fixed AllReduce > 64 KiB across 3 striped trunks.
        let len = 40_001usize;
        let (r0, r1) = std::thread::scope(|s| {
            let h = s.spawn(|| {
                let mut b = vec![1.5f32; len];
                meshes[0]
                    .all_reduce_f32(comm, ReduceOp::Sum, &mut b)
                    .unwrap();
                b
            });
            let mut b1 = vec![2.25f32; len];
            meshes[1]
                .all_reduce_f32(comm, ReduceOp::Sum, &mut b1)
                .unwrap();
            (h.join().unwrap(), b1)
        });
        assert_eq!(r0, r1);
        assert!(r0.iter().all(|&v| (v - 3.75).abs() < 1e-6));
    }

    #[test]
    fn concurrent_bidirectional_large_payload_never_deadlocks_on_mesh_and_ring() {
        // 4 MiB exceeds typical Linux/macOS TCP socket send+recv buffers, so any
        // shared read/write mutex on a bidirectional link deadlocks immediately.
        const PAYLOAD_BYTES: usize = 4 * 1024 * 1024 + 13;

        // 1. Same-peer full-duplex on 1-trunk and 2-trunk FullMesh: both ranks
        //    start blocking recv threads BEFORE sending 4 MiB concurrently.
        for trunks in [1usize, 2] {
            let comm = CommId(120 + trunks as u32);
            let cfgs = build_mesh_cfgs(comm, 2, CommTopology::FullMesh, trunks, CommAuth::None);
            let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
                let hs: Vec<_> = cfgs
                    .iter()
                    .map(|c| s.spawn(move || P2pMesh::connect(c, None).unwrap()))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let p0: Vec<u8> = (0..PAYLOAD_BYTES)
                .map(|i| ((i * 17 + 3) % 251) as u8)
                .collect();
            let p1: Vec<u8> = (0..PAYLOAD_BYTES)
                .map(|i| ((i * 29 + 7) % 251) as u8)
                .collect();
            let (got0, got1) = std::thread::scope(|s| {
                let m0 = &meshes[0];
                let m1 = &meshes[1];
                let r0 = s.spawn(move || m0.recv_bytes_vec(comm, 1, 902).unwrap());
                let r1 = s.spawn(move || m1.recv_bytes_vec(comm, 0, 901).unwrap());
                // Ensure both recv threads are already blocked on `reader.lock()`.
                std::thread::sleep(Duration::from_millis(20));
                let s0 = s.spawn(|| m0.send_bytes(comm, 1, 901, &p0).unwrap());
                let s1 = s.spawn(|| m1.send_bytes(comm, 0, 902, &p1).unwrap());
                s0.join().unwrap();
                s1.join().unwrap();
                (r0.join().unwrap(), r1.join().unwrap())
            });
            assert_eq!(got0, p1);
            assert_eq!(got1, p0);
        }

        // 2. 3-node multi-trunk Ring: every rank simultaneously sends & receives
        //    4 MiB in BOTH clockwise and counter-clockwise directions on one channel.
        let comm = CommId(130);
        let cfgs = build_mesh_cfgs(
            comm,
            3,
            CommTopology::Ring { order: Vec::new() },
            2,
            CommAuth::None,
        );
        let meshes: Vec<P2pMesh> = std::thread::scope(|s| {
            let hs: Vec<_> = cfgs
                .iter()
                .map(|c| s.spawn(move || P2pMesh::connect(c, None).unwrap()))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let payloads: Vec<Vec<u8>> = (0..3u8)
            .map(|r| {
                (0..PAYLOAD_BYTES)
                    .map(|i| ((i * 13 + usize::from(r) * 41) % 251) as u8)
                    .collect()
            })
            .collect();

        std::thread::scope(|s| {
            let mut recv_handles = Vec::new();
            for (r, m) in meshes.iter().enumerate() {
                let prev = ((r + 2) % 3) as u32;
                let next = ((r + 1) % 3) as u32;
                recv_handles.push((
                    prev as usize,
                    s.spawn(move || m.recv_bytes_vec(comm, prev, 1001).unwrap()),
                ));
                recv_handles.push((
                    next as usize,
                    s.spawn(move || m.recv_bytes_vec(comm, next, 1002).unwrap()),
                ));
            }
            std::thread::sleep(Duration::from_millis(20));
            let mut send_handles = Vec::new();
            for (r, (m, pay)) in meshes.iter().zip(payloads.iter()).enumerate() {
                let prev = ((r + 2) % 3) as u32;
                let next = ((r + 1) % 3) as u32;
                send_handles.push(s.spawn(move || m.send_bytes(comm, next, 1001, pay).unwrap()));
                send_handles.push(s.spawn(move || m.send_bytes(comm, prev, 1002, pay).unwrap()));
            }
            for h in send_handles {
                h.join().unwrap();
            }
            for (src_idx, h) in recv_handles {
                let got = h.join().unwrap();
                assert_eq!(got, payloads[src_idx]);
            }
        });
    }
}
