//! The collectives and point-to-point channels of an expert-, tensor-, or
//! pipeline-parallel group whose ranks are threads of one process.
//!
//! - [`Exchange`]: synchronous collective barrier (`AllReduce`, `AllGather`,
//!   `Dispatch`, `Combine`) meeting in rank order.
//! - [`P2pPipe`]: FIFO tag-keyed point-to-point channel (`Collective::Send` /
//!   `Collective::Recv`) connecting adjacent pipeline stages.
//! - [`MeshComm`]: per-rank communicator table keyed by [`poem_ir::CommId`]
//!   composing arbitrary `PP x TP x EP` meshes concurrently on CPU threads.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Barrier, Condvar, Mutex};

use poem_ir::CommId;

/// What a rank brings to one collective.
#[derive(Clone, Debug)]
pub enum Post {
    /// A dispatch's tokens: `rows` of them, each token's logical routes
    /// and their weights (empty when the experts read none).
    Tokens {
        rows: usize,
        x: Vec<f32>,
        routes: Vec<i32>,
        weights: Vec<f32>,
    },
    /// A tensor-parallel collective's rows: a term of a sum, or a share of
    /// each row's last axis.
    Floats { rows: usize, v: Vec<f32> },
    /// Full-precision f64 partial sums for `Collective::AllReduce` so TP-sharded
    /// reductions match single-rank accumulation without cancellation drift.
    Floats64 { rows: usize, v: Vec<f64> },
    /// A combine's expert outputs, a row per landed route, with the
    /// landing's origins and local slots.
    Outputs {
        y: Vec<f32>,
        origin: Vec<i32>,
        local: Vec<i32>,
    },
}

/// The meeting point of `world` ranks.
pub struct Exchange {
    world: usize,
    meet: Barrier,
    posts: Mutex<Vec<Option<Arc<Post>>>>,
}

impl Exchange {
    #[must_use]
    pub fn new(world: usize) -> Arc<Exchange> {
        Arc::new(Exchange {
            world,
            meet: Barrier::new(world),
            posts: Mutex::new(vec![None; world]),
        })
    }

    #[must_use]
    pub fn world(&self) -> usize {
        self.world
    }

    /// Posts `post` as `rank`'s and returns every rank's, in rank order,
    /// once every rank has posted. Every rank calls it once a collective.
    pub fn all(&self, rank: usize, post: Post) -> Vec<Arc<Post>> {
        self.posts.lock().expect("the exchange is poisoned")[rank] = Some(Arc::new(post));
        self.meet.wait();
        let all = (self.posts.lock().expect("the exchange is poisoned").iter())
            .map(|p| p.clone().expect("every rank posted before the ranks met"))
            .collect();
        self.meet.wait();
        all
    }
}

/// Typed tensor payload carried across a pipeline [`P2pPipe`] or remote host P2P channel.
#[derive(Clone, Debug)]
pub enum P2pPayload {
    Floats {
        rows: usize,
        width: usize,
        v: Vec<f32>,
    },
    Ints {
        rows: usize,
        width: usize,
        v: Vec<i32>,
    },
}

impl P2pPayload {
    /// Encodes this payload into compact bit-exact little-endian bytes for cross-process P2P.
    #[must_use]
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        match self {
            Self::Floats { rows, width, v } => {
                let mut out = Vec::with_capacity(9 + v.len() * 4);
                out.push(0u8);
                out.extend_from_slice(&(*rows as u32).to_le_bytes());
                out.extend_from_slice(&(*width as u32).to_le_bytes());
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
            Self::Ints { rows, width, v } => {
                let mut out = Vec::with_capacity(9 + v.len() * 4);
                out.push(1u8);
                out.extend_from_slice(&(*rows as u32).to_le_bytes());
                out.extend_from_slice(&(*width as u32).to_le_bytes());
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            }
        }
    }

    /// Decodes bit-exact bytes produced by [`Self::to_wire_bytes`].
    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 9 {
            return Err(format!(
                "P2P wire payload too short ({} bytes)",
                bytes.len()
            ));
        }
        let kind = bytes[0];
        let rows = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
        let width = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
        let body = &bytes[9..];
        if !body.len().is_multiple_of(4) {
            return Err(format!(
                "P2P wire payload misaligned ({} body bytes)",
                body.len()
            ));
        }
        match kind {
            0 => {
                let v = body
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c))
                    .collect();
                Ok(Self::Floats { rows, width, v })
            }
            1 => {
                let v = body
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| i32::from_le_bytes(c))
                    .collect();
                Ok(Self::Ints { rows, width, v })
            }
            other => Err(format!("unknown P2P wire payload kind {other}")),
        }
    }
}

#[derive(Default)]
struct P2pState {
    queues: BTreeMap<u32, VecDeque<P2pPayload>>,
    aborted: Option<String>,
}

/// Thread-safe FIFO tag-keyed point-to-point channel (`Collective::Send` -> `Collective::Recv`)
/// supporting abort propagation when an upstream pipeline stage faults.
#[derive(Default)]
pub struct P2pPipe {
    state: Mutex<P2pState>,
    ready: Condvar,
}

impl P2pPipe {
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Sends `payload` on `tag` (non-blocking), clearing any prior wave abort latch.
    pub fn send(&self, tag: u32, payload: P2pPayload) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        guard.aborted = None;
        guard.queues.entry(tag).or_default().push_back(payload);
        self.ready.notify_all();
    }

    /// Aborts this pipe on upstream stage fault, waking any blocked downstream `recv`.
    pub fn abort(&self, reason: impl Into<String>) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        guard.aborted = Some(reason.into());
        self.ready.notify_all();
    }

    /// Consumes and discards one stale activation from an upstream stage whose wave
    /// faulted on this stage before `recv`, preventing subsequent healthy waves from
    /// reading the faulted wave's payload.
    pub fn discard_one(&self) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        loop {
            for queue in guard.queues.values_mut() {
                if queue.pop_front().is_some() {
                    return;
                }
            }
            if guard.aborted.is_some() {
                guard.aborted = None;
                return;
            }
            guard = self.ready.wait(guard).expect("P2pPipe poisoned");
        }
    }

    /// Non-blocking discard of one queued item (if any) without waiting for a producer.
    pub fn try_discard_one(&self) {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        for queue in guard.queues.values_mut() {
            if queue.pop_front().is_some() {
                return;
            }
        }
        guard.aborted = None;
    }

    /// Receives the next FIFO payload on `tag`, blocking until sent or aborted.
    pub fn recv(&self, tag: u32) -> Result<P2pPayload, String> {
        let mut guard = self.state.lock().expect("P2pPipe poisoned");
        loop {
            if let Some(queue) = guard.queues.get_mut(&tag)
                && let Some(item) = queue.pop_front()
            {
                return Ok(item);
            }
            if let Some(reason) = &guard.aborted {
                return Err(format!("upstream stage aborted P2P pipe: {reason}"));
            }
            guard = self.ready.wait(guard).expect("P2pPipe poisoned");
        }
    }
}

/// One communicator endpoint bound to a [`CommId`] in a [`MeshComm`].
#[derive(Clone)]
pub enum CommEndpoint {
    Collective {
        rank: usize,
        exchange: Arc<Exchange>,
    },
    P2pSend(Arc<P2pPipe>),
    /// 1-to-N fan-out P2P send for asymmetric `tp_s -> tp_{s+1}` pipeline boundaries.
    P2pFanoutSend(Vec<Arc<P2pPipe>>),
    /// Passive non-zero TP sender rank on an asymmetric `tp_s -> tp_{s+1}` boundary.
    P2pNoopSend,
    P2pRecv(Arc<P2pPipe>),
    #[cfg(not(target_arch = "wasm32"))]
    RemoteP2pSend {
        dst_ranks: Vec<u32>,
        client: Arc<Mutex<comm::HostClient>>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    RemoteP2pRecv {
        src_rank: u32,
        client: Arc<Mutex<comm::HostClient>>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    RemoteCollective {
        rank: usize,
        client: Arc<Mutex<comm::HostClient>>,
    },
}

/// Per-rank communicator table for arbitrary `PP x TP x EP` CPU meshes.
#[derive(Clone)]
pub struct MeshComm {
    pub pp_stage: usize,
    pub pp_world: usize,
    pub tp_rank: usize,
    pub tp_world: usize,
    pub ep_rank: usize,
    pub ep_world: usize,
    pub endpoints: BTreeMap<CommId, CommEndpoint>,
    /// Stage `P-1` Rank 0 broadcast pipes for `ControlPlan::Overlay` (`ControlSource::CommRecv`).
    pub control_overlay_sends: Vec<Arc<P2pPipe>>,
    /// Receiving shard pipe for `ControlPlan::Overlay` (`ControlSource::CommRecv`).
    pub control_overlay_recv: Option<Arc<P2pPipe>>,
    /// Cross-process `ControlPlan::Overlay` broadcast endpoints (`(dst_rank, HostClient)`).
    #[cfg(not(target_arch = "wasm32"))]
    pub remote_overlay_sends: Vec<(u32, Arc<Mutex<comm::HostClient>>)>,
    /// Cross-process `ControlPlan::Overlay` receiver (`(src_rank, HostClient)`).
    #[cfg(not(target_arch = "wasm32"))]
    pub remote_overlay_recv: Option<(u32, Arc<Mutex<comm::HostClient>>)>,
}

/// Canonical communicator ID for `Stage P-1 -> Stage 0..P-1` `ControlPlan::Overlay` broadcast.
pub const COMM_CONTROL_OVERLAY: CommId = CommId(200);

impl MeshComm {
    /// Builds a complete `pp x tp x ep` mesh of wired [`MeshComm`] handles, indexed
    /// by `(pp_stage, tp_rank, ep_rank)`.
    ///
    /// Uses canonical communicator IDs matching `poem_compiler::project`:
    /// - `CommId(0)` = intra-stage TP `Exchange(tp)` per `(pp_stage, ep_rank)`
    /// - `CommId(1)` = stage-scoped EP `Exchange(ep)` per `(pp_stage, tp_rank)`
    /// - `CommId(100 + s)` = forward PP `P2pPipe` from `(s, t, e)` -> `(s + 1, t, e)`
    #[must_use]
    pub fn build_grid(
        pp: usize,
        tp: usize,
        ep: usize,
    ) -> BTreeMap<(usize, usize, usize), MeshComm> {
        Self::build_hetero_grid(&vec![tp; pp], ep)
    }

    /// Builds a heterogeneous `PP x TP_s x EP` mesh where each pipeline stage `s`
    /// has its own TP width `tp_per_stage[s]` (e.g. `&[1, 2]` or `&[2, 1]`).
    ///
    /// - Uniform stage boundaries (`tp_s == tp_{s+1}`) wire 1:1 `P2pPipe`s per TP rank.
    /// - Asymmetric stage boundaries (`tp_s != tp_{s+1}`) fan out the replicated boundary
    ///   tensor from `(s, 0, e)` to every `(s + 1, r, e)`, while `(s, t > 0, e)` are
    ///   passive `P2pNoopSend` endpoints.
    #[must_use]
    pub fn build_hetero_grid(
        tp_per_stage: &[usize],
        ep: usize,
    ) -> BTreeMap<(usize, usize, usize), MeshComm> {
        let pp = tp_per_stage.len();
        let mut tp_exchanges: BTreeMap<(usize, usize), Arc<Exchange>> = BTreeMap::new();
        for (s, &tp_s) in tp_per_stage.iter().enumerate() {
            for e in 0..ep {
                tp_exchanges.insert((s, e), Exchange::new(tp_s));
            }
        }

        let mut ep_exchanges: BTreeMap<(usize, usize), Arc<Exchange>> = BTreeMap::new();
        for (s, &tp_s) in tp_per_stage.iter().enumerate() {
            for t in 0..tp_s {
                ep_exchanges.insert((s, t), Exchange::new(ep));
            }
        }

        // Pipes indexed by (src_stage, dst_tp_rank, ep_rank).
        let mut pp_pipes: BTreeMap<(usize, usize, usize), Arc<P2pPipe>> = BTreeMap::new();
        for s in 0..pp.saturating_sub(1) {
            let tp_next = tp_per_stage[s + 1];
            for r in 0..tp_next {
                for e in 0..ep {
                    pp_pipes.insert((s, r, e), P2pPipe::new());
                }
            }
        }

        let mut overlay_pipes: BTreeMap<(usize, usize, usize), Arc<P2pPipe>> = BTreeMap::new();
        for (s, &tp_s) in tp_per_stage.iter().enumerate() {
            for t in 0..tp_s {
                for e in 0..ep {
                    if !(s + 1 == pp && t == 0) {
                        overlay_pipes.insert((s, t, e), P2pPipe::new());
                    }
                }
            }
        }

        let mut grid = BTreeMap::new();
        for (s, &tp_s) in tp_per_stage.iter().enumerate() {
            for t in 0..tp_s {
                for e in 0..ep {
                    let mut endpoints = BTreeMap::new();
                    if tp_s > 1 {
                        endpoints.insert(
                            CommId::DEFAULT_TP,
                            CommEndpoint::Collective {
                                rank: t,
                                exchange: Arc::clone(&tp_exchanges[&(s, e)]),
                            },
                        );
                    }
                    if ep > 1 {
                        endpoints.insert(
                            CommId(1),
                            CommEndpoint::Collective {
                                rank: e,
                                exchange: Arc::clone(&ep_exchanges[&(s, t)]),
                            },
                        );
                    }
                    if s > 0 {
                        let pipe = Arc::clone(&pp_pipes[&(s - 1, t, e)]);
                        endpoints.insert(CommId(100 + (s - 1) as u32), CommEndpoint::P2pRecv(pipe));
                    }
                    if s + 1 < pp {
                        let tp_next = tp_per_stage[s + 1];
                        let send_ep = if tp_s == tp_next {
                            CommEndpoint::P2pSend(Arc::clone(&pp_pipes[&(s, t, e)]))
                        } else if t == 0 {
                            let fanout = (0..tp_next)
                                .map(|r| Arc::clone(&pp_pipes[&(s, r, e)]))
                                .collect();
                            CommEndpoint::P2pFanoutSend(fanout)
                        } else {
                            CommEndpoint::P2pNoopSend
                        };
                        endpoints.insert(CommId(100 + s as u32), send_ep);
                    }
                    let control_overlay_sends = if s + 1 == pp && t == 0 {
                        overlay_pipes
                            .iter()
                            .filter(|((_, _, pe), _)| *pe == e)
                            .map(|(_, pipe)| Arc::clone(pipe))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let control_overlay_recv = overlay_pipes.get(&(s, t, e)).cloned();
                    grid.insert(
                        (s, t, e),
                        MeshComm {
                            pp_stage: s,
                            pp_world: pp,
                            tp_rank: t,
                            tp_world: tp_s,
                            ep_rank: e,
                            ep_world: ep,
                            endpoints,
                            control_overlay_sends,
                            control_overlay_recv,
                            #[cfg(not(target_arch = "wasm32"))]
                            remote_overlay_sends: Vec::new(),
                            #[cfg(not(target_arch = "wasm32"))]
                            remote_overlay_recv: None,
                        },
                    );
                }
            }
        }
        grid
    }

    /// Broadcasts `ControlPlan::Overlay` masked device-fed tokens from Stage `P-1` Rank 0
    /// to all peer shards on `wave_slot`.
    pub fn send_control_overlay(&self, wave_slot: u32, tokens: &[u32]) {
        let payload = P2pPayload::Ints {
            rows: tokens.len(),
            width: 1,
            v: tokens.iter().map(|&t| t as i32).collect(),
        };
        for pipe in &self.control_overlay_sends {
            pipe.send(wave_slot, payload.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !self.remote_overlay_sends.is_empty() {
            use comm::CollectiveBackend;
            let bytes = payload.to_wire_bytes();
            for (dst_rank, client) in &self.remote_overlay_sends {
                if let Ok(guard) = client.lock() {
                    let _ = guard.send_bytes(COMM_CONTROL_OVERLAY, *dst_rank, wave_slot, &bytes);
                }
            }
        }
    }

    /// Receives `ControlPlan::Overlay` masked device-fed tokens on a non-Eta peer shard.
    pub fn recv_control_overlay(&self, wave_slot: u32) -> Result<Vec<u32>, String> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((src_rank, client)) = &self.remote_overlay_recv {
            let bytes = client
                .lock()
                .map_err(|_| "remote overlay client mutex poisoned".to_string())?
                .recv_bytes_vec(COMM_CONTROL_OVERLAY, *src_rank, wave_slot)
                .map_err(|e| format!("remote ControlPlan::Overlay recv: {e}"))?;
            return match P2pPayload::from_wire_bytes(&bytes)? {
                P2pPayload::Ints { v, .. } => Ok(v.into_iter().map(|t| t as u32).collect()),
                other => Err(format!(
                    "unexpected remote ControlPlan::Overlay payload: {other:?}"
                )),
            };
        }
        let Some(pipe) = &self.control_overlay_recv else {
            return Err("rank has no ControlPlan::Overlay receiver pipe".into());
        };
        match pipe.recv(wave_slot)? {
            P2pPayload::Ints { v, .. } => Ok(v.into_iter().map(|t| t as u32).collect()),
            other => Err(format!(
                "unexpected ControlPlan::Overlay payload: {other:?}"
            )),
        }
    }

    /// Builds a [`MeshComm`] backed by cross-process [`comm::HostClient`] connections
    /// described in `comm_cfg` (TCP or UDS+SHM).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_comm_config(
        coord: engine::wire::ShardCoord,
        comm_cfg: &comm::CommConfig,
        auth_token: Option<&str>,
    ) -> Result<Self, String> {
        use std::net::SocketAddr;
        #[cfg(unix)]
        use std::path::PathBuf;

        let mut endpoints = BTreeMap::new();
        let mut remote_overlay_sends = Vec::new();
        let mut remote_overlay_recv = None;
        for ch in &comm_cfg.channels {
            if matches!(ch.kind, comm::CommGroupKind::PpEdge { .. }) && ch.peers.is_empty() {
                endpoints.insert(ch.id, CommEndpoint::P2pNoopSend);
                continue;
            }
            let addr_str = ch
                .peers
                .first()
                .map(|p| p.address.as_str())
                .ok_or_else(|| format!("comm channel {:?} missing coordinator endpoint", ch.id))?;
            let transport_addr = match ch.transport {
                comm::CommTransportKind::Tcp => {
                    let sock: SocketAddr = addr_str
                        .parse()
                        .map_err(|e| format!("invalid TCP comm address {addr_str:?}: {e}"))?;
                    comm::TransportAddr::Tcp(sock)
                }
                #[cfg(unix)]
                comm::CommTransportKind::Shm => {
                    let sock = addr_str.strip_prefix("unix://").unwrap_or(addr_str);
                    let sock = sock.split_once('|').map_or(sock, |(s, _)| s);
                    comm::TransportAddr::Uds(PathBuf::from(sock))
                }
                other => {
                    return Err(format!(
                        "unsupported cross-process CPU comm transport {other:?}"
                    ));
                }
            };
            let mut hs = comm::CommHandshake::new(ch.id, ch.local_rank, ch.world_size);
            if let Some(tok) = auth_token {
                hs.credential = Some(tok.to_string());
            }
            let client = comm::HostClient::connect(&transport_addr, hs)
                .map_err(|e| format!("connect comm channel {:?} at {addr_str}: {e}", ch.id))?;
            let client = Arc::new(Mutex::new(client));
            match ch.kind {
                comm::CommGroupKind::PpEdge {
                    src_stage,
                    dst_stage,
                } => {
                    if coord.pp_stage == src_stage {
                        let dst_ranks = (1..ch.world_size.max(2)).collect();
                        endpoints.insert(ch.id, CommEndpoint::RemoteP2pSend { dst_ranks, client });
                    } else if coord.pp_stage == dst_stage {
                        endpoints.insert(
                            ch.id,
                            CommEndpoint::RemoteP2pRecv {
                                src_rank: 0,
                                client,
                            },
                        );
                    }
                }
                comm::CommGroupKind::Tp | comm::CommGroupKind::Ep { .. } => {
                    endpoints.insert(
                        ch.id,
                        CommEndpoint::RemoteCollective {
                            rank: ch.local_rank as usize,
                            client,
                        },
                    );
                }
                comm::CommGroupKind::OverlayFeedback => {
                    if coord.owns_eta() {
                        for peer in &ch.peers {
                            if peer.rank != ch.local_rank {
                                remote_overlay_sends.push((peer.rank, Arc::clone(&client)));
                            }
                        }
                    } else if let Some(src) = ch.peers.first() {
                        remote_overlay_recv = Some((src.rank, client));
                    }
                }
                _ => {}
            }
        }
        Ok(Self {
            pp_stage: coord.pp_stage as usize,
            pp_world: coord.pp_size as usize,
            tp_rank: coord.tp_rank as usize,
            tp_world: coord.tp_size as usize,
            ep_rank: coord.ep_rank as usize,
            ep_world: coord.ep_size as usize,
            endpoints,
            control_overlay_sends: Vec::new(),
            control_overlay_recv: None,
            remote_overlay_sends,
            remote_overlay_recv,
        })
    }

    /// Sends a P2P payload over either an in-process [`P2pPipe`] or cross-process [`comm::HostClient`].
    pub fn send_p2p(&self, comm: CommId, tag: u32, payload: P2pPayload) -> Result<(), String> {
        match self.endpoints.get(&comm) {
            Some(CommEndpoint::P2pSend(pipe)) => {
                pipe.send(tag, payload);
                Ok(())
            }
            Some(CommEndpoint::P2pFanoutSend(pipes)) => {
                for pipe in pipes {
                    pipe.send(tag, payload.clone());
                }
                Ok(())
            }
            Some(CommEndpoint::P2pNoopSend) => Ok(()),
            #[cfg(not(target_arch = "wasm32"))]
            Some(CommEndpoint::RemoteP2pSend { dst_ranks, client }) => {
                use comm::CollectiveBackend;
                let bytes = payload.to_wire_bytes();
                let guard = client
                    .lock()
                    .map_err(|_| "remote P2P client mutex poisoned".to_string())?;
                for &dst_rank in dst_ranks {
                    guard.send_bytes(comm, dst_rank, tag, &bytes).map_err(|e| {
                        format!("remote P2P send on {comm:?} -> rank {dst_rank}: {e}")
                    })?;
                }
                Ok(())
            }
            _ => Err(format!("Collective::Send on {comm:?} has no P2P send pipe")),
        }
    }

    /// Receives a P2P payload from either an in-process [`P2pPipe`] or cross-process [`comm::HostClient`].
    pub fn recv_p2p(&self, comm: CommId, tag: u32) -> Result<P2pPayload, String> {
        match self.endpoints.get(&comm) {
            Some(CommEndpoint::P2pRecv(pipe)) => pipe.recv(tag),
            #[cfg(not(target_arch = "wasm32"))]
            Some(CommEndpoint::RemoteP2pRecv { src_rank, client }) => {
                let bytes = client
                    .lock()
                    .map_err(|_| "remote P2P client mutex poisoned".to_string())?
                    .recv_bytes_vec(comm, *src_rank, tag)
                    .map_err(|e| format!("remote P2P recv on {comm:?}: {e}"))?;
                P2pPayload::from_wire_bytes(&bytes)
            }
            _ => Err(format!("Collective::Recv on {comm:?} has no P2P recv pipe")),
        }
    }

    /// Looks up a remote collective client if `comm` is bound to cross-process transport.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn remote_collective(
        &self,
        comm: CommId,
    ) -> Option<(usize, &Arc<Mutex<comm::HostClient>>)> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::RemoteCollective { rank, client } => Some((*rank, client)),
            _ => None,
        }
    }

    /// Looks up a collective endpoint by `comm`.
    #[must_use]
    pub fn collective(&self, comm: CommId) -> Option<(usize, &Arc<Exchange>)> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::Collective { rank, exchange } => Some((*rank, exchange)),
            _ => None,
        }
    }

    /// Looks up a P2P send pipe by `comm`.
    #[must_use]
    pub fn p2p_send(&self, comm: CommId) -> Option<&Arc<P2pPipe>> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::P2pSend(pipe) => Some(pipe),
            _ => None,
        }
    }

    /// Looks up a P2P recv pipe by `comm`.
    #[must_use]
    pub fn p2p_recv(&self, comm: CommId) -> Option<&Arc<P2pPipe>> {
        match self.endpoints.get(&comm)? {
            CommEndpoint::P2pRecv(pipe) => Some(pipe),
            _ => None,
        }
    }

    /// Aborts all outgoing P2P pipes owned by this rank when a mid-stage fault occurs,
    /// and discards any stale activation from the faulted wave on incoming P2P pipes.
    pub fn abort_outgoing(&self, reason: &str) {
        for ep in self.endpoints.values() {
            if let CommEndpoint::P2pSend(pipe) = ep {
                pipe.abort(reason);
            }
        }
        for ep in self.endpoints.values() {
            if let CommEndpoint::P2pRecv(pipe) = ep {
                pipe.discard_one();
            }
        }
        for pipe in &self.control_overlay_sends {
            pipe.abort(reason);
        }
        if let Some(pipe) = &self.control_overlay_recv {
            pipe.try_discard_one();
        }
    }
}
