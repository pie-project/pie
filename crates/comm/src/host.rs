//! Cross-process UDS and TCP host collective, P2P, and stage-scoped EP
//! rendezvous coordinator + client (Rev 7 §3.4).

use std::collections::{BTreeMap, VecDeque};
#[cfg(unix)]
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use poem_ir::CommId;
use serde::{Deserialize, Serialize};

use crate::handshake::{CommHandshake, HandshakePolicy, verify_handshake};
use crate::rendezvous::{
    EpRendezvousClient, EpRendezvousConfig, RendezvousDecision, StageRendezvous,
};
use crate::{CollectiveBackend, CommError, CommResult, HostCollective, ReduceOp};

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_RETAINED_RDV_EPOCHS: usize = 16;

/// Transport address for a [`HostCoordinator`] / [`HostClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportAddr {
    Tcp(SocketAddr),
    #[cfg(unix)]
    Uds(PathBuf),
}

enum Stream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Uds(UnixStream),
}

impl Stream {
    fn write_frame<T: Serialize>(&mut self, msg: &T) -> CommResult<()> {
        let payload =
            rmp_serde::to_vec(msg).map_err(|e| CommError::Transport(format!("encode: {e}")))?;
        let len = u32::try_from(payload.len())
            .map_err(|_| CommError::Transport("frame too large".into()))?;
        self.write_all(&len.to_le_bytes())?;
        self.write_all(&payload)
    }

    fn read_frame<T: for<'de> Deserialize<'de>>(&mut self) -> CommResult<T> {
        let mut hdr = [0u8; 4];
        self.read_exact(&mut hdr)?;
        let len = u32::from_le_bytes(hdr) as usize;
        if len > MAX_FRAME_BYTES {
            return Err(CommError::Transport(format!(
                "frame length {len} exceeds {MAX_FRAME_BYTES}"
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact(&mut buf)?;
        rmp_serde::from_slice(&buf).map_err(|e| CommError::Transport(format!("decode: {e}")))
    }

    fn write_all(&mut self, bytes: &[u8]) -> CommResult<()> {
        let r = match self {
            Stream::Tcp(s) => s.write_all(bytes),
            #[cfg(unix)]
            Stream::Uds(s) => s.write_all(bytes),
        };
        r.map_err(|e| CommError::Disconnected(format!("write failed: {e}")))
    }

    fn read_exact(&mut self, bytes: &mut [u8]) -> CommResult<()> {
        let r = match self {
            Stream::Tcp(s) => s.read_exact(bytes),
            #[cfg(unix)]
            Stream::Uds(s) => s.read_exact(bytes),
        };
        r.map_err(|e| CommError::Disconnected(format!("read EOF/error: {e}")))
    }

    fn try_clone(&self) -> CommResult<Self> {
        match self {
            Stream::Tcp(s) => s.try_clone().map(Stream::Tcp),
            #[cfg(unix)]
            Stream::Uds(s) => s.try_clone().map(Stream::Uds),
        }
        .map_err(|e| CommError::Transport(format!("stream try_clone: {e}")))
    }

    fn shutdown_both(&self) {
        match self {
            Stream::Tcp(s) => {
                let _ = s.shutdown(Shutdown::Both);
            }
            #[cfg(unix)]
            Stream::Uds(s) => {
                let _ = s.shutdown(Shutdown::Both);
            }
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum WireReq {
    AllReduceU64 {
        op: ReduceOp,
        value: u64,
    },
    AllGatherU64 {
        value: u64,
    },
    AllReduceF32 {
        op: ReduceOp,
        data: Vec<f32>,
    },
    AllGatherBytes {
        data: Vec<u8>,
    },
    ReduceScatterF32 {
        op: ReduceOp,
        data: Vec<f32>,
    },
    SendBytes {
        dst_rank: u32,
        tag: u32,
        data: Vec<u8>,
    },
    RecvBytes {
        src_rank: u32,
        tag: u32,
    },
    Barrier,
    EpAnnounce {
        is_busy: bool,
    },
    EpArrive {
        local_tokens: u32,
    },
    WatchFault,
    Close,
}

#[derive(Debug, Serialize, Deserialize)]
enum WireResp {
    HandshakeOk,
    U64(u64),
    U64Vec(Vec<u64>),
    F32Vec(Vec<f32>),
    Bytes(Vec<u8>),
    Unit,
    Rendezvous(RendezvousDecision),
    Err(CommError),
}

/// Refcounted barrier epoch: evicts completed entries once every participating rank reads
/// its result, and broadcasts errors to all waiting sibling ranks.
struct BarrierEpoch<In, Out> {
    epoch: u64,
    posts: BTreeMap<u32, In>,
    completed: BTreeMap<u64, (CommResult<Out>, u32)>,
}

impl<In, Out> Default for BarrierEpoch<In, Out> {
    fn default() -> Self {
        Self {
            epoch: 0,
            posts: BTreeMap::new(),
            completed: BTreeMap::new(),
        }
    }
}

struct RendezvousState {
    machine: StageRendezvous,
    first_arrival: Option<Instant>,
    completed: BTreeMap<u64, RendezvousDecision>,
}

impl RendezvousState {
    fn record_completed(&mut self, dec: RendezvousDecision) {
        self.completed.insert(dec.step_seq, dec);
        while self.completed.len() > MAX_RETAINED_RDV_EPOCHS {
            if let Some(&oldest) = self.completed.keys().next() {
                self.completed.remove(&oldest);
            }
        }
    }
}

struct CoordState {
    world_size: u32,
    faulted: Option<String>,
    u64_reduce: BarrierEpoch<(ReduceOp, u64), u64>,
    u64_gather: BarrierEpoch<u64, Vec<u64>>,
    f32_reduce: BarrierEpoch<(ReduceOp, Vec<f32>), Vec<f32>>,
    bytes_gather: BarrierEpoch<Vec<u8>, Vec<u8>>,
    f32_rs: BarrierEpoch<(ReduceOp, Vec<f32>), (usize, Vec<f32>)>,
    barrier: BarrierEpoch<(), ()>,
    p2p: BTreeMap<(u32, u32, u32), VecDeque<Vec<u8>>>,
    rendezvous: Option<RendezvousState>,
    /// Persistent fault-watcher streams (TCP or UDS) notified and closed immediately
    /// when any peer disconnects or the coordinator aborts.
    watchers: Vec<(u32, Stream)>,
}

impl CoordState {
    fn new(world_size: u32, ep_cfg: Option<EpRendezvousConfig>) -> CommResult<Self> {
        let rendezvous = ep_cfg
            .map(|cfg| {
                Ok::<_, CommError>(RendezvousState {
                    machine: StageRendezvous::new(cfg)?,
                    first_arrival: None,
                    completed: BTreeMap::new(),
                })
            })
            .transpose()?;
        Ok(Self {
            world_size,
            faulted: None,
            u64_reduce: BarrierEpoch::default(),
            u64_gather: BarrierEpoch::default(),
            f32_reduce: BarrierEpoch::default(),
            bytes_gather: BarrierEpoch::default(),
            f32_rs: BarrierEpoch::default(),
            barrier: BarrierEpoch::default(),
            p2p: BTreeMap::new(),
            rendezvous,
            watchers: Vec::new(),
        })
    }

    fn check_fault(&self) -> CommResult<()> {
        match &self.faulted {
            Some(reason) => Err(CommError::Disconnected(reason.clone())),
            None => Ok(()),
        }
    }
}

struct CoordShared {
    policy: HandshakePolicy,
    state: Mutex<CoordState>,
    cv: Condvar,
    shutdown: AtomicBool,
}

impl CoordShared {
    fn mark_peer_disconnected(&self, rank: u32, detail: &str) {
        let (reason, watchers) = {
            let mut st = self.state.lock().expect("comm lock poisoned");
            if st.faulted.is_none() {
                st.faulted = Some(format!("peer rank {rank} disconnected: {detail}"));
                self.cv.notify_all();
            }
            let reason = st.faulted.clone().unwrap_or_default();
            (reason, std::mem::take(&mut st.watchers))
        };
        for (_, mut s) in watchers {
            let _ = s.write_frame(&WireResp::Err(CommError::Disconnected(reason.clone())));
            s.shutdown_both();
        }
    }
}

fn barrier_round<In, Out: Clone>(
    shared: &CoordShared,
    rank: u32,
    input: In,
    select: impl Fn(&mut CoordState) -> &mut BarrierEpoch<In, Out>,
    combine: impl FnOnce(u32, &BTreeMap<u32, In>) -> CommResult<Out>,
) -> CommResult<Out> {
    let mut st = shared.state.lock().expect("comm lock poisoned");
    st.check_fault()?;
    let world = st.world_size;
    let slot = select(&mut st);
    let epoch = slot.epoch;
    slot.posts.insert(rank, input);
    if slot.posts.len() == world as usize {
        let outcome = combine(world, &slot.posts);
        slot.posts.clear();
        slot.epoch += 1;
        if world > 1 {
            slot.completed.insert(epoch, (outcome.clone(), world - 1));
        }
        shared.cv.notify_all();
        return outcome;
    }
    loop {
        st.check_fault()?;
        let slot = select(&mut st);
        if let Some((res, remaining)) = slot.completed.get_mut(&epoch) {
            let out = res.clone();
            *remaining -= 1;
            if *remaining == 0 {
                slot.completed.remove(&epoch);
            }
            return out;
        }
        st = shared.cv.wait(st).expect("comm lock poisoned");
    }
}

fn reduce_f32_vecs(
    world: u32,
    op: ReduceOp,
    posts: &BTreeMap<u32, (ReduceOp, Vec<f32>)>,
) -> CommResult<Vec<f32>> {
    let len = posts[&0].1.len();
    let mut acc = vec![
        match op {
            ReduceOp::Sum => 0.0,
            ReduceOp::Max => f32::NEG_INFINITY,
            ReduceOp::Min => f32::INFINITY,
        };
        len
    ];
    for r in 0..world {
        let (_, v) = &posts[&r];
        if v.len() != len {
            return Err(CommError::SizeMismatch {
                expected: len as u64,
                actual: v.len() as u64,
            });
        }
        for (a, &x) in acc.iter_mut().zip(v.iter()) {
            *a = match op {
                ReduceOp::Sum => *a + x,
                ReduceOp::Max => a.max(x),
                ReduceOp::Min => a.min(x),
            };
        }
    }
    Ok(acc)
}

/// Multi-rank host collective, P2P, and stage-scoped EP rendezvous coordinator over UDS or TCP.
pub struct HostCoordinator {
    addr: TransportAddr,
    shared: Arc<CoordShared>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

impl HostCoordinator {
    pub fn bind_tcp(
        bind_addr: SocketAddr,
        policy: HandshakePolicy,
        ep_rendezvous: Option<EpRendezvousConfig>,
    ) -> CommResult<Self> {
        let listener = TcpListener::bind(bind_addr)
            .map_err(|e| CommError::Transport(format!("tcp bind {bind_addr}: {e}")))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| CommError::Transport(format!("set_nonblocking: {e}")))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| CommError::Transport(format!("local_addr: {e}")))?;
        Self::spawn_with_listener(
            TransportAddr::Tcp(local_addr),
            policy,
            ep_rendezvous,
            "pie-comm-tcp-coord",
            move || {
                listener.accept().map(|(s, _)| {
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_nodelay(true);
                    Stream::Tcp(s)
                })
            },
        )
    }

    #[cfg(unix)]
    pub fn bind_uds(
        socket_path: impl AsRef<Path>,
        policy: HandshakePolicy,
        ep_rendezvous: Option<EpRendezvousConfig>,
    ) -> CommResult<Self> {
        let socket_path = socket_path.as_ref().to_path_buf();
        if let Some(parent) = socket_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| CommError::Transport(format!("mkdir uds parent: {e}")))?;
        }
        let _ = fs::remove_file(&socket_path);
        let listener = UnixListener::bind(&socket_path)
            .map_err(|e| CommError::Transport(format!("uds bind: {e}")))?;
        fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
            .map_err(|e| CommError::Transport(format!("chmod 0600 uds: {e}")))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| CommError::Transport(format!("set_nonblocking: {e}")))?;
        Self::spawn_with_listener(
            TransportAddr::Uds(socket_path),
            policy,
            ep_rendezvous,
            "pie-comm-uds-coord",
            move || {
                listener.accept().map(|(s, _)| {
                    let _ = s.set_nonblocking(false);
                    Stream::Uds(s)
                })
            },
        )
    }

    fn spawn_with_listener(
        addr: TransportAddr,
        policy: HandshakePolicy,
        ep_rendezvous: Option<EpRendezvousConfig>,
        thread_name: &str,
        mut accept: impl FnMut() -> std::io::Result<Stream> + Send + 'static,
    ) -> CommResult<Self> {
        let shared = Arc::new(CoordShared {
            state: Mutex::new(CoordState::new(policy.expected_world_size, ep_rendezvous)?),
            policy,
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });
        let s_bg = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || {
                while !s_bg.shutdown.load(Ordering::Acquire) {
                    match accept() {
                        Ok(stream) => {
                            let s = Arc::clone(&s_bg);
                            let _ = std::thread::Builder::new()
                                .name("pie-comm-peer".into())
                                .spawn(move || handle_peer(stream, s));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1))
                        }
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| CommError::Transport(format!("spawn coord: {e}")))?;
        Ok(Self {
            addr,
            shared,
            accept_thread: Some(handle),
        })
    }

    #[must_use]
    pub fn addr(&self) -> &TransportAddr {
        &self.addr
    }

    #[must_use]
    pub fn fault_reason(&self) -> Option<String> {
        self.shared
            .state
            .lock()
            .expect("comm lock poisoned")
            .faulted
            .clone()
    }

    pub fn abort(&self, reason: &str) {
        self.shared.mark_peer_disconnected(u32::MAX, reason);
    }
}

impl Drop for HostCoordinator {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        let watchers = {
            let mut st = self.shared.state.lock().expect("comm lock poisoned");
            if st.faulted.is_none() {
                st.faulted = Some("coordinator shutting down".into());
            }
            self.shared.cv.notify_all();
            std::mem::take(&mut st.watchers)
        };
        for (_, s) in watchers {
            s.shutdown_both();
        }
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        if let TransportAddr::Uds(socket_path) = &self.addr {
            let _ = fs::remove_file(socket_path);
            if let Some(parent) = socket_path.parent() {
                let _ = fs::remove_dir(parent);
            }
        }
    }
}

fn handle_peer(mut stream: Stream, shared: Arc<CoordShared>) {
    let Ok(handshake) = stream.read_frame::<CommHandshake>() else {
        return;
    };
    if let Err(err) = verify_handshake(&shared.policy, &handshake) {
        let _ = stream.write_frame(&WireResp::Err(err));
        return;
    }
    if stream.write_frame(&WireResp::HandshakeOk).is_err() {
        return;
    }
    let rank = handshake.rank;
    loop {
        let req = match stream.read_frame::<WireReq>() {
            Ok(r) => r,
            Err(e) => {
                if !shared.shutdown.load(Ordering::Acquire) {
                    shared.mark_peer_disconnected(rank, &e.to_string());
                }
                return;
            }
        };
        if matches!(req, WireReq::Close) {
            {
                let mut st = shared.state.lock().expect("comm lock poisoned");
                st.watchers.retain(|(r, _)| *r != rank);
            }
            let _ = stream.write_frame(&WireResp::Unit);
            return;
        }
        if matches!(req, WireReq::WatchFault) {
            let faulted_now = {
                let mut st = shared.state.lock().expect("comm lock poisoned");
                if let Some(reason) = st.faulted.clone() {
                    Some(reason)
                } else if shared.shutdown.load(Ordering::Acquire) {
                    Some("coordinator shutting down".into())
                } else {
                    if let Ok(cloned) = stream.try_clone() {
                        st.watchers.push((rank, cloned));
                    }
                    None
                }
            };
            if let Some(reason) = faulted_now {
                let _ = stream.write_frame(&WireResp::Err(CommError::Disconnected(reason)));
                return;
            }
            // Keep reading on this connection so peer death delivers immediate EOF.
            continue;
        }
        let resp = dispatch_req(&shared, rank, req).unwrap_or_else(WireResp::Err);
        if stream.write_frame(&resp).is_err() {
            if !shared.shutdown.load(Ordering::Acquire) {
                shared.mark_peer_disconnected(rank, "reply write failed");
            }
            return;
        }
    }
}

fn dispatch_req(shared: &CoordShared, rank: u32, req: WireReq) -> CommResult<WireResp> {
    match req {
        WireReq::AllReduceU64 { op, value } => Ok(WireResp::U64(barrier_round(
            shared,
            rank,
            (op, value),
            |st| &mut st.u64_reduce,
            |_, posts| {
                let mut acc = match op {
                    ReduceOp::Sum | ReduceOp::Max => 0u64,
                    ReduceOp::Min => u64::MAX,
                };
                for &(_, v) in posts.values() {
                    acc = match op {
                        ReduceOp::Sum => acc.wrapping_add(v),
                        ReduceOp::Max => acc.max(v),
                        ReduceOp::Min => acc.min(v),
                    };
                }
                Ok(acc)
            },
        )?)),
        WireReq::AllGatherU64 { value } => Ok(WireResp::U64Vec(barrier_round(
            shared,
            rank,
            value,
            |st| &mut st.u64_gather,
            |world, posts| Ok((0..world).map(|r| posts[&r]).collect()),
        )?)),
        WireReq::AllReduceF32 { op, data } => Ok(WireResp::F32Vec(barrier_round(
            shared,
            rank,
            (op, data),
            |st| &mut st.f32_reduce,
            |world, posts| reduce_f32_vecs(world, op, posts),
        )?)),
        WireReq::AllGatherBytes { data } => Ok(WireResp::Bytes(barrier_round(
            shared,
            rank,
            data,
            |st| &mut st.bytes_gather,
            |world, posts| {
                let mut out = Vec::new();
                for r in 0..world {
                    out.extend_from_slice(&posts[&r]);
                }
                Ok(out)
            },
        )?)),
        WireReq::ReduceScatterF32 { op, data } => {
            let (chunk, full) = barrier_round(
                shared,
                rank,
                (op, data),
                |st| &mut st.f32_rs,
                |world, posts| {
                    let (w, len) = (world as usize, posts[&0].1.len());
                    if !len.is_multiple_of(w) {
                        return Err(CommError::SizeMismatch {
                            expected: (len / w * w) as u64,
                            actual: len as u64,
                        });
                    }
                    Ok((len / w, reduce_f32_vecs(world, op, posts)?))
                },
            )?;
            let start = (rank as usize) * chunk;
            Ok(WireResp::F32Vec(full[start..start + chunk].to_vec()))
        }
        WireReq::SendBytes {
            dst_rank,
            tag,
            data,
        } => {
            let mut st = shared.state.lock().expect("comm lock poisoned");
            st.check_fault()?;
            st.p2p
                .entry((rank, dst_rank, tag))
                .or_default()
                .push_back(data);
            shared.cv.notify_all();
            Ok(WireResp::Unit)
        }
        WireReq::RecvBytes { src_rank, tag } => {
            let mut st = shared.state.lock().expect("comm lock poisoned");
            loop {
                st.check_fault()?;
                if let Some(q) = st.p2p.get_mut(&(src_rank, rank, tag))
                    && let Some(item) = q.pop_front()
                {
                    return Ok(WireResp::Bytes(item));
                }
                st = shared.cv.wait(st).expect("comm lock poisoned");
            }
        }
        WireReq::Barrier => {
            barrier_round(shared, rank, (), |st| &mut st.barrier, |_, _| Ok(()))?;
            Ok(WireResp::Unit)
        }
        WireReq::EpAnnounce { is_busy } => {
            let mut st = shared.state.lock().expect("comm lock poisoned");
            st.check_fault()?;
            let rdv = st
                .rendezvous
                .as_mut()
                .ok_or_else(|| CommError::Unsupported("EP rendezvous disabled".into()))?;
            if let Some(dec) = rdv.machine.announce(rank, is_busy)? {
                rdv.first_arrival = None;
                rdv.record_completed(dec);
                shared.cv.notify_all();
            }
            Ok(WireResp::Unit)
        }
        WireReq::EpArrive { local_tokens } => {
            let mut st = shared.state.lock().expect("comm lock poisoned");
            st.check_fault()?;
            let rdv = st
                .rendezvous
                .as_mut()
                .ok_or_else(|| CommError::Unsupported("EP rendezvous disabled".into()))?;
            let target_seq = rdv.machine.step_seq() + 1;
            let grace = Duration::from_micros(rdv.machine.config().straggler_grace_us);
            if rdv.first_arrival.is_none() {
                rdv.first_arrival = Some(Instant::now());
            }
            if let Some(dec) = rdv.machine.arrive(rank, local_tokens)? {
                rdv.first_arrival = None;
                rdv.record_completed(dec.clone());
                shared.cv.notify_all();
                return Ok(WireResp::Rendezvous(dec));
            }
            loop {
                st.check_fault()?;
                let rdv = st.rendezvous.as_mut().unwrap();
                if let Some(dec) = rdv.completed.get(&target_seq) {
                    return Ok(WireResp::Rendezvous(dec.clone()));
                }
                let rem = rdv
                    .first_arrival
                    .map_or(grace, |t0| grace.saturating_sub(t0.elapsed()));
                if rem.is_zero()
                    && let Some(dec) = rdv.machine.close_on_timeout()
                {
                    rdv.first_arrival = None;
                    rdv.record_completed(dec.clone());
                    shared.cv.notify_all();
                    return Ok(WireResp::Rendezvous(dec));
                }
                st = shared
                    .cv
                    .wait_timeout(st, rem)
                    .expect("comm lock poisoned")
                    .0;
            }
        }
        WireReq::WatchFault | WireReq::Close => Ok(WireResp::Unit),
    }
}

/// Client handle connected to a [`HostCoordinator`] over UDS or TCP.
pub struct HostClient {
    comm: CommId,
    rank: u32,
    world_size: u32,
    stream: Mutex<Stream>,
    /// Lock-free handle for [`Self::abort`] (an RPC in flight holds `stream`).
    shutdown: Option<Stream>,
}

macro_rules! expect_resp {
    ($self:expr, $comm:expr, $req:expr, $pat:pat => $body:expr) => {{
        $self.check_comm($comm)?;
        match $self.rpc(&$req)? {
            $pat => $body,
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }};
}

fn copy_checked<T: Copy>(src: &[T], dst: &mut [T]) -> CommResult<()> {
    if src.len() != dst.len() {
        return Err(CommError::SizeMismatch {
            expected: dst.len() as u64,
            actual: src.len() as u64,
        });
    }
    dst.copy_from_slice(src);
    Ok(())
}

impl HostClient {
    pub fn connect(addr: &TransportAddr, handshake: CommHandshake) -> CommResult<Self> {
        let mut stream = match addr {
            TransportAddr::Tcp(sock) => {
                let s = TcpStream::connect(sock)
                    .map_err(|e| CommError::Transport(format!("tcp connect {sock}: {e}")))?;
                let _ = s.set_nodelay(true);
                Stream::Tcp(s)
            }
            #[cfg(unix)]
            TransportAddr::Uds(socket_path) => {
                let s = UnixStream::connect(socket_path)
                    .map_err(|e| CommError::Transport(format!("uds connect: {e}")))?;
                Stream::Uds(s)
            }
        };
        stream.write_frame(&handshake)?;
        match stream.read_frame::<WireResp>()? {
            WireResp::HandshakeOk => Ok(Self {
                comm: handshake.comm,
                rank: handshake.rank,
                world_size: handshake.world_size,
                shutdown: stream.try_clone().ok(),
                stream: Mutex::new(stream),
            }),
            WireResp::Err(err) => Err(err),
            other => Err(CommError::Transport(format!(
                "unexpected handshake response: {other:?}"
            ))),
        }
    }

    fn check_comm(&self, comm: CommId) -> CommResult<()> {
        if comm != self.comm {
            Err(CommError::UnknownChannel(comm))
        } else {
            Ok(())
        }
    }

    fn rpc(&self, req: &WireReq) -> CommResult<WireResp> {
        let mut s = self.stream.lock().expect("comm lock poisoned");
        s.write_frame(req)?;
        match s.read_frame::<WireResp>()? {
            WireResp::Err(err) => Err(err),
            ok => Ok(ok),
        }
    }

    pub fn recv_bytes_vec(&self, comm: CommId, src_rank: u32, tag: u32) -> CommResult<Vec<u8>> {
        expect_resp!(self, comm, WireReq::RecvBytes { src_rank, tag }, WireResp::Bytes(b) => Ok(b))
    }

    pub fn close(self) {
        let _ = self.rpc(&WireReq::Close);
    }

    /// Shuts the coordinator connection down without taking the RPC lock, so
    /// an in-flight call returns an error and the coordinator sees this rank
    /// drop. Idempotent.
    pub fn abort(&self) {
        if let Some(s) = &self.shutdown {
            s.shutdown_both();
        }
    }

    /// Transitions this connected client into a persistent peer-fault watcher.
    /// The returned `(FaultWatcherReader, FaultWatcherCloser)` pair lets a background
    /// thread block for immediate peer-EOF/abort notification (over TCP or UDS)
    /// while the owner can cleanly close the watch on normal drop.
    pub fn into_fault_watcher(self) -> CommResult<(FaultWatcherReader, FaultWatcherCloser)> {
        let mut stream = self.stream.into_inner().expect("comm lock poisoned");
        stream.write_frame(&WireReq::WatchFault)?;
        let closer_stream = stream.try_clone()?;
        Ok((
            FaultWatcherReader { stream },
            FaultWatcherCloser {
                stream: Mutex::new(Some(closer_stream)),
            },
        ))
    }
}

/// Blocking reader half of a persistent [`HostCoordinator`] fault watch.
pub struct FaultWatcherReader {
    stream: Stream,
}

impl FaultWatcherReader {
    /// Blocks until the coordinator reports a peer disconnect/abort or the
    /// underlying socket closes, returning a human-readable fault reason.
    pub fn wait_for_fault(mut self) -> String {
        match self.stream.read_frame::<WireResp>() {
            Ok(WireResp::Err(err)) => err.to_string(),
            Ok(WireResp::Unit) => "fault watch closed".into(),
            Ok(other) => format!("unexpected fault watch reply: {other:?}"),
            Err(err) => err.to_string(),
        }
    }
}

/// Shutdown handle for a persistent [`HostCoordinator`] fault watch.
/// The watcher's socket: readable (a fault frame, or EOF) the moment a
/// sibling disconnects or the coordinator aborts, for a kqueue/poll loop that
/// cannot block in [`FaultWatcherReader::wait_for_fault`].
#[cfg(unix)]
impl std::os::fd::AsRawFd for FaultWatcherReader {
    fn as_raw_fd(&self) -> std::os::fd::RawFd {
        match &self.stream {
            Stream::Tcp(s) => s.as_raw_fd(),
            Stream::Uds(s) => s.as_raw_fd(),
        }
    }
}

pub struct FaultWatcherCloser {
    stream: Mutex<Option<Stream>>,
}

impl FaultWatcherCloser {
    /// Sends `Close` and shuts down the socket so normal teardown neither
    /// leaves the watcher thread blocked nor poisons sibling ranks.
    pub fn close(&self) {
        if let Some(mut s) = self.stream.lock().expect("comm lock poisoned").take() {
            let _ = s.write_frame(&WireReq::Close);
            s.shutdown_both();
        }
    }
}

impl HostCollective for HostClient {
    fn all_reduce_u64(&self, comm: CommId, op: ReduceOp, value: u64) -> CommResult<u64> {
        expect_resp!(self, comm, WireReq::AllReduceU64 { op, value }, WireResp::U64(v) => Ok(v))
    }
    fn all_gather_u64(&self, comm: CommId, value: u64) -> CommResult<Vec<u64>> {
        expect_resp!(self, comm, WireReq::AllGatherU64 { value }, WireResp::U64Vec(v) => Ok(v))
    }
    fn barrier(&self, comm: CommId) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::Barrier, WireResp::Unit => Ok(()))
    }
}

impl CollectiveBackend for HostClient {
    fn rank(&self, comm: CommId) -> CommResult<u32> {
        self.check_comm(comm)?;
        Ok(self.rank)
    }
    fn world_size(&self, comm: CommId) -> CommResult<u32> {
        self.check_comm(comm)?;
        Ok(self.world_size)
    }

    fn all_reduce_f32(&self, comm: CommId, op: ReduceOp, buf: &mut [f32]) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::AllReduceF32 { op, data: buf.to_vec() }, WireResp::F32Vec(v) => copy_checked(&v, buf))
    }

    fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::AllGatherBytes { data: send.to_vec() }, WireResp::Bytes(b) => copy_checked(&b, recv))
    }

    fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::ReduceScatterF32 { op, data: send.to_vec() }, WireResp::F32Vec(v) => copy_checked(&v, recv))
    }

    fn send_bytes(&self, comm: CommId, dst_rank: u32, tag: u32, payload: &[u8]) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::SendBytes { dst_rank, tag, data: payload.to_vec() }, WireResp::Unit => Ok(()))
    }

    fn recv_bytes(&self, comm: CommId, src_rank: u32, tag: u32, dst: &mut [u8]) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::RecvBytes { src_rank, tag }, WireResp::Bytes(b) => copy_checked(&b, dst))
    }

    fn barrier(&self, comm: CommId) -> CommResult<()> {
        <Self as HostCollective>::barrier(self, comm)
    }
}

impl EpRendezvousClient for HostClient {
    fn announce(&self, comm: CommId, _rank: u32, is_busy: bool) -> CommResult<()> {
        expect_resp!(self, comm, WireReq::EpAnnounce { is_busy }, WireResp::Unit => Ok(()))
    }
    fn arrive(
        &self,
        comm: CommId,
        _rank: u32,
        local_tokens: u32,
    ) -> CommResult<RendezvousDecision> {
        expect_resp!(self, comm, WireReq::EpArrive { local_tokens }, WireResp::Rendezvous(d) => Ok(d))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    #[test]
    fn barrier_round_evicts_epochs_and_unblocks_on_size_mismatch() {
        let comm = CommId(77);
        let coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            HandshakePolicy::open_loopback(comm, 2),
            None,
        )
        .unwrap();
        let addr = coord.addr().clone();
        let c0 = HostClient::connect(&addr, CommHandshake::new(comm, 0, 2)).unwrap();
        let c1 = HostClient::connect(&addr, CommHandshake::new(comm, 1, 2)).unwrap();

        let (r0, r1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let mut b = [1.0f32, 2.0];
                c0.all_reduce_f32(comm, ReduceOp::Sum, &mut b).unwrap();
                b
            });
            let h1 = s.spawn(|| {
                let mut b = [3.0f32, 4.0];
                c1.all_reduce_f32(comm, ReduceOp::Sum, &mut b).unwrap();
                b
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert_eq!((r0, r1), ([4.0, 6.0], [4.0, 6.0]));
        assert!(
            coord
                .shared
                .state
                .lock()
                .unwrap()
                .f32_reduce
                .completed
                .is_empty()
        );

        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| c0.all_reduce_f32(comm, ReduceOp::Sum, &mut [1.0, 2.0]));
            let h1 = s.spawn(|| c1.all_reduce_f32(comm, ReduceOp::Sum, &mut [3.0]));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(
            (e0, e1),
            (
                Err(CommError::SizeMismatch { .. }),
                Err(CommError::SizeMismatch { .. })
            )
        ));

        let (rs0, rs1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                c0.reduce_scatter_f32(comm, ReduceOp::Sum, &[1.0, 2.0, 3.0, 4.0], &mut [0.0; 2])
            });
            let h1 =
                s.spawn(|| c1.reduce_scatter_f32(comm, ReduceOp::Sum, &[1.0, 2.0], &mut [0.0; 1]));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(
            (rs0, rs1),
            (
                Err(CommError::SizeMismatch { .. }),
                Err(CommError::SizeMismatch { .. })
            )
        ));
        c0.close();
        c1.close();
    }
}
