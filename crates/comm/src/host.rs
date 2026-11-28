//! Cross-process UDS+SHM and TCP host collective, P2P, and stage-scoped EP
//! rendezvous coordinator + client (Rev 7 §3.4, Phase 2 Track B1).
//!
//! - Supports both local Unix Domain Sockets (`0600` mode, optional shared-memory
//!   file staging directory for bulk byte payloads) and TCP sockets.
//! - Enforces [`HandshakePolicy`] (protocol version, IR schema hashes, ABI stamp,
//!   SharedSecret/mTLS authentication) on every incoming peer before admitting it.
//! - Detects killed peers (`SIGKILL` / `_exit`) via immediate socket EOF, poisoning
//!   the collective and waking all blocked sibling ranks with `CommError::Disconnected`
//!   (zero deadlock!).
//! - Hosts real wall-clock stage-scoped EP Rendezvous with bounded `straggler_grace_us`
//!   timeout demotion (`busy[r] = arrived[r].is_some()`) and zero step-splitting.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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

/// Transport address for a [`HostCoordinator`] / [`HostClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportAddr {
    /// TCP listener address (loopback by default unless explicitly bound remotely with auth).
    Tcp(SocketAddr),
    /// Local Unix Domain Socket (`0600` permissions) with optional SHM staging directory
    /// for zero-socket-copy bulk payloads.
    #[cfg(unix)]
    Uds {
        socket_path: PathBuf,
        shm_dir: Option<PathBuf>,
    },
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
        self.write_all_bytes(&len.to_le_bytes())?;
        self.write_all_bytes(&payload)?;
        Ok(())
    }

    fn read_frame<T: for<'de> Deserialize<'de>>(&mut self) -> CommResult<T> {
        let mut hdr = [0u8; 4];
        self.read_exact_bytes(&mut hdr)?;
        let len = u32::from_le_bytes(hdr) as usize;
        if len > MAX_FRAME_BYTES {
            return Err(CommError::Transport(format!(
                "frame length {len} exceeds {MAX_FRAME_BYTES}"
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact_bytes(&mut buf)?;
        rmp_serde::from_slice(&buf).map_err(|e| CommError::Transport(format!("decode: {e}")))
    }

    fn write_all_bytes(&mut self, bytes: &[u8]) -> CommResult<()> {
        let res = match self {
            Stream::Tcp(s) => s.write_all(bytes),
            #[cfg(unix)]
            Stream::Uds(s) => s.write_all(bytes),
        };
        res.map_err(|e| CommError::Disconnected(format!("write failed: {e}")))
    }

    fn read_exact_bytes(&mut self, bytes: &mut [u8]) -> CommResult<()> {
        let res = match self {
            Stream::Tcp(s) => s.read_exact(bytes),
            #[cfg(unix)]
            Stream::Uds(s) => s.read_exact(bytes),
        };
        res.map_err(|e| CommError::Disconnected(format!("read EOF/error: {e}")))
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
        inline: Option<Vec<u8>>,
        shm_file: Option<String>,
        byte_len: u64,
    },
    ReduceScatterF32 {
        op: ReduceOp,
        data: Vec<f32>,
    },
    SendBytes {
        dst_rank: u32,
        tag: u32,
        inline: Option<Vec<u8>>,
        shm_file: Option<String>,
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
    Close,
}

#[derive(Debug, Serialize, Deserialize)]
enum WireResp {
    HandshakeOk,
    U64(u64),
    U64Vec(Vec<u64>),
    F32Vec(Vec<f32>),
    Bytes {
        inline: Option<Vec<u8>>,
        shm_file: Option<String>,
    },
    Unit,
    Rendezvous(RendezvousDecision),
    Err(CommError),
}

struct BarrierEpoch<T> {
    epoch: u64,
    posts: BTreeMap<u32, T>,
    completed: BTreeMap<u64, T>,
}

impl<T> Default for BarrierEpoch<T> {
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

struct CoordState {
    world_size: u32,
    faulted: Option<String>,
    u64_reduce: BarrierEpoch<(ReduceOp, u64)>,
    u64_gather: BarrierEpoch<Vec<u64>>,
    f32_reduce: BarrierEpoch<(ReduceOp, Vec<f32>)>,
    bytes_gather: BarrierEpoch<Vec<u8>>,
    f32_rs: BarrierEpoch<(ReduceOp, Vec<f32>)>,
    barrier_arrived: BTreeMap<u64, u32>,
    barrier_epoch: u64,
    p2p: BTreeMap<(u32, u32, u32), VecDeque<Vec<u8>>>,
    rendezvous: Option<RendezvousState>,
}

impl CoordState {
    fn new(world_size: u32, ep_cfg: Option<EpRendezvousConfig>) -> CommResult<Self> {
        let rendezvous = match ep_cfg {
            Some(cfg) => Some(RendezvousState {
                machine: StageRendezvous::new(cfg)?,
                first_arrival: None,
                completed: BTreeMap::new(),
            }),
            None => None,
        };
        Ok(Self {
            world_size,
            faulted: None,
            u64_reduce: BarrierEpoch::default(),
            u64_gather: BarrierEpoch::default(),
            f32_reduce: BarrierEpoch::default(),
            bytes_gather: BarrierEpoch::default(),
            f32_rs: BarrierEpoch::default(),
            barrier_arrived: BTreeMap::new(),
            barrier_epoch: 0,
            p2p: BTreeMap::new(),
            rendezvous,
        })
    }

    fn check_fault(&self) -> CommResult<()> {
        if let Some(reason) = &self.faulted {
            Err(CommError::Disconnected(reason.clone()))
        } else {
            Ok(())
        }
    }
}

struct CoordShared {
    policy: HandshakePolicy,
    shm_dir: Option<PathBuf>,
    state: Mutex<CoordState>,
    cv: Condvar,
    shutdown: AtomicBool,
    shm_seq: AtomicU64,
}

impl CoordShared {
    fn mark_peer_disconnected(&self, rank: u32, detail: &str) {
        let mut st = self.state.lock().unwrap();
        if st.faulted.is_none() {
            st.faulted = Some(format!("peer rank {rank} disconnected: {detail}"));
            self.cv.notify_all();
        }
    }

    fn write_shm(&self, bytes: &[u8]) -> CommResult<Option<String>> {
        let Some(dir) = &self.shm_dir else {
            return Ok(None);
        };
        let id = self.shm_seq.fetch_add(1, Ordering::Relaxed);
        let name = format!("coord_{}_{id}.shm", std::process::id());
        let path = dir.join(&name);
        fs::write(&path, bytes).map_err(|e| CommError::Transport(format!("shm write: {e}")))?;
        Ok(Some(name))
    }

    fn read_payload(&self, inline: Option<Vec<u8>>, shm_file: Option<String>) -> CommResult<Vec<u8>> {
        if let Some(name) = shm_file {
            let dir = self
                .shm_dir
                .as_ref()
                .ok_or_else(|| CommError::Transport("received shm_file without shm_dir".into()))?;
            let path = dir.join(&name);
            let bytes = fs::read(&path)
                .map_err(|e| CommError::Transport(format!("shm read {name}: {e}")))?;
            let _ = fs::remove_file(&path);
            Ok(bytes)
        } else {
            Ok(inline.unwrap_or_default())
        }
    }
}

/// Multi-rank host collective, P2P, and stage-scoped EP rendezvous coordinator
/// listening over UDS+SHM or TCP.
pub struct HostCoordinator {
    addr: TransportAddr,
    shared: Arc<CoordShared>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

impl HostCoordinator {
    /// Starts a TCP coordinator bound to `bind_addr` (e.g. `127.0.0.1:0` for ephemeral port).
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

        let shared = Arc::new(CoordShared {
            state: Mutex::new(CoordState::new(policy.expected_world_size, ep_rendezvous)?),
            policy,
            shm_dir: None,
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            shm_seq: AtomicU64::new(0),
        });
        let shared_bg = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("pie-comm-tcp-coord".into())
            .spawn(move || accept_tcp_loop(listener, shared_bg))
            .map_err(|e| CommError::Transport(format!("spawn tcp coord: {e}")))?;

        Ok(Self {
            addr: TransportAddr::Tcp(local_addr),
            shared,
            accept_thread: Some(handle),
        })
    }

    /// Starts a local Unix Domain Socket (`0600`) coordinator with an optional
    /// shared-memory staging directory for bulk byte payloads.
    #[cfg(unix)]
    pub fn bind_uds(
        socket_path: impl AsRef<Path>,
        shm_dir: Option<PathBuf>,
        policy: HandshakePolicy,
        ep_rendezvous: Option<EpRendezvousConfig>,
    ) -> CommResult<Self> {
        let socket_path = socket_path.as_ref().to_path_buf();
        if let Some(parent) = socket_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| CommError::Transport(format!("mkdir uds parent: {e}")))?;
        }
        let _ = fs::remove_file(&socket_path);
        if let Some(dir) = &shm_dir {
            fs::create_dir_all(dir)
                .map_err(|e| CommError::Transport(format!("mkdir shm_dir: {e}")))?;
        }
        let listener = UnixListener::bind(&socket_path)
            .map_err(|e| CommError::Transport(format!("uds bind: {e}")))?;
        // Enforce owner-only `0600` socket permissions (Rev 7 §3.4).
        fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
            .map_err(|e| CommError::Transport(format!("chmod 0600 uds: {e}")))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| CommError::Transport(format!("set_nonblocking: {e}")))?;

        let shared = Arc::new(CoordShared {
            state: Mutex::new(CoordState::new(policy.expected_world_size, ep_rendezvous)?),
            policy,
            shm_dir: shm_dir.clone(),
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            shm_seq: AtomicU64::new(0),
        });
        let shared_bg = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("pie-comm-uds-coord".into())
            .spawn(move || accept_uds_loop(listener, shared_bg))
            .map_err(|e| CommError::Transport(format!("spawn uds coord: {e}")))?;

        Ok(Self {
            addr: TransportAddr::Uds {
                socket_path,
                shm_dir,
            },
            shared,
            accept_thread: Some(handle),
        })
    }

    #[must_use]
    pub fn addr(&self) -> &TransportAddr {
        &self.addr
    }

    /// Returns the recorded peer-fault reason if any rank died/disconnected.
    #[must_use]
    pub fn fault_reason(&self) -> Option<String> {
        self.shared.state.lock().unwrap().faulted.clone()
    }

    /// Poisons all active collectives and P2P waits immediately with `reason`
    /// so blocked sibling ranks wake up with `CommError::Disconnected`.
    pub fn abort(&self, reason: &str) {
        self.shared.mark_peer_disconnected(u32::MAX, reason);
    }
}

impl Drop for HostCoordinator {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let mut st = self.shared.state.lock().unwrap();
            if st.faulted.is_none() {
                st.faulted = Some("coordinator shutting down".into());
            }
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        if let TransportAddr::Uds { socket_path, .. } = &self.addr {
            let _ = fs::remove_file(socket_path);
        }
    }
}

fn accept_tcp_loop(listener: TcpListener, shared: Arc<CoordShared>) {
    while !shared.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let s = Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name("pie-comm-tcp-peer".into())
                    .spawn(move || handle_peer(Stream::Tcp(stream), s));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => break,
        }
    }
}

#[cfg(unix)]
fn accept_uds_loop(listener: UnixListener, shared: Arc<CoordShared>) {
    while !shared.shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let s = Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name("pie-comm-uds-peer".into())
                    .spawn(move || handle_peer(Stream::Uds(stream), s));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(_) => break,
        }
    }
}

fn handle_peer(mut stream: Stream, shared: Arc<CoordShared>) {
    let handshake: CommHandshake = match stream.read_frame() {
        Ok(h) => h,
        Err(_) => return,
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
        let req: WireReq = match stream.read_frame() {
            Ok(r) => r,
            Err(e) => {
                if !shared.shutdown.load(Ordering::Acquire) {
                    shared.mark_peer_disconnected(rank, &e.to_string());
                }
                return;
            }
        };
        if matches!(req, WireReq::Close) {
            let _ = stream.write_frame(&WireResp::Unit);
            return;
        }
        let resp = match dispatch_req(&shared, rank, req) {
            Ok(r) => r,
            Err(e) => WireResp::Err(e),
        };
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
        WireReq::AllReduceU64 { op, value } => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let world = st.world_size;
            let epoch = st.u64_reduce.epoch;
            st.u64_reduce.posts.insert(rank, (op, value));
            if st.u64_reduce.posts.len() == world as usize {
                let mut acc = match op {
                    ReduceOp::Sum => 0u64,
                    ReduceOp::Max => 0u64,
                    ReduceOp::Min => u64::MAX,
                };
                for &(_, v) in st.u64_reduce.posts.values() {
                    acc = match op {
                        ReduceOp::Sum => acc.wrapping_add(v),
                        ReduceOp::Max => acc.max(v),
                        ReduceOp::Min => acc.min(v),
                    };
                }
                st.u64_reduce.posts.clear();
                st.u64_reduce.completed.insert(epoch, (op, acc));
                st.u64_reduce.epoch += 1;
                shared.cv.notify_all();
                return Ok(WireResp::U64(acc));
            }
            loop {
                st.check_fault()?;
                if let Some(&(_, res)) = st.u64_reduce.completed.get(&epoch) {
                    return Ok(WireResp::U64(res));
                }
                st = shared.cv.wait(st).unwrap();
            }
        }
        WireReq::AllGatherU64 { value } => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let world = st.world_size;
            let epoch = st.u64_gather.epoch;
            st.u64_gather.posts.insert(rank, vec![value]);
            if st.u64_gather.posts.len() == world as usize {
                let mut out = Vec::with_capacity(world as usize);
                for r in 0..world {
                    out.push(st.u64_gather.posts[&r][0]);
                }
                st.u64_gather.posts.clear();
                st.u64_gather.completed.insert(epoch, out.clone());
                st.u64_gather.epoch += 1;
                shared.cv.notify_all();
                return Ok(WireResp::U64Vec(out));
            }
            loop {
                st.check_fault()?;
                if let Some(res) = st.u64_gather.completed.get(&epoch) {
                    return Ok(WireResp::U64Vec(res.clone()));
                }
                st = shared.cv.wait(st).unwrap();
            }
        }
        WireReq::AllReduceF32 { op, data } => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let world = st.world_size;
            let epoch = st.f32_reduce.epoch;
            st.f32_reduce.posts.insert(rank, (op, data));
            if st.f32_reduce.posts.len() == world as usize {
                let len = st.f32_reduce.posts[&0].1.len();
                let mut acc = match op {
                    ReduceOp::Sum => vec![0.0f32; len],
                    ReduceOp::Max => vec![f32::NEG_INFINITY; len],
                    ReduceOp::Min => vec![f32::INFINITY; len],
                };
                for r in 0..world {
                    let (_, v) = &st.f32_reduce.posts[&r];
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
                st.f32_reduce.posts.clear();
                st.f32_reduce.completed.insert(epoch, (op, acc.clone()));
                st.f32_reduce.epoch += 1;
                shared.cv.notify_all();
                return Ok(WireResp::F32Vec(acc));
            }
            loop {
                st.check_fault()?;
                if let Some((_, res)) = st.f32_reduce.completed.get(&epoch) {
                    return Ok(WireResp::F32Vec(res.clone()));
                }
                st = shared.cv.wait(st).unwrap();
            }
        }
        WireReq::AllGatherBytes {
            inline,
            shm_file,
            byte_len,
        } => {
            let payload = shared.read_payload(inline, shm_file)?;
            if payload.len() as u64 != byte_len {
                return Err(CommError::SizeMismatch {
                    expected: byte_len,
                    actual: payload.len() as u64,
                });
            }
            let gathered = {
                let mut st = shared.state.lock().unwrap();
                st.check_fault()?;
                let world = st.world_size;
                let epoch = st.bytes_gather.epoch;
                st.bytes_gather.posts.insert(rank, payload);
                if st.bytes_gather.posts.len() == world as usize {
                    let mut out = Vec::new();
                    for r in 0..world {
                        out.extend_from_slice(&st.bytes_gather.posts[&r]);
                    }
                    st.bytes_gather.posts.clear();
                    st.bytes_gather.completed.insert(epoch, out.clone());
                    st.bytes_gather.epoch += 1;
                    shared.cv.notify_all();
                    out
                } else {
                    loop {
                        st.check_fault()?;
                        if let Some(res) = st.bytes_gather.completed.get(&epoch) {
                            break res.clone();
                        }
                        st = shared.cv.wait(st).unwrap();
                    }
                }
            };
            if let Some(name) = shared.write_shm(&gathered)? {
                Ok(WireResp::Bytes {
                    inline: None,
                    shm_file: Some(name),
                })
            } else {
                Ok(WireResp::Bytes {
                    inline: Some(gathered),
                    shm_file: None,
                })
            }
        }
        WireReq::ReduceScatterF32 { op, data } => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let world = st.world_size as usize;
            let epoch = st.f32_rs.epoch;
            if !data.len().is_multiple_of(world) {
                return Err(CommError::SizeMismatch {
                    expected: (data.len() / world * world) as u64,
                    actual: data.len() as u64,
                });
            }
            let chunk = data.len() / world;
            st.f32_rs.posts.insert(rank, (op, data));
            if st.f32_rs.posts.len() == world {
                let full_len = world * chunk;
                let mut acc = match op {
                    ReduceOp::Sum => vec![0.0f32; full_len],
                    ReduceOp::Max => vec![f32::NEG_INFINITY; full_len],
                    ReduceOp::Min => vec![f32::INFINITY; full_len],
                };
                for r in 0..world as u32 {
                    let (_, v) = &st.f32_rs.posts[&r];
                    for (a, &x) in acc.iter_mut().zip(v.iter()) {
                        *a = match op {
                            ReduceOp::Sum => *a + x,
                            ReduceOp::Max => a.max(x),
                            ReduceOp::Min => a.min(x),
                        };
                    }
                }
                st.f32_rs.posts.clear();
                st.f32_rs.completed.insert(epoch, (op, acc.clone()));
                st.f32_rs.epoch += 1;
                shared.cv.notify_all();
                let start = (rank as usize) * chunk;
                return Ok(WireResp::F32Vec(acc[start..start + chunk].to_vec()));
            }
            loop {
                st.check_fault()?;
                if let Some((_, full)) = st.f32_rs.completed.get(&epoch) {
                    let start = (rank as usize) * chunk;
                    return Ok(WireResp::F32Vec(full[start..start + chunk].to_vec()));
                }
                st = shared.cv.wait(st).unwrap();
            }
        }
        WireReq::SendBytes {
            dst_rank,
            tag,
            inline,
            shm_file,
        } => {
            let payload = shared.read_payload(inline, shm_file)?;
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            st.p2p
                .entry((rank, dst_rank, tag))
                .or_default()
                .push_back(payload);
            shared.cv.notify_all();
            Ok(WireResp::Unit)
        }
        WireReq::RecvBytes { src_rank, tag } => {
            let payload = {
                let mut st = shared.state.lock().unwrap();
                loop {
                    st.check_fault()?;
                    if let Some(q) = st.p2p.get_mut(&(src_rank, rank, tag))
                        && let Some(item) = q.pop_front()
                    {
                        break item;
                    }
                    st = shared.cv.wait(st).unwrap();
                }
            };
            if let Some(name) = shared.write_shm(&payload)? {
                Ok(WireResp::Bytes {
                    inline: None,
                    shm_file: Some(name),
                })
            } else {
                Ok(WireResp::Bytes {
                    inline: Some(payload),
                    shm_file: None,
                })
            }
        }
        WireReq::Barrier => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let world = st.world_size;
            let epoch = st.barrier_epoch;
            let count = st.barrier_arrived.entry(epoch).or_insert(0);
            *count += 1;
            if *count == world {
                st.barrier_epoch += 1;
                shared.cv.notify_all();
                return Ok(WireResp::Unit);
            }
            while st.barrier_epoch == epoch {
                st.check_fault()?;
                st = shared.cv.wait(st).unwrap();
            }
            Ok(WireResp::Unit)
        }
        WireReq::EpAnnounce { is_busy } => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let rdv = st.rendezvous.as_mut().ok_or_else(|| {
                CommError::Unsupported("EP rendezvous not enabled on coordinator".into())
            })?;
            if let Some(dec) = rdv.machine.announce(rank, is_busy)? {
                rdv.first_arrival = None;
                rdv.completed.insert(dec.step_seq, dec);
                shared.cv.notify_all();
            }
            Ok(WireResp::Unit)
        }
        WireReq::EpArrive { local_tokens } => {
            let mut st = shared.state.lock().unwrap();
            st.check_fault()?;
            let rdv = st.rendezvous.as_mut().ok_or_else(|| {
                CommError::Unsupported("EP rendezvous not enabled on coordinator".into())
            })?;
            let target_seq = rdv.machine.step_seq() + 1;
            let grace = Duration::from_micros(rdv.machine.config().straggler_grace_us);
            if rdv.first_arrival.is_none() {
                rdv.first_arrival = Some(Instant::now());
            }
            if let Some(dec) = rdv.machine.arrive(rank, local_tokens)? {
                rdv.first_arrival = None;
                rdv.completed.insert(dec.step_seq, dec.clone());
                shared.cv.notify_all();
                return Ok(WireResp::Rendezvous(dec));
            }
            loop {
                st.check_fault()?;
                let rdv = st.rendezvous.as_mut().unwrap();
                if let Some(dec) = rdv.completed.get(&target_seq) {
                    return Ok(WireResp::Rendezvous(dec.clone()));
                }
                let remaining = match rdv.first_arrival {
                    Some(t0) => grace.saturating_sub(t0.elapsed()),
                    None => grace,
                };
                if remaining.is_zero()
                    && let Some(dec) = rdv.machine.close_on_timeout()
                {
                    rdv.first_arrival = None;
                    rdv.completed.insert(dec.step_seq, dec.clone());
                    shared.cv.notify_all();
                    return Ok(WireResp::Rendezvous(dec));
                }
                let (next_st, _) = shared.cv.wait_timeout(st, remaining.max(Duration::from_millis(1))).unwrap();
                st = next_st;
            }
        }
        WireReq::Close => Ok(WireResp::Unit),
    }
}

/// Client handle connected to a [`HostCoordinator`] over UDS+SHM or TCP,
/// implementing [`HostCollective`], [`CollectiveBackend`], and [`EpRendezvousClient`].
pub struct HostClient {
    comm: CommId,
    rank: u32,
    world_size: u32,
    shm_dir: Option<PathBuf>,
    stream: Mutex<Stream>,
    shm_seq: AtomicU64,
}

impl HostClient {
    /// Connects to `addr` and completes mandatory ABI + auth [`CommHandshake`].
    pub fn connect(addr: &TransportAddr, handshake: CommHandshake) -> CommResult<Self> {
        let (mut stream, shm_dir) = match addr {
            TransportAddr::Tcp(sock) => {
                let s = TcpStream::connect(sock)
                    .map_err(|e| CommError::Transport(format!("tcp connect {sock}: {e}")))?;
                let _ = s.set_nodelay(true);
                (Stream::Tcp(s), None)
            }
            #[cfg(unix)]
            TransportAddr::Uds {
                socket_path,
                shm_dir,
            } => {
                let s = UnixStream::connect(socket_path)
                    .map_err(|e| CommError::Transport(format!("uds connect: {e}")))?;
                (Stream::Uds(s), shm_dir.clone())
            }
        };

        stream.write_frame(&handshake)?;
        match stream.read_frame::<WireResp>()? {
            WireResp::HandshakeOk => Ok(Self {
                comm: handshake.comm,
                rank: handshake.rank,
                world_size: handshake.world_size,
                shm_dir,
                stream: Mutex::new(stream),
                shm_seq: AtomicU64::new(0),
            }),
            WireResp::Err(err) => Err(err),
            other => Err(CommError::Transport(format!(
                "unexpected handshake response: {other:?}"
            ))),
        }
    }

    fn check_comm(&self, comm: CommId) -> CommResult<()> {
        if comm != self.comm {
            return Err(CommError::UnknownChannel(comm));
        }
        Ok(())
    }

    fn rpc(&self, req: &WireReq) -> CommResult<WireResp> {
        let mut s = self.stream.lock().unwrap();
        s.write_frame(req)?;
        match s.read_frame::<WireResp>()? {
            WireResp::Err(err) => Err(err),
            ok => Ok(ok),
        }
    }

    fn stage_outgoing(&self, bytes: &[u8]) -> CommResult<(Option<Vec<u8>>, Option<String>)> {
        if let Some(dir) = &self.shm_dir {
            let id = self.shm_seq.fetch_add(1, Ordering::Relaxed);
            let name = format!("r{}_{}_{id}.shm", self.rank, std::process::id());
            fs::write(dir.join(&name), bytes)
                .map_err(|e| CommError::Transport(format!("client shm write: {e}")))?;
            Ok((None, Some(name)))
        } else {
            Ok((Some(bytes.to_vec()), None))
        }
    }

    fn read_incoming(&self, inline: Option<Vec<u8>>, shm_file: Option<String>) -> CommResult<Vec<u8>> {
        if let Some(name) = shm_file {
            let dir = self
                .shm_dir
                .as_ref()
                .ok_or_else(|| CommError::Transport("shm_file received without shm_dir".into()))?;
            let path = dir.join(&name);
            let bytes = fs::read(&path)
                .map_err(|e| CommError::Transport(format!("client shm read: {e}")))?;
            let _ = fs::remove_file(&path);
            Ok(bytes)
        } else {
            Ok(inline.unwrap_or_default())
        }
    }

    /// Receives a variable-length point-to-point byte payload from `src_rank` on `(comm, tag)`.
    pub fn recv_bytes_vec(&self, comm: CommId, src_rank: u32, tag: u32) -> CommResult<Vec<u8>> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::RecvBytes { src_rank, tag })? {
            WireResp::Bytes { inline, shm_file } => self.read_incoming(inline, shm_file),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    /// Gracefully closes this client connection without triggering a peer-crash fault.
    pub fn close(self) {
        let _ = self.rpc(&WireReq::Close);
    }
}

impl HostCollective for HostClient {
    fn all_reduce_u64(&self, comm: CommId, op: ReduceOp, value: u64) -> CommResult<u64> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::AllReduceU64 { op, value })? {
            WireResp::U64(v) => Ok(v),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn all_gather_u64(&self, comm: CommId, value: u64) -> CommResult<Vec<u64>> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::AllGatherU64 { value })? {
            WireResp::U64Vec(v) => Ok(v),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn barrier(&self, comm: CommId) -> CommResult<()> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::Barrier)? {
            WireResp::Unit => Ok(()),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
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
        self.check_comm(comm)?;
        match self.rpc(&WireReq::AllReduceF32 {
            op,
            data: buf.to_vec(),
        })? {
            WireResp::F32Vec(v) => {
                if v.len() != buf.len() {
                    return Err(CommError::SizeMismatch {
                        expected: buf.len() as u64,
                        actual: v.len() as u64,
                    });
                }
                buf.copy_from_slice(&v);
                Ok(())
            }
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn all_gather_bytes(&self, comm: CommId, send: &[u8], recv: &mut [u8]) -> CommResult<()> {
        self.check_comm(comm)?;
        let (inline, shm_file) = self.stage_outgoing(send)?;
        match self.rpc(&WireReq::AllGatherBytes {
            inline,
            shm_file,
            byte_len: send.len() as u64,
        })? {
            WireResp::Bytes { inline, shm_file } => {
                let bytes = self.read_incoming(inline, shm_file)?;
                if bytes.len() != recv.len() {
                    return Err(CommError::SizeMismatch {
                        expected: recv.len() as u64,
                        actual: bytes.len() as u64,
                    });
                }
                recv.copy_from_slice(&bytes);
                Ok(())
            }
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn reduce_scatter_f32(
        &self,
        comm: CommId,
        op: ReduceOp,
        send: &[f32],
        recv: &mut [f32],
    ) -> CommResult<()> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::ReduceScatterF32 {
            op,
            data: send.to_vec(),
        })? {
            WireResp::F32Vec(v) => {
                if v.len() != recv.len() {
                    return Err(CommError::SizeMismatch {
                        expected: recv.len() as u64,
                        actual: v.len() as u64,
                    });
                }
                recv.copy_from_slice(&v);
                Ok(())
            }
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn send_bytes(&self, comm: CommId, dst_rank: u32, tag: u32, payload: &[u8]) -> CommResult<()> {
        self.check_comm(comm)?;
        let (inline, shm_file) = self.stage_outgoing(payload)?;
        match self.rpc(&WireReq::SendBytes {
            dst_rank,
            tag,
            inline,
            shm_file,
        })? {
            WireResp::Unit => Ok(()),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn recv_bytes(&self, comm: CommId, src_rank: u32, tag: u32, dst: &mut [u8]) -> CommResult<()> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::RecvBytes { src_rank, tag })? {
            WireResp::Bytes { inline, shm_file } => {
                let bytes = self.read_incoming(inline, shm_file)?;
                if bytes.len() != dst.len() {
                    return Err(CommError::SizeMismatch {
                        expected: dst.len() as u64,
                        actual: bytes.len() as u64,
                    });
                }
                dst.copy_from_slice(&bytes);
                Ok(())
            }
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn barrier(&self, comm: CommId) -> CommResult<()> {
        <Self as HostCollective>::barrier(self, comm)
    }
}

impl EpRendezvousClient for HostClient {
    fn announce(&self, comm: CommId, _rank: u32, is_busy: bool) -> CommResult<()> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::EpAnnounce { is_busy })? {
            WireResp::Unit => Ok(()),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

    fn arrive(&self, comm: CommId, _rank: u32, local_tokens: u32) -> CommResult<RendezvousDecision> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::EpArrive { local_tokens })? {
            WireResp::Rendezvous(dec) => Ok(dec),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }
}
