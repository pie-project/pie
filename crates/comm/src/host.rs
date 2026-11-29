//! Cross-process UDS+SHM and TCP host collective, P2P, and stage-scoped EP
//! rendezvous coordinator + client (Rev 7 §3.4).

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Component, Path, PathBuf};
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
const MAX_RETAINED_RDV_EPOCHS: usize = 16;

/// Transport address for a [`HostCoordinator`] / [`HostClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransportAddr {
    Tcp(SocketAddr),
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

/// Refcounted barrier epoch: evicts completed entries once every participating rank has
/// read its result (eliminating unbounded RAM growth), and propagates errors to all
/// waiting sibling ranks (eliminating `SizeMismatch` deadlocks).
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
            let Some(&oldest) = self.completed.keys().next() else {
                break;
            };
            self.completed.remove(&oldest);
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
            barrier: BarrierEpoch::default(),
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

fn validate_shm_filename(name: &str) -> CommResult<&Path> {
    let p = Path::new(name);
    let mut comps = p.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(p),
        _ => Err(CommError::Transport(format!(
            "invalid shm filename `{name}`"
        ))),
    }
}

fn read_shm_payload(
    shm_dir: Option<&Path>,
    inline: Option<Vec<u8>>,
    shm_file: Option<String>,
) -> CommResult<Vec<u8>> {
    if let Some(name) = shm_file {
        let dir = shm_dir
            .ok_or_else(|| CommError::Transport("received shm_file without shm_dir".into()))?;
        let fname = validate_shm_filename(&name)?;
        let path = dir.join(fname);
        let bytes =
            fs::read(&path).map_err(|e| CommError::Transport(format!("shm read {name}: {e}")))?;
        let _ = fs::remove_file(&path);
        Ok(bytes)
    } else {
        Ok(inline.unwrap_or_default())
    }
}

impl CoordShared {
    fn mark_peer_disconnected(&self, rank: u32, detail: &str) {
        let mut st = self.state.lock().expect("comm lock poisoned");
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
        fs::write(dir.join(&name), bytes)
            .map_err(|e| CommError::Transport(format!("shm write: {e}")))?;
        Ok(Some(name))
    }

    fn encode_bytes_resp(&self, payload: Vec<u8>) -> CommResult<WireResp> {
        if let Some(name) = self.write_shm(&payload)? {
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
}

/// Generic refcounted barrier round for all host collectives.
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
    let mut acc = match op {
        ReduceOp::Sum => vec![0.0f32; len],
        ReduceOp::Max => vec![f32::NEG_INFINITY; len],
        ReduceOp::Min => vec![f32::INFINITY; len],
    };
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

/// Multi-rank host collective, P2P, and stage-scoped EP rendezvous coordinator
/// listening over UDS+SHM or TCP.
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
            None,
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
        fs::set_permissions(&socket_path, fs::Permissions::from_mode(0o600))
            .map_err(|e| CommError::Transport(format!("chmod 0600 uds: {e}")))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| CommError::Transport(format!("set_nonblocking: {e}")))?;
        Self::spawn_with_listener(
            TransportAddr::Uds {
                socket_path,
                shm_dir: shm_dir.clone(),
            },
            shm_dir,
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
        shm_dir: Option<PathBuf>,
        policy: HandshakePolicy,
        ep_rendezvous: Option<EpRendezvousConfig>,
        thread_name: &str,
        accept: impl FnMut() -> std::io::Result<Stream> + Send + 'static,
    ) -> CommResult<Self> {
        let shared = Arc::new(CoordShared {
            state: Mutex::new(CoordState::new(policy.expected_world_size, ep_rendezvous)?),
            policy,
            shm_dir,
            cv: Condvar::new(),
            shutdown: AtomicBool::new(false),
            shm_seq: AtomicU64::new(0),
        });
        let shared_bg = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name(thread_name.into())
            .spawn(move || accept_loop(accept, shared_bg))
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
        {
            let mut st = self.shared.state.lock().expect("comm lock poisoned");
            if st.faulted.is_none() {
                st.faulted = Some("coordinator shutting down".into());
            }
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        if let TransportAddr::Uds {
            socket_path,
            shm_dir,
        } = &self.addr
        {
            let _ = fs::remove_file(socket_path);
            if let Some(dir) = shm_dir {
                let _ = fs::remove_dir_all(dir);
            }
            if let Some(parent) = socket_path.parent() {
                let _ = fs::remove_dir(parent);
            }
        }
    }
}

fn accept_loop(
    mut accept: impl FnMut() -> std::io::Result<Stream>,
    shared: Arc<CoordShared>,
) {
    while !shared.shutdown.load(Ordering::Acquire) {
        match accept() {
            Ok(stream) => {
                let s = Arc::clone(&shared);
                let _ = std::thread::Builder::new()
                    .name("pie-comm-peer".into())
                    .spawn(move || handle_peer(stream, s));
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
            let acc = barrier_round(
                shared,
                rank,
                (op, value),
                |st| &mut st.u64_reduce,
                |_world, posts| {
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
            )?;
            Ok(WireResp::U64(acc))
        }
        WireReq::AllGatherU64 { value } => {
            let out = barrier_round(
                shared,
                rank,
                value,
                |st| &mut st.u64_gather,
                |world, posts| Ok((0..world).map(|r| posts[&r]).collect()),
            )?;
            Ok(WireResp::U64Vec(out))
        }
        WireReq::AllReduceF32 { op, data } => {
            let out = barrier_round(
                shared,
                rank,
                (op, data),
                |st| &mut st.f32_reduce,
                |world, posts| reduce_f32_vecs(world, op, posts),
            )?;
            Ok(WireResp::F32Vec(out))
        }
        WireReq::AllGatherBytes {
            inline,
            shm_file,
            byte_len,
        } => {
            let payload = read_shm_payload(shared.shm_dir.as_deref(), inline, shm_file)?;
            if payload.len() as u64 != byte_len {
                return Err(CommError::SizeMismatch {
                    expected: byte_len,
                    actual: payload.len() as u64,
                });
            }
            let gathered = barrier_round(
                shared,
                rank,
                payload,
                |st| &mut st.bytes_gather,
                |world, posts| {
                    let mut out = Vec::new();
                    for r in 0..world {
                        out.extend_from_slice(&posts[&r]);
                    }
                    Ok(out)
                },
            )?;
            shared.encode_bytes_resp(gathered)
        }
        WireReq::ReduceScatterF32 { op, data } => {
            let (chunk, full) = barrier_round(
                shared,
                rank,
                (op, data),
                |st| &mut st.f32_rs,
                |world, posts| {
                    let w = world as usize;
                    let len = posts[&0].1.len();
                    if !len.is_multiple_of(w) {
                        return Err(CommError::SizeMismatch {
                            expected: (len / w * w) as u64,
                            actual: len as u64,
                        });
                    }
                    let acc = reduce_f32_vecs(world, op, posts)?;
                    Ok((len / w, acc))
                },
            )?;
            let start = (rank as usize) * chunk;
            Ok(WireResp::F32Vec(full[start..start + chunk].to_vec()))
        }
        WireReq::SendBytes {
            dst_rank,
            tag,
            inline,
            shm_file,
        } => {
            let payload = read_shm_payload(shared.shm_dir.as_deref(), inline, shm_file)?;
            let mut st = shared.state.lock().expect("comm lock poisoned");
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
                let mut st = shared.state.lock().expect("comm lock poisoned");
                loop {
                    st.check_fault()?;
                    if let Some(q) = st.p2p.get_mut(&(src_rank, rank, tag))
                        && let Some(item) = q.pop_front()
                    {
                        break item;
                    }
                    st = shared.cv.wait(st).expect("comm lock poisoned");
                }
            };
            shared.encode_bytes_resp(payload)
        }
        WireReq::Barrier => {
            barrier_round(shared, rank, (), |st| &mut st.barrier, |_, _| Ok(()))?;
            Ok(WireResp::Unit)
        }
        WireReq::EpAnnounce { is_busy } => {
            let mut st = shared.state.lock().expect("comm lock poisoned");
            st.check_fault()?;
            let rdv = st.rendezvous.as_mut().ok_or_else(|| {
                CommError::Unsupported("EP rendezvous not enabled on coordinator".into())
            })?;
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
                let remaining = match rdv.first_arrival {
                    Some(t0) => grace.saturating_sub(t0.elapsed()),
                    None => grace,
                };
                if remaining.is_zero()
                    && let Some(dec) = rdv.machine.close_on_timeout()
                {
                    rdv.first_arrival = None;
                    rdv.record_completed(dec.clone());
                    shared.cv.notify_all();
                    return Ok(WireResp::Rendezvous(dec));
                }
                let (next_st, _) = shared
                    .cv
                    .wait_timeout(st, remaining)
                    .expect("comm lock poisoned");
                st = next_st;
            }
        }
        WireReq::Close => Ok(WireResp::Unit),
    }
}

/// Client handle connected to a [`HostCoordinator`] over UDS+SHM or TCP.
pub struct HostClient {
    comm: CommId,
    rank: u32,
    world_size: u32,
    shm_dir: Option<PathBuf>,
    stream: Mutex<Stream>,
    shm_seq: AtomicU64,
}

impl HostClient {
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
        let mut s = self.stream.lock().expect("comm lock poisoned");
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

    fn read_incoming(
        &self,
        inline: Option<Vec<u8>>,
        shm_file: Option<String>,
    ) -> CommResult<Vec<u8>> {
        read_shm_payload(self.shm_dir.as_deref(), inline, shm_file)
    }

    pub fn recv_bytes_vec(&self, comm: CommId, src_rank: u32, tag: u32) -> CommResult<Vec<u8>> {
        self.check_comm(comm)?;
        match self.rpc(&WireReq::RecvBytes { src_rank, tag })? {
            WireResp::Bytes { inline, shm_file } => self.read_incoming(inline, shm_file),
            other => Err(CommError::Transport(format!("unexpected resp: {other:?}"))),
        }
    }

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

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use super::*;

    #[test]
    fn validate_shm_filename_rejects_path_traversal() {
        assert!(validate_shm_filename("r0_123_0.shm").is_ok());
        assert!(validate_shm_filename("../secret").is_err());
        assert!(validate_shm_filename("/etc/passwd").is_err());
        assert!(validate_shm_filename("sub/file.shm").is_err());
        assert!(validate_shm_filename("").is_err());
    }

    #[test]
    fn barrier_round_evicts_epochs_and_unblocks_on_size_mismatch() {
        let comm = CommId(77);
        let coord = HostCoordinator::bind_tcp(
            SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            HandshakePolicy::open_loopback(comm, 2),
            None,
        )
        .expect("bind");
        let addr = coord.addr().clone();
        let c0 = HostClient::connect(&addr, CommHandshake::new(comm, 0, 2)).unwrap();
        let c1 = HostClient::connect(&addr, CommHandshake::new(comm, 1, 2)).unwrap();

        // 1. Valid rounds must evict completed epochs (no OOM retention).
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
        assert_eq!(r0, [4.0, 6.0]);
        assert_eq!(r1, [4.0, 6.0]);
        assert!(
            coord.shared.state.lock().unwrap().f32_reduce.completed.is_empty(),
            "completed barrier epochs must be evicted once all ranks read"
        );

        // 2. Mismatched lengths in AllReduceF32 & ReduceScatterF32 must wake BOTH ranks
        //    with Err(SizeMismatch) instead of deadlocking or panicking.
        let (e0, e1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let mut b = [1.0f32, 2.0];
                c0.all_reduce_f32(comm, ReduceOp::Sum, &mut b)
            });
            let h1 = s.spawn(|| {
                let mut b = [3.0f32];
                c1.all_reduce_f32(comm, ReduceOp::Sum, &mut b)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(e0, Err(CommError::SizeMismatch { .. })));
        assert!(matches!(e1, Err(CommError::SizeMismatch { .. })));

        let (rs0, rs1) = std::thread::scope(|s| {
            let h0 = s.spawn(|| {
                let mut out = [0.0f32; 2];
                c0.reduce_scatter_f32(comm, ReduceOp::Sum, &[1.0, 2.0, 3.0, 4.0], &mut out)
            });
            let h1 = s.spawn(|| {
                let mut out = [0.0f32; 1];
                c1.reduce_scatter_f32(comm, ReduceOp::Sum, &[1.0, 2.0], &mut out)
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        assert!(matches!(rs0, Err(CommError::SizeMismatch { .. })));
        assert!(matches!(rs1, Err(CommError::SizeMismatch { .. })));

        c0.close();
        c1.close();
    }
}
