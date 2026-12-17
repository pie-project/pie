//! Pull-based TLS 1.3 Rendezvous (`--rendezvous` / `--join`) and zero-knob
//! `NodeFacts` hardware/network auto-probing.
//!
//! Eliminates push-mode shard listeners, child-process launchers,
//! environment-variable rank/address hacks, and static topology files:
//! - Followers dial the leader (`--join <leader_addr>`), retrying `ECONNREFUSED`
//!   and transient network errors with exponential backoff so simultaneous startup
//!   never races.
//! - Every follower sends auto-probed [`NodeFacts`] (`host_id`, backend/device,
//!   usable VRAM, active NICs + subnet masks, and active macOS TB5 `rdma_enX`
//!   verbs devices).
//! - TP/PP shard followers receive [`JoinWelcome::Shard`] and serve [`ShardCore`]
//!   directly over that exact authenticated TLS 1.3 stream (zero inbound control
//!   ports on followers, zero runtimes).
//! - EP peer runtime followers (`--ep E`) receive [`JoinWelcome::EpRuntime`] and
//!   boot their own full runtime replica wired into the shared `EpGroupId` and
//!   `COMM_EP` collective/rendezvous coordinator.

use std::io;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener as StdTcpListener};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};
use comm::{
    CommAuth, CommChannelConfig, CommGroupKind, CommTopology, CommTransportKind,
    EpRendezvousConfig, HandshakePolicy, HostCoordinator, PeerEndpoint,
};
use engine::wire::{Backend, ShardHandshake};
use fabric::control::{EpGroupId, EpGroupMember, Role};
use rustls_pki_types::ServerName;
use serde::{Deserialize, Serialize};
use shard::remote::{
    ConnectedShardMeta, DEFAULT_ABORT_GRACE, MAX_CONCURRENT_HANDSHAKES, RejectCode, RemoteClient,
    build_client_tls_config, build_server_tls_config, ct_eq, load_auth_token_file,
    random_nonzero_u64, read_msg, remote_io_runtime, serve_connected_shard, write_msg,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_rustls::{TlsAcceptor, TlsConnector};

use crate::topology::{NetIfFact, NodeFacts};

pub const DEFAULT_JOIN_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(120);
const HANDSHAKE_IO_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JoinHello {
    pub handshake: ShardHandshake,
    pub auth_token: String,
    pub facts: NodeFacts,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpWelcome {
    pub ep_group: EpGroupMember,
    pub ep_wire_channel: CommChannelConfig,
    pub model: crate::config::ModelConfig,
    pub max_context: Option<u32>,
    pub pp: u32,
    pub tp: u32,
    pub expert_replicas: u32,
    pub controller_addr: String,
    pub role: Role,
    pub gateways: Vec<String>,
    pub sub_followers: u32,
    /// The leader's `[routes]`: each EP runtime answers the same paths with
    /// the same drivers, so a follower mounts these.
    #[serde(default)]
    pub routes: std::collections::BTreeMap<String, crate::config::RouteConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum JoinWelcome {
    Shard,
    EpRuntime(Box<EpWelcome>),
    Redirect { leader_addr: String },
    Rejected { code: RejectCode, reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EpFollowerReady {
    sub_rendezvous_port: Option<u16>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum EpWatchFrame {
    Ping,
    Pong,
    CleanShutdown,
}

/// Keeps TLS control links between an EP leader and its EP runtime peers alive.
/// If any peer drops unexpectedly while serving, fires `trigger_fatal_shard_fault`
/// so this process drains in-flight turns and exits non-zero.
pub struct EpWatchGuard {
    clean_shutdown: Arc<AtomicBool>,
    shutdown_txs: Mutex<Vec<tokio::sync::oneshot::Sender<()>>>,
}

impl EpWatchGuard {
    fn new(
        clean_shutdown: Arc<AtomicBool>,
        shutdown_txs: Vec<tokio::sync::oneshot::Sender<()>>,
    ) -> Self {
        Self {
            clean_shutdown,
            shutdown_txs: Mutex::new(shutdown_txs),
        }
    }

    pub fn mark_clean_shutdown(&self) {
        self.clean_shutdown.store(true, Ordering::Release);
        if let Ok(mut txs) = self.shutdown_txs.lock() {
            for tx in txs.drain(..) {
                let _ = tx.send(());
            }
        }
    }
}

impl Drop for EpWatchGuard {
    fn drop(&mut self) {
        self.mark_clean_shutdown();
    }
}

fn spawn_ep_peer_watch<S>(
    mut stream: S,
    peer_label: String,
    clean_shutdown: Arc<AtomicBool>,
) -> Result<tokio::sync::oneshot::Sender<()>>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let rt = remote_io_runtime().map_err(anyhow::Error::from)?;
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel::<()>();
    rt.spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(2));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = &mut stop_rx => {
                    let _ = write_msg(&mut stream, &EpWatchFrame::CleanShutdown).await;
                    return;
                }
                _ = tick.tick() => {
                    if write_msg(&mut stream, &EpWatchFrame::Ping).await.is_err() {
                        if !clean_shutdown.load(Ordering::Acquire) {
                            shard::group::trigger_fatal_shard_fault(format!(
                                "EP peer {peer_label} control link write failed"
                            ));
                        }
                        return;
                    }
                }
                msg = read_msg::<_, EpWatchFrame>(&mut stream) => {
                    match msg {
                        Ok(EpWatchFrame::Ping) => {
                            let _ = write_msg(&mut stream, &EpWatchFrame::Pong).await;
                        }
                        Ok(EpWatchFrame::Pong) => {}
                        Ok(EpWatchFrame::CleanShutdown) | Err(_) => {
                            if !clean_shutdown.load(Ordering::Acquire) {
                                shard::group::trigger_fatal_shard_fault(format!(
                                    "EP peer {peer_label} disconnected"
                                ));
                            }
                            return;
                        }
                    }
                }
            }
        }
    });
    Ok(stop_tx)
}

pub struct JoinedShard {
    pub shard: shard::Shard,
    pub facts: NodeFacts,
    pub peer_ip: IpAddr,
    pub local_ip_for_peer: IpAddr,
}

pub struct RendezvousMesh {
    pub joined_shards: Vec<JoinedShard>,
    pub ep_group: Option<EpGroupMember>,
    pub ep_wire_channel: Option<CommChannelConfig>,
    pub ep_coordinators: Vec<HostCoordinator>,
    pub ep_watch_guard: Option<EpWatchGuard>,
}

/// Configuration for opening a local shard backend on a `--join` follower.
#[derive(Debug, Clone)]
pub struct FollowerBackendConfig {
    pub engine: String,
    pub device: Option<String>,
    pub auth_token: Option<String>,
    pub seed: Option<u64>,
    pub checkpoint_override: Option<PathBuf>,
    pub cache_dir: PathBuf,
    pub profile: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub kernels_dir: Option<PathBuf>,
    pub diagnostics: Option<String>,
    pub budget_device: Option<u64>,
    pub snapshot_dir: Option<PathBuf>,
    pub abort_grace: Duration,
    pub exit_on_fatal_disconnect: bool,
}

pub fn load_optional_token_file(path: Option<&Path>) -> Result<Option<String>> {
    match path {
        Some(p) => Ok(Some(load_auth_token_file(p).map_err(anyhow::Error::from)?)),
        None => Ok(None),
    }
}

/// Validates that `engine_kind` is compiled into this binary before opening
/// network sockets or waiting on peers.
pub fn validate_engine_compiled(engine_kind: &str) -> Result<()> {
    match engine_kind {
        "cpu" => Ok(()),
        #[cfg(feature = "backend-cuda")]
        "cuda" => Ok(()),
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => Ok(()),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(()),
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok(()),
        other => bail!("unsupported or disabled engine `{other}` in this build"),
    }
}

/// Opens a local [`Backend`] for a `--join` shard follower.
pub fn open_follower_backend(cfg: &FollowerBackendConfig) -> Result<Box<dyn Backend>> {
    let engine_kind = cfg.engine.to_ascii_lowercase();
    validate_engine_compiled(&engine_kind)?;
    runtime::catalog::set_overlay_dir(cfg.models_dir.as_deref()).map_err(|e| anyhow!("{}", e.0))?;
    poem_compiler::kernels::set_kernel_overlay_dir(cfg.kernels_dir.clone());
    let profiles_path = cfg
        .profile
        .clone()
        .unwrap_or_else(|| cfg.cache_dir.join("profiles"));
    let shard_snapshot_dir = cfg.snapshot_dir.as_ref().map(|d| d.join("shards"));

    let _ = (
        &cfg.device,
        &cfg.checkpoint_override,
        &cfg.diagnostics,
        cfg.budget_device,
        &profiles_path,
        &shard_snapshot_dir,
    );

    #[cfg(any(
        feature = "backend-cuda",
        feature = "vulkan",
        feature = "wgpu",
        all(feature = "metal", target_vendor = "apple")
    ))]
    let wrap = |eng: crate::backend::DriverBox| -> Box<dyn Backend> {
        let mut core = shard::ShardCore::new(eng).with_blob_cache_dir(cfg.cache_dir.join("blobs"));
        if let Some(snap) = &shard_snapshot_dir {
            core = core.with_snapshot_dir(snap.clone());
        }
        if let Some(tok) = &cfg.auth_token {
            core = core.with_auth_token(tok.clone());
        }
        if let Some(ckpt) = &cfg.checkpoint_override {
            core = core.with_checkpoint_override(ckpt.clone());
        }
        if let Some(bytes) = cfg.budget_device {
            core = core.with_device_budget(bytes);
        }
        Box::new(core)
    };

    #[cfg(any(feature = "vulkan", feature = "wgpu"))]
    let dev_idx = || -> u32 {
        cfg.device
            .as_deref()
            .and_then(|d| d.split_once(':').map(|(_, i)| i))
            .and_then(|i| i.parse().ok())
            .unwrap_or(0)
    };

    match engine_kind.as_str() {
        "cpu" => {
            let mut cpu = match cfg.seed {
                Some(s) => backend_cpu::CpuBackend::deterministic(s),
                None => backend_cpu::CpuBackend::from_checkpoint(),
            };
            if let Some(tok) = &cfg.auth_token {
                cpu = cpu.with_auth_token(tok.clone());
            }
            Ok(Box::new(
                cpu.with_contract(runtime::engine::load::contract_for),
            ))
        }
        #[cfg(feature = "backend-cuda")]
        "cuda" => {
            let boot = backend_cuda::DeviceBoot {
                ordinal: backend_cuda::ordinal_of(cfg.device.as_deref().unwrap_or("cuda:0")),
                world: backend_cuda::World::default(),
                comm: None,
                knobs: backend_cuda::Knobs {
                    profiles: Some(profiles_path.clone()),
                    measuring: engine::rates::Measuring::of(false),
                    ..backend_cuda::Knobs::default()
                },
                cache_dir: Some(cfg.cache_dir.clone()),
            };
            let eng = backend_cuda::open(boot, runtime::engine::load::contract_for)
                .map_err(|e| anyhow!("open cuda shard backend: {e}"))?;
            Ok(wrap(Box::new(eng)))
        }
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => {
            let boot_doc = crate::backend::metal_boot_doc(
                cfg.diagnostics.as_deref(),
                &profiles_path,
                &cfg.cache_dir,
                false,
            );
            let eng = backend_metal::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                .map_err(|e| anyhow!("open metal shard backend: {e}"))?;
            Ok(wrap(Box::new(eng)))
        }
        #[cfg(feature = "vulkan")]
        "vulkan" => {
            let boot_doc = crate::backend::vulkan_boot_doc(
                dev_idx(),
                false,
                None,
                &profiles_path,
                &cfg.cache_dir,
                false,
            );
            let eng =
                backend_vulkan::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                    .map_err(|e| anyhow!("open vulkan shard backend: {e}"))?;
            Ok(wrap(Box::new(eng)))
        }
        #[cfg(feature = "wgpu")]
        "wgpu" => {
            let boot_doc = crate::backend::wgpu_boot_doc(
                dev_idx(),
                "high-performance",
                None,
                &profiles_path,
                false,
            );
            let eng = backend_wgpu::open(boot_doc.as_bytes(), runtime::engine::load::contract_for)
                .map_err(|e| anyhow!("open wgpu shard backend: {e}"))?;
            Ok(wrap(Box::new(eng)))
        }
        other => bail!("unsupported shard engine `{other}`"),
    }
}

/// Probes [`NodeFacts`] for this host/device without requiring manual flags or
/// environment variables.
pub fn probe_node_facts(
    backend_kind: &str,
    device: Option<&str>,
    budget_device: Option<u64>,
) -> Result<NodeFacts> {
    let kind = backend_kind.to_ascii_lowercase();
    let device_ordinal = device
        .and_then(|d| d.split_once(':').map(|(_, idx)| idx).or(Some(d)))
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let p2p_ports = reserve_distinct_ports()?;
    let fire_ceiling = static_fire_ceiling(&kind);
    let usable_device_bytes = budget_device.unwrap_or_else(|| default_usable_bytes(&kind));
    Ok(NodeFacts {
        host_id: probe_host_id(),
        backend_kind: kind,
        device_ordinal,
        usable_device_bytes,
        fire_ceiling,
        p2p_ports,
        interfaces: probe_net_interfaces(),
    })
}

fn reserve_distinct_ports() -> Result<[u16; 2]> {
    let l0 = StdTcpListener::bind("0.0.0.0:0").context("probe ephemeral P2P data port 0")?;
    let l1 = StdTcpListener::bind("0.0.0.0:0").context("probe ephemeral P2P data port 1")?;
    Ok([l0.local_addr()?.port(), l1.local_addr()?.port()])
}

fn static_fire_ceiling(kind: &str) -> Option<engine::load::FireCeiling> {
    match kind {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        "metal" => Some(backend_metal::api::FIRE_CEILING),
        "vulkan" | "wgpu" => Some(engine::load::FireCeiling {
            lanes: 512,
            tokens: 10240,
            page_size: None,
            context: Default::default(),
        }),
        _ => None,
    }
}

fn default_usable_bytes(kind: &str) -> u64 {
    if kind == "metal"
        && let Some(bytes) = crate::backend::unified_device_capacity(poem_ir::Platform::Metal)
        && bytes > 0
    {
        return bytes;
    }
    8u64 << 30
}

fn probe_host_id() -> String {
    #[cfg(target_os = "linux")]
    for path in ["/etc/machine-id", "/var/lib/dbus/machine-id"] {
        if let Ok(raw) = std::fs::read_to_string(path) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[allow(unsafe_code)]
    {
        let mut uuid = [0u8; 16];
        let mut ts = libc::timespec {
            tv_sec: 1,
            tv_nsec: 0,
        };
        // SAFETY: `uuid` is a valid 16-byte buffer and `ts` is a valid `timespec`
        // for `gethostuuid(3)` in macOS libSystem.
        if unsafe { libc::gethostuuid(uuid.as_mut_ptr(), &raw mut ts) } == 0 {
            return uuid.iter().map(|b| format!("{b:02x}")).collect();
        }
    }

    #[cfg(unix)]
    #[allow(unsafe_code)]
    {
        let mut buf = [0u8; 256];
        // SAFETY: `buf` is a writable 256-byte buffer passed with its exact length.
        if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } == 0 {
            let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let host = String::from_utf8_lossy(&buf[..len]).trim().to_string();
            if !host.is_empty() {
                return host;
            }
        }
    }

    "pie-local-host".to_string()
}

fn probe_net_interfaces() -> Vec<NetIfFact> {
    #[cfg(unix)]
    {
        probe_net_interfaces_unix()
    }
    #[cfg(not(unix))]
    {
        Vec::new()
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn probe_net_interfaces_unix() -> Vec<NetIfFact> {
    use std::ffi::CStr;
    use std::net::Ipv6Addr;

    let active_rdma = comm::tb_rdma::active_rdma_devices();
    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: `getifaddrs` initializes `head` to a newly allocated linked list on 0.
    if unsafe { libc::getifaddrs(&raw mut head) } != 0 || head.is_null() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut cur = head;
    while !cur.is_null() {
        // SAFETY: `cur` is a valid node in the list returned by `getifaddrs`.
        let ifa = unsafe { &*cur };
        cur = ifa.ifa_next;
        let flags = ifa.ifa_flags as i32;
        if (flags & libc::IFF_UP) == 0 || (flags & libc::IFF_LOOPBACK) != 0 {
            continue;
        }
        if ifa.ifa_addr.is_null() || ifa.ifa_netmask.is_null() || ifa.ifa_name.is_null() {
            continue;
        }
        // SAFETY: `ifa_name` is a NUL-terminated C string valid until `freeifaddrs`.
        let if_name = unsafe { CStr::from_ptr(ifa.ifa_name) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: `ifa_addr` is non-null; reading `sa_family` is valid for every `sockaddr`.
        let family = i32::from(unsafe { (*ifa.ifa_addr).sa_family });
        let (ip, prefix_len) = if family == libc::AF_INET {
            // SAFETY: `sa_family == AF_INET` and non-null checks above guarantee `sockaddr_in` layout.
            let (addr_in, mask_in) = unsafe {
                (
                    &*(ifa.ifa_addr as *const libc::sockaddr_in),
                    &*(ifa.ifa_netmask as *const libc::sockaddr_in),
                )
            };
            let ip = IpAddr::V4(Ipv4Addr::from(u32::from_be(addr_in.sin_addr.s_addr)));
            let mask = u32::from_be(mask_in.sin_addr.s_addr);
            let prefix = mask.leading_ones() as u8;
            (ip, prefix)
        } else if family == libc::AF_INET6 {
            // SAFETY: `sa_family == AF_INET6` and non-null checks above guarantee `sockaddr_in6` layout.
            let (addr6, mask6) = unsafe {
                (
                    &*(ifa.ifa_addr as *const libc::sockaddr_in6),
                    &*(ifa.ifa_netmask as *const libc::sockaddr_in6),
                )
            };
            let v6 = Ipv6Addr::from(addr6.sin6_addr.s6_addr);
            if v6.is_unicast_link_local() || v6.is_loopback() {
                continue;
            }
            let mask = u128::from_be_bytes(mask6.sin6_addr.s6_addr);
            let prefix = mask.leading_ones() as u8;
            (IpAddr::V6(v6), prefix)
        } else {
            continue;
        };
        if prefix_len == 0 {
            continue;
        }
        let rdma_candidate = format!("rdma_{if_name}");
        let rdma_device = active_rdma
            .iter()
            .any(|d| d == &rdma_candidate)
            .then_some(rdma_candidate);
        out.push(NetIfFact {
            if_name,
            ip,
            prefix_len,
            rdma_device,
        });
    }

    // SAFETY: frees the list allocated by `getifaddrs`.
    unsafe {
        libc::freeifaddrs(head);
    }
    out
}

struct AcceptedFollower {
    tls: tokio_rustls::server::TlsStream<TcpStream>,
    peer_addr: SocketAddr,
    local_addr: SocketAddr,
    facts: NodeFacts,
}

/// TLS 1.3 Pull-Rendezvous Listener bound on the Leader (`--rendezvous <bind_addr>`).
pub struct RendezvousListener {
    local_addr: SocketAddr,
    cert_sha256: [u8; 32],
    rx: mpsc::UnboundedReceiver<AcceptedFollower>,
    accept_task: tokio::task::JoinHandle<()>,
}

impl Drop for RendezvousListener {
    fn drop(&mut self) {
        self.accept_task.abort();
    }
}

impl RendezvousListener {
    pub fn bind(addr: SocketAddr, auth_token: Option<String>) -> Result<Self> {
        Self::bind_with_handshake_timeout(addr, auth_token, HANDSHAKE_IO_TIMEOUT)
    }

    fn bind_with_handshake_timeout(
        addr: SocketAddr,
        auth_token: Option<String>,
        handshake_timeout: Duration,
    ) -> Result<Self> {
        let (tls_cfg, cert_sha256) = build_server_tls_config().map_err(anyhow::Error::from)?;
        let std_listener =
            StdTcpListener::bind(addr).with_context(|| format!("bind rendezvous on {addr}"))?;
        std_listener
            .set_nonblocking(true)
            .context("set rendezvous listener nonblocking")?;
        let local_addr = std_listener.local_addr()?;
        let rt = remote_io_runtime().map_err(anyhow::Error::from)?;
        let (tx, rx) = mpsc::unbounded_channel::<AcceptedFollower>();
        let expected_token = auth_token.unwrap_or_default();
        let expected_hs = ShardHandshake::default();
        let acceptor = TlsAcceptor::from(tls_cfg);

        let accept_task = rt.spawn(async move {
            let Ok(listener) = TcpListener::from_std(std_listener) else {
                return;
            };
            let handshake_sem = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_HANDSHAKES));
            while let Ok((tcp, peer_addr)) = listener.accept().await {
                let Ok(permit) = Arc::clone(&handshake_sem).try_acquire_owned() else {
                    tracing::warn!(%peer_addr, "rendezvous rejected connection: concurrent handshake limit reached");
                    drop(tcp);
                    continue;
                };
                let _ = tcp.set_nodelay(true);
                let Ok(local_addr) = tcp.local_addr() else {
                    continue;
                };
                let acceptor = acceptor.clone();
                let tx = tx.clone();
                let expected_token = expected_token.clone();
                let expected_hs = expected_hs.clone();
                tokio::spawn(async move {
                    let Ok(Ok(mut tls)) =
                        tokio::time::timeout(handshake_timeout, acceptor.accept(tcp)).await
                    else {
                        return;
                    };
                    let Ok(Ok(hello)) = tokio::time::timeout(
                        handshake_timeout,
                        read_msg::<_, JoinHello>(&mut tls),
                    )
                    .await
                    else {
                        return;
                    };
                    drop(permit);
                    if !ct_eq(hello.auth_token.as_bytes(), expected_token.as_bytes()) {
                        let _ = write_msg(
                            &mut tls,
                            &JoinWelcome::Rejected {
                                code: RejectCode::AuthFailed,
                                reason: "invalid or missing bearer auth token".into(),
                            },
                        )
                        .await;
                        return;
                    }
                    if let Err(err) = hello.handshake.verify(&expected_hs) {
                        let _ = write_msg(
                            &mut tls,
                            &JoinWelcome::Rejected {
                                code: RejectCode::AbiMismatch,
                                reason: err.to_string(),
                            },
                        )
                        .await;
                        return;
                    }
                    let _ = tx.send(AcceptedFollower {
                        tls,
                        peer_addr,
                        local_addr,
                        facts: hello.facts,
                    });
                });
            }
        });

        Ok(Self {
            local_addr,
            cert_sha256,
            rx,
            accept_task,
        })
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[must_use]
    pub fn cert_sha256(&self) -> [u8; 32] {
        self.cert_sha256
    }

    /// Waits for `expected_followers` shard followers to `--join` and converts
    /// each live TLS 1.3 connection directly into a [`JoinedShard`].
    pub async fn collect_shards(
        &mut self,
        expected_followers: usize,
        timeout: Duration,
    ) -> Result<Vec<JoinedShard>> {
        if expected_followers == 0 {
            return Ok(Vec::new());
        }
        let followers = self.wait_for_followers(expected_followers, timeout).await?;
        promote_to_shards(followers).await
    }

    /// Collects all `(ep * pp * tp) - 1` followers for a 3D `(ep, pp, tp)` mesh:
    /// promotes `(ep - 1)` followers to `EpRuntime` peers (redirecting `(pp * tp - 1)`
    /// shard followers to each when `pp * tp > 1`) and `(pp * tp - 1)` followers to
    /// the Leader's own [`JoinedShard`]s.
    pub async fn collect_full_mesh(
        &mut self,
        ep: u32,
        pp: u32,
        tp: u32,
        cfg: &crate::Config,
        auth_token: Option<&str>,
        timeout: Duration,
    ) -> Result<RendezvousMesh> {
        ensure!(
            ep >= 1 && pp >= 1 && tp >= 1,
            "mesh dimensions must be >= 1"
        );
        let per_replica = (pp as usize)
            .checked_mul(tp as usize)
            .ok_or_else(|| anyhow!("pp * tp overflow"))?;
        let total = (ep as usize)
            .checked_mul(per_replica)
            .ok_or_else(|| anyhow!("ep * pp * tp overflow"))?;
        let needed = total.saturating_sub(1);
        if needed == 0 {
            return Ok(RendezvousMesh {
                joined_shards: Vec::new(),
                ep_group: None,
                ep_wire_channel: None,
                ep_coordinators: Vec::new(),
                ep_watch_guard: None,
            });
        }

        let mut followers = self.wait_for_followers(needed, timeout).await?;
        if ep == 1 {
            return Ok(RendezvousMesh {
                joined_shards: promote_to_shards(followers).await?,
                ep_group: None,
                ep_wire_channel: None,
                ep_coordinators: Vec::new(),
                ep_watch_guard: None,
            });
        }

        // EP > 1: set up a collision-free random group id, COMM_EP coordinator with
        // StageRendezvous, and promote `ep - 1` followers to `EpRuntime`.
        let group_id = EpGroupId(random_nonzero_u64().map_err(anyhow::Error::from)?);
        let all_loopback = followers.iter().all(|f| f.peer_addr.ip().is_loopback());
        let bind_ip: IpAddr = if all_loopback {
            Ipv4Addr::LOCALHOST.into()
        } else {
            Ipv4Addr::UNSPECIFIED.into()
        };
        let mut policy = HandshakePolicy::open_loopback(poem_compiler::project::COMM_EP, ep);
        if let Some(tok) = auth_token {
            policy = policy.with_shared_secret("shard-auth", tok.to_string());
        }
        let ep_rdv = EpRendezvousConfig {
            comm: poem_compiler::project::COMM_EP,
            stage: 0,
            ep_size: ep,
            straggler_grace_us: 2_000,
        };
        let ep_coord = HostCoordinator::bind_tcp(SocketAddr::new(bind_ip, 0), policy, Some(ep_rdv))
            .map_err(|e| anyhow!("bind COMM_EP coordinator: {e}"))?;
        let ep_coord_port = match ep_coord.addr() {
            comm::TransportAddr::Tcp(sa) => sa.port(),
            #[cfg(unix)]
            comm::TransportAddr::Uds(_) => unreachable!("bound TCP"),
        };
        let comm_auth = match auth_token {
            Some(_) => CommAuth::SharedSecret {
                token_id: "shard-auth".into(),
            },
            None => CommAuth::None,
        };

        let sub_followers = u32::try_from(per_replica.saturating_sub(1)).unwrap_or(0);
        let ep_runtime_count = (ep as usize) - 1;
        let ep_followers: Vec<AcceptedFollower> = followers.drain(..ep_runtime_count).collect();
        let mut remaining_shards = followers;

        let rt = remote_io_runtime().map_err(anyhow::Error::from)?;
        let clean_shutdown = Arc::new(AtomicBool::new(false));
        let mut watch_txs = Vec::with_capacity(ep_runtime_count);

        for (idx, mut follower) in ep_followers.into_iter().enumerate() {
            let assigned_rank = u32::try_from(idx + 1).unwrap();
            let adv_ip = if follower.local_addr.ip().is_unspecified() {
                IpAddr::V4(Ipv4Addr::LOCALHOST)
            } else {
                follower.local_addr.ip()
            };
            let coord_addr_for_peer = SocketAddr::new(adv_ip, ep_coord_port).to_string();
            let controller_for_peer =
                rewrite_loopback_for_peer(&cfg.cluster.controller, adv_ip, follower.peer_addr.ip());
            let wire_ch =
                build_ep_wire_channel(ep, assigned_rank, &coord_addr_for_peer, comm_auth.clone());
            let welcome = EpWelcome {
                ep_group: EpGroupMember {
                    group: group_id,
                    ep_rank: assigned_rank,
                    ep_size: ep,
                },
                ep_wire_channel: wire_ch,
                model: cfg.model.clone(),
                max_context: cfg.engine.max_context,
                pp,
                tp,
                expert_replicas: cfg.engine.expert_replicas,
                controller_addr: controller_for_peer,
                role: cfg.cluster.role,
                gateways: cfg.cluster.gateways.clone(),
                sub_followers,
                routes: cfg.routes.clone(),
            };

            tokio::time::timeout(
                HANDSHAKE_IO_TIMEOUT,
                write_msg(
                    &mut follower.tls,
                    &JoinWelcome::EpRuntime(Box::new(welcome)),
                ),
            )
            .await
            .context("send EpWelcome timed out")?
            .context("send EpWelcome")?;

            let sub_port = if sub_followers > 0 {
                let ready: EpFollowerReady =
                    tokio::time::timeout(HANDSHAKE_IO_TIMEOUT, read_msg(&mut follower.tls))
                        .await
                        .context("read EpFollowerReady timed out")?
                        .context("read EpFollowerReady")?;
                ready.sub_rendezvous_port
            } else {
                None
            };

            if sub_followers > 0 {
                let port = sub_port.ok_or_else(|| {
                    anyhow!("EP rank {assigned_rank} reported no sub-rendezvous port")
                })?;
                let target_addr = SocketAddr::new(follower.peer_addr.ip(), port).to_string();
                let redirect_batch: Vec<AcceptedFollower> =
                    remaining_shards.drain(..(sub_followers as usize)).collect();
                for mut sf in redirect_batch {
                    let target = target_addr.clone();
                    rt.spawn(async move {
                        let _ = tokio::time::timeout(
                            HANDSHAKE_IO_TIMEOUT,
                            write_msg(
                                &mut sf.tls,
                                &JoinWelcome::Redirect {
                                    leader_addr: target,
                                },
                            ),
                        )
                        .await;
                    });
                }
            }

            watch_txs.push(spawn_ep_peer_watch(
                follower.tls,
                format!("ep_rank={assigned_rank} ({})", follower.peer_addr),
                Arc::clone(&clean_shutdown),
            )?);
        }

        let leader_coord_addr =
            SocketAddr::new(Ipv4Addr::LOCALHOST.into(), ep_coord_port).to_string();
        let leader_wire = build_ep_wire_channel(ep, 0, &leader_coord_addr, comm_auth);

        Ok(RendezvousMesh {
            joined_shards: promote_to_shards(remaining_shards).await?,
            ep_group: Some(EpGroupMember {
                group: group_id,
                ep_rank: 0,
                ep_size: ep,
            }),
            ep_wire_channel: Some(leader_wire),
            ep_coordinators: vec![ep_coord],
            ep_watch_guard: Some(EpWatchGuard::new(clean_shutdown, watch_txs)),
        })
    }

    async fn wait_for_followers(
        &mut self,
        expected: usize,
        timeout: Duration,
    ) -> Result<Vec<AcceptedFollower>> {
        let listen_addr = self.local_addr;
        let deadline = tokio::time::Instant::now() + timeout;
        let mut collected: Vec<AcceptedFollower> = Vec::with_capacity(expected);
        while collected.len() < expected {
            tracing::info!(
                %listen_addr,
                joined = collected.len(),
                expected,
                "waiting for followers to --join rendezvous"
            );
            let next = tokio::time::timeout_at(deadline, self.rx.recv())
                .await
                .map_err(|_| {
                    anyhow!(
                        "rendezvous on {listen_addr} timed out after {}s ({}/{} followers joined)",
                        timeout.as_secs(),
                        collected.len(),
                        expected
                    )
                })?
                .ok_or_else(|| anyhow!("rendezvous listener closed unexpectedly"))?;
            // Drop any earlier waiting follower whose TCP peer already closed/reset while waiting,
            // using a non-destructive `MSG_PEEK` probe so live TLS streams lose zero bytes.
            let mut alive = Vec::with_capacity(collected.len() + 1);
            for peer in collected.drain(..) {
                if !stream_peer_closed(&peer.tls).await {
                    alive.push(peer);
                }
            }
            alive.push(next);
            collected = alive;
        }
        Ok(collected)
    }
}

/// Non-destructively probes whether the peer of a waiting `TlsStream<TcpStream>`
/// has closed or reset its TCP socket without consuming any unread TLS bytes.
async fn stream_peer_closed(tls: &tokio_rustls::server::TlsStream<TcpStream>) -> bool {
    let tcp = tls.get_ref().0;
    let mut probe = [0u8; 1];
    tokio::select! {
        biased;
        res = tcp.peek(&mut probe) => matches!(res, Ok(0) | Err(_)),
        () = std::future::ready(()) => false,
    }
}

async fn promote_to_shards(followers: Vec<AcceptedFollower>) -> Result<Vec<JoinedShard>> {
    let mut out = Vec::with_capacity(followers.len());
    for mut f in followers {
        let peer_addr = f.peer_addr;
        let local_ip = f.local_addr.ip();
        let facts = f.facts;
        tokio::time::timeout(
            HANDSHAKE_IO_TIMEOUT,
            write_msg(&mut f.tls, &JoinWelcome::Shard),
        )
        .await
        .context("send JoinWelcome::Shard timed out")?
        .context("send JoinWelcome::Shard")?;
        let advertise: Vec<String> = facts.interfaces.iter().map(|i| i.ip.to_string()).collect();
        let client = RemoteClient::from_stream(
            f.tls,
            ConnectedShardMeta {
                peer_label: peer_addr.to_string(),
                backend_kind: facts.backend_kind.clone(),
                data_port: Some(facts.p2p_ports[0]),
                comm_advertise: advertise,
                fire_ceiling: facts.fire_ceiling,
            },
        )
        .map_err(anyhow::Error::from)?;
        out.push(JoinedShard {
            shard: shard::Shard::from_remote_client(client),
            facts,
            peer_ip: peer_addr.ip(),
            local_ip_for_peer: local_ip,
        });
    }
    Ok(out)
}

fn build_ep_wire_channel(
    ep_size: u32,
    local_rank: u32,
    coord_addr: &str,
    auth: CommAuth,
) -> CommChannelConfig {
    let peers = (0..ep_size)
        .filter(|&r| r != local_rank)
        .map(|r| PeerEndpoint {
            rank: r,
            node_id: "ep-coord".into(),
            address: coord_addr.to_string(),
            device_ordinal: None,
            trunks: Vec::new(),
        })
        .collect();
    CommChannelConfig {
        id: poem_compiler::project::COMM_EP,
        kind: CommGroupKind::Ep { stage: 0 },
        transport: CommTransportKind::Tcp,
        world_size: ep_size,
        local_rank,
        peers,
        auth,
        topology: CommTopology::Star,
        listen_addr: None,
    }
}

fn rewrite_loopback_for_peer(controller: &str, leader_ip: IpAddr, peer_ip: IpAddr) -> String {
    if peer_ip.is_loopback() || leader_ip.is_loopback() || leader_ip.is_unspecified() {
        return controller.to_string();
    }
    let raw = controller.strip_prefix("tcp://").unwrap_or(controller);
    if let Ok(sa) = raw.parse::<SocketAddr>()
        && (sa.ip().is_loopback() || sa.ip().is_unspecified())
    {
        return SocketAddr::new(leader_ip, sa.port()).to_string();
    }
    controller.to_string()
}

pub enum JoinOutcome {
    /// Follower served as a headless TP/PP shard until clean coordinator shutdown.
    ShardServed,
    /// Follower was assigned an EP runtime rank and is ready to boot its `Runtime`.
    EpRuntimeBoot {
        welcome: Box<EpWelcome>,
        sub_shards: Vec<JoinedShard>,
        leader_watch: EpWatchGuard,
    },
}

/// Connects to `leader_addr` (`--join`), retrying startup `ECONNREFUSED` /
/// unreachable errors with exponential backoff up to `timeout`, and either runs
/// the follower as a connected `Shard` or returns [`JoinOutcome::EpRuntimeBoot`].
pub async fn join_cluster(
    leader_addr: &str,
    follower_cfg: FollowerBackendConfig,
    expected_cert_sha256: Option<[u8; 32]>,
    timeout: Duration,
) -> Result<JoinOutcome> {
    validate_engine_compiled(&follower_cfg.engine.to_ascii_lowercase())?;
    let facts = probe_node_facts(
        &follower_cfg.engine,
        follower_cfg.device.as_deref(),
        follower_cfg.budget_device,
    )?;
    let tls_cfg = build_client_tls_config(expected_cert_sha256).map_err(anyhow::Error::from)?;
    let auth_token = follower_cfg.auth_token.clone().unwrap_or_default();
    let deadline = Instant::now() + timeout;
    let mut target = leader_addr
        .strip_prefix("tcp://")
        .unwrap_or(leader_addr)
        .to_string();

    loop {
        let tcp = dial_with_retry(&target, deadline).await?;
        let _ = tcp.set_nodelay(true);
        let sn = ServerName::try_from("pie-shard.local").expect("static DNS name");
        let mut tls = tokio::time::timeout(
            HANDSHAKE_IO_TIMEOUT,
            TlsConnector::from(Arc::clone(&tls_cfg)).connect(sn, tcp),
        )
        .await
        .with_context(|| format!("TLS 1.3 handshake with {target} timed out"))?
        .with_context(|| format!("TLS 1.3 handshake with {target} failed"))?;

        let hello = JoinHello {
            handshake: ShardHandshake::default(),
            auth_token: auth_token.clone(),
            facts: facts.clone(),
        };
        tokio::time::timeout(HANDSHAKE_IO_TIMEOUT, write_msg(&mut tls, &hello))
            .await
            .context("sending JoinHello timed out")?
            .context("sending JoinHello")?;

        let welcome: JoinWelcome = tokio::time::timeout(
            deadline
                .saturating_duration_since(Instant::now())
                .max(HANDSHAKE_IO_TIMEOUT),
            read_msg(&mut tls),
        )
        .await
        .context("waiting for JoinWelcome from rendezvous leader timed out")?
        .context("reading JoinWelcome")?;

        match welcome {
            JoinWelcome::Redirect { leader_addr: next } => {
                tracing::info!(from = %target, to = %next, "redirected to EP replica sub-rendezvous");
                target = next;
            }
            JoinWelcome::Rejected { code, reason } => {
                bail!("rendezvous leader {target} rejected join ({code:?}): {reason}");
            }
            JoinWelcome::Shard => {
                let backend = open_follower_backend(&follower_cfg)?;
                tracing::info!(
                    leader = %target,
                    engine = %follower_cfg.engine,
                    "joined cluster as shard follower (TLS 1.3)"
                );
                serve_connected_shard(
                    tls,
                    target,
                    backend,
                    follower_cfg.abort_grace,
                    follower_cfg.exit_on_fatal_disconnect,
                )
                .await;
                return Ok(JoinOutcome::ShardServed);
            }
            JoinWelcome::EpRuntime(welcome) => {
                let mut sub_listener = if welcome.sub_followers > 0 {
                    let l = RendezvousListener::bind(
                        SocketAddr::new(Ipv4Addr::UNSPECIFIED.into(), 0),
                        follower_cfg.auth_token.clone(),
                    )?;
                    let port = l.local_addr().port();
                    tokio::time::timeout(
                        HANDSHAKE_IO_TIMEOUT,
                        write_msg(
                            &mut tls,
                            &EpFollowerReady {
                                sub_rendezvous_port: Some(port),
                            },
                        ),
                    )
                    .await
                    .context("sending EpFollowerReady timed out")?
                    .context("sending EpFollowerReady")?;
                    Some(l)
                } else {
                    None
                };

                let clean_shutdown = Arc::new(AtomicBool::new(false));
                let watch_tx = spawn_ep_peer_watch(
                    tls,
                    format!("ep_leader ({target})"),
                    Arc::clone(&clean_shutdown),
                )?;
                let leader_watch = EpWatchGuard::new(clean_shutdown, vec![watch_tx]);

                let sub_shards = match sub_listener.as_mut() {
                    Some(l) => {
                        l.collect_shards(
                            welcome.sub_followers as usize,
                            deadline
                                .saturating_duration_since(Instant::now())
                                .max(Duration::from_secs(30)),
                        )
                        .await?
                    }
                    None => Vec::new(),
                };

                tracing::info!(
                    leader = %target,
                    group = %welcome.ep_group.group,
                    ep_rank = welcome.ep_group.ep_rank,
                    ep_size = welcome.ep_group.ep_size,
                    "joined cluster as EP runtime peer"
                );
                return Ok(JoinOutcome::EpRuntimeBoot {
                    welcome,
                    sub_shards,
                    leader_watch,
                });
            }
        }
    }
}

async fn dial_with_retry(addr: &str, deadline: Instant) -> Result<TcpStream> {
    use io::ErrorKind::{
        AddrNotAvailable, ConnectionRefused, ConnectionReset, HostUnreachable, NetworkUnreachable,
        TimedOut,
    };
    let mut backoff = Duration::from_millis(50);
    let mut next_log = Instant::now() + Duration::from_secs(5);
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            bail!("timed out dialing rendezvous leader at {addr}");
        }
        let attempt = rem.min(Duration::from_secs(3));
        let err_str = match tokio::time::timeout(attempt, TcpStream::connect(addr)).await {
            Ok(Ok(tcp)) => return Ok(tcp),
            Ok(Err(e))
                if matches!(
                    e.kind(),
                    ConnectionRefused
                        | ConnectionReset
                        | HostUnreachable
                        | NetworkUnreachable
                        | AddrNotAvailable
                        | TimedOut
                ) =>
            {
                e.to_string()
            }
            Ok(Err(e)) => bail!("dial rendezvous leader {addr}: {e}"),
            Err(_) => "connect attempt timed out".to_string(),
        };
        if Instant::now() >= deadline {
            bail!("timed out dialing rendezvous leader at {addr} (last error: {err_str})");
        }
        if Instant::now() >= next_log {
            tracing::info!(%addr, last_error = %err_str, "waiting for rendezvous leader to listen");
            next_log = Instant::now() + Duration::from_secs(5);
        }
        tokio::time::sleep(backoff.min(deadline.saturating_duration_since(Instant::now()))).await;
        backoff = (backoff * 2).min(Duration::from_millis(500));
    }
}

impl Default for FollowerBackendConfig {
    fn default() -> Self {
        Self {
            engine: "cpu".into(),
            device: None,
            auth_token: None,
            seed: None,
            checkpoint_override: None,
            cache_dir: crate::Config::default_os_cache_dir(),
            profile: None,
            models_dir: None,
            kernels_dir: None,
            diagnostics: None,
            budget_device: None,
            snapshot_dir: None,
            abort_grace: DEFAULT_ABORT_GRACE,
            exit_on_fatal_disconnect: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// The leader's routes reach an EP follower as they are configured: a
    /// driver alone, and one with its args, through the welcome's encoding.
    #[test]
    fn an_ep_welcome_carries_the_leader_s_routes() {
        use crate::config::{RouteConfig, RouteWith};
        let mut args = toml::Table::new();
        args.insert("format".into(), toml::Value::String("qwen3".into()));
        args.insert(
            "depth".into(),
            toml::Value::Array(vec![1.into(), 2.5.into()]),
        );
        let routes = std::collections::BTreeMap::from([
            (
                "/".to_string(),
                RouteConfig::With(RouteWith {
                    driver: "chatml.wasm".into(),
                    args: Some(args),
                }),
            ),
            (
                "/v1/embeddings".to_string(),
                RouteConfig::Driver("embed.wasm".into()),
            ),
        ]);
        let bytes = rmp_serde::to_vec_named(&routes).expect("encoded");
        let read: std::collections::BTreeMap<String, RouteConfig> =
            rmp_serde::from_slice(&bytes).expect("decoded");
        assert_eq!(read, routes);
    }

    #[tokio::test]
    async fn pull_rendezvous_retries_startup_race_and_connects_cpu_shard() {
        let probe = StdTcpListener::bind("127.0.0.1:0").unwrap();
        let addr = probe.local_addr().unwrap();
        drop(probe);

        // Start `--join` follower 150ms BEFORE leader binds `--rendezvous` to prove
        // startup-race retry over `ECONNREFUSED`.
        let follower_cfg = FollowerBackendConfig {
            engine: "cpu".into(),
            auth_token: Some("secret-token-123".into()),
            seed: Some(42),
            exit_on_fatal_disconnect: false,
            ..FollowerBackendConfig::default()
        };
        let join_task = tokio::spawn(async move {
            join_cluster(
                &addr.to_string(),
                follower_cfg,
                None,
                Duration::from_secs(10),
            )
            .await
        });

        tokio::time::sleep(Duration::from_millis(150)).await;
        let mut listener =
            RendezvousListener::bind(addr, Some("secret-token-123".into())).expect("bind leader");
        let mut shards = listener
            .collect_shards(1, Duration::from_secs(10))
            .await
            .expect("collect 1 shard");
        assert_eq!(shards.len(), 1);
        assert_eq!(shards[0].shard.kind(), "cpu");
        assert!(!shards[0].facts.host_id.is_empty());
        assert_ne!(shards[0].facts.p2p_ports[0], shards[0].facts.p2p_ports[1]);

        // Dropping the leader's `Shard` sends clean `TAG_SHUTDOWN`, ending `join_cluster`.
        shards.clear();
        let outcome = join_task.await.unwrap().expect("follower exit cleanly");
        assert!(matches!(outcome, JoinOutcome::ShardServed));
    }

    #[tokio::test]
    async fn rendezvous_evicts_closed_waiting_follower_without_corrupting_live_peer() {
        let mut listener = RendezvousListener::bind(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            Some("evict-token".into()),
        )
        .expect("bind");
        let addr = listener.local_addr();
        let cert = listener.cert_sha256();
        let tls_cfg = build_client_tls_config(Some(cert)).unwrap();

        // Follower 0 joins, sends valid JoinHello, then abruptly drops its socket while leader waits for 2.
        let tcp0 = TcpStream::connect(addr).await.unwrap();
        let sn = ServerName::try_from("pie-shard.local").unwrap();
        let mut tls0 = TlsConnector::from(Arc::clone(&tls_cfg))
            .connect(sn, tcp0)
            .await
            .unwrap();
        let facts = probe_node_facts("cpu", None, None).unwrap();
        write_msg(
            &mut tls0,
            &JoinHello {
                handshake: ShardHandshake::default(),
                auth_token: "evict-token".into(),
                facts,
            },
        )
        .await
        .unwrap();

        let collect_task = tokio::spawn(async move {
            listener
                .collect_shards(2, Duration::from_secs(10))
                .await
                .expect("collect 2 live shards")
        });

        // Give leader time to pull follower 0 into `collected`, then drop follower 0.
        tokio::time::sleep(Duration::from_millis(80)).await;
        drop(tls0);
        tokio::time::sleep(Duration::from_millis(80)).await;

        // Now connect 2 real followers; leader must evict dropped follower 0 and keep both live peers intact.
        let spawn_follower = |seed| {
            let cfg = FollowerBackendConfig {
                engine: "cpu".into(),
                auth_token: Some("evict-token".into()),
                seed: Some(seed),
                exit_on_fatal_disconnect: false,
                ..FollowerBackendConfig::default()
            };
            tokio::spawn(async move {
                join_cluster(&addr.to_string(), cfg, Some(cert), Duration::from_secs(10)).await
            })
        };
        let f1 = spawn_follower(1);
        tokio::time::sleep(Duration::from_millis(60)).await;
        let f2 = spawn_follower(2);

        let shards = collect_task.await.unwrap();
        assert_eq!(shards.len(), 2);
        // Run blocking `Shard::apply` off the async runtime thread so the follower
        // tasks (`f1`, `f2`) on this `current_thread` runtime can serve the RPCs.
        let shards = tokio::task::spawn_blocking(move || {
            for s in &shards {
                let ack = s
                    .shard
                    .apply(vec![engine::wire::ShardMutation::EnsureFireTokens(1)])
                    .expect("live TLS stream must remain uncorrupted");
                assert_eq!(ack.results.len(), 1);
            }
            shards
        })
        .await
        .unwrap();
        drop(shards);
        assert!(matches!(
            f1.await.unwrap().unwrap(),
            JoinOutcome::ShardServed
        ));
        assert!(matches!(
            f2.await.unwrap().unwrap(),
            JoinOutcome::ShardServed
        ));
    }

    #[tokio::test]
    async fn rendezvous_rejects_bad_auth_abi_oversized_and_slowloris() {
        let mut listener = RendezvousListener::bind_with_handshake_timeout(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            Some("hardened-secret".into()),
            Duration::from_millis(350),
        )
        .expect("bind hardened listener");
        let addr = listener.local_addr();
        let cert = listener.cert_sha256();
        let tls_cfg = build_client_tls_config(Some(cert)).unwrap();
        let sn = ServerName::try_from("pie-shard.local").unwrap();

        // 1. Plaintext non-TLS garbage + oversized unauth handshake length (> 64 KiB).
        {
            let mut s = TcpStream::connect(addr).await.unwrap();
            let _ = s.write_all(b"GET / HTTP/1.1\r\n\r\n").await;
            let _ = s.shutdown().await;
            let mut drained = Vec::new();
            // TLS server may emit a short TLS Alert record before closing EOF.
            let res = tokio::time::timeout(Duration::from_secs(2), s.read_to_end(&mut drained))
                .await
                .expect("plaintext garbage must close promptly");
            assert!(
                res.is_err() || drained.len() <= 64,
                "unexpected response to plaintext garbage: {drained:?}"
            );

            let tcp = TcpStream::connect(addr).await.unwrap();
            let mut tls = TlsConnector::from(Arc::clone(&tls_cfg))
                .connect(sn.clone(), tcp)
                .await
                .unwrap();
            let _ = tls.write_all(&(128u32 * 1024).to_le_bytes()).await;
            let _ = tls.flush().await;
            let mut b = [0u8; 16];
            let res = tokio::time::timeout(Duration::from_secs(2), tls.read(&mut b))
                .await
                .unwrap();
            assert!(matches!(res, Ok(0) | Err(_)));
        }

        // 2. Wrong bearer auth token and ABI mismatch receive structured RejectCode.
        let facts = probe_node_facts("cpu", None, None).unwrap();
        for (tok, bad_abi, expected_code) in [
            ("wrong-secret", false, RejectCode::AuthFailed),
            ("hardened-secret", true, RejectCode::AbiMismatch),
        ] {
            let tcp = TcpStream::connect(addr).await.unwrap();
            let mut tls = TlsConnector::from(Arc::clone(&tls_cfg))
                .connect(sn.clone(), tcp)
                .await
                .unwrap();
            let mut hs = ShardHandshake::default();
            if bad_abi {
                hs.protocol_version = 999;
            }
            write_msg(
                &mut tls,
                &JoinHello {
                    handshake: hs,
                    auth_token: tok.into(),
                    facts: facts.clone(),
                },
            )
            .await
            .unwrap();
            let resp: JoinWelcome = read_msg(&mut tls).await.unwrap();
            match resp {
                JoinWelcome::Rejected { code, .. } => assert_eq!(code, expected_code),
                other => panic!("expected Rejected({expected_code:?}), got {other:?}"),
            }
        }

        // 3. Slowloris (> MAX_CONCURRENT_HANDSHAKES = 64) stalls are bounded and cleaned up.
        let mut stalled = Vec::with_capacity(MAX_CONCURRENT_HANDSHAKES + 16);
        for _ in 0..(MAX_CONCURRENT_HANDSHAKES + 16) {
            if let Ok(mut s) = TcpStream::connect(addr).await {
                let _ = s.write_all(&[0x16]).await;
                stalled.push(s);
            }
        }
        assert!(stalled.len() >= MAX_CONCURRENT_HANDSHAKES);
        tokio::time::sleep(Duration::from_millis(600)).await;
        for s in &mut stalled {
            let mut b = [0u8; 8];
            let res = tokio::time::timeout(Duration::from_secs(1), s.read(&mut b))
                .await
                .unwrap();
            assert!(
                matches!(res, Ok(0) | Err(_)),
                "stalled slowloris connection must be dropped"
            );
        }
        drop(stalled);

        // 4. Healthy follower still joins cleanly immediately afterward.
        let follower_cfg = FollowerBackendConfig {
            engine: "cpu".into(),
            auth_token: Some("hardened-secret".into()),
            exit_on_fatal_disconnect: false,
            ..FollowerBackendConfig::default()
        };
        let join_task = tokio::spawn(async move {
            join_cluster(
                &addr.to_string(),
                follower_cfg,
                Some(cert),
                Duration::from_secs(5),
            )
            .await
        });
        let mut shards = listener
            .collect_shards(1, Duration::from_secs(5))
            .await
            .expect("healthy follower joins after slowloris");
        assert_eq!(shards.len(), 1);
        shards.clear();
        assert!(matches!(
            join_task.await.unwrap().unwrap(),
            JoinOutcome::ShardServed
        ));
    }
}
