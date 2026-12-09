//! Authenticated TLS 1.3 remote `Shard` transport (`Shard::connect` & `ShardServer`, Rev 7 §2.2/§3.4).

use std::io;
use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use comm::AbortWatchdog;
use engine::error::{Error, Result};
use engine::fire::FireTicket;
use engine::wire::{
    ApplyAck, Backend, EventSink, FrameAck, FramePacket, ShardEvent, ShardFacts, ShardHandshake,
    ShardLoadPlan, ShardMutation, WireError, WireRequest, WireResponse,
};
use ring::digest::{SHA256, digest};
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, ProtocolVersion, SignatureScheme};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc as tokio_mpsc;
use tokio_rustls::{TlsAcceptor, TlsConnector};

use crate::dispatch::{
    dispatch_async_fire, dispatch_posted_apply, dispatch_sync, dispatch_sync_fire,
    encode_sync_fire_reply,
};

pub const DEFAULT_ABORT_GRACE: Duration = Duration::from_secs(2);
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const DROP_SHUTDOWN_GRACE: Duration = Duration::from_millis(250);
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);
const HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(5);
const LARGE_TX_GRACE_THRESHOLD: usize = 64 * 1024;
const LARGE_TX_FLOOR_BYTES_PER_SEC: usize = 128 * 1024;
const LARGE_TX_MAX_GRACE_SECS: u64 = 60;
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
const MAX_HANDSHAKE_BYTES: usize = 64 * 1024;
const MAX_CONCURRENT_HANDSHAKES: usize = 64;

fn heartbeat_timeout_for_tx_bytes(tx_bytes: usize) -> Duration {
    if tx_bytes <= LARGE_TX_GRACE_THRESHOLD {
        return HEARTBEAT_TIMEOUT;
    }
    let extra_secs =
        ((tx_bytes / LARGE_TX_FLOOR_BYTES_PER_SEC) as u64).clamp(1, LARGE_TX_MAX_GRACE_SECS);
    HEARTBEAT_TIMEOUT + Duration::from_secs(extra_secs)
}

const TAG_SYNC_REQ: u8 = 0x01;
const TAG_SYNC_FIRE: u8 = 0x02;
const TAG_ASYNC_FIRE: u8 = 0x03;
const TAG_SHUTDOWN: u8 = 0x04;
const TAG_PING: u8 = 0x05;
/// Coordinator → shard: a peer this shard may be waiting for is gone (its
/// open failed); end this process's peer waits (`comm::abort_peer_waits`).
const TAG_ABORT: u8 = 0x06;
/// Coordinator → shard: mutations queued behind the fires posted before
/// them, answered with nothing (a failure is a fault event).
const TAG_POSTED_APPLY: u8 = 0x07;
const TAG_SYNC_RESP: u8 = 0x81;
const TAG_FIRE_RESP: u8 = 0x82;
const TAG_EVENT: u8 = 0x83;
const TAG_PONG: u8 = 0x85;

fn shared_remote_runtime() -> Result<&'static tokio::runtime::Handle> {
    static RT: OnceLock<std::result::Result<tokio::runtime::Handle, String>> = OnceLock::new();
    match RT.get_or_init(|| {
        let (tx, rx) = mpsc::channel();
        thread::Builder::new()
            .name("pie-shard-remote-io".into())
            .spawn(move || {
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => {
                        let _ = tx.send(Ok(rt.handle().clone()));
                        rt.block_on(std::future::pending::<()>());
                    }
                    Err(e) => {
                        let _ = tx.send(Err(format!("build shard remote tokio rt: {e}")));
                    }
                }
            })
            .map_err(|e| format!("spawn shard remote io thread: {e}"))?;
        rx.recv()
            .map_err(|_| "shard remote io thread exited during init".to_string())?
    }) {
        Ok(h) => Ok(h),
        Err(msg) => Err(Error::Load(msg.clone())),
    }
}

pub fn load_auth_token_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| Error::Load(format!("cannot read auth token {}: {e}", path.display())))?;
    let tok = raw.trim().to_string();
    if tok.is_empty() {
        return Err(Error::Load(format!(
            "shard auth token file {} is empty",
            path.display()
        )));
    }
    Ok(tok)
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RejectCode {
    AuthFailed,
    AbiMismatch,
    Internal,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClientHello {
    handshake: ShardHandshake,
    auth_token: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
enum ServerHello {
    Accepted {
        backend_kind: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data_port: Option<u16>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        comm_advertise: Vec<String>,
        /// The shard engine's fire ceiling, stated before its load, so the
        /// coordinator asks the load for the budgets this engine serves.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fire_ceiling: Option<engine::load::FireCeiling>,
    },
    Rejected {
        code: RejectCode,
        reason: String,
    },
}

#[derive(Debug, Clone)]
pub struct RemoteConnectConfig {
    pub auth_token: String,
    pub handshake: ShardHandshake,
    pub expected_cert_sha256: Option<[u8; 32]>,
    pub connect_timeout: Duration,
}

impl RemoteConnectConfig {
    #[must_use]
    pub fn new(auth_token: impl Into<String>) -> Self {
        Self {
            auth_token: auth_token.into(),
            handshake: ShardHandshake::default(),
            expected_cert_sha256: None,
            connect_timeout: Duration::from_secs(15),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RemoteServerConfig {
    pub auth_token: String,
    pub handshake: ShardHandshake,
    pub abort_grace: Duration,
    pub exit_on_fatal_disconnect: bool,
    pub handshake_timeout: Duration,
    /// Optional base TCP port advertised to peer shards for direct P2P /
    /// stage-local communicators (non-`Star` topologies).
    pub data_port: Option<u16>,
    /// Optional interface IPs advertised to peers (repeatable for multi-subnet
    /// TB5 point-to-point links).
    pub comm_advertise: Vec<String>,
}

impl RemoteServerConfig {
    #[must_use]
    pub fn new(auth_token: impl Into<String>) -> Self {
        Self {
            auth_token: auth_token.into(),
            handshake: ShardHandshake::default(),
            abort_grace: DEFAULT_ABORT_GRACE,
            exit_on_fatal_disconnect: false,
            handshake_timeout: HANDSHAKE_TIMEOUT,
            data_port: None,
            comm_advertise: Vec::new(),
        }
    }
}

// --- Self-signed Ed25519 X.509 v3 DER certificate builder for TLS 1.3 ---

fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 5);
    out.push(tag);
    let len = body.len();
    if len < 0x80 {
        out.push(len as u8);
    } else if len <= 0xff {
        out.extend_from_slice(&[0x81, len as u8]);
    } else if len <= 0xffff {
        out.extend_from_slice(&[0x82, (len >> 8) as u8, len as u8]);
    } else {
        out.extend_from_slice(&[0x83, (len >> 16) as u8, (len >> 8) as u8, len as u8]);
    }
    out.extend_from_slice(body);
    out
}

fn der_seq(items: &[&[u8]]) -> Vec<u8> {
    let mut body = Vec::with_capacity(items.iter().map(|s| s.len()).sum());
    for item in items {
        body.extend_from_slice(item);
    }
    der_tlv(0x30, &body)
}

fn der_bits(bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(bytes.len() + 1);
    body.push(0);
    body.extend_from_slice(bytes);
    der_tlv(0x03, &body)
}

fn generate_self_signed_ed25519_cert() -> Result<(Vec<u8>, Vec<u8>, [u8; 32])> {
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
        .map_err(|_| Error::Load("generate Ed25519 keypair".into()))?;
    let kp = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref())
        .map_err(|_| Error::Load("parse Ed25519 PKCS#8".into()))?;
    let alg = der_seq(&[&der_tlv(0x06, &[0x2b, 0x65, 0x70])]);
    let name = der_seq(&[&der_tlv(
        0x31,
        &der_seq(&[
            &der_tlv(0x06, &[0x55, 0x04, 0x03]),
            &der_tlv(0x0c, b"pie-shard"),
        ]),
    )]);
    let validity = der_seq(&[
        &der_tlv(0x17, b"200101000000Z"),
        &der_tlv(0x17, b"491231235959Z"),
    ]);
    let spki = der_seq(&[&alg, &der_bits(kp.public_key().as_ref())]);
    let version = der_tlv(0xa0, &der_tlv(0x02, &[0x02]));
    let serial = der_tlv(0x02, &[0x01]);
    let tbs = der_seq(&[&version, &serial, &alg, &name, &validity, &name, &spki]);
    let cert_der = der_seq(&[&tbs, &alg, &der_bits(kp.sign(&tbs).as_ref())]);
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(digest(&SHA256, &cert_der).as_ref());
    Ok((cert_der, pkcs8.as_ref().to_vec(), sha256))
}

fn ensure_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

#[derive(Debug)]
struct ShardCertVerifier {
    expected_sha256: Option<[u8; 32]>,
    algs: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for ShardCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        if let Some(expected) = &self.expected_sha256
            && !ct_eq(digest(&SHA256, end_entity.as_ref()).as_ref(), expected)
        {
            return Err(rustls::Error::General(
                "remote shard TLS certificate SHA-256 mismatch".into(),
            ));
        }
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General(
            "TLS 1.2 is disabled; TLS 1.3 required".into(),
        ))
    }
    fn verify_tls13_signature(
        &self,
        msg: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(msg, cert, dss, &self.algs)
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algs.supported_schemes()
    }
}

fn build_server_tls_config() -> Result<(Arc<rustls::ServerConfig>, [u8; 32])> {
    ensure_crypto_provider();
    let (cert_der, pkcs8_der, sha256) = generate_self_signed_ed25519_cert()?;
    let cfg = rustls::ServerConfig::builder_with_protocol_versions(&[&rustls::version::TLS13])
        .with_no_client_auth()
        .with_single_cert(
            vec![CertificateDer::from(cert_der)],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(pkcs8_der)),
        )
        .map_err(|e| Error::Load(format!("build shard TLS 1.3 server config: {e}")))?;
    Ok((Arc::new(cfg), sha256))
}

fn build_client_tls_config(expected_sha256: Option<[u8; 32]>) -> Result<Arc<rustls::ClientConfig>> {
    ensure_crypto_provider();
    let algs = rustls::crypto::ring::default_provider().signature_verification_algorithms;
    let cfg = rustls::ClientConfig::builder_with_protocol_versions(&[&rustls::version::TLS13])
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(ShardCertVerifier {
            expected_sha256,
            algs,
        }))
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

// --- Async length-prefixed framing ---

async fn write_tagged_frame<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    tag: u8,
    payload: &[u8],
) -> io::Result<()> {
    let total = payload
        .len()
        .checked_add(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "frame too large"))?;
    let len = u32::try_from(total)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame exceeds u32"))?;
    w.write_all(&len.to_le_bytes()).await?;
    w.write_all(&[tag]).await?;
    w.write_all(payload).await?;
    w.flush().await
}

async fn write_tagged_frame_timed<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    tag: u8,
    payload: &[u8],
    chunk_timeout: Duration,
) -> io::Result<()> {
    let total = payload
        .len()
        .checked_add(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "frame too large"))?;
    let len = u32::try_from(total)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "frame exceeds u32"))?;
    let mut hdr = [0u8; 5];
    hdr[..4].copy_from_slice(&len.to_le_bytes());
    hdr[4] = tag;
    tokio::time::timeout(chunk_timeout, w.write_all(&hdr))
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "frame header write timed out"))??;
    for chunk in payload.chunks(64 * 1024) {
        tokio::time::timeout(chunk_timeout, w.write_all(chunk))
            .await
            .map_err(|_| {
                io::Error::new(io::ErrorKind::TimedOut, "frame payload write timed out")
            })??;
    }
    tokio::time::timeout(chunk_timeout, w.flush())
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "frame flush timed out"))??;
    Ok(())
}

async fn read_tagged_frame_bounded<R: tokio::io::AsyncRead + Unpin>(
    r: &mut R,
    max_bytes: usize,
) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 4];
    r.read_exact(&mut hdr).await?;
    let len = u32::from_le_bytes(hdr) as usize;
    if len == 0 || len > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid frame length {len}"),
        ));
    }
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag).await?;
    let mut buf = vec![0u8; len - 1];
    r.read_exact(&mut buf).await?;
    Ok((tag[0], buf))
}

async fn read_tagged_frame<R: tokio::io::AsyncRead + Unpin>(
    r: &mut R,
) -> io::Result<(u8, Vec<u8>)> {
    read_tagged_frame_bounded(r, MAX_FRAME_BYTES).await
}

async fn write_msg<W: tokio::io::AsyncWrite + Unpin, T: Serialize>(
    w: &mut W,
    msg: &T,
) -> io::Result<()> {
    let payload = rmp_serde::to_vec_named(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    write_tagged_frame(w, 0x00, &payload).await
}

async fn read_msg<R: tokio::io::AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    r: &mut R,
) -> io::Result<T> {
    let (_, payload) = read_tagged_frame_bounded(r, MAX_HANDSHAKE_BYTES).await?;
    rmp_serde::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

async fn timed_io<T>(
    dur: Duration,
    label: &str,
    fut: impl std::future::Future<Output = io::Result<T>>,
) -> Result<T> {
    match tokio::time::timeout(dur, fut).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(Error::Disconnected(format!("{label}: {e}"))),
        Err(_) => Err(Error::Disconnected(format!("{label} timed out"))),
    }
}

// --- RemoteClient ---

enum ClientOutMsg {
    Frame { tag: u8, payload: Vec<u8> },
    Ping,
    Shutdown,
}
enum ClientWriteEv {
    PingFlushed,
    Failed(String),
}
enum PingState {
    Idle,
    Queued,
    AwaitingPong {
        sent_at: tokio::time::Instant,
        timeout: Duration,
    },
}
enum ClientInReply {
    Sync(Vec<u8>),
    Fire(Vec<u8>),
    Disconnected(String),
}

struct HandshakeMeta {
    backend_kind: String,
    data_port: Option<u16>,
    comm_advertise: Vec<String>,
    fire_ceiling: Option<engine::load::FireCeiling>,
    #[cfg_attr(not(test), allow(dead_code))]
    proto: ProtocolVersion,
}

pub(crate) struct RemoteClient {
    addr: String,
    backend_kind: String,
    data_port: Option<u16>,
    comm_advertise: Vec<String>,
    fire_ceiling: Option<engine::load::FireCeiling>,
    #[cfg(test)]
    tls_version: ProtocolVersion,
    out_tx: tokio_mpsc::UnboundedSender<ClientOutMsg>,
    reply_rx: Receiver<ClientInReply>,
    sink: Arc<Mutex<Option<EventSink>>>,
    events: Arc<Mutex<Vec<ShardEvent>>>,
    disconnected: Arc<AtomicBool>,
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    done_rx: Option<Receiver<()>>,
    io_task: Option<tokio::task::JoinHandle<()>>,
    live: engine::live::Live,
}

/// Dials a shard daemon until it answers: one not listening yet (refused,
/// unreachable, a dropped SYN past `attempt`) is retried with backoff for as
/// long as it takes, saying so every 10 s, the way a pipeline edge waits for
/// its peer (`comm::wait`). Only `wait`'s abort (this process's
/// `comm::abort_peer_waits`) ends the dial; an error no retry can cure (a bad
/// address) fails at once. Once TCP connects, the TLS handshake and hello keep
/// their bound: a live daemon answers them from its I/O thread at once.
async fn connect_tcp_waiting(
    addr: &str,
    attempt: Duration,
    wait: &comm::PeerWait,
) -> Result<TcpStream> {
    use io::ErrorKind::{
        ConnectionRefused, ConnectionReset, HostUnreachable, NetworkUnreachable, TimedOut,
    };
    const LOG_EVERY: Duration = Duration::from_secs(10);
    let since = std::time::Instant::now();
    let mut next_log = since + LOG_EVERY;
    let mut backoff = Duration::from_millis(5);
    loop {
        let last = match tokio::time::timeout(attempt, TcpStream::connect(addr)).await {
            Ok(Ok(tcp)) => return Ok(tcp),
            Ok(Err(e))
                if matches!(
                    e.kind(),
                    ConnectionRefused
                        | ConnectionReset
                        | HostUnreachable
                        | NetworkUnreachable
                        | TimedOut
                ) =>
            {
                e.to_string()
            }
            Ok(Err(e)) => return Err(Error::Disconnected(format!("connect {addr}: {e}"))),
            Err(_) => format!("no answer in {} s", attempt.as_secs()),
        };
        if let Some(reason) = wait.aborted() {
            return Err(Error::Disconnected(format!(
                "connect {addr} stopped waiting for the shard (last: {last}): {reason}"
            )));
        }
        if std::time::Instant::now() >= next_log {
            next_log += LOG_EVERY;
            tracing::info!(
                "still waiting ({} s) for shard at {addr} (last: {last})",
                since.elapsed().as_secs()
            );
        }
        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_millis(100));
    }
}

async fn connect_and_handshake(
    addr: &str,
    tls_cfg: Arc<rustls::ClientConfig>,
    cfg: &RemoteConnectConfig,
) -> Result<(tokio_rustls::client::TlsStream<TcpStream>, HandshakeMeta)> {
    let tcp = connect_tcp_waiting(addr, cfg.connect_timeout, &comm::PeerWait::new()).await?;
    let _ = tcp.set_nodelay(true);
    let sn = ServerName::try_from("pie-shard.local").expect("static DNS name");
    let mut tls = match tokio::time::timeout(
        cfg.connect_timeout,
        TlsConnector::from(tls_cfg).connect(sn, tcp),
    )
    .await
    {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            return Err(Error::Load(format!(
                "TLS 1.3 handshake with {addr} failed: {e}"
            )));
        }
        Err(_) => {
            return Err(Error::Disconnected(format!(
                "TLS 1.3 handshake with {addr} timed out"
            )));
        }
    };
    let proto = tls
        .get_ref()
        .1
        .protocol_version()
        .unwrap_or(ProtocolVersion::Unknown(0));
    if proto != ProtocolVersion::TLSv1_3 {
        return Err(Error::Load(format!(
            "remote shard {addr} did not negotiate TLS 1.3 (got {proto:?})"
        )));
    }
    let hello = ClientHello {
        handshake: cfg.handshake.clone(),
        auth_token: cfg.auth_token.clone(),
    };
    timed_io(
        cfg.connect_timeout,
        &format!("send handshake to {addr}"),
        write_msg(&mut tls, &hello),
    )
    .await?;
    let resp: ServerHello = timed_io(
        cfg.connect_timeout,
        &format!("read handshake from {addr}"),
        read_msg(&mut tls),
    )
    .await?;
    match resp {
        ServerHello::Accepted {
            backend_kind,
            data_port,
            comm_advertise,
            fire_ceiling,
        } => Ok((
            tls,
            HandshakeMeta {
                backend_kind,
                data_port,
                comm_advertise,
                fire_ceiling,
                proto,
            },
        )),
        ServerHello::Rejected { code, reason } => Err(Error::Load(format!(
            "remote shard {addr} rejected ({code:?}): {reason}"
        ))),
    }
}

impl RemoteClient {
    pub(crate) fn connect(addr: &str, cfg: RemoteConnectConfig) -> Result<Self> {
        let rt = shared_remote_runtime()?;
        let tls_cfg = build_client_tls_config(cfg.expected_cert_sha256)?;
        let addr_owned = addr.to_string();
        let (out_tx, mut out_rx) = tokio_mpsc::unbounded_channel::<ClientOutMsg>();
        let (reply_tx, reply_rx) = mpsc::channel::<ClientInReply>();
        let (init_tx, init_rx) = mpsc::channel::<Result<HandshakeMeta>>();
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let (sink, events, disconnected) = (
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(AtomicBool::new(false)),
        );
        let (sink_io, events_io, disc_io, addr_io, out_tx_hb) = (
            Arc::clone(&sink),
            Arc::clone(&events),
            Arc::clone(&disconnected),
            addr_owned.clone(),
            out_tx.clone(),
        );

        let io_task = rt.spawn(async move {
            let (tls, meta) = match connect_and_handshake(&addr_io, tls_cfg, &cfg).await {
                Ok(v) => v,
                Err(e) => { let _ = init_tx.send(Err(e)); let _ = done_tx.send(()); return; }
            };
            let _ = init_tx.send(Ok(meta));
            let (mut rd, mut wr) = tokio::io::split(tls);
            let tx_bytes_since_rx = Arc::new(AtomicUsize::new(0));
            let tx_bytes_wr = Arc::clone(&tx_bytes_since_rx);
            let (write_ev_tx, mut write_ev_rx) = tokio_mpsc::unbounded_channel::<ClientWriteEv>();
            let mut write_task = tokio::spawn(async move {
                while let Some(msg) = out_rx.recv().await {
                    match msg {
                        ClientOutMsg::Frame { tag, payload } => {
                            tx_bytes_wr.fetch_add(payload.len(), Ordering::Relaxed);
                            if let Err(e) = write_tagged_frame_timed(&mut wr, tag, &payload, HEARTBEAT_TIMEOUT).await {
                                let _ = write_ev_tx.send(ClientWriteEv::Failed(e.to_string()));
                                break;
                            }
                        }
                        ClientOutMsg::Ping => {
                            if let Err(e) = write_tagged_frame_timed(&mut wr, TAG_PING, &[], HEARTBEAT_TIMEOUT).await {
                                let _ = write_ev_tx.send(ClientWriteEv::Failed(e.to_string()));
                                break;
                            }
                            let _ = write_ev_tx.send(ClientWriteEv::PingFlushed);
                        }
                        ClientOutMsg::Shutdown => { let _ = write_tagged_frame(&mut wr, TAG_SHUTDOWN, &[]).await; let _ = wr.shutdown().await; break; }
                    }
                }
            });
            // Dedicated reader task so `read_tagged_frame` is never cancelled mid-frame by `tokio::select!`.
            let (in_tx, mut in_rx) = tokio_mpsc::unbounded_channel::<io::Result<(u8, Vec<u8>)>>();
            let read_task = tokio::spawn(async move {
                loop {
                    let res = read_tagged_frame(&mut rd).await;
                    let is_err = res.is_err();
                    if in_tx.send(res).is_err() || is_err { break; }
                }
            });
            let mut hb_tick = tokio::time::interval(Duration::from_secs(1));
            hb_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut last_rx = tokio::time::Instant::now();
            let mut ping_state = PingState::Idle;
            loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_rx => break,
                    frame = in_rx.recv() => match frame {
                        Some(Ok((TAG_PONG, _))) => {
                            last_rx = tokio::time::Instant::now();
                            ping_state = PingState::Idle;
                            tx_bytes_since_rx.store(0, Ordering::Relaxed);
                        }
                        Some(Ok((TAG_SYNC_RESP, p))) => {
                            last_rx = tokio::time::Instant::now();
                            ping_state = PingState::Idle;
                            tx_bytes_since_rx.store(0, Ordering::Relaxed);
                            let _ = reply_tx.send(ClientInReply::Sync(p));
                        }
                        Some(Ok((TAG_FIRE_RESP, p))) => {
                            last_rx = tokio::time::Instant::now();
                            ping_state = PingState::Idle;
                            tx_bytes_since_rx.store(0, Ordering::Relaxed);
                            let _ = reply_tx.send(ClientInReply::Fire(p));
                        }
                        Some(Ok((TAG_EVENT, p))) => {
                            last_rx = tokio::time::Instant::now();
                            ping_state = PingState::Idle;
                            tx_bytes_since_rx.store(0, Ordering::Relaxed);
                            match rmp_serde::from_slice::<ShardEvent>(&p) {
                                Ok(ev) => push_client_event(&sink_io, &events_io, ev),
                                Err(e) => {
                                    let r = format!("remote shard {addr_io} malformed ShardEvent: {e}");
                                    tracing::warn!("{r}");
                                    push_client_event(&sink_io, &events_io, ShardEvent::Fault(r));
                                }
                            }
                        }
                        other => {
                            let r = match other {
                                Some(Ok((t, _))) => format!("remote shard {addr_io} unknown tag {t:#04x}"),
                                Some(Err(e)) => format!("remote shard {addr_io} disconnected: {e}"),
                                None => format!("remote shard {addr_io} disconnected: reader exited"),
                            };
                            disc_io.store(true, Ordering::Release);
                            let _ = reply_tx.send(ClientInReply::Disconnected(r.clone()));
                            push_client_event(&sink_io, &events_io, ShardEvent::Fault(r));
                            break;
                        }
                    },
                    ev = write_ev_rx.recv() => match ev {
                        Some(ClientWriteEv::PingFlushed) => {
                            if matches!(ping_state, PingState::Queued) {
                                let timeout = heartbeat_timeout_for_tx_bytes(tx_bytes_since_rx.load(Ordering::Relaxed));
                                ping_state = PingState::AwaitingPong { sent_at: tokio::time::Instant::now(), timeout };
                            }
                        }
                        Some(ClientWriteEv::Failed(e)) => {
                            let r = format!("remote shard {addr_io} write failed: {e}");
                            tracing::warn!("{r}");
                            disc_io.store(true, Ordering::Release);
                            let _ = reply_tx.send(ClientInReply::Disconnected(r.clone()));
                            push_client_event(&sink_io, &events_io, ShardEvent::Fault(r));
                            break;
                        }
                        None => {}
                    },
                    _ = hb_tick.tick() => match ping_state {
                        PingState::AwaitingPong { sent_at, timeout } => {
                            if sent_at.elapsed() >= timeout {
                                let r = format!("remote shard {addr_io} heartbeat timed out (wedged peer)");
                                tracing::warn!("{r}");
                                disc_io.store(true, Ordering::Release);
                                let _ = reply_tx.send(ClientInReply::Disconnected(r.clone()));
                                push_client_event(&sink_io, &events_io, ShardEvent::Fault(r));
                                break;
                            }
                        }
                        PingState::Idle if last_rx.elapsed() >= HEARTBEAT_INTERVAL => {
                            if out_tx_hb.send(ClientOutMsg::Ping).is_err() {
                                let r = format!("remote shard {addr_io} heartbeat write failed");
                                disc_io.store(true, Ordering::Release);
                                let _ = reply_tx.send(ClientInReply::Disconnected(r.clone()));
                                push_client_event(&sink_io, &events_io, ShardEvent::Fault(r));
                                break;
                            }
                            ping_state = PingState::Queued;
                        }
                        PingState::Idle | PingState::Queued => {}
                    },
                }
            }
            read_task.abort();
            if tokio::time::timeout(Duration::from_millis(150), &mut write_task).await.is_err() { write_task.abort(); }
            let _ = done_tx.send(());
        });

        let meta = init_rx.recv().map_err(|_| {
            Error::Disconnected("shard remote io task exited during handshake".into())
        })??;
        Ok(Self {
            addr: addr_owned,
            backend_kind: meta.backend_kind,
            data_port: meta.data_port,
            comm_advertise: meta.comm_advertise,
            fire_ceiling: meta.fire_ceiling,
            #[cfg(test)]
            tls_version: meta.proto,
            out_tx,
            reply_rx,
            sink,
            events,
            disconnected,
            shutdown_tx: Some(shutdown_tx),
            done_rx: Some(done_rx),
            io_task: Some(io_task),
            live: engine::live::Live::default(),
        })
    }

    pub(crate) fn backend_kind(&self) -> &str {
        &self.backend_kind
    }

    /// Tells the shard, from any thread and while a request is in flight,
    /// that a peer it may be waiting for is gone: it ends its peer waits.
    pub(crate) fn peer_abort(&self) -> impl Fn(&str) + Send + Sync + 'static {
        let out_tx = self.out_tx.clone();
        move |reason: &str| {
            let _ = out_tx.send(ClientOutMsg::Frame {
                tag: TAG_ABORT,
                payload: reason.as_bytes().to_vec(),
            });
        }
    }
    pub(crate) fn data_port(&self) -> Option<u16> {
        self.data_port
    }
    pub(crate) fn comm_advertise(&self) -> &[String] {
        &self.comm_advertise
    }
    pub(crate) fn fire_ceiling(&self) -> Option<engine::load::FireCeiling> {
        self.fire_ceiling
    }
    #[cfg(test)]
    pub(crate) fn tls_version(&self) -> ProtocolVersion {
        self.tls_version
    }
    pub(crate) fn live(&self) -> engine::live::Live {
        self.live.clone()
    }

    fn send_frame(&self, tag: u8, payload: Vec<u8>) -> Result<()> {
        if self.disconnected.load(Ordering::Acquire) {
            return Err(Error::Disconnected(format!(
                "remote shard {} is disconnected",
                self.addr
            )));
        }
        self.out_tx
            .send(ClientOutMsg::Frame { tag, payload })
            .map_err(|_| Error::Disconnected(format!("remote shard {} closed", self.addr)))
    }

    fn call_sync(&mut self, request: WireRequest) -> Result<WireResponse> {
        let payload = rmp_serde::to_vec_named(&request)
            .map_err(|e| Error::Invalid(format!("remote shard encode: {e}")))?;
        self.send_frame(TAG_SYNC_REQ, payload)?;
        match self.reply_rx.recv() {
            Ok(ClientInReply::Sync(raw)) => rmp_serde::from_slice(&raw)
                .map_err(|e| Error::Invalid(format!("remote shard decode: {e}"))),
            Ok(ClientInReply::Disconnected(r)) => Err(Error::Disconnected(r)),
            Ok(ClientInReply::Fire(_)) => Err(Error::Invalid(
                "protocol desync: Fire reply for Sync".into(),
            )),
            Err(_) => Err(Error::Disconnected(format!(
                "remote shard {} dropped reply channel",
                self.addr
            ))),
        }
    }

    pub(crate) fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        match self.call_sync(WireRequest::Open(Box::new(plan)))? {
            WireResponse::Opened(Ok(f)) => Ok(*f),
            WireResponse::Opened(Err(e)) => Err(e.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected remote Open response: {other:?}"
            ))),
        }
    }

    pub(crate) fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        match self.call_sync(WireRequest::Apply(mutations))? {
            WireResponse::Applied(Ok(a)) => Ok(a),
            WireResponse::Applied(Err(e)) => Err(e.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected remote Apply response: {other:?}"
            ))),
        }
    }

    pub(crate) fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let payload = rmp_serde::to_vec(&packet)
            .map_err(|e| Error::Invalid(format!("remote fire encode: {e}")))?;
        self.send_frame(TAG_SYNC_FIRE, payload)?;
        match self.reply_rx.recv() {
            Ok(ClientInReply::Fire(raw)) => {
                let res: std::result::Result<FrameAck, WireError> = rmp_serde::from_slice(&raw)
                    .map_err(|e| Error::Invalid(format!("remote fire decode: {e}")))?;
                res.map_err(WireError::into_engine_error)
            }
            Ok(ClientInReply::Disconnected(r)) => Err(Error::Disconnected(r)),
            Ok(ClientInReply::Sync(_)) => Err(Error::Invalid(
                "protocol desync: Sync reply for Fire".into(),
            )),
            Err(_) => Err(Error::Disconnected(format!(
                "remote shard {} dropped fire reply channel",
                self.addr
            ))),
        }
    }

    pub(crate) fn fire_async(&mut self, packet: FramePacket) -> Result<FrameAck> {
        let (frame_id, step_count) = (packet.frame_id, packet.steps.len());
        let payload = rmp_serde::to_vec(&packet)
            .map_err(|e| Error::Invalid(format!("remote async fire encode: {e}")))?;
        self.send_frame(TAG_ASYNC_FIRE, payload)?;
        Ok(FrameAck {
            frame_id,
            steps: vec![FireTicket::default(); step_count],
            refused: Vec::new(),
            live_tallies: Vec::new(),
        })
    }

    /// Queues `mutations` behind the work before them, waiting on nothing.
    pub(crate) fn apply_posted(&mut self, mutations: &[ShardMutation]) -> Result<()> {
        let payload = rmp_serde::to_vec(mutations)
            .map_err(|e| Error::Invalid(format!("remote posted apply encode: {e}")))?;
        self.send_frame(TAG_POSTED_APPLY, payload)
    }

    pub(crate) fn drain_events(&mut self) -> Vec<ShardEvent> {
        let mut out = std::mem::take(&mut *self.events.lock().unwrap());
        if let Ok(WireResponse::Events(more)) = self.call_sync(WireRequest::DrainEvents) {
            out.extend(more);
        }
        out
    }

    pub(crate) fn set_event_sink(&mut self, sink: EventSink) {
        let buffered = {
            *self.sink.lock().unwrap() = Some(Arc::clone(&sink));
            std::mem::take(&mut *self.events.lock().unwrap())
        };
        for ev in buffered {
            sink(ev);
        }
    }
}

impl Drop for RemoteClient {
    fn drop(&mut self) {
        let _ = self.out_tx.send(ClientOutMsg::Shutdown);
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(done_rx) = self.done_rx.take()
            && done_rx.recv_timeout(DROP_SHUTDOWN_GRACE).is_err()
            && let Some(task) = self.io_task.take()
        {
            task.abort();
        }
    }
}

fn push_client_event(
    sink: &Arc<Mutex<Option<EventSink>>>,
    events: &Arc<Mutex<Vec<ShardEvent>>>,
    ev: ShardEvent,
) {
    if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
        cb(ev);
    } else {
        events.lock().unwrap().push(ev);
    }
}

// --- ShardServer ---

pub type BackendFactory = Arc<dyn Fn() -> Result<Box<dyn Backend>> + Send + Sync>;

pub struct ShardServer {
    bound_addr: SocketAddr,
    cert_sha256: [u8; 32],
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl ShardServer {
    pub fn bind(
        addr: SocketAddr,
        factory: BackendFactory,
        cfg: RemoteServerConfig,
    ) -> Result<Self> {
        let (tls_cfg, cert_sha256) = build_server_tls_config()?;
        let std_listener = StdTcpListener::bind(addr)
            .map_err(|e| Error::Load(format!("bind shard listener {addr}: {e}")))?;
        std_listener
            .set_nonblocking(true)
            .map_err(|e| Error::Load(format!("set nonblocking: {e}")))?;
        let bound_addr = std_listener
            .local_addr()
            .map_err(|e| Error::Load(format!("local_addr: {e}")))?;
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();

        let thread = thread::Builder::new().name(format!("pie-shard-server-{bound_addr}")).spawn(move || {
            let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else { return; };
            rt.block_on(async move {
                let Ok(listener) = TcpListener::from_std(std_listener) else { return; };
                let (acceptor, cfg) = (TlsAcceptor::from(tls_cfg), Arc::new(cfg));
                let handshake_sem = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_HANDSHAKES));
                loop {
                    tokio::select! {
                        _ = &mut shutdown_rx => break,
                        accepted = listener.accept() => match accepted {
                            Ok((stream, peer)) => {
                                let Ok(permit) = Arc::clone(&handshake_sem).try_acquire_owned() else {
                                    tracing::warn!(%peer, "shard rejected connection: concurrent handshake limit reached");
                                    drop(stream);
                                    continue;
                                };
                                let _ = stream.set_nodelay(true);
                                tokio::spawn(handle_connection(stream, peer, acceptor.clone(), Arc::clone(&factory), Arc::clone(&cfg), permit));
                            }
                            Err(e) => tracing::warn!(%e, "shard server accept error"),
                        }
                    }
                }
            });
        }).map_err(|e| Error::Load(format!("spawn shard server: {e}")))?;

        Ok(Self {
            bound_addr,
            cert_sha256,
            shutdown_tx: Some(shutdown_tx),
            thread: Some(thread),
        })
    }

    #[must_use]
    pub fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }
    #[must_use]
    pub fn cert_sha256(&self) -> [u8; 32] {
        self.cert_sha256
    }
    fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
    pub fn shutdown(mut self) {
        self.stop();
    }
}

impl Drop for ShardServer {
    fn drop(&mut self) {
        self.stop();
    }
}

enum ServerWorkerReq {
    Sync(Vec<u8>),
    SyncFire(Vec<u8>),
    AsyncFire(Vec<u8>),
    PostedApply(Vec<u8>),
    Close,
}

async fn handle_connection(
    stream: TcpStream,
    peer_addr: SocketAddr,
    acceptor: TlsAcceptor,
    factory: BackendFactory,
    cfg: Arc<RemoteServerConfig>,
    handshake_permit: tokio::sync::OwnedSemaphorePermit,
) {
    let hs_timeout = cfg.handshake_timeout;
    let Ok(Ok(mut tls)) = tokio::time::timeout(hs_timeout, acceptor.accept(stream)).await else {
        return;
    };
    let Ok(Ok(hello)) =
        tokio::time::timeout(hs_timeout, read_msg::<_, ClientHello>(&mut tls)).await
    else {
        return;
    };
    drop(handshake_permit);

    let reject = async |tls: &mut tokio_rustls::server::TlsStream<TcpStream>,
                        code: RejectCode,
                        reason: String| {
        tracing::warn!(%peer_addr, ?code, %reason, "shard rejected connection");
        let _ = write_msg(tls, &ServerHello::Rejected { code, reason }).await;
    };
    if !ct_eq(hello.auth_token.as_bytes(), cfg.auth_token.as_bytes()) {
        reject(
            &mut tls,
            RejectCode::AuthFailed,
            "invalid bearer auth token".into(),
        )
        .await;
        return;
    }
    if let Err(err) = hello.handshake.verify(&cfg.handshake) {
        reject(&mut tls, RejectCode::AbiMismatch, err.to_string()).await;
        return;
    }
    let mut backend = match factory() {
        Ok(b) => b,
        Err(err) => {
            reject(&mut tls, RejectCode::Internal, err.to_string()).await;
            return;
        }
    };
    let backend_kind = backend.kind().to_string();
    if write_msg(
        &mut tls,
        &ServerHello::Accepted {
            backend_kind: backend_kind.clone(),
            data_port: cfg.data_port,
            comm_advertise: cfg.comm_advertise.clone(),
            fire_ceiling: backend.fire_ceiling(),
        },
    )
    .await
    .is_err()
    {
        return;
    }
    tracing::info!(%peer_addr, backend = %backend_kind, "remote shard session authenticated (TLS 1.3)");

    let (mut rd, mut wr) = tokio::io::split(tls);
    let (out_tx, mut out_rx) = tokio_mpsc::unbounded_channel::<(u8, Vec<u8>)>();
    let (req_tx, req_rx) = mpsc::channel::<ServerWorkerReq>();
    let opened_flag = Arc::new(AtomicBool::new(false));
    let opened_worker = Arc::clone(&opened_flag);

    let ev_tx = out_tx.clone();
    backend.set_piggyback_channels(true);
    backend.set_event_sink(Arc::new(move |ev: ShardEvent| {
        if let Ok(p) = rmp_serde::to_vec(&ev) {
            let _ = ev_tx.send((TAG_EVENT, p));
        }
    }));

    let (ev_tx_err, resp_tx) = (out_tx.clone(), out_tx.clone());
    let worker = thread::Builder::new()
        .name(format!("pie-shard-session-{peer_addr}"))
        .spawn(move || {
            let _ = backend.bind_thread();
            while let Ok(msg) = req_rx.recv() {
                match msg {
                    ServerWorkerReq::Sync(buf) => {
                        let (response, opened_ok) = dispatch_sync(backend.as_mut(), &buf);
                        if opened_ok {
                            opened_worker.store(true, Ordering::Release);
                        }
                        let payload = rmp_serde::to_vec_named(&response).unwrap_or_else(|e| {
                            rmp_serde::to_vec_named(&WireResponse::Applied(Err(
                                WireError::Invalid(format!("encode failed: {e}")),
                            )))
                            .unwrap_or_default()
                        });
                        if resp_tx.send((TAG_SYNC_RESP, payload)).is_err() {
                            break;
                        }
                    }
                    ServerWorkerReq::SyncFire(buf) => {
                        let res = dispatch_sync_fire(backend.as_mut(), &buf);
                        let mut payload = Vec::new();
                        encode_sync_fire_reply(&res, &mut payload);
                        if resp_tx.send((TAG_FIRE_RESP, payload)).is_err() {
                            break;
                        }
                    }
                    ServerWorkerReq::AsyncFire(buf) => {
                        dispatch_async_fire(backend.as_mut(), &buf, |ev| {
                            if let Ok(p) = rmp_serde::to_vec(&ev) {
                                let _ = ev_tx_err.send((TAG_EVENT, p));
                            }
                        })
                    }
                    ServerWorkerReq::PostedApply(buf) => {
                        dispatch_posted_apply(backend.as_mut(), &buf, |ev| {
                            if let Ok(p) = rmp_serde::to_vec(&ev) {
                                let _ = ev_tx_err.send((TAG_EVENT, p));
                            }
                        })
                    }
                    ServerWorkerReq::Close => break,
                }
            }
        });

    let write_task = tokio::spawn(async move {
        while let Some((tag, payload)) = out_rx.recv().await {
            if write_tagged_frame(&mut wr, tag, &payload).await.is_err() {
                break;
            }
        }
    });

    let mut clean_shutdown = false;
    // Whether this connection drove the shard (sent it a request): only its
    // loss ends the shard's peer waits, not a probe's.
    let mut drove = false;
    while let Ok((tag, payload)) = read_tagged_frame(&mut rd).await {
        let msg = match tag {
            TAG_SYNC_REQ => {
                drove = true;
                ServerWorkerReq::Sync(payload)
            }
            TAG_SYNC_FIRE => ServerWorkerReq::SyncFire(payload),
            TAG_ASYNC_FIRE => ServerWorkerReq::AsyncFire(payload),
            TAG_POSTED_APPLY => ServerWorkerReq::PostedApply(payload),
            TAG_PING => {
                if out_tx.send((TAG_PONG, Vec::new())).is_err() {
                    break;
                }
                continue;
            }
            TAG_SHUTDOWN => {
                clean_shutdown = true;
                let _ = req_tx.send(ServerWorkerReq::Close);
                break;
            }
            TAG_ABORT => {
                let reason = String::from_utf8_lossy(&payload).into_owned();
                tracing::error!(%peer_addr, %reason, "coordinator aborts this shard's peer waits");
                comm::abort_peer_waits(&reason);
                continue;
            }
            other => {
                tracing::warn!(%peer_addr, tag = other, "unknown frame tag");
                break;
            }
        };
        if req_tx.send(msg).is_err() {
            break;
        }
    }

    drop(req_tx);
    write_task.abort();
    if !clean_shutdown && drove {
        // A connect still waiting for a peer (this shard's open) waits for a
        // run that is gone: end it, so the worker returns and is joined.
        comm::abort_peer_waits(&format!("coordinator {peer_addr} disconnected"));
    }
    if !clean_shutdown && opened_flag.load(Ordering::Acquire) {
        tracing::error!(%peer_addr, abort_grace_ms = cfg.abort_grace.as_millis() as u64, "fatal coordinator disconnect; arming ABORT_GRACE watchdog");
        if cfg.exit_on_fatal_disconnect {
            let _wd = AbortWatchdog::arm(cfg.abort_grace, 2);
            if let Ok(h) = worker {
                let _ = h.join();
            }
            comm::hard_exit(2);
        }
    }
    if let Ok(h) = worker {
        let _ = h.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyBackend;
    impl Backend for DummyBackend {
        fn kind(&self) -> &str {
            "cpu"
        }
        fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
            plan.handshake.verify(&ShardHandshake::default())?;
            Err(Error::unsupported("cpu", "dummy_open"))
        }
        fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            Ok(ApplyAck {
                results: vec![engine::wire::ApplyResult::Unit; mutations.len()],
            })
        }
        fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
            Ok(FrameAck {
                frame_id: p.frame_id,
                steps: vec![FireTicket::default(); p.steps.len()],
                refused: Vec::new(),
                live_tallies: Vec::new(),
            })
        }
    }

    /// A shard whose engine states a fire ceiling before any load.
    struct CeilingBackend(engine::load::FireCeiling);
    impl Backend for CeilingBackend {
        fn kind(&self) -> &str {
            "metal"
        }
        fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
            DummyBackend.open(plan)
        }
        fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            DummyBackend.apply(mutations)
        }
        fn fire(&mut self, p: FramePacket) -> Result<FrameAck> {
            DummyBackend.fire(p)
        }
        fn fire_ceiling(&self) -> Option<engine::load::FireCeiling> {
            Some(self.0)
        }
    }

    /// A remote shard states its engine's fire ceiling at the handshake,
    /// before any load: a coordinator lowering a stage for it asks the
    /// budgets that engine serves, not a fallback.
    #[test]
    fn a_remote_shard_states_its_fire_ceiling_before_its_load() {
        let ceiling = engine::load::FireCeiling {
            lanes: 512,
            tokens: 10240,
            page_size: Some(32),
            context: Default::default(),
        };
        let server = ShardServer::bind(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            Arc::new(move || Ok(Box::new(CeilingBackend(ceiling)))),
            RemoteServerConfig::new("ceiling-token"),
        )
        .unwrap();
        let mut cfg = RemoteConnectConfig::new("ceiling-token");
        cfg.expected_cert_sha256 = Some(server.cert_sha256());
        let client = RemoteClient::connect(&server.bound_addr().to_string(), cfg).unwrap();
        assert_eq!(client.backend_kind(), "metal");
        assert_eq!(client.fire_ceiling(), Some(ceiling));
    }

    #[test]
    fn tls13_auth_and_abi_schema_rejection_and_valid_connect() {
        let server = ShardServer::bind(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            Arc::new(|| Ok(Box::new(DummyBackend))),
            RemoteServerConfig::new("top-secret-token-42"),
        )
        .unwrap();
        let addr = server.bound_addr().to_string();

        assert!(
            RemoteClient::connect(&addr, RemoteConnectConfig::new("wrong-token"))
                .err()
                .unwrap()
                .to_string()
                .contains("AuthFailed")
        );
        let mut bad_schema = RemoteConnectConfig::new("top-secret-token-42");
        bad_schema.handshake.poem_ir_schema_hash ^= 0xdead_beef;
        assert!(
            RemoteClient::connect(&addr, bad_schema)
                .err()
                .unwrap()
                .to_string()
                .contains("AbiMismatch")
        );
        let mut bad_abi = RemoteConnectConfig::new("top-secret-token-42");
        bad_abi.handshake.build_abi_stamp = "99.99.99-bad".into();
        assert!(
            RemoteClient::connect(&addr, bad_abi)
                .err()
                .unwrap()
                .to_string()
                .contains("AbiMismatch")
        );
        let mut bad_pin = RemoteConnectConfig::new("top-secret-token-42");
        bad_pin.expected_cert_sha256 = Some([0xAA; 32]);
        assert!(RemoteClient::connect(&addr, bad_pin).is_err());

        let mut ok_cfg = RemoteConnectConfig::new("top-secret-token-42");
        ok_cfg.expected_cert_sha256 = Some(server.cert_sha256());
        let mut client = RemoteClient::connect(&addr, ok_cfg).unwrap();
        assert_eq!(
            (client.tls_version(), client.backend_kind()),
            (ProtocolVersion::TLSv1_3, "cpu")
        );
        assert_eq!(
            client
                .apply(vec![ShardMutation::EnsureFireTokens(1)])
                .unwrap()
                .results
                .len(),
            1
        );
        drop(client);
        server.shutdown();
    }

    #[test]
    fn remote_client_drop_is_bounded_on_wedged_peer() {
        let (tls_cfg, cert_sha256) = build_server_tls_config().unwrap();
        let std_l = StdTcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let addr = std_l.local_addr().unwrap();
        std_l.set_nonblocking(true).unwrap();
        let (rel_tx, rel_rx) = tokio::sync::oneshot::channel::<()>();
        let peer_task = shared_remote_runtime().unwrap().spawn(async move {
            let l = TcpListener::from_std(std_l).unwrap();
            if let Ok((s, _)) = l.accept().await
                && let Ok(mut tls) = TlsAcceptor::from(tls_cfg).accept(s).await
                && read_msg::<_, ClientHello>(&mut tls).await.is_ok()
            {
                let _ = write_msg(
                    &mut tls,
                    &ServerHello::Accepted {
                        backend_kind: "cpu".into(),
                        data_port: None,
                        comm_advertise: Vec::new(),
                        fire_ceiling: None,
                    },
                )
                .await;
                let _ = rel_rx.await;
            }
        });
        let mut cfg = RemoteConnectConfig::new("wedged-token");
        cfg.expected_cert_sha256 = Some(cert_sha256);
        let client = RemoteClient::connect(&addr.to_string(), cfg).unwrap();
        let t0 = std::time::Instant::now();
        drop(client);
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "RemoteClient::drop hung"
        );
        let _ = rel_tx.send(());
        peer_task.abort();
    }

    /// Serve dials a shard whose daemon is not listening yet; the daemon comes
    /// up 30 s later, twice the 15 s connect bound the dial used to fail at.
    /// The dial waits for it and the handshake completes.
    #[test]
    fn a_shard_daemon_up_30s_after_serve_dials_is_waited_for() {
        let late = Duration::from_secs(30);
        let (tls_cfg, cert_sha256) = build_server_tls_config().unwrap();
        let addr = StdTcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .local_addr()
            .unwrap();
        let (rel_tx, rel_rx) = tokio::sync::oneshot::channel::<()>();
        let peer_task = shared_remote_runtime().unwrap().spawn(async move {
            tokio::time::sleep(late).await;
            let l = TcpListener::bind(addr).await.unwrap();
            if let Ok((s, _)) = l.accept().await
                && let Ok(mut tls) = TlsAcceptor::from(tls_cfg).accept(s).await
                && read_msg::<_, ClientHello>(&mut tls).await.is_ok()
            {
                let _ = write_msg(
                    &mut tls,
                    &ServerHello::Accepted {
                        backend_kind: "cpu".into(),
                        data_port: None,
                        comm_advertise: Vec::new(),
                        fire_ceiling: None,
                    },
                )
                .await;
                let _ = rel_rx.await;
            }
        });
        let mut cfg = RemoteConnectConfig::new("late-token");
        cfg.expected_cert_sha256 = Some(cert_sha256);
        let t0 = std::time::Instant::now();
        let client = RemoteClient::connect(&addr.to_string(), cfg)
            .unwrap_or_else(|e| panic!("a late daemon must be waited for: {e}"));
        assert!(t0.elapsed() >= late, "{:?}", t0.elapsed());
        assert_eq!(client.backend_kind(), "cpu");
        drop(client);
        let _ = rel_tx.send(());
        peer_task.abort();
    }

    /// A dial on a daemon that never comes ends on the wait's abort (the
    /// launcher tearing the run down), with a named error.
    #[test]
    fn a_dial_on_a_daemon_that_never_comes_ends_on_abort() {
        let addr = StdTcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .local_addr()
            .unwrap()
            .to_string();
        let wait = comm::PeerWait::unregistered();
        let aborter = std::sync::Arc::clone(&wait);
        let t0 = std::time::Instant::now();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(2));
            aborter.abort("run torn down");
        });
        let res = shared_remote_runtime()
            .unwrap()
            .block_on(connect_tcp_waiting(&addr, Duration::from_secs(2), &wait));
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", t0.elapsed());
        match res {
            Err(Error::Disconnected(why)) => assert!(why.contains("run torn down"), "{why}"),
            other => panic!("expected Disconnected, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn heartbeat_grants_wire_grace_for_large_sync_frames() {
        assert_eq!(heartbeat_timeout_for_tx_bytes(0), HEARTBEAT_TIMEOUT);
        assert_eq!(heartbeat_timeout_for_tx_bytes(64 * 1024), HEARTBEAT_TIMEOUT);
        assert!(
            heartbeat_timeout_for_tx_bytes(1024 * 1024)
                >= HEARTBEAT_TIMEOUT + Duration::from_secs(8)
        );
        assert_eq!(
            heartbeat_timeout_for_tx_bytes(128 * 1024 * 1024),
            HEARTBEAT_TIMEOUT + Duration::from_secs(LARGE_TX_MAX_GRACE_SECS)
        );

        let (tls_cfg, cert_sha256) = build_server_tls_config().unwrap();
        let std_l = StdTcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let addr = std_l.local_addr().unwrap();
        std_l.set_nonblocking(true).unwrap();
        let (rel_tx, rel_rx) = tokio::sync::oneshot::channel::<()>();
        let peer_task = shared_remote_runtime().unwrap().spawn(async move {
            let l = TcpListener::from_std(std_l).unwrap();
            if let Ok((s, _)) = l.accept().await
                && let Ok(mut tls) = TlsAcceptor::from(tls_cfg).accept(s).await
                && read_msg::<_, ClientHello>(&mut tls).await.is_ok()
                && write_msg(
                    &mut tls,
                    &ServerHello::Accepted {
                        backend_kind: "cpu".into(),
                        data_port: None,
                        comm_advertise: Vec::new(),
                        fire_ceiling: None,
                    },
                )
                .await
                .is_ok()
            {
                let (tag, _payload) = read_tagged_frame(&mut tls).await.unwrap();
                assert_eq!(tag, TAG_SYNC_REQ);
                // Simulate a slow WAN transit exceeding the base 5s HEARTBEAT_TIMEOUT.
                tokio::time::sleep(HEARTBEAT_TIMEOUT + Duration::from_secs(1)).await;
                let ack = WireResponse::Applied(Ok(ApplyAck {
                    results: Vec::new(),
                }));
                let raw = rmp_serde::to_vec_named(&ack).unwrap();
                let _ = write_tagged_frame(&mut tls, TAG_SYNC_RESP, &raw).await;
                let _ = rel_rx.await;
            }
        });

        let mut cfg = RemoteConnectConfig::new("wan-token");
        cfg.expected_cert_sha256 = Some(cert_sha256);
        let mut client = RemoteClient::connect(&addr.to_string(), cfg).unwrap();
        // > 1 MiB Sync request so wire_grace >= 8s covers the 6s simulated WAN transit.
        let big_batch = vec![ShardMutation::EnsureFireTokens(1); 120_000];
        let ack = client
            .apply(big_batch)
            .expect("large slow WAN sync frame must not trigger false heartbeat timeout");
        assert!(ack.results.is_empty());
        drop(client);
        let _ = rel_tx.send(());
        peer_task.abort();
    }
}
