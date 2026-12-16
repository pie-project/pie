//! Authenticated TLS 1.3 remote `Shard` transport (`RemoteClient::from_stream` & `serve_connected_shard`).

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

use comm::AbortWatchdog;
use engine::error::{Error, Result};
use engine::fire::FireTicket;
use engine::wire::{
    ApplyAck, Backend, EventSink, FrameAck, FramePacket, ShardEvent, ShardFacts, ShardLoadPlan,
    ShardMutation, WireError, WireRequest, WireResponse,
};
use ring::digest::{SHA256, digest};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{Ed25519KeyPair, KeyPair};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc as tokio_mpsc;

use crate::dispatch::{
    dispatch_async_fire, dispatch_posted_apply, dispatch_sync, dispatch_sync_fire,
    encode_sync_fire_reply,
};

pub const DEFAULT_ABORT_GRACE: Duration = Duration::from_secs(2);
const DROP_SHUTDOWN_GRACE: Duration = Duration::from_millis(250);
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);
const HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(5);
const LARGE_TX_GRACE_THRESHOLD: usize = 64 * 1024;
const LARGE_TX_FLOOR_BYTES_PER_SEC: usize = 128 * 1024;
const LARGE_TX_MAX_GRACE_SECS: u64 = 60;
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
const MAX_HANDSHAKE_BYTES: usize = 64 * 1024;
pub const MAX_CONCURRENT_HANDSHAKES: usize = 64;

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

pub fn remote_io_runtime() -> Result<&'static tokio::runtime::Handle> {
    shared_remote_runtime()
}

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

pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

/// Generates a cryptographically random non-zero 64-bit identifier.
pub fn random_nonzero_u64() -> Result<u64> {
    let rng = SystemRandom::new();
    let mut bytes = [0u8; 8];
    loop {
        rng.fill(&mut bytes)
            .map_err(|_| Error::Load("generate random u64".into()))?;
        let val = u64::from_ne_bytes(bytes);
        if val != 0 {
            return Ok(val);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RejectCode {
    AuthFailed,
    AbiMismatch,
    Internal,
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

pub fn build_server_tls_config() -> Result<(Arc<rustls::ServerConfig>, [u8; 32])> {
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

pub fn build_client_tls_config(
    expected_sha256: Option<[u8; 32]>,
) -> Result<Arc<rustls::ClientConfig>> {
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

pub async fn write_msg<W: tokio::io::AsyncWrite + Unpin, T: Serialize>(
    w: &mut W,
    msg: &T,
) -> io::Result<()> {
    let payload = rmp_serde::to_vec_named(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    write_tagged_frame(w, 0x00, &payload).await
}

pub async fn read_msg<R: tokio::io::AsyncRead + Unpin, T: for<'de> Deserialize<'de>>(
    r: &mut R,
) -> io::Result<T> {
    let (_, payload) = read_tagged_frame_bounded(r, MAX_HANDSHAKE_BYTES).await?;
    rmp_serde::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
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

pub struct RemoteClient {
    addr: String,
    backend_kind: String,
    data_port: Option<u16>,
    comm_advertise: Vec<String>,
    fire_ceiling: Option<engine::load::FireCeiling>,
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

/// Metadata describing an already-authenticated shard stream (e.g. accepted by
/// a pull-rendezvous leader after `JoinHello`/`JoinWelcome::Shard`).
#[derive(Debug, Clone)]
pub struct ConnectedShardMeta {
    pub peer_label: String,
    pub backend_kind: String,
    pub data_port: Option<u16>,
    pub comm_advertise: Vec<String>,
    pub fire_ceiling: Option<engine::load::FireCeiling>,
}

#[allow(clippy::too_many_arguments)]
async fn run_client_stream_loop<S>(
    stream: S,
    addr_io: String,
    mut out_rx: tokio_mpsc::UnboundedReceiver<ClientOutMsg>,
    out_tx_hb: tokio_mpsc::UnboundedSender<ClientOutMsg>,
    reply_tx: mpsc::Sender<ClientInReply>,
    mut shutdown_rx: tokio::sync::oneshot::Receiver<()>,
    done_tx: mpsc::Sender<()>,
    sink_io: Arc<Mutex<Option<EventSink>>>,
    events_io: Arc<Mutex<Vec<ShardEvent>>>,
    disc_io: Arc<AtomicBool>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (mut rd, mut wr) = tokio::io::split(stream);
    let tx_bytes_since_rx = Arc::new(AtomicUsize::new(0));
    let tx_bytes_wr = Arc::clone(&tx_bytes_since_rx);
    let (write_ev_tx, mut write_ev_rx) = tokio_mpsc::unbounded_channel::<ClientWriteEv>();
    let mut write_task = tokio::spawn(async move {
        while let Some(msg) = out_rx.recv().await {
            match msg {
                ClientOutMsg::Frame { tag, payload } => {
                    tx_bytes_wr.fetch_add(payload.len(), Ordering::Relaxed);
                    if let Err(e) =
                        write_tagged_frame_timed(&mut wr, tag, &payload, HEARTBEAT_TIMEOUT).await
                    {
                        let _ = write_ev_tx.send(ClientWriteEv::Failed(e.to_string()));
                        break;
                    }
                }
                ClientOutMsg::Ping => {
                    if let Err(e) =
                        write_tagged_frame_timed(&mut wr, TAG_PING, &[], HEARTBEAT_TIMEOUT).await
                    {
                        let _ = write_ev_tx.send(ClientWriteEv::Failed(e.to_string()));
                        break;
                    }
                    let _ = write_ev_tx.send(ClientWriteEv::PingFlushed);
                }
                ClientOutMsg::Shutdown => {
                    let _ = write_tagged_frame(&mut wr, TAG_SHUTDOWN, &[]).await;
                    let _ = wr.shutdown().await;
                    break;
                }
            }
        }
    });
    // Dedicated reader task so `read_tagged_frame` is never cancelled mid-frame by `tokio::select!`.
    let (in_tx, mut in_rx) = tokio_mpsc::unbounded_channel::<io::Result<(u8, Vec<u8>)>>();
    let read_task = tokio::spawn(async move {
        loop {
            let res = read_tagged_frame(&mut rd).await;
            let is_err = res.is_err();
            if in_tx.send(res).is_err() || is_err {
                break;
            }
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
    if tokio::time::timeout(Duration::from_millis(150), &mut write_task)
        .await
        .is_err()
    {
        write_task.abort();
    }
    let _ = done_tx.send(());
}

impl RemoteClient {
    /// Wraps an already-authenticated stream spawned on [`remote_io_runtime`].
    pub fn from_stream<S>(stream: S, meta: ConnectedShardMeta) -> Result<Self>
    where
        S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    {
        let rt = shared_remote_runtime()?;
        let (out_tx, out_rx) = tokio_mpsc::unbounded_channel::<ClientOutMsg>();
        let (reply_tx, reply_rx) = mpsc::channel::<ClientInReply>();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let (sink, events, disconnected) = (
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(AtomicBool::new(false)),
        );
        let io_task = rt.spawn(run_client_stream_loop(
            stream,
            meta.peer_label.clone(),
            out_rx,
            out_tx.clone(),
            reply_tx,
            shutdown_rx,
            done_tx,
            Arc::clone(&sink),
            Arc::clone(&events),
            Arc::clone(&disconnected),
        ));
        Ok(Self {
            addr: meta.peer_label,
            backend_kind: meta.backend_kind,
            data_port: meta.data_port,
            comm_advertise: meta.comm_advertise,
            fire_ceiling: meta.fire_ceiling,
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

// --- Connected Shard Session ---

enum ServerWorkerReq {
    Sync(Vec<u8>),
    SyncFire(Vec<u8>),
    AsyncFire(Vec<u8>),
    PostedApply(Vec<u8>),
    Close,
}

/// Serves `backend` over an already-authenticated bidirectional stream (dialed
/// by a `pie serve --join` shard follower), enforcing `ABORT_GRACE` hard-exit
/// on ungraceful coordinator loss after open.
pub async fn serve_connected_shard<S>(
    stream: S,
    peer_label: String,
    mut backend: Box<dyn Backend>,
    abort_grace: Duration,
    exit_on_fatal_disconnect: bool,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (mut rd, mut wr) = tokio::io::split(stream);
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
        .name(format!("pie-shard-session-{peer_label}"))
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
                tracing::error!(peer = %peer_label, %reason, "coordinator aborts this shard's peer waits");
                comm::abort_peer_waits(&reason);
                continue;
            }
            other => {
                tracing::warn!(peer = %peer_label, tag = other, "unknown frame tag");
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
        comm::abort_peer_waits(&format!("coordinator {peer_label} disconnected"));
    }
    if !clean_shutdown && opened_flag.load(Ordering::Acquire) {
        tracing::error!(peer = %peer_label, abort_grace_ms = abort_grace.as_millis() as u64, "fatal coordinator disconnect; arming ABORT_GRACE watchdog");
        if exit_on_fatal_disconnect {
            let _wd = AbortWatchdog::arm(abort_grace, 2);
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
    use engine::wire::ShardHandshake;
    use tokio_rustls::{TlsAcceptor, TlsConnector};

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

    #[test]
    fn random_nonzero_u64_produces_distinct_nonzero_values() {
        let a = random_nonzero_u64().unwrap();
        let b = random_nonzero_u64().unwrap();
        assert_ne!(a, 0);
        assert_ne!(b, 0);
        assert_ne!(a, b);
    }

    #[test]
    fn tls13_cert_pin_and_connected_shard_apply_roundtrip() {
        let (server_cfg, cert_sha256) = build_server_tls_config().unwrap();
        let rt = shared_remote_runtime().unwrap();

        // Wrong certificate pin must fail TLS 1.3 handshake.
        let bad_client_cfg = build_client_tls_config(Some([0xAA; 32])).unwrap();
        let bad_res = rt.block_on(async {
            let (s_io, c_io) = tokio::io::duplex(64 * 1024);
            let acceptor = TlsAcceptor::from(Arc::clone(&server_cfg));
            let connector = TlsConnector::from(bad_client_cfg);
            let sn = ServerName::try_from("pie-shard.local").unwrap();
            let srv = tokio::spawn(async move { acceptor.accept(s_io).await });
            let cli = connector.connect(sn, c_io).await;
            let _ = srv.await;
            cli
        });
        assert!(bad_res.is_err(), "mismatched cert SHA-256 pin must fail");

        // Correct pin negotiates TLS 1.3 and serves `apply` over `from_stream` + `serve_connected_shard`.
        let ok_client_cfg = build_client_tls_config(Some(cert_sha256)).unwrap();
        let (server_tls, client_tls) = rt.block_on(async {
            let (s_io, c_io) = tokio::io::duplex(64 * 1024);
            let acceptor = TlsAcceptor::from(server_cfg);
            let connector = TlsConnector::from(ok_client_cfg);
            let sn = ServerName::try_from("pie-shard.local").unwrap();
            let (s, c) = tokio::join!(acceptor.accept(s_io), connector.connect(sn, c_io));
            (s.unwrap(), c.unwrap())
        });
        assert_eq!(
            client_tls.get_ref().1.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        let ceiling = engine::load::FireCeiling {
            lanes: 512,
            tokens: 10240,
            page_size: Some(32),
            context: Default::default(),
        };
        let srv_task = rt.spawn(serve_connected_shard(
            client_tls,
            "leader".into(),
            Box::new(DummyBackend),
            DEFAULT_ABORT_GRACE,
            false,
        ));
        let mut client = RemoteClient::from_stream(
            server_tls,
            ConnectedShardMeta {
                peer_label: "follower".into(),
                backend_kind: "cpu".into(),
                data_port: Some(19100),
                comm_advertise: vec!["127.0.0.1".into()],
                fire_ceiling: Some(ceiling),
            },
        )
        .unwrap();
        assert_eq!(client.backend_kind(), "cpu");
        assert_eq!(client.fire_ceiling(), Some(ceiling));
        assert_eq!(
            client
                .apply(vec![ShardMutation::EnsureFireTokens(1)])
                .unwrap()
                .results
                .len(),
            1
        );
        drop(client);
        let _ = rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), srv_task).await });
    }

    /// States a new kv target from inside every apply, as a pool does when
    /// a guest take lowers it.
    struct StatesTargetOnApply {
        sink: Option<EventSink>,
    }
    impl Backend for StatesTargetOnApply {
        fn kind(&self) -> &str {
            "cpu"
        }
        fn open(&mut self, _plan: ShardLoadPlan) -> Result<ShardFacts> {
            Err(Error::unsupported("cpu", "dummy_open"))
        }
        fn set_event_sink(&mut self, sink: EventSink) {
            self.sink = Some(sink);
        }
        fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
            if let Some(sink) = &self.sink {
                sink(ShardEvent::CapacityChanged {
                    target_capacity_pages: 287,
                    pinned_pages: 0,
                    max_fire_tokens: 0,
                    pressure: 0.0,
                    host_room: None,
                });
            }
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

    #[test]
    fn a_remote_apply_returns_after_the_target_it_states_is_told() {
        // The runtime's guest take (`runtime::store::vm::guest_take`) lets
        // pages be taken again once the take's apply returns: the target
        // the take leaves must be told by then, over the wire as in process.
        // The shard writes the event ahead of the reply on the one stream,
        // and the client's reader tells it before it hands the reply over.
        let rt = shared_remote_runtime().unwrap();
        let (s_io, c_io) = tokio::io::duplex(64 * 1024);
        let srv_task = rt.spawn(serve_connected_shard(
            s_io,
            "leader".into(),
            Box::new(StatesTargetOnApply { sink: None }),
            DEFAULT_ABORT_GRACE,
            false,
        ));
        let mut client = RemoteClient::from_stream(
            c_io,
            ConnectedShardMeta {
                peer_label: "follower".into(),
                backend_kind: "cpu".into(),
                data_port: None,
                comm_advertise: Vec::new(),
                fire_ceiling: None,
            },
        )
        .unwrap();
        let told = Arc::new(Mutex::new(None));
        let sink_told = Arc::clone(&told);
        client.set_event_sink(Arc::new(move |ev| {
            if let ShardEvent::CapacityChanged {
                target_capacity_pages,
                ..
            } = ev
            {
                // A slow listener: the reply still waits on it.
                std::thread::sleep(Duration::from_millis(30));
                *sink_told.lock().unwrap() = Some(target_capacity_pages);
            }
        }));
        for _ in 0..8 {
            *told.lock().unwrap() = None;
            client
                .apply(vec![ShardMutation::EnsureFireTokens(1)])
                .unwrap();
            assert_eq!(*told.lock().unwrap(), Some(287));
        }
        drop(client);
        let _ = rt.block_on(async { tokio::time::timeout(Duration::from_secs(2), srv_task).await });
    }

    #[test]
    fn remote_client_drop_is_bounded_on_wedged_peer() {
        let (a, _b) = tokio::io::duplex(16 * 1024);
        let client = RemoteClient::from_stream(
            a,
            ConnectedShardMeta {
                peer_label: "wedged".into(),
                backend_kind: "cpu".into(),
                data_port: None,
                comm_advertise: Vec::new(),
                fire_ceiling: None,
            },
        )
        .unwrap();
        let t0 = std::time::Instant::now();
        drop(client);
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "RemoteClient::drop hung"
        );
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

        let (a, mut b) = tokio::io::duplex(4 * 1024 * 1024);
        let (rel_tx, rel_rx) = tokio::sync::oneshot::channel::<()>();
        let peer_task = shared_remote_runtime().unwrap().spawn(async move {
            let (tag, _payload) = read_tagged_frame(&mut b).await.unwrap();
            assert_eq!(tag, TAG_SYNC_REQ);
            // Simulate a slow WAN transit exceeding the base 5s HEARTBEAT_TIMEOUT.
            tokio::time::sleep(HEARTBEAT_TIMEOUT + Duration::from_secs(1)).await;
            let ack = WireResponse::Applied(Ok(ApplyAck {
                results: Vec::new(),
            }));
            let raw = rmp_serde::to_vec_named(&ack).unwrap();
            let _ = write_tagged_frame(&mut b, TAG_SYNC_RESP, &raw).await;
            let _ = rel_rx.await;
        });

        let mut client = RemoteClient::from_stream(
            a,
            ConnectedShardMeta {
                peer_label: "wan-peer".into(),
                backend_kind: "cpu".into(),
                data_port: None,
                comm_advertise: Vec::new(),
                fire_ceiling: None,
            },
        )
        .unwrap();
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
