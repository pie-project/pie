//! Authenticated TLS 1.3 remote `Shard` transport (`Shard::connect` and
//! `ShardServer`, Rev 7 §2.2 / §3.4).
//!
//! Speaks the exact same 4-channel value-stream protocol (`Open`, `Apply`,
//! `Fire`, `<- ShardEvent`) as [`crate::loopback`] over a mutually verified
//! TLS 1.3 TCP connection:
//! - Strictly TLS 1.3 (`rustls::version::TLS13`) with pure-Rust Ed25519
//!   self-signed X.509 v3 certificates (no external OpenSSL dependency) and
//!   optional SHA-256 certificate pinning.
//! - Mandatory bearer token (`--auth-token-file`, constant-time verification)
//!   plus [`ShardHandshake`] protocol/IR-schema/ABI validation before any
//!   `Open`, `Apply`, or `Fire` frame is accepted.
//! - Full-duplex async TLS I/O (`tokio::io::split`) driven by an internal
//!   single-threaded Tokio I/O thread so [`crate::Shard`] remains synchronous
//!   and `wasm32`-clean (`#[cfg(not(target_arch = "wasm32"))]`).
//! - Immediate EOF/disconnect propagation: killing a remote shard wakes all
//!   blocked coordinator calls with `Error::Disconnected` and emits
//!   `ShardEvent::Fault`; killing the coordinator triggers bounded
//!   `ABORT_GRACE` (`comm::AbortWatchdog`) teardown on the headless shard.

use std::io;
use std::net::{SocketAddr, TcpListener as StdTcpListener};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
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
    dispatch_async_fire, dispatch_sync, dispatch_sync_fire, encode_sync_fire_reply,
};

/// Default headless shard teardown watchdog grace before POSIX `_exit(2)`.
pub const DEFAULT_ABORT_GRACE: Duration = Duration::from_secs(2);

/// Maximum time a server waits for TLS 1.3 + `ClientHello` handshake before dropping a client.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum time `RemoteClient::drop` waits for graceful TLS shutdown flush before aborting I/O.
const DROP_SHUTDOWN_GRACE: Duration = Duration::from_millis(250);

/// Single shared background Tokio I/O runtime handle for all `RemoteClient` connections.
fn shared_remote_runtime() -> Result<&'static tokio::runtime::Handle> {
    static RT: OnceLock<std::result::Result<tokio::runtime::Handle, String>> = OnceLock::new();
    match RT.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<std::result::Result<tokio::runtime::Handle, String>>();
        thread::Builder::new()
            .name("pie-shard-remote-io".to_string())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = tx.send(Err(format!("build shard remote tokio rt: {e}")));
                        return;
                    }
                };
                let _ = tx.send(Ok(rt.handle().clone()));
                rt.block_on(std::future::pending::<()>());
            })
            .map_err(|e| format!("spawn shard remote io thread: {e}"))?;
        rx.recv()
            .map_err(|_| "shard remote io thread exited during init".to_string())?
    }) {
        Ok(handle) => Ok(handle),
        Err(msg) => Err(Error::Load(msg.clone())),
    }
}

/// Maximum single wire frame length (256 MiB to accommodate large trace loads).
const MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;

const TAG_SYNC_REQ: u8 = 0x01;
const TAG_SYNC_FIRE: u8 = 0x02;
const TAG_ASYNC_FIRE: u8 = 0x03;
const TAG_SHUTDOWN: u8 = 0x04;

const TAG_SYNC_RESP: u8 = 0x81;
const TAG_FIRE_RESP: u8 = 0x82;
const TAG_EVENT: u8 = 0x83;

/// Reads a trimmed non-empty bearer token from `path`.
pub fn load_auth_token_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path).map_err(|e| {
        Error::Load(format!(
            "cannot read shard auth token file {}: {e}",
            path.display()
        ))
    })?;
    let token = raw.trim().to_string();
    if token.is_empty() {
        return Err(Error::Load(format!(
            "shard auth token file {} is empty",
            path.display()
        )));
    }
    Ok(token)
}

/// Constant-time byte slice equality check for bearer token verification.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(ba ^ bb);
    }
    diff == 0
}

/// Rejection category returned by `ServerHello::Rejected`.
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
    Accepted { backend_kind: String },
    Rejected { code: RejectCode, reason: String },
}

/// Client configuration for [`crate::Shard::connect`].
#[derive(Debug, Clone)]
pub struct RemoteConnectConfig {
    pub auth_token: String,
    pub handshake: ShardHandshake,
    /// Optional expected SHA-256 fingerprint of the server's leaf DER certificate.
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

/// Server configuration for [`ShardServer`].
#[derive(Debug, Clone)]
pub struct RemoteServerConfig {
    pub auth_token: String,
    pub handshake: ShardHandshake,
    /// Bounded teardown grace (`ABORT_GRACE`) armed via [`AbortWatchdog`] when
    /// an active coordinator disconnects unexpectedly.
    pub abort_grace: Duration,
    /// If true, an unexpected coordinator disconnect after `Open` arms
    /// [`AbortWatchdog`] and invokes the fatal-disconnect callback (or exits
    /// the headless process cleanly/hard within `abort_grace`).
    pub exit_on_fatal_disconnect: bool,
}

impl RemoteServerConfig {
    #[must_use]
    pub fn new(auth_token: impl Into<String>) -> Self {
        Self {
            auth_token: auth_token.into(),
            handshake: ShardHandshake::default(),
            abort_grace: DEFAULT_ABORT_GRACE,
            exit_on_fatal_disconnect: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust Ed25519 self-signed X.509 v3 DER certificate builder for TLS 1.3
// ---------------------------------------------------------------------------

fn der_len(len: usize, out: &mut Vec<u8>) {
    if len < 0x80 {
        out.push(len as u8);
    } else if len <= 0xff {
        out.push(0x81);
        out.push(len as u8);
    } else if len <= 0xffff {
        out.push(0x82);
        out.push((len >> 8) as u8);
        out.push((len & 0xff) as u8);
    } else {
        out.push(0x83);
        out.push((len >> 16) as u8);
        out.push(((len >> 8) & 0xff) as u8);
        out.push((len & 0xff) as u8);
    }
}

fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 5);
    out.push(tag);
    der_len(body.len(), &mut out);
    out.extend_from_slice(body);
    out
}

fn der_seq(items: &[&[u8]]) -> Vec<u8> {
    let total: usize = items.iter().map(|s| s.len()).sum();
    let mut body = Vec::with_capacity(total);
    for item in items {
        body.extend_from_slice(item);
    }
    der_tlv(0x30, &body)
}

fn der_set(item: &[u8]) -> Vec<u8> {
    der_tlv(0x31, item)
}

fn der_int(bytes: &[u8]) -> Vec<u8> {
    if bytes.first().is_some_and(|&b| (b & 0x80) != 0) {
        let mut prefixed = Vec::with_capacity(bytes.len() + 1);
        prefixed.push(0x00);
        prefixed.extend_from_slice(bytes);
        der_tlv(0x02, &prefixed)
    } else {
        der_tlv(0x02, bytes)
    }
}

fn der_bit_string(bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(bytes.len() + 1);
    body.push(0x00); // 0 unused bits
    body.extend_from_slice(bytes);
    der_tlv(0x03, &body)
}

/// Generates a fresh Ed25519 self-signed X.509 v3 certificate + PKCS#8 private key
/// and returns `(cert_der, pkcs8_der, cert_sha256)`.
fn generate_self_signed_ed25519_cert() -> Result<(Vec<u8>, Vec<u8>, [u8; 32])> {
    let rng = SystemRandom::new();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng)
        .map_err(|_| Error::Load("failed to generate Ed25519 TLS keypair".into()))?;
    let keypair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref())
        .map_err(|_| Error::Load("failed to parse generated Ed25519 PKCS#8 key".into()))?;

    // OID 1.3.101.112 (id-Ed25519) — RFC 8410 omits NULL parameters.
    let ed25519_oid = der_tlv(0x06, &[0x2b, 0x65, 0x70]);
    let alg_id = der_seq(&[&ed25519_oid]);

    // CN=pie-shard
    let cn_oid = der_tlv(0x06, &[0x55, 0x04, 0x03]);
    let cn_val = der_tlv(0x0c, b"pie-shard");
    let atv = der_seq(&[&cn_oid, &cn_val]);
    let rdn = der_set(&atv);
    let name = der_seq(&[&rdn]);

    // Validity: 2020-01-01 .. 2049-12-31 (UTCTime)
    let not_before = der_tlv(0x17, b"200101000000Z");
    let not_after = der_tlv(0x17, b"491231235959Z");
    let validity = der_seq(&[&not_before, &not_after]);

    // SubjectPublicKeyInfo
    let pub_bits = der_bit_string(keypair.public_key().as_ref());
    let spki = der_seq(&[&alg_id, &pub_bits]);

    // Version v3 ([0] EXPLICIT INTEGER 2)
    let v3_int = der_int(&[0x02]);
    let version = der_tlv(0xa0, &v3_int);
    let serial = der_int(&[0x01]);

    // TBSCertificate
    let tbs = der_seq(&[
        &version, &serial, &alg_id, &name, &validity, &name, &spki,
    ]);
    let sig = keypair.sign(&tbs);
    let sig_bits = der_bit_string(sig.as_ref());
    let cert_der = der_seq(&[&tbs, &alg_id, &sig_bits]);

    let fp = digest(&SHA256, &cert_der);
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(fp.as_ref());
    Ok((cert_der, pkcs8.as_ref().to_vec(), sha256))
}

fn ensure_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// TLS 1.3 client certificate verifier supporting optional SHA-256 cert pinning
/// for self-signed cluster/localhost shards authenticated via bearer token.
#[derive(Debug)]
struct ShardCertVerifier {
    expected_sha256: Option<[u8; 32]>,
    algs: rustls::crypto::WebPkiSupportedAlgorithms,
}

impl ServerCertVerifier for ShardCertVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        if let Some(expected) = &self.expected_sha256 {
            let actual = digest(&SHA256, end_entity.as_ref());
            if !ct_eq(actual.as_ref(), expected) {
                return Err(rustls::Error::General(
                    "remote shard TLS certificate SHA-256 fingerprint mismatch".into(),
                ));
            }
        }
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General(
            "TLS 1.2 is disabled for pie shard links; TLS 1.3 is required".into(),
        ))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.algs)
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
    let verifier = Arc::new(ShardCertVerifier {
        expected_sha256,
        algs,
    });
    let cfg = rustls::ClientConfig::builder_with_protocol_versions(&[&rustls::version::TLS13])
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    Ok(Arc::new(cfg))
}

// ---------------------------------------------------------------------------
// Async length-prefixed framing helpers
// ---------------------------------------------------------------------------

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

async fn read_tagged_frame<R: tokio::io::AsyncRead + Unpin>(r: &mut R) -> io::Result<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 4];
    r.read_exact(&mut hdr).await?;
    let len = u32::from_le_bytes(hdr) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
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
    let (_, payload) = read_tagged_frame(r).await?;
    rmp_serde::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
}

// ---------------------------------------------------------------------------
// RemoteClient (coordinator side, behind `Shard::connect`)
// ---------------------------------------------------------------------------

enum ClientOutMsg {
    Frame { tag: u8, payload: Vec<u8> },
    Shutdown,
}

enum ClientInReply {
    Sync(Vec<u8>),
    Fire(Vec<u8>),
    Disconnected(String),
}

pub(crate) struct RemoteClient {
    addr: String,
    backend_kind: String,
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

impl RemoteClient {
    pub(crate) fn connect(addr: &str, cfg: RemoteConnectConfig) -> Result<Self> {
        let rt = shared_remote_runtime()?;
        let tls_cfg = build_client_tls_config(cfg.expected_cert_sha256)?;
        let addr_owned = addr.to_string();
        let (out_tx, mut out_rx) = tokio_mpsc::unbounded_channel::<ClientOutMsg>();
        let (reply_tx, reply_rx) = mpsc::channel::<ClientInReply>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(String, ProtocolVersion)>>();
        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let sink: Arc<Mutex<Option<EventSink>>> = Arc::new(Mutex::new(None));
        let events: Arc<Mutex<Vec<ShardEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let disconnected = Arc::new(AtomicBool::new(false));

        let sink_io = Arc::clone(&sink);
        let events_io = Arc::clone(&events);
        let disc_io = Arc::clone(&disconnected);
        let addr_io = addr_owned.clone();

        let io_task = rt.spawn(async move {
            let tcp = match tokio::time::timeout(
                cfg.connect_timeout,
                TcpStream::connect(&addr_io),
            )
            .await
            {
                Ok(Ok(s)) => s,
                Ok(Err(e)) => {
                    let _ = init_tx.send(Err(Error::Disconnected(format!(
                        "connect to remote shard {addr_io}: {e}"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
                Err(_) => {
                    let _ = init_tx.send(Err(Error::Disconnected(format!(
                        "timed out connecting to remote shard {addr_io}"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
            };
            let _ = tcp.set_nodelay(true);

            let connector = TlsConnector::from(tls_cfg);
            let server_name =
                ServerName::try_from("pie-shard.local").expect("static valid DNS name");
            let mut tls = match tokio::time::timeout(
                cfg.connect_timeout,
                connector.connect(server_name, tcp),
            )
            .await
            {
                Ok(Ok(s)) => s,
                Ok(Err(e)) => {
                    let _ = init_tx.send(Err(Error::Load(format!(
                        "TLS 1.3 handshake with remote shard {addr_io} failed: {e}"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
                Err(_) => {
                    let _ = init_tx.send(Err(Error::Disconnected(format!(
                        "TLS 1.3 handshake with remote shard {addr_io} timed out"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
            };

            let proto_ver = tls
                .get_ref()
                .1
                .protocol_version()
                .unwrap_or(ProtocolVersion::Unknown(0));
            if proto_ver != ProtocolVersion::TLSv1_3 {
                let _ = init_tx.send(Err(Error::Load(format!(
                    "remote shard {addr_io} did not negotiate TLS 1.3 (got {proto_ver:?})"
                ))));
                let _ = done_tx.send(());
                return;
            }

            let hello = ClientHello {
                handshake: cfg.handshake.clone(),
                auth_token: cfg.auth_token.clone(),
            };
            match tokio::time::timeout(cfg.connect_timeout, write_msg(&mut tls, &hello)).await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    let _ = init_tx.send(Err(Error::Disconnected(format!(
                        "send shard handshake to {addr_io}: {e}"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
                Err(_) => {
                    let _ = init_tx.send(Err(Error::Disconnected(format!(
                        "send shard handshake to {addr_io} timed out"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
            }
            let resp: ServerHello =
                match tokio::time::timeout(cfg.connect_timeout, read_msg(&mut tls)).await {
                    Ok(Ok(r)) => r,
                    Ok(Err(e)) => {
                        let _ = init_tx.send(Err(Error::Disconnected(format!(
                            "read shard handshake reply from {addr_io}: {e}"
                        ))));
                        let _ = done_tx.send(());
                        return;
                    }
                    Err(_) => {
                        let _ = init_tx.send(Err(Error::Disconnected(format!(
                            "read shard handshake reply from {addr_io} timed out"
                        ))));
                        let _ = done_tx.send(());
                        return;
                    }
                };
            let backend_kind = match resp {
                ServerHello::Accepted { backend_kind } => backend_kind,
                ServerHello::Rejected { code, reason } => {
                    let _ = init_tx.send(Err(Error::Load(format!(
                        "remote shard {addr_io} rejected ({code:?}): {reason}"
                    ))));
                    let _ = done_tx.send(());
                    return;
                }
            };

            let _ = init_tx.send(Ok((backend_kind, proto_ver)));

            let (mut rd, mut wr) = tokio::io::split(tls);
            let mut write_task = tokio::spawn(async move {
                while let Some(msg) = out_rx.recv().await {
                    match msg {
                        ClientOutMsg::Frame { tag, payload } => {
                            if write_tagged_frame(&mut wr, tag, &payload).await.is_err() {
                                break;
                            }
                        }
                        ClientOutMsg::Shutdown => {
                            let _ = write_tagged_frame(&mut wr, TAG_SHUTDOWN, &[]).await;
                            let _ = wr.shutdown().await;
                            break;
                        }
                    }
                }
            });

            loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_rx => {
                        break;
                    }
                    frame = read_tagged_frame(&mut rd) => {
                        match frame {
                            Ok((TAG_SYNC_RESP, payload)) => {
                                let _ = reply_tx.send(ClientInReply::Sync(payload));
                            }
                            Ok((TAG_FIRE_RESP, payload)) => {
                                let _ = reply_tx.send(ClientInReply::Fire(payload));
                            }
                            Ok((TAG_EVENT, payload)) => {
                                match rmp_serde::from_slice::<ShardEvent>(&payload) {
                                    Ok(ev) => {
                                        if let Some(cb) = sink_io.lock().unwrap().as_ref().cloned() {
                                            cb(ev);
                                        } else {
                                            events_io.lock().unwrap().push(ev);
                                        }
                                    }
                                    Err(e) => {
                                        let reason = format!(
                                            "remote shard {addr_io} sent malformed ShardEvent: {e}"
                                        );
                                        tracing::warn!("{reason}");
                                        emit_fault(&sink_io, &events_io, reason);
                                    }
                                }
                            }
                            Ok((other, _)) => {
                                let reason = format!(
                                    "remote shard {addr_io} sent unknown frame tag {other:#04x}"
                                );
                                disc_io.store(true, Ordering::Release);
                                let _ = reply_tx.send(ClientInReply::Disconnected(reason.clone()));
                                emit_fault(&sink_io, &events_io, reason);
                                break;
                            }
                            Err(e) => {
                                let reason = format!("remote shard {addr_io} disconnected: {e}");
                                disc_io.store(true, Ordering::Release);
                                let _ = reply_tx.send(ClientInReply::Disconnected(reason.clone()));
                                emit_fault(&sink_io, &events_io, reason);
                                break;
                            }
                        }
                    }
                }
            }

            // Allow a bounded flush of TAG_SHUTDOWN when shutting down cleanly.
            if tokio::time::timeout(Duration::from_millis(150), &mut write_task)
                .await
                .is_err()
            {
                write_task.abort();
            }
            let _ = done_tx.send(());
        });

        let (backend_kind, _tls_version) = init_rx
            .recv()
            .map_err(|_| Error::Disconnected("shard remote io task exited during handshake".into()))??;

        Ok(Self {
            addr: addr_owned,
            backend_kind,
            #[cfg(test)]
            tls_version: _tls_version,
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

    #[cfg(test)]
    pub(crate) fn tls_version(&self) -> ProtocolVersion {
        self.tls_version
    }

    pub(crate) fn live(&self) -> engine::live::Live {
        self.live.clone()
    }

    fn call_sync(&mut self, request: WireRequest) -> Result<WireResponse> {
        if self.disconnected.load(Ordering::Acquire) {
            return Err(Error::Disconnected(format!(
                "remote shard {} is disconnected",
                self.addr
            )));
        }
        let payload = rmp_serde::to_vec_named(&request)
            .map_err(|e| Error::Invalid(format!("remote shard encode: {e}")))?;
        self.out_tx
            .send(ClientOutMsg::Frame {
                tag: TAG_SYNC_REQ,
                payload,
            })
            .map_err(|_| Error::Disconnected(format!("remote shard {} closed", self.addr)))?;
        match self.reply_rx.recv() {
            Ok(ClientInReply::Sync(raw)) => rmp_serde::from_slice::<WireResponse>(&raw)
                .map_err(|e| Error::Invalid(format!("remote shard decode: {e}"))),
            Ok(ClientInReply::Disconnected(reason)) => Err(Error::Disconnected(reason)),
            Ok(ClientInReply::Fire(_)) => Err(Error::Invalid(
                "protocol desync: received Fire reply for Sync request".into(),
            )),
            Err(_) => Err(Error::Disconnected(format!(
                "remote shard {} dropped reply channel",
                self.addr
            ))),
        }
    }

    pub(crate) fn open(&mut self, plan: ShardLoadPlan) -> Result<ShardFacts> {
        match self.call_sync(WireRequest::Open(Box::new(plan)))? {
            WireResponse::Opened(Ok(facts)) => Ok(*facts),
            WireResponse::Opened(Err(err)) => Err(err.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected remote response to Open: {other:?}"
            ))),
        }
    }

    pub(crate) fn apply(&mut self, mutations: Vec<ShardMutation>) -> Result<ApplyAck> {
        match self.call_sync(WireRequest::Apply(mutations))? {
            WireResponse::Applied(Ok(ack)) => Ok(ack),
            WireResponse::Applied(Err(err)) => Err(err.into_engine_error()),
            other => Err(Error::Invalid(format!(
                "unexpected remote response to Apply: {other:?}"
            ))),
        }
    }

    pub(crate) fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if self.disconnected.load(Ordering::Acquire) {
            return Err(Error::Disconnected(format!(
                "remote shard {} is disconnected",
                self.addr
            )));
        }
        let payload = rmp_serde::to_vec(&packet)
            .map_err(|e| Error::Invalid(format!("remote fire encode: {e}")))?;
        self.out_tx
            .send(ClientOutMsg::Frame {
                tag: TAG_SYNC_FIRE,
                payload,
            })
            .map_err(|_| Error::Disconnected(format!("remote shard {} closed", self.addr)))?;
        match self.reply_rx.recv() {
            Ok(ClientInReply::Fire(raw)) => {
                let res: std::result::Result<FrameAck, WireError> = rmp_serde::from_slice(&raw)
                    .map_err(|e| Error::Invalid(format!("remote fire decode: {e}")))?;
                res.map_err(WireError::into_engine_error)
            }
            Ok(ClientInReply::Disconnected(reason)) => Err(Error::Disconnected(reason)),
            Ok(ClientInReply::Sync(_)) => Err(Error::Invalid(
                "protocol desync: received Sync reply for Fire request".into(),
            )),
            Err(_) => Err(Error::Disconnected(format!(
                "remote shard {} dropped fire reply channel",
                self.addr
            ))),
        }
    }

    pub(crate) fn fire_async(&mut self, packet: FramePacket) -> Result<FrameAck> {
        if self.disconnected.load(Ordering::Acquire) {
            return Err(Error::Disconnected(format!(
                "remote shard {} is disconnected",
                self.addr
            )));
        }
        let frame_id = packet.frame_id;
        let step_count = packet.steps.len();
        let payload = rmp_serde::to_vec(&packet)
            .map_err(|e| Error::Invalid(format!("remote async fire encode: {e}")))?;
        self.out_tx
            .send(ClientOutMsg::Frame {
                tag: TAG_ASYNC_FIRE,
                payload,
            })
            .map_err(|_| Error::Disconnected(format!("remote shard {} closed", self.addr)))?;
        Ok(FrameAck {
            frame_id,
            steps: vec![FireTicket::default(); step_count],
            refused: Vec::new(),
        })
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
            let mut guard = self.sink.lock().unwrap();
            *guard = Some(Arc::clone(&sink));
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

fn emit_fault(
    sink: &Arc<Mutex<Option<EventSink>>>,
    events: &Arc<Mutex<Vec<ShardEvent>>>,
    reason: String,
) {
    let ev = ShardEvent::Fault(reason);
    if let Some(cb) = sink.lock().unwrap().as_ref().cloned() {
        cb(ev);
    } else {
        events.lock().unwrap().push(ev);
    }
}

// ---------------------------------------------------------------------------
// ShardServer (remote `pie shard --listen` side)
// ---------------------------------------------------------------------------

/// Factory creating a fresh [`Backend`] for each accepted coordinator session.
pub type BackendFactory = Arc<dyn Fn() -> Result<Box<dyn Backend>> + Send + Sync>;

/// Running TLS 1.3 remote shard server (`pie shard --listen`).
pub struct ShardServer {
    bound_addr: SocketAddr,
    cert_sha256: [u8; 32],
    shutdown_tx: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl ShardServer {
    /// Binds a TLS 1.3 shard listener on `addr` using `factory` and `cfg`.
    pub fn bind(addr: SocketAddr, factory: BackendFactory, cfg: RemoteServerConfig) -> Result<Self> {
        let (tls_cfg, cert_sha256) = build_server_tls_config()?;
        let std_listener = StdTcpListener::bind(addr)
            .map_err(|e| Error::Load(format!("bind shard listener on {addr}: {e}")))?;
        std_listener
            .set_nonblocking(true)
            .map_err(|e| Error::Load(format!("set nonblocking shard listener: {e}")))?;
        let bound_addr = std_listener
            .local_addr()
            .map_err(|e| Error::Load(format!("shard listener local_addr: {e}")))?;

        let (shutdown_tx, mut shutdown_rx) = tokio::sync::oneshot::channel::<()>();

        let thread = thread::Builder::new()
            .name(format!("pie-shard-server-{bound_addr}"))
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(e) => {
                        tracing::error!(%e, "shard server tokio runtime failed");
                        return;
                    }
                };
                rt.block_on(async move {
                    let listener = match TcpListener::from_std(std_listener) {
                        Ok(l) => l,
                        Err(e) => {
                            tracing::error!(%e, "shard server TcpListener::from_std failed");
                            return;
                        }
                    };
                    let acceptor = TlsAcceptor::from(tls_cfg);
                    let cfg = Arc::new(cfg);

                    loop {
                        tokio::select! {
                            _ = &mut shutdown_rx => {
                                break;
                            }
                            accepted = listener.accept() => {
                                match accepted {
                                    Ok((stream, peer_addr)) => {
                                        let _ = stream.set_nodelay(true);
                                        let acceptor = acceptor.clone();
                                        let factory = Arc::clone(&factory);
                                        let cfg = Arc::clone(&cfg);
                                        tokio::spawn(async move {
                                            handle_connection(
                                                stream,
                                                peer_addr,
                                                acceptor,
                                                factory,
                                                cfg,
                                            )
                                            .await;
                                        });
                                    }
                                    Err(e) => {
                                        tracing::warn!(%e, "shard server accept error");
                                    }
                                }
                            }
                        }
                    }
                });
            })
            .map_err(|e| Error::Load(format!("spawn shard server thread: {e}")))?;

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

    pub fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ShardServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

enum ServerWorkerReq {
    Sync(Vec<u8>),
    SyncFire(Vec<u8>),
    AsyncFire(Vec<u8>),
    Close,
}

async fn handle_connection(
    stream: TcpStream,
    peer_addr: SocketAddr,
    acceptor: TlsAcceptor,
    factory: BackendFactory,
    cfg: Arc<RemoteServerConfig>,
) {
    let mut tls = match tokio::time::timeout(HANDSHAKE_TIMEOUT, acceptor.accept(stream)).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            tracing::warn!(%peer_addr, %e, "shard TLS 1.3 handshake failed");
            return;
        }
        Err(_) => {
            tracing::warn!(%peer_addr, "shard TLS 1.3 handshake timed out");
            return;
        }
    };

    let hello: ClientHello =
        match tokio::time::timeout(HANDSHAKE_TIMEOUT, read_msg(&mut tls)).await {
            Ok(Ok(h)) => h,
            Ok(Err(e)) => {
                tracing::warn!(%peer_addr, %e, "shard client hello read failed");
                return;
            }
            Err(_) => {
                tracing::warn!(%peer_addr, "shard client hello timed out");
                return;
            }
        };

    if !ct_eq(hello.auth_token.as_bytes(), cfg.auth_token.as_bytes()) {
        tracing::warn!(%peer_addr, "shard rejected connection: invalid auth token");
        let _ = write_msg(
            &mut tls,
            &ServerHello::Rejected {
                code: RejectCode::AuthFailed,
                reason: "invalid bearer auth token".into(),
            },
        )
        .await;
        return;
    }

    if let Err(err) = hello.handshake.verify(&cfg.handshake) {
        tracing::warn!(%peer_addr, %err, "shard rejected connection: ABI/schema mismatch");
        let _ = write_msg(
            &mut tls,
            &ServerHello::Rejected {
                code: RejectCode::AbiMismatch,
                reason: err.to_string(),
            },
        )
        .await;
        return;
    }

    let mut backend = match factory() {
        Ok(b) => b,
        Err(err) => {
            tracing::error!(%peer_addr, %err, "shard backend factory failed");
            let _ = write_msg(
                &mut tls,
                &ServerHello::Rejected {
                    code: RejectCode::Internal,
                    reason: err.to_string(),
                },
            )
            .await;
            return;
        }
    };
    let backend_kind = backend.kind().to_string();

    if write_msg(
        &mut tls,
        &ServerHello::Accepted {
            backend_kind: backend_kind.clone(),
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

    // Push every ShardEvent straight over the TLS write half.
    let ev_tx = out_tx.clone();
    backend.set_piggyback_channels(true);
    backend.set_event_sink(Arc::new(move |ev: ShardEvent| {
        if let Ok(payload) = rmp_serde::to_vec(&ev) {
            let _ = ev_tx.send((TAG_EVENT, payload));
        }
    }));

    let ev_tx_err = out_tx.clone();
    let resp_tx = out_tx.clone();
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
                                WireError::Invalid(format!("remote shard encode failed: {e}")),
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
                            if let Ok(payload) = rmp_serde::to_vec(&ev) {
                                let _ = ev_tx_err.send((TAG_EVENT, payload));
                            }
                        });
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
    loop {
        match read_tagged_frame(&mut rd).await {
            Ok((TAG_SYNC_REQ, payload)) => {
                if req_tx.send(ServerWorkerReq::Sync(payload)).is_err() {
                    break;
                }
            }
            Ok((TAG_SYNC_FIRE, payload)) => {
                if req_tx.send(ServerWorkerReq::SyncFire(payload)).is_err() {
                    break;
                }
            }
            Ok((TAG_ASYNC_FIRE, payload)) => {
                if req_tx.send(ServerWorkerReq::AsyncFire(payload)).is_err() {
                    break;
                }
            }
            Ok((TAG_SHUTDOWN, _)) => {
                clean_shutdown = true;
                let _ = req_tx.send(ServerWorkerReq::Close);
                break;
            }
            Ok((other, _)) => {
                tracing::warn!(%peer_addr, tag = other, "unknown frame tag from coordinator");
                break;
            }
            Err(_) => {
                break;
            }
        }
    }

    drop(req_tx);
    write_task.abort();

    if !clean_shutdown && opened_flag.load(Ordering::Acquire) {
        tracing::error!(%peer_addr, abort_grace_ms = cfg.abort_grace.as_millis() as u64, "fatal coordinator disconnect; arming ABORT_GRACE watchdog");
        if cfg.exit_on_fatal_disconnect {
            // Arm POSIX `_exit(2)` watchdog: if backend teardown hangs on a blocked
            // collective or GPU context, `_exit(2)` fires strictly within `abort_grace`.
            let _watchdog = AbortWatchdog::arm(cfg.abort_grace, 2);
            if let Ok(handle) = worker {
                let _ = handle.join();
            }
            comm::hard_exit(2);
        }
    }

    if let Ok(handle) = worker {
        let _ = handle.join();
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

        fn fire(&mut self, packet: FramePacket) -> Result<FrameAck> {
            Ok(FrameAck {
                frame_id: packet.frame_id,
                steps: vec![FireTicket::default(); packet.steps.len()],
                refused: Vec::new(),
            })
        }

        fn drain_events(&mut self) -> Vec<ShardEvent> {
            Vec::new()
        }

        fn set_event_sink(&mut self, _sink: EventSink) {}
    }

    #[test]
    fn tls13_auth_and_abi_schema_rejection_and_valid_connect() {
        let factory: BackendFactory = Arc::new(|| Ok(Box::new(DummyBackend)));
        let server = ShardServer::bind(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            factory,
            RemoteServerConfig::new("top-secret-token-42"),
        )
        .expect("bind remote shard server");
        let addr = server.bound_addr().to_string();

        // 1. Bad token rejected
        let bad_token = RemoteClient::connect(&addr, RemoteConnectConfig::new("wrong-token"));
        assert!(bad_token.is_err(), "bad token must be rejected");
        let err_msg = bad_token.err().unwrap().to_string();
        assert!(
            err_msg.contains("AuthFailed"),
            "expected AuthFailed, got {err_msg}"
        );

        // 2. Mismatched poem_ir_schema_hash rejected
        let mut bad_schema_cfg = RemoteConnectConfig::new("top-secret-token-42");
        bad_schema_cfg.handshake.poem_ir_schema_hash ^= 0xdead_beef;
        let bad_schema = RemoteClient::connect(&addr, bad_schema_cfg);
        assert!(bad_schema.is_err(), "schema mismatch must be rejected");
        assert!(
            bad_schema.err().unwrap().to_string().contains("AbiMismatch"),
            "expected AbiMismatch"
        );

        // 3. Mismatched build_abi_stamp rejected
        let mut bad_abi_cfg = RemoteConnectConfig::new("top-secret-token-42");
        bad_abi_cfg.handshake.build_abi_stamp = "99.99.99-bad".into();
        let bad_abi = RemoteClient::connect(&addr, bad_abi_cfg);
        assert!(bad_abi.is_err(), "ABI mismatch must be rejected");
        assert!(bad_abi.err().unwrap().to_string().contains("AbiMismatch"));

        // 4. Pinned cert fingerprint mismatch rejected at TLS 1.3 layer
        let mut bad_pin_cfg = RemoteConnectConfig::new("top-secret-token-42");
        bad_pin_cfg.expected_cert_sha256 = Some([0xAA; 32]);
        assert!(
            RemoteClient::connect(&addr, bad_pin_cfg).is_err(),
            "wrong cert pin must fail TLS handshake"
        );

        // 5. Valid TLS 1.3 + pinned cert + valid token + valid handshake succeeds
        let mut ok_cfg = RemoteConnectConfig::new("top-secret-token-42");
        ok_cfg.expected_cert_sha256 = Some(server.cert_sha256());
        let mut client = RemoteClient::connect(&addr, ok_cfg).expect("valid TLS 1.3 connect");
        assert_eq!(client.tls_version(), ProtocolVersion::TLSv1_3);
        assert_eq!(client.backend_kind(), "cpu");
        let ack = client
            .apply(vec![ShardMutation::LiveTallies])
            .expect("apply over TLS 1.3");
        assert_eq!(ack.results.len(), 1);

        drop(client);
        server.shutdown();
    }

    #[test]
    fn remote_client_drop_is_bounded_on_wedged_peer() {
        // Peer completes TLS 1.3 + ServerHello then stalls forever without closing
        // the TCP socket. `RemoteClient::drop` MUST return promptly instead of hanging.
        let (tls_cfg, cert_sha256) = build_server_tls_config().expect("server tls cfg");
        let std_listener =
            StdTcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).expect("bind wedged peer");
        let addr = std_listener.local_addr().unwrap();
        std_listener.set_nonblocking(true).unwrap();

        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let rt = shared_remote_runtime().unwrap();
        let peer_task = rt.spawn(async move {
            let listener = TcpListener::from_std(std_listener).unwrap();
            let acceptor = TlsAcceptor::from(tls_cfg);
            if let Ok((stream, _)) = listener.accept().await
                && let Ok(mut tls) = acceptor.accept(stream).await
                && let Ok(_hello) = read_msg::<_, ClientHello>(&mut tls).await
            {
                let _ = write_msg(
                    &mut tls,
                    &ServerHello::Accepted {
                        backend_kind: "cpu".into(),
                    },
                )
                .await;
                // Hold the TLS socket open without reading or closing until test finishes.
                let _ = release_rx.await;
            }
        });

        let mut cfg = RemoteConnectConfig::new("wedged-token");
        cfg.expected_cert_sha256 = Some(cert_sha256);
        let client = RemoteClient::connect(&addr.to_string(), cfg).expect("connect wedged peer");
        let t0 = std::time::Instant::now();
        drop(client);
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "RemoteClient::drop hung on wedged peer ({elapsed:?})"
        );

        let _ = release_tx.send(());
        peer_task.abort();
    }
}
