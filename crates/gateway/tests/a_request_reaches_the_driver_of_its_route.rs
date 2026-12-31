//! The gateway relays every path outside `/_pie/*` to the driver its route
//! mounts, knowing no API: the method, path, query, headers and body reach
//! the worker as they came, and the driver's status, headers and body bytes
//! are the reply. The gateway's own paths are under `/_pie/`, and a path
//! there it serves nothing at is its 404, never a driver's.
//!
//! The workers here stand in for a runtime with routes mounted: each answers
//! by the path it is handed, and refuses a path no route takes as the
//! runtime does. Two serve different models, so a request reaching the
//! right one proves its model chose it.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use client::{BodyPart, ClientMessage, ServeBody, ServerMessage};
use fabric::control::{
    Ack, DirectoryView, GatewayDecisions, GatewayInfo, Health, ProcessEvent, Role, RoutingTable,
    WorkerInfo, WorkerStatus,
};
use fabric::gateway::{
    Accepted, GatewayInboundClient, LINK_MAX_FRAME_BYTES, Request, Tokens, WorkerControl,
    connect_gateway_link, dispatch_codec, until_link_lost,
};
use futures::StreamExt;
use ids::{GatewayId, MemberId, ReqId, SessionId, WorkerId};
use serde_json::{Value, json};
use tarpc::serde_transport::tcp;
use tarpc::server::{BaseChannel, Channel};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;

#[derive(Clone)]
struct EmbeddedControl(controller::Handle);

impl gateway::GatewayControl for EmbeddedControl {
    async fn register_gateway(&self, info: GatewayInfo) -> anyhow::Result<GatewayId> {
        Ok(self.0.register_gateway(info).await)
    }

    async fn heartbeat(&self, id: MemberId) -> anyhow::Result<Ack> {
        Ok(self.0.heartbeat(id).await)
    }

    fn routing_watch(&self) -> watch::Receiver<RoutingTable> {
        self.0.gateway_watch()
    }

    async fn cluster_events(
        &self,
        gateway: GatewayId,
        events: Vec<ProcessEvent>,
    ) -> anyhow::Result<()> {
        self.0.cluster_events(gateway, events);
        Ok(())
    }

    fn decisions_watch(&self, gateway: GatewayId) -> watch::Receiver<GatewayDecisions> {
        self.0.decisions_watch(gateway)
    }

    fn directory_watch(&self) -> watch::Receiver<DirectoryView> {
        self.0.directory_watch()
    }

    async fn deregister_worker(&self, worker: WorkerId) -> anyhow::Result<()> {
        self.0.deregister_worker(worker).await;
        Ok(())
    }
}

/// A request a worker was handed, with the model it serves.
#[derive(Debug, Clone)]
struct Handed {
    model: String,
    method: String,
    path: String,
    query: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// A body past the inline limit: its hash and size, and the reference
    /// the request carried.
    blob: Option<(String, u64, Vec<fabric::gateway::BlobRef>)>,
}

type Served = Arc<Mutex<Vec<Handed>>>;

/// A worker serving `model` whose routes are this test's: see the module.
#[derive(Clone)]
struct DriverWorker {
    worker_id: WorkerId,
    model: String,
    gateway: GatewayInboundClient,
    served: Served,
    cancelled: Arc<AtomicU32>,
    /// Told to go: its link closes.
    gone: Arc<tokio::sync::Notify>,
}

impl DriverWorker {
    /// What the driver mounted at `handed`'s path sends back for it.
    fn answer(&self, corr_id: u32, handed: &Handed) -> Vec<ServerMessage> {
        let head = |status: u16, content_type: &str| ServerMessage::ServeHead {
            corr_id,
            status,
            headers: vec![
                ("content-type".into(), content_type.into()),
                ("x-driver".into(), self.model.clone()),
            ],
        };
        let chunk = |data: &[u8]| ServerMessage::ServeChunk {
            corr_id,
            data: data.to_vec(),
            text: false,
            more: false,
        };
        let end = ServerMessage::ServeEnd { corr_id };
        match handed.path.as_str() {
            "/v1/rerank" | "/v1/models" => {
                let echo = json!({
                    "model": self.model,
                    "method": handed.method,
                    "query": handed.query,
                    "body": String::from_utf8_lossy(&handed.body),
                });
                vec![
                    head(200, "application/json"),
                    chunk(echo.to_string().as_bytes()),
                    end,
                ]
            }
            "/custom/cut" => vec![
                head(200, "text/plain"),
                chunk(b"half"),
                ServerMessage::ServeAbort {
                    corr_id,
                    reason: "the driver trapped".into(),
                },
            ],
            other => vec![
                head(404, "text/plain"),
                chunk(format!("no route serves `{other}`").as_bytes()),
                end,
            ],
        }
    }
}

impl WorkerControl for DriverWorker {
    async fn dispatch(self, _: tarpc::context::Context, req: Request) -> Accepted {
        let gw = self.gateway.clone();
        let req_id = req.req_id;
        let ClientMessage::Serve {
            corr_id,
            method,
            path,
            query,
            headers,
            body,
            ..
        } = req.message
        else {
            panic!("unexpected {:?}", req.message);
        };
        let (body, blob) = match body {
            ServeBody::Inline(body) => (body.into_vec(), None),
            ServeBody::Blob { hash, size } => (Vec::new(), Some((hash, size, req.blobs.clone()))),
            // Opened as it was asked for, and echoed as it is fed.
            ServeBody::Open { websocket, .. } => {
                let head = ServerMessage::ServeHead {
                    corr_id,
                    status: if websocket { 101 } else { 200 },
                    headers: Vec::new(),
                };
                tokio::spawn(async move {
                    gw.push_tokens(until_link_lost(), req_id, Tokens::Chunk(head))
                        .await
                });
                return Accepted::Ok {
                    worker: self.worker_id,
                };
            }
        };
        let handed = Handed {
            model: self.model.clone(),
            method,
            path,
            query,
            headers,
            body,
            blob,
        };
        self.served.lock().unwrap().push(handed.clone());
        if handed.path == "/custom/lost" {
            self.gone.notify_one();
            return Accepted::Ok {
                worker: self.worker_id,
            };
        }
        let answer = self.answer(corr_id, &handed);
        tokio::spawn(async move {
            for message in answer {
                let _ = gw
                    .push_tokens(until_link_lost(), req_id, Tokens::Chunk(message))
                    .await;
            }
            let _ = gw.push_tokens(until_link_lost(), req_id, Tokens::Eos).await;
        });
        Accepted::Ok {
            worker: self.worker_id,
        }
    }

    async fn feed(
        self,
        _: tarpc::context::Context,
        req_id: ReqId,
        part: BodyPart,
    ) -> Result<(), String> {
        let (corr_id, more) = (1, false);
        let echo = match part {
            BodyPart::Text(said) => ServerMessage::ServeChunk {
                corr_id,
                data: said.into_bytes(),
                text: true,
                more,
            },
            BodyPart::Binary(data) => ServerMessage::ServeChunk {
                corr_id,
                data: data.into_vec(),
                text: false,
                more,
            },
            BodyPart::End => ServerMessage::ServeEnd { corr_id },
        };
        let gw = &self.gateway;
        gw.push_tokens(until_link_lost(), req_id, Tokens::Chunk(echo))
            .await
            .map(drop)
            .map_err(|why| why.to_string())
    }
    async fn cancel(self, _: tarpc::context::Context, _: ReqId) {
        self.cancelled.fetch_add(1, Ordering::Relaxed);
    }
    async fn set_executors(self, _: tarpc::context::Context, _: ReqId, _: Vec<WorkerId>) {}
    async fn set_priority(
        self,
        _: tarpc::context::Context,
        _: ReqId,
        _: fabric::gateway::Priority,
    ) {
    }
    async fn end_session(self, _: tarpc::context::Context, _: SessionId) {}
    async fn drain(self, _: tarpc::context::Context) {}
    async fn plex_session(self, _: tarpc::context::Context, _: String, _: Option<String>) {}
    async fn share_groups(self, _: tarpc::context::Context, _: fabric::control::ShareGrants) {}
    async fn memory_budgets(
        self,
        _: tarpc::context::Context,
        _: fabric::control::BudgetDirectives,
    ) {
    }
}

struct Rig {
    listen_addr: SocketAddr,
    served: Served,
    /// The requests a worker was told to end.
    cancelled: Arc<AtomicU32>,
    _gateway: gateway::GatewayHandle,
    _ctrl: controller::Handle,
}

/// The largest body the rig's gateway takes.
const MOST: usize = 8 << 20;

/// A gateway with a worker for each of `models`.
async fn rig(models: &[&str]) -> Rig {
    rig_of(models, gateway::Beat::default()).await
}

async fn rig_of(models: &[&str], beat: gateway::Beat) -> Rig {
    let ctrl = controller::embed(controller::Config::default());
    let gw_cfg = gateway::Config {
        listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        worker_listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        max_upload: MOST,
        beat,
        ..gateway::Config::default()
    };
    let gw = gateway::bind(gw_cfg, EmbeddedControl(ctrl.clone()))
        .await
        .expect("bind gateway");
    let listen_addr = gw.listen_addr;
    let worker_addr = gw.worker_addr;
    let gateway = gw.into_handle();
    let (served, cancelled) = (Served::default(), Arc::<AtomicU32>::default());

    for model in models {
        let worker_id = ctrl
            .register_worker(WorkerInfo {
                role: Role::Decode,
                model: model.to_string(),
                engine: "cpu".to_string(),
                addr: "127.0.0.1:1".to_string(),
                prior: None,
                ep_group: None,
                // Every path: the two pools tie, and the request names one.
                routes: vec!["/".to_string()],
            })
            .await;
        ctrl.report_worker(worker_id, WorkerStatus::default()).await;
        let mut conn = tcp::connect(worker_addr, dispatch_codec);
        conn.config_mut().max_frame_length(LINK_MAX_FRAME_BYTES);
        let transport = conn.await.expect("connect worker to gateway");
        let (server_half, inbound) = connect_gateway_link(transport);
        inbound
            .register(until_link_lost(), worker_id)
            .await
            .expect("register worker on gateway");
        let mut routing = ctrl.gateway_watch();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if routing
                    .borrow_and_update()
                    .workers
                    .iter()
                    .any(|w| w.id == worker_id && w.health == Health::Healthy)
                {
                    break;
                }
                routing.changed().await.expect("routing watch open");
            }
        })
        .await
        .expect("worker became healthy");
        let worker = DriverWorker {
            worker_id,
            model: model.to_string(),
            gateway: inbound,
            served: served.clone(),
            cancelled: cancelled.clone(),
            gone: Arc::default(),
        };
        let told = worker.gone.clone();
        // It serves on for a moment, so that the gateway hears it accepted.
        let gone = async move {
            told.notified().await;
            tokio::time::sleep(Duration::from_millis(200)).await;
        };
        let serving = BaseChannel::with_defaults(server_half)
            .execute(worker.serve())
            .for_each_concurrent(None, |req| async move {
                tokio::spawn(req);
            });
        tokio::spawn(async move {
            tokio::select! {
                () = serving => {}
                () = gone => {}
            }
        });
    }
    Rig {
        listen_addr,
        served,
        cancelled,
        _gateway: gateway,
        _ctrl: ctrl,
    }
}

struct Reply {
    status: u16,
    headers: String,
    body: Vec<u8>,
    /// Whether the body came chunked, and then whether its last chunk came.
    chunked: bool,
    terminated: bool,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or_else(|e| {
            panic!(
                "not JSON ({e}): {} {}",
                self.status,
                String::from_utf8_lossy(&self.body)
            )
        })
    }

    fn header(&self, name: &str) -> Option<&str> {
        self.headers.lines().find_map(|line| {
            let (n, v) = line.split_once(':')?;
            n.eq_ignore_ascii_case(name).then(|| v.trim())
        })
    }
}

fn dechunk(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(at) = raw.windows(2).position(|w| w == b"\r\n") {
        let len = std::str::from_utf8(&raw[..at]).unwrap();
        let len = usize::from_str_radix(len.split(';').next().unwrap().trim(), 16).unwrap();
        if len == 0 {
            break;
        }
        let Some(chunk) = raw.get(at + 2..at + 2 + len) else {
            break;
        };
        out.extend_from_slice(chunk);
        raw = raw.get(at + 2 + len + 2..).unwrap_or_default();
    }
    out
}

/// One HTTP/1.1 request to the gateway, its whole reply.
async fn send(
    rig: &Rig,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> Reply {
    let mut stream = TcpStream::connect(rig.listen_addr).await.expect("connect");
    let mut head = format!(
        "{method} {target} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Length: {}\r\n",
        rig.listen_addr,
        body.len()
    );
    for (name, value) in headers {
        head += &format!("{name}: {value}\r\n");
    }
    head += "\r\n";
    stream.write_all(head.as_bytes()).await.expect("write head");
    stream.write_all(body).await.expect("write body");
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut buf = [0u8; 64 * 1024];
        while let Ok(n @ 1..) = stream.read(&mut buf).await {
            raw.extend_from_slice(&buf[..n]);
        }
    })
    .await
    .expect("a reply within 5s");
    let at = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("a head and a body");
    let headers = String::from_utf8(raw[..at].to_vec()).unwrap();
    let status = headers.split(' ').nth(1).unwrap().parse().unwrap();
    let rest = &raw[at + 4..];
    let chunked = headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    let body = if chunked {
        dechunk(rest)
    } else {
        rest.to_vec()
    };
    Reply {
        status,
        headers,
        body,
        chunked,
        terminated: rest.ends_with(b"0\r\n\r\n"),
    }
}

const JSON: (&str, &str) = ("Content-Type", "application/json");

impl Rig {
    fn last(&self) -> Handed {
        self.served
            .lock()
            .unwrap()
            .last()
            .cloned()
            .expect("a request was relayed")
    }
}

/// A path reaches the driver of the model its body names, with its method,
/// query, headers and body as they came; the driver's status, headers and
/// bytes are the reply.
#[tokio::test]
async fn a_request_reaches_the_driver_of_the_model_it_names_as_it_came() {
    let rig = rig(&["alpha", "org/beta"]).await;
    let body = br#"{"model":"org/beta","query":"q","documents":["a","b"]}"#;
    let reply = send(
        &rig,
        "POST",
        "/v1/rerank?top_n=1&x=%2F",
        &[
            JSON,
            ("Authorization", "Bearer secret"),
            ("X-Plex-Tenant", "acme"),
            ("X-Custom", "kept"),
        ],
        body,
    )
    .await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("x-driver"), Some("org/beta"));
    assert_eq!(reply.header("content-type"), Some("application/json"));
    let answer = reply.json();
    assert_eq!(answer["model"], "org/beta");
    assert_eq!(answer["query"], "top_n=1&x=%2F");
    let handed = rig.last();
    assert_eq!(handed.model, "org/beta");
    assert_eq!(handed.method, "POST");
    assert_eq!(handed.path, "/v1/rerank");
    assert_eq!(handed.body, body);
    let names: Vec<&str> = handed.headers.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"x-custom"), "{names:?}");
    assert!(names.contains(&"content-type"), "{names:?}");
    for gone in ["authorization", "x-plex-tenant", "host", "content-length"] {
        assert!(
            !names.contains(&gone),
            "{gone} reached the driver: {names:?}"
        );
    }
    // The model header names it over the body.
    let reply = send(
        &rig,
        "POST",
        "/v1/rerank",
        &[JSON, ("x-pie-model", "alpha")],
        body,
    )
    .await;
    assert_eq!(reply.header("x-driver"), Some("alpha"));
}

/// A response the driver cuts short is cut short to the client: the body
/// never ends as a whole one does.
#[tokio::test]
async fn a_response_cut_short_is_no_whole_one() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "GET", "/custom/cut", &[], b"").await;
    assert_eq!(reply.status, 200);
    assert!(reply.chunked, "{}", reply.headers);
    assert!(!reply.terminated, "a cut body ended as a whole one");
}

/// A request whose only worker is lost before its answer began is told so,
/// not that output was sent.
#[tokio::test]
async fn a_request_whose_worker_is_lost_unanswered_is_told_to_come_again() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "GET", "/custom/lost", &[], b"").await;
    let body = String::from_utf8(reply.body).unwrap();
    assert_eq!(reply.status, 503, "{body}");
    assert!(body.contains("before its answer began"), "{body}");
}

/// A path no route takes is a 404, and the gateway's model list is no
/// longer its own: `/v1/models` is a driver's path like any other.
#[tokio::test]
async fn a_path_no_route_takes_is_a_404() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "GET", "/v1/nothing/here?x=1", &[], b"").await;
    assert_eq!(reply.status, 404);
    let text = String::from_utf8(reply.body).unwrap();
    assert!(text.contains("/v1/nothing/here"), "{text}");
    assert_eq!(rig.last().method, "GET");
    let reply = send(&rig, "GET", "/v1/models", &[], b"").await;
    assert_eq!(reply.status, 200);
    assert_eq!(rig.last().path, "/v1/models");
}

/// The gateway's own paths are under `/_pie/`: one it serves nothing at is
/// its 404, and no driver sees any.
#[tokio::test]
async fn the_gateway_s_own_paths_are_under_pie() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "GET", "/_pie/health", &[], b"").await;
    assert_eq!(reply.status, 200);
    let reply = send(&rig, "POST", "/_pie/no/such", &[JSON], b"{}").await;
    assert_eq!(reply.status, 404);
    let text = String::from_utf8(reply.body).unwrap();
    assert!(
        text.contains("the gateway serves nothing at `/_pie/no/such`"),
        "{text}"
    );
    for root in ["/_pie", "/_pie/"] {
        let reply = send(&rig, "GET", root, &[], b"").await;
        assert_eq!(reply.status, 404, "{root}");
    }
    assert!(
        rig.served.lock().unwrap().is_empty(),
        "a driver saw a /_pie path"
    );
}

/// A body past the inline limit crosses by reference to the gateway's held
/// copy; one under it, inline.
#[tokio::test]
async fn a_body_past_the_inline_limit_crosses_by_reference() {
    let rig = rig(&["alpha"]).await;
    let big = vec![b' '; ServeBody::INLINE_MAX + 1];
    let reply = send(&rig, "POST", "/v1/rerank", &[JSON], &big).await;
    assert_eq!(reply.status, 200);
    let handed = rig.last();
    let (hash, size, blobs) = handed.blob.expect("crossed by reference");
    assert_eq!(size, big.len() as u64);
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0].hash, hash);
    assert!(handed.body.is_empty());
    let small = vec![b' '; ServeBody::INLINE_MAX];
    send(&rig, "POST", "/v1/rerank", &[JSON], &small).await;
    assert!(rig.last().blob.is_none());
    assert_eq!(rig.last().body, small);
}

/// A body past the limit is taken off the client's hands, never cut off, and
/// answered with the limit and the key that sets it; one at it goes through.
#[tokio::test]
async fn a_body_past_the_limit_is_refused_by_name() {
    let rig = rig(&["alpha"]).await;
    let mut body = vec![b' '; MOST];
    assert_eq!(
        send(&rig, "POST", "/v1/rerank", &[JSON], &body)
            .await
            .status,
        200
    );
    body.push(b' ');
    let reply = send(&rig, "POST", "/v1/rerank", &[JSON], &body).await;
    assert_eq!(reply.status, 413);
    let why = String::from_utf8(reply.body).unwrap();
    let names = |said: &str| why.contains(said);
    assert!(
        names("8388608 bytes") && names("[server] max_upload"),
        "{why}"
    );
}

async fn until(stream: &mut TcpStream, end: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        while !raw.ends_with(end) {
            raw.push(stream.read_u8().await.expect("more of the reply"));
        }
    })
    .await
    .unwrap_or_else(|_| panic!("no {end:?} in {raw:?}"));
    raw
}

/// A WebSocket at `path`, opened.
async fn socket_at(rig: &Rig, path: &str) -> TcpStream {
    let mut socket = TcpStream::connect(rig.listen_addr).await.unwrap();
    let head = format!(
        "GET {path} HTTP/1.1\r\nHost: x\r\nX-Pie-Identity: t/u\r\nConnection: Upgrade\r\n\
         Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"
    );
    socket.write_all(head.as_bytes()).await.unwrap();
    let head = until(&mut socket, b"\r\n\r\n").await;
    assert!(head.starts_with(b"HTTP/1.1 101"));
    socket
}

/// A body of no stated length and a socket's messages reach the driver as
/// they come, each answered before the next is sent.
#[tokio::test]
async fn a_body_that_streams_is_answered_while_it_comes() {
    let rig = rig(&["alpha"]).await;
    let mut stream = TcpStream::connect(rig.listen_addr).await.unwrap();
    let head = "POST /live HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
    stream.write_all(head.as_bytes()).await.unwrap();
    let head = until(&mut stream, b"\r\n\r\n").await;
    assert!(head.starts_with(b"HTTP/1.1 200"));
    for chunk in [&b"2\r\nhi\r\n"[..], b"3\r\nyou\r\n", b"0\r\n\r\n"] {
        stream.write_all(chunk).await.unwrap();
        assert_eq!(until(&mut stream, chunk).await, chunk);
    }

    let mut socket = socket_at(&rig, "/live").await;
    // A text and a binary message, masked by nothing; each comes back its kind.
    for kind in [0x81u8, 0x82] {
        let sent = [&[kind, 0x82, 0, 0, 0, 0], &b"hi"[..]].concat();
        socket.write_all(&sent).await.unwrap();
        let back = until(&mut socket, b"hi").await;
        assert!(back.ends_with(&[kind, 2, b'h', b'i']), "{back:?}");
    }
}

/// A client that vanished without a word answers no ping: its socket is ended
/// for it, and its driver with it, whichever socket it held. One that answers
/// is kept however quiet it is.
#[tokio::test]
async fn a_socket_whose_client_answers_no_ping_is_ended() {
    let beat = gateway::Beat {
        every: Duration::from_millis(100),
        within: Duration::from_millis(500),
    };
    let rig = rig_of(&["alpha"], beat).await;
    let (mut there, mut gone) = (
        socket_at(&rig, "/live").await,
        socket_at(&rig, "/live").await,
    );
    let mut idle = socket_at(&rig, "/_pie/ws").await;
    let answering = async {
        for _ in 0..15 {
            until(&mut there, &[0x89, 0]).await;
            there.write_all(&[0x8a, 0x80, 0, 0, 0, 0]).await.unwrap();
        }
    };
    let silent = async {
        for socket in [&mut gone, &mut idle] {
            let mut raw = Vec::new();
            let ended = socket.read_to_end(&mut raw);
            let ended = tokio::time::timeout(Duration::from_secs(5), ended).await;
            ended.expect("it is ended").unwrap();
            let said = String::from_utf8_lossy(&raw);
            assert!(said.contains("answered no ping"), "{said}");
        }
    };
    tokio::join!(answering, silent);
    assert_eq!(rig.cancelled.load(Ordering::Relaxed), 1, "its driver alone");
}
