//! The gateway relays any `/v1/*` request to the driver of the model it
//! names, knowing no route: the method, path, query, headers and body reach
//! the program the worker runs under `client::DRIVER` as they came, and what
//! it emits (a JSON body, SSE frames, a binary file, an error) is the reply.
//!
//! The workers here stand in for a driver: each answers by the path it is
//! handed, as a driver serving `/v1/rerank` and `/v1/audio/speech` would,
//! and refuses any other path with a 404 of its own. Two serve different
//! models, so a request reaching the right one proves its model chose it.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use client::{ClientMessage, ServerMessage};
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

/// What a worker was asked to launch: its model, the program, the input.
type Launched = Arc<Mutex<Vec<(String, String, Value)>>>;

/// A worker serving `model` whose driver is this test's: see the module.
#[derive(Clone)]
struct DriverWorker {
    worker_id: WorkerId,
    model: String,
    gateway: GatewayInboundClient,
    launched: Launched,
}

/// A WAV header and a few samples: bytes no text decoding keeps whole.
const SPEECH: [&[u8]; 2] = [
    b"RIFF\x24\0\0\0WAVEfmt ",
    &[0x00, 0xff, 0x80, 0x7f, 0xfe, 0x01],
];

impl DriverWorker {
    /// The driver's events for `input`, the Envelope the gateway sent.
    fn answer(&self, input: &Value) -> Vec<(&'static str, Result<String, Vec<u8>>)> {
        let path = input["path"].as_str().unwrap_or_default();
        let said = |v: Value| Ok(v.to_string());
        match path {
            "/v1/rerank" => vec![(
                "return",
                said(json!({"object": "list", "model": self.model, "input": input})),
            )],
            "/v1/audio/speech" => SPEECH
                .iter()
                .map(|bytes| ("file", Err(bytes.to_vec())))
                .chain([("return", Ok(String::new()))])
                .collect(),
            "/v1/audio/transcriptions" => vec![(
                "return",
                said(json!({"text": "hello", "model": self.model, "input": input})),
            )],
            "/v1/custom/stream" => vec![
                ("message", said(json!({"data": "one"}))),
                ("message", said(json!({"event": "delta", "data": {"n": 2}}))),
                ("message", said(json!({"data": "[DONE]"}))),
                ("return", Ok(String::new())),
            ],
            other => vec![(
                "error",
                said(json!({"status": 404, "body": {"error": {
                    "message": format!("this driver serves no `{other}`"),
                    "type": "invalid_request_error",
                }}})),
            )],
        }
    }
}

impl WorkerControl for DriverWorker {
    async fn dispatch(self, _: tarpc::context::Context, req: Request) -> Accepted {
        let gw = self.gateway.clone();
        let req_id = req.req_id;
        let push = async move |gw: &GatewayInboundClient, token: Tokens| {
            let _ = gw.push_tokens(until_link_lost(), req_id, token).await;
        };
        match req.message {
            ClientMessage::LaunchProcess {
                corr_id,
                inferlet,
                input,
                ..
            } => {
                let input: Value = serde_json::from_str(&input).expect("the input is JSON");
                self.launched
                    .lock()
                    .unwrap()
                    .push((self.model.clone(), inferlet, input.clone()));
                let events = self.answer(&input);
                tokio::spawn(async move {
                    let pid = format!("proc-{}", req_id.0);
                    let started = ServerMessage::Response {
                        corr_id,
                        ok: true,
                        result: pid.clone(),
                    };
                    push(&gw, Tokens::Chunk(started)).await;
                    for (event, value) in events {
                        let message = match value {
                            Ok(value) => ServerMessage::ProcessEvent {
                                process_id: pid.clone(),
                                event: event.to_string(),
                                value,
                            },
                            Err(bytes) => ServerMessage::File {
                                process_id: pid.clone(),
                                file_hash: String::new(),
                                chunk_index: 0,
                                total_chunks: 1,
                                chunk_data: bytes,
                                name: Some("speech.wav".into()),
                            },
                        };
                        push(&gw, Tokens::Chunk(message)).await;
                    }
                    push(&gw, Tokens::Eos).await;
                });
            }
            ClientMessage::Query { corr_id, .. } => {
                tokio::spawn(async move {
                    let status = json!({"alpha.kv_pages_total": 8, "org/beta.kv_pages_total": 8});
                    let answer = ServerMessage::Response {
                        corr_id,
                        ok: true,
                        result: status.to_string(),
                    };
                    push(&gw, Tokens::Chunk(answer)).await;
                    push(&gw, Tokens::Eos).await;
                });
            }
            other => panic!("unexpected {other:?}"),
        }
        Accepted::Ok {
            worker: self.worker_id,
        }
    }

    async fn cancel(self, _: tarpc::context::Context, _: ReqId) {}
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
    async fn replicate(
        self,
        _: tarpc::context::Context,
        _: Vec<[u8; 32]>,
        _: String,
    ) -> Result<u32, String> {
        Ok(0)
    }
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
    blobs: std::sync::Arc<gateway::blob::GatewayOriginStore>,
    launched: Launched,
    _gateway: gateway::GatewayHandle,
    _ctrl: controller::Handle,
}

/// A gateway with a worker for each of `models`.
async fn rig(models: &[&str]) -> Rig {
    let ctrl = controller::embed(controller::Config::default());
    let gw_cfg = gateway::Config {
        listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        worker_listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        ..gateway::Config::default()
    };
    let gw = gateway::bind(gw_cfg, EmbeddedControl(ctrl.clone()))
        .await
        .expect("bind gateway");
    let listen_addr = gw.listen_addr;
    let worker_addr = gw.worker_addr;
    let blobs = gw.state.blobs.clone();
    let gateway = gw.into_handle();
    let launched = Launched::default();

    for model in models {
        let worker_id = ctrl
            .register_worker(WorkerInfo {
                role: Role::Decode,
                model: model.to_string(),
                engine: "cpu".to_string(),
                addr: "127.0.0.1:1".to_string(),
                prior: None,
                ep_group: None,
                routes: vec!["/v1".to_string()],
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
            launched: launched.clone(),
        };
        tokio::spawn(
            BaseChannel::with_defaults(server_half)
                .execute(worker.serve())
                .for_each_concurrent(None, |req| async move {
                    tokio::spawn(req);
                }),
        );
    }
    Rig {
        listen_addr,
        blobs,
        launched,
        _gateway: gateway,
        _ctrl: ctrl,
    }
}

struct Reply {
    status: u16,
    headers: String,
    body: Vec<u8>,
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
        out.extend_from_slice(&raw[at + 2..at + 2 + len]);
        raw = &raw[at + 2 + len + 2..];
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
    // A body refused by its length may be cut off: its reply is read anyway.
    let _ = stream.write_all(body).await;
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
    let body = if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        dechunk(rest)
    } else {
        rest.to_vec()
    };
    Reply {
        status,
        headers,
        body,
    }
}

const JSON: (&str, &str) = ("Content-Type", "application/json");

/// A path no route names reaches the driver of the model its body names,
/// with its method, query, headers and body; the driver's JSON is the reply.
#[tokio::test]
async fn a_custom_path_reaches_the_driver_of_the_model_its_body_names() {
    let rig = rig(&["alpha", "beta"]).await;
    for model in ["alpha", "beta", "alpha"] {
        let body = json!({"model": model, "query": "q", "documents": ["a", "b"]}).to_string();
        let reply = send(
            &rig,
            "POST",
            "/v1/rerank?top_n=1",
            &[JSON, ("Authorization", "Bearer s3cret"), ("X-Trace", "t-1")],
            body.as_bytes(),
        )
        .await;
        assert_eq!(
            reply.status,
            200,
            "{}",
            String::from_utf8_lossy(&reply.body)
        );
        let answer = reply.json();
        assert_eq!(answer["model"], model, "the model the body names served it");
        let input = &answer["input"];
        assert_eq!(input["method"], "POST");
        assert_eq!(input["path"], "/v1/rerank");
        assert_eq!(input["query"], json!({"top_n": "1"}));
        assert_eq!(input["body"]["documents"], json!(["a", "b"]));
        assert_eq!(input["headers"]["content-type"], "application/json");
        assert_eq!(input["headers"]["x-trace"], "t-1");
        assert!(
            input["headers"].get("authorization").is_none(),
            "no credential is handed on: {input}"
        );
        assert_eq!(input["continuable"], true);
    }
    let launched = rig.launched.lock().unwrap();
    assert!(
        launched
            .iter()
            .all(|(_, inferlet, _)| inferlet == client::DRIVER),
        "every request runs the driver's one name: {launched:?}"
    );
}

/// A binary reply (speech) is the file's bytes, typed by its name.
#[tokio::test]
async fn a_driver_s_audio_is_the_reply_s_bytes() {
    let rig = rig(&["alpha"]).await;
    let body = json!({"model": "alpha", "input": "hi", "voice": "ryan"}).to_string();
    let reply = send(&rig, "POST", "/v1/audio/speech", &[JSON], body.as_bytes()).await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("content-type"), Some("audio/wav"));
    assert_eq!(reply.body, SPEECH.concat());
}

/// Frames are SSE, whatever the path.
#[tokio::test]
async fn a_driver_s_frames_stream_as_sse() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "POST", "/v1/custom/stream", &[JSON], b"{}").await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("content-type"), Some("text/event-stream"));
    let text = String::from_utf8(reply.body).unwrap();
    assert!(text.contains("data: one\n\n"), "{text}");
    assert!(text.contains("event: delta\ndata: {\"n\":2}\n\n"), "{text}");
    assert!(text.contains("data: [DONE]\n\n"), "{text}");
}

/// A path the driver does not serve is its 404; a `GET` reaches it as one.
#[tokio::test]
async fn a_path_the_driver_does_not_serve_is_its_404() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "GET", "/v1/nothing/here?x=1", &[], b"").await;
    assert_eq!(reply.status, 404);
    let answer = reply.json();
    assert!(
        answer["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/v1/nothing/here"),
        "{answer}"
    );
    let launched = rig.launched.lock().unwrap();
    let (_, _, input) = launched.last().unwrap();
    assert_eq!(input["method"], "GET");
    assert_eq!(input["body"], json!({}));
}

/// The gateway's own routes stay its own: the model list and one model by
/// its id, which may hold a `/`, are answered with no driver launched.
#[tokio::test]
async fn the_models_routes_are_the_hosts() {
    let rig = rig(&["alpha"]).await;
    let reply = send(&rig, "GET", "/v1/models", &[], b"").await;
    assert_eq!(reply.status, 200);
    let ids: Vec<Value> = reply.json()["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].clone())
        .collect();
    assert_eq!(ids, [json!("alpha"), json!("org/beta")]);
    let reply = send(&rig, "GET", "/v1/models/org/beta", &[], b"").await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json()["id"], "org/beta");
    let reply = send(&rig, "GET", "/v1/models/gamma", &[], b"").await;
    assert_eq!(reply.status, 404);
    assert_eq!(reply.json()["error"]["code"], "model_not_found");
    assert!(rig.launched.lock().unwrap().is_empty(), "no driver ran");
}

/// A body past the limit is refused before any driver sees it, in the error
/// shape of the protocol the request speaks.
#[tokio::test]
async fn a_body_past_the_limit_is_refused_at_the_gateway() {
    let rig = rig(&["alpha"]).await;
    let big = vec![b' '; gateway::worker::MAX_CLIENT_FRAME_BYTES + 1];
    let reply = send(&rig, "POST", "/v1/anything", &[JSON], &big).await;
    assert_eq!(reply.status, 413);
    assert_eq!(reply.json()["error"]["code"], "request_too_large");
    let reply = send(
        &rig,
        "POST",
        "/v1/messages",
        &[JSON, ("anthropic-version", "2023-06-01")],
        &big,
    )
    .await;
    assert_eq!(reply.status, 413);
    assert_eq!(reply.json()["error"]["type"], "request_too_large");
    assert!(rig.launched.lock().unwrap().is_empty(), "no driver ran");
}

/// A body past the inline limit is held on the gateway for its exchange:
/// served at `/_pie/blobs/{hash}` while its lease lives, and gone after.
#[tokio::test]
async fn a_body_past_the_inline_limit_is_served_while_its_exchange_lasts() {
    let rig = rig(&["alpha"]).await;
    let body: Vec<u8> = (0..gateway::blob::INLINE_MAX + 4096)
        .map(|i| (i % 251) as u8)
        .collect();
    let gateway::blob::Staged::Held(lease) =
        (rig.blobs).stage("image/png", bytes::Bytes::from(body.clone()))
    else {
        panic!("a body past {} bytes is held", gateway::blob::INLINE_MAX)
    };
    let reference = lease.reference().clone();
    assert_eq!(reference.size, body.len() as u64);
    assert_eq!(reference.origin, format!("http://{}", rig.listen_addr));
    let path = format!("/_pie/blobs/{}", reference.hash);
    let reply = send(&rig, "GET", &path, &[], b"").await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("content-type"), Some("image/png"));
    assert_eq!(reply.body, body);
    drop(lease);
    assert!(rig.blobs.is_empty());
    let reply = send(&rig, "GET", &path, &[], b"").await;
    assert_eq!(reply.status, 404);
}

/// Two models mounting the same path are told apart by the JSON body's
/// `model`; a body that names neither is refused, asking for the header.
#[tokio::test]
async fn a_shared_path_is_told_apart_by_the_model_or_refused() {
    let rig = rig(&["alpha", "beta"]).await;
    let body = json!({"model": "beta"}).to_string();
    let reply = send(&rig, "POST", "/v1/rerank", &[JSON], body.as_bytes()).await;
    assert_eq!(reply.status, 200, "{}", String::from_utf8_lossy(&reply.body));
    assert_eq!(reply.json()["model"], "beta");
    let reply = send(&rig, "POST", "/v1/rerank", &[JSON], b"{}").await;
    assert_eq!(reply.status, 400);
    let message = reply.json()["error"]["message"].as_str().unwrap().to_string();
    assert!(message.contains("x-pie-model"), "{message}");
    let reply = send(
        &rig,
        "POST",
        "/v1/rerank",
        &[JSON, ("x-pie-model", "alpha")],
        b"{}",
    )
    .await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.json()["model"], "alpha");
}
