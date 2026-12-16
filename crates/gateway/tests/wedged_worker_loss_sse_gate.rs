//! Regression gate: a wedged worker lane on a fatal shard fault must still
//! end every relayed HTTP response well within `DRAIN_GRACE` (no hang on
//! wedged turn tasks): one that had its head is cut short, never ended as a
//! whole one, and one that had none is a 503.
//!
//! Exercises the exact standalone fatal-fault shutdown sequence:
//! 1. `sessions.begin_drain()`
//! 2. Worker drops its gateway `serve_task` (`disconnect_control_plane`), even
//!    while a wedged per-turn task still holds a `GatewayInboundClient` clone.
//! 3. `sessions.drain(...)` waits for in-flight HTTP handlers to end.
//! 4. `GatewayHandle::shutdown_within(...)` flushes final HTTP bytes and closes
//!    client sockets.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
use serde_json::json;
use tarpc::serde_transport::tcp;
use tarpc::server::{BaseChannel, Channel};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{Notify, watch};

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

#[derive(Clone)]
struct WedgedWorker {
    worker_id: WorkerId,
    gateway: GatewayInboundClient,
    emit_chunks: usize,
    wedged: Arc<Notify>,
}

impl WorkerControl for WedgedWorker {
    async fn dispatch(self, _: tarpc::context::Context, req: Request) -> Accepted {
        let ClientMessage::Serve { corr_id, .. } = req.message else {
            panic!("unexpected {:?}", req.message);
        };
        let gw = self.gateway.clone();
        let req_id = req.req_id;
        let emit_chunks = self.emit_chunks;
        let wedged = self.wedged.clone();
        // Deliberately leak a wedged task that retains `gw: GatewayInboundClient`
        // forever, mimicking a `session_driver` blocked on a wedged GPU lane.
        tokio::spawn(async move {
            let push = async |message: ServerMessage| {
                let _ = gw
                    .push_tokens(until_link_lost(), req_id, Tokens::Chunk(message))
                    .await;
            };
            if emit_chunks > 0 {
                push(ServerMessage::ServeHead {
                    corr_id,
                    status: 200,
                    headers: vec![("content-type".into(), "text/event-stream".into())],
                })
                .await;
            }
            for i in 0..emit_chunks {
                push(ServerMessage::ServeChunk {
                    corr_id,
                    data: format!("data: tok-{i}\n\n").into_bytes(),
                })
                .await;
            }
            wedged.notify_one();
            // Wedge forever while holding `gw` alive!
            std::future::pending::<()>().await;
            drop(gw);
        });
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

struct TestRig {
    listen_addr: SocketAddr,
    sessions: gateway::session::Sessions,
    gw_handle: gateway::GatewayHandle,
    serve_task: tokio::task::JoinHandle<()>,
    wedged: Arc<Notify>,
    _ctrl: controller::Handle,
}

async fn setup_rig(emit_chunks: usize) -> TestRig {
    let ctrl = controller::embed(controller::Config::default());
    let control = EmbeddedControl(ctrl.clone());

    let gw_cfg = gateway::Config {
        listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        worker_listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        ..gateway::Config::default()
    };
    let gw = gateway::bind(gw_cfg, control).await.expect("bind gateway");
    let listen_addr = gw.listen_addr;
    let worker_addr = gw.worker_addr;
    let sessions = gw.state.sessions.clone();
    let gw_handle = gw.into_handle();

    let worker_id = ctrl
        .register_worker(WorkerInfo {
            role: Role::Decode,
            model: "test-model".to_string(),
            engine: "cpu".to_string(),
            addr: "127.0.0.1:1".to_string(),
            prior: None,
            ep_group: None,
            routes: Vec::new(),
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

    // Wait until controller routing table marks the worker healthy.
    let mut routing_rx = ctrl.gateway_watch();
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if routing_rx
                .borrow_and_update()
                .workers
                .iter()
                .any(|w| w.id == worker_id && w.health == Health::Healthy)
            {
                break;
            }
            routing_rx.changed().await.expect("routing watch open");
        }
    })
    .await
    .expect("worker became healthy");

    let wedged = Arc::new(Notify::new());
    let worker = WedgedWorker {
        worker_id,
        gateway: inbound,
        emit_chunks,
        wedged: wedged.clone(),
    };
    let serve_task = tokio::spawn(
        BaseChannel::with_defaults(server_half)
            .execute(worker.serve())
            .for_each_concurrent(None, |req| async move {
                tokio::spawn(req);
            }),
    );

    TestRig {
        listen_addr,
        sessions,
        gw_handle,
        serve_task,
        wedged,
        _ctrl: ctrl,
    }
}

fn decode_chunked_body(raw: &str) -> String {
    let mut out = String::new();
    let mut rest = raw;
    while let Some((len_hex, after_len)) = rest.split_once("\r\n") {
        let len_hex = len_hex.split(';').next().unwrap_or(len_hex).trim();
        let Ok(len) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        if len == 0 || after_len.len() < len + 2 {
            break;
        }
        out.push_str(&after_len[..len]);
        rest = &after_len[len + 2..];
    }
    out
}

#[tokio::test]
async fn wedged_streaming_turn_is_cut_short_within_drain_grace() {
    let rig = setup_rig(3).await;

    let mut stream = TcpStream::connect(rig.listen_addr)
        .await
        .expect("connect HTTP client");
    let body = json!({
        "model": "pie",
        "stream": true,
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
        rig.listen_addr,
        body.len(),
        body
    );
    stream
        .write_all(req.as_bytes())
        .await
        .expect("write request");

    // Read until the client has observed all 3 streamed chunks on the wire.
    let mut received = Vec::new();
    let mut buf = [0u8; 4096];
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let n = stream.read(&mut buf).await.expect("read initial SSE");
            assert!(n > 0, "unexpected early EOF before chunks arrived");
            received.extend_from_slice(&buf[..n]);
            let text = String::from_utf8_lossy(&received);
            if text.contains("tok-2") {
                break;
            }
        }
    })
    .await
    .expect("received 3 initial SSE chunks");

    // Trigger fatal-fault shutdown while the worker turn task remains wedged forever.
    let fault_t0 = Instant::now();
    let shutdown_task = tokio::spawn(async move {
        rig.sessions.begin_drain();
        rig.serve_task.abort();
        let _ = rig.serve_task.await;
        rig.sessions.drain(Duration::from_secs(2)).await;
        rig.gw_handle
            .shutdown_within(Duration::from_millis(500))
            .await;
        rig.sessions.live()
    });

    // The client's connection ends well inside 2s: a cut body may end it
    // either way.
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            match stream.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => received.extend_from_slice(&buf[..n]),
            }
        }
    })
    .await
    .expect("client's connection ended within 2s");

    let live_after = tokio::time::timeout(Duration::from_secs(2), shutdown_task)
        .await
        .expect("shutdown sequence finished within 2s")
        .expect("shutdown task did not panic");
    let elapsed = fault_t0.elapsed();
    assert_eq!(live_after, 0, "all gateway sessions should drain cleanly");
    assert!(
        elapsed < Duration::from_secs(2),
        "fault error delivery took too long: {elapsed:?}"
    );

    let full = String::from_utf8(received).expect("valid UTF-8 HTTP response");
    let (headers, raw_body) = full
        .split_once("\r\n\r\n")
        .expect("HTTP response has headers and body");
    assert!(
        headers.starts_with("HTTP/1.1 200 OK"),
        "expected HTTP 200 SSE response, got:\n{headers}"
    );
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked"),
        "{headers}"
    );
    assert!(
        !raw_body.ends_with("0\r\n\r\n"),
        "a body cut short must not end as a whole one:\n{raw_body:?}"
    );
    let body_text = decode_chunked_body(raw_body);
    assert!(body_text.contains("tok-0") && body_text.contains("tok-2"));
}

#[tokio::test]
async fn wedged_turn_with_no_head_is_a_503_within_drain_grace() {
    let rig = setup_rig(0).await;

    let mut stream = TcpStream::connect(rig.listen_addr)
        .await
        .expect("connect HTTP client");
    let body = json!({
        "model": "pie",
        "stream": false,
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
        rig.listen_addr,
        body.len(),
        body
    );
    stream
        .write_all(req.as_bytes())
        .await
        .expect("write request");

    // Wait until the worker has taken the request and wedged before any output.
    tokio::time::timeout(Duration::from_secs(2), rig.wedged.notified())
        .await
        .expect("worker wedged on turn");

    let fault_t0 = Instant::now();
    let shutdown_task = tokio::spawn(async move {
        rig.sessions.begin_drain();
        rig.serve_task.abort();
        let _ = rig.serve_task.await;
        rig.sessions.drain(Duration::from_secs(2)).await;
        rig.gw_handle
            .shutdown_within(Duration::from_millis(500))
            .await;
        rig.sessions.live()
    });

    let mut received = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut received))
        .await
        .expect("client observed clean EOF within 2s")
        .expect("clean HTTP EOF without TCP reset");

    let live_after = tokio::time::timeout(Duration::from_secs(2), shutdown_task)
        .await
        .expect("shutdown sequence finished within 2s")
        .expect("shutdown task did not panic");
    let elapsed = fault_t0.elapsed();
    assert_eq!(live_after, 0, "all gateway sessions should drain cleanly");
    assert!(
        elapsed < Duration::from_secs(2),
        "fault error delivery took too long: {elapsed:?}"
    );

    let full = String::from_utf8(received).expect("valid UTF-8 HTTP response");
    let (headers, raw_body) = full
        .split_once("\r\n\r\n")
        .expect("HTTP response has headers and body");
    assert!(
        headers.starts_with("HTTP/1.1 503 Service Unavailable"),
        "expected HTTP 503 structured error, got:\n{headers}\nbody:\n{raw_body}"
    );
    assert!(
        raw_body.contains(gateway::session::LOST_AFTER_OUTPUT),
        "unexpected body: {raw_body}"
    );
}
