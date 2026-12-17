//! Phase 3b Gate: Single-machine multi-process killed EP-rank atomic `EpGroup`
//! withdrawal, failover, and `want_model` routing isolation.
//!
//! Spawns real OS child processes (self-reexec with `PIE_EP_GATE_CHILD=1`) that
//! connect to a real `controller` and real `gateway` over TCP, then sends
//! `SIGKILL` to one EP rank and verifies:
//! 1. `want_model` routes strictly by requested model (`m-ep` vs `m-other`, 503 for unknown).
//! 2. Killing EP rank 1 atomically withdraws BOTH rank 0 and rank 1 of `EpGroup(1)`
//!    from controller routing and gateway dispatch (0 requests to surviving rank 0).
//! 3. Subsequent `m-ep` requests fail over cleanly (10/10) to the healthy DP replica.
//! 4. Killing an independent `--dp` replica leaves its sibling DP replica unaffected.

use std::net::SocketAddr;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use client::{ClientMessage, ServerMessage};
use fabric::control::{
    ControllerLink, EpGroupId, EpGroupMember, Health, Role, WorkerInfo, WorkerStatus,
};
use fabric::gateway::{
    Accepted, GatewayInboundClient, LINK_MAX_FRAME_BYTES, Request, Tokens, WorkerControl,
    connect_gateway_link, dispatch_codec, until_link_lost,
};
use futures::StreamExt;
use ids::{MemberId, ReqId, SessionId, WorkerId};
use tarpc::serde_transport::tcp;
use tarpc::server::{BaseChannel, Channel};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct ChildGuard(Vec<Child>);

impl ChildGuard {
    fn new() -> Self {
        Self(Vec::new())
    }

    fn push(&mut self, child: Child) -> usize {
        let idx = self.0.len();
        self.0.push(child);
        idx
    }

    fn kill_and_reap(&mut self, idx: usize) {
        let child = &mut self.0[idx];
        let _ = child.kill();
        let _ = child.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[derive(Clone)]
struct ChildWorker {
    worker_id: WorkerId,
    label: String,
    gateway: GatewayInboundClient,
}

impl WorkerControl for ChildWorker {
    async fn dispatch(self, _: tarpc::context::Context, req: Request) -> Accepted {
        let corr_id = match &req.message {
            ClientMessage::Ping { corr_id } => *corr_id,
            _ => 1,
        };
        let gw = self.gateway.clone();
        let label = self.label.clone();
        let req_id = req.req_id;
        tokio::spawn(async move {
            let _ = gw
                .push_tokens(
                    until_link_lost(),
                    req_id,
                    Tokens::Chunk(ServerMessage::Response {
                        corr_id,
                        ok: true,
                        result: label,
                    }),
                )
                .await;
            let _ = gw.push_tokens(until_link_lost(), req_id, Tokens::Eos).await;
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

async fn run_child_worker_process() {
    let controller_addr = std::env::var("PIE_GATE_CONTROLLER").expect("controller env");
    let gateway_addr = std::env::var("PIE_GATE_GATEWAY").expect("gateway env");
    let model = std::env::var("PIE_GATE_MODEL").expect("model env");
    let label = std::env::var("PIE_GATE_LABEL").expect("label env");
    let ep_group = match (
        std::env::var("PIE_GATE_EP_GROUP").ok(),
        std::env::var("PIE_GATE_EP_RANK").ok(),
        std::env::var("PIE_GATE_EP_SIZE").ok(),
    ) {
        (Some(g), Some(r), Some(s)) => Some(EpGroupMember {
            group: EpGroupId(g.parse().unwrap()),
            ep_rank: r.parse().unwrap(),
            ep_size: s.parse().unwrap(),
        }),
        _ => None,
    };

    let control = ControllerLink::dial(&controller_addr)
        .await
        .expect("child dial controller");
    let worker_id = control
        .call("register_worker", |c, ctx| {
            let info = WorkerInfo {
                role: Role::Decode,
                model: model.clone(),
                engine: "cpu".into(),
                addr: format!("127.0.0.1:{}", std::process::id()),
                prior: None,
                ep_group,
                routes: Vec::new(),
            };
            async move { c.register_worker(ctx, info).await }
        })
        .await
        .expect("register worker");

    let hb_control = control.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(200));
        loop {
            tick.tick().await;
            let _ = hb_control
                .call("heartbeat", |c, ctx| async move {
                    c.heartbeat(ctx, MemberId::Runtime(worker_id)).await
                })
                .await;
            let _ = hb_control
                .call("report_worker", |c, ctx| async move {
                    c.report_worker(ctx, worker_id, WorkerStatus::default())
                        .await
                })
                .await;
        }
    });

    let mut conn = tcp::connect(gateway_addr.as_str(), dispatch_codec);
    conn.config_mut().max_frame_length(LINK_MAX_FRAME_BYTES);
    let transport = conn.await.expect("child connect gateway");
    let (server_half, inbound) = connect_gateway_link(transport);
    inbound
        .register(until_link_lost(), worker_id)
        .await
        .expect("register with gateway");

    let server = ChildWorker {
        worker_id,
        label,
        gateway: inbound,
    };
    BaseChannel::with_defaults(server_half)
        .execute(server.serve())
        .for_each_concurrent(None, |req| async move {
            tokio::spawn(req);
        })
        .await;
}

fn spawn_child_worker(
    controller_addr: &str,
    gateway_addr: &str,
    model: &str,
    label: &str,
    ep: Option<(u64, u32, u32)>,
) -> Child {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = Command::new(exe);
    cmd.arg("--exact")
        .arg("multiprocess_killed_ep_rank_withdraws_atomically_and_fails_over")
        .arg("--nocapture")
        .env("PIE_EP_GATE_CHILD", "1")
        .env("PIE_GATE_CONTROLLER", controller_addr)
        .env("PIE_GATE_GATEWAY", gateway_addr)
        .env("PIE_GATE_MODEL", model)
        .env("PIE_GATE_LABEL", label);
    if let Some((group, rank, size)) = ep {
        cmd.env("PIE_GATE_EP_GROUP", group.to_string())
            .env("PIE_GATE_EP_RANK", rank.to_string())
            .env("PIE_GATE_EP_SIZE", size.to_string());
    }
    cmd.spawn().expect("spawn child worker process")
}

async fn post_generate(addr: SocketAddr, want_model: Option<&str>) -> (u16, String) {
    let payload = serde_json::to_string(&ClientMessage::Ping { corr_id: 42 }).unwrap();
    let model_hdr = match want_model {
        Some(m) => format!("x-pie-model: {m}\r\n"),
        None => String::new(),
    };
    let req = format!(
        "POST /_pie/run HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nx-pie-identity: default/gate\r\n{model_hdr}Connection: close\r\nContent-Length: {}\r\n\r\n{payload}",
        payload.len()
    );
    let mut stream = TcpStream::connect(addr)
        .await
        .expect("connect gateway http");
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut buf = String::new();
    stream.read_to_string(&mut buf).await.unwrap();
    let status = buf
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    (status, buf)
}

async fn wait_until<F>(timeout: Duration, mut pred: F)
where
    F: FnMut() -> bool,
{
    let start = Instant::now();
    while start.elapsed() < timeout {
        if pred() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("condition timed out after {timeout:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multiprocess_killed_ep_rank_withdraws_atomically_and_fails_over() {
    if std::env::var("PIE_EP_GATE_CHILD").ok().as_deref() == Some("1") {
        run_child_worker_process().await;
        return;
    }

    // Bind ephemeral port for controller.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let ctrl_addr = probe.local_addr().unwrap();
    drop(probe);

    let ctrl_cfg = controller::Config {
        listen: ctrl_addr.to_string(),
        heartbeat_timeout: Duration::from_secs(2),
        tick_interval: Duration::from_millis(100),
        cluster_policies: Vec::new(),
    };
    let ctrl = controller::run(ctrl_cfg).await.expect("start controller");
    let ctrl_routing = ctrl.gateway_watch();

    let gw_cfg = gateway::Config {
        listen: SocketAddr::from(([127, 0, 0, 1], 0)),
        worker_listen: SocketAddr::from(([127, 0, 0, 1], 0)),
        controller: ctrl_addr.to_string(),
        advertise: None,
    };
    let gw = gateway::run(gw_cfg).await.expect("start gateway");
    let gw_http = gw.listen_addr;
    let gw_worker = gw.worker_addr.to_string();

    let mut children = ChildGuard::new();
    // EpGroup(1): 2 real OS processes (ep_rank 0 & 1) serving model "m-ep".
    let _ep0 = children.push(spawn_child_worker(
        &ctrl_addr.to_string(),
        &gw_worker,
        "m-ep",
        "worker=ep0",
        Some((1, 0, 2)),
    ));
    let ep1 = children.push(spawn_child_worker(
        &ctrl_addr.to_string(),
        &gw_worker,
        "m-ep",
        "worker=ep1",
        Some((1, 1, 2)),
    ));
    // Independent --dp replicas serving "m-ep".
    let _dp_healthy = children.push(spawn_child_worker(
        &ctrl_addr.to_string(),
        &gw_worker,
        "m-ep",
        "worker=dp_healthy",
        None,
    ));
    let dp_victim = children.push(spawn_child_worker(
        &ctrl_addr.to_string(),
        &gw_worker,
        "m-ep",
        "worker=dp_victim",
        None,
    ));
    // Distinct model "m-other" to verify `want_model` routing isolation.
    let _other = children.push(spawn_child_worker(
        &ctrl_addr.to_string(),
        &gw_worker,
        "m-other",
        "worker=other_model",
        None,
    ));

    // Wait until all 5 real OS worker processes are registered and Healthy.
    wait_until(Duration::from_secs(10), || {
        let t = ctrl_routing.borrow();
        t.workers.len() == 5 && t.workers.iter().all(|w| w.health == Health::Healthy)
    })
    .await;
    // Brief settle so all gateway TCP links finish `register`.
    tokio::time::sleep(Duration::from_millis(150)).await;

    // 1. Verify `want_model` routing isolation.
    let (status, body) = post_generate(gw_http, Some("m-other")).await;
    assert_eq!(status, 200, "m-other request failed: {body}");
    assert!(
        body.contains("worker=other_model"),
        "expected other_model, got: {body}"
    );

    let (status, body) = post_generate(gw_http, Some("m-ep")).await;
    assert_eq!(status, 200, "m-ep request failed: {body}");
    assert!(
        !body.contains("worker=other_model"),
        "m-ep leaked onto m-other: {body}"
    );

    let (status, _body) = post_generate(gw_http, Some("nonexistent-model")).await;
    assert_eq!(
        status, 503,
        "unknown want_model must return 503 Service Unavailable"
    );

    // 2. SIGKILL EP rank 1 OS process -> ENTIRE EpGroup(1) (both ep0 and ep1)
    //    must withdraw atomically from controller routing!
    children.kill_and_reap(ep1);

    wait_until(Duration::from_secs(5), || {
        let t = ctrl_routing.borrow();
        !t.workers
            .iter()
            .any(|w| w.ep_group.is_some_and(|ep| ep.group == EpGroupId(1)))
            && t.workers
                .iter()
                .filter(|w| w.model == "m-ep" && w.health == Health::Healthy)
                .count()
                == 2
    })
    .await;

    // 3. Also kill dp_victim -> verify independent dp_healthy remains Healthy!
    children.kill_and_reap(dp_victim);
    wait_until(Duration::from_secs(5), || {
        let t = ctrl_routing.borrow();
        t.workers
            .iter()
            .filter(|w| w.model == "m-ep" && w.health == Health::Healthy)
            .count()
            == 1
    })
    .await;

    // 4. Send 10 consecutive requests for "m-ep": 10/10 MUST land on dp_healthy,
    //    NEVER on surviving ep0 process!
    for i in 0..10 {
        let (status, body) = post_generate(gw_http, Some("m-ep")).await;
        assert_eq!(status, 200, "failover request #{i} failed: {body}");
        assert!(
            body.contains("worker=dp_healthy"),
            "failover request #{i} did not land on dp_healthy: {body}"
        );
        assert!(
            !body.contains("worker=ep0"),
            "surviving EP rank 0 served traffic after rank 1 died!"
        );
    }

    // 5. Verify m-other is completely unaffected.
    let (status, body) = post_generate(gw_http, Some("m-other")).await;
    assert_eq!(status, 200);
    assert!(body.contains("worker=other_model"));

    drop(children);
    gw.shutdown().await;
    ctrl.shutdown().await;
}
