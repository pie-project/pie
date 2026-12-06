use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context, Result, anyhow};
use client::{ClientMessage, ServerMessage};
use fabric::control::GatewayEndpoint;
use fabric::gateway::{
    Accepted, Control, GatewayInboundClient, LINK_MAX_FRAME_BYTES, Priority, Request, Tokens,
    WorkerControl, WorkerControlServerChannel, connect_gateway_link, dispatch_codec,
};
use futures::StreamExt;
use ids::{ReqId, SessionId, TenantId, WorkerId};
use runtime::server::ClientId;
use tarpc::serde_transport::tcp;
#[cfg(unix)]
use tarpc::serde_transport::unix;
use tarpc::server::{BaseChannel, Channel};
use tokio::sync::{Notify, mpsc};

/// The room a pushed message's envelope (its request id, the chunk wrapper,
/// the codec's framing) takes beside its payload in one link frame: a
/// payload past [`LINK_MAX_FRAME_BYTES`] less this is replaced by a refusal.
const LINK_HEADROOM_BYTES: usize = 64 * 1024;

const TURN_QUEUE_DEPTH: usize = 64;

pub struct GatewayLink {
    serve_task: tokio::task::JoinHandle<()>,
    alive_task: tokio::task::JoinHandle<()>,
}

impl Drop for GatewayLink {
    fn drop(&mut self) {
        self.serve_task.abort();
        self.alive_task.abort();
    }
}

pub async fn connect_gateway(addr: &str, worker_id: WorkerId) -> Result<GatewayLink> {
    let (server_half, gateway) = if let Some(path) = addr
        .strip_prefix("unix://")
        .or_else(|| addr.strip_prefix("unix:"))
    {
        #[cfg(unix)]
        {
            let mut conn = unix::connect(path, dispatch_codec);
            conn.config_mut().max_frame_length(LINK_MAX_FRAME_BYTES);
            let transport = conn
                .await
                .with_context(|| format!("dialing gateway at {addr}"))?;
            connect_gateway_link(transport)
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            anyhow::bail!(
                "{addr}: a `unix://` gateway address is distributed serving, which needs a unix-domain socket; this build is single-node and speaks `tcp://`"
            )
        }
    } else {
        let tcp_addr = addr.strip_prefix("tcp://").unwrap_or(addr);
        let mut conn = tcp::connect(tcp_addr, dispatch_codec);
        conn.config_mut().max_frame_length(LINK_MAX_FRAME_BYTES);
        let transport = conn
            .await
            .with_context(|| format!("dialing gateway at {addr}"))?;
        let _ = transport.get_ref().set_nodelay(true);
        connect_gateway_link(transport)
    };

    gateway
        .register(tarpc::context::current(), worker_id)
        .await
        .with_context(|| format!("registering worker with gateway at {addr}"))?;
    tracing::info!(%worker_id, gateway = %addr, "worker registered with gateway (dial-in)");

    let alive_task = tokio::spawn(keep_alive(gateway.clone(), worker_id));
    let server = WorkerControlServer {
        worker_id,
        gateway: TokenSink::Rpc(gateway),
        sessions: Arc::new(SessionRegistry::default()),
    };
    let serve_task = tokio::spawn(
        BaseChannel::with_defaults(server_half)
            .execute(server.serve())
            .for_each_concurrent(None, |req| async move {
                tokio::spawn(req);
            }),
    );

    Ok(GatewayLink {
        serve_task,
        alive_task,
    })
}

/// Connects to an in-process gateway over `tarpc`'s unbounded memory channels
/// (zero TCP syscalls, zero MessagePack framing, identical lifecycle).
/// When `direct_sessions` is supplied (standalone `pie serve`), token delivery
/// calls `gateway::Sessions::feed_from` directly in-process, bypassing per-frame
/// `tarpc` RPC spans, timers, and `tokio::spawn` overhead.
pub async fn connect_inproc_gateway(
    server_half: WorkerControlServerChannel,
    gateway: GatewayInboundClient,
    worker_id: WorkerId,
    #[cfg(feature = "standalone")] direct_sessions: Option<gateway::session::Sessions>,
) -> Result<GatewayLink> {
    gateway
        .register(tarpc::context::current(), worker_id)
        .await
        .context("registering worker with in-proc gateway")?;
    tracing::info!(%worker_id, "worker registered with in-proc gateway");

    let alive_task = tokio::spawn(keep_alive(gateway.clone(), worker_id));
    #[cfg(feature = "standalone")]
    let sink = match direct_sessions {
        Some(sessions) => TokenSink::Direct {
            sessions,
            worker_id,
        },
        None => TokenSink::Rpc(gateway),
    };
    #[cfg(not(feature = "standalone"))]
    let sink = TokenSink::Rpc(gateway);
    let server = WorkerControlServer {
        worker_id,
        gateway: sink,
        sessions: Arc::new(SessionRegistry::default()),
    };
    let serve_task = tokio::spawn(
        BaseChannel::with_defaults(server_half)
            .execute(server.serve())
            .for_each_concurrent(None, |req| async move {
                tokio::spawn(req);
            }),
    );

    Ok(GatewayLink {
        serve_task,
        alive_task,
    })
}

/// How often a link to a gateway is checked.
const ALIVE_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

/// Calls the gateway each [`ALIVE_EVERY`] until its link is down, so the
/// link is reaped and dialed again.
async fn keep_alive(gateway: GatewayInboundClient, worker_id: WorkerId) {
    loop {
        if let Err(tarpc::client::RpcError::Shutdown) = gateway
            .report(tarpc::context::current(), worker_id, Default::default())
            .await
        {
            tracing::info!("the gateway link is down; ending it");
            return;
        }
        tokio::time::sleep(ALIVE_EVERY).await;
    }
}

pub struct GatewayLinkManager {
    worker_id: WorkerId,
    pinned: HashSet<String>,
    links: HashMap<String, GatewayLink>,
}

impl GatewayLinkManager {
    pub fn new(worker_id: WorkerId, pinned: Vec<String>) -> Self {
        runtime::policy::budgets::set_worker_tag(format!("rt:{}", worker_id.0));
        Self {
            worker_id,
            pinned: pinned.iter().map(|a| canonical_addr(a)).collect(),
            links: HashMap::new(),
        }
    }

    pub fn insert_inproc(&mut self, addr: &str, link: GatewayLink) {
        let key = canonical_addr(addr);
        self.pinned.insert(key.clone());
        self.links.insert(key, link);
    }

    pub async fn dial_pinned(&mut self) -> Result<()> {
        let mut pinned: Vec<String> = self.pinned.iter().cloned().collect();
        pinned.sort();
        for addr in pinned {
            if self.links.contains_key(&addr) {
                continue;
            }
            let link = connect_gateway(&addr, self.worker_id)
                .await
                .with_context(|| format!("dialing pinned gateway at {addr}"))?;
            self.links.insert(addr, link);
        }
        Ok(())
    }

    pub async fn reconcile(&mut self, roster: &[GatewayEndpoint]) {
        let desired: HashSet<String> = self
            .pinned
            .iter()
            .cloned()
            .chain(roster.iter().map(|g| canonical_addr(&g.addr)))
            .collect();

        // A live link to a gateway the roster leaves out is kept: the roster
        // may be a restarted controller's, which has not heard from that
        // gateway yet. A gateway that goes closes its links, and they are
        // reaped then.
        for addr in self.links.keys().filter(|addr| !desired.contains(*addr)) {
            tracing::debug!(
                worker = %self.worker_id,
                gateway = %addr,
                "a linked gateway is not on the roster; keeping the link while it lives"
            );
        }

        let to_dial: Vec<String> = desired
            .into_iter()
            .filter(|addr| !self.links.contains_key(addr))
            .collect();
        for addr in to_dial {
            match connect_gateway(&addr, self.worker_id).await {
                Ok(link) => {
                    self.links.insert(addr, link);
                }
                Err(e) => tracing::warn!(
                    worker = %self.worker_id,
                    gateway = %addr,
                    error = %e,
                    "gateway dial failed; will retry on next roster update"
                ),
            }
        }
    }

    /// Whether a gateway this worker should be linked to has no link: one
    /// whose dial failed, as a restarted gateway's can before it listens.
    pub fn missing(&self, roster: &[GatewayEndpoint]) -> bool {
        self.pinned
            .iter()
            .cloned()
            .chain(roster.iter().map(|g| canonical_addr(&g.addr)))
            .any(|addr| !self.links.contains_key(&addr))
    }

    pub fn reap_dead(&mut self) -> Vec<String> {
        let dead: Vec<String> = self
            .links
            .iter()
            .filter(|(_, link)| link.serve_task.is_finished() || link.alive_task.is_finished())
            .map(|(addr, _)| addr.clone())
            .collect();
        for addr in &dead {
            self.links.remove(addr);
            tracing::warn!(
                worker = %self.worker_id,
                gateway = %addr,
                "gateway link died; dropping it so it can be re-dialed"
            );
        }
        if !dead.is_empty() && self.links.is_empty() {
            // No gateway carries the cluster's grants/budgets now: fail closed
            // until a gateway link pushes again.
            runtime::policy::grants::withdraw();
            runtime::policy::budgets::withdraw();
        }
        dead
    }

    pub fn addrs(&self) -> Vec<String> {
        let mut addrs: Vec<String> = self.links.keys().cloned().collect();
        addrs.sort();
        addrs
    }
}

fn canonical_addr(addr: &str) -> String {
    if addr.starts_with("unix:") {
        addr.to_string()
    } else {
        addr.strip_prefix("tcp://").unwrap_or(addr).to_string()
    }
}

#[derive(Clone)]
enum TokenSink {
    Rpc(GatewayInboundClient),
    #[cfg(feature = "standalone")]
    Direct {
        sessions: gateway::session::Sessions,
        worker_id: WorkerId,
    },
}

impl TokenSink {
    async fn push_one(&self, req_id: ReqId, chunk: Tokens) -> Result<Control, tarpc::client::RpcError> {
        match self {
            TokenSink::Rpc(gw) => gw
                .push_tokens(fabric::gateway::until_link_lost(), req_id, chunk)
                .await,
            #[cfg(feature = "standalone")]
            TokenSink::Direct {
                sessions,
                worker_id,
            } => Ok(sessions.feed_from(req_id, chunk, Some(*worker_id)).await),
        }
    }

    async fn push_batch(
        &self,
        req_id: ReqId,
        mut chunks: Vec<Tokens>,
    ) -> Result<Control, tarpc::client::RpcError> {
        if chunks.len() == 1 {
            return self.push_one(req_id, chunks.pop().unwrap()).await;
        }
        match self {
            TokenSink::Rpc(gw) => gw
                .push_tokens_batch(fabric::gateway::until_link_lost(), req_id, chunks)
                .await,
            #[cfg(feature = "standalone")]
            TokenSink::Direct {
                sessions,
                worker_id,
            } => Ok(sessions
                .feed_batch_from(req_id, chunks, Some(*worker_id))
                .await),
        }
    }

    async fn started(&self, req_id: ReqId) {
        match self {
            TokenSink::Rpc(gw) => {
                let _ = gw.started(fabric::gateway::until_link_lost(), req_id).await;
            }
            #[cfg(feature = "standalone")]
            TokenSink::Direct { sessions, .. } => {
                sessions.started(req_id);
            }
        }
    }
}

#[derive(Clone)]
struct WorkerControlServer {
    worker_id: WorkerId,
    gateway: TokenSink,
    sessions: Arc<SessionRegistry>,
}

#[derive(Default)]
struct SessionRegistry {
    sessions: Mutex<HashMap<SessionId, SessionHandle>>,
    active: Mutex<HashMap<ReqId, SessionId>>,
}

struct SessionHandle {
    turns: mpsc::Sender<Request>,
    cancels: Arc<Mutex<HashMap<ReqId, Arc<Notify>>>>,
    /// Which process each of its turns launched.
    routes: Arc<Mutex<TurnRoutes>>,
}

impl WorkerControl for WorkerControlServer {
    async fn dispatch(self, _: tarpc::context::Context, req: Request) -> Accepted {
        // Draining, it takes no new turn; the gateway tries the next worker.
        if super::control::draining() {
            return Accepted::Reject;
        }
        match self.admit(req).await {
            Ok(()) => Accepted::Ok {
                worker: self.worker_id,
            },
            Err(e) => {
                tracing::warn!(error = %e, "dispatch rejected (setup failed)");
                Accepted::Reject
            }
        }
    }

    async fn share_groups(self, _: tarpc::context::Context, grants: fabric::control::ShareGrants) {
        runtime::policy::grants::install(grants.version, grants.groups, grants.default);
    }

    async fn memory_budgets(
        self,
        _: tarpc::context::Context,
        directives: fabric::control::BudgetDirectives,
    ) {
        let to_scope = |s: fabric::control::BudgetScope| match s {
            fabric::control::BudgetScope::All => runtime::policy::budgets::BudgetScope::All,
            fabric::control::BudgetScope::Shard(id) => {
                runtime::policy::budgets::BudgetScope::Shard(id)
            }
            fabric::control::BudgetScope::Node(n) => runtime::policy::budgets::BudgetScope::Node(n),
        };
        let to_dir =
            |d: fabric::control::BudgetDirective| runtime::policy::budgets::BudgetDirective {
                device_bytes: d.device_bytes,
                yield_ratio: d.yield_ratio,
                lease_ms: d.lease_ms,
            };
        let rows = directives
            .rows
            .into_iter()
            .map(|(t, d)| {
                (
                    runtime::policy::budgets::BudgetTarget {
                        worker: t.worker,
                        scope: to_scope(t.scope),
                    },
                    to_dir(d),
                )
            })
            .collect();
        runtime::policy::budgets::install(directives.version, rows, directives.default.map(to_dir));
    }

    async fn plex_session(
        self,
        _: tarpc::context::Context,
        session: String,
        changes: Option<String>,
    ) {
        match changes {
            None => runtime::policy::session_closed(session),
            Some(text) => match serde_json::from_str::<client::Props>(&text) {
                Ok(changes) => runtime::policy::session_props(session, changes),
                Err(error) => {
                    tracing::warn!(%session, %error, "session props are not a JSON object")
                }
            },
        }
    }

    async fn replicate(
        self,
        _: tarpc::context::Context,
        keys: Vec<[u8; 32]>,
        from: String,
    ) -> Result<u32, String> {
        let pages = runtime::offload::prefill::replicate(keys, from.clone())
            .await
            .map_err(|e| format!("{e:#}"))?;
        tracing::info!(target: "pie::offload", pages, %from, "kept a run another worker holds");
        Ok(u32::try_from(pages).unwrap_or(u32::MAX))
    }

    async fn cancel(self, _: tarpc::context::Context, req_id: ReqId) {
        let session = self.sessions.active.lock().unwrap().get(&req_id).copied();
        if let Some(session) = session
            && let Some(notify) = self
                .sessions
                .sessions
                .lock()
                .unwrap()
                .get(&session)
                .and_then(|handle| handle.cancels.lock().unwrap().get(&req_id).cloned())
        {
            notify.notify_one();
            tracing::debug!(%req_id, %session, "reverse cancel signalled");
        }
    }

    async fn set_executors(
        self,
        _: tarpc::context::Context,
        req_id: ReqId,
        executors: Vec<WorkerId>,
    ) {
        let session = self.sessions.active.lock().unwrap().get(&req_id).copied();
        let Some(session) = session else {
            return;
        };
        let routes = match self.sessions.sessions.lock().unwrap().get(&session) {
            Some(handle) => handle.routes.clone(),
            None => return,
        };
        let pid = routes
            .lock()
            .unwrap()
            .by_pid
            .iter()
            .find(|(_, req)| **req == req_id)
            .and_then(|(pid, _)| pid.parse().ok());
        match pid {
            Some(pid) => runtime::offload::executors::name(
                pid,
                executors.iter().map(|w| w.0.to_string()).collect(),
            ),
            None => tracing::debug!(%req_id, "new helpers for a turn with no process yet"),
        }
    }

    async fn set_priority(self, _: tarpc::context::Context, req_id: ReqId, p: Priority) {
        tracing::debug!(%req_id, ?p, "set_priority: no runtime hook (no-op)");
    }

    async fn end_session(self, _: tarpc::context::Context, session: SessionId) {
        // Dropping the turn sender ends the session driver, which closes the
        // runtime session; that terminates the processes it launched (their
        // client is gone) and returns their KV seats.
        if self
            .sessions
            .sessions
            .lock()
            .unwrap()
            .remove(&session)
            .is_some()
        {
            tracing::debug!(%session, "session ended by gateway; tearing down");
        }
    }

    async fn drain(self, _: tarpc::context::Context) {
        tracing::info!("drain: no runtime hook (best-effort no-op)");
    }
}

impl WorkerControlServer {
    async fn admit(&self, req: Request) -> Result<()> {
        for blob in &req.blobs {
            let bytes = super::blob::fetch(blob).await?;
            tracing::debug!(
                hash = %blob.hash,
                bytes = bytes.len(),
                "blob fetched + verified (runtime-consume pending)"
            );
        }

        let turns = self
            .session_turns(req.session, &req.tenant, &req.user)
            .await?;
        turns
            .send(req)
            .await
            .map_err(|_| anyhow!("session driver gone"))?;
        Ok(())
    }

    async fn session_turns(
        &self,
        session: SessionId,
        tenant: &TenantId,
        user: &str,
    ) -> Result<mpsc::Sender<Request>> {
        let mut map = self.sessions.sessions.lock().unwrap();
        if let Some(handle) = map.get(&session)
            && !handle.turns.is_closed()
        {
            return Ok(handle.turns.clone());
        }
        let client_id = runtime::server::open_session_for(tenant.0.clone(), user.to_string())
            .map_err(|e| anyhow!("open session: {e}"))?;
        let (turns_tx, turns_rx) = mpsc::channel::<Request>(TURN_QUEUE_DEPTH);
        let cancels: Arc<Mutex<HashMap<ReqId, Arc<Notify>>>> = Arc::default();
        let routes: Arc<Mutex<TurnRoutes>> = Arc::default();
        tokio::spawn(session_driver(
            session,
            client_id,
            self.gateway.clone(),
            turns_rx,
            cancels.clone(),
            routes.clone(),
            Arc::downgrade(&self.sessions),
        ));
        map.insert(
            session,
            SessionHandle {
                turns: turns_tx.clone(),
                cancels,
                routes,
            },
        );
        Ok(turns_tx)
    }
}

enum TurnEnd {
    Done,
    Aborted,
    LinkGone,
}

#[derive(Default)]
struct TurnRoutes {
    by_corr: HashMap<u32, ReqId>,
    by_pid: HashMap<String, ReqId>,
    inboxes: HashMap<ReqId, mpsc::Sender<ServerMessage>>,
    awaiting_pid: HashSet<u32>,
}

const TURN_INBOX_DEPTH: usize = 256;

impl TurnRoutes {
    fn open(
        &mut self,
        req_id: ReqId,
        corr: Option<u32>,
        binding: &ProcBinding,
    ) -> mpsc::Receiver<ServerMessage> {
        let (tx, rx) = mpsc::channel(TURN_INBOX_DEPTH);
        self.inboxes.insert(req_id, tx);
        if let Some(corr) = corr {
            self.by_corr.insert(corr, req_id);
            if matches!(binding, ProcBinding::FromReply) {
                self.awaiting_pid.insert(corr);
            }
        }
        if let ProcBinding::Known(pid) = binding {
            self.by_pid.insert(pid.clone(), req_id);
        }
        rx
    }

    fn close(&mut self, req_id: ReqId) {
        self.inboxes.remove(&req_id);
        let stale: Vec<u32> = self
            .by_corr
            .iter()
            .filter(|(_, id)| **id == req_id)
            .map(|(corr, _)| *corr)
            .collect();
        for corr in stale {
            self.by_corr.remove(&corr);
            self.awaiting_pid.remove(&corr);
        }
        self.by_pid.retain(|_, id| *id != req_id);
    }

    fn target(&mut self, msg: &ServerMessage) -> Option<ReqId> {
        match msg {
            ServerMessage::Response {
                corr_id, result, ..
            } => {
                let req_id = self.by_corr.get(corr_id).copied()?;
                if self.awaiting_pid.remove(corr_id) {
                    self.by_pid.insert(result.clone(), req_id);
                }
                Some(req_id)
            }
            ServerMessage::ProcessEvent { process_id, .. }
            | ServerMessage::File { process_id, .. } => self.by_pid.get(process_id).copied(),
        }
    }
}

async fn session_driver(
    session: SessionId,
    client_id: ClientId,
    gateway: TokenSink,
    mut turns: mpsc::Receiver<Request>,
    cancels: Arc<Mutex<HashMap<ReqId, Arc<Notify>>>>,
    routes: Arc<Mutex<TurnRoutes>>,
    registry: Weak<SessionRegistry>,
) {
    let (link_gone_tx, mut link_gone) = mpsc::unbounded_channel::<()>();
    let router = tokio::spawn(message_router(client_id, routes.clone()));
    let mut running = tokio::task::JoinSet::new();

    loop {
        let req = tokio::select! {
            req = turns.recv() => match req {
                Some(req) => req,
                None => break,
            },
            _ = link_gone.recv() => {
                tracing::debug!(%session, "gateway link gone; ending session");
                break;
            }
        };
        let req_id = req.req_id;
        let corr = corr_id_of(&req.message);
        let binding = ProcBinding::of(&req.message);
        let inbox = routes.lock().unwrap().open(req_id, corr, &binding);

        let cancel = Arc::new(Notify::new());
        cancels.lock().unwrap().insert(req_id, cancel.clone());
        if let Some(reg) = registry.upgrade() {
            reg.active.lock().unwrap().insert(req_id, session);
        }

        let mut message = req.message;
        if let ClientMessage::LaunchProcess {
            cluster_props,
            executors,
            ..
        } = &mut message
        {
            *cluster_props = req.cluster_props;
            *executors = req.executors.iter().map(|w| w.0.to_string()).collect();
        }
        let fed = feed_turn(client_id, req_id, message);

        let gateway = gateway.clone();
        let routes = routes.clone();
        let cancels = cancels.clone();
        let registry = registry.clone();
        let link_gone_tx = link_gone_tx.clone();
        running.spawn(async move {
            let outcome = run_turn(
                client_id, &gateway, &cancel, req_id, fed, corr, binding, inbox,
            )
            .await;
            routes.lock().unwrap().close(req_id);
            cancels.lock().unwrap().remove(&req_id);
            if let Some(reg) = registry.upgrade() {
                reg.active.lock().unwrap().remove(&req_id);
            }
            if let TurnEnd::LinkGone = outcome {
                let _ = link_gone_tx.send(());
            }
        });

        while running.try_join_next().is_some() {}
    }

    router.abort();
    running.shutdown().await;
    runtime::server::close_session(client_id);
    if let Some(reg) = registry.upgrade() {
        reg.sessions.lock().unwrap().remove(&session);
    }
    tracing::debug!(%session, "session driver exited");
}

async fn message_router(client_id: ClientId, routes: Arc<Mutex<TurnRoutes>>) {
    loop {
        let msgs = match runtime::server::recv_messages(client_id, u64::MAX, 64).await {
            Ok(msgs) => msgs,
            Err(e) => {
                if runtime::server::session_closed(client_id) {
                    // The session closed under the router (a client that left).
                    tracing::debug!(error = %e, "runtime recv failed; router stopping");
                } else {
                    tracing::warn!(error = %e, "runtime recv failed; router stopping");
                }
                return;
            }
        };
        for msg in msgs {
            let inbox = {
                let mut routes = routes.lock().unwrap();
                match routes.target(&msg) {
                    Some(req_id) => routes.inboxes.get(&req_id).cloned(),
                    None => {
                        tracing::debug!(?msg, "runtime message matched no live turn");
                        None
                    }
                }
            };
            if let Some(inbox) = inbox {
                let _ = inbox.send(msg).await;
            }
        }
    }
}

enum Fed {
    Streaming,
    Silent,
}

fn feed_turn(client_id: ClientId, req_id: ReqId, message: ClientMessage) -> Fed {
    let non_final_chunk =
        matches!(upload_chunk_info(&message), Some((idx, total)) if idx + 1 < total);
    let expects_reply = corr_id_of(&message).is_some();
    if let Err(e) = runtime::server::send_client_message(client_id, message) {
        tracing::warn!(%req_id, error = %e, "feeding turn into runtime failed");
        return Fed::Silent;
    }
    if non_final_chunk || !expects_reply {
        Fed::Silent
    } else {
        Fed::Streaming
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "one turn's whole context: identity, transport, cancellation and \
              inbox are each owned by a different layer above"
)]
async fn run_turn(
    client_id: ClientId,
    gateway: &TokenSink,
    cancel: &Notify,
    req_id: ReqId,
    fed: Fed,
    corr: Option<u32>,
    binding: ProcBinding,
    mut inbox: mpsc::Receiver<ServerMessage>,
) -> TurnEnd {
    let proc_launch = binding.is_process();
    let mut process_id: Option<String> = match binding {
        ProcBinding::Known(pid) => Some(pid),
        _ => None,
    };

    if let Fed::Silent = fed {
        return push_eos(gateway, req_id).await;
    }

    // Once the turn names its process, the gateway hears when it starts
    // here (its execution admitted): the cluster's policies count its
    // waiting from that, not from its first output.
    let mut start: Option<tokio::sync::oneshot::Receiver<()>> = None;
    let mut armed = false;
    let arm = |process_id: &Option<String>| {
        process_id
            .as_deref()
            .and_then(|pid| pid.parse().ok())
            .map(runtime::policy::started)
    };
    if let Some(rx) = arm(&process_id) {
        start = Some(rx);
        armed = true;
    }

    let mut pending_next: Option<ServerMessage> = None;

    loop {
        let first = if let Some(msg) = pending_next.take() {
            // Check cancel before flushing a leftover message from a prior
            // budget-split batch so cancellation is never delayed by one batch.
            let cancelled = tokio::select! {
                biased;
                _ = cancel.notified() => true,
                () = std::future::ready(()) => false,
            };
            if cancelled {
                tracing::debug!(%req_id, "turn cancelled");
                match (&process_id, corr) {
                    (Some(pid), _) => {
                        let _ = runtime::server::send_client_message(client_id, terminate(pid));
                    }
                    (None, Some(corr)) => runtime::server::forget_frame(client_id, corr),
                    (None, None) => {}
                }
                return TurnEnd::Aborted;
            }
            msg
        } else {
            tokio::select! {
                fired = async { start.as_mut().expect("armed").await }, if start.is_some() => {
                    start = None;
                    if fired.is_ok() {
                        gateway.started(req_id).await;
                    }
                    continue;
                }
                _ = cancel.notified() => {
                    tracing::debug!(%req_id, "turn cancelled");
                    match (&process_id, corr) {
                        (Some(pid), _) => {
                            let _ = runtime::server::send_client_message(client_id, terminate(pid));
                        }
                        (None, Some(corr)) => runtime::server::forget_frame(client_id, corr),
                        (None, None) => {}
                    }
                    return TurnEnd::Aborted;
                }
                msg = inbox.recv() => {
                    let Some(first) = msg else {
                        return TurnEnd::Aborted;
                    };
                    first
                }
            }
        };

        // Drain additional already-queued messages bounded by both count (<= 32)
        // and total wire byte budget so one RPC can never exceed LINK_MAX_FRAME_BYTES.
        let budget = LINK_MAX_FRAME_BYTES - LINK_HEADROOM_BYTES;
        let (drained, overflow) = drain_batch(first, &mut inbox, 32, budget);
        pending_next = overflow;

        let mut batch = Vec::with_capacity(drained.len() + 1);
        let mut terminal = false;
        for msg in drained {
            let is_term = turn_terminal(&msg, corr, proc_launch, &mut process_id);
            if !armed && let Some(rx) = arm(&process_id) {
                start = Some(rx);
                armed = true;
            }
            batch.push(Tokens::Chunk(msg));
            if is_term {
                batch.push(Tokens::Eos);
                terminal = true;
                pending_next = None;
                break;
            }
        }
        match gateway.push_batch(req_id, batch).await {
            Ok(Control::Continue) => {}
            Ok(Control::Abort) => {
                tracing::debug!(%req_id, "gateway piggybacked abort");
                if !terminal && let Some(pid) = &process_id {
                    let _ = runtime::server::send_client_message(client_id, terminate(pid));
                }
                return TurnEnd::Aborted;
            }
            Err(e) => {
                tracing::warn!(%req_id, error = %e, "push_tokens transport error");
                return TurnEnd::LinkGone;
            }
        }
        if terminal {
            return TurnEnd::Done;
        }
    }
}

fn estimated_wire_bytes(msg: &ServerMessage) -> usize {
    const PER_MSG_OVERHEAD: usize = 128;
    match msg {
        ServerMessage::Response { result, .. } => PER_MSG_OVERHEAD + result.len(),
        ServerMessage::ProcessEvent {
            process_id,
            event,
            value,
        } => PER_MSG_OVERHEAD + process_id.len() + event.len() + value.len(),
        ServerMessage::File {
            process_id,
            file_hash,
            chunk_data,
            name,
            ..
        } => {
            PER_MSG_OVERHEAD
                + process_id.len()
                + file_hash.len()
                + chunk_data.len()
                + name.as_ref().map_or(0, String::len)
        }
    }
}

/// Drains `first` plus any already-queued messages from `inbox` into a batch
/// capped by both `max_count` and `max_bytes`. Any message whose addition would
/// exceed `max_bytes` is returned as `Some(overflow)` to lead the next batch.
fn drain_batch(
    first: ServerMessage,
    inbox: &mut mpsc::Receiver<ServerMessage>,
    max_count: usize,
    max_bytes: usize,
) -> (Vec<ServerMessage>, Option<ServerMessage>) {
    let first = within_link(first, max_bytes);
    let mut total_bytes = estimated_wire_bytes(&first);
    let mut batch = Vec::with_capacity(4);
    batch.push(first);
    let mut overflow = None;

    while batch.len() < max_count {
        let Ok(raw) = inbox.try_recv() else {
            break;
        };
        let msg = within_link(raw, max_bytes);
        let msg_bytes = estimated_wire_bytes(&msg);
        if total_bytes.saturating_add(msg_bytes) > max_bytes {
            overflow = Some(msg);
            break;
        }
        total_bytes += msg_bytes;
        batch.push(msg);
    }
    (batch, overflow)
}

async fn push_eos(gateway: &TokenSink, req_id: ReqId) -> TurnEnd {
    match gateway.push_one(req_id, Tokens::Eos).await {
        Ok(_) => TurnEnd::Done,
        Err(e) => {
            tracing::warn!(%req_id, error = %e, "push Eos transport error");
            TurnEnd::LinkGone
        }
    }
}

fn within_link(msg: ServerMessage, budget: usize) -> ServerMessage {
    match msg {
        ServerMessage::ProcessEvent {
            process_id,
            event,
            value,
        } if value.len() > budget => ServerMessage::ProcessEvent {
            value: format!(
                "`{event}` of {} bytes exceeds the {budget}-byte message limit; send large results with session.send-file",
                value.len()
            ),
            process_id,
            event: "error".to_string(),
        },
        ServerMessage::Response {
            corr_id, result, ..
        } if result.len() > budget => ServerMessage::Response {
            corr_id,
            ok: false,
            result: format!(
                "response of {} bytes exceeds the {budget}-byte message limit",
                result.len()
            ),
        },
        other => other,
    }
}

fn turn_terminal(
    msg: &ServerMessage,
    corr: Option<u32>,
    proc_launch: bool,
    process_id: &mut Option<String>,
) -> bool {
    match msg {
        ServerMessage::Response {
            corr_id,
            ok,
            result,
            ..
        } if Some(*corr_id) == corr => {
            // A refusal started nothing that could end this turn later.
            if proc_launch && *ok {
                if process_id.is_none() {
                    *process_id = Some(result.clone());
                }
                false
            } else {
                true
            }
        }
        ServerMessage::ProcessEvent {
            process_id: pid,
            event,
            ..
        } => process_id.as_deref() == Some(pid.as_str()) && (event == "return" || event == "error"),
        _ => false,
    }
}

fn terminate(process_id: &str) -> ClientMessage {
    ClientMessage::TerminateProcess {
        corr_id: 0,
        process_id: process_id.to_string(),
    }
}

fn corr_id_of(m: &ClientMessage) -> Option<u32> {
    use ClientMessage::*;
    match m {
        AuthIdentify { corr_id, .. }
        | AuthProve { corr_id, .. }
        | CheckProgram { corr_id, .. }
        | Query { corr_id, .. }
        | AddProgram { corr_id, .. }
        | LaunchProcess { corr_id, .. }
        | Handles { corr_id, .. }
        | ReadHandle { corr_id, .. }
        | AttachProcess { corr_id, .. }
        | TerminateProcess { corr_id, .. }
        | ListProcesses { corr_id }
        | Ping { corr_id }
        | ReloadWeights { corr_id, .. } => Some(*corr_id),
        SignalProcess { .. } | TransferFile { .. } => None,
    }
}

enum ProcBinding {
    None,
    FromReply,
    Known(String),
}

impl ProcBinding {
    fn of(m: &ClientMessage) -> Self {
        match m {
            // A detached launch sends nothing after its answer, so its turn
            // ends there.
            ClientMessage::LaunchProcess {
                capture_outputs: false,
                ..
            } => Self::None,
            ClientMessage::LaunchProcess { .. } | ClientMessage::ReadHandle { .. } => {
                Self::FromReply
            }
            ClientMessage::AttachProcess { process_id, .. } => Self::Known(process_id.clone()),
            _ => Self::None,
        }
    }

    fn is_process(&self) -> bool {
        !matches!(self, Self::None)
    }
}

fn upload_chunk_info(m: &ClientMessage) -> Option<(usize, usize)> {
    match m {
        ClientMessage::AddProgram {
            chunk_index,
            total_chunks,
            ..
        } => Some((*chunk_index, *total_chunks)),
        _ => None,
    }
}

#[cfg(test)]
mod handle_turn_tests {
    use super::*;

    #[test]
    fn an_oversized_message_becomes_an_error_for_its_owner() {
        let event = |value: String| ServerMessage::ProcessEvent {
            process_id: "p".to_string(),
            event: "return".to_string(),
            value,
        };
        let ServerMessage::ProcessEvent { event: kind, .. } =
            within_link(event("x".repeat(16)), 16)
        else {
            unreachable!()
        };
        assert_eq!(kind, "return");
        let failed = within_link(event("x".repeat(17)), 16);
        assert!(turn_terminal(
            &failed,
            None,
            true,
            &mut Some("p".to_string())
        ));
        let ServerMessage::ProcessEvent {
            event: kind, value, ..
        } = failed
        else {
            unreachable!()
        };
        assert_eq!(kind, "error");
        assert!(value.contains("17 bytes"), "{value}");
        let response = ServerMessage::Response {
            corr_id: 1,
            ok: true,
            result: "y".repeat(17),
        };
        let ServerMessage::Response { ok, .. } = within_link(response, 16) else {
            unreachable!()
        };
        assert!(!ok);
    }

    fn reply(ok: bool) -> ServerMessage {
        ServerMessage::Response {
            corr_id: 3,
            ok,
            result: "why, or an id".to_string(),
        }
    }

    #[test]
    fn a_detached_launch_ends_its_turn_at_its_answer() {
        let launch = |capture_outputs| ClientMessage::LaunchProcess {
            corr_id: 3,
            inferlet: "probe".to_string(),
            input: String::new(),
            capture_outputs,
            props: Default::default(),
            session: None,
            files: Default::default(),
            handles: Default::default(),
            returns: Default::default(),
            cluster_props: Default::default(),
            executors: Vec::new(),
        };
        assert!(ProcBinding::of(&launch(true)).is_process());
        let detached = ProcBinding::of(&launch(false));
        assert!(!detached.is_process());
        let mut process = None;
        assert!(turn_terminal(
            &reply(true),
            Some(3),
            detached.is_process(),
            &mut process
        ));
    }

    #[test]
    fn a_refused_launch_or_read_ends_its_turn() {
        let mut process = None;
        assert!(turn_terminal(&reply(false), Some(3), true, &mut process));
        assert_eq!(process, None, "a refusal names no process");
        assert!(!turn_terminal(&reply(true), Some(3), true, &mut process));
        assert_eq!(process.as_deref(), Some("why, or an id"));
    }

    #[test]
    fn drain_batch_caps_total_wire_bytes_and_preserves_overflow() {
        let (tx, mut rx) = mpsc::channel(16);
        let mk = |n: usize| ServerMessage::ProcessEvent {
            process_id: "p".to_string(),
            event: "message".to_string(),
            value: "a".repeat(n),
        };
        // Each 600-byte payload has estimated_wire_bytes = 128 + 1 + 7 + 600 = 736 bytes.
        // Under a 1600-byte budget, at most 2 fit (1472 <= 1600), and the 3rd overflows
        // cleanly without being lost.
        tx.try_send(mk(600)).unwrap();
        tx.try_send(mk(600)).unwrap();
        tx.try_send(mk(600)).unwrap();
        let first = rx.try_recv().unwrap();
        let (batch1, overflow1) = drain_batch(first, &mut rx, 32, 1600);
        assert_eq!(batch1.len(), 2);
        let bytes1: usize = batch1.iter().map(estimated_wire_bytes).sum();
        assert!(bytes1 <= 1600, "batch exceeded wire byte budget: {bytes1}");
        let overflow1 = overflow1.expect("3rd message must overflow to next batch");
        let (batch2, overflow2) = drain_batch(overflow1, &mut rx, 32, 1600);
        assert_eq!(batch2.len(), 1);
        assert!(overflow2.is_none());
    }
}
