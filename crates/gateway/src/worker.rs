use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{Context, Result};
use fabric::control::WorkerStatus;
use fabric::gateway::{
    Accepted, Control, GatewayInbound, GatewayInboundServerChannel, LINK_MAX_FRAME_BYTES, Request,
    Tokens, WorkerControlClient, accept_gateway_link, dispatch_codec,
};
use futures::StreamExt;
use ids::{ReqId, WorkerId};
use tarpc::serde_transport::tcp;
use tarpc::server::{BaseChannel, Channel};
use tokio::net::ToSocketAddrs;
use tokio::sync::watch;

use crate::session::Sessions;

/// A client request's inline limit; a larger input goes as a blob
/// reference.
pub const MAX_CLIENT_FRAME_BYTES: usize = 7 * 1024 * 1024;

/// What the client socket reads: past the request limit, so an oversized
/// request is refused by name rather than cut off by the socket.
pub const MAX_CLIENT_FRAME_RECV_BYTES: usize = MAX_CLIENT_FRAME_BYTES + 768 * 1024;

// A request the socket reads fits, with its envelope, in one link frame.
const _: () = assert!(MAX_CLIENT_FRAME_RECV_BYTES + 1024 * 1024 <= LINK_MAX_FRAME_BYTES);

#[derive(Debug)]
pub enum DispatchErr {
    NotConnected,
    Transport(String),
}

impl std::fmt::Display for DispatchErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DispatchErr::NotConnected => f.write_str("worker not connected"),
            DispatchErr::Transport(e) => write!(f, "worker dispatch transport error: {e}"),
        }
    }
}

impl std::error::Error for DispatchErr {}

#[derive(Clone)]
pub struct WorkerRegistry {
    inner: Arc<RegistryInner>,
}

struct RegistryInner {
    clients: RwLock<HashMap<WorkerId, WorkerControlClient>>,
    connected_tx: watch::Sender<Arc<HashSet<WorkerId>>>,
    /// Where reports from the workers that link only here (pools) go: the
    /// controller's directory. None: no controller, and they go nowhere.
    sink: Option<Arc<dyn crate::controller::DirectorySink>>,
    directory: watch::Receiver<fabric::control::DirectoryView>,
    routing: watch::Receiver<fabric::control::RoutingTable>,
    /// The workers whose reports came through this gateway.
    relayed: std::sync::Mutex<HashSet<WorkerId>>,
}

impl WorkerRegistry {
    /// A registry that reads an empty directory and passes no report on.
    pub fn new() -> Self {
        Self::with_directory(
            None,
            watch::channel(Default::default()).1,
            watch::channel(fabric::control::RoutingTable {
                epoch: 0,
                workers: Vec::new(),
                author: None,
            })
            .1,
        )
    }

    /// A registry that reads the controller's directory from `directory`
    /// and passes the reports of workers that link only here to `sink`.
    pub(crate) fn with_directory(
        sink: Option<Arc<dyn crate::controller::DirectorySink>>,
        directory: watch::Receiver<fabric::control::DirectoryView>,
        routing: watch::Receiver<fabric::control::RoutingTable>,
    ) -> Self {
        let (connected_tx, _rx) = watch::channel(Arc::new(HashSet::new()));
        Self {
            inner: Arc::new(RegistryInner {
                clients: RwLock::new(HashMap::new()),
                connected_tx,
                sink,
                directory,
                routing,
                relayed: Default::default(),
            }),
        }
    }

    /// Which worker holds which sealed page, as the controller last said.
    pub fn directory(&self) -> crate::directory::Directory {
        self.inner.directory.borrow().clone().into()
    }

    pub fn connected_watch(&self) -> watch::Receiver<Arc<HashSet<WorkerId>>> {
        self.inner.connected_tx.subscribe()
    }

    pub fn client(&self, id: WorkerId) -> Option<WorkerControlClient> {
        self.inner.clients.read().unwrap().get(&id).cloned()
    }

    pub fn clients(&self) -> Vec<WorkerControlClient> {
        self.inner
            .clients
            .read()
            .unwrap()
            .values()
            .cloned()
            .collect()
    }

    fn dispatch_impl(
        &self,
        id: WorkerId,
        req: Request,
    ) -> impl std::future::Future<Output = Result<Accepted, DispatchErr>> + Send {
        let client = self.client(id);
        async move {
            let client = client.ok_or(DispatchErr::NotConnected)?;
            client
                .dispatch(tarpc::context::current(), req)
                .await
                .map_err(|e| DispatchErr::Transport(e.to_string()))
        }
    }

    fn insert(&self, id: WorkerId, client: WorkerControlClient) {
        let mut clients = self.inner.clients.write().unwrap();
        clients.insert(id, client);
        Self::publish(&self.inner.connected_tx, &clients);
    }

    fn remove(&self, id: WorkerId) {
        // A worker that reports to the controller itself is the controller's
        // to forget; one whose reports came through here goes with its link.
        if self.inner.relayed.lock().unwrap().remove(&id)
            && let Some(sink) = self.inner.sink.clone()
        {
            tokio::spawn(async move {
                if let Err(error) = sink.forget_state(id).await {
                    tracing::warn!(worker = %id, error = %format!("{error:#}"), "the controller did not hear a pool go");
                }
            });
        }
        // If the disconnected worker belongs to a coupled `--ep` group, notify
        // the controller immediately so the entire `EpGroup` is withdrawn
        // atomically without waiting for heartbeat timeout.
        let is_ep_member = self
            .inner
            .routing
            .borrow()
            .workers
            .iter()
            .any(|w| w.id == id && w.ep_group.is_some());
        if is_ep_member && let Some(sink) = self.inner.sink.clone() {
            tokio::spawn(async move {
                if let Err(error) = sink.deregister_worker(id).await {
                    tracing::warn!(worker = %id, error = %format!("{error:#}"), "failed to deregister dropped EP rank on controller");
                }
            });
        }
        let mut clients = self.inner.clients.write().unwrap();
        clients.remove(&id);
        Self::publish(&self.inner.connected_tx, &clients);
    }

    fn publish(
        tx: &watch::Sender<Arc<HashSet<WorkerId>>>,
        clients: &HashMap<WorkerId, WorkerControlClient>,
    ) {
        tx.send_replace(Arc::new(clients.keys().copied().collect()));
    }
}

impl Default for WorkerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl crate::route::WorkerDispatch for WorkerRegistry {
    type Err = DispatchErr;

    fn dispatch(
        &self,
        id: WorkerId,
        req: Request,
    ) -> impl std::future::Future<Output = Result<Accepted, Self::Err>> + Send {
        self.dispatch_impl(id, req)
    }
}

pub struct WorkerServer {
    pub bound: SocketAddr,
    pub task: tokio::task::JoinHandle<()>,
}

pub async fn serve(
    bind: impl ToSocketAddrs,
    sessions: Sessions,
    registry: WorkerRegistry,
) -> Result<WorkerServer> {
    let mut incoming = tcp::listen(bind, dispatch_codec)
        .await
        .context("bind worker-facing listener")?;
    incoming.config_mut().max_frame_length(LINK_MAX_FRAME_BYTES);
    let bound = incoming.local_addr();

    let task = tokio::spawn(async move {
        while let Some(conn) = incoming.next().await {
            let transport = match conn {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(error = %e, "worker accept error");
                    continue;
                }
            };
            let _ = transport.get_ref().set_nodelay(true);
            let (server_half, wc_client) = accept_gateway_link(transport);
            let sessions = sessions.clone();
            let registry = registry.clone();
            tokio::spawn(async move {
                let conn_state = Arc::new(ConnState {
                    client: wc_client,
                    worker_id: Mutex::new(None),
                });
                let server = InboundServer {
                    sessions,
                    registry: registry.clone(),
                    conn: conn_state.clone(),
                };
                BaseChannel::with_defaults(server_half)
                    .execute(server.serve())
                    .for_each_concurrent(None, |req| async move {
                        tokio::spawn(req);
                    })
                    .await;
                if let Some(id) = *conn_state.worker_id.lock().unwrap() {
                    registry.remove(id);
                    tracing::info!(worker = %id, "worker link closed; evicted from registry");
                }
            });
        }
    });

    Ok(WorkerServer { bound, task })
}

/// Attaches an in-process worker link to this gateway's sessions and worker
/// registry using the exact same `InboundServer` + `BaseChannel` lifecycle as
/// TCP dial-in links.
pub fn attach_inproc(
    sessions: Sessions,
    registry: WorkerRegistry,
    server_half: GatewayInboundServerChannel,
    wc_client: WorkerControlClient,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let conn_state = Arc::new(ConnState {
            client: wc_client,
            worker_id: Mutex::new(None),
        });
        let server = InboundServer {
            sessions,
            registry: registry.clone(),
            conn: conn_state.clone(),
        };
        BaseChannel::with_defaults(server_half)
            .execute(server.serve())
            .for_each_concurrent(None, |req| async move {
                tokio::spawn(req);
            })
            .await;
        if let Some(id) = *conn_state.worker_id.lock().unwrap() {
            registry.remove(id);
            tracing::info!(worker = %id, "in-proc worker link closed; evicted from registry");
        }
    })
}

struct ConnState {
    client: WorkerControlClient,
    worker_id: Mutex<Option<WorkerId>>,
}

#[derive(Clone)]
struct InboundServer {
    sessions: Sessions,
    registry: WorkerRegistry,
    conn: Arc<ConnState>,
}

impl GatewayInbound for InboundServer {
    async fn register(self, _: tarpc::context::Context, worker_id: WorkerId) {
        *self.conn.worker_id.lock().unwrap() = Some(worker_id);
        self.registry.insert(worker_id, self.conn.client.clone());
        tracing::info!(worker = %worker_id, "worker dialed in + registered");
    }

    async fn push_tokens(
        self,
        _: tarpc::context::Context,
        req_id: ReqId,
        chunk: Tokens,
    ) -> Control {
        let from = *self.conn.worker_id.lock().unwrap();
        self.sessions.feed_from(req_id, chunk, from).await
    }

    async fn push_tokens_batch(
        self,
        _: tarpc::context::Context,
        req_id: ReqId,
        chunks: Vec<Tokens>,
    ) -> Control {
        let from = *self.conn.worker_id.lock().unwrap();
        self.sessions.feed_batch_from(req_id, chunks, from).await
    }

    async fn report(self, _: tarpc::context::Context, worker_id: WorkerId, status: WorkerStatus) {
        tracing::trace!(
            worker = %worker_id,
            kv = status.kv_pressure_bucket,
            inflight = status.inflight,
            "worker load report (freshness)"
        );
    }

    async fn redirect(self, _: tarpc::context::Context, req_id: ReqId) {
        self.sessions.redirect(req_id);
    }

    async fn started(self, _: tarpc::context::Context, req_id: ReqId) {
        self.sessions.started(req_id);
    }

    async fn state(
        self,
        _: tarpc::context::Context,
        worker_id: WorkerId,
        report: fabric::gateway::StateReport,
    ) {
        // Only a worker that links to no controller (a pool) reports here.
        self.registry
            .inner
            .relayed
            .lock()
            .unwrap()
            .insert(worker_id);
        let Some(sink) = self.registry.inner.sink.clone() else {
            return;
        };
        if let Err(error) = sink.report_state(worker_id, report).await {
            tracing::debug!(worker = %worker_id, error = %format!("{error:#}"), "a pool's report not passed on");
        }
    }
}
