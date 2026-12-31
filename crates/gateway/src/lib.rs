pub mod admission;
pub mod blob;
pub mod controller;
pub mod directory;
pub mod ingress;
pub mod policy;
pub mod route;
pub mod session;
pub mod worker;

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::Router;
use fabric::control::GatewayInfo;
use fabric::gateway::Request;
use ids::{ReqId, SessionId, WorkerId};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::{Notify, watch};

use crate::admission::AdmissionDecision;
use crate::blob::GatewayOriginStore;
use crate::policy::By;
use crate::route::RoutingHandle;
use crate::session::{AdmitReject, DispatchFail, Facts, Sessions, TurnRouter};
use crate::worker::WorkerRegistry;
use fabric::control::Outcome;

pub use crate::controller::GatewayControl;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default = "default_listen")]
    pub listen: SocketAddr,
    #[serde(default = "default_worker_listen")]
    pub worker_listen: SocketAddr,
    #[serde(default = "default_controller")]
    pub controller: String,
    /// The address workers reach this gateway at, where a listener binds
    /// every interface: its blob origin and worker-facing address name it.
    /// Unset, it is this host's address on the route to the controller.
    #[serde(default)]
    pub advertise: Option<IpAddr>,
    /// The most bytes of a request's body; a larger one is a 413.
    #[serde(default = "default_max_upload")]
    pub max_upload: usize,
    #[serde(skip)]
    pub beat: Beat,
}

/// How a WebSocket's client is known to be there: pinged this often, and let
/// go of once no frame of its, a pong or another, came for so long.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Beat {
    pub every: Duration,
    pub within: Duration,
}

impl Default for Beat {
    fn default() -> Self {
        Self {
            every: Duration::from_secs(20),
            within: Duration::from_secs(60),
        }
    }
}

fn default_listen() -> SocketAddr {
    SocketAddr::from(([0, 0, 0, 0], 8080))
}
fn default_worker_listen() -> SocketAddr {
    SocketAddr::from(([0, 0, 0, 0], 8081))
}
fn default_max_upload() -> usize {
    256 << 20
}
fn default_controller() -> String {
    "127.0.0.1:7000".to_string()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: default_listen(),
            worker_listen: default_worker_listen(),
            controller: default_controller(),
            advertise: None,
            max_upload: default_max_upload(),
            beat: Beat::default(),
        }
    }
}

impl Config {
    pub fn parse(s: &str) -> Result<Config> {
        toml::from_str(s).context("parse gateway config (TOML)")
    }
}

#[derive(Clone)]
pub struct GatewayState {
    pub sessions: Sessions,
    pub workers: WorkerRegistry,
    pub router: Arc<policy::Cluster>,
    /// The bodies of this replica's in-flight requests too large to send
    /// inline.
    pub blobs: Arc<GatewayOriginStore>,
    /// The most bytes of a request's body.
    pub max_upload: usize,
    pub beat: Beat,
    /// The routing table, for what model a request is for.
    pub routing: RoutingHandle,
}

struct RouteBackend {
    routing: RoutingHandle,
    workers: WorkerRegistry,
    located: Mutex<Located>,
    router: Arc<policy::Cluster>,
}

impl RouteBackend {
    /// The cluster policies, for a launch while any run.
    fn router_for(&self, req: &Request) -> Option<&policy::Cluster> {
        Some(self.router.as_ref()).filter(|router| req.message.starts_work() && router.active())
    }
}

/// Where launched processes run, so a later turn about one goes there, not
/// where its session would.
#[derive(Default)]
struct Located {
    workers: HashMap<String, WorkerId>,
    launches: HashMap<ReqId, String>,
}

fn addressed(req: &Request) -> Option<&str> {
    use client::ClientMessage::*;
    match &req.message {
        AttachProcess { process_id, .. }
        | TerminateProcess { process_id, .. }
        | SignalProcess { process_id, .. }
        | TransferFile { process_id, .. } => Some(process_id),
        _ => None,
    }
}

#[async_trait::async_trait]
impl TurnRouter for RouteBackend {
    async fn admit(&self, req: &Request, facts: Facts) -> std::result::Result<(), AdmitReject> {
        if let Some(router) = self.router_for(req) {
            return router.admit(req, facts, &self.routing).await;
        }
        match self.routing.admit(req) {
            AdmissionDecision::Admit => Ok(()),
            AdmissionDecision::Reject(reason) => Err(AdmitReject::Full(reason.to_string())),
        }
    }

    async fn dispatch(
        &self,
        req: &Request,
        pinned: Option<WorkerId>,
    ) -> std::result::Result<WorkerId, DispatchFail> {
        let router = self.router_for(req);
        let placed: Request;
        let is_launch = req.message.starts_work();
        let (req, preferred) = match router {
            Some(router) => {
                let (workers, cluster_props, mut executors) = router.placement(req);
                if is_launch && executors.is_empty() {
                    executors = self
                        .routing
                        .select_prefill_executors(req.want_model.as_deref());
                }
                placed = Request {
                    cluster_props,
                    executors,
                    ..req.clone()
                };
                (&placed, workers.map(Placed::List))
            }
            None => {
                let located = &self.located.lock().unwrap().workers;
                let preferred = addressed(req).and_then(|process| located.get(process).copied());
                if is_launch && req.executors.is_empty() {
                    let executors = self
                        .routing
                        .select_prefill_executors(req.want_model.as_deref());
                    if executors.is_empty() {
                        (req, preferred.map(Placed::Located))
                    } else {
                        placed = Request {
                            executors,
                            ..req.clone()
                        };
                        (&placed, preferred.map(Placed::Located))
                    }
                } else {
                    (req, preferred.map(Placed::Located))
                }
            }
        };
        let worker = match preferred {
            // A placement's list: the first of it that takes the process.
            Some(Placed::List(list)) => {
                if let Some(tied) = pinned.filter(|worker| !list.contains(worker)) {
                    return Err(DispatchFail::Excluded(tied));
                }
                let mut taken = None;
                for worker in list {
                    if pinned.is_some_and(|p| p != worker) {
                        continue;
                    }
                    if let Ok(target) = self
                        .routing
                        .dispatch_with_retry(&self.workers, req, None, Some(worker))
                        .await
                    {
                        taken = Some(target.worker_id);
                        break;
                    }
                }
                taken.ok_or(DispatchFail::NoWorker)?
            }
            Some(Placed::Located(at)) => {
                self.routing
                    .dispatch_with_retry(&self.workers, req, Some(at), pinned)
                    .await
                    .map_err(|_| DispatchFail::NoWorker)?
                    .worker_id
            }
            None => {
                self.routing
                    .dispatch_with_retry(&self.workers, req, None, pinned)
                    .await
                    .map_err(|_| DispatchFail::NoWorker)?
                    .worker_id
            }
        };
        if let Some(router) = router {
            router.dispatched(req, worker);
        }
        Ok(worker)
    }

    async fn feed(
        &self,
        worker: WorkerId,
        req: ReqId,
        part: client::BodyPart,
    ) -> std::result::Result<(), String> {
        let gone = || "the worker serving this request went away".to_string();
        let client = self.workers.client(worker).ok_or_else(gone)?;
        client
            .feed(fabric::gateway::until_link_lost(), req, part)
            .await
            .map_err(|_| gone())?
    }

    async fn cancel(&self, worker: WorkerId, req: ReqId) {
        if let Some(client) = self.workers.client(worker) {
            let _ = client.cancel(tarpc::context::current(), req).await;
        }
    }

    async fn end_session(&self, session: SessionId) {
        // A sticky session may have reached more than one worker over its
        // life; the one that never held it ignores the call.
        for client in self.workers.clients() {
            let _ = client.end_session(tarpc::context::current(), session).await;
        }
    }

    fn connected(&self) -> watch::Receiver<Arc<HashSet<WorkerId>>> {
        self.workers.connected_watch()
    }

    fn eligible(&self) -> Vec<WorkerId> {
        self.routing.select_worker()
    }

    fn launched(&self, req: ReqId, process: &str, worker: WorkerId) {
        let mut located = self.located.lock().unwrap();
        located.workers.insert(process.to_string(), worker);
        located.launches.insert(req, process.to_string());
    }

    fn moved(&self, req: &Request, worker: Option<WorkerId>, why: &str) {
        if let Some(router) = self.router_for(req) {
            router.moved(req, worker, why);
        }
    }

    fn started(&self, req: &Request) {
        if let Some(router) = self.router_for(req) {
            router.started(req);
        }
    }

    fn ended(&self, req: &Request, outcome: Outcome, _by: By) {
        {
            let mut located = self.located.lock().unwrap();
            if let Some(process) = located.launches.remove(&req.req_id) {
                located.workers.remove(&process);
            }
        }
        if let Some(router) = self.router_for(req) {
            router.exited(req, outcome);
        }
    }
}

struct AbortOnDrop(Vec<tokio::task::AbortHandle>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        for handle in &self.0 {
            handle.abort();
        }
    }
}

pub struct Gateway {
    pub listen_addr: SocketAddr,
    pub worker_addr: SocketAddr,
    pub state: GatewayState,
    listener: Accepted,
    app: Router,
    worker_task: tokio::task::JoinHandle<()>,
    aux: AbortOnDrop,
}

/// Client connections, accepted on a thread of their own: on a worker busy
/// with a crowd's first requests the next accept waits, and the kernel resets
/// what comes past its queue (128 on macOS). Dropped, it stops listening.
struct Accepted {
    streams: tokio::sync::mpsc::UnboundedReceiver<(std::net::TcpStream, SocketAddr)>,
    at: SocketAddr,
}

impl Accepted {
    fn of(listener: TcpListener) -> std::io::Result<Self> {
        let at = listener.local_addr()?;
        let listener = listener.into_std()?;
        let own = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (send, streams) = tokio::sync::mpsc::unbounded_channel();
        let accept = async move {
            let mut listener = TcpListener::from_std(listener)?;
            loop {
                let (tcp, from) = tokio::select! {
                    () = send.closed() => return Ok(()),
                    // (axum's own: it waits out a want of open files)
                    got = axum::serve::Listener::accept(&mut listener) => got,
                };
                if let Err(error) = tcp.set_nodelay(true) {
                    tracing::warn!(%error, "TCP_NODELAY refused on a client connection");
                }
                match tcp.into_std() {
                    Ok(tcp) => drop(send.send((tcp, from))),
                    Err(error) => tracing::warn!(%error, "a client connection was lost"),
                }
            }
        };
        std::thread::Builder::new()
            .name("gateway-accept".into())
            .spawn(move || {
                let ended: std::io::Result<()> = own.block_on(accept);
                if let Err(error) = ended {
                    tracing::error!(%error, "the gateway accepts no more clients");
                }
            })?;
        Ok(Self { streams, at })
    }
}

impl axum::serve::Listener for Accepted {
    type Io = tokio::net::TcpStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            let Some((tcp, from)) = self.streams.recv().await else {
                return std::future::pending().await;
            };
            match tokio::net::TcpStream::from_std(tcp) {
                Ok(tcp) => return (tcp, from),
                Err(error) => tracing::warn!(%error, "a client connection was lost"),
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<SocketAddr> {
        Ok(self.at)
    }
}

impl Gateway {
    #[must_use]
    pub const fn listen_addr(&self) -> SocketAddr {
        self.listen_addr
    }

    #[must_use]
    pub const fn worker_addr(&self) -> SocketAddr {
        self.worker_addr
    }

    pub async fn serve(self) -> Result<()> {
        let _aux = self.aux;
        let _worker_task = self.worker_task;
        axum::serve(self.listener, self.app)
            .await
            .context("gateway client-facing serve")?;
        Ok(())
    }

    pub fn into_handle(self) -> GatewayHandle {
        let shutdown = Arc::new(Notify::new());
        let listen_addr = self.listen_addr;
        let worker_addr = self.worker_addr;
        let worker_task = self.worker_task;
        let aux = self.aux;
        let listener = self.listener;
        let app = self.app;
        let serve_shutdown = shutdown.clone();
        let serve_task = tokio::spawn(async move {
            let graceful = async move { serve_shutdown.notified().await };
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(graceful)
                .await
            {
                tracing::error!(error = %e, "gateway client-facing serve ended");
            }
        });
        GatewayHandle {
            listen_addr,
            worker_addr,
            shutdown,
            serve_task,
            worker_task,
            aux,
        }
    }
}

pub struct GatewayHandle {
    pub listen_addr: SocketAddr,
    pub worker_addr: SocketAddr,
    shutdown: Arc<Notify>,
    serve_task: tokio::task::JoinHandle<()>,
    worker_task: tokio::task::JoinHandle<()>,
    aux: AbortOnDrop,
}

/// How long a shutting-down gateway lets open client streams run on.
pub const SHUTDOWN_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

impl GatewayHandle {
    #[must_use]
    pub const fn listen_addr(&self) -> SocketAddr {
        self.listen_addr
    }

    #[must_use]
    pub const fn worker_addr(&self) -> SocketAddr {
        self.worker_addr
    }

    /// Stops taking connections and lets open streams finish, for up to
    /// [`SHUTDOWN_GRACE`]: a stream that does not end in that time is cut.
    pub async fn shutdown(self) {
        self.shutdown_within(SHUTDOWN_GRACE).await;
    }

    /// Stops taking connections and lets open streams flush and close for up
    /// to `grace` before aborting remaining tasks.
    pub async fn shutdown_within(mut self, grace: std::time::Duration) {
        self.shutdown.notify_one();
        if tokio::time::timeout(grace, &mut self.serve_task)
            .await
            .is_err()
        {
            tracing::warn!("client streams still open after the shutdown grace; cutting them");
            self.serve_task.abort();
        }
        drop(self.aux);
        self.worker_task.abort();
        let _ = self.worker_task.await;
    }
}

/// This host's address on the route to `controller`, of `unspecified`'s
/// family: where a cluster's other hosts reach it. Loopback where the
/// controller is no address of that family, or no route reaches it.
fn toward(controller: &str, unspecified: IpAddr) -> IpAddr {
    use std::net::ToSocketAddrs;
    let loopback = match unspecified {
        IpAddr::V4(_) => IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        IpAddr::V6(_) => IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
    };
    let Some(target) = controller
        .to_socket_addrs()
        .ok()
        .and_then(|mut addrs| addrs.find(|addr| addr.is_ipv4() == unspecified.is_ipv4()))
    else {
        return loopback;
    };
    std::net::UdpSocket::bind(SocketAddr::new(unspecified, 0))
        .and_then(|socket| {
            socket.connect(target)?;
            socket.local_addr()
        })
        .map(|local| local.ip())
        .ok()
        .filter(|ip| !ip.is_unspecified())
        .unwrap_or(loopback)
}

pub async fn bind<C: GatewayControl>(config: Config, control: C) -> Result<Gateway> {
    let routing_rx = control.routing_watch();

    let sink: Arc<dyn controller::DirectorySink> = Arc::new(control.clone());
    let workers =
        WorkerRegistry::with_directory(Some(sink), control.directory_watch(), routing_rx.clone());
    let routing = RoutingHandle::new(routing_rx, workers.connected_watch());
    // This gateway's id, once registered: the cluster policies name its
    // processes by it.
    let (me, me_rx) = watch::channel(None);
    let (router, mut cancelled, mut moves) = policy::Cluster::start(
        control.clone(),
        me_rx,
        workers.connected_watch(),
        workers.clone(),
    );
    let sessions = Sessions::new(Arc::new(RouteBackend {
        routing: routing.clone(),
        workers: workers.clone(),
        located: Mutex::default(),
        router: router.clone(),
    }));
    let mut aux = AbortOnDrop(Vec::new());
    let cancelling = sessions.clone();
    aux.0.push(
        tokio::spawn(async move {
            while let Some(req) = cancelled.recv().await {
                cancelling.terminate(req).await;
            }
        })
        .abort_handle(),
    );
    let moving = sessions.clone();
    aux.0.push(
        tokio::spawn(async move {
            while let Some((req, target)) = moves.recv().await {
                let moving = moving.clone();
                tokio::spawn(async move {
                    if !moving.migrate(req, target).await {
                        tracing::debug!(%req, %target, "a turn did not move: it ended, has sent output, or is already there");
                    }
                });
            }
        })
        .abort_handle(),
    );
    let listener = TcpListener::bind(config.listen)
        .await
        .with_context(|| format!("bind client-facing listener on {}", config.listen))?;
    let listen_addr = listener
        .local_addr()
        .context("client listener local_addr")?;
    let reach = |bound: SocketAddr| {
        if bound.ip().is_unspecified() {
            let ip = config
                .advertise
                .unwrap_or_else(|| toward(&config.controller, bound.ip()));
            SocketAddr::new(ip, bound.port())
        } else {
            bound
        }
    };
    let origin_addr = reach(listen_addr);
    let blobs = GatewayOriginStore::new(format!("http://{origin_addr}"));
    let state = GatewayState {
        sessions: sessions.clone(),
        workers: workers.clone(),
        router,
        blobs: blobs.clone(),
        max_upload: config.max_upload,
        beat: config.beat,
        routing,
    };

    let worker_server = worker::serve(config.worker_listen, sessions, workers)
        .await
        .context("start worker-facing data-plane server")?;
    aux.0.push(worker_server.task.abort_handle());
    let worker_addr = reach(worker_server.bound);
    tracing::info!(%worker_addr, "gateway worker-facing listener up (workers dial in)");

    let info = GatewayInfo {
        addr: worker_addr.to_string(),
        prior: None,
    };
    let gateway_id = control
        .register_gateway(info.clone())
        .await
        .context("register gateway with controller")?;
    tracing::info!(%gateway_id, %worker_addr, "gateway registered with controller");
    aux.0.push(
        tokio::spawn(controller::heartbeat_loop(control, gateway_id, info, me)).abort_handle(),
    );

    let app = Router::new()
        .merge(ingress::router(state.clone()))
        .merge(blob::router(blobs));
    tracing::info!(%listen_addr, "pie-gateway client-facing edge up");

    Ok(Gateway {
        listen_addr,
        worker_addr,
        state,
        listener: Accepted::of(listener).context("accept clients")?,
        app,
        worker_task: worker_server.task,
        aux,
    })
}

pub async fn run(config: Config) -> Result<GatewayHandle> {
    let control = fabric::control::ControllerLink::dial_with_retry(
        &config.controller,
        fabric::control::STARTUP_DIAL_TIMEOUT,
    )
    .await?;
    run_with(config, control).await
}

pub async fn run_with<C: GatewayControl>(config: Config, control: C) -> Result<GatewayHandle> {
    Ok(bind(config, control).await?.into_handle())
}

/// Where a launch is to go: a placement's list, best first, or the worker
/// that holds what it addresses.
enum Placed {
    List(Vec<WorkerId>),
    Located(WorkerId),
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crowd past the kernel's queue is taken in while the one worker is
    /// busy, and the port closes with the gateway's listener.
    #[test]
    fn a_crowd_is_accepted_while_the_workers_are_busy() {
        let workers = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let mut accepted = workers
            .block_on(async { Accepted::of(TcpListener::bind("127.0.0.1:0").await.unwrap()) })
            .unwrap();
        let at = accepted.at;
        let (free, busy) = std::sync::mpsc::channel::<()>();
        workers.spawn(async move { busy.recv() });
        let crowd: Vec<_> = (0..400)
            .map(|_| std::net::TcpStream::connect(at).expect("accepted"))
            .collect();
        free.send(()).unwrap();
        workers.block_on(async {
            for _ in &crowd {
                axum::serve::Listener::accept(&mut accepted).await;
            }
        });
        drop(accepted);
        while std::net::TcpStream::connect(at).is_ok() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
