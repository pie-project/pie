mod banner;
use banner::StartupBanner;

use anyhow::{Context, Result, bail};
use fabric::control::{Role, WorkerInfo};
use ids::WorkerId;
use std::path::Path;

use crate::boot::{Embedded, Engine, Summary};
use crate::config;
use crate::link::client;
use crate::link::control::{self, ControlLink};
use crate::link::{gateway, peer};
use fabric::topology;
use transport::agent as kv;

pub use fabric::topology::{Coordinator, TopologyMode, connect};

enum EdgeServer {
    Standalone(client::ClientServerHandle),
    GatewayLinks(Vec<String>),
}

impl EdgeServer {
    fn url(&self) -> String {
        match self {
            EdgeServer::Standalone(h) => h.bound.clone(),
            EdgeServer::GatewayLinks(addrs) => {
                if addrs.is_empty() {
                    "gateway://<none>".to_string()
                } else {
                    format!("gateway://{}", addrs.join(","))
                }
            }
        }
    }

    fn abort(&self) {
        match self {
            EdgeServer::Standalone(h) => h.task.abort(),
            EdgeServer::GatewayLinks(_) => {}
        }
    }
}

pub struct RuntimeHandle {
    /// Closed before the runtime: the kv it lets peers read is the runtime's.
    kv_agent: Option<kv::KvAgent>,
    runtime: Option<runtime::bootstrap::BootstrapHandle>,
    edge_server: EdgeServer,
    control_tasks: Vec<tokio::task::JoinHandle<()>>,
    control_plane: ClusterControl,
    pub url: String,
    pub summary: Summary,
}

enum ClusterControl {
    None,
    Distributed {
        _client: fabric::control::ControllerLink,
        worker_id: WorkerId,
    },
    Embedded {
        worker_id: WorkerId,
    },
}

impl ClusterControl {
    fn worker_id(&self) -> Option<WorkerId> {
        match self {
            ClusterControl::None => None,
            ClusterControl::Distributed { worker_id, .. }
            | ClusterControl::Embedded { worker_id } => Some(*worker_id),
        }
    }
}

impl RuntimeHandle {
    /// Disconnects the worker from its control plane and gateway links
    /// immediately without joining the runtime's scheduler lanes.
    ///
    /// Used on fatal shard faults so the gateway learns of worker loss at once
    /// and flushes structured client error frames even if a lane thread is
    /// wedged inside a GPU driver call.
    pub async fn disconnect_control_plane(&mut self) {
        crate::link::control::set_draining();
        self.edge_server.abort();
        let tasks = std::mem::take(&mut self.control_tasks);
        for task in &tasks {
            task.abort();
        }
        for task in tasks {
            let _ = task.await;
        }
        if let Some(worker_id) = self.control_plane.worker_id() {
            tracing::info!(worker = ?worker_id, "leaving control plane");
        }
        self.control_plane = ClusterControl::None;
        drop(self.kv_agent.take());
    }

    pub async fn shutdown(mut self) {
        self.disconnect_control_plane().await;
        if let Some(runtime) = self.runtime.take()
            && let Err(err) = runtime.shutdown().await
        {
            tracing::error!(?err, "runtime shutdown failed");
        }
    }
}

pub struct WorkerHandle {
    inner: RuntimeHandle,
}

impl WorkerHandle {
    pub fn url(&self) -> &str {
        &self.inner.url
    }

    /// What booted.
    pub fn summary(&self) -> &Summary {
        &self.inner.summary
    }

    /// Takes no new turns, and waits up to `within` for what runs here to
    /// end or be moved elsewhere by the cluster policy.
    pub async fn drain(&self, within: std::time::Duration) {
        crate::link::control::set_draining();
        let deadline = std::time::Instant::now() + within;
        tracing::info!("draining: no new turns; waiting for running ones");
        while !runtime::inferlet::process::list().is_empty() {
            if std::time::Instant::now() >= deadline {
                tracing::warn!(
                    left = runtime::inferlet::process::list().len(),
                    "drained as far as the deadline allows"
                );
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
        tracing::info!("drained");
    }

    /// Immediately drops gateway/control-plane links without joining runtime
    /// lanes so gateways can push structured errors to clients past a wedged lane.
    pub async fn disconnect_control_plane(&mut self) {
        self.inner.disconnect_control_plane().await;
    }

    pub async fn shutdown(self) {
        self.inner.shutdown().await;
    }
}

/// Boots the worker `cfg` describes, keeping its files under `home`.
pub async fn run(cfg: config::Config, home: &Path) -> Result<WorkerHandle> {
    let mode = match (&cfg.cluster.controller, cfg.cluster.role) {
        (Some(controller), Some(role)) => {
            TopologyMode::distributed(role, controller.clone(), cfg.cluster.gateways.clone())?
        }
        (Some(_), None) => bail!("[cluster] role is required when controller is set"),
        (None, _) => TopologyMode::SingleNode,
    };
    let control_addr = cfg.server.listen.to_string();
    let coordinator = topology::connect(&mode, control_addr)?;
    // A prefill worker runs a runtime like any other: it takes no client
    // turns (the gateway routes to decode workers) and computes peers'
    // passes over the peer link.
    let engine = start_runtime(cfg, home, coordinator).await?;
    Ok(WorkerHandle { inner: engine })
}

pub async fn run_with<C: ControlLink>(
    cfg: config::Config,
    home: &Path,
    control: C,
    gateways: Vec<String>,
    client_edge: Option<String>,
) -> Result<WorkerHandle> {
    let engine = start_runtime_embedded(cfg, home, control, gateways, None, client_edge).await?;
    Ok(WorkerHandle { inner: engine })
}

/// In-process gateway link channels (plus optional direct session feeder in
/// `standalone` mode to bypass per-token `tarpc` RPC overhead).
pub struct InprocGateway {
    pub addr: String,
    pub server_half: fabric::gateway::WorkerControlServerChannel,
    pub gw_client: fabric::gateway::GatewayInboundClient,
    #[cfg(feature = "standalone")]
    pub direct_sessions: Option<::gateway::session::Sessions>,
}

pub async fn run_with_inproc<C: ControlLink>(
    cfg: config::Config,
    home: &Path,
    control: C,
    gateway_addr: String,
    inproc: (
        fabric::gateway::WorkerControlServerChannel,
        fabric::gateway::GatewayInboundClient,
    ),
    #[cfg(feature = "standalone")] direct_sessions: Option<::gateway::session::Sessions>,
    client_edge: Option<String>,
) -> Result<WorkerHandle> {
    let (server_half, gw_client) = inproc;
    let engine = start_runtime_embedded(
        cfg,
        home,
        control,
        vec![gateway_addr.clone()],
        Some(InprocGateway {
            addr: gateway_addr,
            server_half,
            gw_client,
            #[cfg(feature = "standalone")]
            direct_sessions,
        }),
        client_edge,
    )
    .await?;
    Ok(WorkerHandle { inner: engine })
}

pub async fn start_runtime(
    user_cfg: config::Config,
    home: &Path,
    coordinator: Coordinator,
) -> Result<RuntimeHandle> {
    let (model, booted, kv_agent) = boot_decode(&user_cfg, home).await?;
    let (edge_server, control_tasks, control_plane, url) =
        assemble_control_and_edge(coordinator, &user_cfg, model).await?;
    log_serving(&user_cfg, &url);
    Ok(RuntimeHandle {
        url,
        edge_server,
        control_tasks,
        control_plane,
        kv_agent,
        runtime: Some(booted.runtime),
        summary: booted.summary,
    })
}

pub async fn start_runtime_embedded<C: ControlLink>(
    user_cfg: config::Config,
    home: &Path,
    control: C,
    gateways: Vec<String>,
    inproc_gateway: Option<InprocGateway>,
    client_edge: Option<String>,
) -> Result<RuntimeHandle> {
    let (model, booted, kv_agent) = boot_decode(&user_cfg, home).await?;
    let addr = user_cfg.server.listen.to_string();
    let (edge_server, control_tasks, worker_id) = assemble_distributed(
        control,
        &gateways,
        inproc_gateway,
        Role::Decode,
        model,
        engine_of(&user_cfg),
        addr,
        user_cfg.cluster.ep_group,
    )
    .await?;
    let url = client_edge.unwrap_or_else(|| edge_server.url());
    log_serving(&user_cfg, &url);
    Ok(RuntimeHandle {
        url,
        edge_server,
        control_tasks,
        control_plane: ClusterControl::Embedded { worker_id },
        kv_agent,
        runtime: Some(booted.runtime),
        summary: booted.summary,
    })
}

/// Boots a worker on its configured engine, with offload set up: its model,
/// the runtime, and the kv agent peers read it through, which must close
/// before the runtime does.
async fn boot_decode(
    user_cfg: &config::Config,
    home: &Path,
) -> Result<(String, Embedded, Option<kv::KvAgent>)> {
    let mut loaded = Embedded::load(
        user_cfg,
        home,
        Engine::Configured,
        crate::translate::builtins(),
    )?;
    let model = std::mem::take(&mut loaded.model);
    let kv_handle = loaded.kv_handle.take();
    let booted = loaded.start().await?;
    runtime::offload::configure(user_cfg.offload.prefill_min_suffix_tokens);
    runtime::offload::set_pool_addr(user_cfg.offload.pool.clone());
    if let Some(handle) = kv_handle {
        runtime::offload::set_home_kv_handle(handle);
    }
    let kv_agent = start_peers(user_cfg).await?;
    Ok((model, booted, kv_agent))
}

/// Serves other workers' passes. The workers this one's passes go to are
/// the cluster's to name (`placement/helpers`).
async fn start_peers(user_cfg: &config::Config) -> Result<Option<kv::KvAgent>> {
    let engine = engine_of(user_cfg);
    // Its kv agent first: the hello says whether peers can read it in place.
    let kv_agent = if let Some(handle) = runtime::offload::home_kv_handle() {
        let name = match &user_cfg.offload.listen {
            Some(listen) => peer::bulk_addr(listen)?,
            None => format!("pie-worker-{}", std::process::id()),
        };
        // SAFETY: `handle` is what `boot_decode` stored: the first engine
        // group's own export of its paged kv arenas, which the engine backs
        // whole at load and frees only when the runtime drops. Peers touch
        // only pages the offload protocol hands them. The agent drops first:
        // here if the rest of this boot fails, else in `RuntimeHandle`, which
        // closes it before it shuts the runtime down.
        #[allow(unsafe_code)]
        Some(unsafe { kv::open(&name, handle) }?)
    } else {
        None
    };
    let hello = peer::hello(WorkerId(0), &engine);
    peer::set_hello(hello.clone());
    if let Some(listen) = &user_cfg.offload.listen {
        peer::serve(listen, hello.clone()).await?;
        peer::set_listen(peer::bulk_addr(listen)?);
        peer::set_link(listen.clone());
    }
    peer::clients();
    Ok(kv_agent)
}

/// The verbose banner goes to stderr; the ready line is the CLI's to print,
/// so a process embedding the server (the Node addon, the Python wheel)
/// keeps its stdout.
fn log_serving(cfg: &config::Config, url: &str) {
    if cfg.server.verbose {
        eprintln!("{}", StartupBanner::from_config(cfg).render(url));
    }
}

async fn assemble_control_and_edge(
    coordinator: Coordinator,
    user_cfg: &config::Config,
    model: String,
) -> Result<(
    EdgeServer,
    Vec<tokio::task::JoinHandle<()>>,
    ClusterControl,
    String,
)> {
    match coordinator.mode {
        TopologyMode::Distributed {
            role,
            controller,
            gateways,
        } => {
            let client = fabric::control::ControllerLink::dial(&controller)
                .await
                .with_context(|| format!("dialing controller at {controller}"))?;
            let (edge, control_tasks, worker_id) = assemble_distributed(
                client.clone(),
                &gateways,
                None,
                role,
                model,
                engine_of(user_cfg),
                coordinator.control_addr.clone(),
                user_cfg.cluster.ep_group,
            )
            .await?;
            let url = edge.url();
            Ok((
                edge,
                control_tasks,
                ClusterControl::Distributed {
                    _client: client,
                    worker_id,
                },
                url,
            ))
        }
        TopologyMode::SingleNode => {
            let _ = model;
            let listen = user_cfg.server.listen.to_string();
            let edge = EdgeServer::Standalone(
                client::spawn(&listen)
                    .await
                    .context("starting standalone client server")?,
            );
            let url = edge.url();
            Ok((edge, Vec::new(), ClusterControl::None, url))
        }
    }
}

/// The engine kind a worker registers its shape with, as its config spells it.
fn engine_of(cfg: &config::Config) -> String {
    cfg.engine.kind.as_str().to_string()
}

#[allow(clippy::too_many_arguments)]
async fn assemble_distributed<C: ControlLink>(
    control: C,
    gateways: &[String],
    inproc_gateway: Option<InprocGateway>,
    role: Role,
    model: String,
    engine: String,
    addr: String,
    ep_group: Option<fabric::control::EpGroupMember>,
) -> Result<(EdgeServer, Vec<tokio::task::JoinHandle<()>>, WorkerId)> {
    let info = WorkerInfo {
        role,
        model,
        engine,
        addr,
        prior: None,
        ep_group,
        node: None,
    };
    let worker_id = ControlLink::register_worker(&control, info.clone())
        .await
        .context("registering worker with controller")?;

    let mut manager = gateway::GatewayLinkManager::new(worker_id, gateways.to_vec());
    if let Some(inproc) = inproc_gateway {
        #[cfg(feature = "standalone")]
        let link = gateway::connect_inproc_gateway(
            inproc.server_half,
            inproc.gw_client,
            worker_id,
            inproc.direct_sessions,
        )
        .await
        .context("connecting to in-proc gateway")?;
        #[cfg(not(feature = "standalone"))]
        let link = gateway::connect_inproc_gateway(inproc.server_half, inproc.gw_client, worker_id)
            .await
            .context("connecting to in-proc gateway")?;
        manager.insert_inproc(&inproc.addr, link);
    }
    manager
        .dial_pinned()
        .await
        .context("dialing pinned gateways")?;
    let dialed = manager.addrs();
    let control_tasks = control::spawn_control_tasks(control, worker_id, info, manager);

    Ok((EdgeServer::GatewayLinks(dialed), control_tasks, worker_id))
}
