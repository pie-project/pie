//! `pie serve`'s single-node shape: the controller, the gateway and this
//! worker in one process.

use std::net::{Ipv4Addr, SocketAddr};

use anyhow::{Context, Result};
use fabric::control::{
    Ack, DirectoryView, GatewayInfo, Neighbors, RoutingTable, StateReport, WorkerInfo, WorkerStatus,
};
use ids::{GatewayId, MemberId, WorkerId};
use tokio::sync::watch;

use crate::ControlLink;
use crate::boot::Summary;

#[derive(Clone)]
struct EmbeddedControl(controller::Handle);

impl ControlLink for EmbeddedControl {
    async fn register_worker(&self, info: WorkerInfo) -> Result<WorkerId> {
        Ok(self.0.register_worker(info).await)
    }

    async fn heartbeat(&self, id: MemberId) -> Result<Ack> {
        Ok(self.0.heartbeat(id).await)
    }

    async fn report_worker(&self, id: WorkerId, status: WorkerStatus) -> Result<()> {
        self.0.report_worker(id, status).await;
        Ok(())
    }

    fn neighbors_watch(&self, id: WorkerId) -> watch::Receiver<Neighbors> {
        self.0.worker_watch(id)
    }

    async fn report_state(&self, id: WorkerId, report: StateReport) -> Result<()> {
        self.0.report_state(id, report);
        Ok(())
    }

    async fn locate(
        &self,
        asker: WorkerId,
        keys: Vec<[u8; 32]>,
    ) -> Result<Vec<(WorkerId, String, u32)>> {
        Ok(self.0.locate(asker, &keys))
    }

    async fn link(&self, worker: WorkerId) -> Result<Option<String>> {
        Ok(self.0.link(worker))
    }
}

impl gateway::GatewayControl for EmbeddedControl {
    async fn register_gateway(&self, info: GatewayInfo) -> Result<GatewayId> {
        Ok(self.0.register_gateway(info).await)
    }

    async fn heartbeat(&self, id: MemberId) -> Result<Ack> {
        Ok(self.0.heartbeat(id).await)
    }

    fn routing_watch(&self) -> watch::Receiver<RoutingTable> {
        self.0.gateway_watch()
    }

    async fn cluster_events(
        &self,
        gateway: GatewayId,
        events: Vec<fabric::control::ProcessEvent>,
    ) -> Result<()> {
        self.0.cluster_events(gateway, events);
        Ok(())
    }

    fn decisions_watch(
        &self,
        gateway: GatewayId,
    ) -> watch::Receiver<fabric::control::GatewayDecisions> {
        self.0.decisions_watch(gateway)
    }

    fn directory_watch(&self) -> watch::Receiver<DirectoryView> {
        self.0.directory_watch()
    }

    async fn report_state(&self, worker: WorkerId, report: StateReport) -> Result<()> {
        self.0.report_state(worker, report);
        Ok(())
    }

    async fn forget_state(&self, worker: WorkerId) -> Result<()> {
        self.0.forget_state(worker);
        Ok(())
    }

    async fn deregister_worker(&self, worker: WorkerId) -> Result<()> {
        self.0.deregister_worker(worker).await;
        Ok(())
    }
}

/// Swaps both planes' policies of a `pie serve` process.
#[derive(Clone)]
pub struct PolicyReload {
    controller: controller::Handle,
}

impl PolicyReload {
    /// For those `config` names: the in-proc controller's cluster policies
    /// (`[cluster] cluster_policies`) and the worker's `[runtime]
    /// worker_policy`.
    pub async fn reload(&self, config: &crate::Config) -> Result<()> {
        self.controller
            .reload_policies(&config.cluster.policies())
            .await?;
        crate::reload_policy(config).await
    }
}

pub struct StandaloneHandle {
    pub listen_addr: SocketAddr,
    pub worker_addr: SocketAddr,
    controller: controller::Handle,
    worker: crate::WorkerHandle,
    gateway: gateway::GatewayHandle,
    gateway_sessions: gateway::session::Sessions,
}

impl StandaloneHandle {
    /// What swaps this server's policies (a SIGHUP's reload).
    #[must_use]
    pub fn policy_reload(&self) -> PolicyReload {
        PolicyReload {
            controller: self.controller.clone(),
        }
    }

    pub fn summary(&self) -> &Summary {
        self.worker.summary()
    }

    pub async fn drain(&self, within: std::time::Duration) {
        self.worker.drain(within).await;
    }

    /// Graceful fault-path shutdown when a fatal shard fault trips:
    ///
    /// 1. Mark gateway sessions as draining so no new turns or worker-loss
    ///    continuations are admitted.
    /// 2. Immediately drop the worker's control-plane / gateway links without
    ///    joining the runtime's scheduler lanes (which may be wedged inside a
    ///    GPU driver call). The gateway sees worker loss at once and pushes
    ///    structured SSE / HTTP errors to every in-flight client.
    /// 3. Wait up to `grace` for in-flight gateway sessions to finish flushing
    ///    their error responses, then gracefully shut down the HTTP listener
    ///    so clients see a clean EOF instead of a TCP reset.
    /// 4. Attempt normal runtime shutdown (bounded by the process-level
    ///    `DRAIN_GRACE` hard-exit watchdog if a lane remains wedged).
    pub async fn shutdown_on_fault(mut self, grace: std::time::Duration) {
        self.gateway_sessions.begin_drain();
        self.worker.disconnect_control_plane().await;
        self.gateway_sessions.drain(grace).await;
        self.gateway
            .shutdown_within(std::time::Duration::from_millis(500))
            .await;
        self.worker.shutdown().await;
    }

    pub async fn shutdown(self) {
        self.gateway
            .shutdown_within(std::time::Duration::from_secs(2))
            .await;
        self.worker.shutdown().await;
    }
}

/// `pie serve` in one process: the controller, the gateway with its HTTP
/// routes, and a worker linked to it.
pub async fn run_standalone(
    controller: controller::Config,
    mut gateway: gateway::Config,
    worker: crate::Config,
    home: &std::path::Path,
) -> Result<StandaloneHandle> {
    let _ = rustls::crypto::ring::default_provider().install_default();

    let handle = controller::embed(controller);
    let control = EmbeddedControl(handle.clone());

    gateway.worker_listen = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));

    gateway.listen = worker.server.listen;
    let gw = gateway::bind(gateway, control.clone())
        .await
        .context("bind in-proc gateway")?;
    let listen_addr = gw.listen_addr;
    let worker_addr = gw.worker_addr;
    let gateway_sessions = gw.state.sessions.clone();

    let ((gw_srv, gw_wc), (wk_srv, wk_gw)) = fabric::gateway::inproc_gateway_link();
    let _inproc_gw_task = gw.attach_inproc(gw_srv, gw_wc);

    let worker = crate::serve::run_with_inproc(
        worker,
        home,
        control,
        format!("tcp://{worker_addr}"),
        (wk_srv, wk_gw),
        Some(gateway_sessions.clone()),
        Some(format!("ws://{listen_addr}")),
    )
    .await
    .context("boot embedded worker")?;

    let gateway = gw.into_handle();

    Ok(StandaloneHandle {
        listen_addr,
        worker_addr,
        controller: handle,
        worker,
        gateway,
        gateway_sessions,
    })
}

/// The three role configs one combined file yields: the worker reads the
/// whole file; the controller and gateway take their defaults.
/// `path` is the file `combined` was read from, named by a refusal.
pub fn derive_standalone(
    combined: &str,
    path: Option<&std::path::Path>,
) -> Result<(controller::Config, gateway::Config, crate::Config)> {
    let worker = crate::Config::parse_file(combined, path).context("parsing config")?;
    let mut controller = controller::Config::parse("").context("controller defaults")?;
    controller.cluster_policies = worker.cluster.policies();
    let gateway = gateway::Config::parse("").context("gateway defaults")?;
    Ok((controller, gateway, worker))
}

/// Whether this process can compile Neural Engine programs: a Metal build
/// on a Mac whose ANE compiler answers. `false` everywhere else.
#[must_use]
pub fn neural_engine_here() -> bool {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        backend_metal::kernels_metal::ane::available().is_ok()
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        false
    }
}

/// Compiles the Neural Engine programs serving `artifact` from the home
/// `home` would compile on this Mac, into that home's engine cache, so its
/// first boot finds them: the trace and contract a load of it serves by,
/// with the config's defaults, and the profiles under the home. Runs
/// nothing on the GPU. How many programs that load runs; 0 where it gives
/// the Neural Engine nothing, or off a Metal build on a Mac.
pub fn prepare_neural_engine(artifact: &std::path::Path, home: &std::path::Path) -> Result<usize> {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        use runtime::engine::load::{Overrides, Platform, contract_for, packaged};
        let (_, _, trace) = packaged(artifact, &Overrides::default(), Platform::Metal)?;
        let contract = contract_for(&trace, artifact).map_err(anyhow::Error::msg)?;
        backend_metal::prepare_neural_engine(
            &trace,
            &contract,
            artifact,
            Some(&home.join("profiles")),
            Some(&crate::disk::engine_cache_dir(home)),
        )
        .map_err(anyhow::Error::msg)
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        let _ = (artifact, home);
        Ok(0)
    }
}
