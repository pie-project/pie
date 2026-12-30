mod actor;
pub mod cluster;
pub mod directory;
mod service;
mod state;
mod topology;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use fabric::control::{
    Ack, DirectoryView, GatewayDecisions, GatewayInfo, Key, Neighbors, PoolInfo, PoolOrders,
    ProcessEvent, RoutingTable, StateReport, WorkerInfo, WorkerStatus,
};
use ids::{GatewayId, MemberId, PoolId, WorkerId};

use actor::{Actor, ActorConfig, Command};
use topology::{Topology, empty_routing, project};

/// How long a long-poll watch hangs before answering with what it holds:
/// well inside the callers' transport deadline (300 s), so an idle watch
/// answers rather than times out.
const T_HANG: Duration = Duration::from_secs(20);
/// How often a changed directory is published to the gateways: reports
/// within it go out as one view.
const DIRECTORY_EVERY: Duration = Duration::from_millis(200);

/// The controller's actor queue: commands from every worker and gateway
/// link wait here.
const COMMAND_BUFFER: usize = 256;

#[derive(Debug, Clone)]
pub struct Config {
    /// Where the Control endpoint listens: `host:port`, `tcp://host:port`
    /// or `unix:/path`.
    pub listen: String,
    pub heartbeat_timeout: Duration,
    pub tick_interval: Duration,
    /// The cluster policies: each a stock policy's file
    /// (`share/pie/policies/<name>.wasm`) or a path, no two granted the same
    /// write. Default: `default-cluster.wasm`.
    /// None: every gateway goes by the columns' own defaults.
    pub cluster_policies: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:7000".to_string(),
            heartbeat_timeout: Duration::from_secs(8),
            tick_interval: Duration::from_secs(2),
            cluster_policies: vec![daemon::paths::DEFAULT_CLUSTER_POLICY.to_string()],
        }
    }
}

/// The controller's file: `listen`, `heartbeat_timeout` and `tick_interval`
/// (written with their unit, `"8s"`), and `cluster_policies`.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct ConfigToml {
    listen: String,
    heartbeat_timeout: units::Duration,
    tick_interval: units::Duration,
    cluster_policies: Vec<String>,
}

impl Default for ConfigToml {
    fn default() -> Self {
        let d = Config::default();
        Self {
            listen: d.listen,
            heartbeat_timeout: units::Duration::from_secs(d.heartbeat_timeout.as_secs()),
            tick_interval: units::Duration::from_secs(d.tick_interval.as_secs()),
            cluster_policies: d.cluster_policies,
        }
    }
}

impl From<ConfigToml> for Config {
    fn from(t: ConfigToml) -> Self {
        Self {
            listen: t.listen,
            heartbeat_timeout: t.heartbeat_timeout.into(),
            tick_interval: t.tick_interval.into(),
            cluster_policies: t.cluster_policies,
        }
    }
}

impl Config {
    pub fn parse(s: &str) -> Result<Config> {
        let raw: ConfigToml = toml::from_str(s).context("parse controller config (TOML)")?;
        let config = Config::from(raw);
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            !self.listen.trim().is_empty(),
            "controller config: `listen` must not be empty"
        );
        ensure!(
            !self.heartbeat_timeout.is_zero(),
            "controller config: `heartbeat_timeout` must be > 0"
        );
        ensure!(
            !self.tick_interval.is_zero(),
            "controller config: `tick_interval` must be > 0"
        );
        Ok(())
    }
}

#[derive(Clone)]
pub struct ControllerHandle {
    cmd: mpsc::Sender<Command>,
    worker_rx: watch::Receiver<Topology>,
    gateway_rx: watch::Receiver<RoutingTable>,
    directory: directory::Directory,
    /// Set by a report that changed something, cleared as the view goes out.
    directory_dirty: Arc<std::sync::atomic::AtomicBool>,
    directory_rx: watch::Receiver<DirectoryView>,
    /// The cluster policies, when any run.
    cluster: Arc<Mutex<Option<Arc<cluster::Host>>>>,
    /// What gateways and pools are told while no cluster policy runs. Held
    /// here, as a watch whose sender is gone ends every wait on it at once.
    undecided: watch::Sender<GatewayDecisions>,
    no_orders: watch::Sender<PoolOrders>,
    listen_addr: Option<String>,
    shutdown: CancellationToken,
    tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

pub type Handle = ControllerHandle;

impl ControllerHandle {
    #[must_use]
    pub fn listen_addr(&self) -> Option<&str> {
        self.listen_addr.as_deref()
    }
    pub async fn register_worker(&self, info: WorkerInfo) -> WorkerId {
        let (reply, rx) = oneshot::channel();
        let _ = self.cmd.send(Command::RegisterWorker { info, reply }).await;
        rx.await.expect("controller actor stopped")
    }

    pub async fn register_gateway(&self, info: GatewayInfo) -> GatewayId {
        let (reply, rx) = oneshot::channel();
        let _ = self
            .cmd
            .send(Command::RegisterGateway {
                addr: info.addr,
                prior: info.prior,
                reply,
            })
            .await;
        rx.await.expect("controller actor stopped")
    }

    pub async fn register_pool(&self, info: PoolInfo) -> PoolId {
        let (reply, rx) = oneshot::channel();
        let _ = self.cmd.send(Command::RegisterPool { info, reply }).await;
        rx.await.expect("controller actor stopped")
    }

    pub async fn deregister_worker(&self, id: WorkerId) {
        let _ = self.cmd.send(Command::DeregisterWorker { id }).await;
    }

    pub async fn deregister_pool(&self, id: PoolId) {
        let _ = self.cmd.send(Command::DeregisterPool { id }).await;
    }

    pub async fn heartbeat(&self, id: MemberId) -> Ack {
        let (reply, rx) = oneshot::channel();
        let _ = self.cmd.send(Command::Heartbeat { node: id, reply }).await;
        rx.await.expect("controller actor stopped")
    }

    pub async fn report_worker(&self, id: WorkerId, status: WorkerStatus) {
        let _ = self.cmd.send(Command::ReportWorker { id, status }).await;
    }

    pub fn worker_watch(&self, id: WorkerId) -> watch::Receiver<Neighbors> {
        let mut topo_rx = self.worker_rx.clone();
        let initial = project(&topo_rx.borrow(), id);
        let (tx, rx) = watch::channel(initial);
        tokio::spawn(async move {
            while topo_rx.changed().await.is_ok() {
                let view = project(&topo_rx.borrow(), id);
                if tx.send(view).is_err() {
                    break;
                }
            }
        });
        rx
    }

    pub fn gateway_watch(&self) -> watch::Receiver<RoutingTable> {
        self.gateway_rx.clone()
    }

    /// What `worker` holds, gained and lost since its last report.
    pub fn report_state(&self, worker: WorkerId, report: StateReport) {
        tracing::debug!(
            %worker,
            added = report.added.len(),
            runs_added = report.runs_added.len(),
            pool = report.pool,
            "a worker's state report"
        );
        let quiet = !report.full
            && report.added.is_empty()
            && report.removed.is_empty()
            && report.runs_added.is_empty()
            && report.runs_removed.is_empty()
            && report.published.is_none()
            && report.page_tokens.is_none()
            && report.off_device.is_none()
            && report.link.is_none();
        self.directory.report_state(worker, report);
        if !quiet {
            self.directory_changed();
        }
    }

    /// `worker` holds nothing any more.
    pub fn forget_state(&self, worker: WorkerId) {
        self.directory.forget(worker);
        self.directory_changed();
    }

    fn directory_changed(&self) {
        self.directory_dirty
            .store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn locate(&self, asker: WorkerId, keys: &[Key]) -> Vec<(WorkerId, String, u32)> {
        self.directory.holders(asker, keys)
    }

    pub fn link(&self, worker: WorkerId) -> Option<String> {
        self.directory.link(worker)
    }

    pub fn directory_watch(&self) -> watch::Receiver<DirectoryView> {
        self.directory_rx.clone()
    }

    /// What happened to `gateway`'s processes, for the cluster policies.
    pub fn cluster_events(&self, gateway: GatewayId, events: Vec<ProcessEvent>) {
        if let Some(host) = self.cluster.lock().unwrap().as_ref() {
            host.events(gateway, events);
        }
    }

    /// The cluster policies' decisions about `gateway`'s processes, as they
    /// change; with none running, every launch goes by its gateway's
    /// default.
    pub fn decisions_watch(&self, gateway: GatewayId) -> watch::Receiver<GatewayDecisions> {
        match self.cluster.lock().unwrap().as_ref() {
            Some(host) => host.decisions(gateway),
            None => self.undecided.subscribe(),
        }
    }

    pub(crate) async fn watch_decisions_poll(
        &self,
        gateway: GatewayId,
        since: u64,
    ) -> GatewayDecisions {
        loop {
            // Asked for afresh each round: policies may have started.
            let mut rx = self.decisions_watch(gateway);
            if rx.borrow().epoch > since {
                return rx.borrow().clone();
            }
            match tokio::time::timeout(T_HANG, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) | Err(_) => return rx.borrow().clone(),
            }
        }
    }

    pub fn pool_orders_watch(&self, pool: PoolId) -> watch::Receiver<PoolOrders> {
        match self.cluster.lock().unwrap().as_ref() {
            Some(host) => host.pool_orders(pool),
            None => self.no_orders.subscribe(),
        }
    }

    pub(crate) async fn watch_pool_poll(&self, pool: PoolId, since: u64) -> PoolOrders {
        loop {
            let mut rx = self.pool_orders_watch(pool);
            if rx.borrow().epoch > since {
                return rx.borrow().clone();
            }
            match tokio::time::timeout(T_HANG, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) | Err(_) => return rx.borrow().clone(),
            }
        }
    }

    /// Swaps the cluster policies for those `specs` names (SIGHUP): the new
    /// set loads whole, or the old one runs on. With none running, starts
    /// them.
    pub async fn reload_policies(&self, specs: &[String]) -> Result<()> {
        let programs = policy_components(specs)?;
        let host = self.cluster.lock().unwrap().clone();
        match host {
            None if programs.is_empty() => Ok(()),
            Some(host) => host
                .reload(programs)
                .await
                .context("reload the cluster policies"),
            None => {
                let host =
                    start_cluster(programs, self.gateway_rx.clone(), self.directory_rx.clone())?;
                *self.cluster.lock().unwrap() = Some(host);
                // Wakes who waits on the views that stood in for it.
                self.undecided.send_modify(|_| {});
                self.no_orders.send_modify(|_| {});
                Ok(())
            }
        }
    }

    pub(crate) async fn watch_directory_poll(&self, since: u64) -> DirectoryView {
        let mut rx = self.directory_rx.clone();
        loop {
            if rx.borrow().epoch > since {
                return rx.borrow().clone();
            }
            match tokio::time::timeout(T_HANG, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) | Err(_) => return rx.borrow().clone(),
            }
        }
    }

    pub(crate) async fn watch_worker_poll(&self, id: WorkerId, since: u64) -> Neighbors {
        let mut rx = self.worker_rx.clone();
        loop {
            if rx.borrow().epoch > since {
                return project(&rx.borrow(), id);
            }
            match tokio::time::timeout(T_HANG, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) | Err(_) => return project(&rx.borrow(), id),
            }
        }
    }

    pub(crate) async fn watch_gateway_poll(&self, since: u64) -> RoutingTable {
        let mut rx = self.gateway_rx.clone();
        loop {
            if rx.borrow().epoch > since {
                return rx.borrow().clone();
            }
            match tokio::time::timeout(T_HANG, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) | Err(_) => return rx.borrow().clone(),
            }
        }
    }

    pub async fn shutdown(self) {
        self.shutdown.cancel();
        let tasks =
            std::mem::take(&mut *self.tasks.lock().expect("controller tasks lock poisoned"));
        for task in tasks {
            let _ = task.await;
        }
    }
}

pub fn embed(config: Config) -> ControllerHandle {
    let (cmd_tx, cmd_rx) = mpsc::channel(COMMAND_BUFFER);
    let (worker_tx, worker_rx) = watch::channel(Topology::default());
    let (gateway_tx, gateway_rx) = watch::channel(empty_routing());
    let shutdown = CancellationToken::new();

    let actor = Actor::new(
        cmd_rx,
        worker_tx,
        gateway_tx,
        ActorConfig {
            heartbeat_timeout: config.heartbeat_timeout,
        },
    );
    let actor_token = shutdown.clone();
    let actor_task = tokio::spawn(async move {
        tokio::select! {
            _ = actor.run() => {}
            _ = actor_token.cancelled() => {}
        }
    });

    let tick_cmd = cmd_tx.clone();
    let interval = config.tick_interval;
    let reaper_token = shutdown.clone();
    let reaper_task = tokio::spawn(async move {
        let mut timer = tokio::time::interval(interval);
        loop {
            tokio::select! {
                _ = timer.tick() => {
                    if tick_cmd.send(Command::Tick).await.is_err() {
                        break;
                    }
                }
                _ = reaper_token.cancelled() => break,
            }
        }
    });

    let directory = directory::Directory::default();
    let directory_dirty = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (directory_tx, directory_rx) = watch::channel(DirectoryView::default());
    let directory_task = tokio::spawn(publish_directory(
        directory.clone(),
        directory_dirty.clone(),
        directory_tx,
        gateway_rx.clone(),
        worker_rx.clone(),
        shutdown.clone(),
    ));

    // A policy that does not load is the operator's to fix; the cluster
    // runs on by its defaults meanwhile.
    let cluster = if config.cluster_policies.is_empty() {
        None
    } else {
        match policy_components(&config.cluster_policies)
            .and_then(|programs| start_cluster(programs, gateway_rx.clone(), directory_rx.clone()))
        {
            Ok(host) => Some(host),
            Err(error) => {
                tracing::error!(error = %format!("{error:#}"), "cluster policies not started");
                None
            }
        }
    };

    ControllerHandle {
        cmd: cmd_tx,
        worker_rx,
        gateway_rx,
        directory,
        directory_dirty,
        directory_rx,
        cluster: Arc::new(Mutex::new(cluster)),
        undecided: watch::Sender::new(GatewayDecisions {
            epoch: cluster::NO_POLICY,
            heard: u64::MAX,
            ..GatewayDecisions::default()
        }),
        no_orders: watch::Sender::new(PoolOrders {
            epoch: cluster::NO_POLICY,
            replicate: Vec::new(),
        }),
        listen_addr: None,
        shutdown,
        tasks: Arc::new(Mutex::new(vec![actor_task, reaper_task, directory_task])),
    }
}

/// The components `specs` names, each a stock policy's file or a path
/// ([`daemon::paths::policy_component`]).
fn policy_components(specs: &[String]) -> Result<Vec<(String, Vec<u8>)>> {
    specs
        .iter()
        .map(|spec| Ok((spec.clone(), daemon::paths::policy_component(spec)?)))
        .collect()
}

/// Starts the cluster policies `programs`.
fn start_cluster(
    programs: Vec<(String, Vec<u8>)>,
    routing: watch::Receiver<RoutingTable>,
    directory: watch::Receiver<DirectoryView>,
) -> Result<Arc<cluster::Host>> {
    cluster::Host::start(programs, cluster::call_deadline(), routing, directory)
        .context("load the cluster policies")
}

/// Publishes the directory whenever a report changed it, at most every
/// [`DIRECTORY_EVERY`]; and forgets what a runtime worker or pool held once the
/// controller lets it go.
async fn publish_directory(
    directory: directory::Directory,
    dirty: Arc<std::sync::atomic::AtomicBool>,
    tx: watch::Sender<DirectoryView>,
    mut routing: watch::Receiver<RoutingTable>,
    mut topology: watch::Receiver<Topology>,
    shutdown: CancellationToken,
) {
    use std::sync::atomic::Ordering;
    let mut epoch = 0u64;
    let mut known: std::collections::HashSet<WorkerId> = std::collections::HashSet::new();
    let mut timer = tokio::time::interval(DIRECTORY_EVERY);
    let reconcile = |known: &mut std::collections::HashSet<WorkerId>,
                     routing: &RoutingTable,
                     topology: &Topology| {
        let mut now: std::collections::HashSet<WorkerId> =
            routing.workers.iter().map(|w| w.id).collect();
        now.extend(topology.pools.iter().map(|p| WorkerId(p.id.0)));
        for gone in known.difference(&now) {
            directory.forget(*gone);
            dirty.store(true, Ordering::Release);
        }
        *known = now;
    };
    loop {
        tokio::select! {
            _ = timer.tick() => {}
            changed = routing.changed() => {
                if changed.is_err() {
                    return;
                }
                let r = routing.borrow().clone();
                let t = topology.borrow().clone();
                reconcile(&mut known, &r, &t);
            }
            changed = topology.changed() => {
                if changed.is_err() {
                    return;
                }
                let r = routing.borrow().clone();
                let t = topology.borrow().clone();
                reconcile(&mut known, &r, &t);
            }
            _ = shutdown.cancelled() => return,
        }
        if dirty.swap(false, Ordering::AcqRel) {
            epoch += 1;
            if tx.send(directory.view(epoch)).is_err() {
                return;
            }
        }
    }
}

pub async fn run(config: Config) -> Result<ControllerHandle> {
    let mut handle = embed(config.clone());
    let (bound, serve) = service::serve(&config.listen, handle.clone(), handle.shutdown.clone())
        .await
        .with_context(|| format!("bind controller Control endpoint on {}", config.listen))?;
    handle.listen_addr = Some(bound);
    handle
        .tasks
        .lock()
        .expect("controller tasks lock poisoned")
        .push(serve);
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lib_every_case() {
        parse_overrides_fields();
    }

    fn parse_overrides_fields() {
        let cfg = Config::parse(
            r#"
            listen = "127.0.0.1:9000"
            heartbeat_timeout = "12s"
            tick_interval = "500ms"
            cluster_policies = ["my-policy.wasm"]
            "#,
        )
        .expect("valid config parses");
        assert_eq!(cfg.listen, "127.0.0.1:9000");
        assert_eq!(cfg.heartbeat_timeout, Duration::from_secs(12));
        assert_eq!(cfg.tick_interval, Duration::from_millis(500));
        assert_eq!(cfg.cluster_policies, ["my-policy.wasm"]);
        assert!(
            Config::parse("heartbeat_timeout = 12").is_err(),
            "a duration is written with its unit"
        );
    }

    #[tokio::test]
    async fn a_report_goes_out_as_a_directory_view_and_quiet_ones_do_not() {
        let handle = embed(Config::parse("").unwrap());
        let mut views = handle.directory_watch();
        handle.report_state(
            WorkerId(4),
            StateReport {
                peer: Some("w:4".into()),
                added: vec![[1; 32]],
                full: true,
                runs_added: vec![vec![[1; 32]]],
                ..StateReport::default()
            },
        );
        tokio::time::timeout(Duration::from_secs(2), views.changed())
            .await
            .expect("published")
            .unwrap();
        let view = views.borrow_and_update().clone();
        assert_eq!(view.epoch, 1);
        assert_eq!(view.groups[0].1.sites, vec![WorkerId(4)]);
        assert_eq!(handle.link(WorkerId(4)), None);
        assert_eq!(
            handle.locate(WorkerId(9), &[[1; 32]]),
            vec![(WorkerId(4), "w:4".to_string(), 1)]
        );
        assert_eq!(handle.watch_directory_poll(0).await.epoch, 1);

        handle.report_state(WorkerId(4), StateReport::default());
        assert!(
            tokio::time::timeout(DIRECTORY_EVERY * 3, views.changed())
                .await
                .is_err(),
            "a quiet report publishes nothing"
        );
        // A copy that moved off the device is a change of its own.
        handle.report_state(
            WorkerId(4),
            StateReport {
                off_device: Some(vec![([1; 32], fabric::control::OffDevice::Host)]),
                ..StateReport::default()
            },
        );
        tokio::time::timeout(Duration::from_secs(2), views.changed())
            .await
            .expect("published")
            .unwrap();
        assert_eq!(
            views.borrow_and_update().groups[0].1.site_tiers,
            [(WorkerId(4), fabric::control::OffDevice::Host)]
        );
        handle.forget_state(WorkerId(4));
        tokio::time::timeout(Duration::from_secs(2), views.changed())
            .await
            .expect("published")
            .unwrap();
        assert!(views.borrow().groups.is_empty());
        handle.shutdown().await;
    }

    /// A controller without cluster policies, serving on a port of its own.
    async fn without_policies() -> ControllerHandle {
        let config = Config::parse("listen = \"127.0.0.1:0\"\ncluster_policies = []").unwrap();
        run(config).await.unwrap()
    }

    #[tokio::test]
    async fn a_watch_without_news_is_not_answered() {
        let handle = without_policies().await;
        let link = fabric::control::ControllerLink::dial(handle.listen_addr().unwrap())
            .await
            .unwrap();
        let mut decisions = link.watch(
            "watch_decisions",
            GatewayDecisions::default(),
            |view| view.epoch,
            |c, ctx, since| async move { c.watch_decisions(ctx, GatewayId(0), since).await },
        );
        let mut orders = link.watch(
            "watch_pool",
            PoolOrders::default(),
            |view| view.epoch,
            |c, ctx, since| async move { c.watch_pool(ctx, PoolId(0), since).await },
        );
        for first in [
            tokio::time::timeout(Duration::from_secs(5), decisions.changed()).await,
            tokio::time::timeout(Duration::from_secs(5), orders.changed()).await,
        ] {
            first.expect("the view as it stands").unwrap();
        }
        decisions.borrow_and_update();
        orders.borrow_and_update();

        let mut answers = 0;
        let second = tokio::time::sleep(Duration::from_secs(1));
        tokio::pin!(second);
        loop {
            tokio::select! {
                _ = &mut second => break,
                changed = decisions.changed() => changed.unwrap(),
                changed = orders.changed() => changed.unwrap(),
            }
            answers += 1;
        }
        assert_eq!(answers, 0, "nothing changed");
        handle.shutdown().await;
    }

    #[tokio::test]
    async fn policies_that_start_reach_who_waits() {
        let handle = without_policies().await;
        let gateway = GatewayId(0);
        let stood_in = handle.watch_decisions_poll(gateway, 0).await;
        assert_eq!(stood_in.heard, u64::MAX);

        let file = std::env::temp_dir().join(format!("pie-policy-{}.wasm", std::process::id()));
        std::fs::write(&file, policy_testing::component("test-route")).unwrap();
        let waits = handle.watch_decisions_poll(gateway, stood_in.epoch);
        let starts = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            handle
                .reload_policies(&[file.to_string_lossy().into_owned()])
                .await
        };
        let (decided, started) =
            tokio::time::timeout(T_HANG / 2, async { tokio::join!(waits, starts) })
                .await
                .expect("told as the policies start");
        std::fs::remove_file(&file).unwrap();
        started.unwrap();
        assert!(decided.epoch > stood_in.epoch);
        assert_eq!(decided.heard, 0);
        handle.shutdown().await;
    }
}
