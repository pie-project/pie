mod banner;
use banner::StartupBanner;

use anyhow::{Context, Result};
use fabric::control::{ControllerLink, STARTUP_DIAL_TIMEOUT, WorkerInfo};
use ids::WorkerId;

use crate::boot::{Embedded, Engine, Summary};
use crate::config;
use crate::link::{control, gateway, peer};
use transport::agent as kv;

fn gateway_url(addrs: &[String]) -> String {
    if addrs.is_empty() {
        "gateway://<none>".to_string()
    } else {
        format!("gateway://{}", addrs.join(","))
    }
}

/// A running cluster worker linked to `pie-controller` and its gateways.
pub struct WorkerHandle {
    /// Closed before the runtime: the kv it lets peers read is the runtime's.
    kv_agent: Option<kv::KvAgent>,
    runtime: Option<runtime::bootstrap::BootstrapHandle>,
    ep_watch_guard: Option<crate::rendezvous::EpWatchGuard>,
    control_tasks: Vec<tokio::task::JoinHandle<()>>,
    control: Option<(ControllerLink, WorkerId)>,
    url: String,
    summary: Summary,
}

impl WorkerHandle {
    pub fn url(&self) -> &str {
        &self.url
    }

    /// What booted.
    pub fn summary(&self) -> &Summary {
        &self.summary
    }

    /// Takes no new turns, and waits up to `within` for what runs here to
    /// end or be moved elsewhere by the cluster policy.
    pub async fn drain(&self, within: std::time::Duration) {
        control::set_draining();
        let deadline = std::time::Instant::now() + within;
        let running = runtime::inferlet::process::list().len();
        tracing::info!(
            running,
            "draining: no new turns; waiting up to {within:?} (`[server] drain`) for what runs"
        );
        while !runtime::inferlet::process::list().is_empty() {
            if std::time::Instant::now() >= deadline {
                let cut = runtime::inferlet::process::list().len();
                tracing::warn!(
                    cut,
                    "the drain's {within:?} are over: what still runs is cut off; \
                     a longer `[server] drain` allows it longer"
                );
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
        tracing::info!("drained");
    }

    /// Finishes what the process is writing to disk, so that no teardown
    /// left at its bound leaves a write with it: whether all are written
    /// within [`WRITES`].
    pub async fn finish_writes(&self) -> bool {
        written_within(WRITES).await
    }

    /// The status of a process that leaves an orderly stop's teardown at its
    /// bound, the shards it leads told first: 0 where all is `written` and
    /// no device is beyond help.
    pub fn leaving(written: bool) -> u8 {
        crate::say_goodbye(std::time::Duration::from_millis(200));
        u8::from(!written || engine::device_ended())
    }

    /// Disconnects the worker from its control plane and gateway links
    /// immediately without joining the runtime's scheduler lanes.
    ///
    /// Used on fatal shard faults so the gateway learns of worker loss at once
    /// and flushes structured client error frames even if a lane thread is
    /// wedged inside a GPU driver call.
    pub async fn disconnect_control_plane(&mut self) {
        control::set_draining();
        let tasks = std::mem::take(&mut self.control_tasks);
        for task in &tasks {
            task.abort();
        }
        for task in tasks {
            let _ = task.await;
        }
        if let Some((_link, worker_id)) = self.control.take() {
            tracing::info!(worker = ?worker_id, "leaving control plane");
        }
        if let Some(guard) = &self.ep_watch_guard {
            guard.mark_clean_shutdown();
        }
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

/// How long a stop waits for what is being written: past any disk that still
/// writes, and an end where one does not (a folder on a network that is gone).
const WRITES: std::time::Duration = std::time::Duration::from_secs(60);

/// Whether what is being written is written `within` so long. It is waited
/// for on a thread of its own, which a write that never returns keeps.
async fn written_within(within: std::time::Duration) -> bool {
    let (told, written) = tokio::sync::oneshot::channel();
    let waits = move || {
        let _ = told.send(engine::writes::finish(|what| {
            tracing::info!("the stop waits for {what} to be written");
        }));
    };
    let waiting = std::thread::Builder::new().name("pie-stop-writes".to_string());
    if let Err(error) = waiting.spawn(waits) {
        tracing::error!(%error, "no thread to finish the writes on");
        return false;
    }
    let written = match tokio::time::timeout(within, written).await {
        Ok(written) => written.unwrap_or(false),
        Err(_) => {
            tracing::error!("what was being written did not end in {within:?}");
            return false;
        }
    };
    if !written {
        tracing::error!("a write the stop had to finish was not made");
    }
    written
}

/// Boots the worker `cfg` describes.
pub async fn run(cfg: config::Config) -> Result<WorkerHandle> {
    run_mesh(cfg, None).await
}

/// Boots the worker `cfg` describes over an optional pre-collected
/// [`crate::rendezvous::RendezvousMesh`].
pub async fn run_mesh(
    mut cfg: config::Config,
    mesh: Option<crate::rendezvous::RendezvousMesh>,
) -> Result<WorkerHandle> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    cfg.cluster.validate()?;
    if let Some(m) = &mesh
        && let Some(ep) = m.ep_group
    {
        cfg.cluster.ep_group = Some(ep);
    }

    let (model, mut booted, kv_agent) = boot_decode(&cfg, mesh).await?;
    let controller = ControllerLink::dial_with_retry(&cfg.cluster.controller, STARTUP_DIAL_TIMEOUT)
        .await
        .with_context(|| format!("dialing controller at {}", cfg.cluster.controller))?;

    let info = WorkerInfo {
        role: cfg.cluster.role,
        model,
        engine: cfg.engine.kind.as_str().to_string(),
        addr: cfg.server.listen.to_string(),
        prior: None,
        ep_group: cfg.cluster.ep_group,
        // The prefixes `[routes]` mounted at boot.
        routes: runtime::inferlet::routes::prefixes(),
    };
    let reg_info = info.clone();
    let worker_id = controller
        .call("register_worker", move |c, ctx| async move {
            c.register_worker(ctx, reg_info).await
        })
        .await
        .context("registering worker with controller")?;

    let mut manager = gateway::GatewayLinkManager::new(worker_id, cfg.cluster.gateways.clone());
    manager
        .dial_pinned()
        .await
        .context("dialing pinned gateways")?;
    let url = gateway_url(&manager.addrs());
    let control_tasks = control::spawn_control_tasks(controller.clone(), worker_id, info, manager);

    log_serving(&cfg, &url);
    Ok(WorkerHandle {
        kv_agent,
        runtime: Some(booted.runtime),
        ep_watch_guard: booted.ep_watch_guard.take(),
        control_tasks,
        control: Some((controller, worker_id)),
        url,
        summary: booted.summary,
    })
}

/// Boots a worker on its configured engine, with offload set up: its model,
/// the runtime, and the kv agent peers read it through, which must close
/// before the runtime does.
async fn boot_decode(
    user_cfg: &config::Config,
    mesh: Option<crate::rendezvous::RendezvousMesh>,
) -> Result<(String, Embedded, Option<kv::KvAgent>)> {
    let mut loaded = Embedded::load_with_mesh(
        user_cfg,
        Engine::Configured,
        crate::translate::builtins(),
        mesh,
    )?;
    let model = std::mem::take(&mut loaded.model);
    let kv_handle = loaded.kv_handle.take();
    let booted = loaded.start().await?;
    runtime::offload::configure(user_cfg.offload.prefill_min_suffix_tokens);
    runtime::offload::set_pool_addr(None);
    if let Some(handle) = kv_handle {
        runtime::offload::set_home_kv_handle(handle);
    }
    let kv_agent = start_peers(user_cfg).await?;
    Ok((model, booted, kv_agent))
}

/// Serves other workers' passes. The workers this one's passes go to are
/// the cluster's to name (`placement/helpers`).
async fn start_peers(user_cfg: &config::Config) -> Result<Option<kv::KvAgent>> {
    let engine = user_cfg.engine.kind.as_str();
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
        // here if the rest of this boot fails, else in `WorkerHandle`, which
        // closes it before it shuts the runtime down.
        #[allow(unsafe_code)]
        Some(unsafe { kv::open(&name, handle) }?)
    } else {
        None
    };
    let hello = peer::hello(WorkerId(0), engine);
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    /// A stop waits for a write under way, and not for one that never ends.
    #[tokio::test]
    async fn a_write_that_never_ends_does_not_hold_a_stop() {
        let writing = engine::writes::writing("a snapshot");
        assert!(!super::written_within(Duration::from_millis(50)).await);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            drop(writing);
        });
        assert!(super::written_within(Duration::from_secs(20)).await);
    }
}
