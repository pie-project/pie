//! A pool node: it loads no model and computes nothing. It keeps the sealed
//! pages workers send it (`crate::Pool`), serves them back by key on the bulk
//! link, registers directly with `pie-controller` (`PoolInfo`), reports its
//! resident pages and runs to the controller's directory, and executes
//! cluster-policy `ReplicateOrder`s streamed from `watch_pool`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use fabric::control::{
    Ack, ControllerLink, HEARTBEAT_INTERVAL, PoolInfo, PoolOrders, ReplicateOrder,
    STARTUP_DIAL_TIMEOUT, StateReport,
};
use ids::{MemberId, PoolId, WorkerId};
use tokio::sync::Notify;

/// How often the pool tells the controller's directory what it holds.
const REPORT_EVERY: Duration = Duration::from_secs(1);

/// How long an in-flight or recently completed `(group)` replication order is
/// suppressed before retrying if still absent from the directory.
const REPLICATE_RETRY: Duration = Duration::from_secs(30);

/// Where a pool keeps every page beyond its memory.
pub enum PoolStore {
    /// None: what memory cannot hold is refused.
    Memory,
    /// Files in a directory of its own.
    Dir(std::path::PathBuf),
    /// Objects under `prefix` in a store a NIXL storage plugin fronts
    /// (`OBJ` for S3), set up by the plugin's own params.
    Objects {
        plugin: String,
        params: Vec<(String, String)>,
        prefix: String,
    },
}

impl PoolStore {
    fn open(self, capacity: usize, agent: &str) -> Result<crate::Pool> {
        let pool = match self {
            PoolStore::Memory => crate::Pool::new(capacity),
            PoolStore::Dir(dir) => {
                let store: Arc<dyn crate::Store> = Arc::new(
                    crate::Dir::open(dir.clone())
                        .with_context(|| format!("open the pool's directory {}", dir.display()))?,
                );
                crate::Pool::with_store(capacity, store)
            }
            PoolStore::Objects {
                plugin,
                params,
                prefix,
            } => {
                let store = objects(agent, &plugin, &params, prefix)?;
                crate::Pool::with_store(capacity, store)
            }
        };
        #[cfg(feature = "nixl")]
        let pool = match pool.clone().with_nixl_rdma(&format!("{agent}-rdma")) {
            Ok(rdma_pool) => {
                tracing::info!(%agent, capacity, "pool registered pinned-DRAM slab with NIXL RDMA");
                rdma_pool
            }
            Err(error) => {
                tracing::warn!(%agent, %error, "NIXL RDMA slab unavailable; pool serving TCP only");
                pool
            }
        };
        Ok(pool)
    }
}

#[cfg(feature = "nixl")]
fn objects(
    agent: &str,
    plugin: &str,
    params: &[(String, String)],
    prefix: String,
) -> Result<Arc<dyn crate::Store>> {
    let objects = transport::Objects::open(agent, plugin, params)
        .with_context(|| format!("open the object store through NIXL's `{plugin}`"))?;
    let store = crate::store::Objects::open(objects, prefix)
        .map_err(|e| anyhow::anyhow!("open the pool's objects: {e}"))?;
    Ok(Arc::new(store))
}

#[cfg(not(feature = "nixl"))]
fn objects(_: &str, _: &str, _: &[(String, String)], _: String) -> Result<Arc<dyn crate::Store>> {
    anyhow::bail!("this build keeps no object store: build with the `nixl` feature")
}

/// Running `pie-pool` bulk server and controller link tasks.
pub struct PoolHandle {
    pub id: PoolId,
    pub listen_addr: std::net::SocketAddr,
    control: ControllerLink,
    serve_task: tokio::task::JoinHandle<()>,
    control_tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl PoolHandle {
    pub async fn shutdown(self) {
        let id = self.id;
        let control = self.control;
        let _ = tokio::time::timeout(
            Duration::from_secs(2),
            control.call("deregister_pool", move |c, ctx| async move {
                c.deregister_pool(ctx, id).await
            }),
        )
        .await;
        for task in &self.control_tasks {
            task.abort();
        }
        self.serve_task.abort();
        for task in self.control_tasks {
            let _ = task.await;
        }
        let _ = self.serve_task.await;
    }
}

/// Opens `store`, binds the bulk page listener on `listen`, registers directly
/// with `controller` to obtain an assigned [`PoolId`], and spawns the bulk
/// server, heartbeat loop, directory reporter, and `watch_pool` replicator.
pub async fn run(
    listen: &str,
    controller: &str,
    capacity: usize,
    store: PoolStore,
) -> Result<PoolHandle> {
    let listener = tokio::net::TcpListener::bind(listen)
        .await
        .with_context(|| format!("bind the pool's bulk listener at {listen}"))?;
    let listen_addr = listener
        .local_addr()
        .context("read the pool's bound bulk listener address")?;
    let advertised = if listen.ends_with(":0") {
        listen_addr.to_string()
    } else {
        listen.to_string()
    };

    let control = ControllerLink::dial_with_retry(controller, STARTUP_DIAL_TIMEOUT).await?;
    let reg_addr = advertised.clone();
    let id = control
        .call("register_pool", move |c, ctx| async move {
            c.register_pool(
                ctx,
                PoolInfo {
                    addr: reg_addr,
                    prior: None,
                },
            )
            .await
        })
        .await
        .context("register pool with controller")?;

    let agent = format!("pie-pool-{id}");
    let pool = tokio::task::spawn_blocking(move || store.open(capacity, &agent)).await??;
    let serve_task = tokio::spawn(transport::tcp::serve(listener, Arc::new(pool.clone())));
    tracing::info!(%id, %listen_addr, capacity, "pool registered with controller and serving");

    let force_full = Arc::new(AtomicBool::new(true));
    let report_now = Arc::new(Notify::new());

    let hb_task = spawn_heartbeat(
        control.clone(),
        id,
        advertised.clone(),
        Arc::clone(&force_full),
        Arc::clone(&report_now),
    );
    let state_task = spawn_state_reporter(
        control.clone(),
        id,
        advertised,
        pool.clone(),
        force_full,
        Arc::clone(&report_now),
    );
    let orders_task = spawn_orders_watcher(control.clone(), id, pool, report_now);

    Ok(PoolHandle {
        id,
        listen_addr,
        control,
        serve_task,
        control_tasks: vec![hb_task, state_task, orders_task],
    })
}

fn spawn_heartbeat(
    control: ControllerLink,
    id: PoolId,
    advertised: String,
    force_full: Arc<AtomicBool>,
    report_now: Arc<Notify>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(HEARTBEAT_INTERVAL);
        let again = PoolInfo {
            addr: advertised,
            prior: Some(id),
        };
        loop {
            ticker.tick().await;
            match control
                .call("heartbeat", move |c, ctx| async move {
                    c.heartbeat(ctx, MemberId::Pool(id)).await
                })
                .await
            {
                Ok(Ack::Ok) => {}
                Ok(Ack::ReRegister) => {
                    let info = again.clone();
                    match control
                        .call("register_pool", move |c, ctx| async move {
                            c.register_pool(ctx, info).await
                        })
                        .await
                    {
                        Ok(granted) if granted == id => {
                            force_full.store(true, Ordering::Release);
                            report_now.notify_one();
                        }
                        Ok(granted) => {
                            // Another pool took our id while we were unreachable; continuing with
                            // the stale `id` in heartbeat/state/orders loops would corrupt cluster
                            // identity. Fail fast so the external supervisor (K8s/systemd) restarts.
                            tracing::error!(
                                prior = %id,
                                %granted,
                                "controller gave our pool id to another pool; exiting for restart"
                            );
                            #[cfg(test)]
                            panic!("controller gave our pool id {id} to another pool ({granted})");
                            #[cfg(not(test))]
                            std::process::abort();
                        }
                        Err(err) => tracing::warn!(
                            pool = %id,
                            error = %format!("{err:#}"),
                            "pool re-registration failed; retrying next heartbeat"
                        ),
                    }
                }
                Err(err) => tracing::warn!(
                    pool = %id,
                    error = %format!("{err:#}"),
                    "pool heartbeat failed"
                ),
            }
        }
    })
}

fn spawn_state_reporter(
    control: ControllerLink,
    id: PoolId,
    advertised: String,
    pool: crate::Pool,
    force_full: Arc<AtomicBool>,
    report_now: Arc<Notify>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let site = WorkerId(id.0);
        let mut generation = control.generation();
        let mut said: HashSet<[u8; 32]> = HashSet::new();
        let mut said_runs: HashMap<[u8; 32], Vec<[u8; 32]>> = HashMap::new();
        loop {
            let gen_now = control.generation();
            let mut full = force_full.swap(false, Ordering::AcqRel);
            if gen_now != generation {
                generation = gen_now;
                full = true;
            }
            if full {
                said.clear();
                said_runs.clear();
            }

            let now: HashSet<[u8; 32]> = pool.keys().into_iter().collect();
            let runs: HashMap<[u8; 32], Vec<[u8; 32]>> = pool
                .runs()
                .into_iter()
                .filter_map(|run| Some((*run.last()?, run)))
                .collect();

            let added: Vec<[u8; 32]> = now.difference(&said).copied().collect();
            let removed: Vec<[u8; 32]> = said.difference(&now).copied().collect();
            let runs_added: Vec<Vec<[u8; 32]>> = runs
                .iter()
                .filter(|(last, _)| !said_runs.contains_key(*last))
                .map(|(_, run)| run.clone())
                .collect();
            let runs_removed: Vec<[u8; 32]> = said_runs
                .keys()
                .filter(|last| !runs.contains_key(*last))
                .copied()
                .collect();

            if full
                || !added.is_empty()
                || !removed.is_empty()
                || !runs_added.is_empty()
                || !runs_removed.is_empty()
            {
                let report = StateReport {
                    peer: Some(advertised.clone()),
                    added,
                    removed,
                    full,
                    runs_added,
                    runs_removed,
                    pool: true,
                    ..Default::default()
                };
                match control
                    .call("report_state", move |c, ctx| async move {
                        c.report_state(ctx, site, report).await
                    })
                    .await
                {
                    Ok(()) => {
                        said = now;
                        said_runs = runs;
                    }
                    Err(err) => {
                        tracing::warn!(
                            pool = %id,
                            error = %format!("{err:#}"),
                            "pool state report failed; retrying full report"
                        );
                        force_full.store(true, Ordering::Release);
                    }
                }
            }

            tokio::select! {
                _ = tokio::time::sleep(REPORT_EVERY) => {}
                () = report_now.notified() => {}
            }
        }
    })
}

fn spawn_orders_watcher(
    control: ControllerLink,
    id: PoolId,
    pool: crate::Pool,
    report_now: Arc<Notify>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut rx = control.watch(
            "watch_pool",
            PoolOrders::default(),
            |orders| orders.epoch,
            move |c, ctx, since| async move { c.watch_pool(ctx, id, since).await },
        );
        let mut asked: HashMap<String, Instant> = HashMap::new();
        loop {
            let orders = rx.borrow_and_update().replicate.clone();
            let now = Instant::now();
            asked.retain(|_, at| now.duration_since(*at) < REPLICATE_RETRY);
            for ReplicateOrder {
                group,
                keys,
                from,
                table,
                ..
            } in orders
            {
                if asked.contains_key(&group) {
                    continue;
                }
                asked.insert(group.clone(), now);
                let pool = pool.clone();
                let notify = Arc::clone(&report_now);
                tokio::spawn(async move {
                    match transport::tcp::fetch(&from, &keys, 0).await {
                        Ok(pages) => {
                            let count = pages.count as u32;
                            let res =
                                tokio::task::spawn_blocking(move || pool.put_run(&keys, 0, pages))
                                    .await;
                            match res {
                                Ok(Ok(())) => {
                                    tracing::info!(pool = %id, %group, table, pages = count, %from, "pool replicated run");
                                    notify.notify_one();
                                }
                                Ok(Err(why)) => {
                                    tracing::warn!(pool = %id, %group, table, %why, "pool replication store refused");
                                }
                                Err(err) => {
                                    tracing::warn!(pool = %id, %group, table, %err, "pool replication worker panicked");
                                }
                            }
                        }
                        Err(why) => {
                            tracing::warn!(pool = %id, %group, table, %from, %why, "pool replication fetch failed");
                        }
                    }
                });
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fabric::control::{Role, WorkerInfo};

    #[tokio::test]
    async fn pool_registers_with_controller_advertises_in_neighbors_replicates_and_cleans_up() {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let ctrl_addr = probe.local_addr().unwrap().to_string();
        drop(probe);

        let ctrl = controller::run(controller::Config {
            listen: ctrl_addr.clone(),
            ..controller::Config::default()
        })
        .await
        .expect("boot controller");

        // Register a runtime worker first -> takes id 0; pool must get non-colliding id 1.
        let w0 = ctrl
            .register_worker(WorkerInfo {
                role: Role::Decode,
                model: "test-model".into(),
                engine: "cpu".into(),
                addr: "127.0.0.1:9999".into(),
                prior: None,
                ep_group: None,
                routes: Vec::new(),
            })
            .await;
        assert_eq!(w0, WorkerId(0));

        let pool_handle = run("127.0.0.1:0", &ctrl_addr, 16 << 20, PoolStore::Memory)
            .await
            .expect("boot pool");
        assert_eq!(pool_handle.id, PoolId(1));

        // Worker neighbors watch immediately discovers the pool's bulk address.
        let neighbors = ctrl.worker_watch(w0).borrow().clone();
        assert_eq!(neighbors.pools.len(), 1);
        assert_eq!(neighbors.pools[0].id, PoolId(1));
        assert_eq!(neighbors.pools[0].addr, pool_handle.listen_addr.to_string());

        // Start a mock bulk source holding a 1-page run and report it as w0's state.
        let src_pool = crate::Pool::new(4 << 20);
        let key = [0x5Au8; 32];
        src_pool
            .put(
                &[key],
                transport::tcp::Pages {
                    data: vec![7u8; 64],
                    count: 1,
                    meta: b"layout".to_vec(),
                    slots: vec![],
                },
            )
            .unwrap();
        let src_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let src_addr = src_listener.local_addr().unwrap().to_string();
        let src_task = tokio::spawn(transport::tcp::serve(src_listener, Arc::new(src_pool)));

        let mut dir_rx = ctrl.directory_watch();
        // Wait until the pool's initial state report registers it in DirectoryView.pools.
        tokio::time::timeout(Duration::from_secs(5), async {
            while !dir_rx.borrow_and_update().pools.contains(&WorkerId(1)) {
                dir_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("pool present in directory");

        // Report w0 holding `key`; default-cluster policy emits a ReplicateOrder to PoolId(1),
        // which `watch_pool` delivers directly to `pie-pool` without any gateway!
        ctrl.report_state(
            w0,
            StateReport {
                peer: Some(src_addr),
                added: vec![key],
                full: true,
                runs_added: vec![vec![key]],
                ..Default::default()
            },
        );

        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let view = dir_rx.borrow_and_update().clone();
                let held_by_pool = view
                    .groups
                    .iter()
                    .any(|(k, g)| *k == key && g.sites.contains(&WorkerId(1)));
                if held_by_pool {
                    break;
                }
                dir_rx.changed().await.unwrap();
            }
        })
        .await
        .expect("pool replicated run via watch_pool and reported back to directory");

        // Shutting down the pool deregisters it and removes its state from DirectoryView & Neighbors.
        pool_handle.shutdown().await;
        tokio::time::timeout(Duration::from_secs(5), async {
            while !ctrl.worker_watch(w0).borrow().pools.is_empty()
                || !dir_rx.borrow_and_update().pools.is_empty()
            {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .expect("deregistered pool removed from neighbors and directory");

        src_task.abort();
        ctrl.shutdown().await;
    }
}
