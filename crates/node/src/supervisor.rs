//! Bare-metal `NodeSupervisor` implementing [`fabric::node::Node`] over Unix
//! domain socket or TCP.

use std::collections::BTreeMap;
use std::io;
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use fabric::node::{
    LaunchModelRequest, MemoryOverride, Node, NodeClient, NodeRequest, NodeResponse, NodeStatus,
    RunningModel,
};
use futures::{Stream, StreamExt, future};
use ids::NodeId;
use tarpc::serde_transport::tcp;
#[cfg(unix)]
use tarpc::serde_transport::unix;
use tarpc::server::{BaseChannel, Channel};
use tarpc::tokio_serde::formats::Bincode;
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::host_share::HostShare;
use crate::pressure::{read_host_memory, read_process_tree_rss_bytes};

/// Configuration for [`NodeSupervisor`].
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    pub node_id: NodeId,
    pub hostname: String,
    /// Path to the `pie` binary spawned for managed model runtimes.
    pub pie_bin: PathBuf,
    /// Maximum time to wait for a newly spawned model to bind its HTTP port.
    pub startup_timeout: Duration,
    /// Graceful drain timeout after `SIGTERM` before escalating to `SIGKILL`.
    pub shutdown_grace: Duration,
}

impl SupervisorConfig {
    pub fn default_local() -> Self {
        let pie_bin = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("pie"));
        let hostname = std::fs::read_to_string("/etc/hostname")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "localhost".to_string());
        Self {
            node_id: NodeId(1),
            hostname,
            pie_bin,
            startup_timeout: Duration::from_secs(180),
            shutdown_grace: Duration::from_secs(5),
        }
    }
}

struct ManagedModel {
    req: LaunchModelRequest,
    child: Child,
    pid: u32,
    listen_addr: String,
    started_at: Instant,
}

struct SupervisorInner {
    config: SupervisorConfig,
    models: BTreeMap<String, ManagedModel>,
    share: HostShare,
}

/// Manages multiple model processes on one host and serves [`fabric::node::Node`].
#[derive(Clone)]
pub struct NodeSupervisor {
    inner: Arc<Mutex<SupervisorInner>>,
}

impl NodeSupervisor {
    pub fn new(config: SupervisorConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SupervisorInner {
                config,
                models: BTreeMap::new(),
                share: HostShare::new(),
            })),
        }
    }

    /// Gracefully stops and reaps every managed model process.
    pub async fn shutdown_all(&self) {
        let names: Vec<String> = {
            let guard = self.inner.lock().await;
            guard.models.keys().cloned().collect()
        };
        for name in names {
            let _ = self.down_impl(&name).await;
        }
    }

    async fn up_impl(&self, req: LaunchModelRequest) -> Result<RunningModel, String> {
        let name = req.name.trim().to_string();
        if name.is_empty() {
            return Err("model instance `--name` must not be empty".into());
        }
        let (pie_bin, startup_timeout) = {
            let mut guard = self.inner.lock().await;
            reap_exited_locked(&mut guard);
            if guard.models.contains_key(&name) {
                return Err(format!("managed model `{name}` is already running"));
            }
            (guard.config.pie_bin.clone(), guard.config.startup_timeout)
        };

        let listen_addr = match &req.listen {
            Some(addr) if !addr.trim().is_empty() => addr.trim().to_string(),
            _ => allocate_ephemeral_loopback_addr()
                .map_err(|e| format!("allocate loopback port for `{name}`: {e}"))?,
        };

        let mut cmd = Command::new(&pie_bin);
        cmd.arg("serve")
            .arg(&req.source)
            .arg("--listen")
            .arg(&listen_addr)
            .arg("--engine")
            .arg(&req.engine);
        for dev in &req.devices {
            cmd.arg("--device").arg(dev);
        }
        if req.dp > 1 {
            cmd.arg("--dp").arg(req.dp.to_string());
        }
        if req.ep > 1 {
            cmd.arg("--ep").arg(req.ep.to_string());
        }
        if req.pp > 1 {
            cmd.arg("--pp").arg(req.pp.to_string());
        }
        if req.tp > 1 {
            cmd.arg("--tp").arg(req.tp.to_string());
        }
        if let Some(bytes) = req.budget_device_bytes {
            cmd.arg("--budget-device").arg(bytes.to_string());
        }
        cmd.arg("--yield").arg(format!("{:.4}", req.yield_ratio));
        if let Some(max_ctx) = req.max_context {
            cmd.arg("--max-context").arg(max_ctx.to_string());
        }
        if req.no_measure {
            cmd.arg("--no-measure");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .env(
                crate::watchdog::WATCH_PARENT_PID_ENV,
                std::process::id().to_string(),
            );
        #[cfg(unix)]
        {
            // Place the child in its own process group so `down` terminates the
            // entire `--dp`/`--ep` subtree cleanly with zero orphans.
            cmd.process_group(0);
        }
        #[cfg(target_os = "linux")]
        #[allow(unsafe_code)]
        // SAFETY: `prctl(PR_SET_PDEATHSIG, SIGTERM)` is async-signal-safe and
        // ensures managed children terminate if the supervisor dies abruptly.
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn `{}` for `{name}`: {e}", pie_bin.display()))?;
        let pid = child.id().unwrap_or(0);

        // Wait until the child accepts TCP connections on `listen_addr` or exits early.
        if let Err(err) = wait_for_ready(&mut child, &listen_addr, startup_timeout).await {
            terminate_child_group(&mut child, pid, Duration::from_secs(2)).await;
            return Err(format!("model `{name}` failed to start: {err}"));
        }

        let started_at = Instant::now();
        let mut guard = self.inner.lock().await;
        let all_pids: Vec<u32> = guard
            .models
            .values()
            .map(|m| m.pid)
            .chain(std::iter::once(pid))
            .collect();
        let mem = read_host_memory(&all_pids);
        guard.share.register(
            name.clone(),
            req.budget_device_bytes,
            req.yield_ratio,
            &mem,
        );
        let rss_bytes = read_process_tree_rss_bytes(&[pid]);
        let summary = RunningModel {
            name: name.clone(),
            source: req.source.clone(),
            engine: req.engine.clone(),
            pids: vec![pid],
            listen_addr: listen_addr.clone(),
            dp: req.dp.max(1),
            ep: req.ep.max(1),
            pp: req.pp.max(1),
            tp: req.tp.max(1),
            budget_device_bytes: req.budget_device_bytes,
            yield_ratio: req.yield_ratio,
            rss_bytes,
            uptime_secs: 0,
        };
        guard.models.insert(
            name,
            ManagedModel {
                req,
                child,
                pid,
                listen_addr,
                started_at,
            },
        );
        Ok(summary)
    }

    async fn down_impl(&self, name: &str) -> Result<(), String> {
        let (mut managed, grace) = {
            let mut guard = self.inner.lock().await;
            let grace = guard.config.shutdown_grace;
            let Some(m) = guard.models.remove(name) else {
                return Err(format!("no managed model named `{name}`"));
            };
            (m, grace)
        };
        terminate_child_group(&mut managed.child, managed.pid, grace).await;
        let mut guard = self.inner.lock().await;
        let pids: Vec<u32> = guard.models.values().map(|m| m.pid).collect();
        let mem = read_host_memory(&pids);
        guard.share.release(name, &mem);
        Ok(())
    }

    async fn ps_impl(&self) -> NodeStatus {
        let mut guard = self.inner.lock().await;
        reap_exited_locked(&mut guard);
        let pids: Vec<u32> = guard.models.values().map(|m| m.pid).collect();
        let memory = read_host_memory(&pids);
        guard.share.rebalance(&memory);
        let models = guard
            .models
            .iter()
            .map(|(name, m)| RunningModel {
                name: name.clone(),
                source: m.req.source.clone(),
                engine: m.req.engine.clone(),
                pids: vec![m.pid],
                listen_addr: m.listen_addr.clone(),
                dp: m.req.dp.max(1),
                ep: m.req.ep.max(1),
                pp: m.req.pp.max(1),
                tp: m.req.tp.max(1),
                budget_device_bytes: m.req.budget_device_bytes,
                yield_ratio: m.req.yield_ratio,
                rss_bytes: read_process_tree_rss_bytes(&[m.pid]),
                uptime_secs: m.started_at.elapsed().as_secs(),
            })
            .collect();
        NodeStatus {
            node_id: guard.config.node_id,
            hostname: guard.config.hostname.clone(),
            models,
            memory,
        }
    }

    async fn set_memory_impl(&self, req: MemoryOverride) -> Result<(), String> {
        let listen_addr = {
            let mut guard = self.inner.lock().await;
            reap_exited_locked(&mut guard);
            let pids: Vec<u32> = guard.models.values().map(|m| m.pid).collect();
            let mem = read_host_memory(&pids);
            guard
                .share
                .update(&req.name, req.device_bytes, req.yield_ratio, &mem)?;
            let mut addr = None;
            if let Some(m) = guard.models.get_mut(&req.name) {
                m.req.budget_device_bytes = req.device_bytes;
                m.req.yield_ratio = req.yield_ratio.clamp(0.0, 1.0);
                addr = Some(m.listen_addr.clone());
            }
            addr
        };
        if let Some(addr) = listen_addr {
            let shard = match req.scope {
                fabric::control::BudgetScope::Shard(id) => Some(id),
                _ => None,
            };
            let _ = push_live_memory_budget(
                &addr,
                shard,
                req.device_bytes,
                req.yield_ratio.clamp(0.0, 1.0),
            )
            .await;
        }
        Ok(())
    }
}

impl Node for NodeSupervisor {
    async fn up(
        self,
        _: tarpc::context::Context,
        req: LaunchModelRequest,
    ) -> Result<RunningModel, String> {
        self.up_impl(req).await
    }

    async fn down(self, _: tarpc::context::Context, name: String) -> Result<(), String> {
        self.down_impl(&name).await
    }

    async fn ps(self, _: tarpc::context::Context) -> NodeStatus {
        self.ps_impl().await
    }

    async fn set_memory(
        self,
        _: tarpc::context::Context,
        override_req: MemoryOverride,
    ) -> Result<(), String> {
        self.set_memory_impl(override_req).await
    }
}

fn reap_exited_locked(guard: &mut SupervisorInner) {
    let mut exited = Vec::new();
    for (name, m) in &mut guard.models {
        if let Ok(Some(_status)) = m.child.try_wait() {
            exited.push(name.clone());
        }
    }
    if !exited.is_empty() {
        for name in &exited {
            guard.models.remove(name);
        }
        let pids: Vec<u32> = guard.models.values().map(|m| m.pid).collect();
        let mem = read_host_memory(&pids);
        for name in &exited {
            guard.share.release(name, &mem);
        }
    }
}

fn allocate_ephemeral_loopback_addr() -> io::Result<String> {
    let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))?;
    Ok(listener.local_addr()?.to_string())
}

/// Pushes a live `memory-budget` override to a running managed child `pie serve`
/// gateway (`POST /v1/plex/memory-budget`), which forwards `WorkerControl::memory_budgets`
/// to the live runtime's `VmTracker` (`ShardMutation::UpdateBudget`).
async fn push_live_memory_budget(
    listen_addr: &str,
    shard: Option<u32>,
    device_bytes: Option<u64>,
    yield_ratio: f32,
) -> io::Result<()> {
    let device_json = match device_bytes {
        Some(b) => b.to_string(),
        None => "null".to_string(),
    };
    let shard_json = match shard {
        Some(s) => s.to_string(),
        None => "null".to_string(),
    };
    let body = format!(
        "{{\"shard\":{shard_json},\"device_bytes\":{device_json},\"yield_ratio\":{yield_ratio},\"lease_ms\":60000}}"
    );
    let req = format!(
        "POST /v1/plex/memory-budget HTTP/1.1\r\nHost: {listen_addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stream = TcpStream::connect(listen_addr).await?;
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await
}

async fn wait_for_ready(
    child: &mut Child,
    listen_addr: &str,
    timeout: Duration,
) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!("process exited prematurely with status {status}"));
        }
        if TcpStream::connect(listen_addr).await.is_ok() {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Err(format!(
        "timed out waiting for {listen_addr} after {timeout:?}"
    ))
}

async fn terminate_child_group(child: &mut Child, pid: u32, grace: Duration) {
    if let Ok(Some(_)) = child.try_wait() {
        return;
    }
    #[cfg(unix)]
    if pid > 0 {
        // Send SIGTERM to the entire process group (-pgid) for graceful GPU/CPU cleanup.
        send_pgid_signal(pid, libc::SIGTERM);
    }
    #[cfg(not(unix))]
    {
        let _ = child.start_kill();
    }

    if tokio::time::timeout(grace, child.wait()).await.is_ok() {
        return;
    }

    #[cfg(unix)]
    if pid > 0 {
        send_pgid_signal(pid, libc::SIGKILL);
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn send_pgid_signal(pgid: u32, sig: libc::c_int) {
    // SAFETY: `pgid` is a valid positive PID of a child spawned with `process_group(0)`,
    // so negating it targets only that isolated child process group.
    unsafe {
        libc::kill(-(pgid as libc::pid_t), sig);
    }
}

/// Serves [`NodeSupervisor`] over a Unix domain socket (`$PIE_HOME/node.sock`).
#[cfg(unix)]
pub async fn serve_unix(
    sock_path: &Path,
    supervisor: NodeSupervisor,
    cancel: CancellationToken,
) -> io::Result<JoinHandle<()>> {
    if let Some(parent) = sock_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if sock_path.exists() {
        let _ = std::fs::remove_file(sock_path);
    }
    let incoming = unix::listen(sock_path, Bincode::default).await?;
    Ok(tokio::spawn(accept_loop(incoming, supervisor, cancel)))
}

/// Serves [`NodeSupervisor`] over TCP (returning the bound socket address + task).
pub async fn serve_tcp(
    listen_addr: &str,
    supervisor: NodeSupervisor,
    cancel: CancellationToken,
) -> io::Result<(SocketAddr, JoinHandle<()>)> {
    let incoming = tcp::listen(listen_addr, Bincode::default).await?;
    let bound = incoming.local_addr();
    let handle = tokio::spawn(accept_loop(incoming, supervisor, cancel));
    Ok((bound, handle))
}

async fn accept_loop<S, T>(incoming: S, server: NodeSupervisor, cancel: CancellationToken)
where
    S: Stream<Item = io::Result<T>> + Send + 'static,
    T: tarpc::Transport<
            tarpc::Response<NodeResponse>,
            tarpc::ClientMessage<NodeRequest>,
        > + Send
        + 'static,
{
    tokio::pin!(incoming);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            conn = incoming.next() => {
                let Some(conn) = conn else { break };
                let transport = match conn {
                    Ok(t) => t,
                    Err(e) => {
                        tracing::warn!(error = %e, "node RPC accept error");
                        continue;
                    }
                };
                let server = server.clone();
                let channel = BaseChannel::with_defaults(transport);
                tokio::spawn(channel.execute(server.serve()).for_each(|fut| async move {
                    tokio::spawn(fut);
                }));
            }
        }
    }
    let _ = future::ready(()).await;
}

/// Thin RPC client to a running `pie node` supervisor.
#[derive(Clone)]
pub struct NodeLink {
    client: NodeClient,
}

impl NodeLink {
    #[cfg(unix)]
    pub async fn dial_unix(sock_path: &Path) -> Result<Self> {
        let transport = unix::connect(sock_path, Bincode::default)
            .await
            .with_context(|| format!("connect to pie node at {}", sock_path.display()))?;
        let client = NodeClient::new(tarpc::client::Config::default(), transport).spawn();
        Ok(Self { client })
    }

    pub async fn dial_tcp(addr: &str) -> Result<Self> {
        let transport = tcp::connect(addr, Bincode::default)
            .await
            .with_context(|| format!("connect to pie node at {addr}"))?;
        let client = NodeClient::new(tarpc::client::Config::default(), transport).spawn();
        Ok(Self { client })
    }

    pub async fn dial(target: &str) -> Result<Self> {
        if let Some(path) = target
            .strip_prefix("unix://")
            .or_else(|| target.strip_prefix("unix:"))
        {
            #[cfg(unix)]
            return Self::dial_unix(Path::new(path)).await;
            #[cfg(not(unix))]
            anyhow::bail!("unix sockets are unsupported on this platform: {path}");
        }
        Self::dial_tcp(target).await
    }

    pub async fn up(&self, req: LaunchModelRequest) -> Result<RunningModel> {
        let mut ctx = tarpc::context::current();
        ctx.deadline = Instant::now() + Duration::from_secs(300);
        self.client
            .up(ctx, req)
            .await
            .context("node RPC `up` transport error")?
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub async fn down(&self, name: impl Into<String>) -> Result<()> {
        let mut ctx = tarpc::context::current();
        ctx.deadline = Instant::now() + Duration::from_secs(30);
        self.client
            .down(ctx, name.into())
            .await
            .context("node RPC `down` transport error")?
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub async fn ps(&self) -> Result<NodeStatus> {
        self.client
            .ps(tarpc::context::current())
            .await
            .context("node RPC `ps` transport error")
    }

    pub async fn set_memory(&self, req: MemoryOverride) -> Result<()> {
        self.client
            .set_memory(tarpc::context::current(), req)
            .await
            .context("node RPC `set_memory` transport error")?
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn supervisor_ps_and_unix_rpc_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("node.sock");
        let sup = NodeSupervisor::new(SupervisorConfig::default_local());
        let cancel = CancellationToken::new();
        let task = serve_unix(&sock, sup.clone(), cancel.clone())
            .await
            .expect("serve unix");

        let link = NodeLink::dial_unix(&sock).await.expect("dial unix");
        let status = link.ps().await.expect("ps");
        assert!(status.models.is_empty());
        assert!(status.memory.total_bytes > 0);

        let err = link.down("nonexistent").await.unwrap_err();
        assert!(err.to_string().contains("no managed model"));

        cancel.cancel();
        let _ = task.await;
    }
}
