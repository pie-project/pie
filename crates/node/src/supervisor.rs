//! Bare-metal `NodeSupervisor` implementing [`fabric::supervisor::Node`] over Unix
//! domain socket or TCP.

use std::collections::BTreeMap;
use std::io;
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
#[cfg(unix)]
use std::path::Path;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use fabric::supervisor::{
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
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::process::{Child, Command};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::pressure::{
    ProcessTreeSnapshot, read_host_memory_with_snapshot, read_process_tree_rss_bytes,
};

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

fn running_summary(
    name: String,
    req: &LaunchModelRequest,
    pid: u32,
    listen_addr: String,
    rss_bytes: u64,
    uptime_secs: u64,
) -> RunningModel {
    RunningModel {
        name,
        source: req.source.clone(),
        engine: req.engine.clone(),
        pids: vec![pid],
        listen_addr,
        dp: req.dp.max(1),
        ep: req.ep.max(1),
        pp: req.pp.max(1),
        tp: req.tp.max(1),
        budget_device_bytes: req.budget_device_bytes,
        yield_ratio: req.yield_ratio,
        rss_bytes,
        uptime_secs,
    }
}

enum ModelSlot {
    /// Reserved by an in-flight `up_impl` call to prevent concurrent duplicate launches.
    Starting,
    Running(Box<ManagedModel>),
}

struct SupervisorInner {
    config: SupervisorConfig,
    models: BTreeMap<String, ModelSlot>,
}

/// RAII guard that releases a [`ModelSlot::Starting`] reservation if `up_impl`
/// fails or its future is cancelled mid-startup.
struct StartingGuard {
    inner: Arc<Mutex<SupervisorInner>>,
    name: Option<String>,
}

impl StartingGuard {
    fn defuse(mut self) {
        self.name = None;
    }
}

impl Drop for StartingGuard {
    fn drop(&mut self) {
        if let Some(name) = self.name.take() {
            let mut guard = self.inner.lock().unwrap();
            if matches!(guard.models.get(&name), Some(ModelSlot::Starting)) {
                guard.models.remove(&name);
            }
        }
    }
}

/// Manages multiple model processes on one host and serves [`fabric::supervisor::Node`].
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
            })),
        }
    }

    /// Gracefully stops and reaps every managed model process.
    pub async fn shutdown_all(&self) {
        let names: Vec<String> = {
            let guard = self.inner.lock().unwrap();
            guard
                .models
                .iter()
                .filter(|(_, slot)| matches!(slot, ModelSlot::Running(_)))
                .map(|(k, _)| k.clone())
                .collect()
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
        validate_yield_ratio(req.yield_ratio)?;
        let (pie_bin, startup_timeout) = {
            let mut guard = self.inner.lock().unwrap();
            reap_exited_locked(&mut guard);
            if guard.models.contains_key(&name) {
                return Err(format!(
                    "managed model `{name}` is already running or starting"
                ));
            }
            guard.models.insert(name.clone(), ModelSlot::Starting);
            (guard.config.pie_bin.clone(), guard.config.startup_timeout)
        };
        let reservation = StartingGuard {
            inner: Arc::clone(&self.inner),
            name: Some(name.clone()),
        };

        let listen_addr = match &req.listen {
            Some(addr) if !addr.trim().is_empty() => addr.trim().to_string(),
            _ => allocate_ephemeral_loopback_addr()
                .map_err(|e| format!("allocate loopback port for `{name}`: {e}"))?,
        };

        let mut cmd = Command::new(&pie_bin);
        cmd.args([
            "serve",
            &req.source,
            "--listen",
            &listen_addr,
            "--engine",
            &req.engine,
        ]);
        for dev in &req.devices {
            cmd.args(["--device", dev]);
        }
        for (flag, val) in [
            ("--dp", req.dp),
            ("--ep", req.ep),
            ("--pp", req.pp),
            ("--tp", req.tp),
        ] {
            if val > 1 {
                cmd.arg(flag).arg(val.to_string());
            }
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
        cmd.process_group(0);

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn `{}` for `{name}`: {e}", pie_bin.display()))?;
        let pid = child.id().unwrap_or(0);
        crate::watchdog::adopt_child(pid);

        if let Err(err) = wait_for_ready(&mut child, &listen_addr, startup_timeout).await {
            terminate_child_group(&mut child, pid, Duration::from_secs(2)).await;
            return Err(format!("model `{name}` failed to start: {err}"));
        }

        let rss_bytes = tokio::task::spawn_blocking(move || read_process_tree_rss_bytes(&[pid]))
            .await
            .unwrap_or(0);
        let started_at = Instant::now();
        let summary = running_summary(name.clone(), &req, pid, listen_addr.clone(), rss_bytes, 0);
        {
            let mut guard = self.inner.lock().unwrap();
            guard.models.insert(
                name,
                ModelSlot::Running(Box::new(ManagedModel {
                    req,
                    child,
                    pid,
                    listen_addr,
                    started_at,
                })),
            );
        }
        reservation.defuse();
        Ok(summary)
    }

    async fn down_impl(&self, name: &str) -> Result<(), String> {
        let (mut managed, grace) = {
            let mut guard = self.inner.lock().unwrap();
            let grace = guard.config.shutdown_grace;
            match guard.models.get(name) {
                Some(ModelSlot::Starting) => {
                    return Err(format!("managed model `{name}` is still starting"));
                }
                None => return Err(format!("no managed model named `{name}`")),
                Some(ModelSlot::Running(_)) => {}
            }
            let Some(ModelSlot::Running(m)) = guard.models.remove(name) else {
                unreachable!("checked above");
            };
            (m, grace)
        };
        terminate_child_group(&mut managed.child, managed.pid, grace).await;
        Ok(())
    }

    async fn ps_impl(&self) -> NodeStatus {
        let (node_id, hostname, entries): (NodeId, String, Vec<(u32, RunningModel)>) = {
            let mut guard = self.inner.lock().unwrap();
            reap_exited_locked(&mut guard);
            let entries = guard
                .models
                .iter()
                .filter_map(|(name, slot)| {
                    let ModelSlot::Running(m) = slot else {
                        return None;
                    };
                    Some((
                        m.pid,
                        running_summary(
                            name.clone(),
                            &m.req,
                            m.pid,
                            m.listen_addr.clone(),
                            0,
                            m.started_at.elapsed().as_secs(),
                        ),
                    ))
                })
                .collect();
            (guard.config.node_id, guard.config.hostname.clone(), entries)
        };

        // Perform a single host process-tree & memory snapshot off the async executor.
        let (models, memory) = tokio::task::spawn_blocking(move || {
            let snap = ProcessTreeSnapshot::capture();
            let pids: Vec<u32> = entries.iter().map(|(pid, _)| *pid).collect();
            let memory = read_host_memory_with_snapshot(&pids, &snap);
            let models = entries
                .into_iter()
                .map(|(pid, mut summary)| {
                    summary.rss_bytes = snap.tree_rss_bytes(&[pid]);
                    summary
                })
                .collect();
            (models, memory)
        })
        .await
        .unwrap_or_default();

        NodeStatus {
            node_id,
            hostname,
            models,
            memory,
        }
    }

    async fn set_memory_impl(&self, req: MemoryOverride) -> Result<(), String> {
        validate_yield_ratio(req.yield_ratio)?;
        let listen_addr = {
            let mut guard = self.inner.lock().unwrap();
            reap_exited_locked(&mut guard);
            match guard.models.get_mut(&req.name) {
                Some(ModelSlot::Running(m)) => {
                    m.req.budget_device_bytes = req.device_bytes;
                    m.req.yield_ratio = req.yield_ratio;
                    m.listen_addr.clone()
                }
                Some(ModelSlot::Starting) => {
                    return Err(format!("managed model `{}` is still starting", req.name));
                }
                None => return Err(format!("unknown managed model `{}`", req.name)),
            }
        };
        let shard = match req.scope {
            fabric::control::BudgetScope::Shard(id) => Some(id),
            _ => None,
        };
        push_live_memory_budget(&listen_addr, shard, req.device_bytes, req.yield_ratio)
            .await
            .map_err(|e| {
                format!(
                    "push live memory budget to `{}` ({listen_addr}): {e}",
                    req.name
                )
            })
    }
}

fn validate_yield_ratio(ratio: f32) -> Result<(), String> {
    if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio) {
        return Err(format!(
            "`yield_ratio` must be a finite value in 0.0..=1.0, got {ratio}"
        ));
    }
    Ok(())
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
    for (name, slot) in &mut guard.models {
        if let ModelSlot::Running(m) = slot
            && let Ok(Some(_status)) = m.child.try_wait()
        {
            exited.push(name.clone());
        }
    }
    for name in &exited {
        guard.models.remove(name);
    }
}

fn allocate_ephemeral_loopback_addr() -> io::Result<String> {
    let listener = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))?;
    Ok(listener.local_addr()?.to_string())
}

/// Pushes a live `memory-budget` override to a running managed child `pie serve`
/// gateway (`POST /v1/policy/memory-budget`), which forwards `WorkerControl::memory_budgets`
/// to the live runtime's `VmTracker` (`ShardMutation::UpdateBudget`).
async fn push_live_memory_budget(
    listen_addr: &str,
    shard: Option<u32>,
    device_bytes: Option<u64>,
    yield_ratio: f32,
) -> io::Result<()> {
    if !yield_ratio.is_finite() || !(0.0..=1.0).contains(&yield_ratio) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid yield_ratio {yield_ratio}"),
        ));
    }
    let body = serde_json::json!({
        "shard": shard,
        "device_bytes": device_bytes,
        "yield_ratio": yield_ratio,
        "lease_ms": 60_000u64,
    })
    .to_string();
    let req = format!(
        "POST /v1/policy/memory-budget HTTP/1.1\r\nHost: {listen_addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stream = tokio::time::timeout(Duration::from_secs(5), TcpStream::connect(listen_addr))
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "connect timed out"))??;
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(5), reader.read_line(&mut status_line))
        .await
        .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "response status timed out"))??;
    if n == 0 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "empty HTTP response from memory-budget endpoint",
        ));
    }
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&code) {
        return Err(io::Error::other(format!(
            "memory-budget endpoint returned HTTP status `{}`",
            status_line.trim()
        )));
    }
    Ok(())
}

async fn probe_models_ready(listen_addr: &str, attempt_timeout: Duration) -> bool {
    let Ok(Ok(mut stream)) =
        tokio::time::timeout(attempt_timeout, TcpStream::connect(listen_addr)).await
    else {
        return false;
    };
    let req =
        format!("GET /v1/models HTTP/1.1\r\nHost: {listen_addr}\r\nConnection: close\r\n\r\n");
    if tokio::time::timeout(attempt_timeout, stream.write_all(req.as_bytes()))
        .await
        .ok()
        .and_then(Result::ok)
        .is_none()
    {
        return false;
    }
    let _ = stream.flush().await;
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let deadline = Instant::now() + attempt_timeout;
    while buf.len() < 64 * 1024 {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        match tokio::time::timeout(rem, tokio::io::AsyncReadExt::read(&mut stream, &mut chunk))
            .await
        {
            Ok(Ok(0)) => break,
            Ok(Ok(n)) => buf.extend_from_slice(&chunk[..n]),
            _ => return false,
        }
    }
    let Ok(text) = std::str::from_utf8(&buf) else {
        return false;
    };
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    let status_code = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    if !(200..300).contains(&status_code) {
        return false;
    }
    let trimmed = body.trim();
    let json_body = if head
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        // Minimal single-chunk/multi-chunk HTTP/1.1 decoder for `/v1/models`.
        let mut out = String::new();
        let mut rest = trimmed;
        while let Some((len_hex, after_len)) = rest.split_once("\r\n") {
            let Ok(sz) = usize::from_str_radix(len_hex.trim(), 16) else {
                return false;
            };
            if sz == 0 {
                break;
            }
            if after_len.len() < sz {
                return false;
            }
            out.push_str(&after_len[..sz]);
            rest = after_len[sz..]
                .strip_prefix("\r\n")
                .unwrap_or(&after_len[sz..]);
        }
        out
    } else {
        trimmed.to_string()
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&json_body) else {
        return false;
    };
    val.get("data")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|models| !models.is_empty())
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
        let remaining = timeout.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            break;
        }
        let attempt = remaining.min(Duration::from_millis(500));
        if probe_models_ready(listen_addr, attempt).await {
            return Ok(());
        }
        let sleep_for = timeout
            .saturating_sub(start.elapsed())
            .min(Duration::from_millis(100));
        if !sleep_for.is_zero() {
            tokio::time::sleep(sleep_for).await;
        }
    }
    Err(format!(
        "timed out waiting for model readiness at http://{listen_addr}/v1/models after {timeout:?}"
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
    if pid > 0 {
        // The stop event: the child drains as on SIGTERM.
        crate::stop::request_stop(pid);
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
        if tokio::net::UnixStream::connect(sock_path).await.is_ok() {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                format!(
                    "node socket {} is already served by a live daemon",
                    sock_path.display()
                ),
            ));
        }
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
    T: tarpc::Transport<tarpc::Response<NodeResponse>, tarpc::ClientMessage<NodeRequest>>
        + Send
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

    /// The `Node` RPC over TCP: the transport `pie node` serves on every
    /// platform without Unix sockets (Windows).
    #[tokio::test]
    async fn supervisor_ps_and_tcp_rpc_roundtrip() {
        let sup = NodeSupervisor::new(SupervisorConfig::default_local());
        let cancel = CancellationToken::new();
        let (bound, task) = serve_tcp("127.0.0.1:0", sup.clone(), cancel.clone())
            .await
            .expect("serve tcp");

        let link = NodeLink::dial(&bound.to_string()).await.expect("dial tcp");
        let status = link.ps().await.expect("ps");
        assert!(status.models.is_empty());
        assert!(status.memory.total_bytes > 0);

        let err = link.down("nonexistent").await.unwrap_err();
        assert!(err.to_string().contains("no managed model"));

        cancel.cancel();
        let _ = task.await;
    }

    #[cfg(unix)]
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

    #[cfg(unix)]
    #[tokio::test]
    async fn serve_unix_refuses_to_unlink_live_daemon_socket() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("live.sock");
        let sup = NodeSupervisor::new(SupervisorConfig::default_local());
        let cancel = CancellationToken::new();
        let task = serve_unix(&sock, sup.clone(), cancel.clone())
            .await
            .expect("first serve_unix");

        let err = serve_unix(&sock, sup.clone(), cancel.clone())
            .await
            .expect_err("second serve_unix must fail with AddrInUse");
        assert_eq!(err.kind(), io::ErrorKind::AddrInUse);

        cancel.cancel();
        let _ = task.await;
    }

    #[tokio::test]
    async fn up_impl_rejects_concurrent_launch_while_starting() {
        let sup = NodeSupervisor::new(SupervisorConfig::default_local());
        {
            let mut guard = sup.inner.lock().unwrap();
            guard.models.insert("dup".into(), ModelSlot::Starting);
        }
        let err = sup
            .up_impl(LaunchModelRequest {
                name: "dup".into(),
                source: "dummy".into(),
                engine: "cpu".into(),
                devices: Vec::new(),
                dp: 1,
                ep: 1,
                pp: 1,
                tp: 1,
                budget_device_bytes: None,
                yield_ratio: 0.5,
                listen: None,
                max_context: None,
                no_measure: true,
            })
            .await
            .expect_err("concurrent up on reserved name must fail");
        assert!(err.contains("already running or starting"), "{err}");
    }

    #[tokio::test]
    async fn push_live_memory_budget_rejects_nan_and_non_2xx_http() {
        let nan_err = push_live_memory_budget("127.0.0.1:1", None, None, f32::NAN)
            .await
            .expect_err("NaN yield_ratio must be rejected");
        assert_eq!(nan_err.kind(), io::ErrorKind::InvalidInput);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 512];
            let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut buf).await;
            let _ = sock
                .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n")
                .await;
        });
        let err = push_live_memory_budget(&addr, Some(0), Some(1024), 0.5)
            .await
            .expect_err("500 response must fail");
        assert!(err.to_string().contains("500"), "{err}");
        let _ = srv.await;
    }

    #[tokio::test]
    async fn wait_for_ready_waits_for_loaded_model_not_just_tcp_accept() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Spawn a mock gateway TCP listener that accepts immediately (like
        // `gateway::bind` before model load finishes):
        //   1st probe -> 503 Service Unavailable (no worker yet)
        //   2nd probe -> 200 OK with empty model list (`data: []`)
        //   3rd probe -> 200 OK with a loaded model (`data: [{"id":"qwen3"}]`)
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let srv = tokio::spawn(async move {
            for attempt in 0..3 {
                let (mut sock, _) = listener.accept().await.unwrap();
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut req_buf = [0u8; 512];
                let _ = tokio::io::AsyncReadExt::read(&mut sock, &mut req_buf).await;
                let resp = match attempt {
                    0 => {
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    }
                    1 => {
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 27\r\nConnection: close\r\n\r\n{\"object\":\"list\",\"data\":[]}"
                    }
                    _ => {
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 41\r\nConnection: close\r\n\r\n{\"object\":\"list\",\"data\":[{\"id\":\"qwen3\"}]}"
                    }
                };
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });

        #[cfg(unix)]
        let mut child = Command::new("sleep").arg("10").spawn().unwrap();
        #[cfg(windows)]
        let mut child = Command::new("cmd")
            .args(["/C", "timeout /T 10 /NOBREAK"])
            .spawn()
            .unwrap();

        let res = wait_for_ready(&mut child, &addr, Duration::from_secs(5)).await;
        let _ = child.kill().await;
        let _ = child.wait().await;
        let _ = srv.await;

        assert!(
            res.is_ok(),
            "wait_for_ready must succeed once model is listed: {res:?}"
        );
        assert_eq!(
            hits.load(Ordering::SeqCst),
            3,
            "wait_for_ready must not return on TCP accept, 503, or empty model list"
        );
    }
}
