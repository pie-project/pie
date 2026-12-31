//! Shared test harness for multi-process distributed integration gates in `tests/`.
//!
//! Provides:
//! - [`ProcessGuard`]: RAII child process wrapper that streams stdout/stderr,
//!   waits for a readiness marker, supports graceful `SIGTERM` shutdown without
//!   raw `unsafe { libc::kill }`, and always kills/reaps on drop (preventing
//!   leaked GPU processes on test panic).
//! - Standards-compliant HTTP/1.1 client helpers backed by `reqwest::Client`.
//! - Correct ECMA-48 CSI [`strip_ansi`] parser.
//! - Shared numerical ([`rel_rmse`], [`argmax`]) and env-var artifact resolution
//!   (`PIE_TEST_CUDA_ZT`, `PIE_REQUIRE_GATES=1`).

#![allow(dead_code)]

use std::io::{BufRead, BufReader};
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

pub const DEFAULT_CUDA_ZT: &str =
    "/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B/qwen3_0p6b.cuda.zt";

pub fn pie_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pie-worker")
}

/// The architecture serving the artifact at `zt`, and its arguments:
/// `PIE_ZT_ARCH` (`qwen3.poem size=0p6b`), else the one [`DEFAULT_CUDA_ZT`]
/// is served by. A `.zt` names no program: the worker states it.
pub fn arch_of(zt: &Path) -> runtime::arch::Arch {
    let stated = std::env::var("PIE_ZT_ARCH").unwrap_or_else(|_| "qwen3.poem size=0p6b".into());
    let mut words = stated.split_whitespace();
    let file = words
        .next()
        .unwrap_or_else(|| panic!("PIE_ZT_ARCH names no architecture for {}", zt.display()));
    let args: Vec<&str> = words.collect();
    let args = runtime::arch::parse_args(&args)
        .unwrap_or_else(|why| panic!("PIE_ZT_ARCH for {}: {why}", zt.display()));
    runtime::arch::Arch::new(file, args)
}

/// The arguments serving the artifact at `zt`: `--arch`, each `-a` of
/// [`arch_of`], `--weights`.
pub fn served_by(zt: &Path) -> Vec<String> {
    let arch = arch_of(zt);
    let mut args = vec!["--arch".to_string(), arch.file.clone()];
    for (key, value) in arch.args.iter() {
        args.push("-a".to_string());
        args.push(format!("{key}={value}"));
    }
    args.push("--weights".to_string());
    args.push(zt.display().to_string());
    args
}

/// A worker's arguments with each artifact among them served by its
/// architecture ([`served_by`]), where they state no
/// `--weights` of their own.
pub fn with_entries(args: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len() + 1);
    let stated = args.contains(&"--weights");
    for &arg in args {
        let path = Path::new(arg);
        if !stated && path.extension().is_some_and(|ext| ext == "zt") && path.is_file() {
            out.extend(served_by(path));
        } else {
            out.push(arg.to_string());
        }
    }
    out
}

/// Writes an isolated stateless `worker.toml` pointing `[runtime] cache_dir`
/// at `cache_dir` (plus any `extra_toml` sections) so concurrent test workers
/// never share or pollute the host user's OS cache directory.
pub fn write_cache_config(cache_dir: &Path, extra_toml: &str) -> PathBuf {
    std::fs::create_dir_all(cache_dir).expect("mkdir cache_dir");
    let cfg_path = cache_dir.join("worker.toml");
    let escaped = cache_dir.display().to_string().replace('\\', "\\\\");
    std::fs::write(
        &cfg_path,
        format!("[runtime]\ncache_dir = \"{escaped}\"\n{extra_toml}"),
    )
    .expect("write stateless worker.toml");
    cfg_path
}

pub fn free_loopback_addr() -> SocketAddr {
    let l = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).expect("bind ephemeral");
    l.local_addr().expect("local addr")
}

/// The artifact a hardware gate serves: the one the environment names in
/// `var`, else `default`. Where there is none, says by name what the gate
/// lacks and answers `None`, for it to be passed over.
///
/// # Panics
///
/// Where `var` names no file, or `PIE_REQUIRE_GATES=1` and there is none.
pub fn gate_zt(var: &str, default: Option<&str>) -> Option<PathBuf> {
    if let Some(named) = std::env::var_os(var).map(PathBuf::from) {
        assert!(
            named.is_file(),
            "{var} names {}, which is no file",
            named.display()
        );
        return Some(named);
    }
    if let Some(default) = default.map(PathBuf::from).filter(|path| path.is_file()) {
        return Some(default);
    }
    let lacks = format!(
        "this gate lacks its artifact: {var} names none{}",
        default.map_or_else(String::new, |path| format!(" and there is no {path}"))
    );
    assert!(
        std::env::var("PIE_REQUIRE_GATES").as_deref() != Ok("1"),
        "PIE_REQUIRE_GATES=1: {lacks}"
    );
    eprintln!("PASSED OVER: {lacks}");
    None
}

pub fn resolve_cuda_zt() -> Option<PathBuf> {
    gate_zt("PIE_TEST_CUDA_ZT", Some(DEFAULT_CUDA_ZT))
}

/// RAII wrapper around a spawned child process that captures stdout/stderr and
/// guarantees termination + reaping even when a test panics.
pub struct ProcessGuard {
    child: Child,
    logs: Arc<Mutex<String>>,
    label: String,
    exited: bool,
}

impl ProcessGuard {
    /// Spawns `cmd` with piped stdout/stderr captured in the background without
    /// waiting for a stdout readiness line (for `--join` followers that retry
    /// dialing the `--rendezvous` leader).
    pub fn spawn_piped(cmd: &mut Command, label: impl Into<String>) -> Self {
        let label = label.into();
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {label}: {e}"));

        let stdout = child.stdout.take().expect("child stdout");
        let stderr = child.stderr.take().expect("child stderr");
        let logs = Arc::new(Mutex::new(String::new()));

        let logs_out = Arc::clone(&logs);
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut line = String::new();
            while let Ok(n) = r.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                {
                    let mut g = logs_out.lock().unwrap();
                    g.push_str("[stdout] ");
                    g.push_str(&line);
                }
                line.clear();
            }
        });

        let logs_err = Arc::clone(&logs);
        std::thread::spawn(move || {
            let mut r = BufReader::new(stderr);
            let mut line = String::new();
            while let Ok(n) = r.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                {
                    let mut g = logs_err.lock().unwrap();
                    g.push_str("[stderr] ");
                    g.push_str(&line);
                }
                line.clear();
            }
        });

        Self {
            child,
            logs,
            label,
            exited: false,
        }
    }

    /// Spawns `cmd` with piped stdout/stderr and waits up to `timeout` for
    /// `marker` to appear on stdout. Kills & reaps the child automatically if
    /// readiness times out.
    pub fn spawn_and_wait(
        cmd: &mut Command,
        marker: &str,
        label: impl Into<String>,
        timeout: Duration,
    ) -> Self {
        let label = label.into();
        let mut child = cmd
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap_or_else(|e| panic!("spawn {label}: {e}"));

        let stdout = child.stdout.take().expect("child stdout");
        let stderr = child.stderr.take().expect("child stderr");
        let logs = Arc::new(Mutex::new(String::new()));
        let (tx, rx) = mpsc::channel::<String>();

        let logs_out = Arc::clone(&logs);
        let needle = marker.to_string();
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut line = String::new();
            while let Ok(n) = r.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                {
                    let mut g = logs_out.lock().unwrap();
                    g.push_str("[stdout] ");
                    g.push_str(&line);
                }
                if line.contains(&needle) {
                    let _ = tx.send(line.clone());
                }
                line.clear();
            }
        });

        let logs_err = Arc::clone(&logs);
        std::thread::spawn(move || {
            let mut r = BufReader::new(stderr);
            let mut line = String::new();
            while let Ok(n) = r.read_line(&mut line) {
                if n == 0 {
                    break;
                }
                {
                    let mut g = logs_err.lock().unwrap();
                    g.push_str("[stderr] ");
                    g.push_str(&line);
                }
                line.clear();
            }
        });

        let guard = Self {
            child,
            logs,
            label: label.clone(),
            exited: false,
        };
        if let Err(e) = rx.recv_timeout(timeout) {
            std::thread::sleep(Duration::from_millis(150));
            let dump = guard.logs_raw();
            drop(guard);
            panic!("{label} did not print `{marker}` ({e:?}); logs:\n{dump}");
        }
        guard
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn logs_raw(&self) -> String {
        self.logs.lock().unwrap().clone()
    }

    pub fn logs_stripped(&self) -> String {
        strip_ansi(&self.logs.lock().unwrap())
    }

    /// Asks the process to stop, as a supervisor does.
    #[cfg(unix)]
    pub fn terminate(&self) {
        let _ = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status();
    }

    /// Sends graceful `SIGTERM` and waits up to `grace`, escalating to `SIGKILL`.
    pub fn stop_graceful(&mut self, grace: Duration) {
        if self.exited {
            return;
        }
        if let Ok(Some(_)) = self.child.try_wait() {
            self.exited = true;
            return;
        }
        #[cfg(unix)]
        {
            let _ = Command::new("kill")
                .args(["-TERM", &self.child.id().to_string()])
                .status();
        }
        #[cfg(not(unix))]
        {
            let _ = grace;
            self.kill_now();
            return;
        }
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                self.exited = true;
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        self.kill_now();
    }

    /// Waits up to `timeout` for the child to exit on its own, returning its
    /// status, or `None` while it still runs.
    pub fn wait_exit(&mut self, timeout: Duration) -> Option<std::process::ExitStatus> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                self.exited = true;
                return Some(status);
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Immediately terminates (`SIGKILL`) and reaps the child process.
    pub fn kill_now(&mut self) {
        if self.exited {
            return;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.exited = true;
    }
}

impl Drop for ProcessGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Ephemeral in-process `pie-controller` + `pie-gateway` cluster for `pie-server`
/// integration tests. Shuts down cleanly on drop.
pub struct TestCluster {
    pub controller_addr: SocketAddr,
    pub gateway_http_addr: SocketAddr,
    pub gateway_worker_addr: SocketAddr,
    stop_tx: Option<mpsc::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl TestCluster {
    /// The controller and gateway each bind port 0 and report the port they
    /// hold: a port picked by binding and closing it first is free only until
    /// another test takes it.
    pub fn start() -> Self {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let any = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));

        let join = std::thread::spawn(move || {
            let _ = rustls::crypto::ring::default_provider().install_default();
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("build TestCluster tokio runtime");
            rt.block_on(async move {
                let ctrl = controller::run(controller::Config {
                    listen: any.to_string(),
                    ..Default::default()
                })
                .await
                .expect("start TestCluster controller");
                let controller_addr: SocketAddr = ctrl
                    .listen_addr()
                    .expect("a served controller has an address")
                    .parse()
                    .expect("the controller's address parses");
                let gw = gateway::run(gateway::Config {
                    listen: any,
                    worker_listen: any,
                    controller: controller_addr.to_string(),
                    ..gateway::Config::default()
                })
                .await
                .expect("start TestCluster gateway");
                let _ = ready_tx.send((controller_addr, gw.listen_addr(), gw.worker_addr()));
                let _ = tokio::task::spawn_blocking(move || stop_rx.recv()).await;
                gw.shutdown().await;
                ctrl.shutdown().await;
            });
        });

        let (controller_addr, gateway_http_addr, gateway_worker_addr) = ready_rx
            .recv_timeout(Duration::from_secs(15))
            .expect("TestCluster ready");

        Self {
            controller_addr,
            gateway_http_addr,
            gateway_worker_addr,
            stop_tx: Some(stop_tx),
            join: Some(join),
        }
    }

    /// Waits up to `timeout` for the gateway's `/_pie/health` to answer 200:
    /// a request can reach a worker, each rank of a coupled `--ep` group
    /// healthy and linked. A worker prints `Cluster runtime ready` before it
    /// dials the gateway, and the gateway hears the controller's table on
    /// its own time, so that line says neither.
    pub fn wait_routable(&self, timeout: Duration) -> Result<(), String> {
        let url = format!("http://{}/_pie/health", self.gateway_http_addr);
        let deadline = Instant::now() + timeout;
        loop {
            let answer = http_runtime().block_on(async {
                let resp = reqwest::get(&url).await.map_err(|e| e.to_string())?;
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if status.is_success() {
                    Ok(())
                } else {
                    Err(format!("{status}: {body}"))
                }
            });
            match answer {
                Ok(()) => return Ok(()),
                Err(e) if Instant::now() >= deadline => {
                    return Err(format!("the gateway routes nothing after {timeout:?}: {e}"));
                }
                Err(_) => std::thread::sleep(Duration::from_millis(20)),
            }
        }
    }
}

impl Drop for TestCluster {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Spawns a `pie-worker --join <leader_addr>` follower process (retrying startup
/// `ECONNREFUSED` automatically until the leader binds `--rendezvous`).
#[allow(clippy::too_many_arguments)]
pub fn spawn_join_follower(
    cache_dir: &Path,
    leader_addr: &str,
    token_file: Option<&Path>,
    engine: &str,
    device: Option<&str>,
    checkpoint: Option<&Path>,
    budget_device: Option<u64>,
    label: &str,
) -> ProcessGuard {
    let cfg_path = write_cache_config(cache_dir, "");
    let mut cmd = Command::new(pie_bin());
    cmd.arg("-c").arg(&cfg_path);
    if let Some(ckpt) = checkpoint {
        cmd.args(with_entries(&[&ckpt.display().to_string()]));
    }
    cmd.args(["--join", leader_addr, "--engine", engine]);
    if let Some(tok) = token_file {
        cmd.args(["--auth-token-file", &tok.display().to_string()]);
    }
    if let Some(dev) = device {
        cmd.args(["--device", dev]);
    }
    if let Some(bytes) = budget_device {
        cmd.args(["--budget-device", &bytes.to_string()]);
    }
    ProcessGuard::spawn_piped(&mut cmd, label)
}

/// Strips ANSI CSI (`ESC [ ... <final>`) and OSC/two-byte escape sequences
/// per ECMA-48 (terminating CSI on final byte `0x40..=0x7E`, not only `'m'`),
/// preserving all non-escape UTF-8 characters intact.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    let _ = chars.next();
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // OSC sequence: terminated by BEL ('\x07') or ST ("ESC \\").
                    let _ = chars.next();
                    let mut prev_esc = false;
                    for ch in chars.by_ref() {
                        if ch == '\x07' || (prev_esc && ch == '\\') {
                            break;
                        }
                        prev_esc = ch == '\x1b';
                    }
                }
                Some(_) => {
                    let _ = chars.next();
                }
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub fn http_runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        let _ = rustls::crypto::ring::default_provider().install_default();
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("build test http tokio runtime")
    })
}

/// Sends a `POST /v1/chat/completions` JSON request using `reqwest::Client` and
/// returns `(http_status_code, response_body_text)`.
pub fn post_chat_raw(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
    timeout: Duration,
) -> Result<(u16, String), String> {
    let payload = serde_json::json!({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false
    });
    let url = format!("http://{addr}/v1/chat/completions");
    let body = serde_json::to_vec(&payload).map_err(|e| format!("encode json: {e}"))?;
    http_runtime().block_on(async move {
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .build()
            .map_err(|e| format!("build reqwest client: {e}"))?;
        let resp = client
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .await
            .map_err(|e| format!("POST {url}: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .await
            .map_err(|e| format!("read response body from {url}: {e}"))?;
        Ok((status, text))
    })
}

/// Sends a chat completion request expecting HTTP 200 and returns
/// `(completion_tokens, combined_reasoning_and_content)`.
pub fn post_chat_completion(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: u32,
) -> Result<(usize, String), String> {
    let (status, body) = post_chat_raw(addr, prompt, max_tokens, Duration::from_secs(240))?;
    if status != 200 {
        return Err(format!("non-200 HTTP response: {status}\n{body}"));
    }
    let val: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("parse json: {e} ({body})"))?;
    let msg = &val["choices"][0]["message"];
    let content = msg["content"].as_str().unwrap_or("");
    let reasoning = msg["reasoning_content"]
        .as_str()
        .or_else(|| msg["reasoning"].as_str())
        .unwrap_or("");
    let tokens = val["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize;
    Ok((tokens, format!("{reasoning}{content}")))
}

/// Issues all `prompts` concurrently against `addr` and returns their outputs in order.
pub fn query_chat_concurrent(
    addr: SocketAddr,
    prompts: &[&str],
    max_tokens: u32,
) -> Result<Vec<(usize, String)>, String> {
    std::thread::scope(|s| {
        let handles: Vec<_> = prompts
            .iter()
            .map(|&p| s.spawn(move || post_chat_completion(addr, p, max_tokens)))
            .collect();
        let mut results = Vec::with_capacity(prompts.len());
        for h in handles {
            results.push(
                h.join()
                    .map_err(|_| "client thread panicked".to_string())??,
            );
        }
        Ok(results)
    })
}

pub fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "logits length mismatch");
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        diff_sq += d * d;
        ref_sq += f64::from(x) * f64::from(x);
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

pub fn bind_tcp_coord(
    bind_addr: SocketAddr,
    comm_id: engine::wire::CommId,
    world_size: u32,
    token: Option<&str>,
) -> (comm::HostCoordinator, String) {
    let mut policy = comm::HandshakePolicy::open_loopback(comm_id, world_size);
    if let Some(tok) = token {
        policy = policy.with_shared_secret("shard-auth", tok);
    }
    let coord = comm::HostCoordinator::bind_tcp(bind_addr, policy, None)
        .unwrap_or_else(|e| panic!("bind HostCoordinator {comm_id:?} on {bind_addr}: {e}"));
    let addr = comm::format_transport_addr(coord.addr());
    (coord, addr)
}

#[allow(clippy::too_many_arguments)]
pub fn comm_channel(
    id: engine::wire::CommId,
    kind: comm::CommGroupKind,
    transport: comm::CommTransportKind,
    world_size: u32,
    local_rank: u32,
    peer_rank: u32,
    address: &str,
    with_auth: bool,
) -> comm::CommChannelConfig {
    comm::CommChannelConfig {
        id,
        kind,
        transport,
        world_size,
        local_rank,
        peers: vec![comm::PeerEndpoint {
            rank: peer_rank,
            node_id: "coord".into(),
            address: address.to_string(),
            device_ordinal: None,
            trunks: Vec::new(),
        }],
        auth: if with_auth {
            comm::CommAuth::SharedSecret {
                token_id: "shard-auth".into(),
            }
        } else {
            comm::CommAuth::None
        },
        topology: comm::CommTopology::Star,
        listen_addr: None,
    }
}

pub fn spawn_serve(
    cache_dir: &Path,
    args: &[&str],
    marker: &str,
    label: &str,
    timeout: Duration,
) -> ProcessGuard {
    let mut cmd = Command::new(pie_bin());
    if !args.iter().any(|a| *a == "-c" || *a == "--config") {
        let cfg_path = write_cache_config(cache_dir, "");
        cmd.arg("-c").arg(&cfg_path);
    }
    cmd.args(with_entries(args));
    ProcessGuard::spawn_and_wait(&mut cmd, marker, label, timeout)
}

pub fn start_tcp_pool(cap_bytes: usize) -> (SocketAddr, mpsc::Sender<()>) {
    let (ready_tx, ready_rx) = mpsc::channel();
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let store = Arc::new(pool::Pool::new(cap_bytes));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let task = tokio::spawn(transport::tcp::serve(listener, store));
            let _ = ready_tx.send(addr);
            let _ = tokio::task::spawn_blocking(move || stop_rx.recv()).await;
            task.abort();
        });
    });
    let pool_addr = ready_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("pool ready");
    (pool_addr, stop_tx)
}

/// Probes the local device profile for `engine` in-process, returning
/// `(device_name, dumped_toml)` when a device answers.
pub fn probe_profile_dump(cache_dir: &Path, engine: &str) -> Option<(String, String)> {
    std::fs::create_dir_all(cache_dir).ok()?;
    server::tp_gate::probe_device_profile(engine, Some(&cache_dir.join("profiles")))
}

/// Writes a minimal `api = 1` user profile override under
/// `<cache_dir>/profiles/<engine>/user/<device_id>.toml` for subprocess baseline runs.
pub fn write_user_profile_override(
    cache_dir: &Path,
    engine: &str,
    device: &str,
    body: &str,
) -> PathBuf {
    let dir = cache_dir.join("profiles").join(engine).join("user");
    std::fs::create_dir_all(&dir).expect("mkdir user profiles");
    let path = dir.join(format!("{}.toml", server::tp_gate::profile_id_of(device)));
    std::fs::write(&path, format!("api = 1\n{body}")).expect("write user profile override");
    path
}

/// Imports a local Safetensors/GGUF snapshot directory into a canonical
/// `.zt` for the program `entry` (a model entry's stem, or its path),
/// in-process: each weight under its canonical name at the dtype the program
/// declares it, served as stored, each quantized weight one object whose
/// type states its format. Every platform lays it out, and each rank cuts
/// its share of it, at load.
pub fn pack_snapshot_to_zt(snap_dir: &Path, entry: &str, out_zt: &Path) {
    let opened = runtime::engine::load::open_source(snap_dir, None).expect("open snapshot source");
    let metadata =
        checkpoint::file::read::parse_metadata(snap_dir).expect("parse snapshot metadata");
    let stem = Path::new(entry)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or(entry)
        .to_string();
    let program = runtime::catalog::open_spec(entry).unwrap_or_else(|why| panic!("{}", why.0));
    let served =
        runtime::catalog::Deployment::of_program(program, &stem, &opened, None, None, 1, 1)
            .unwrap_or_else(|why| panic!("{entry}: {}", why.0));
    let contract = served
        .canonical_contract(&opened)
        .unwrap_or_else(|why| panic!("{entry}: {why}"));
    let declared = served
        .declared_weights()
        .unwrap_or_else(|why| panic!("{entry}: {why}"));
    let program = &served.program().program;
    let driver = program
        .driver(Some(&opened))
        .expect("the importer's `serves`")
        .map(|(file, args)| runtime::arch::Driver {
            file,
            args: serde_json::from_str(&args).expect("a driver's arguments"),
        });
    drop(opened);

    let target = checkpoint::plan::StorageTarget {
        tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
        max_tile_bytes: 64 << 20,
        ..checkpoint::plan::StorageTarget::default()
    };
    let plan = checkpoint::plan::compile(&metadata, &contract, target).expect("compile load plan");
    let host = checkpoint::executor::Execution::new(&plan, snap_dir)
        .run()
        .expect("execute load plan");

    let records = checkpoint::layout::Records::canonical();
    // Its .poem and its driver, as an import names them.
    let file = entry.split('(').next().unwrap_or(entry);
    let file = format!("{}.poem", file.strip_suffix(".poem").unwrap_or(file));
    let pointers = checkpoint::file::serve::Pointers {
        poem: Some(runtime::arch::Arch::new(&file, program.args().clone()).pointer()),
        driver: driver.as_ref().map(runtime::arch::Driver::pointer),
    };
    let mut writer = checkpoint::file::write::Writer::create_serving(out_zt, &pointers, records)
        .expect("create serving zt");

    let name_of = |id: checkpoint::types::TensorId| -> String {
        plan.tensors
            .get(id.0 as usize)
            .filter(|decl| decl.id == id)
            .or_else(|| plan.tensors.iter().find(|decl| decl.id == id))
            .map(|decl| decl.name.clone())
            .expect("attachment tensor id")
    };
    for attachment in &plan.attachments {
        let object = name_of(attachment.tensor);
        let mut planes = vec![object.clone(), name_of(attachment.scale_tensor)];
        if let Some(zero) = attachment.zero_point_tensor {
            planes.push(name_of(zero));
        }
        writer.group(object, planes).expect("group planes");
    }
    let held: std::collections::BTreeSet<&str> =
        plan.tensors.iter().map(|decl| decl.name.as_str()).collect();
    for w in declared.iter().filter(|w| w.dtype.elem().is_none()) {
        let scales = poem::scales_name(&w.name);
        if plan.attachments.iter().any(|a| name_of(a.tensor) == w.name)
            || !held.contains(w.name.as_str())
            || !held.contains(scales.as_str())
        {
            continue;
        }
        let term = ztensor::Term::parse(w.dtype.term()).expect("a format is a type");
        writer
            .group_as(w.name.clone(), [w.name.clone(), scales], Some(term))
            .expect("group planes");
    }

    let tok_path = snap_dir.join("tokenizer.json");
    if tok_path.exists() {
        let canonical = tokenizer::Tokenizer::from_file(&tok_path)
            .expect("read tokenizer.json")
            .to_canonical()
            .expect("canonical tokenizer");
        for (path, bytes) in canonical.objects() {
            writer
                .add_profiled(ztensor::vocab::TOKENIZER, path, bytes)
                .expect("add tokenizer");
        }
    }

    for decl in &plan.tensors {
        if !decl.visibility.is_public() {
            continue;
        }
        let bytes = host
            .tensors
            .get(&decl.name)
            .unwrap_or_else(|| panic!("missing tensor {} in executed plan", decl.name));
        writer.add_tensor(decl, bytes).expect("add tensor");
    }
    writer.finish().expect("finish serving zt");
}
