//! Shared test harness for multi-process distributed integration gates in `tests/`.
//!
//! Provides:
//! - [`ProcessGuard`]: RAII child process wrapper that streams stdout/stderr,
//!   waits for a readiness marker, supports graceful `SIGTERM` shutdown without
//!   raw `unsafe { libc::kill }`, and always kills/reaps on drop (preventing
//!   leaked GPU processes on test panic).
//! - Standards-compliant HTTP/1.1 client helpers backed by `reqwest::Client`.
//! - Correct ECMA-48 CSI [`strip_ansi`] parser.
//! - Shared numerical ([`rel_rmse`], [`argmax`]), env-var artifact resolution
//!   (`PIE_TEST_CUDA_ZT`, `PIE_TEST_QWEN3_SNAPSHOT`, `PIE_REQUIRE_GATES=1`),
//!   and `shard serving live tallies` assertion helpers.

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

/// The architecture the artifact at `zt` was imported for: what a worker
/// serves it by.
pub fn arch_of(zt: &Path) -> runtime::arch::Arch {
    let source = checkpoint::file::serve::source_of(zt)
        .unwrap_or_else(|why| panic!("{}: {why}", zt.display()))
        .unwrap_or_else(|| {
            panic!(
                "{} records no architecture it was imported for: import it again with \
                 `ztensor import --arch <family>.poem`",
                zt.display()
            )
        });
    runtime::arch::Arch::recorded(&source)
}

/// A worker's arguments serving the artifact at `zt`: `--arch`, each `-a`,
/// and `--weights`.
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

/// A worker's arguments with each artifact among them served by the
/// architecture it was imported for ([`served_by`]), where they state no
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

/// Reserves two consecutive ports (`port`, `port + 1`) because `server::link::peer::serve`
/// binds `port` for the peer RPC link and `port + 1` for the bulk listener.
pub fn free_loopback_port_pair() -> SocketAddr {
    for _ in 0..64 {
        let l1 = TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0))).unwrap();
        let addr1 = l1.local_addr().unwrap();
        if let Some(p2) = addr1.port().checked_add(1)
            && TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, p2))).is_ok()
        {
            return addr1;
        }
    }
    panic!("failed to allocate adjacent loopback port pair");
}

/// Resolves the Qwen3-0.6B `.cuda.zt` artifact from `PIE_TEST_CUDA_ZT` or the
/// standard local cache path. Fails closed (panics) when `PIE_REQUIRE_GATES=1`.
pub fn resolve_cuda_zt() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PIE_TEST_CUDA_ZT") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    let default = PathBuf::from(DEFAULT_CUDA_ZT);
    if default.is_file() {
        return Some(default);
    }
    if std::env::var("PIE_REQUIRE_GATES").as_deref() == Ok("1") {
        panic!(
            "PIE_REQUIRE_GATES=1 but Qwen3-0.6B CUDA artifact not found (set PIE_TEST_CUDA_ZT or populate {DEFAULT_CUDA_ZT})"
        );
    }
    None
}

/// Resolves the local HuggingFace Qwen3-0.6B snapshot directory from
/// `PIE_TEST_QWEN3_SNAPSHOT`, `$HF_HOME`, or `$HOME/.cache/huggingface`.
pub fn resolve_qwen3_snapshot() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("PIE_TEST_QWEN3_SNAPSHOT") {
        let p = PathBuf::from(path);
        if p.join("config.json").is_file() {
            return Some(p);
        }
    }
    let mut roots = Vec::new();
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        roots.push(PathBuf::from(hf_home).join("hub/models--Qwen--Qwen3-0.6B/snapshots"));
    }
    if let Ok(home) = std::env::var("HOME") {
        roots.push(
            PathBuf::from(home).join(".cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots"),
        );
    }
    for hub in roots {
        if let Ok(entries) = std::fs::read_dir(&hub) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.join("config.json").is_file() {
                    return Some(p);
                }
            }
        }
    }
    if std::env::var("PIE_REQUIRE_GATES").as_deref() == Ok("1") {
        panic!(
            "PIE_REQUIRE_GATES=1 but Qwen3-0.6B HF snapshot not found (set PIE_TEST_QWEN3_SNAPSHOT)"
        );
    }
    None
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

/// Ephemeral in-process `pie-controller` + `pie-gateway` cluster for `pie serve`
/// integration tests. Shuts down cleanly on drop.
pub struct TestCluster {
    pub controller_addr: SocketAddr,
    pub gateway_http_addr: SocketAddr,
    pub gateway_worker_addr: SocketAddr,
    stop_tx: Option<mpsc::Sender<()>>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl TestCluster {
    pub fn start() -> Self {
        let controller_addr = free_loopback_addr();
        let gateway_http_addr = free_loopback_addr();
        let gateway_worker_addr = free_loopback_addr();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let join = std::thread::spawn(move || {
            let _ = rustls::crypto::ring::default_provider().install_default();
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("build TestCluster tokio runtime");
            rt.block_on(async move {
                let ctrl = controller::run(controller::Config {
                    listen: controller_addr.to_string(),
                    ..Default::default()
                })
                .await
                .expect("start TestCluster controller");
                let gw = gateway::run(gateway::Config {
                    listen: gateway_http_addr,
                    worker_listen: gateway_worker_addr,
                    controller: controller_addr.to_string(),
                })
                .await
                .expect("start TestCluster gateway");
                let _ = ready_tx.send(());
                let _ = tokio::task::spawn_blocking(move || stop_rx.recv()).await;
                gw.shutdown().await;
                ctrl.shutdown().await;
            });
        });

        ready_rx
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

/// Binds an in-process [`server::rendezvous::RendezvousListener`], spawns a
/// `pie-worker --join` child follower process, and returns `(ProcessGuard, Shard)`
/// for low-level `Shard` / `ShardGroup` integration gates.
pub fn spawn_joined_shard(
    cache_dir: &Path,
    token_file: &Path,
    engine: &str,
    device: Option<&str>,
    checkpoint: Option<&Path>,
    seed: Option<u64>,
    label: &str,
) -> (ProcessGuard, shard::Shard) {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let token = std::fs::read_to_string(token_file)
        .expect("read auth token file")
        .trim()
        .to_string();
    let mut listener = server::rendezvous::RendezvousListener::bind(
        SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        Some(token),
    )
    .expect("bind RendezvousListener");
    let leader_addr = listener.local_addr().to_string();

    let extra = match seed {
        Some(s) => format!("[engine]\ntype = \"{engine}\"\nseed = {s}\n"),
        None => String::new(),
    };
    let cfg_path = write_cache_config(cache_dir, &extra);
    let mut cmd = Command::new(pie_bin());
    cmd.arg("-c").arg(&cfg_path);
    if let Some(ckpt) = checkpoint {
        cmd.args(with_entries(&[&ckpt.display().to_string()]));
    }
    cmd.args([
        "--join",
        &leader_addr,
        "--auth-token-file",
        &token_file.display().to_string(),
        "--engine",
        engine,
    ]);
    if let Some(dev) = device {
        cmd.args(["--device", dev]);
    }
    let guard = ProcessGuard::spawn_piped(&mut cmd, label);
    let mut joined = http_runtime()
        .block_on(listener.collect_shards(1, Duration::from_secs(90)))
        .unwrap_or_else(|e| {
            let dump = guard.logs_raw();
            panic!("{label} failed to --join {leader_addr}: {e}\nlogs:\n{dump}");
        });
    assert_eq!(joined.len(), 1);
    (guard, joined.remove(0).shard)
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

pub fn extract_u64_field(line: &str, key: &str) -> Option<u64> {
    let needle = format!("{key}=");
    let pos = line.find(&needle)?;
    let rest = &line[pos + needle.len()..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Validates `shard serving live tallies` lines emitted by `ShardGroup`:
/// at least one tally line and every `(id_token, backend)` pair must be present,
/// no engine `BodyTally::eager_unbodied` / `BodyTally::sealed_declines` warnings
/// may appear, and every emitted stage/rank line must report zero
/// unrecorded/eager/compiled/built_in_fire fires and `fires_folds > 0` (plus
/// `host_syncs=0` when `require_zero_host_syncs` is true).
pub fn assert_live_tallies(
    logs_snapshot: &str,
    required_shards: &[(&str, &str)],
    require_zero_host_syncs: bool,
) -> Vec<String> {
    assert!(
        !logs_snapshot.contains("BodyTally::eager_unbodied")
            && !logs_snapshot.contains("BodyTally::sealed_declines"),
        "engine reported eager_unbodied or sealed_declines warning in logs:\n{logs_snapshot}"
    );
    let mut tally_lines: Vec<String> = logs_snapshot
        .lines()
        .filter(|l| l.contains("shard serving live tallies"))
        .map(str::to_string)
        .collect();
    assert!(
        !tally_lines.is_empty(),
        "missing `shard serving live tallies` line in logs (refusing vacuous pass):\n{logs_snapshot}"
    );
    tally_lines.sort();
    for (id_token, backend) in required_shards {
        let want_backend = format!("backend={backend}");
        assert!(
            tally_lines
                .iter()
                .any(|l| l.contains(id_token) && l.contains(&want_backend)),
            "missing live tallies for ({id_token}, {want_backend}) in logs:\n{logs_snapshot}"
        );
    }
    for line in &tally_lines {
        assert!(
            line.contains("unrecorded=0")
                && line.contains("eager=0")
                && line.contains("compiled=0")
                && line.contains("built_in_fire=0")
                && !line.contains("fires_folds=0 ")
                && (!require_zero_host_syncs || line.contains("host_syncs=0")),
            "serving fire violated live-tally invariants: {line}"
        );
    }
    tally_lines
}

pub fn test_budgets(
    max_lanes: u32,
    max_tokens: u32,
    max_context: u32,
    page_size: u32,
) -> engine::load::Budgets {
    engine::load::Budgets {
        max_lanes,
        max_tokens,
        buckets: Vec::new(),
        max_adapters: 0,
        page_size,
        max_context,
        context_from: Default::default(),
        slots: 0,
        max_patches: None,
        max_images: None,
        max_voxels: None,
        max_clips: None,
    }
}

pub fn test_residency(
    dev_gib: u64,
    dev_kv_mib: u64,
    drop_host_kv: bool,
) -> engine::load::Residency {
    engine::load::Residency {
        device: engine::load::Allowance {
            budget: Some(dev_gib << 30),
        },
        device_kv_budget: Some(dev_kv_mib << 20),
        host_kv_budget: if drop_host_kv {
            None
        } else {
            engine::load::Residency::default().host_kv_budget
        },
        disk_kv_budget: Some(0),
        ..Default::default()
    }
}

pub fn build_load_req(
    ckpt: &Path,
    platform: poem::Platform,
    budgets: engine::load::Budgets,
    residency: engine::load::Residency,
    tp: Option<u32>,
    frames_in_flight: u8,
) -> engine::load::LoadRequest {
    // The artifact's architecture serves it, as `[model] arch` would name it.
    runtime::catalog::clear_program();
    runtime::catalog::serve_program(&arch_of(ckpt), ckpt, Some(platform))
        .unwrap_or_else(|why| panic!("{}: {}", ckpt.display(), why.0));
    let overrides = runtime::engine::load::Overrides {
        tp,
        ..Default::default()
    };
    runtime::engine::load::request(
        &overrides,
        ckpt,
        platform,
        budgets,
        residency,
        0,
        frames_in_flight,
    )
    .expect("build LoadRequest")
}

pub fn single_token_word(loaded: &engine::load::Loaded) -> u64 {
    loaded
        .caps
        .facts
        .table
        .iter()
        .position(|f| format!("{f:?}") == "Builtin(SingleToken)")
        .map_or(0, |bit| 1u64 << bit)
}

pub fn kv_shape_id(loaded: &engine::load::Loaded) -> engine::chunk::ShapeId {
    loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == engine::chunk::SlotRole::State)
        .expect("state shape in loaded caps")
        .id
}

pub fn make_recorded_step(
    kv_shape: engine::chunk::ShapeId,
    tokens: &[u32],
    pos_start: u32,
    pages: &[u32],
    word: u64,
    stated: &engine::StatedSteps,
) -> engine::fire::Step {
    let n = tokens.len() as u32;
    let lane = engine::fire::Lane {
        slot: 0,
        word,
        tokens: tokens.to_vec(),
        positions: (pos_start..pos_start + n).collect(),
        kv: engine::fire::KvDelta {
            held: pos_start,
            folded: pos_start,
            write_end: pos_start + n,
            readable: pos_start,
            set: 0,
        },
        readout: engine::fire::Readout::Last,
        tables: vec![(kv_shape, pages.to_vec())],
        ..engine::fire::Lane::default()
    };
    let mut step = engine::fire::Step {
        lanes: vec![lane],
        ..engine::fire::Step::default()
    };
    let comp = engine::StepComposition::of(&step.lanes);
    let shape = stated
        .shapes
        .fire_shape(&comp)
        .unwrap_or_else(|e| panic!("no recorded rung for {comp}: {e}"));
    assert!(
        !stated.eager.contains(&shape.id),
        "step {comp} matched eager rung {}",
        shape.id
    );
    step.shape = Some(shape);
    step
}

pub trait TestRunner {
    fn alloc_kv(&mut self, pages: &[u32]);
    fn submit_step(&mut self, step: engine::fire::Step) -> Vec<f32>;
}

impl TestRunner for shard::Shard {
    fn alloc_kv(&mut self, pages: &[u32]) {
        self.alloc_pages(engine::wire::PageKind::Kv, pages).unwrap();
    }
    fn submit_step(&mut self, step: engine::fire::Step) -> Vec<f32> {
        let mut ticket = self
            .submit(&engine::fire::FrameSubmission { steps: vec![step] })
            .expect("submit step");
        self.settle_frame(&mut ticket).expect("settle step");
        ticket.steps[0].readouts[0].values.clone()
    }
}

impl TestRunner for shard::group::ShardGroup {
    fn alloc_kv(&mut self, pages: &[u32]) {
        self.alloc_pages(engine::wire::PageKind::Kv, pages).unwrap();
    }
    fn submit_step(&mut self, step: engine::fire::Step) -> Vec<f32> {
        let mut ticket = self
            .submit(&engine::fire::FrameSubmission { steps: vec![step] })
            .expect("submit step");
        self.settle_frame(&mut ticket).expect("settle step");
        ticket.steps[0].readouts[0].values.clone()
    }
}

pub fn submit_recorded_step<R: TestRunner + ?Sized>(
    eng: &mut R,
    step: engine::fire::Step,
) -> Vec<f32> {
    eng.submit_step(step)
}

pub fn run_teacher_forced<R: TestRunner + ?Sized>(
    eng: &mut R,
    loaded: &engine::load::Loaded,
    prompt: &[u32],
    decode_steps: usize,
    page_size: u32,
    teacher_tokens: Option<&[u32]>,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let stated = loaded.caps.steps.clone();
    let decode_word = single_token_word(loaded);
    let kv_shape = kv_shape_id(loaded);
    let num_pages = ((prompt.len() + decode_steps) as u32).div_ceil(page_size);
    let pages: Vec<u32> = (0..num_pages).collect();
    eng.alloc_kv(&pages);

    let mut generated = Vec::with_capacity(decode_steps);
    let mut out = Vec::with_capacity(decode_steps + 1);
    let prefill_pages = (prompt.len() as u32).div_ceil(page_size) as usize;
    let l0 = submit_recorded_step(
        eng,
        make_recorded_step(kv_shape, prompt, 0, &pages[..prefill_pages], 0, &stated),
    );
    let mut next_tok = argmax(&l0);
    generated.push(next_tok);
    out.push(l0);

    for step_idx in 0..decode_steps {
        let tok = teacher_tokens.map_or(next_tok, |ts| ts[step_idx]);
        let pos = (prompt.len() + step_idx) as u32;
        let used = (pos + 1).div_ceil(page_size) as usize;
        let l = submit_recorded_step(
            eng,
            make_recorded_step(kv_shape, &[tok], pos, &pages[..used], decode_word, &stated),
        );
        if step_idx + 1 < decode_steps {
            next_tok = argmax(&l);
            generated.push(next_tok);
        }
        out.push(l);
    }
    (generated, out)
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

pub type PerShardLive = std::collections::BTreeMap<u32, (String, Vec<(String, u64)>)>;

pub fn assert_per_shard_live(
    per: &PerShardLive,
    label: &str,
    min_fires: u64,
    require_zero_host_syncs: bool,
) {
    for (sid, (kind, tallies)) in per {
        let get = |k: &str| tallies.iter().find(|(n, _)| n == k).map_or(0, |(_, v)| *v);
        eprintln!(
            "{label} shard={sid} ({kind}): unrecorded={} eager={} compiled={} built_in_fire={} host_syncs={} fires_folds={}",
            get("unrecorded"),
            get("eager"),
            get("compiled"),
            get("built_in_fire"),
            get("host_syncs"),
            get("fires_folds"),
        );
        assert_eq!(get("unrecorded"), 0, "{label} shard={sid} unrecorded");
        assert_eq!(get("eager"), 0, "{label} shard={sid} eager");
        assert_eq!(get("compiled"), 0, "{label} shard={sid} compiled");
        assert_eq!(get("built_in_fire"), 0, "{label} shard={sid} built_in_fire");
        if require_zero_host_syncs {
            assert_eq!(get("host_syncs"), 0, "{label} shard={sid} host_syncs");
        }
        assert!(
            get("fires_folds") >= min_fires,
            "{label} shard={sid} fires_folds={} < {min_fires}",
            get("fires_folds")
        );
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

/// Imports a local Safetensors/GGUF snapshot directory into a serving `.zt`
/// for the program `entry` (a model entry's stem, or its path), in-process
/// as `ztensor import --arch <entry>.poem` does: the program serves the
/// snapshot as stored, and the artifact states its layout and the
/// architecture it was imported for.
pub fn pack_snapshot_to_zt(
    snap_dir: &Path,
    entry: &str,
    platform: poem_ir::Platform,
    out_zt: &Path,
) {
    let opened = runtime::engine::load::open_source(snap_dir).expect("open snapshot source");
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
    runtime::catalog::serve(served);
    let (deployment, contract) =
        runtime::engine::load::conversion_contract_named(&opened, &metadata, platform, &stem)
            .expect("conversion_contract_named");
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

    let row = runtime::engine::load::deployment(&deployment).expect("deployment row");
    let trace = runtime::engine::load::trace(&deployment, platform).expect("trace");
    let backend_word = format!("{platform:?}").to_lowercase();
    // The entry as `--arch` names it: its path, or an installed one's file.
    let file = if entry.ends_with(".poem") {
        entry.to_string()
    } else {
        format!("{stem}.poem")
    };
    let arch = runtime::arch::Arch::new(&file, poem::Args::new());
    let records = checkpoint::layout::Records::of(&backend_word).with_source(
        arch.file_name(),
        &arch.recorded_args(),
        &row.digest(),
    );
    let mut writer = checkpoint::file::write::Writer::create_serving(
        out_zt,
        &std::collections::BTreeMap::new(),
        records,
    )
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
        let tiled = trace.params.iter().any(|param| {
            param.name == object && param.dtype == checkpoint::types::DType::U4g64tiled
        });
        writer.group(object, planes, tiled).expect("group planes");
    }
    // Each plane's format and role, as `ztensor import` states them: what
    // serves the artifact as stored reads its planes by.
    for param in &trace.params {
        use ztensor::format::plane_of::{PlaneOf, Role};
        let of = |role| PlaneOf {
            format: param.weight_format().spelling().to_string(),
            role,
        };
        for (name, role) in [
            (poem::scales_name(&param.name), Role::Scales),
            (poem::biases_name(&param.name), Role::Biases),
            (poem::global_scales_name(&param.name), Role::GlobalScales),
            (poem::input_scales_name(&param.name), Role::InputScales),
        ] {
            writer.plane_of(name, of(role));
        }
    }
    for param in &trace.params {
        if !trace.params.iter().any(|other| {
            [
                poem::scales_name(&other.name),
                poem::biases_name(&other.name),
                poem::global_scales_name(&other.name),
                poem::input_scales_name(&other.name),
            ]
            .contains(&param.name)
        }) {
            writer.plane_of(
                param.name.clone(),
                ztensor::format::plane_of::PlaneOf {
                    format: param.weight_format().spelling().to_string(),
                    role: ztensor::format::plane_of::Role::Codes,
                },
            );
        }
    }

    let cfg_bytes = std::fs::read(snap_dir.join("config.json")).unwrap_or_else(|_| b"{}".to_vec());
    writer
        .add_meta(checkpoint::file::meta::CONFIG_OBJECT, &cfg_bytes)
        .expect("add config meta");

    let tok_path = snap_dir.join("tokenizer.json");
    if tok_path.exists() {
        let canonical = tokenizer::Tokenizer::from_file(&tok_path)
            .expect("read tokenizer.json")
            .to_canonical()
            .expect("canonical tokenizer");
        for (path, bytes) in canonical.objects() {
            writer.add_meta(path, bytes).expect("add tokenizer meta");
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
    checkpoint::file::serve::Artifact::open(out_zt)
        .expect("open packed zt")
        .check(&backend_word)
        .expect("packed zt is laid out for its backend");
    // The architecture it was imported for serves it as stored, as a worker
    // will.
    runtime::catalog::clear_program();
    runtime::catalog::serve_program(&arch, out_zt, Some(platform))
        .unwrap_or_else(|why| panic!("the packed {}: {}", out_zt.display(), why.0));
    runtime::catalog::clear_program();
}
