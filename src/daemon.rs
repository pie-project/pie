//! What a long-running pie process does at start and stop: the role it boots
//! as, its config file, tracing and `/metrics`, signals and panics.

use std::future::Future;
use std::net::SocketAddr;
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use crate::args::{GlobalArgs, Origin, config_path};

/// Who a process boots as: its name, version, and `/metrics` address.
pub struct BootSpec {
    pub name: &'static str,
    pub version: &'static str,
    pub default_metrics_listen: Option<&'static str>,
}

impl BootSpec {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            version: "0.0.0",
            default_metrics_listen: None,
        }
    }

    pub fn version(mut self, version: &'static str) -> Self {
        self.version = version;
        self
    }

    fn default_metrics_listen(mut self, addr: &'static str) -> Self {
        self.default_metrics_listen = Some(addr);
        self
    }

    pub fn pool() -> Self {
        Self::new("pool").default_metrics_listen("127.0.0.1:9100")
    }

    pub fn gateway() -> Self {
        Self::new("gateway").default_metrics_listen("127.0.0.1:9101")
    }

    pub fn controller() -> Self {
        Self::new("controller").default_metrics_listen("127.0.0.1:9102")
    }

    pub fn node() -> Self {
        Self::new("node")
    }

    pub fn pie() -> Self {
        Self::new("pie")
    }
}

pub struct Ctx {
    config: String,
    /// Explicit config file, read again on SIGHUP (when provided).
    path: Option<std::path::PathBuf>,
    name: &'static str,
}

impl Ctx {
    pub fn config_str(&self) -> &str {
        &self.config
    }

    /// The explicit config file the role read, if any.
    pub fn config_path(&self) -> Option<&std::path::Path> {
        self.path.as_deref()
    }

    /// Calls `reload` with the config file read anew on every SIGHUP, for
    /// as long as the process runs (no-op if booted purely from CLI flags).
    pub fn on_hangup<F, Fut>(&self, reload: F)
    where
        F: Fn(String) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send,
    {
        let Some(path) = self.path.clone() else {
            return;
        };
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let name = self.name;
            let mut hangups = match signal(SignalKind::hangup()) {
                Ok(hangups) => hangups,
                Err(e) => {
                    tracing::error!("install SIGHUP handler: {e}");
                    return;
                }
            };
            tokio::spawn(async move {
                while hangups.recv().await.is_some() {
                    tracing::info!(path = %path.display(), "{name}: SIGHUP, reading the config again");
                    match std::fs::read_to_string(&path) {
                        Ok(config) => reload(config).await,
                        Err(e) => tracing::error!(path = %path.display(), "{name}: SIGHUP: {e}"),
                    }
                }
            });
        }
        #[cfg(not(unix))]
        let _ = (path, reload);
    }

    pub async fn run_until_signal(self, shutdown: impl Future<Output = ()>) -> ExitCode {
        wait_for_signal().await;
        tracing::info!("{}: shutdown signal received, draining", self.name);
        shutdown.await;
        tracing::info!("{}: stopped cleanly", self.name);
        ExitCode::SUCCESS
    }

    /// Runs until either an OS shutdown signal arrives (clean exit 0) or a fatal
    /// shard fault fires (flushes client error frames within `DRAIN_GRACE` and
    /// exits non-zero so a supervisor warm-restarts the replica, Rev 7 §3.4.3).
    pub async fn run_until_signal_or_fault(
        self,
        mut fault_rx: tokio::sync::oneshot::Receiver<String>,
        on_signal: impl Future<Output = ()>,
        on_fault: impl Future<Output = ()>,
    ) -> ExitCode {
        tokio::select! {
            () = wait_for_signal() => {
                tracing::info!("{}: shutdown signal received, draining", self.name);
                on_signal.await;
                tracing::info!("{}: stopped cleanly", self.name);
                ExitCode::SUCCESS
            }
            res = &mut fault_rx => {
                let reason = res.unwrap_or_else(|_| "fatal shard fault".into());
                exit_after_fatal_fault(self.name, &reason, server::DRAIN_GRACE, on_fault).await
            }
        }
    }
}

/// After a fatal shard fault: runs `flush` (drain the client error frames,
/// shut down) for at most `grace`, then ends the process non-zero at once:
/// 1 when the flush finished, 2 when the grace ran out. It never returns,
/// because what would run after it cannot be trusted to finish: a lane wedged
/// in a driver call (a CUDA graph launch parked on a dead peer's flag) makes
/// the scheduler's drop join that lane forever, so neither the destructors
/// nor the runtime's shutdown may stand between the fault and the exit. The
/// grace is kept by an OS thread, not an async timer: the teardown can block
/// its thread inside a poll (that same drop), and no timer fires past that.
pub async fn exit_after_fatal_fault(
    name: &str,
    reason: &str,
    grace: std::time::Duration,
    flush: impl Future<Output = ()>,
) -> ! {
    tracing::error!(
        reason = %reason,
        grace_ms = grace.as_millis() as u64,
        "{name}: fatal shard fault; flushing client error frames and exiting non-zero for supervisor warm restart"
    );
    let owner = name.to_string();
    let watchdog = std::thread::Builder::new()
        .name("pie-fault-exit".to_string())
        .spawn(move || {
            std::thread::sleep(grace);
            tracing::error!("{owner}: fatal-fault teardown exceeded its grace; exiting 2");
            node::stop::exit_now(2)
        });
    if watchdog.is_err() {
        // No thread to keep the grace: do not risk a teardown that may wedge.
        tracing::error!("{name}: no grace watchdog; exiting 2 without a flush");
        node::stop::exit_now(2);
    }
    flush.await;
    tracing::error!("{name}: fatal shard fault: error frames flushed; exiting 1");
    node::stop::exit_now(1)
}

fn init_observability(log_level: &str) {
    init_tracing(log_level);
    install_panic_hook();
    install_crypto_provider();
}

fn install_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// What a one-shot command (`pie config`, `pie doctor`, ...) sets up: tracing,
/// the panic hook and rustls.
pub fn init_command(global: &GlobalArgs) {
    init_observability(&global.log_level);
    runtime::catalog::install(&crate::paths::models_dir());
}

pub fn init(spec: BootSpec, global: GlobalArgs) -> Result<Ctx> {
    init_observability(&global.log_level);
    runtime::catalog::install(&crate::paths::models_dir());

    let (config, path) = read_config(&global)?;

    let metrics_addr: Option<SocketAddr> = match global
        .metrics_listen
        .as_deref()
        .or(spec.default_metrics_listen)
    {
        Some(s) => Some(
            s.parse()
                .with_context(|| format!("parsing metrics address {s:?}"))?,
        ),
        None => None,
    };

    if let Some(addr) = metrics_addr {
        spawn_metrics(addr, Instant::now(), spec.name, spec.version)?;
    }

    banner(spec.name, spec.version, metrics_addr);

    Ok(Ctx {
        config,
        path,
        name: spec.name,
    })
}

/// Reads an explicitly named config file (`--config` or `$PIE_CONFIG`), or
/// returns empty text when booting purely from CLI flags.
fn read_config(global: &GlobalArgs) -> Result<(String, Option<std::path::PathBuf>)> {
    let Some((path, origin)) = config_path(global) else {
        return Ok((String::new(), None));
    };
    let text = std::fs::read_to_string(&path).with_context(|| match origin {
        Origin::Flag => format!("reading --config {}", path.display()),
        Origin::Env => format!("reading $PIE_CONFIG {}", path.display()),
    })?;
    Ok((text, Some(path)))
}

fn init_tracing(log_level: &str) {
    let filter = runtime::bootstrap::log_filter(log_level);
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

fn spawn_metrics(
    addr: SocketAddr,
    start: Instant,
    component: &'static str,
    version: &'static str,
) -> Result<()> {
    let std_listener =
        std::net::TcpListener::bind(addr).with_context(|| format!("bind /metrics on {addr}"))?;
    std_listener
        .set_nonblocking(true)
        .context("set /metrics listener non-blocking")?;
    let listener = TcpListener::from_std(std_listener).context("adopt /metrics listener")?;
    tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((sock, _)) => {
                    tokio::spawn(handle_scrape(sock, start, component, version));
                }
                Err(e) => tracing::warn!("/metrics accept error: {e}"),
            }
        }
    });
    Ok(())
}

async fn handle_scrape(mut sock: TcpStream, start: Instant, component: &str, version: &str) {
    let mut buf = [0u8; 1024];
    let n = sock.read(&mut buf).await.unwrap_or(0);
    let req = String::from_utf8_lossy(&buf[..n]);
    let resp = if req.starts_with("GET /metrics") {
        let body = render(start, component, version);
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/plain; version=0.0.4\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        )
    } else {
        "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string()
    };
    let _ = sock.write_all(resp.as_bytes()).await;
}

fn render(start: Instant, component: &str, version: &str) -> String {
    let uptime = start.elapsed().as_secs_f64();
    format!(
        "# HELP pie_build_info Build/identity info (always 1).\n\
         # TYPE pie_build_info gauge\n\
         pie_build_info{{component=\"{component}\",version=\"{version}\"}} 1\n\
         # HELP pie_uptime_seconds Seconds since process start.\n\
         # TYPE pie_uptime_seconds gauge\n\
         pie_uptime_seconds {uptime}\n\
         # HELP pie_kv_cached_from_below_tokens_total Prompt tokens served from cached KV brought back up from the host or disk tier.\n\
         # TYPE pie_kv_cached_from_below_tokens_total counter\n\
         pie_kv_cached_from_below_tokens_total {below}\n{rows}{waiting}",
        below = runtime::store::CACHED_FROM_BELOW_TOKENS.load(std::sync::atomic::Ordering::Relaxed),
        rows = policy_rows(),
        waiting = runtime::store::waiting::metrics(),
    )
}

/// The worker policy's rows the port enacted, and those it passed over, by column.
fn policy_rows() -> String {
    let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
    let mut out = String::from(
        "# HELP pie_plex_rows_enacted_total Worker policy rows the port enacted (set or cleared), by column.\n\
         # TYPE pie_plex_rows_enacted_total counter\n",
    );
    for (column, count) in runtime::policy::COLUMNS
        .iter()
        .zip(&runtime::policy::ROWS_ENACTED)
    {
        out += &format!(
            "pie_plex_rows_enacted_total{{column=\"{column}\"}} {}\n",
            load(count)
        );
    }
    out += "# HELP pie_plex_rows_passed_over_total Worker policy rows whose key named no process this worker could hold, by column.\n\
            # TYPE pie_plex_rows_passed_over_total counter\n";
    for (column, count) in runtime::policy::COLUMNS
        .iter()
        .zip(&runtime::policy::ROWS_PASSED_OVER)
    {
        out += &format!(
            "pie_plex_rows_passed_over_total{{column=\"{column}\"}} {}\n",
            load(count)
        );
    }
    out
}

fn install_panic_hook() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        tracing::error!("panic: {info}");
        default(info);
    }));
}

fn banner(name: &str, version: &str, metrics: Option<SocketAddr>) {
    eprintln!("pie-{name} {version}");
    if let Some(addr) = metrics {
        tracing::info!("/metrics serving on http://{addr}/metrics");
    }
}

async fn wait_for_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigint = match signal(SignalKind::interrupt()) {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("install SIGINT handler: {e}");
                return;
            }
        };
        let mut sigterm = match signal(SignalKind::terminate()) {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("install SIGTERM handler: {e}");
                return;
            }
        };
        tokio::select! {
            _ = sigint.recv() => tracing::info!("received SIGINT"),
            _ = sigterm.recv() => tracing::info!("received SIGTERM"),
        }
    }
    #[cfg(not(unix))]
    {
        // Another pie process asks for a drain through the stop event (the
        // stand-in for SIGTERM); a console sends Ctrl-C or Ctrl-Break.
        #[cfg(windows)]
        let ctrl_break = async {
            match tokio::signal::windows::ctrl_break() {
                Ok(mut s) => {
                    s.recv().await;
                }
                Err(_) => std::future::pending().await,
            }
        };
        #[cfg(not(windows))]
        let ctrl_break = std::future::pending::<()>();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => tracing::info!("received Ctrl-C"),
            () = ctrl_break => tracing::info!("received Ctrl-Break"),
            () = node::stop::stop_requested() => tracing::info!("received a stop request"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_role_names_its_config_and_metrics() {
        assert_eq!(BootSpec::pool().name, "pool");
        assert!(BootSpec::pool().default_metrics_listen.is_some());
        assert_eq!(BootSpec::gateway().name, "gateway");
        assert_eq!(BootSpec::controller().name, "controller");
        assert_eq!(BootSpec::node().name, "node");
        assert_eq!(BootSpec::pie().name, "pie");
        assert!(BootSpec::pie().default_metrics_listen.is_none());
        assert_eq!(BootSpec::gateway().version("1.2.3").version, "1.2.3");
    }

    #[test]
    fn a_named_config_is_read_and_a_missing_one_refused() {
        let path = std::env::temp_dir().join(format!("pie-daemon-{}.toml", std::process::id()));
        std::fs::write(&path, "key = 1\n").unwrap();
        let present = GlobalArgs {
            config: Some(path.to_string_lossy().into_owned()),
            log_level: "info".into(),
            metrics_listen: None,
        };
        assert_eq!(read_config(&present).unwrap().0, "key = 1\n");
        std::fs::remove_file(&path).ok();

        let missing = GlobalArgs {
            config: Some("/nonexistent/pie-daemon-missing.toml".into()),
            log_level: "info".into(),
            metrics_listen: None,
        };
        assert!(read_config(&missing).is_err());

        let cli_only = GlobalArgs {
            config: None,
            log_level: "info".into(),
            metrics_listen: None,
        };
        assert_eq!(read_config(&cli_only).unwrap(), (String::new(), None));
    }
}
