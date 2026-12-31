//! What a long-running pie process does at start and stop: the role it boots
//! as, its config file, tracing and `/metrics`, signals, panics, and bounded
//! fatal-fault teardown.

pub mod args;
pub mod paths;
#[cfg(feature = "process")]
pub mod stop;
pub mod ui;
pub mod watch;

pub use args::{GlobalArgs, ModelArgs, config_path, read_config};

#[cfg(feature = "process")]
mod process {
    use std::borrow::Borrow;
    use std::future::Future;
    use std::net::SocketAddr;
    use std::process::ExitCode;
    use std::sync::Once;
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use crate::{GlobalArgs, read_config, stop};

    /// Who a process boots as: its name, version, `/metrics` address, and optional
    /// role-specific Prometheus metrics callback.
    pub struct BootSpec {
        pub name: &'static str,
        pub version: &'static str,
        pub default_metrics_listen: Option<&'static str>,
        pub extra_metrics: Option<fn() -> String>,
    }

    impl BootSpec {
        #[must_use]
        pub fn new(name: &'static str) -> Self {
            Self {
                name,
                version: "0.0.0",
                default_metrics_listen: None,
                extra_metrics: None,
            }
        }

        #[must_use]
        pub fn version(mut self, version: &'static str) -> Self {
            self.version = version;
            self
        }

        #[must_use]
        pub fn extra_metrics(mut self, f: fn() -> String) -> Self {
            self.extra_metrics = Some(f);
            self
        }

        #[must_use]
        pub fn default_metrics_listen(mut self, addr: &'static str) -> Self {
            self.default_metrics_listen = Some(addr);
            self
        }
    }

    pub struct Ctx {
        config: String,
        /// Explicit config file, read again on SIGHUP (when provided).
        path: Option<std::path::PathBuf>,
        name: &'static str,
    }

    impl Ctx {
        #[must_use]
        pub fn config_str(&self) -> &str {
            &self.config
        }

        /// The explicit config file the role read, if any.
        #[must_use]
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
                            Err(e) => {
                                tracing::error!(path = %path.display(), "{name}: SIGHUP: {e}")
                            }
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
            leave_at_the_next_signal(self.name);
            shutdown.await;
            tracing::info!("{}: stopped cleanly", self.name);
            ExitCode::SUCCESS
        }

        /// Runs until either an OS shutdown signal arrives (clean exit 0) or a fatal
        /// shard fault fires (flushes client error frames within `grace` and exits
        /// non-zero so a supervisor warm-restarts the replica, Rev 7 §3.4.3).
        /// `on_signal` answers whether the stop did all it had to.
        pub async fn run_until_signal_or_fault(
            self,
            mut fault_rx: tokio::sync::oneshot::Receiver<String>,
            grace: Duration,
            on_signal: impl Future<Output = bool>,
            on_fault: impl Future<Output = ()>,
        ) -> ExitCode {
            tokio::select! {
                _ = wait_for_signal() => {
                    tracing::info!("{}: shutdown signal received, draining", self.name);
                    leave_at_the_next_signal(self.name);
                    tokio::select! {
                        whole = on_signal => {
                            if whole {
                                tracing::info!("{}: stopped cleanly", self.name);
                                ExitCode::SUCCESS
                            } else {
                                // What still writes may never return, and an
                                // ordinary exit would wait for it.
                                tracing::error!("{}: stopped, not all of it written", self.name);
                                crate::watch::told();
                                stop::exit_now(1)
                            }
                        }
                        Ok(reason) = &mut fault_rx => {
                            stop::exit_after_fatal_fault(self.name, &reason, grace, async {}).await
                        }
                    }
                }
                res = &mut fault_rx => {
                    let reason = res.unwrap_or_else(|_| "fatal shard fault".into());
                    stop::exit_after_fatal_fault(self.name, &reason, grace, on_fault).await
                }
            }
        }
    }

    /// Initializes tracing and the panic hook for a one-shot CLI subcommand or daemon.
    pub fn init_observability(log_level: &str) {
        init_tracing(log_level);
        install_panic_hook();
    }

    pub fn init(spec: BootSpec, global: impl Borrow<GlobalArgs>) -> Result<Ctx> {
        let global = global.borrow();
        init_observability(&global.log_level);
        #[cfg(unix)]
        raise_open_files();

        let (config, path) = read_config(global)?;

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
            spawn_metrics(
                addr,
                Instant::now(),
                spec.name,
                spec.version,
                spec.extra_metrics,
            )?;
        }

        banner(spec.name, spec.version, metrics_addr);

        Ok(Ctx {
            config,
            path,
            name: spec.name,
        })
    }

    /// Raises this process's soft limit of open files to its hard one: every
    /// client takes a file, and a stock Mac's soft limit is 256.
    #[cfg(unix)]
    #[allow(unsafe_code)]
    fn raise_open_files() {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: getrlimit writes the struct it is handed.
        if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit) } != 0 {
            return;
        }
        let from = limit.rlim_cur;
        let most = limit.rlim_max;
        #[cfg(target_os = "macos")]
        let most = most.min(files_per_process().unwrap_or(most));
        if from >= most {
            return;
        }
        limit.rlim_cur = most;
        // SAFETY: setrlimit reads the struct it is handed.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raw const limit) } == 0 {
            tracing::debug!(from, to = most, "the limit of open files is raised");
        } else {
            let error = std::io::Error::last_os_error();
            tracing::debug!(from, to = most, %error, "the limit of open files stays");
        }
    }

    /// `kern.maxfilesperproc`, past which macOS refuses a soft limit whatever
    /// the hard one says.
    #[cfg(target_os = "macos")]
    #[allow(unsafe_code)]
    fn files_per_process() -> Option<libc::rlim_t> {
        let mut most: libc::c_int = 0;
        let mut size = size_of::<libc::c_int>();
        // SAFETY: the sysctl writes an int, `size` bytes of room.
        let read = unsafe {
            libc::sysctlbyname(
                c"kern.maxfilesperproc".as_ptr(),
                (&raw mut most).cast(),
                &raw mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        (read == 0).then(|| libc::rlim_t::try_from(most).ok())?
    }

    const QUIET: [(&str, tracing_subscriber::filter::LevelFilter); 2] = [
        ("naga", tracing_subscriber::filter::LevelFilter::WARN),
        ("tarpc", tracing_subscriber::filter::LevelFilter::INFO),
    ];

    /// The tracing filter for `level`: `RUST_LOG` when it is set, as it says;
    /// otherwise `level` with [`QUIET`]'s targets held down.
    #[must_use]
    pub fn log_filter(level: &str) -> tracing_subscriber::EnvFilter {
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(quieted(level)))
    }

    fn quieted(filter: &str) -> String {
        use tracing_subscriber::filter::LevelFilter;

        let directives: Vec<&str> = filter
            .split(',')
            .map(str::trim)
            .filter(|d| !d.is_empty())
            .collect();
        let target_of = |directive: &str| -> Option<String> {
            let head = directive.split(['[', '=']).next().unwrap_or("");
            let names_a_target = directive.contains('=') || directive.contains('[');
            (names_a_target || head.parse::<LevelFilter>().is_err()).then(|| head.trim().to_owned())
        };
        let base = directives
            .iter()
            .rev()
            .filter(|d| target_of(d).is_none())
            .find_map(|d| d.parse::<LevelFilter>().ok())
            .unwrap_or(LevelFilter::OFF);
        let named = |target: &str| {
            directives.iter().filter_map(|d| target_of(d)).any(|t| {
                t == target
                    || t.starts_with(&format!("{target}::"))
                    || target.starts_with(&format!("{t}::"))
            })
        };
        QUIET
            .iter()
            .filter(|(target, at)| *at < base && !named(target))
            .fold(filter.to_owned(), |filter, (target, at)| {
                format!("{filter},{target}={}", at.to_string().to_lowercase())
            })
    }

    fn init_tracing(log_level: &str) {
        let filter = log_filter(log_level);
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
        extra: Option<fn() -> String>,
    ) -> Result<()> {
        let std_listener = std::net::TcpListener::bind(addr)
            .with_context(|| format!("bind /metrics on {addr}"))?;
        std_listener
            .set_nonblocking(true)
            .context("set /metrics listener non-blocking")?;
        let listener = TcpListener::from_std(std_listener).context("adopt /metrics listener")?;
        tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((sock, _)) => {
                        tokio::spawn(handle_scrape(sock, start, component, version, extra));
                    }
                    Err(e) => tracing::warn!("/metrics accept error: {e}"),
                }
            }
        });
        Ok(())
    }

    async fn handle_scrape(
        mut sock: TcpStream,
        start: Instant,
        component: &str,
        version: &str,
        extra: Option<fn() -> String>,
    ) {
        let _ = tokio::time::timeout(Duration::from_secs(5), async {
            let mut buf = [0u8; 1024];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let resp = if req.starts_with("GET /metrics") {
                let body = render(start, component, version, extra);
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/plain; version=0.0.4\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            } else {
                "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                    .to_string()
            };
            let _ = sock.write_all(resp.as_bytes()).await;
        })
        .await;
    }

    fn render(
        start: Instant,
        component: &str,
        version: &str,
        extra: Option<fn() -> String>,
    ) -> String {
        let uptime = start.elapsed().as_secs_f64();
        let tail = extra.map_or_else(String::new, |f| f());
        format!(
            "# HELP pie_build_info Build/identity info (always 1).\n\
         # TYPE pie_build_info gauge\n\
         pie_build_info{{component=\"{component}\",version=\"{version}\"}} 1\n\
         # HELP pie_uptime_seconds Seconds since process start.\n\
         # TYPE pie_uptime_seconds gauge\n\
         pie_uptime_seconds {uptime}\n{tail}"
        )
    }

    fn install_panic_hook() {
        static HOOK_ONCE: Once = Once::new();
        HOOK_ONCE.call_once(|| {
            let default = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                tracing::error!("panic: {info}");
                default(info);
            }));
        });
    }

    fn banner(name: &str, version: &str, metrics: Option<SocketAddr>) {
        eprintln!("pie-{name} {version}");
        if let Some(addr) = metrics {
            tracing::info!("/metrics serving on http://{addr}/metrics");
        }
    }

    /// A second signal asks the process to leave as it is: at once, with
    /// 128 and the signal's number, as a shell tells a death by it.
    fn leave_at_the_next_signal(name: &'static str) {
        tokio::spawn(async move {
            let signal = wait_for_signal().await;
            tracing::warn!("{name}: a second signal: leaving at once");
            crate::watch::told();
            stop::exit_now(128 + signal);
        });
    }

    /// The next signal that asks the process to stop, by its number.
    async fn wait_for_signal() -> i32 {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigint = signal(SignalKind::interrupt()).ok();
            let mut sigterm = signal(SignalKind::terminate()).ok();
            let recv_int = async {
                match sigint.as_mut() {
                    Some(s) => {
                        s.recv().await;
                    }
                    None => std::future::pending().await,
                }
            };
            let recv_term = async {
                match sigterm.as_mut() {
                    Some(s) => {
                        s.recv().await;
                    }
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                () = recv_int => {
                    tracing::info!("received SIGINT");
                    2
                }
                () = recv_term => {
                    tracing::info!("received SIGTERM");
                    15
                }
            }
        }
        #[cfg(not(unix))]
        {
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
            }
            2
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[cfg(unix)]
        #[test]
        #[allow(unsafe_code)]
        fn the_soft_limit_of_open_files_is_raised() {
            let soft = |to: Option<libc::rlim_t>| {
                let mut limit = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                // SAFETY: both calls are handed a whole struct.
                unsafe {
                    assert_eq!(libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit), 0);
                    if let Some(to) = to {
                        limit.rlim_cur = to;
                        assert_eq!(libc::setrlimit(libc::RLIMIT_NOFILE, &raw const limit), 0);
                    }
                }
                limit.rlim_cur
            };
            soft(Some(256));
            raise_open_files();
            assert!(soft(None) > 256);
        }

        #[test]
        fn a_named_config_is_read_and_a_missing_one_refused() {
            let tmp = tempfile::tempdir().unwrap();
            let path = tmp.path().join("daemon.toml");
            std::fs::write(&path, "key = 1\n").unwrap();
            let present = GlobalArgs {
                config: Some(path),
                log_level: "info".into(),
                metrics_listen: None,
            };
            assert_eq!(read_config(&present).unwrap().0, "key = 1\n");

            let missing = GlobalArgs {
                config: Some(tmp.path().join("missing.toml")),
                log_level: "info".into(),
                metrics_listen: None,
            };
            assert!(read_config(&missing).is_err());

            let cli_only = GlobalArgs::default();
            assert_eq!(read_config(&cli_only).unwrap(), (String::new(), None));
        }
    }
}

#[cfg(feature = "process")]
pub use process::{BootSpec, Ctx, init, init_observability, log_filter};
