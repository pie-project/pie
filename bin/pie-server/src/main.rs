//! Single-machine all-in-one Pie daemon (`pie-server`).
//!
//! Runs `controller::run`, `gateway::run`, and `server::run_mesh` together
//! in-process on one Tokio runtime with zero child-process spawning and zero
//! duplicated serving logic.

use std::net::{Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, anyhow};
use clap::Parser;
use daemon::ui;
use fabric::control::Role;
use server::cli::{self, CommonOverrides};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-server",
    version,
    about = "Single-machine all-in-one Pie server daemon (controller + gateway + worker in-process)"
)]
struct Cli {
    #[command(flatten)]
    global: daemon::GlobalArgs,

    #[command(flatten)]
    model: daemon::ModelArgs,

    /// Client HTTP/WebSocket listen address (`host:port`, default `127.0.0.1:8080`).
    #[arg(long, value_name = "ADDR")]
    listen: Option<SocketAddr>,

    /// Engine kind (`cuda`, `metal`, `vulkan`, `wgpu`, `cpu`, ...).
    #[arg(long, value_name = "ENGINE")]
    engine: Option<String>,

    /// Device(s) to bind (repeatable, e.g. `--device cuda:0`).
    #[arg(long = "device", value_name = "DEV")]
    devices: Vec<String>,

    /// Maximum sequence context length.
    #[arg(long, value_name = "TOKENS")]
    max_context: Option<u32>,

    /// Engine diagnostics word list (`--diag tier-trace,...`).
    #[arg(long, value_name = "WORDS")]
    diag: Option<String>,

    /// Skip device timing measurements at load (`[engine] measure = false`).
    #[arg(long)]
    no_measure: bool,

    /// Disable custom kernel packs and run on the Reference Floor (`PIE_NO_KERNELS=1`).
    #[arg(long)]
    no_kernels: bool,

    /// Device memory budget (`6GiB`, or bytes), overriding `[engine.memory] budget_device`.
    #[arg(long, value_name = "SIZE", value_parser = cli::byte_size)]
    budget_device: Option<u64>,

    /// Pinned host KV budget (`6GiB`, or bytes), overriding `[engine.memory] budget_host`.
    #[arg(long, value_name = "SIZE", value_parser = cli::byte_size)]
    budget_host: Option<u64>,

    /// Yield ratio (`0.0..=1.0`), overriding `[engine.memory] yield`.
    #[arg(long = "yield", value_name = "RATIO")]
    yield_ratio: Option<f32>,
}

impl Cli {
    fn common_overrides(&self) -> CommonOverrides {
        CommonOverrides {
            weights: self.model.weights.clone(),
            arch: self.model.arch.clone(),
            args: self.model.args.clone(),
            driver: self.model.driver.clone(),
            listen: self.listen,
            engine: self.engine.clone(),
            devices: self.devices.clone(),
            max_context: self.max_context,
            no_measure: self.no_measure,
            diag: self.diag.clone(),
            budget_device: self.budget_device,
            budget_host: self.budget_host,
            yield_ratio: self.yield_ratio,
        }
    }
}

fn main() -> ExitCode {
    #[cfg(feature = "rocm")]
    {
        if let Some(code) = server::region_compiler::main_if_asked() {
            return code;
        }
        server::region_compiler::register();
    }
    // `--help` and `--version` print and exit here, unwatched.
    let parsed = Cli::parse();
    // A server that dies says why: its watch logs how, and what it ran last.
    if let Some(end) = daemon::watch::watch("server", cli::watched_memory) {
        return ExitCode::from(end.code());
    }
    match run_sync(parsed) {
        Ok(code) => code,
        Err(error) => {
            ui::report_error(&error);
            cli::exit_status(&error)
        }
    }
}

fn build_config(
    raw_config: &str,
    config_path: Option<&Path>,
    common: &CommonOverrides,
) -> Result<server::Config> {
    let cfg = cli::build_base_config(
        raw_config,
        config_path,
        common,
        "`pie-server` requires `--weights <model.zt>` or `--config <path>`",
    )?;
    cfg.validate()?;
    Ok(cfg)
}

fn run_sync(parsed: Cli) -> Result<ExitCode> {
    if parsed.no_kernels {
        cli::enable_no_kernels();
    }
    cli::set_static_memory_floor(parsed.budget_device, parsed.yield_ratio)?;
    cli::install_process_globals();

    let common = parsed.common_overrides();
    let (raw_config, config_path) = daemon::read_config(&parsed.global)?;
    let cfg = build_config(&raw_config, config_path.as_deref(), &common)?;
    let rt = cli::build_tokio_runtime(cfg.server.worker_threads)?;
    let serve = run_async(parsed.global, common, cfg);
    daemon::stop::run(&rt, serve, server::device_ended, cli::exit_code)
}

async fn run_async(
    global: daemon::GlobalArgs,
    common: CommonOverrides,
    mut cfg: server::Config,
) -> Result<ExitCode> {
    let ctx = daemon::init(
        daemon::BootSpec::new("server")
            .version(env!("CARGO_PKG_VERSION"))
            .extra_metrics(cli::worker_metrics),
        global,
    )?;

    let client_listen = cfg.server.listen;

    // 1. In-process control plane on ephemeral loopback port.
    let ctrl = controller::run(controller::Config {
        listen: "127.0.0.1:0".to_string(),
        ..Default::default()
    })
    .await?;
    let ctrl_addr = ctrl
        .listen_addr()
        .ok_or_else(|| anyhow!("in-process controller reported no listen address"))?
        .to_string();

    // 2. Bind client-facing gateway socket and register worker listener with
    //    `ctrl_addr`, holding external HTTP/WS accept until the worker is ready.
    let control_link = match fabric::control::ControllerLink::dial_with_retry(
        &ctrl_addr,
        fabric::control::STARTUP_DIAL_TIMEOUT,
    )
    .await
    {
        Ok(link) => link,
        Err(err) => {
            ctrl.shutdown().await;
            return Err(err);
        }
    };
    let gw_bound = match gateway::bind(
        gateway::Config {
            listen: client_listen,
            worker_listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            controller: ctrl_addr.clone(),
            advertise: None,
            max_upload: cfg.server.max_upload.as_bytes() as usize,
            beat: gateway::Beat::default(),
        },
        control_link,
    )
    .await
    {
        Ok(gw) => gw,
        Err(err) => {
            ctrl.shutdown().await;
            return Err(err);
        }
    };
    let bound_client_addr = gw_bound.listen_addr();

    // 3. In-process model worker connected to `ctrl_addr` and `gw_bound.worker_addr()`.
    cfg.server.listen = bound_client_addr;
    cfg.cluster.controller = ctrl_addr;
    cfg.cluster.gateways = vec![gw_bound.worker_addr().to_string()];
    cfg.cluster.role = Role::Decode;

    let (fault_tx, fault_rx) = tokio::sync::oneshot::channel::<String>();
    let fault_tx = Arc::new(Mutex::new(Some(fault_tx)));
    let _fault_guard = server::on_fatal_shard_fault(Arc::new(move |reason| {
        if let Some(tx) = fault_tx.lock().ok().and_then(|mut g| g.take()) {
            let _ = tx.send(reason);
        }
    }));

    let drain = Duration::from(cfg.server.drain);
    let worker = match server::run_mesh(cfg, None).await {
        Ok(w) => w,
        Err(err) => {
            drop(gw_bound);
            ctrl.shutdown().await;
            return Err(err);
        }
    };

    let gw = gw_bound.into_handle();
    tracing::info!(listen = %bound_client_addr, "pie-server ready");
    println!("✓ Pie server ready at http://{bound_client_addr}");

    if let Some(path) = ctx.config_path().map(Path::to_path_buf) {
        ctx.on_hangup(move |raw_config| {
            let path = path.clone();
            let common = common.clone();
            async move {
                let parsed = match build_config(&raw_config, Some(&path), &common) {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::error!(
                            "SIGHUP: the config does not parse, so the worker policy stands: {e:#}"
                        );
                        return;
                    }
                };
                if let Err(e) = server::reload_policy(&parsed).await {
                    tracing::error!("SIGHUP: {e:#}");
                }
            }
        });
    }

    let handles = Arc::new(tokio::sync::Mutex::new(Some((worker, gw, ctrl))));
    let h_sig = Arc::clone(&handles);
    let h_flt = Arc::clone(&handles);

    Ok(ctx
        .run_until_signal_or_fault(
            fault_rx,
            server::DRAIN_GRACE,
            async move {
                let Some((w, g, c)) = h_sig.lock().await.take() else {
                    return true;
                };
                w.drain(drain).await;
                let written = w.finish_writes().await;
                daemon::stop::tear_down(
                    "server",
                    daemon::stop::TEARDOWN,
                    move || server::WorkerHandle::leaving(written),
                    |stage| async move {
                        stage.at("the engine and its device");
                        w.shutdown().await;
                        stage.at("the gateway's connections");
                        g.shutdown_within(Duration::from_secs(1)).await;
                        stage.at("the controller");
                        c.shutdown().await;
                    },
                )
                .await;
                written
            },
            async move {
                if let Some((mut w, g, c)) = h_flt.lock().await.take() {
                    w.disconnect_control_plane().await;
                    w.shutdown().await;
                    g.shutdown_within(Duration::from_secs(3)).await;
                    c.shutdown().await;
                }
            },
        )
        .await)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_config_synthesizes_and_applies_overrides() {
        let common = CommonOverrides {
            weights: Some("/tmp/qwen3.zt".into()),
            listen: Some("127.0.0.1:18080".parse().unwrap()),
            engine: Some("cpu".into()),
            devices: vec!["cpu:0".into()],
            max_context: Some(2048),
            no_measure: true,
            budget_device: Some(2 << 30),
            ..Default::default()
        };
        let cfg = build_config("", None, &common).expect("valid config");
        assert_eq!(cfg.server.listen, "127.0.0.1:18080".parse().unwrap());
        assert_eq!(cfg.model.weights, "/tmp/qwen3.zt");
        assert_eq!(cfg.model.name, "qwen3");
        assert_eq!(cfg.engine.max_context, Some(2048));
        assert!(!cfg.engine.measure);
    }

    #[test]
    fn a_size_flag_reads_units_or_bytes() {
        let budget = |size| {
            Cli::try_parse_from(["pie-server", "--budget-device", size]).map(|c| c.budget_device)
        };
        assert_eq!(budget("6GiB").unwrap(), Some(6 << 30));
        assert_eq!(budget("6442450944").unwrap(), Some(6 << 30));
        assert!(budget("6GB").is_err());
    }

    #[test]
    fn build_config_requires_weights_or_config_file() {
        let err = build_config("", None, &CommonOverrides::default()).unwrap_err();
        assert!(
            err.to_string()
                .contains("requires `--weights <model.zt>` or `--config <path>`"),
            "{err}"
        );
    }

    #[test]
    fn an_arch_its_args_and_weights_serve_a_program() {
        let cli = Cli::try_parse_from([
            "pie-server",
            "--arch",
            "qwen35.poem",
            "-a",
            "size=d0p8b",
            "--arg",
            "layers=2",
            "-a",
            "vision=false",
            "--weights",
            "/tmp/qwen35-0.8b.zt",
            "--driver",
            "chatml.wasm",
        ])
        .unwrap();
        let cfg = build_config("", None, &cli.common_overrides()).expect("valid config");
        assert_eq!(cfg.model.weights, "/tmp/qwen35-0.8b.zt");
        assert_eq!(cfg.model.name, "qwen35");
        let arch = cfg.model.stated().unwrap();
        assert_eq!(arch.file, "qwen35.poem");
        assert_eq!(arch.args.to_string(), "layers=2 size=d0p8b vision=false");
        assert_eq!(cfg.routes["/"].driver(), "chatml.wasm");
        // `-a` and `--driver` win over the file's; its other keys and
        // routes stand.
        let cli = Cli::try_parse_from([
            "pie-server",
            "--weights",
            "m.zt",
            "-a",
            "size=4b",
            "--driver",
            "./mine.wasm",
        ])
        .unwrap();
        let file = "[model]\nname = \"mine\"\nweights = \"x.zt\"\narch = \"qwen35.poem\"\n\
                    args = { size = \"d0p8b\", kv_dtype = \"e4m3\" }\n\
                    [routes]\n\"/\" = \"chatml.wasm\"\n\"/v1/embeddings\" = \"embed.wasm\"\n";
        let cfg = build_config(file, None, &cli.common_overrides()).expect("valid config");
        assert_eq!(cfg.model.weights, "m.zt");
        assert_eq!(cfg.model.name, "mine");
        assert_eq!(
            cfg.model.stated().unwrap().args.to_string(),
            "kv_dtype=e4m3 size=4b"
        );
        assert_eq!(cfg.routes["/"].driver(), "./mine.wasm");
        assert_eq!(cfg.routes["/v1/embeddings"].driver(), "embed.wasm");
        // A malformed or repeated argument is refused.
        for bad in [["-a", "size"], ["-a", "=4b"]] {
            let cli =
                Cli::try_parse_from(["pie-server", "--weights", "m.zt", bad[0], bad[1]]).unwrap();
            assert!(build_config("", None, &cli.common_overrides()).is_err());
        }
        // The positional forms are gone.
        assert!(Cli::try_parse_from(["pie-server", "qwen35(size=d0p8b)", "/tmp/w"]).is_err());
    }
}
