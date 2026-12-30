//! Cluster model worker daemon (`pie-worker`).
//!
//! Connects to `pie-controller` and `pie-gateway` to serve a single-device
//! model replica or a multi-process `--rendezvous` / `--join` TP/PP/EP mesh.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::Parser;
use daemon::ui;
use fabric::control::Role;
use server::cli::{self, CommonOverrides};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug, Clone)]
#[command(
    name = "pie-worker",
    version,
    about = "Cluster model worker daemon for Pie (`--rendezvous` / `--join` for TP, PP, and EP meshes)"
)]
struct Cli {
    #[command(flatten)]
    global: daemon::GlobalArgs,

    #[command(flatten)]
    model: daemon::ModelArgs,

    /// Worker address advertised to `pie-controller` (`host:port`, default `127.0.0.1:8080`).
    #[arg(long, value_name = "ADDR")]
    listen: Option<SocketAddr>,

    /// Engine kind (`cuda`, `cpu`, `metal`, `vulkan`, `wgpu`, ...).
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

    /// Expert-parallel coupled rank count (`E >= 1`, atomic `EpGroup` fault domain).
    #[arg(long, value_name = "E")]
    ep: Option<u32>,

    /// Pipeline-parallel stage count (`P >= 1`), overriding `[engine] pipeline_parallel_size`.
    #[arg(long, value_name = "P")]
    pp: Option<u32>,

    /// Tensor-parallel rank count (`T >= 1`), overriding `[engine] tensor_parallel_size`.
    #[arg(long, value_name = "T")]
    tp: Option<u32>,

    /// Bind a TLS 1.3 pull-rendezvous listener (`host:port`) as the mesh leader and wait for
    /// `(E * P * T - 1)` followers to `--join`.
    #[arg(long, value_name = "ADDR", conflicts_with = "join")]
    rendezvous: Option<SocketAddr>,

    /// Join a mesh leader's `--rendezvous` address (`host:port`) as a shard or EP runtime follower.
    #[arg(long, value_name = "ADDR", conflicts_with = "rendezvous")]
    join: Option<String>,

    /// Shared-secret bearer token file authenticating `--rendezvous` / `--join` peers.
    #[arg(long, value_name = "PATH")]
    auth_token_file: Option<PathBuf>,

    /// Device memory budget (`6GiB`, or bytes), overriding `[engine.memory] budget_device`.
    #[arg(long, value_name = "SIZE", value_parser = cli::byte_size)]
    budget_device: Option<u64>,

    /// Pinned host KV budget (`6GiB`, or bytes), overriding `[engine.memory] budget_host`.
    #[arg(long, value_name = "SIZE", value_parser = cli::byte_size)]
    budget_host: Option<u64>,

    /// Yield ratio (`0.0..=1.0`), overriding `[engine.memory] yield`.
    #[arg(long = "yield", value_name = "RATIO")]
    yield_ratio: Option<f32>,

    /// `pie-controller` RPC address (`host:port` or `unix:/path`; defaults to `[cluster].controller` = `127.0.0.1:7000`).
    #[arg(long, value_name = "ADDR")]
    controller: Option<String>,

    /// Pinned gateway worker endpoint(s) to dial in addition to controller-discovered gateways.
    #[arg(long = "gateway", value_name = "ADDR")]
    gateways: Vec<String>,

    /// Cluster role (`decode`, `prefill`; defaults to `[cluster].role` = `decode`).
    #[arg(long, value_name = "ROLE")]
    role: Option<Role>,

    /// Peer-prefill RPC listen address (`host:port`) for disaggregated P/D workers.
    #[arg(long, value_name = "ADDR")]
    offload_listen: Option<String>,

    /// Minimum uncached prompt suffix tokens to offload to a `Role::Prefill` worker.
    #[arg(long, value_name = "TOKENS")]
    offload_min_tokens: Option<usize>,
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
    let args = Cli::parse();
    // A worker that dies says why: its watch logs how, and what it ran last.
    if let Some(end) = daemon::watch::watch("worker", cli::watched_memory) {
        return ExitCode::from(end.code());
    }
    match run_sync(args) {
        Ok(code) => code,
        Err(error) => {
            ui::report_error(&error);
            cli::exit_status(&error)
        }
    }
}

fn build_worker_config(
    raw_config: &str,
    config_path: Option<&Path>,
    args: &Cli,
) -> Result<server::Config> {
    let common = args.common_overrides();
    let mut cfg = cli::build_base_config(
        raw_config,
        config_path,
        &common,
        "`pie-worker` requires `--weights <model.zt>`, `--config <path>`, or `--join <leader_addr>`",
    )?;
    apply_worker_fields(&mut cfg, args);
    cfg.validate()?;
    Ok(cfg)
}

fn run_sync(args: Cli) -> Result<ExitCode> {
    if args.no_kernels {
        cli::enable_no_kernels();
    }
    if args.ep == Some(0) || args.pp == Some(0) || args.tp == Some(0) {
        bail!("`--ep`, `--pp`, and `--tp` must be >= 1");
    }
    cli::set_static_memory_floor(args.budget_device, args.yield_ratio)?;
    cli::install_process_globals();

    let (raw_config, config_path) = daemon::read_config(&args.global)?;
    if let Some(leader_addr) = args.join.clone() {
        let follower_doc: FollowerConfigFile = if !raw_config.trim().is_empty() {
            toml::from_str(&raw_config).context("parse follower `--config` TOML")?
        } else {
            FollowerConfigFile::default()
        };
        let worker_threads = follower_doc
            .server
            .worker_threads
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, usize::from));
        let rt = cli::build_tokio_runtime(worker_threads)?;
        let serve = async move {
            let ctx = daemon::init(
                daemon::BootSpec::new("worker")
                    .version(env!("CARGO_PKG_VERSION"))
                    .extra_metrics(cli::worker_metrics),
                args.global.clone(),
            )?;
            serve_join(ctx, &args, follower_doc, &leader_addr).await
        };
        return daemon::stop::run(&rt, serve, server::device_ended, cli::exit_code);
    }

    let cfg = build_worker_config(&raw_config, config_path.as_deref(), &args)?;
    let rt = cli::build_tokio_runtime(cfg.server.worker_threads)?;
    let serve = run_leader_or_single(args, cfg);
    daemon::stop::run(&rt, serve, server::device_ended, cli::exit_code)
}

async fn run_leader_or_single(args: Cli, cfg: server::Config) -> Result<ExitCode> {
    let ctx = daemon::init(
        daemon::BootSpec::new("worker")
            .version(env!("CARGO_PKG_VERSION"))
            .extra_metrics(cli::worker_metrics),
        args.global.clone(),
    )?;

    let mesh = if let Some(bind_addr) = args.rendezvous {
        let ep = cfg.engine.expert_parallel_size.max(1);
        let pp = cfg.engine.pipeline_parallel_size.max(1);
        let tp = if cfg.engine.tensor_parallel_size == 0 {
            u32::try_from(cfg.engine.device.len().max(1)).unwrap_or(1)
        } else {
            cfg.engine.tensor_parallel_size
        };
        let total = ep.saturating_mul(pp).saturating_mul(tp);
        if total <= 1 {
            bail!(
                "`--rendezvous` requires a multi-rank mesh (`--ep`, `--pp`, or `--tp` > 1); got ep={ep}, pp={pp}, tp={tp}"
            );
        }
        let auth_token =
            server::rendezvous::load_optional_token_file(cfg.engine.auth_token_file.as_deref())?;
        let mut listener =
            server::rendezvous::RendezvousListener::bind(bind_addr, auth_token.clone())?;
        tracing::info!(
            listen = %listener.local_addr(),
            ep,
            pp,
            tp,
            followers = total - 1,
            "pull-rendezvous leader waiting for followers"
        );
        println!("✓ Rendezvous listening at {}", listener.local_addr());
        Some(
            listener
                .collect_full_mesh(
                    ep,
                    pp,
                    tp,
                    &cfg,
                    auth_token.as_deref(),
                    server::rendezvous::DEFAULT_RENDEZVOUS_TIMEOUT,
                )
                .await?,
        )
    } else {
        None
    };

    run_worker_until_exit(ctx, cfg, mesh, args).await
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

impl StringOrVec {
    fn first(&self) -> Option<&str> {
        match self {
            Self::One(s) => Some(s.as_str()),
            Self::Many(v) => v.first().map(String::as_str),
        }
    }
}

#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FollowerConfigFile {
    #[serde(default)]
    server: FollowerServerSection,
    #[serde(default)]
    telemetry: Option<toml::Value>,
    #[serde(default)]
    model: Option<toml::Value>,
    #[serde(default)]
    engine: FollowerEngineSection,
    #[serde(default)]
    runtime: FollowerRuntimeSection,
    #[serde(default)]
    sandbox: Option<toml::Value>,
    #[serde(default)]
    cluster: Option<toml::Value>,
    #[serde(default)]
    offload: Option<toml::Value>,
}

#[derive(Default, serde::Deserialize)]
struct FollowerServerSection {
    #[serde(default)]
    worker_threads: Option<usize>,
}

#[derive(Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FollowerRuntimeSection {
    #[serde(default)]
    cache_dir: Option<PathBuf>,
    #[serde(default)]
    models_dir: Option<PathBuf>,
    #[serde(default)]
    languages_dir: Option<PathBuf>,
    #[serde(default)]
    inferlets_dir: Option<PathBuf>,
    #[serde(default)]
    snapshot_dir: Option<PathBuf>,
    #[serde(default)]
    snapshot_budget: Option<toml::Value>,
    #[serde(default)]
    frame_size: Option<toml::Value>,
    #[serde(default)]
    frame_dispatch_depth: Option<toml::Value>,
    #[serde(default)]
    max_concurrent_processes: Option<toml::Value>,
    #[serde(default)]
    worker_policy: Option<toml::Value>,
    #[serde(default)]
    prefix_caching: Option<toml::Value>,
}

#[derive(Default, serde::Deserialize)]
struct FollowerEngineSection {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    device: Option<StringOrVec>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    auth_token_file: Option<PathBuf>,
    #[serde(default)]
    profile: Option<PathBuf>,
    #[serde(default)]
    kernels_dir: Option<PathBuf>,
    #[serde(default)]
    memory: FollowerMemorySection,
}

#[derive(Default, serde::Deserialize)]
struct FollowerMemorySection {
    #[serde(default)]
    budget_device: Option<server::ByteSize>,
}

async fn serve_join(
    ctx: daemon::Ctx,
    args: &Cli,
    follower_doc: FollowerConfigFile,
    leader_addr: &str,
) -> Result<ExitCode> {
    if args.ep.is_some() || args.pp.is_some() || args.tp.is_some() {
        bail!(
            "`--join` receives mesh dimensions (`--ep`, `--pp`, `--tp`) from the `--rendezvous` leader"
        );
    }
    if args.devices.len() > 1 {
        bail!("`--join` binds a single local shard device; pass `--device` at most once");
    }
    let _ = (
        &follower_doc.telemetry,
        &follower_doc.sandbox,
        &follower_doc.cluster,
        &follower_doc.offload,
    );
    let _ = (
        &follower_doc.runtime.languages_dir,
        &follower_doc.runtime.inferlets_dir,
        &follower_doc.runtime.snapshot_budget,
        &follower_doc.runtime.frame_size,
        &follower_doc.runtime.frame_dispatch_depth,
        &follower_doc.runtime.max_concurrent_processes,
        &follower_doc.runtime.worker_policy,
        &follower_doc.runtime.prefix_caching,
    );

    let engine = args
        .engine
        .clone()
        .or(follower_doc.engine.kind)
        .unwrap_or_else(|| cli::default_engine_name().to_string());

    let device = args.devices.first().cloned().or_else(|| {
        follower_doc
            .engine
            .device
            .as_ref()
            .and_then(StringOrVec::first)
            .map(ToOwned::to_owned)
    });

    let seed = follower_doc.engine.seed;
    let auth_token_file = args
        .auth_token_file
        .clone()
        .or(follower_doc.engine.auth_token_file);
    let auth_token = server::rendezvous::load_optional_token_file(auth_token_file.as_deref())?;
    let budget_device = args.budget_device.or_else(|| {
        follower_doc
            .engine
            .memory
            .budget_device
            .map(|b| b.as_bytes())
    });

    let checkpoint_override = match args.model.weights.as_deref() {
        Some(m) => {
            let p = Path::new(m);
            anyhow::ensure!(
                p.exists(),
                "follower `--weights` override path {m:?} does not exist"
            );
            Some(p.to_path_buf())
        }
        None => None,
    };

    let cache_dir = follower_doc
        .runtime
        .cache_dir
        .unwrap_or_else(daemon::paths::default_cache_dir);
    let follower_cfg = server::rendezvous::FollowerBackendConfig {
        engine,
        device,
        auth_token,
        seed,
        checkpoint_override,
        cache_dir,
        profile: follower_doc.engine.profile,
        models_dir: follower_doc.runtime.models_dir,
        kernels_dir: follower_doc.engine.kernels_dir,
        diagnostics: args.diag.clone(),
        budget_device,
        snapshot_dir: follower_doc.runtime.snapshot_dir,
        abort_grace: shard::remote::DEFAULT_ABORT_GRACE,
        exit_on_fatal_disconnect: true,
    };

    match server::rendezvous::join_cluster(
        leader_addr,
        follower_cfg,
        None,
        server::rendezvous::DEFAULT_JOIN_TIMEOUT,
    )
    .await?
    {
        server::rendezvous::JoinOutcome::ShardServed => Ok(ExitCode::SUCCESS),
        server::rendezvous::JoinOutcome::EpRuntimeBoot {
            welcome,
            sub_shards,
            leader_watch,
        } => {
            let mut common = args.common_overrides();
            let weights = args
                .model
                .weights
                .clone()
                .unwrap_or_else(|| welcome.model.weights.clone());
            common.weights = Some(weights);
            let mut cfg = cli::build_base_config(
                ctx.config_str(),
                ctx.config_path(),
                &common,
                "`pie-worker --join` EP peer received no model source",
            )?;
            if args.model.weights.is_none() && follower_doc.model.is_none() {
                cfg.model = welcome.model;
            }
            apply_worker_fields(&mut cfg, args);
            cfg.engine.expert_parallel_size = welcome.ep_group.ep_size;
            cfg.engine.pipeline_parallel_size = welcome.pp;
            cfg.engine.tensor_parallel_size = welcome.tp;
            cfg.engine.expert_replicas = welcome.expert_replicas;
            if cfg.engine.max_context.is_none() {
                cfg.engine.max_context = welcome.max_context;
            }
            if cfg.engine.max_patches.is_none() {
                cfg.engine.max_patches = welcome.max_patches;
            }
            cfg.cluster.ep_group = Some(welcome.ep_group);
            if args.controller.is_none() {
                cfg.cluster.controller = welcome.controller_addr;
            }
            if args.role.is_none() {
                cfg.cluster.role = welcome.role;
            }
            if args.gateways.is_empty() {
                cfg.cluster.gateways = welcome.gateways;
            }
            // An EP runtime answers the paths its group's leader routes,
            // with the same drivers: the follower mounts the leader's.
            if args.model.driver.is_some() && cfg.routes != welcome.routes {
                anyhow::bail!(
                    "`--driver` on an EP follower: it serves the routes its leader configures \
                     ({}), and this one differs",
                    routes_named(&welcome.routes)
                );
            }
            cfg.routes = welcome.routes;
            cfg.validate()?;

            let mesh = server::rendezvous::RendezvousMesh {
                joined_shards: sub_shards,
                ep_group: Some(welcome.ep_group),
                ep_wire_channel: Some(welcome.ep_wire_channel),
                ep_coordinators: Vec::new(),
                ep_watch_guard: Some(leader_watch),
            };
            let mut reload_args = args.clone();
            reload_args.model.weights = Some(cfg.model.weights.clone());
            run_worker_until_exit(ctx, cfg, Some(mesh), reload_args).await
        }
    }
}

/// `routes` as an operator reads them: `"/" → chatml.wasm, ...`, or none.
fn routes_named(
    routes: &std::collections::BTreeMap<String, server::config::RouteConfig>,
) -> String {
    if routes.is_empty() {
        return "none".to_string();
    }
    routes
        .iter()
        .map(|(prefix, route)| format!("`{prefix}` → {}", route.driver()))
        .collect::<Vec<_>>()
        .join(", ")
}

async fn run_worker_until_exit(
    ctx: daemon::Ctx,
    cfg: server::Config,
    mesh: Option<server::rendezvous::RendezvousMesh>,
    reload_args: Cli,
) -> Result<ExitCode> {
    let (fault_tx, fault_rx) = tokio::sync::oneshot::channel::<String>();
    let fault_tx = Arc::new(Mutex::new(Some(fault_tx)));
    let _fault_guard = server::on_fatal_shard_fault(Arc::new(move |reason| {
        if let Some(tx) = fault_tx.lock().ok().and_then(|mut g| g.take()) {
            let _ = tx.send(reason);
        }
    }));
    let drain = Duration::from(cfg.server.drain);
    let handle = server::run_mesh(cfg, mesh).await?;
    tracing::info!(url = %handle.url(), "pie cluster runtime serving");
    println!("✓ Cluster runtime ready at {}", handle.url());

    if let Some(path) = ctx.config_path().map(Path::to_path_buf) {
        ctx.on_hangup(move |raw_config| {
            let path = path.clone();
            let reload_args = reload_args.clone();
            async move {
                let parsed = match build_worker_config(&raw_config, Some(&path), &reload_args) {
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

    let handle = Arc::new(tokio::sync::Mutex::new(Some(handle)));
    let h_sig = Arc::clone(&handle);
    let h_flt = Arc::clone(&handle);
    Ok(ctx
        .run_until_signal_or_fault(
            fault_rx,
            server::DRAIN_GRACE,
            async move {
                let Some(h) = h_sig.lock().await.take() else {
                    return true;
                };
                h.drain(drain).await;
                let written = h.finish_writes().await;
                daemon::stop::tear_down(
                    "worker",
                    daemon::stop::TEARDOWN,
                    move || server::WorkerHandle::leaving(written),
                    |stage| async move {
                        stage.at("the engine and its device");
                        h.shutdown().await;
                    },
                )
                .await;
                written
            },
            async move {
                if let Some(mut h) = h_flt.lock().await.take() {
                    h.disconnect_control_plane().await;
                    h.shutdown().await;
                }
            },
        )
        .await)
}

fn apply_worker_fields(worker: &mut server::Config, args: &Cli) {
    if let Some(ep) = args.ep {
        worker.engine.expert_parallel_size = ep;
    }
    if let Some(pp) = args.pp {
        worker.engine.pipeline_parallel_size = pp;
    }
    if let Some(tp) = args.tp {
        worker.engine.tensor_parallel_size = tp;
    }
    if let Some(path) = &args.auth_token_file {
        worker.engine.auth_token_file = Some(path.clone());
    }
    if let Some(ctrl) = &args.controller {
        worker.cluster.controller = ctrl.clone();
    }
    if !args.gateways.is_empty() {
        worker.cluster.gateways = args.gateways.clone();
    }
    if let Some(role) = args.role {
        worker.cluster.role = role;
    }
    if let Some(listen) = &args.offload_listen {
        worker.offload.listen = Some(listen.clone());
    }
    if let Some(min_tokens) = args.offload_min_tokens {
        worker.offload.prefill_min_suffix_tokens = Some(min_tokens);
    }
}

#[cfg(test)]
fn apply_worker_overrides(worker: &mut server::Config, args: &Cli) -> Result<()> {
    cli::apply_common_overrides(worker, &args.common_overrides())?;
    apply_worker_fields(worker, args);
    worker.validate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    fn empty_worker_cli() -> Cli {
        Cli {
            global: daemon::GlobalArgs::default(),
            model: daemon::ModelArgs {
                weights: Some("org/model-\"quoted\"\\path.zt".into()),
                arch: Some("family.poem".into()),
                args: vec!["size=0.6b".into()],
                driver: Some("chatml.wasm".into()),
            },
            listen: Some(SocketAddr::from((Ipv4Addr::LOCALHOST, 8080))),
            engine: Some("cpu".into()),
            devices: vec!["cpu:0".into()],
            max_context: Some(1024),
            diag: None,
            no_measure: true,
            no_kernels: false,
            ep: None,
            pp: None,
            tp: None,
            rendezvous: None,
            join: None,
            auth_token_file: None,
            budget_device: Some(1 << 30),
            budget_host: None,
            yield_ratio: None,
            controller: None,
            gateways: Vec::new(),
            role: None,
            offload_listen: None,
            offload_min_tokens: None,
        }
    }

    #[test]
    fn synthesize_toml_escapes_special_characters_cleanly() {
        let args = empty_worker_cli();
        let raw = cli::synthesize_toml(
            &args.common_overrides(),
            args.model.weights.as_deref().unwrap(),
        )
        .unwrap();
        let parsed: toml::Value = toml::from_str(&raw).expect("valid TOML");
        assert_eq!(
            parsed["model"]["weights"].as_str(),
            args.model.weights.as_deref()
        );
    }

    #[test]
    fn cli_rejects_rendezvous_and_join_together() {
        let res = Cli::try_parse_from([
            "pie-worker",
            "--weights",
            "/tmp/qwen.zt",
            "--rendezvous",
            "127.0.0.1:9100",
            "--join",
            "127.0.0.1:9100",
        ]);
        assert!(res.is_err(), "--rendezvous and --join must conflict");
    }

    #[test]
    fn apply_worker_overrides_sets_mesh_degrees_and_memory_budgets() {
        let toml_with_cfg_budget = r#"
[server]
listen = "127.0.0.1:8080"
[model]
name = "default"
weights = "/tmp/qwen.zt"
[engine]
type = "cpu"
device = ["cpu:0"]
[engine.memory]
budget_device = "8GiB"
budget_host = "4GiB"
yield = 0.25
"#;
        let mut cfg = server::Config::parse_file(toml_with_cfg_budget, None).unwrap();
        let mut no_cli = empty_worker_cli();
        no_cli.model.weights = None;
        no_cli.model.arch = None;
        no_cli.model.args.clear();
        no_cli.model.driver = None;
        no_cli.engine = None;
        no_cli.devices.clear();
        no_cli.budget_device = None;
        no_cli.budget_host = None;
        no_cli.yield_ratio = None;
        apply_worker_overrides(&mut cfg, &no_cli).unwrap();
        assert_eq!(
            cfg.engine.memory.residency().device.budget,
            Some(8u64 << 30)
        );
        assert_eq!(
            cfg.engine.memory.residency().host_kv_budget,
            Some(4u64 << 30)
        );
        assert_eq!(cfg.engine.memory.yield_share, Some(0.25));

        let mut with_cli = empty_worker_cli();
        with_cli.ep = Some(2);
        with_cli.pp = Some(3);
        with_cli.tp = Some(4);
        with_cli.controller = Some("10.0.0.1:7000".into());
        with_cli.role = Some(Role::Prefill);
        with_cli.budget_device = Some(2_300_000_000);
        with_cli.budget_host = Some(1_500_000_000);
        with_cli.yield_ratio = Some(0.75);
        apply_worker_overrides(&mut cfg, &with_cli).unwrap();
        assert_eq!(cfg.model.name, "default");
        assert_eq!(cfg.model.weights, "org/model-\"quoted\"\\path.zt");
        assert_eq!(cfg.model.arch.as_deref(), Some("family.poem"));
        assert_eq!(cfg.model.args["size"].as_str(), Some("0.6b"));
        assert_eq!(cfg.routes["/"].driver(), "chatml.wasm");
        assert_eq!(cfg.engine.expert_parallel_size, 2);
        assert_eq!(cfg.engine.pipeline_parallel_size, 3);
        assert_eq!(cfg.engine.tensor_parallel_size, 4);
        assert_eq!(cfg.cluster.controller, "10.0.0.1:7000");
        assert_eq!(cfg.cluster.role, Role::Prefill);
        assert_eq!(
            cfg.engine.memory.residency().device.budget,
            Some(2_300_000_000)
        );
        assert_eq!(
            cfg.engine.memory.residency().host_kv_budget,
            Some(1_500_000_000)
        );
        assert_eq!(cfg.engine.memory.yield_share, Some(0.75));
    }
}
