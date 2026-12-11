mod ops;
mod ui;

use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use fabric::control::Role;

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie",
    version,
    about = "Pie — Programmable Inference Engine",
    disable_help_subcommand = true
)]
struct Cli {
    #[command(flatten)]
    global: daemon::GlobalArgs,

    #[arg(long, global = true)]
    json: bool,

    #[arg(long, global = true, value_name = "WORDS")]
    diag: Option<String>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Serve a model worker daemon connected to `pie-controller` (`--rendezvous` / `--join` for TP, PP, and EP meshes).
    Serve(Box<ServeArgs>),

    Run(ops::run::RunArgs),

    Model {
        #[command(subcommand)]
        cmd: ops::model::ModelCmd,
    },

    Cache {
        #[command(subcommand)]
        cmd: ops::cache::CacheCmd,
    },

    Inferlet {
        #[command(subcommand)]
        cmd: ops::inferlet::InferletCmd,
    },

    Language {
        #[command(subcommand)]
        cmd: ops::language::LanguageCmd,
    },

    Profile {
        #[command(subcommand)]
        cmd: ops::profile::ProfileCmd,
    },

    /// Inspect built-in kernel catalogs or validate drop-in `.star` manifests.
    Kernel {
        #[command(subcommand)]
        cmd: ops::kernel::KernelCmd,
    },

    /// Measure this machine's device and write its profile.
    Tune(ops::tune::TuneArgs),

    Doctor,
}

#[derive(clap::Args, Debug)]
struct ServeArgs {
    /// Model source (HuggingFace repo, local `.zt`, or catalog deployment).
    /// Optional when `--config <path>` or `--join <addr>` is provided.
    model: Option<String>,

    /// Worker address advertised to `pie-controller` (`host:port`, default `127.0.0.1:8080`).
    #[arg(long, value_name = "ADDR")]
    listen: Option<SocketAddr>,

    /// Engine kind (`cuda`, `cpu`, `metal`, `vulkan`, ...).
    #[arg(long, value_name = "ENGINE")]
    engine: Option<String>,

    /// Device(s) to bind (repeatable, e.g. `--device cuda:0`).
    #[arg(long = "device", value_name = "DEV")]
    devices: Vec<String>,

    /// Maximum sequence context length.
    #[arg(long, value_name = "TOKENS")]
    max_context: Option<u32>,

    /// Time no device measurement at load (`[engine] measure = false`).
    #[arg(long)]
    no_measure: bool,

    /// Disable all custom kernel packs and run purely on the Reference Floor
    /// (`PIE_NO_KERNELS=1`, N6.2 Day-0 Model Portability verification).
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

    /// Device memory budget in bytes, overriding `[engine.memory] budget_device`
    /// (CLI > config) and serving as the static floor when no Tier-1 PLEX lease is active.
    #[arg(long, value_name = "BYTES")]
    budget_device: Option<u64>,

    /// Pinned host KV budget in bytes, overriding `[engine.memory] budget_host` (CLI > config).
    #[arg(long, value_name = "BYTES")]
    budget_host: Option<u64>,

    /// Yield ratio (`0.0..=1.0`), overriding `[engine.memory] yield` (CLI > config)
    /// and setting the static floor ratio when no Tier-1 PLEX lease is active.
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

#[cfg(unix)]
#[allow(unsafe_code)]
fn die_quietly_on_closed_pipe() {
    // SAFETY: `signal` sets the process-wide disposition, which is sound
    // from any thread. This is the documented workaround for
    // rust-lang/rust#62569, for one-shot commands whose output is piped.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
fn die_quietly_on_closed_pipe() {}

// Every work queue a CUDA context may have, set before CUDA's first call
// reads the count and before any thread (the runtime's) runs: an
// expert-parallel group of four or eight ranks on one device needs more
// than the default eight, and refuses to wire without them.
#[cfg(all(target_os = "linux", feature = "backend-cuda"))]
#[used]
#[allow(unsafe_code)]
#[unsafe(link_section = ".init_array")]
static CUDA_WORK_QUEUES: extern "C" fn() = {
    extern "C" fn queues() {
        if std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS").is_none() {
            // SAFETY: a constructor, before main and before any thread.
            unsafe { std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", "32") };
        }
    }
    queues
};

fn report(error: &anyhow::Error) {
    let palette = ui::Palette::for_stream(ui::Stream::Stderr);
    eprintln!("{} {error}", ui::Mark::Blocked.render(&palette));
    for cause in error.chain().skip(1) {
        for line in cause.to_string().lines() {
            eprintln!("  {}", palette.dim(line));
        }
    }
}

fn install_pie_process_globals() {
    let _ = rustls::crypto::ring::default_provider().install_default();
    runtime::catalog::install(&artifact::paths::models_dir());
}

fn worker_metrics() -> String {
    let load = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
    let mut rows = String::from(
        "# HELP pie_plex_rows_enacted_total Worker policy rows the port enacted (set or cleared), by column.\n\
         # TYPE pie_plex_rows_enacted_total counter\n",
    );
    for (column, count) in runtime::policy::COLUMNS
        .iter()
        .zip(&runtime::policy::ROWS_ENACTED)
    {
        rows += &format!(
            "pie_plex_rows_enacted_total{{column=\"{column}\"}} {}\n",
            load(count)
        );
    }
    rows += "# HELP pie_plex_rows_passed_over_total Worker policy rows whose key named no process this worker could hold, by column.\n\
            # TYPE pie_plex_rows_passed_over_total counter\n";
    for (column, count) in runtime::policy::COLUMNS
        .iter()
        .zip(&runtime::policy::ROWS_PASSED_OVER)
    {
        rows += &format!(
            "pie_plex_rows_passed_over_total{{column=\"{column}\"}} {}\n",
            load(count)
        );
    }
    format!(
        "# HELP pie_kv_cached_from_below_tokens_total Prompt tokens served from cached KV brought back up from the host or disk tier.\n\
         # TYPE pie_kv_cached_from_below_tokens_total counter\n\
         pie_kv_cached_from_below_tokens_total {below}\n{rows}{waiting}",
        below = runtime::store::CACHED_FROM_BELOW_TOKENS.load(std::sync::atomic::Ordering::Relaxed),
        waiting = runtime::store::waiting::metrics(),
    )
}

pub(crate) fn init_pie_daemon(global: daemon::GlobalArgs) -> anyhow::Result<daemon::Ctx> {
    install_pie_process_globals();
    daemon::init(
        daemon::BootSpec::new("pie")
            .version(env!("CARGO_PKG_VERSION"))
            .extra_metrics(worker_metrics),
        global,
    )
}

fn main() -> ExitCode {
    #[cfg(feature = "rocm")]
    {
        if let Some(code) = server::region_compiler::main_if_asked() {
            return code;
        }
        server::region_compiler::register();
    }
    command()
}

#[tokio::main]
async fn command() -> ExitCode {
    match run().await {
        Ok(code) => code,
        Err(error) => {
            report(&error);
            exit_status(&error)
        }
    }
}

/// The status a failed command exits with: 3 where the device budget does
/// not hold the model (a supervisor tells "not enough memory" from other
/// failures without reading the text), else 1.
fn exit_status(error: &anyhow::Error) -> ExitCode {
    let does_not_fit = error.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<engine::Error>(),
            Some(engine::Error::DoesNotFit { .. })
        )
    });
    if does_not_fit {
        ExitCode::from(3)
    } else {
        ExitCode::FAILURE
    }
}

async fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();

    if let Command::Serve(args) = &cli.command {
        if args.no_kernels {
            #[allow(unsafe_code)]
            // SAFETY: called once at CLI startup before spawning any worker threads.
            unsafe {
                std::env::set_var("PIE_NO_KERNELS", "1");
            }
        }
        return serve(cli.global, cli.diag.as_deref(), args).await;
    }

    // A one-shot command piped into a reader that quits (`pie ... | head`)
    // dies quietly. `pie serve` above keeps SIGPIPE ignored: a write to a
    // peer's closed socket (a shard that died, which the comm abort then
    // writes to) must come back as an error to handle, not end the process
    // before it flushes its clients and exits non-zero.
    die_quietly_on_closed_pipe();
    daemon::init_observability(&cli.global.log_level);
    install_pie_process_globals();

    let answer = match cli.command {
        Command::Serve(_) => {
            unreachable!("long-running daemon command returns before one-shot op dispatch")
        }

        Command::Model { cmd } => {
            let global = cli.global.clone();
            tokio::task::spawn_blocking(move || ops::model::run(cmd, &global, cli.json)).await??
        }

        Command::Cache { cmd } => {
            tokio::task::spawn_blocking(move || ops::cache::run(cmd)).await??
        }
        Command::Doctor => {
            let global = cli.global.clone();
            tokio::task::spawn_blocking(move || ops::doctor::run(&global)).await??
        }

        Command::Run(args) => ops::run::run(&cli.global, args, cli.diag.as_deref()).await?,
        Command::Inferlet { cmd } => ops::inferlet::run(cmd).await?,
        Command::Language { cmd } => {
            tokio::task::spawn_blocking(move || ops::language::run(cmd)).await??
        }
        Command::Profile { cmd } => {
            tokio::task::spawn_blocking(move || ops::profile::run(cmd)).await??
        }
        Command::Kernel { cmd } => {
            tokio::task::spawn_blocking(move || ops::kernel::run(cmd)).await??
        }
        Command::Tune(args) => tokio::task::spawn_blocking(move || ops::tune::run(args)).await??,
    };

    let code = answer.code();
    ui::present(answer, cli.json)?;
    Ok(code)
}

fn default_engine_name() -> &'static str {
    if cfg!(feature = "cuda") {
        "cuda"
    } else if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(feature = "vulkan") {
        "vulkan"
    } else {
        "cpu"
    }
}

fn synthesize_cli_toml_with_source(args: &ServeArgs, source: &str) -> Result<String> {
    let engine: &str = args.engine.as_deref().unwrap_or(default_engine_name());
    let devices: Vec<toml::Value> = if args.devices.is_empty() {
        vec![toml::Value::String(format!("{engine}:0"))]
    } else {
        args.devices
            .iter()
            .cloned()
            .map(toml::Value::String)
            .collect()
    };
    let listen = args
        .listen
        .unwrap_or_else(|| SocketAddr::from((Ipv4Addr::LOCALHOST, 8080)));

    let mut server = toml::Table::new();
    server.insert("listen".into(), toml::Value::String(listen.to_string()));

    let mut model = toml::Table::new();
    model.insert("name".into(), toml::Value::String(source.to_string()));
    model.insert("source".into(), toml::Value::String(source.to_string()));

    let mut eng = toml::Table::new();
    eng.insert("type".into(), toml::Value::String(engine.to_string()));
    eng.insert("device".into(), toml::Value::Array(devices));
    if let Some(max_ctx) = args.max_context {
        eng.insert(
            "max_context".into(),
            toml::Value::Integer(i64::from(max_ctx)),
        );
    }
    if args.budget_device.is_some() || args.budget_host.is_some() {
        let mut mem = toml::Table::new();
        if let Some(bytes) = args.budget_device {
            mem.insert(
                "budget_device".into(),
                toml::Value::String(format!("{bytes}B")),
            );
        }
        if let Some(bytes) = args.budget_host {
            mem.insert(
                "budget_host".into(),
                toml::Value::String(format!("{bytes}B")),
            );
            mem.insert("budget_disk".into(), toml::Value::String("0B".into()));
        }
        eng.insert("memory".into(), toml::Value::Table(mem));
    }

    let mut doc = toml::Table::new();
    doc.insert("server".into(), toml::Value::Table(server));
    doc.insert("model".into(), toml::Value::Table(model));
    doc.insert("engine".into(), toml::Value::Table(eng));
    toml::to_string(&doc).context("serialize synthesized CLI config")
}

fn synthesize_cli_toml(args: &ServeArgs) -> Result<String> {
    let source = args.model.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "`pie serve` requires `<model>`, `--config <path>`, or `--join <leader_addr>`"
        )
    })?;
    synthesize_cli_toml_with_source(args, source)
}

async fn serve(
    global: daemon::GlobalArgs,
    diag: Option<&str>,
    args: &ServeArgs,
) -> anyhow::Result<ExitCode> {
    if args.ep == Some(0) || args.pp == Some(0) || args.tp == Some(0) {
        bail!("`--ep`, `--pp`, and `--tp` must be >= 1");
    }

    // Install fail-closed static CLI memory floor before booting runtime.
    let floor_yield = args
        .yield_ratio
        .unwrap_or(runtime::policy::budgets::DEFAULT_STATIC_YIELD_RATIO);
    if !floor_yield.is_finite() || !(0.0..=1.0).contains(&floor_yield) {
        bail!("`--yield` must be a finite value in 0.0..=1.0, got {floor_yield}");
    }
    runtime::policy::budgets::set_static_floor(args.budget_device, floor_yield);

    let ctx = init_pie_daemon(global)?;

    if let Some(leader_addr) = args.join.as_deref() {
        return serve_join(ctx, diag, args, leader_addr).await;
    }

    let raw_toml = if !ctx.config_str().trim().is_empty() {
        ctx.config_str().to_string()
    } else {
        synthesize_cli_toml(args)?
    };
    let mut cfg = server::Config::parse_file(&raw_toml, ctx.config_path())?;
    apply_serve_overrides(&mut cfg, diag, args)?;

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

    run_worker_until_exit(ctx, cfg, mesh).await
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
struct FollowerConfigFile {
    #[serde(default)]
    model: Option<toml::Value>,
    #[serde(default)]
    engine: FollowerEngineSection,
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
    memory: FollowerMemorySection,
}

#[derive(Default, serde::Deserialize)]
struct FollowerMemorySection {
    #[serde(default)]
    budget_device: Option<server::ByteSize>,
}

async fn serve_join(
    ctx: daemon::Ctx,
    diag: Option<&str>,
    args: &ServeArgs,
    leader_addr: &str,
) -> Result<ExitCode> {
    if args.ep.is_some() || args.pp.is_some() || args.tp.is_some() {
        bail!(
            "`--join` receives mesh dimensions (`--ep`, `--pp`, `--tp`) from the `--rendezvous` leader"
        );
    }

    let follower_doc: FollowerConfigFile = if !ctx.config_str().trim().is_empty() {
        toml::from_str(ctx.config_str()).context("parse follower `--config` TOML")?
    } else {
        FollowerConfigFile::default()
    };

    let engine = args
        .engine
        .clone()
        .or(follower_doc.engine.kind)
        .unwrap_or_else(|| default_engine_name().to_string());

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

    let checkpoint_override = args.model.as_deref().and_then(|m| {
        let p = Path::new(m);
        p.exists().then(|| p.to_path_buf())
    });

    let home = artifact::paths::pie_home();
    let follower_cfg = server::rendezvous::FollowerBackendConfig {
        engine,
        device,
        auth_token,
        seed,
        checkpoint_override,
        home: home.clone(),
        diagnostics: diag.map(ToOwned::to_owned),
        budget_device,
        snapshot_dir: None,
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
            let mut cfg = if !ctx.config_str().trim().is_empty() && follower_doc.model.is_some() {
                server::Config::parse_file(ctx.config_str(), ctx.config_path())?
            } else {
                let source = args.model.as_deref().unwrap_or(&welcome.model.source);
                let raw = synthesize_cli_toml_with_source(args, source)?;
                let mut c = server::Config::parse_file(&raw, ctx.config_path())?;
                if args.model.is_none() {
                    c.model = welcome.model;
                }
                c
            };
            apply_serve_overrides(&mut cfg, diag, args)?;
            cfg.engine.expert_parallel_size = welcome.ep_group.ep_size;
            cfg.engine.pipeline_parallel_size = welcome.pp;
            cfg.engine.tensor_parallel_size = welcome.tp;
            cfg.engine.expert_replicas = welcome.expert_replicas;
            if cfg.engine.max_context.is_none() {
                cfg.engine.max_context = welcome.max_context;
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
            cfg.validate()?;

            let mesh = server::rendezvous::RendezvousMesh {
                joined_shards: sub_shards,
                ep_group: Some(welcome.ep_group),
                ep_wire_channel: Some(welcome.ep_wire_channel),
                ep_coordinators: Vec::new(),
                ep_watch_guard: Some(leader_watch),
            };
            run_worker_until_exit(ctx, cfg, Some(mesh)).await
        }
    }
}

async fn run_worker_until_exit(
    ctx: daemon::Ctx,
    cfg: server::Config,
    mesh: Option<server::rendezvous::RendezvousMesh>,
) -> Result<ExitCode> {
    let (fault_tx, fault_rx) = tokio::sync::oneshot::channel::<String>();
    let fault_tx = std::sync::Arc::new(std::sync::Mutex::new(Some(fault_tx)));
    let _fault_guard = server::on_fatal_shard_fault(std::sync::Arc::new(move |reason| {
        if let Some(tx) = fault_tx.lock().ok().and_then(|mut g| g.take()) {
            let _ = tx.send(reason);
        }
    }));

    let handle = server::run_mesh(cfg, &artifact::paths::pie_home(), mesh).await?;
    tracing::info!(url = %handle.url(), "pie cluster runtime serving");
    println!("✓ Cluster runtime ready at {}", handle.url());

    if let Some(path) = ctx.config_path().map(Path::to_path_buf) {
        ctx.on_hangup(move |raw_config| {
            let path = path.clone();
            async move {
                let parsed = match server::Config::parse_file(&raw_config, Some(&path)) {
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

    let handle = std::sync::Arc::new(tokio::sync::Mutex::new(Some(handle)));
    let h_sig = std::sync::Arc::clone(&handle);
    let h_flt = std::sync::Arc::clone(&handle);
    Ok(ctx
        .run_until_signal_or_fault(
            fault_rx,
            server::DRAIN_GRACE,
            async move {
                if let Some(h) = h_sig.lock().await.take() {
                    h.drain(std::time::Duration::from_secs(15)).await;
                    h.shutdown().await;
                }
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

fn apply_serve_overrides(
    worker: &mut server::Config,
    diag: Option<&str>,
    args: &ServeArgs,
) -> Result<()> {
    if let Some(listen) = args.listen {
        worker.server.listen = listen;
    }
    if let Some(model) = &args.model {
        worker.model.source = model.clone();
        if worker.model.name.is_empty() {
            worker.model.name = model.clone();
        }
    }
    if let Some(engine) = &args.engine {
        worker.engine.kind = toml::Value::String(engine.clone())
            .try_into()
            .with_context(|| format!("invalid `--engine {engine}`"))?;
    }
    if !args.devices.is_empty() {
        worker.engine.device = args.devices.clone();
    }
    if let Some(words) = diag {
        worker.state_diagnostics(words)?;
    }
    if args.no_measure {
        worker.skip_measuring()?;
    }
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
    if let Some(max_ctx) = args.max_context {
        worker.engine.max_context = Some(max_ctx);
    }
    if let Some(bytes) = args.budget_device {
        worker.engine.memory.set_budget_device_bytes(bytes);
    }
    if let Some(bytes) = args.budget_host {
        worker.engine.memory.set_budget_host_bytes(bytes);
    }
    if let Some(y) = args.yield_ratio {
        worker.engine.memory.yield_share = Some(f64::from(y));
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
    worker.validate()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_serve_args() -> ServeArgs {
        ServeArgs {
            model: Some("org/model-\"quoted\"\\path".into()),
            listen: Some(SocketAddr::from((Ipv4Addr::LOCALHOST, 8080))),
            engine: Some("cpu".into()),
            devices: vec!["cpu:0".into()],
            max_context: Some(1024),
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
    fn synthesize_cli_toml_escapes_special_characters_cleanly() {
        let args = empty_serve_args();
        let raw = synthesize_cli_toml(&args).expect("synthesize");
        let parsed: toml::Value = toml::from_str(&raw).expect("valid TOML");
        assert_eq!(parsed["model"]["source"].as_str(), args.model.as_deref());
    }

    #[test]
    fn cli_rejects_rendezvous_and_join_together() {
        let res = Cli::try_parse_from([
            "pie",
            "serve",
            "Qwen/Qwen3-0.6B",
            "--rendezvous",
            "127.0.0.1:9100",
            "--join",
            "127.0.0.1:9100",
        ]);
        assert!(res.is_err(), "--rendezvous and --join must conflict");
    }

    #[test]
    fn apply_serve_overrides_sets_mesh_degrees_and_controller_defaults() {
        let args = empty_serve_args();
        let raw = synthesize_cli_toml(&args).unwrap();
        let mut cfg = server::Config::parse_file(&raw, None).unwrap();

        let mut mesh_args = empty_serve_args();
        mesh_args.ep = Some(2);
        mesh_args.pp = Some(3);
        mesh_args.tp = Some(4);
        mesh_args.controller = Some("10.0.0.1:7000".into());
        mesh_args.role = Some(Role::Prefill);
        apply_serve_overrides(&mut cfg, None, &mesh_args).expect("apply mesh overrides");
        assert_eq!(cfg.engine.expert_parallel_size, 2);
        assert_eq!(cfg.engine.pipeline_parallel_size, 3);
        assert_eq!(cfg.engine.tensor_parallel_size, 4);
        assert_eq!(cfg.cluster.controller, "10.0.0.1:7000");
        assert_eq!(cfg.cluster.role, Role::Prefill);
    }

    #[test]
    fn apply_serve_overrides_applies_memory_budget_cli_over_config() {
        let toml_with_cfg_budget = r#"
[server]
listen = "127.0.0.1:8080"
[model]
name = "default"
source = "Qwen/Qwen3-0.6B"
[engine]
type = "cpu"
device = ["cpu:0"]
[engine.memory]
budget_device = "8GiB"
budget_host = "4GiB"
yield = 0.25
"#;
        // 1. CLI flags unset -> config values stand.
        let mut cfg = server::Config::parse_file(toml_with_cfg_budget, None).unwrap();
        let mut no_cli = empty_serve_args();
        no_cli.model = None;
        no_cli.engine = None;
        no_cli.devices.clear();
        no_cli.budget_device = None;
        no_cli.budget_host = None;
        no_cli.yield_ratio = None;
        apply_serve_overrides(&mut cfg, None, &no_cli).unwrap();
        assert_eq!(
            cfg.engine.memory.residency().device.budget,
            Some(8u64 << 30)
        );
        assert_eq!(
            cfg.engine.memory.residency().host_kv_budget,
            Some(4u64 << 30)
        );
        assert_eq!(cfg.engine.memory.yield_share, Some(0.25));

        // 2. CLI flags set -> CLI overrides config (`CLI > config`).
        let mut with_cli = empty_serve_args();
        with_cli.budget_device = Some(2_300_000_000);
        with_cli.budget_host = Some(1_500_000_000);
        with_cli.yield_ratio = Some(0.75);
        apply_serve_overrides(&mut cfg, None, &with_cli).unwrap();
        // Passing `<model>` on top of a config file overrides `source` without clobbering
        // the configured gateway routing key (`[model] name = "default"`).
        assert_eq!(cfg.model.name, "default");
        assert_eq!(cfg.model.source, "org/model-\"quoted\"\\path");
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
