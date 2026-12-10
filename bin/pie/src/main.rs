mod ops;
mod ui;

use std::net::{Ipv4Addr, SocketAddr};
use std::process::{ExitCode, Stdio};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use fabric::control::{EpGroupId, EpGroupMember, Role};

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
    /// Serve a model (single replica, `--dp` independent replicas, or `--ep` coupled group).
    Serve(Box<ServeArgs>),

    /// Serve a headless remote Shard over authenticated TLS 1.3 (`--listen --auth-token-file`).
    ///
    /// macOS: Local Network privacy refuses TCP to other hosts' subnets (a
    /// Thunderbolt point-to-point link, for one) from a process that is not
    /// attached to a live login or ssh session and has no Local Network
    /// permission: `connect` fails with "No route to host (os error 65)"
    /// though `ping` and `ssh` reach the host. Keep `pie shard` and the
    /// `pie serve` that drives it in the foreground of a session (not
    /// detached with `nohup ... &` from an ssh command that then exits), or
    /// grant the terminal Local Network access in System Settings.
    ///
    /// Hosts joined in a ring of point-to-point links (one subnet a link)
    /// reach the coordinator only at the address on their own link; set
    /// `PIE_COMM_ADVERTISE_HOST` to an address every stage routes to (a
    /// loopback alias with a host route on each peer) when stages sit on
    /// different links.
    Shard(ops::shard::ShardArgs),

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
    /// Optional when an explicit `--config <path>` is provided.
    model: Option<String>,

    /// Client-facing HTTP/WS listen address (`host:port`, default `127.0.0.1:8080`).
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

    /// Data-parallel independent replica count (`D >= 1`, isolated fault domains).
    #[arg(long, value_name = "D")]
    dp: Option<u32>,

    /// Expert-parallel coupled rank count (`E >= 1`, atomic `EpGroup` fault domain).
    #[arg(long, value_name = "E")]
    ep: Option<u32>,

    /// Pipeline-parallel stage count (`P >= 1`), overriding `[engine] pipeline_parallel_size`.
    #[arg(long, value_name = "P")]
    pp: Option<u32>,

    /// Explicit comma-separated PP stage endpoints (`127.0.0.1:9100,local`).
    /// Use `+` inside a stage to group intra-stage TP ranks (`host64:9001,host128a:9001+host128b:9001`).
    #[arg(long, value_delimiter = ',', value_name = "SPEC")]
    pp_shards: Vec<String>,

    /// Explicit comma-separated `[start:end)` decoder layer intervals per PP stage (`0:12,12:36,36:60`).
    #[arg(long, value_delimiter = ',', value_name = "START:END")]
    pp_cuts: Vec<String>,

    /// Comma-separated per-stage capacity weights for uneven PP (`1,2,2` or `64,128,128`).
    #[arg(long, value_delimiter = ',', value_name = "W")]
    pp_weights: Vec<u64>,

    /// Comma-separated per-stage TP widths (`1,2`) for heterogeneous `TP x PP` meshes.
    #[arg(long, value_delimiter = ',', value_name = "T")]
    pp_tp: Vec<u32>,

    /// Explicit comma-separated TP rank endpoints (`local,127.0.0.1:9100`) using `comm` UDS+SHM.
    #[arg(long, value_delimiter = ',', value_name = "SPEC")]
    tp_shards: Vec<String>,

    /// Cluster topology TOML (`[[nodes]]`, multi-trunk `[[links]]`, `[[stages]]`) for flexible
    /// decentralized P2P topologies (3+3 bridged triangles, rings, 4-node full meshes, multi-trunk).
    #[arg(long, value_name = "PATH")]
    topology: Option<std::path::PathBuf>,

    /// Collective / P2P fabric topology (`auto`, `star`, `full-mesh`, `ring`).
    #[arg(long, value_name = "MODE")]
    pp_topology: Option<server::topology::PpTopologyKind>,

    /// Shared-secret bearer token file for remote `Shard::connect` (`--pp-shards`).
    #[arg(long, value_name = "PATH")]
    auth_token_file: Option<std::path::PathBuf>,

    /// Tensor-parallel rank count (`T >= 1`), overriding `[engine] tensor_parallel_size`.
    #[arg(long, value_name = "T")]
    tp: Option<u32>,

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

    /// Join an existing controller as a cluster runtime (`host:port` or `unix:/path`).
    #[arg(long, value_name = "ADDR")]
    controller: Option<String>,

    /// Pinned gateway worker endpoint(s) to dial when `--controller` is set.
    #[arg(long = "gateway", value_name = "ADDR")]
    gateways: Vec<String>,

    /// Cluster role when `--controller` is set (`decode`, `prefill`).
    #[arg(long, value_name = "ROLE")]
    role: Option<Role>,

    /// Coupled EP group id when launched as an `--ep` child rank.
    #[arg(long, value_name = "ID")]
    ep_group: Option<u64>,

    /// Coupled EP rank index (`0..ep_size`).
    #[arg(long, value_name = "RANK")]
    ep_rank: Option<u32>,

    /// Coupled EP group size (`E`).
    #[arg(long, value_name = "SIZE")]
    ep_size: Option<u32>,

    /// Peer-prefill RPC listen address (`host:port`) for disaggregated P/D workers.
    #[arg(long, value_name = "ADDR")]
    offload_listen: Option<String>,

    /// TCP `pie-pool` address (`host:port`) for direct `Shard -> Pool -> Shard` P/D KV transfer.
    #[arg(long, value_name = "ADDR")]
    offload_pool: Option<String>,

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
    daemon::watchdog::install_parent_death_watchdog_from_env();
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

    match cli.command {
        Command::Serve(args) => {
            if args.no_kernels {
                #[allow(unsafe_code)]
                // SAFETY: called once at CLI startup before spawning any worker threads.
                unsafe {
                    std::env::set_var("PIE_NO_KERNELS", "1");
                }
            }
            return serve(cli.global, cli.diag.as_deref(), &args).await;
        }
        Command::Shard(args) => {
            return ops::shard::run_shard(cli.global, cli.diag.clone(), args).await;
        }
        _ => {}
    }

    // A one-shot command piped into a reader that quits (`pie ... | head`)
    // dies quietly. The long-running ones above keep SIGPIPE ignored: a
    // write to a peer's closed socket (a shard that died, which the comm
    // abort then writes to) must come back as an error to handle, not
    // end the coordinator before it flushes its clients and exits non-zero.
    die_quietly_on_closed_pipe();
    daemon::init_observability(&cli.global.log_level);
    install_pie_process_globals();

    let answer = match cli.command {
        Command::Serve(_) | Command::Shard(_) => {
            unreachable!("long-running daemon commands return before one-shot op dispatch")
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

fn synthesize_cli_toml(args: &ServeArgs) -> Result<String> {
    let source = args.model.as_deref().ok_or_else(|| {
        anyhow::anyhow!(
            "`pie serve` requires `<model>` or an explicit `--config <path>` \
             (implicit `$PIE_HOME/config.toml` has been retired)"
        )
    })?;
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

async fn serve(
    global: daemon::GlobalArgs,
    diag: Option<&str>,
    args: &ServeArgs,
) -> anyhow::Result<ExitCode> {
    let dp = args.dp.unwrap_or(1);
    let ep = args.ep.unwrap_or(1);
    if dp == 0 || ep == 0 {
        bail!("`--dp` and `--ep` must be >= 1");
    }

    // Install fail-closed static CLI memory floor before booting runtime.
    let floor_yield = args
        .yield_ratio
        .unwrap_or(runtime::policy::budgets::DEFAULT_STATIC_YIELD_RATIO);
    if !floor_yield.is_finite() || !(0.0..=1.0).contains(&floor_yield) {
        bail!("`--yield` must be a finite value in 0.0..=1.0, got {floor_yield}");
    }
    runtime::policy::budgets::set_static_floor(args.budget_device, floor_yield);

    let ctx = init_pie_daemon(global.clone())?;

    // Multi-process `--dp G` / `--ep E` orchestrator (`G * E > 1`): boots controller +
    // gateway and spawns `G` fault-isolated groups of `E` coupled child runtimes
    // watched via `PIE_WATCH_PARENT_PID` (`pidfd_open` on Linux, `EVFILT_PROC` on macOS).
    if dp.saturating_mul(ep) > 1 && args.controller.is_none() {
        return serve_multi_process(ctx, global, args, dp, ep).await;
    }

    let raw_toml = if !ctx.config_str().trim().is_empty() {
        ctx.config_str().to_string()
    } else {
        synthesize_cli_toml(args)?
    };

    // Cluster-joined runtime mode (replaces deleted `pie-worker` binary).
    if let Some(ctrl_addr) = args.controller.as_deref() {
        let mut cfg = server::Config::parse_file(&raw_toml, ctx.config_path())?;
        apply_serve_overrides(&mut cfg, diag, args)?;
        cfg.cluster.controller = Some(ctrl_addr.to_string());
        cfg.cluster.role = Some(args.role.unwrap_or(Role::Decode));
        cfg.cluster.gateways = args.gateways.clone();
        cfg.cluster.cluster_policies = None;
        if let (Some(g), Some(r), Some(s)) = (args.ep_group, args.ep_rank, args.ep_size) {
            cfg.cluster.ep_group = Some(EpGroupMember {
                group: EpGroupId(g),
                ep_rank: r,
                ep_size: s,
            });
        }
        cfg.validate()?;
        let (fault_tx, fault_rx) = tokio::sync::oneshot::channel::<String>();
        let fault_tx = std::sync::Arc::new(std::sync::Mutex::new(Some(fault_tx)));
        let _fault_guard = server::on_fatal_shard_fault(std::sync::Arc::new(move |reason| {
            if let Some(tx) = fault_tx.lock().ok().and_then(|mut g| g.take()) {
                let _ = tx.send(reason);
            }
        }));
        let handle = server::run(cfg, &artifact::paths::pie_home()).await?;
        tracing::info!(url = %handle.url(), "pie cluster runtime serving");
        println!("✓ Cluster runtime ready at {}", handle.url());
        let handle = std::sync::Arc::new(tokio::sync::Mutex::new(Some(handle)));
        let h_sig = std::sync::Arc::clone(&handle);
        let h_flt = std::sync::Arc::clone(&handle);
        return Ok(ctx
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
            .await);
    }

    // Single-replica standalone mode (`dp = 1, ep = 1`).
    let (controller, mut gateway, mut worker) =
        server::standalone::derive_standalone(&raw_toml, ctx.config_path())?;
    if let Some(listen) = args.listen {
        gateway.listen = listen;
        worker.server.listen = listen;
    }
    apply_serve_overrides(&mut worker, diag, args)?;

    let (fault_tx, fault_rx) = tokio::sync::oneshot::channel::<String>();
    let fault_tx = std::sync::Arc::new(std::sync::Mutex::new(Some(fault_tx)));
    let _fault_guard = server::on_fatal_shard_fault(std::sync::Arc::new(move |reason| {
        if let Some(tx) = fault_tx.lock().ok().and_then(|mut g| g.take()) {
            let _ = tx.send(reason);
        }
    }));
    let handle = server::standalone::run_standalone(
        controller,
        gateway,
        worker,
        &artifact::paths::pie_home(),
    )
    .await?;
    tracing::info!(
        listen = %handle.listen_addr,
        worker = %handle.worker_addr,
        "pie standalone serving",
    );
    println!("✓ Server ready at ws://{}", handle.listen_addr);

    if let Some(path) = ctx.config_path().map(std::path::Path::to_path_buf) {
        let reload = handle.policy_reload();
        ctx.on_hangup(move |config| {
            let reload = reload.clone();
            let path = path.clone();
            async move {
                let config = match server::standalone::derive_standalone(&config, Some(&path)) {
                    Ok((_, _, worker)) => worker,
                    Err(e) => {
                        tracing::error!(
                            "SIGHUP: the config does not parse, so the policies stand: {e:#}"
                        );
                        return;
                    }
                };
                if let Err(e) = reload.reload(&config).await {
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
                    h.shutdown().await;
                }
            },
            async move {
                if let Some(h) = h_flt.lock().await.take() {
                    h.shutdown_on_fault(std::time::Duration::from_secs(2)).await;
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
    if args.pp.is_some() && !args.pp_shards.is_empty() {
        bail!(
            "`--pp` and `--pp-shards` are mutually exclusive; stage count is derived from `--pp-shards`"
        );
    }
    if args.tp.is_some() && !args.tp_shards.is_empty() {
        bail!(
            "`--tp` and `--tp-shards` are mutually exclusive; rank count is derived from `--tp-shards`"
        );
    }
    if !args.pp_cuts.is_empty() && !args.pp_weights.is_empty() {
        bail!("`--pp-cuts` and `--pp-weights` are mutually exclusive");
    }
    if args.tp.is_some() && !args.pp_tp.is_empty() {
        bail!("`--tp` and `--pp-tp` are mutually exclusive");
    }
    if !args.tp_shards.is_empty() && (!args.pp_shards.is_empty() || !args.pp_tp.is_empty()) {
        bail!(
            "`--tp-shards` cannot be combined with `--pp-shards`/`--pp-tp`; use `+` inside `--pp-shards` (e.g. `host64:9001,host128a:9001+host128b:9001`)"
        );
    }
    if args.topology.is_some()
        && (args.pp.is_some()
            || args.tp.is_some()
            || !args.pp_shards.is_empty()
            || !args.tp_shards.is_empty()
            || !args.pp_tp.is_empty())
    {
        bail!(
            "`--topology` defines nodes and stages directly and cannot be combined with \
             `--pp`, `--tp`, `--pp-shards`, `--tp-shards`, or `--pp-tp`"
        );
    }
    if let Some(words) = diag {
        worker.state_diagnostics(words)?;
    }
    if args.no_measure {
        worker.skip_measuring()?;
    }
    if let Some(path) = &args.topology {
        let topo = server::topology::ClusterTopology::load(path)?;
        worker.engine.topology_file = Some(path.clone());
        if topo.stages.len() > 1 {
            worker.engine.pp_shards = topo.pp_shards();
            worker.engine.pipeline_parallel_size =
                u32::try_from(topo.stages.len()).context("topology stages fit u32")?;
        } else if topo.stages[0].members.len() > 1 {
            worker.engine.tp_shards = topo.stages[0]
                .members
                .iter()
                .map(|m| topo.nodes[m].shard.clone())
                .collect();
            worker.engine.tensor_parallel_size =
                u32::try_from(topo.stages[0].members.len()).context("topology TP fits u32")?;
        }
        if args.pp_cuts.is_empty() && args.pp_weights.is_empty() {
            match topo.stage_cut()? {
                server::config::PpStageCut::Explicit(cuts) => {
                    worker.engine.pp_cuts =
                        cuts.into_iter().map(|(a, b)| format!("{a}:{b}")).collect();
                    worker.engine.pp_weights.clear();
                }
                server::config::PpStageCut::Weighted(w) => {
                    worker.engine.pp_weights = w;
                    worker.engine.pp_cuts.clear();
                }
                server::config::PpStageCut::Balanced => {}
            }
        }
    }
    if let Some(pp_topo) = args.pp_topology {
        worker.engine.pp_topology = pp_topo;
    }
    if let Some(pp) = args.pp {
        worker.engine.pipeline_parallel_size = pp;
    }
    if !args.pp_shards.is_empty() {
        worker.engine.pp_shards = args.pp_shards.clone();
        worker.engine.pipeline_parallel_size =
            u32::try_from(args.pp_shards.len()).context("pp_shards fits u32")?;
    }
    if !args.pp_tp.is_empty() {
        worker.engine.pp_tp = args.pp_tp.clone();
        if args.pp.is_none() && args.pp_shards.is_empty() {
            worker.engine.pipeline_parallel_size =
                u32::try_from(args.pp_tp.len()).context("pp_tp fits u32")?;
        }
    }
    if !args.pp_cuts.is_empty() {
        worker.engine.pp_cuts = args.pp_cuts.clone();
        worker.engine.pp_weights.clear();
    }
    if !args.pp_weights.is_empty() {
        worker.engine.pp_weights = args.pp_weights.clone();
        worker.engine.pp_cuts.clear();
    }
    if !args.tp_shards.is_empty() {
        worker.engine.tp_shards = args.tp_shards.clone();
        worker.engine.tensor_parallel_size =
            u32::try_from(args.tp_shards.len()).context("tp_shards fits u32")?;
    }
    if let Some(path) = &args.auth_token_file {
        worker.engine.auth_token_file = Some(path.clone());
    }
    if let Some(tp) = args.tp {
        worker.engine.tensor_parallel_size = tp;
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
    if let Some(listen) = &args.offload_listen {
        worker.offload.listen = Some(listen.clone());
    }
    if let Some(pool) = &args.offload_pool {
        worker.offload.pool = Some(pool.clone());
    }
    if let Some(min_tokens) = args.offload_min_tokens {
        worker.offload.prefill_min_suffix_tokens = Some(min_tokens);
    }
    worker.validate()
}

async fn serve_multi_process(
    ctx: daemon::Ctx,
    global: daemon::GlobalArgs,
    args: &ServeArgs,
    dp: u32,
    ep: u32,
) -> Result<ExitCode> {
    let probe = std::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))?;
    let ctrl_addr = probe.local_addr()?;
    drop(probe);

    let ctrl_cfg = controller::Config {
        listen: ctrl_addr.to_string(),
        ..controller::Config::default()
    };
    let ctrl = controller::run(ctrl_cfg)
        .await
        .context("start controller")?;

    let listen = args
        .listen
        .unwrap_or_else(|| SocketAddr::from((Ipv4Addr::LOCALHOST, 8080)));
    let gw_cfg = gateway::Config {
        listen,
        worker_listen: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
        controller: ctrl_addr.to_string(),
    };
    let gw = gateway::run(gw_cfg).await.context("start gateway")?;
    let gw_worker = gw.worker_addr.to_string();

    let total = dp * ep;
    let exe = std::env::current_exe().context("resolve current pie binary")?;
    let mut children = Vec::with_capacity(total as usize);

    for dp_idx in 0..dp {
        for ep_rank in 0..ep {
            let slot = (dp_idx * ep + ep_rank) as usize;
            let mut cmd = tokio::process::Command::new(&exe);
            if let Some(cfg) = &global.config {
                cmd.arg("--config").arg(cfg);
            }
            cmd.arg("--log-level").arg(&global.log_level);
            cmd.arg("serve");
            if let Some(model) = &args.model {
                cmd.arg(model);
            }
            if let Some(engine) = &args.engine {
                cmd.arg("--engine").arg(engine);
            }
            if !args.devices.is_empty() {
                let dev = &args.devices[slot % args.devices.len()];
                cmd.arg("--device").arg(dev);
            }
            if let Some(pp) = args.pp {
                cmd.arg("--pp").arg(pp.to_string());
            }
            if let Some(tp) = args.tp {
                cmd.arg("--tp").arg(tp.to_string());
            }
            if let Some(max_ctx) = args.max_context {
                cmd.arg("--max-context").arg(max_ctx.to_string());
            }
            if args.no_measure {
                cmd.arg("--no-measure");
            }
            if let Some(bytes) = args.budget_device {
                cmd.arg("--budget-device").arg(bytes.to_string());
            }
            if let Some(bytes) = args.budget_host {
                cmd.arg("--budget-host").arg(bytes.to_string());
            }
            if let Some(y) = args.yield_ratio {
                cmd.arg("--yield").arg(format!("{y:.4}"));
            }
            cmd.arg("--controller")
                .arg(ctrl_addr.to_string())
                .arg("--gateway")
                .arg(&gw_worker)
                .arg("--role")
                .arg("decode");
            if ep > 1 {
                cmd.arg("--ep-group")
                    .arg((dp_idx + 1).to_string())
                    .arg("--ep-rank")
                    .arg(ep_rank.to_string())
                    .arg("--ep-size")
                    .arg(ep.to_string());
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .env(
                    daemon::watchdog::WATCH_PARENT_PID_ENV,
                    std::process::id().to_string(),
                );
            let child = cmd
                .spawn()
                .with_context(|| format!("spawn dp={dp_idx} ep_rank={ep_rank}"))?;
            if let Some(pid) = child.id() {
                daemon::watchdog::adopt_child(pid);
            }
            children.push(child);
        }
    }

    println!(
        "✓ Server ready at ws://{} ({})",
        gw.listen_addr,
        if dp > 1 && ep > 1 {
            format!("dp={dp} x ep={ep} ({dp} isolated EpGroups)")
        } else if ep > 1 {
            format!("ep={ep} coupled EpGroup")
        } else {
            format!("dp={dp} independent replicas")
        }
    );

    Ok(ctx
        .run_until_signal(async move {
            graceful_stop_children(&mut children, std::time::Duration::from_secs(5)).await;
            gw.shutdown().await;
            ctrl.shutdown().await;
        })
        .await)
}

async fn graceful_stop_children(
    children: &mut [tokio::process::Child],
    grace: std::time::Duration,
) {
    for child in children.iter() {
        if let Some(pid) = child.id() {
            let _ = daemon::stop::request_stop(pid);
        }
    }
    let deadline = tokio::time::Instant::now() + grace;
    for child in children.iter_mut() {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() || tokio::time::timeout(remaining, child.wait()).await.is_err() {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
    }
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
            dp: None,
            ep: None,
            pp: None,
            pp_shards: Vec::new(),
            pp_cuts: Vec::new(),
            pp_weights: Vec::new(),
            pp_tp: Vec::new(),
            tp_shards: Vec::new(),
            topology: None,
            pp_topology: None,
            auth_token_file: None,
            tp: None,
            budget_device: Some(1 << 30),
            budget_host: None,
            yield_ratio: None,
            controller: None,
            gateways: Vec::new(),
            role: None,
            ep_group: None,
            ep_rank: None,
            ep_size: None,
            offload_listen: None,
            offload_pool: None,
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
    fn apply_serve_overrides_rejects_conflicting_shard_flags() {
        let args = empty_serve_args();
        let raw = synthesize_cli_toml(&args).unwrap();
        let mut cfg = server::Config::parse_file(&raw, None).unwrap();

        let mut conflict_tp = empty_serve_args();
        conflict_tp.tp = Some(2);
        conflict_tp.tp_shards = vec!["local".into(), "127.0.0.1:9100".into()];
        let err = apply_serve_overrides(&mut cfg, None, &conflict_tp)
            .unwrap_err()
            .to_string();
        assert!(err.contains("mutually exclusive"), "{err}");

        let mut conflict_pp = empty_serve_args();
        conflict_pp.pp = Some(2);
        conflict_pp.pp_shards = vec!["local".into(), "127.0.0.1:9100".into()];
        let err = apply_serve_overrides(&mut cfg, None, &conflict_pp)
            .unwrap_err()
            .to_string();
        assert!(err.contains("mutually exclusive"), "{err}");

        let mut conflict_cuts = empty_serve_args();
        conflict_cuts.pp = Some(2);
        conflict_cuts.pp_cuts = vec!["0:12".into(), "12:28".into()];
        conflict_cuts.pp_weights = vec![1, 2];
        let err = apply_serve_overrides(&mut cfg, None, &conflict_cuts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("mutually exclusive"), "{err}");

        // Heterogeneous '+'-grouped --pp-shards + --pp-weights validates cleanly.
        let mut hetero = empty_serve_args();
        hetero.pp_shards = vec!["host64:9001".into(), "host128a:9001+host128b:9001".into()];
        hetero.pp_weights = vec![64, 256];
        apply_serve_overrides(&mut cfg, None, &hetero).expect("hetero TPxPP + weights");
        assert_eq!(cfg.engine.effective_pp_degree(), 2);
        assert_eq!(cfg.engine.effective_tp_per_stage(1).unwrap(), vec![1, 2]);
        assert_eq!(
            cfg.engine.pp_stage_cut().unwrap(),
            server::config::PpStageCut::Weighted(vec![64, 256])
        );

        // --topology conflicts with --pp-shards, and loads valid multi-stage cluster.toml.
        let mut conflict_topo = empty_serve_args();
        conflict_topo.topology = Some(std::path::PathBuf::from("/tmp/dummy.toml"));
        conflict_topo.pp_shards = vec!["local".into(), "127.0.0.1:9100".into()];
        let err = apply_serve_overrides(&mut cfg, None, &conflict_topo)
            .unwrap_err()
            .to_string();
        assert!(err.contains("--topology"), "{err}");

        let tmp_dir = std::env::temp_dir().join(format!("pie-cli-topo-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let topo_file = tmp_dir.join("cluster.toml");
        std::fs::write(
            &topo_file,
            r#"
[nodes.m1]
shard = "local"
[nodes.m2]
shard = "10.0.0.2:9001"
[nodes.m3]
shard = "10.0.0.3:9001"
[[stages]]
members = ["m1"]
weight = 64
[[stages]]
members = ["m2", "m3"]
tp_topology = "ring"
weight = 256
"#,
        )
        .unwrap();
        let mut cfg_topo = server::Config::parse_file(&raw, None).unwrap();
        let mut with_topo = empty_serve_args();
        with_topo.topology = Some(topo_file.clone());
        with_topo.pp_topology = Some(server::topology::PpTopologyKind::Ring);
        apply_serve_overrides(&mut cfg_topo, None, &with_topo).expect("apply --topology");
        assert_eq!(cfg_topo.engine.effective_pp_degree(), 2);
        assert_eq!(
            cfg_topo.engine.effective_tp_per_stage(1).unwrap(),
            vec![1, 2]
        );
        assert_eq!(
            cfg_topo.engine.pp_topology,
            server::topology::PpTopologyKind::Ring
        );
        assert_eq!(
            cfg_topo.engine.pp_stage_cut().unwrap(),
            server::config::PpStageCut::Weighted(vec![64, 256])
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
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
