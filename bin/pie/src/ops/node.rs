//! CLI operations for the bare-metal `Node` supervisor (`pie node`, `pie up`,
//! `pie down`, `pie ps`, `pie memory`) and pinned-DRAM KV pool (`pie pool`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use anyhow::{Context, Result};
use artifact::paths;
use clap::Args;
use fabric::control::BudgetScope;
use fabric::supervisor::{LaunchModelRequest, MemoryOverride};
#[cfg(unix)]
use node::serve_unix;
use node::{NodeLink, NodeSupervisor, SupervisorConfig, serve_tcp};
use tokio_util::sync::CancellationToken;

use crate::args::GlobalArgs;
use crate::ui::Answer;

#[cfg(unix)]
fn default_node_socket() -> PathBuf {
    paths::pie_home_file("node.sock")
}

async fn dial_node(node_addr: Option<&str>) -> Result<NodeLink> {
    match node_addr {
        Some(target) if !target.trim().is_empty() => NodeLink::dial(target).await,
        _ => {
            #[cfg(unix)]
            {
                NodeLink::dial_unix(&default_node_socket()).await
            }
            #[cfg(not(unix))]
            {
                NodeLink::dial_tcp("127.0.0.1:7100").await
            }
        }
    }
}

#[derive(Args, Debug)]
pub struct NodeArgs {
    /// Unix socket path to serve `Node` RPC on (default: `$PIE_HOME/node.sock`).
    #[arg(long, value_name = "PATH")]
    pub socket: Option<PathBuf>,

    /// Optional TCP address to serve `Node` RPC on instead of Unix socket.
    #[arg(long, value_name = "ADDR")]
    pub listen: Option<String>,
}

#[derive(Args, Debug)]
pub struct UpArgs {
    /// Model source (HuggingFace repo, local `.zt`, or catalog model).
    pub source: String,

    /// Managed instance name (defaults to sanitized model basename).
    #[arg(long, value_name = "NAME")]
    pub name: Option<String>,

    /// Engine kind (`cuda`, `cpu`, `metal`, `vulkan`, ...).
    #[arg(long, default_value = "cuda")]
    pub engine: String,

    /// Device(s) to bind (repeatable, e.g. `--device cuda:0`).
    #[arg(long = "device", value_name = "DEV")]
    pub devices: Vec<String>,

    /// Independent data-parallel replica count (`--dp`, default 1).
    #[arg(long, default_value_t = 1)]
    pub dp: u32,

    /// Coupled expert-parallel rank count (`--ep`, default 1).
    #[arg(long, default_value_t = 1)]
    pub ep: u32,

    /// Pipeline-parallel stage count (`--pp`, default 1).
    #[arg(long, default_value_t = 1)]
    pub pp: u32,

    /// Tensor-parallel rank count (`--tp`, default 1).
    #[arg(long, default_value_t = 1)]
    pub tp: u32,

    /// Static CLI floor device budget in bytes (`--budget-device`).
    #[arg(long, value_name = "BYTES")]
    pub budget_device: Option<u64>,

    /// Static CLI yield ratio floor (`0.0..=1.0`, default `0.5`).
    #[arg(long = "yield", default_value_t = 0.5)]
    pub yield_ratio: f32,

    /// Explicit listen address (`host:port`); omitted allocates an ephemeral loopback port.
    #[arg(long, value_name = "ADDR")]
    pub listen: Option<String>,

    /// Maximum sequence context override.
    #[arg(long, value_name = "TOKENS")]
    pub max_context: Option<u32>,

    /// Skip startup hardware measurement (`--no-measure`).
    #[arg(long)]
    pub no_measure: bool,

    /// Target node supervisor endpoint (`unix:/path` or `host:port`).
    #[arg(long, value_name = "ADDR")]
    pub node: Option<String>,
}

#[derive(Args, Debug)]
pub struct DownArgs {
    /// Managed instance name to stop.
    pub name: String,

    /// Target node supervisor endpoint (`unix:/path` or `host:port`).
    #[arg(long, value_name = "ADDR")]
    pub node: Option<String>,
}

#[derive(Args, Debug)]
pub struct PsArgs {
    /// Target node supervisor endpoint (`unix:/path` or `host:port`).
    #[arg(long, value_name = "ADDR")]
    pub node: Option<String>,
}

#[derive(Args, Debug)]
pub struct MemoryArgs {
    /// Managed instance name to adjust.
    pub name: String,

    /// Device budget override in bytes.
    #[arg(long, value_name = "BYTES")]
    pub budget_device: Option<u64>,

    /// Yield ratio (`0.0..=1.0`).
    #[arg(long = "yield", default_value_t = 0.5)]
    pub yield_ratio: f32,

    /// Optional shard scope (`--shard <id>`).
    #[arg(long, value_name = "SHARD")]
    pub shard: Option<u32>,

    /// Target node supervisor endpoint (`unix:/path` or `host:port`).
    #[arg(long, value_name = "ADDR")]
    pub node: Option<String>,
}

fn parse_object_param(given: &str) -> std::result::Result<(String, String), String> {
    let (key, value) = given
        .split_once('=')
        .ok_or_else(|| format!("`{given}` is not `key=value`"))?;
    Ok((key.to_string(), value.to_string()))
}

#[derive(Args, Debug)]
pub struct PoolArgs {
    /// Where the pool serves pages (`host:port`).
    #[arg(long, default_value = "127.0.0.1:7200")]
    pub listen: String,

    /// The gateway's worker port.
    #[arg(long, default_value = "127.0.0.1:8081")]
    pub gateway: String,

    /// Capacity of pinned host DRAM in GiB.
    #[arg(long, default_value_t = 16)]
    pub capacity_gib: usize,

    /// Optional persistent directory backing store.
    #[arg(long, conflicts_with = "objects")]
    pub dir: Option<PathBuf>,

    /// Keep every page sent in an object store through this NIXL storage plugin (`OBJ` for S3).
    #[arg(long)]
    pub objects: Option<String>,

    /// One of the plugin's params, `key=value`; repeatable.
    #[arg(long = "object-param", value_parser = parse_object_param, requires = "objects")]
    pub object_params: Vec<(String, String)>,

    /// Object key prefix; pools sharing a store each need their own.
    #[arg(long, requires = "objects")]
    pub objects_prefix: Option<String>,

    /// Worker id the pool reports under.
    #[arg(long, default_value_t = 1_000_000)]
    pub id: u64,
}

fn build_pie_serve_command(
    pie_bin: &std::path::Path,
    req: &LaunchModelRequest,
    listen_addr: &str,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(pie_bin);
    cmd.args([
        "serve",
        &req.source,
        "--listen",
        listen_addr,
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
    cmd
}

pub async fn run_node(global: GlobalArgs, args: NodeArgs) -> Result<ExitCode> {
    let ctx = crate::daemon::init(
        crate::daemon::BootSpec::node().version(env!("CARGO_PKG_VERSION")),
        global,
    )?;
    let pie_bin = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("pie"));
    let launcher = Arc::new(move |req: &LaunchModelRequest, listen: &str| {
        build_pie_serve_command(&pie_bin, req, listen)
    });
    let supervisor = NodeSupervisor::new(SupervisorConfig::with_launcher(launcher));
    let cancel = CancellationToken::new();

    let (endpoint, server_task) = if let Some(addr) = args.listen.as_deref() {
        let (bound, handle) = serve_tcp(addr, supervisor.clone(), cancel.clone())
            .await
            .with_context(|| format!("bind pie node TCP listener at {addr}"))?;
        (format!("tcp://{bound}"), handle)
    } else {
        #[cfg(unix)]
        {
            let sock = args.socket.unwrap_or_else(default_node_socket);
            let handle = serve_unix(&sock, supervisor.clone(), cancel.clone())
                .await
                .with_context(|| format!("bind pie node Unix socket at {}", sock.display()))?;
            (format!("unix://{}", sock.display()), handle)
        }
        #[cfg(not(unix))]
        {
            let (bound, handle) = serve_tcp("127.0.0.1:7100", supervisor.clone(), cancel.clone())
                .await
                .context("bind pie node TCP listener at 127.0.0.1:7100")?;
            (format!("tcp://{bound}"), handle)
        }
    };

    println!("✓ Node supervisor ready at {endpoint}");
    let shutdown_sup = supervisor.clone();
    let code = ctx
        .run_until_signal(async move {
            cancel.cancel();
            let _ = server_task.await;
            shutdown_sup.shutdown_all().await;
        })
        .await;
    Ok(code)
}

pub async fn run_up(args: UpArgs) -> Result<Answer> {
    anyhow::ensure!(
        args.yield_ratio.is_finite() && (0.0..=1.0).contains(&args.yield_ratio),
        "`--yield` must be a finite value in 0.0..=1.0, got {}",
        args.yield_ratio
    );
    let link = dial_node(args.node.as_deref()).await?;
    let name = args.name.unwrap_or_else(|| {
        args.source
            .rsplit('/')
            .next()
            .unwrap_or("model")
            .to_string()
    });
    let devices = if args.devices.is_empty() {
        if args.engine == "cpu" {
            vec!["cpu:0".to_string()]
        } else {
            vec![format!("{}:0", args.engine)]
        }
    } else {
        args.devices
    };
    let req = LaunchModelRequest {
        name: name.clone(),
        source: args.source,
        engine: args.engine,
        devices,
        dp: args.dp.max(1),
        ep: args.ep.max(1),
        pp: args.pp.max(1),
        tp: args.tp.max(1),
        budget_device_bytes: args.budget_device,
        yield_ratio: args.yield_ratio,
        listen: args.listen,
        max_context: args.max_context,
        no_measure: args.no_measure,
    };
    let running = link.up(req).await?;
    Ok(Answer::did(format!(
        "model `{}` ready at http://{} (pids={:?}, dp={}, ep={}, pp={}, tp={})",
        running.name,
        running.listen_addr,
        running.pids,
        running.dp,
        running.ep,
        running.pp,
        running.tp,
    )))
}

pub async fn run_down(args: DownArgs) -> Result<Answer> {
    let link = dial_node(args.node.as_deref()).await?;
    link.down(&args.name).await?;
    Ok(Answer::did(format!(
        "stopped and drained managed model `{}`",
        args.name
    )))
}

pub async fn run_ps(args: PsArgs) -> Result<Answer> {
    let link = dial_node(args.node.as_deref()).await?;
    let status = link.ps().await?;
    let mut lines = Vec::new();
    let cgroup_str = match status.memory.cgroup_max_bytes {
        Some(max) => format!(
            "cgroup={}/{} (psi10={:.1}%)",
            crate::ui::bytes(status.memory.cgroup_current_bytes.unwrap_or(0)),
            crate::ui::bytes(max),
            status.memory.psi_some_avg10,
        ),
        None => "cgroup=none".to_string(),
    };
    lines.push(format!(
        "node {} ({}) — host avail {}/{} · pie_rss={} · {cgroup_str}",
        status.node_id.0,
        status.hostname,
        crate::ui::bytes(status.memory.available_bytes),
        crate::ui::bytes(status.memory.total_bytes),
        crate::ui::bytes(status.memory.pie_rss_bytes),
    ));
    if status.models.is_empty() {
        lines.push("  (no managed models running)".to_string());
    } else {
        for m in &status.models {
            lines.push(format!(
                "  • {:<20} {:<8} http://{:<20} dp={} ep={} pp={} tp={} yield={:.2} rss={} pids={:?}",
                m.name,
                m.engine,
                m.listen_addr,
                m.dp,
                m.ep,
                m.pp,
                m.tp,
                m.yield_ratio,
                crate::ui::bytes(m.rss_bytes),
                m.pids,
            ));
        }
    }
    Ok(Answer::did(lines.join("\n")))
}

pub async fn run_memory(args: MemoryArgs) -> Result<Answer> {
    anyhow::ensure!(
        args.yield_ratio.is_finite() && (0.0..=1.0).contains(&args.yield_ratio),
        "`--yield` must be a finite value in 0.0..=1.0, got {}",
        args.yield_ratio
    );
    let link = dial_node(args.node.as_deref()).await?;
    let scope = match args.shard {
        Some(id) => BudgetScope::Shard(id),
        None => BudgetScope::All,
    };
    link.set_memory(MemoryOverride {
        name: args.name.clone(),
        scope,
        device_bytes: args.budget_device,
        yield_ratio: args.yield_ratio,
    })
    .await?;
    Ok(Answer::did(format!(
        "updated memory budget for `{}` (device_bytes={:?}, yield={:.2})",
        args.name, args.budget_device, args.yield_ratio
    )))
}

pub async fn serve_pool(
    global: GlobalArgs,
    listen: String,
    gateway: String,
    capacity_gib: usize,
    store: server::PoolStore,
    id: u64,
) -> Result<ExitCode> {
    let ctx = crate::daemon::init(
        crate::daemon::BootSpec::pool().version(env!("CARGO_PKG_VERSION")),
        global,
    )?;
    let capacity = capacity_gib << 30;
    let id = ids::WorkerId(id);
    let task = tokio::spawn(async move {
        if let Err(error) = server::run_pool(&listen, &gateway, capacity, store, id).await {
            tracing::error!(%error, "pool stopped");
        }
    });
    Ok(ctx.run_until_signal(async move { task.abort() }).await)
}

pub async fn run_pool(global: GlobalArgs, args: PoolArgs) -> Result<ExitCode> {
    let store = match (args.dir, args.objects) {
        (Some(dir), _) => server::PoolStore::Dir(dir),
        (None, Some(plugin)) => server::PoolStore::Objects {
            plugin,
            params: args.object_params,
            prefix: args
                .objects_prefix
                .unwrap_or_else(|| format!("pie-pool/{}", args.id)),
        },
        (None, None) => server::PoolStore::Memory,
    };
    serve_pool(
        global,
        args.listen,
        args.gateway,
        args.capacity_gib,
        store,
        args.id,
    )
    .await
}
