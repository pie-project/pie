//! Standalone client-facing ingress and routing daemon (`pie-gateway`).

use std::net::SocketAddr;
use std::process::ExitCode;

use clap::Parser;
use daemon::{BootSpec, GlobalArgs};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-gateway",
    version,
    about = "Take a cluster's requests and route them to its workers (one machine alone: pie-server)"
)]
struct Cli {
    #[command(flatten)]
    global: GlobalArgs,

    /// Client HTTP/WebSocket listen address (`host:port`).
    #[arg(long)]
    listen: Option<SocketAddr>,

    /// Worker multiplexed link listen address (`host:port`).
    #[arg(long)]
    worker_listen: Option<SocketAddr>,

    /// Upstream cluster controller address (`host:port` or `unix:/path`).
    #[arg(long)]
    controller: Option<String>,

    /// The address workers reach this gateway at, where a listener binds
    /// every interface.
    #[arg(long)]
    advertise: Option<std::net::IpAddr>,
}

fn main() -> ExitCode {
    run_main()
}

#[tokio::main]
async fn run_main() -> ExitCode {
    match run().await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("pie-gateway: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    let ctx = daemon::init(
        BootSpec::new("gateway")
            .default_metrics_listen("127.0.0.1:9101")
            .version(env!("CARGO_PKG_VERSION")),
        cli.global,
    )?;

    let mut cfg = gateway::Config::parse(ctx.config_str())?;
    if let Some(listen) = cli.listen {
        cfg.listen = listen;
    }
    if let Some(worker_listen) = cli.worker_listen {
        cfg.worker_listen = worker_listen;
    }
    if let Some(controller) = cli.controller {
        cfg.controller = controller;
    }
    if let Some(advertise) = cli.advertise {
        cfg.advertise = Some(advertise);
    }

    let handle = gateway::run(cfg).await?;
    Ok(ctx
        .run_until_signal(async move { handle.shutdown().await })
        .await)
}
