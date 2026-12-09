//! Standalone cluster control-plane daemons (`pie controller`, `pie gateway`).

use std::net::SocketAddr;
use std::process::ExitCode;

use clap::Args;

use crate::args::GlobalArgs;
use crate::daemon::{self, BootSpec};

#[derive(Debug, Args)]
pub struct ControllerArgs {
    #[arg(long, value_name = "ADDR")]
    pub listen: Option<String>,
}

#[derive(Debug, Args)]
pub struct GatewayArgs {
    #[arg(long)]
    pub listen: Option<SocketAddr>,

    #[arg(long)]
    pub worker_listen: Option<SocketAddr>,

    #[arg(long)]
    pub controller: Option<String>,
}

pub async fn run_controller(global: GlobalArgs, args: ControllerArgs) -> anyhow::Result<ExitCode> {
    let ctx = daemon::init(
        BootSpec::controller().version(env!("CARGO_PKG_VERSION")),
        global,
    )?;

    let mut config = controller::Config::parse(ctx.config_str())?;
    if let Some(listen) = args.listen {
        config.listen = listen;
    }

    let handle = controller::run(config).await?;
    // SIGHUP swaps the cluster policies for the file's `cluster_policies`; nothing
    // else in it is read again.
    let policies = handle.clone();
    ctx.on_hangup(move |config| {
        let policies = policies.clone();
        async move {
            let specs = match controller::Config::parse(&config) {
                Ok(config) => config.cluster_policies,
                Err(e) => {
                    tracing::error!(
                        "SIGHUP: the config does not parse, so the policies stand: {e:#}"
                    );
                    return;
                }
            };
            if let Err(e) = policies.reload_policies(&specs).await {
                tracing::error!("SIGHUP: {e:#}");
            }
        }
    });
    Ok(ctx
        .run_until_signal(async move { handle.shutdown().await })
        .await)
}

pub async fn run_gateway(global: GlobalArgs, args: GatewayArgs) -> anyhow::Result<ExitCode> {
    let ctx = daemon::init(
        BootSpec::gateway().version(env!("CARGO_PKG_VERSION")),
        global,
    )?;

    let mut cfg = gateway::Config::parse(ctx.config_str())?;
    if let Some(listen) = args.listen {
        cfg.listen = listen;
    }
    if let Some(worker_listen) = args.worker_listen {
        cfg.worker_listen = worker_listen;
    }
    if let Some(controller) = args.controller {
        cfg.controller = controller;
    }

    let handle = gateway::run(cfg).await?;
    Ok(ctx
        .run_until_signal(async move { handle.shutdown().await })
        .await)
}
