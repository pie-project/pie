//! Standalone cluster control-plane daemon (`pie-controller`).

use std::process::ExitCode;

use clap::Parser;
use daemon::{BootSpec, GlobalArgs};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-controller",
    version,
    about = "Cluster control-plane and policy daemon for Pie"
)]
struct Cli {
    #[command(flatten)]
    global: GlobalArgs,

    /// Control-plane listen address (`host:port` or `unix:/path`).
    #[arg(long, value_name = "ADDR")]
    listen: Option<String>,
}

fn main() -> ExitCode {
    daemon::watchdog::install_parent_death_watchdog_from_env();
    run_main()
}

#[tokio::main]
async fn run_main() -> ExitCode {
    match run().await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("pie-controller: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    let ctx = daemon::init(
        BootSpec::new("controller")
            .default_metrics_listen("127.0.0.1:9102")
            .version(env!("CARGO_PKG_VERSION")),
        cli.global,
    )?;

    let mut config = controller::Config::parse(ctx.config_str())?;
    if let Some(listen) = cli.listen {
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
