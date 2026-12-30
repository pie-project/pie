//! Disaggregated KV and hybrid state page pool daemon (`pie-pool`).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use daemon::{BootSpec, GlobalArgs};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-pool",
    version,
    about = "Disaggregated KV and hybrid state page pool daemon for Pie"
)]
struct Cli {
    #[command(flatten)]
    global: GlobalArgs,

    /// Where the pool serves pages (`host:port`).
    #[arg(long, default_value = "127.0.0.1:7200")]
    listen: String,

    /// Upstream cluster controller address (`host:port` or `unix:/path`).
    #[arg(long, default_value = "127.0.0.1:7000")]
    controller: String,

    /// Capacity of pinned host DRAM in GiB.
    #[arg(long, default_value_t = 16)]
    capacity_gib: usize,

    /// Optional persistent directory backing store.
    #[arg(long)]
    dir: Option<PathBuf>,
}

fn main() -> ExitCode {
    run_main()
}

#[tokio::main]
async fn run_main() -> ExitCode {
    match run().await {
        Ok(code) => code,
        Err(err) => {
            eprintln!("pie-pool: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    let store = cli
        .dir
        .map_or(pool::PoolStore::Memory, pool::PoolStore::Dir);

    let ctx = daemon::init(
        BootSpec::new("pool")
            .default_metrics_listen("127.0.0.1:9100")
            .version(env!("CARGO_PKG_VERSION")),
        cli.global,
    )?;
    let capacity = cli.capacity_gib << 30;
    let handle = pool::run(&cli.listen, &cli.controller, capacity, store).await?;
    Ok(ctx
        .run_until_signal(async move { handle.shutdown().await })
        .await)
}
