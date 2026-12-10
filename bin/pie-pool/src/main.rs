//! Disaggregated KV and hybrid state page pool daemon (`pie-pool`).

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use daemon::{BootSpec, GlobalArgs};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn parse_object_param(given: &str) -> std::result::Result<(String, String), String> {
    let (key, value) = given
        .split_once('=')
        .ok_or_else(|| format!("`{given}` is not `key=value`"))?;
    Ok((key.to_string(), value.to_string()))
}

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

    /// The gateway's worker port (`host:port`).
    #[arg(long, default_value = "127.0.0.1:8081")]
    gateway: String,

    /// Capacity of pinned host DRAM in GiB.
    #[arg(long, default_value_t = 16)]
    capacity_gib: usize,

    /// Optional persistent directory backing store.
    #[arg(long, conflicts_with = "objects")]
    dir: Option<PathBuf>,

    /// Keep every page sent in an object store through this NIXL storage plugin (`OBJ` for S3).
    #[arg(long)]
    objects: Option<String>,

    /// One of the plugin's params, `key=value`; repeatable.
    #[arg(long = "object-param", value_parser = parse_object_param, requires = "objects")]
    object_params: Vec<(String, String)>,

    /// Object key prefix; pools sharing a store each need their own.
    #[arg(long, requires = "objects")]
    objects_prefix: Option<String>,

    /// Worker id the pool reports under.
    #[arg(long, default_value_t = 1_000_000)]
    id: u64,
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
            eprintln!("pie-pool: {err:#}");
            ExitCode::FAILURE
        }
    }
}

async fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();
    let store = match (cli.dir, cli.objects) {
        (Some(dir), _) => pool::PoolStore::Dir(dir),
        (None, Some(plugin)) => pool::PoolStore::Objects {
            plugin,
            params: cli.object_params,
            prefix: cli
                .objects_prefix
                .unwrap_or_else(|| format!("pie-pool/{}", cli.id)),
        },
        (None, None) => pool::PoolStore::Memory,
    };

    let ctx = daemon::init(
        BootSpec::new("pool")
            .default_metrics_listen("127.0.0.1:9100")
            .version(env!("CARGO_PKG_VERSION")),
        cli.global,
    )?;
    let capacity = cli.capacity_gib << 30;
    let id = ids::WorkerId(cli.id);
    let handle = pool::run(&cli.listen, &cli.gateway, capacity, store, id).await?;
    Ok(ctx
        .run_until_signal(async move { handle.shutdown().await })
        .await)
}
