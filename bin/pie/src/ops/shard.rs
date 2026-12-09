//! `pie shard`: Headless remote Shard daemon (`pie shard --listen --auth-token-file`).

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use anyhow::Result;

#[derive(clap::Args, Debug)]
pub struct ShardArgs {
    /// Listen address for TLS 1.3 shard connections (e.g. `127.0.0.1:9100`).
    #[arg(long, value_name = "ADDR")]
    pub listen: SocketAddr,

    /// Path to the shared-secret bearer token file authenticating incoming coordinators.
    #[arg(long, value_name = "PATH")]
    pub auth_token_file: PathBuf,

    /// Execution backend hosted by this shard (`cpu`, `cuda`, `vulkan`, `wgpu`).
    #[arg(long, default_value = "cpu", value_name = "ENGINE")]
    pub engine: String,

    /// Device selector for GPU shard backends (e.g. `cuda:0`, `vulkan:0`, `wgpu:0`).
    #[arg(long, value_name = "DEV")]
    pub device: Option<String>,

    /// Optional deterministic weight seed for CPU shard testing without a `.zt` file.
    #[arg(long, value_name = "SEED")]
    pub seed: Option<u64>,

    /// Optional local checkpoint artifact/snapshot override for heterogeneous PP stages.
    #[arg(long, value_name = "PATH")]
    pub checkpoint: Option<PathBuf>,

    /// Teardown grace (`ABORT_GRACE`) in milliseconds before POSIX `_exit(2)` on fatal peer loss.
    #[arg(long, default_value_t = 2000, value_name = "MS")]
    pub abort_grace_ms: u64,

    /// Optional base TCP data port advertised to peer shards for direct P2P /
    /// stage-local communicators under `--pp-topology full-mesh|ring` or `--topology`.
    #[arg(long, value_name = "PORT")]
    pub comm_port: Option<u16>,

    /// Optional interface IP(s) advertised to peers (repeatable for multi-subnet
    /// point-to-point TB5 links, e.g. `--comm-advertise 10.0.1.2 --comm-advertise 10.0.2.2`).
    #[arg(long = "comm-advertise", value_name = "IP")]
    pub comm_advertise: Vec<String>,

    /// This machine's device memory budget in bytes: a load takes no more of
    /// the device than it, whatever budget the coordinator states (the
    /// lesser of the two binds). The device is this machine's, so its
    /// budget is stated here.
    #[arg(long, value_name = "BYTES")]
    pub budget_device: Option<u64>,

    /// Where this machine keeps its shares of handle snapshots (each shard
    /// keeps its heads and layers of a snapshot on its own disk). Default:
    /// `$PIE_HOME/snapshots/shards`.
    #[arg(long, value_name = "DIR")]
    pub snapshot_dir: Option<PathBuf>,
}

pub async fn run_shard(
    global: crate::args::GlobalArgs,
    diag: Option<String>,
    args: ShardArgs,
) -> Result<ExitCode> {
    let ctx = crate::daemon::init(
        crate::daemon::BootSpec::pie().version(env!("CARGO_PKG_VERSION")),
        global,
    )?;

    let cfg = server::shard_host::ShardHostConfig {
        listen: args.listen,
        auth_token_file: args.auth_token_file,
        engine: args.engine.clone(),
        device: args.device,
        seed: args.seed,
        checkpoint: args.checkpoint,
        abort_grace: Duration::from_millis(args.abort_grace_ms),
        exit_on_fatal_disconnect: true,
        home: artifact::paths::pie_home(),
        data_port: args.comm_port,
        comm_advertise: args.comm_advertise,
        diagnostics: diag,
        budget_device: args.budget_device,
        snapshot_dir: args.snapshot_dir,
    };

    let server = server::shard_host::start(cfg)?;
    let bound = server.bound_addr();
    tracing::info!(%bound, engine = %args.engine, "pie shard TLS 1.3 daemon listening");
    println!("✓ Shard ready at tls://{bound} (engine={})", args.engine);

    Ok(ctx
        .run_until_signal(async move {
            server.shutdown();
        })
        .await)
}
