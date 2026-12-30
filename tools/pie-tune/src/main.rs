//! Hardware profile measurement and kernel manifest verification/tuning CLI
//! (`pie-tune`).

use daemon::ui;

mod kernel_cmd;
mod profile_cmd;
mod tune_cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-tune",
    version,
    about = "Hardware device profile measurement, and kernel manifest tuning tool",
    disable_help_subcommand = true
)]
struct Cli {
    /// Derived cache directory (`~/.cache/pie` or `~/Library/Caches/pie` by default).
    #[arg(long, global = true, value_name = "DIR")]
    cache_dir: Option<PathBuf>,

    /// Optional `.poem` kernel manifest overlay directory.
    #[arg(long, global = true, value_name = "DIR")]
    kernels_dir: Option<PathBuf>,

    /// Optional `.poem` model catalog overlay directory.
    #[arg(long, global = true, value_name = "DIR")]
    models_dir: Option<PathBuf>,

    /// Tracing log level filter.
    #[arg(long, global = true, default_value = "warn")]
    log_level: String,

    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    json: bool,

    #[command(flatten)]
    device: tune_cmd::DeviceArgs,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Measure this machine's GPU device and write its profile (default when no subcommand is given).
    Device(tune_cmd::DeviceArgs),

    /// Export cached measurements, host covers, and bodies records into committed profile form.
    Export(tune_cmd::ExportArgs),

    /// Inspect checked-in or cached device profiles (`schema`, `list`, `dump`, `export`).
    Profile {
        #[command(subcommand)]
        cmd: profile_cmd::ProfileCmd,
    },

    /// Inspect, validate, build, verify out-of-process, or tune `.poem` kernel manifests.
    Kernel {
        #[command(subcommand)]
        cmd: kernel_cmd::KernelCmd,
    },
}

fn main() -> ExitCode {
    ui::die_quietly_on_closed_pipe();
    run_main()
}

#[tokio::main]
async fn run_main() -> ExitCode {
    let cli = Cli::parse();
    let json_mode = cli.json;
    match execute(cli).await {
        Ok(code) => code,
        Err(error) => {
            if json_mode {
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": false,
                        "error": format!("{error:#}"),
                    })
                );
            } else {
                ui::report_error(&error);
            }
            ExitCode::FAILURE
        }
    }
}

async fn execute(cli: Cli) -> Result<ExitCode> {
    if cli.command.is_some() && cli.device != tune_cmd::DeviceArgs::default() {
        anyhow::bail!(
            "top-level device-tuning flags cannot be combined with a subcommand; \
             pass `pie-tune [FLAGS]` or `pie-tune device [FLAGS]`"
        );
    }
    daemon::init_observability(&cli.log_level);

    if let Some(dir) = &cli.models_dir {
        runtime::catalog::overlay_dir(dir).map_err(|e| anyhow!("{}", e.0))?;
    }
    poem_compiler::kernels::set_kernel_overlay_dir(cli.kernels_dir.clone());

    let cache_dir = cli
        .cache_dir
        .unwrap_or_else(daemon::paths::default_cache_dir);
    let globals = kernel_cmd::KernelGlobals {
        log_level: cli.log_level.clone(),
        kernels_dir: cli.kernels_dir.clone(),
        models_dir: cli.models_dir.clone(),
    };

    let answer = match cli.command {
        None => {
            let device = cli.device;
            tokio::task::spawn_blocking(move || tune_cmd::run_device(device, &cache_dir)).await??
        }
        Some(Command::Device(args)) => {
            tokio::task::spawn_blocking(move || tune_cmd::run_device(args, &cache_dir)).await??
        }
        Some(Command::Export(args)) => {
            tokio::task::spawn_blocking(move || tune_cmd::run_export(args, &cache_dir)).await??
        }
        Some(Command::Profile { cmd }) => {
            tokio::task::spawn_blocking(move || profile_cmd::run(cmd, &cache_dir)).await??
        }
        Some(Command::Kernel { cmd }) => {
            tokio::task::spawn_blocking(move || kernel_cmd::run(cmd, &globals)).await??
        }
    };

    let code = answer.code();
    ui::present(answer, cli.json)?;
    Ok(code)
}
