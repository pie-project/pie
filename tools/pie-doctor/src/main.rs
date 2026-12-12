//! Hardware, stateless configuration, catalog, and teacher-forced logit
//! diagnostics CLI (`pie-doctor`).

use daemon::ui;

mod doctor;
mod logits;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, anyhow};
use clap::{Parser, Subcommand};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-doctor",
    version,
    about = "Pie hardware, configuration, catalog, and teacher-forced logit diagnostics",
    disable_help_subcommand = true
)]
struct Cli {
    /// Optional explicit config file (`config.toml`) to validate and inspect.
    #[arg(long, short = 'c', global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Tracing log level filter.
    #[arg(long, global = true, default_value = "warn")]
    log_level: String,

    /// Optional derived cache directory override (`~/.cache/pie` or `~/Library/Caches/pie` by default).
    #[arg(long, global = true, value_name = "DIR")]
    cache_dir: Option<PathBuf>,

    /// Optional `.poem` model catalog overlay directory.
    #[arg(long, global = true, value_name = "DIR")]
    models_dir: Option<PathBuf>,

    /// Optional `.poem` kernel manifest overlay directory.
    #[arg(long, global = true, value_name = "DIR")]
    kernels_dir: Option<PathBuf>,

    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Inspect hardware, compiled engines, language runtimes, catalog, and `--config` (default).
    Check,

    /// Run teacher-forced prefill + decode over a fixed token sequence and dump logits/logprobs.
    Logits(logits::LogitsArgs),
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
    daemon::init_observability(&cli.log_level);
    poem_compiler::kernels::set_kernel_overlay_dir(cli.kernels_dir.clone());

    match cli.command {
        None | Some(Command::Check) => {
            let opts = doctor::DoctorOptions {
                config: cli.config,
                cache_dir: cli.cache_dir,
                models_dir: cli.models_dir,
                kernels_dir: cli.kernels_dir,
            };
            let answer = tokio::task::spawn_blocking(move || doctor::run(&opts)).await??;
            let code = answer.code();
            ui::present(answer, cli.json)?;
            Ok(code)
        }
        Some(Command::Logits(args)) => {
            if let Some(dir) = &cli.models_dir {
                runtime::catalog::overlay_dir(dir).map_err(|e| anyhow!("{}", e.0))?;
            }
            let config = cli.config;
            let cache_dir = cli.cache_dir;
            let models_dir_set = cli.models_dir.is_some();
            let kernels_dir_set = cli.kernels_dir.is_some();
            let json_mode = cli.json;
            tokio::task::spawn_blocking(move || {
                logits::run(
                    args,
                    config.as_deref(),
                    cache_dir.as_deref(),
                    models_dir_set,
                    kernels_dir_set,
                    json_mode,
                )
            })
            .await??;
            Ok(ExitCode::SUCCESS)
        }
    }
}
