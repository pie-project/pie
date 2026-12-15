//! Hardware profile measurement, kernel manifest verification/tuning, and
//! fleet runahead sweep CLI (`pie-tune`).

use daemon::ui;

mod kernel_cmd;
mod profile_cmd;
mod sweep;
mod tune_cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, anyhow};
use clap::{Args, Parser, Subcommand, ValueEnum};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-tune",
    version,
    about = "Hardware device profile measurement, kernel manifest tuning, and fleet sweep tool",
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

    /// Warm up and sweep frame-size / dispatch-depth knobs against a running Pie server.
    Sweep(SweepArgs),
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum MetricArg {
    Throughput,
    Latency,
}

impl From<MetricArg> for sweep::Metric {
    fn from(arg: MetricArg) -> Self {
        match arg {
            MetricArg::Throughput => Self::Throughput,
            MetricArg::Latency => Self::LaneP95,
        }
    }
}

#[derive(Args, Debug)]
struct SweepArgs {
    /// Running Pie server address (`host:port`).
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,

    /// Installed inferlet program name to drive across lanes.
    #[arg(long, default_value = "text-completion")]
    program: String,

    /// JSON input payload per concurrent lane (repeatable).
    #[arg(long = "input", default_value = "{}")]
    inputs: Vec<String>,

    /// Host cover of the loaded engine.
    #[arg(long, default_value_t = 1)]
    cover: usize,

    /// Measurement passes per candidate.
    #[arg(long, default_value_t = 3)]
    repeats: usize,

    /// Optional single frame size (`k`); omit to sweep all admissible candidates.
    #[arg(long)]
    frame_size: Option<usize>,

    /// Expected dispatch depth on the target server.
    #[arg(long, default_value_t = 2)]
    dispatch_depth: usize,

    /// Primary ranking metric.
    #[arg(long, value_enum, default_value_t = MetricArg::Throughput)]
    metric: MetricArg,
}

async fn run_sweep(args: SweepArgs) -> Result<ui::Answer> {
    let knobs = sweep::Knobs {
        frame_size: args.frame_size.unwrap_or(1),
        dispatch_depth: args.dispatch_depth,
    };
    anyhow::ensure!(
        knobs.admissible(),
        "{knobs} exceeds admissible runahead bounds (1..={}, 1..={})",
        sweep::Knobs::MAX_FRAME_SIZE,
        sweep::Knobs::MAX_DISPATCH_DEPTH
    );
    sweep::warmup(&args.addr, &args.program, &args.inputs).await?;
    let rounds = vec![
        sweep::measure(
            &args.addr,
            &args.program,
            &args.inputs,
            knobs,
            args.cover,
            args.repeats,
        )
        .await?,
    ];

    let metric: sweep::Metric = args.metric.into();
    let mut best: Option<&sweep::Round> = None;
    let mut out = String::new();
    for r in &rounds {
        if r.is_measurement() && best.is_none_or(|b| r.beats(b, metric)) {
            best = Some(r);
        }
        out.push_str(&format!(
            "{} (staging={}, submit={}): {:.1} tok/s (±{:.1}%), p95={} us (±{:.1}%), failed={}/{}\n",
            r.knobs,
            r.knobs.staging_depth(),
            r.submit_depth(),
            r.throughput_tok_s,
            r.throughput_rel_sigma * 100.0,
            r.lane_p95_us,
            r.lane_p95_rel_sigma * 100.0,
            r.failed_lanes,
            r.repeats * args.inputs.len(),
        ));
    }
    if let Some(winner) = best {
        out.push_str(&format!(
            "best by {}: {} ({:.1})\n",
            metric.label(),
            winner.knobs,
            metric.value(winner)
        ));
    }
    Ok(profile_cmd::text(out))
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
        Some(Command::Sweep(args)) => run_sweep(args).await?,
    };

    let code = answer.code();
    ui::present(answer, cli.json)?;
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn cli_parses_top_level_tune_with_out_and_kernel_verify_internal() {
        let top = Cli::parse_from(["pie-tune", "cuda", "-o", "profile.toml", "--full"]);
        assert!(top.command.is_none());
        assert_eq!(top.device.backend.as_deref(), Some("cuda"));
        assert_eq!(
            top.device.output.as_deref(),
            Some(Path::new("profile.toml"))
        );
        assert!(top.device.full);

        let verify = Cli::parse_from([
            "pie-tune",
            "--cache-dir",
            "/tmp/custom-cache",
            "--json",
            "kernel",
            "verify-internal",
            "--target",
            "cuda",
            "/tmp/pack",
        ]);
        assert!(verify.json);
        assert_eq!(
            verify.cache_dir.as_deref(),
            Some(Path::new("/tmp/custom-cache"))
        );
        assert!(matches!(
            verify.command,
            Some(Command::Kernel {
                cmd: kernel_cmd::KernelCmd::VerifyInternal(_)
            })
        ));
    }
}
