mod logits;
mod sweep;

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};

#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser, Debug)]
#[command(
    name = "pie-dev",
    version,
    about = "Pie internal developer diagnostics, teacher-forced logit dumps, and fleet sweeps"
)]
struct Cli {
    #[arg(long, global = true, value_name = "LEVEL", default_value = "info")]
    log_level: String,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run teacher-forced prefill + decode over a fixed token sequence and dump logits/logprobs.
    Logits(logits::LogitsArgs),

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

    /// Optional single frame size (`k`); omit to sweep all admissible candidates for the server's dispatch depth.
    #[arg(long)]
    frame_size: Option<usize>,

    /// Expected dispatch depth on the target server.
    #[arg(long, default_value_t = 2)]
    dispatch_depth: usize,

    /// Primary ranking metric.
    #[arg(long, value_enum, default_value_t = MetricArg::Throughput)]
    metric: MetricArg,
}

async fn run_sweep(args: SweepArgs) -> Result<()> {
    sweep::warmup(&args.addr, &args.program, &args.inputs).await?;
    let rounds = if let Some(frame_size) = args.frame_size {
        let knobs = sweep::Knobs {
            frame_size,
            dispatch_depth: args.dispatch_depth,
        };
        anyhow::ensure!(
            knobs.admissible(),
            "{knobs} exceeds admissible runahead bounds (1..={}, 1..={})",
            sweep::Knobs::MAX_FRAME_SIZE,
            sweep::Knobs::MAX_DISPATCH_DEPTH
        );
        vec![
            sweep::measure(
                &args.addr,
                &args.program,
                &args.inputs,
                knobs,
                args.cover,
                args.repeats,
            )
            .await?,
        ]
    } else {
        let selected: Vec<sweep::Knobs> = sweep::candidates()
            .into_iter()
            .filter(|k| k.dispatch_depth == args.dispatch_depth)
            .collect();
        sweep::sweep_all(
            &args.addr,
            &args.program,
            &args.inputs,
            &selected,
            args.cover,
            args.repeats,
            |done, total| eprintln!("sweep pass {done}/{total}"),
        )
        .await?
    };

    let metric: sweep::Metric = args.metric.into();
    let mut best: Option<&sweep::Round> = None;
    for r in &rounds {
        if r.is_measurement() && best.is_none_or(|b| r.beats(b, metric)) {
            best = Some(r);
        }
        println!(
            "{} (staging={}, submit={}): {:.1} tok/s (±{:.1}%), p95={} us (±{:.1}%), failed={}/{}",
            r.knobs,
            r.knobs.staging_depth(),
            r.submit_depth(),
            r.throughput_tok_s,
            r.throughput_rel_sigma * 100.0,
            r.lane_p95_us,
            r.lane_p95_rel_sigma * 100.0,
            r.failed_lanes,
            r.repeats * args.inputs.len(),
        );
    }
    if let Some(winner) = best {
        println!(
            "best by {}: {} ({:.1})",
            metric.label(),
            winner.knobs,
            metric.value(winner)
        );
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let filter = runtime::bootstrap::log_filter(&cli.log_level);
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
    runtime::catalog::install(&artifact::paths::models_dir());

    match cli.command {
        Command::Logits(args) => tokio::task::spawn_blocking(move || logits::run(args)).await??,
        Command::Sweep(args) => run_sweep(args).await?,
    }
    Ok(())
}
