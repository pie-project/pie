use std::process::ExitCode;

use clap::{Parser, Subcommand};
use pie::{ops, ui};
#[derive(Parser, Debug)]
#[command(
    name = "pie",
    version,
    about = "Pie — Programmable Inference Engine (standalone)",
    disable_help_subcommand = true
)]
struct Cli {
    #[command(flatten)]
    global: pie::args::GlobalArgs,

    #[arg(long, global = true)]
    json: bool,

    #[arg(long, global = true, value_name = "WORDS")]
    diag: Option<String>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Serve(ServeArgs),

    Run(ops::run::RunArgs),

    Model {
        #[command(subcommand)]
        cmd: ops::model::ModelCmd,
    },

    Cache {
        #[command(subcommand)]
        cmd: ops::cache::CacheCmd,
    },

    Config {
        #[command(subcommand)]
        cmd: ops::config::ConfigCmd,
    },

    Inferlet {
        #[command(subcommand)]
        cmd: ops::inferlet::InferletCmd,
    },

    Language {
        #[command(subcommand)]
        cmd: ops::language::LanguageCmd,
    },

    Profile {
        #[command(subcommand)]
        cmd: ops::profile::ProfileCmd,
    },

    /// Inspect built-in kernel catalogs or validate drop-in `.star` manifests.
    Kernel {
        #[command(subcommand)]
        cmd: ops::kernel::KernelCmd,
    },

    /// Measure this machine's device and write its profile.
    Tune(ops::tune::TuneArgs),

    /// Low-level diagnostics (teacher-forced logit dumps).
    Debug {
        #[command(subcommand)]
        cmd: ops::debug::DebugCmd,
    },

    Doctor,
}

#[derive(clap::Args, Debug)]
struct ServeArgs {
    /// Time no device measurement at load (`[engine] measure = false`):
    /// each rate, curve and settle no stored or committed profile states is
    /// served by the engine's estimate, named in the load log, and nothing
    /// is stored. Vulkan, wgpu, and a one-device cuda engine (CUDA or ROCm).
    #[arg(long)]
    no_measure: bool,

    /// Disable all custom kernel packs and run purely on the Reference Floor
    /// (`PIE_NO_KERNELS=1`, N6.2 Day-0 Model Portability verification).
    #[arg(long)]
    no_kernels: bool,
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn die_quietly_on_closed_pipe() {
    // SAFETY: setting a signal disposition to SIG_DFL before any threads that
    // could observe a different one. This is the documented workaround for
    // rust-lang/rust#62569.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
}

#[cfg(not(unix))]
fn die_quietly_on_closed_pipe() {}

// Every work queue a CUDA context may have, set before CUDA's first call
// reads the count and before any thread (the runtime's) runs: an
// expert-parallel group of four or eight ranks on one device needs more
// than the default eight, and refuses to wire without them.
#[cfg(all(target_os = "linux", feature = "engine-cuda"))]
#[used]
#[allow(unsafe_code)]
#[unsafe(link_section = ".init_array")]
static CUDA_WORK_QUEUES: extern "C" fn() = {
    extern "C" fn queues() {
        if std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS").is_none() {
            // SAFETY: a constructor, before main and before any thread.
            unsafe { std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", "32") };
        }
    }
    queues
};

fn report(error: &anyhow::Error) {
    let palette = ui::Palette::for_stream(ui::Stream::Stderr);
    eprintln!("{} {error}", ui::Mark::Blocked.render(&palette));
    for cause in error.chain().skip(1) {
        for line in cause.to_string().lines() {
            eprintln!("  {}", palette.dim(line));
        }
    }
}

fn main() -> ExitCode {
    // A region's compile, asked of this program by itself: before anything
    // else, and no subcommand of the command line.
    #[cfg(feature = "rocm")]
    {
        if let Some(code) = runtime::engine::region_compiler::main_if_asked() {
            return code;
        }
        runtime::engine::region_compiler::register();
    }
    command()
}

#[tokio::main]
async fn command() -> ExitCode {
    die_quietly_on_closed_pipe();
    match run().await {
        Ok(code) => code,
        Err(error) => {
            report(&error);
            ExitCode::FAILURE
        }
    }
}

async fn run() -> anyhow::Result<ExitCode> {
    let cli = Cli::parse();

    if let Command::Serve(args) = &cli.command {
        if args.no_kernels {
            #[allow(unsafe_code)]
            // SAFETY: called once at CLI startup before spawning any worker threads.
            unsafe {
                std::env::set_var("PIE_NO_KERNELS", "1");
            }
        }
        return serve(cli.global, cli.diag.as_deref(), args.no_measure).await;
    }

    pie::daemon::init_command(&cli.global);

    let answer = match cli.command {
        Command::Serve(_) => unreachable!("serve returns before the op dispatch"),

        Command::Model { cmd } => {
            let global = cli.global.clone();
            tokio::task::spawn_blocking(move || ops::model::run(cmd, &global, cli.json)).await??
        }

        Command::Cache { cmd } => {
            tokio::task::spawn_blocking(move || ops::cache::run(cmd)).await??
        }
        Command::Doctor => {
            let global = cli.global.clone();
            tokio::task::spawn_blocking(move || ops::doctor::run(&global)).await??
        }

        Command::Run(args) => ops::run::run(&cli.global, args, cli.diag.as_deref()).await?,
        Command::Config { cmd } => ops::config::run(cmd, &cli.global).await?,
        Command::Inferlet { cmd } => ops::inferlet::run(cmd).await?,
        Command::Language { cmd } => {
            tokio::task::spawn_blocking(move || ops::language::run(cmd)).await??
        }
        Command::Profile { cmd } => {
            tokio::task::spawn_blocking(move || ops::profile::run(cmd)).await??
        }
        Command::Kernel { cmd } => {
            tokio::task::spawn_blocking(move || ops::kernel::run(cmd)).await??
        }
        Command::Tune(args) => tokio::task::spawn_blocking(move || ops::tune::run(args)).await??,
        Command::Debug { cmd } => {
            tokio::task::spawn_blocking(move || ops::debug::run(cmd)).await??
        }
    };

    let code = answer.code();
    ui::present(answer, cli.json)?;
    Ok(code)
}

async fn serve(
    global: pie::args::GlobalArgs,
    diag: Option<&str>,
    no_measure: bool,
) -> anyhow::Result<ExitCode> {
    let ctx = pie::daemon::init(
        pie::daemon::BootSpec::pie().version(env!("CARGO_PKG_VERSION")),
        global,
    )?;
    let (controller, gateway, mut worker) =
        worker::standalone::derive_standalone(ctx.config_str(), Some(ctx.config_path()))?;
    if let Some(words) = diag {
        worker.state_diagnostics(words)?;
    }
    if no_measure {
        worker.skip_measuring()?;
    }
    let handle =
        worker::standalone::run_standalone(controller, gateway, worker, &pie::paths::pie_home())
            .await?;
    tracing::info!(
        listen = %handle.listen_addr,
        worker = %handle.worker_addr,
        "pie standalone serving",
    );
    println!("✓ Server ready at ws://{}", handle.listen_addr);
    // SIGHUP swaps both planes' policies for the file's; nothing else in it
    // is read again.
    let reload = handle.policy_reload();
    let path = ctx.config_path().to_path_buf();
    ctx.on_hangup(move |config| {
        let reload = reload.clone();
        let path = path.clone();
        async move {
            let config = match worker::standalone::derive_standalone(&config, Some(&path)) {
                Ok((_, _, worker)) => worker,
                Err(e) => {
                    tracing::error!(
                        "SIGHUP: the config does not parse, so the policies stand: {e:#}"
                    );
                    return;
                }
            };
            if let Err(e) = reload.reload(&config).await {
                tracing::error!("SIGHUP: {e:#}");
            }
        }
    });
    Ok(ctx
        .run_until_signal(async move { handle.shutdown().await })
        .await)
}
