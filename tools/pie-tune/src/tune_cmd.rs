//! `pie-tune`: device profile measurement and cache exports via [`tune::session`].

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use clap::Args;
use tune::session::{SessionOptions, export_home, run_session};

use crate::profile_cmd::text;
use crate::ui::{self, Answer, Palette};

#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceArgs {
    /// Backend to tune (`cuda`, `metal`, `vulkan`); required only when multiple tunable backends are compiled in.
    pub backend: Option<String>,

    /// Explicit `.toml` file path to write the measured profile to (`config.toml` `[engine] profile`);
    /// omit to store in `<cache_dir>/profiles/`.
    #[arg(long = "out", short = 'o', value_name = "FILE")]
    pub output: Option<PathBuf>,

    /// Measure the full grid (about an hour) rather than the quick grid (minutes).
    #[arg(long)]
    pub full: bool,

    /// Measure and print the profile without writing to disk.
    #[arg(long)]
    pub dry_run: bool,

    /// Explicit `.zt` model file or directory to serve end-to-end under today's profile and the tuned one.
    #[arg(long, value_name = "PATH")]
    pub check: Vec<String>,

    /// Skip the end-to-end check.
    #[arg(long)]
    pub no_check: bool,

    /// Write the profile even if the end-to-end check finds it slower.
    #[arg(long)]
    pub force: bool,

    /// Refit cached measurements from the previous run without measuring again.
    #[arg(long)]
    pub refit: bool,

    /// Check the load-time rung estimate against `.zt` model(s); writes nothing.
    #[arg(long, num_args = 0.., value_name = "PATH")]
    pub check_estimate: Option<Vec<String>>,

    /// With `--check-estimate`: dissect these rung widths (comma-separated).
    #[arg(long, value_delimiter = ',', requires = "check_estimate")]
    pub dissect: Vec<u32>,

    /// Run the `[rates]` measurement step alone.
    #[arg(long, conflicts_with = "check_estimate")]
    pub rates: bool,

    /// Serving mix candidates are judged by (`prompt,1,4,8`).
    #[arg(long, value_name = "PROMPT,1,4,8")]
    pub mix: Option<String>,

    /// The architecture serving the check models (`qwen35.poem`), as
    /// `[model] arch`.
    #[arg(long, value_name = "FILE|PATH")]
    pub arch: Option<String>,

    /// One of the architecture's arguments (`-a size=d0p8b`). Repeatable.
    #[arg(short = 'a', long = "arg", value_name = "KEY=VAL", requires = "arch")]
    pub args: Vec<String>,
}

#[derive(Args, Debug)]
pub struct ExportArgs {
    /// Engine whose cached measurements to export (`vulkan`, `wgpu`, `cuda`, `metal`).
    #[arg(long)]
    pub engine: String,

    /// Device ordinal (`0` by default).
    #[arg(long, value_name = "N")]
    pub device: Option<u32>,

    /// Target directory to write committed profile / covers / bodies files into.
    #[arg(long, short = 'o', value_name = "DIR")]
    pub out: PathBuf,
}

pub fn run_device(args: DeviceArgs, cache_dir: &Path) -> Result<Answer> {
    let palette = Palette::for_stream(ui::Stream::Stderr);
    let mut say = |line: &str| eprintln!("{}", palette.dim(line));
    let opts = SessionOptions {
        backend: args.backend,
        output: args.output,
        full: args.full,
        dry_run: args.dry_run,
        check: args.check,
        no_check: args.no_check,
        force: args.force,
        refit: args.refit,
        check_estimate: args.check_estimate,
        dissect: args.dissect,
        rates: args.rates,
        mix: args.mix,
        arch: args.arch,
        args: args.args,
    };
    run_session(&opts, cache_dir, &mut say)
        .map(text)
        .map_err(|e| anyhow!(e))
}

pub fn run_export(args: ExportArgs, cache_dir: &Path) -> Result<Answer> {
    export_home(&args.engine, args.device, &args.out, cache_dir)
        .map(text)
        .map_err(|e| anyhow!(e))
}
