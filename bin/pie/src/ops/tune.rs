//! `pie tune`: CLI frontend delegating device profile tuning and home exports to [`tune::session`].

use anyhow::{Result, anyhow};
use artifact::paths;
use clap::{Args, Subcommand};
use tune::session::{SessionOptions, export_home, run_session};

use super::profile::text;
use crate::ui::{self, Answer, Palette};

#[derive(Args, Debug)]
pub struct TuneArgs {
    #[command(subcommand)]
    pub cmd: Option<TuneCmd>,

    /// The backend to tune; needed only where this build hosts several.
    pub backend: Option<String>,

    /// Measure the whole grid (about an hour) rather than the quick one
    /// (minutes). Expected for a profile you contribute.
    #[arg(long)]
    pub full: bool,

    /// Measure and print the profile, but write nothing.
    #[arg(long)]
    pub dry_run: bool,

    /// A deployment to serve end to end under today's profile and the
    /// tuned one, by name or substring; repeatable. Without it, the
    /// smallest imported artifact.
    #[arg(long)]
    pub check: Vec<String>,

    /// Skip the end-to-end check.
    #[arg(long)]
    pub no_check: bool,

    /// Write the profile even if the end-to-end check finds it slower.
    #[arg(long)]
    pub force: bool,

    /// Fit the measurements the last run kept, without measuring again.
    #[arg(long)]
    pub refit: bool,

    /// Check the estimate the load weighs its top rung by. Writes nothing.
    #[arg(long, num_args = 0..)]
    pub check_estimate: Option<Vec<String>>,

    /// With `--check-estimate`: also dissect these rung widths (comma separated).
    #[arg(long, value_delimiter = ',', requires = "check_estimate")]
    pub dissect: Vec<u32>,

    /// Run the `[rates]` step alone.
    #[arg(long, conflicts_with = "check_estimate")]
    pub rates: bool,

    /// The serving mix a candidate is judged by: `prompt,1,4,8`.
    #[arg(long, value_name = "PROMPT,1,4,8")]
    pub mix: Option<String>,
}

#[derive(Subcommand, Debug)]
pub enum TuneCmd {
    /// Write a device's stored measurements as a committed measured profile.
    Export {
        /// The engine whose stored measurements to write: `vulkan`, `wgpu`, `cuda`.
        #[arg(long)]
        engine: String,
        /// The device, by number (`vulkan:<n>`); the first without it.
        #[arg(long, value_name = "N")]
        device: Option<u32>,
        /// The directory to write into: the engine's `profiles/`.
        #[arg(long, value_name = "DIR")]
        out: std::path::PathBuf,
    },
}

pub fn run(args: TuneArgs) -> Result<Answer> {
    let home = paths::pie_home();
    if let Some(TuneCmd::Export {
        engine,
        device,
        out,
    }) = &args.cmd
    {
        return export_home(engine, *device, out, &home)
            .map(text)
            .map_err(|e| anyhow!(e));
    }
    let palette = Palette::for_stream(ui::Stream::Stderr);
    let mut say = |line: &str| eprintln!("{}", palette.dim(line));
    let opts = SessionOptions {
        backend: args.backend,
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
    };
    run_session(&opts, &home, &mut say)
        .map(text)
        .map_err(|e| anyhow!(e))
}
