//! `pie kernel`: inspect built-in static kernel catalogs and validate drop-in `.star` manifests.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Subcommand};

use crate::ui::{Answer, Mark, Palette};

#[derive(Subcommand, Debug)]
pub enum KernelCmd {
    /// List active built-in and `$PIE_HOME/kernels/` overlaid kernel specs for a target.
    List(ListArgs),

    /// Validate a `.star` pattern or optimization manifest (`pattern_def` / `optim`).
    Check(CheckArgs),
}

#[derive(Args, Debug)]
pub struct ListArgs {
    /// Backend target (`cuda`, `rocm`, `metal`, `gpu`, `xla`).
    #[arg(short = 't', long, default_value = "cuda")]
    pub target: String,
}

#[derive(Args, Debug)]
pub struct CheckArgs {
    /// Path to a `.star` pattern or optimization manifest.
    pub file: PathBuf,
}

#[derive(serde::Serialize)]
struct SpecRow {
    symbol: String,
    form: String,
    stage: String,
    capability: String,
    unconditional: bool,
    priority: u32,
}

#[derive(serde::Serialize)]
struct ListReport {
    target: String,
    specs: Vec<SpecRow>,
}

impl crate::ui::Report for ListReport {
    fn render(&self, palette: &Palette) {
        println!(
            "{} target={} ({} kernel spec(s))",
            Mark::Did.render(palette),
            self.target,
            self.specs.len(),
        );
        for s in &self.specs {
            let form = if s.form.is_empty() {
                String::new()
            } else {
                format!(" [{}]", s.form)
            };
            println!(
                "  {}{} stage={} cap={} uncond={} prio={}",
                s.symbol, form, s.stage, s.capability, s.unconditional, s.priority
            );
        }
    }
}

#[derive(serde::Serialize)]
struct CheckReport {
    file: String,
    kind: String,
    entries: usize,
}

impl crate::ui::Report for CheckReport {
    fn render(&self, palette: &Palette) {
        println!(
            "{} {} validated ({}, {} entry/entries)",
            Mark::Did.render(palette),
            self.file,
            self.kind,
            self.entries,
        );
    }
}

pub fn run(cmd: KernelCmd) -> Result<Answer> {
    match cmd {
        KernelCmd::List(args) => {
            let catalog = poem_compiler::kernels::load_catalog(&args.target);
            let specs = catalog
                .specs
                .into_iter()
                .map(|s| SpecRow {
                    symbol: s.symbol,
                    form: s.form,
                    stage: format!("{:?}", s.stage),
                    capability: format!("{:?}", s.abi.infer_capability()),
                    unconditional: s.unconditional,
                    priority: s.priority,
                })
                .collect();
            Ok(Answer::report(ListReport {
                target: args.target,
                specs,
            }))
        }
        KernelCmd::Check(args) => {
            let src = std::fs::read_to_string(&args.file)
                .with_context(|| format!("failed to read {}", args.file.display()))?;
            let fname = args
                .file
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "manifest.star".to_owned());
            if src.contains("pattern_def(") {
                let pats = poem::star::pattern::eval_pattern_source(&fname, &src, &[])?;
                Ok(Answer::report(CheckReport {
                    file: args.file.display().to_string(),
                    kind: "pattern".to_owned(),
                    entries: pats.len(),
                }))
            } else {
                let specs = poem::star::pattern::eval_optim_source(&fname, &src)?;
                Ok(Answer::report(CheckReport {
                    file: args.file.display().to_string(),
                    kind: "optim".to_owned(),
                    entries: specs.len(),
                }))
            }
        }
    }
}
