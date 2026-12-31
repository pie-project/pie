//! `pie-tune kernel`: a target's kernel specs as a load finds them, and the
//! checks of one manifest and of a folder laid over the built-in ones.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
use clap::{Args, Subcommand};

use crate::ui::{Answer, Mark, Palette};

#[derive(Subcommand, Debug)]
pub enum KernelCmd {
    /// List active built-in and `--kernels-dir` overlaid kernel specs for a target.
    List(ListArgs),

    /// Validate a `.poem` pattern or kernel manifest (`pattern_def` / `optim` / `kernel`).
    Check(CheckArgs),

    /// Check a folder of kernels laid over the built-in ones as a load reads it (`--kernels-dir`).
    /// It compiles no source and runs no `configure`: a load does.
    Test(TestArgs),
}

#[derive(Args, Debug)]
pub struct ListArgs {
    /// Backend target (`cuda`, `rocm`, `metal`, `gpu`, `xla`).
    #[arg(short = 't', long, default_value = "cuda")]
    pub target: String,
}

#[derive(Args, Debug)]
pub struct CheckArgs {
    /// Path to a `.poem` pattern or kernel manifest.
    pub file: PathBuf,
}

#[derive(Args, Debug)]
pub struct TestArgs {
    /// Folder of `<target>/**/*.poem` manifests and the sources they name.
    pub dir: PathBuf,
    /// Backend target (`cuda`, `rocm`, `metal`, `gpu`, `xla`).
    #[arg(short = 't', long, default_value = "cuda")]
    pub target: String,
}

#[derive(serde::Serialize)]
struct SpecRow {
    symbol: String,
    form: String,
    stage: String,
    capability: String,
    unconditional: bool,
    may_decline: bool,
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
                "  {}{} stage={} cap={} uncond={} decline={} prio={}",
                s.symbol, form, s.stage, s.capability, s.unconditional, s.may_decline, s.priority
            );
        }
    }
}

#[derive(serde::Serialize)]
struct SimpleReport {
    action: String,
    detail: String,
}

impl crate::ui::Report for SimpleReport {
    fn render(&self, palette: &Palette) {
        println!(
            "{} {}: {}",
            Mark::Did.render(palette),
            self.action,
            self.detail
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
                    may_decline: s.may_decline,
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
            let path_str = args.file.to_string_lossy();
            let library =
                poem_compiler::catalog::read_library(poem_compiler::catalog::models_dir())?;
            let libs: Vec<(&str, &str)> = library
                .iter()
                .map(|(name, text)| (name.as_str(), text.as_str()))
                .collect();
            let (pats, specs) = poem::star::pattern::eval_backend_source(&path_str, &src, &libs)?;
            Ok(Answer::report(SimpleReport {
                action: "check".into(),
                detail: format!(
                    "{} validated ({} pattern(s), {} kernel spec(s))",
                    args.file.display(),
                    pats.len(),
                    specs.len()
                ),
            }))
        }
        KernelCmd::Test(args) => {
            let laid = overlaid_specs(&args.dir, &args.target)?;
            Ok(Answer::report(SimpleReport {
                action: "test".into(),
                detail: format!(
                    "{laid} kernel spec(s) of `{}` changed or added by {}; a load compiles \
                     their sources",
                    args.target,
                    args.dir.display()
                ),
            }))
        }
    }
}

/// How many kernel specs of `target` the folder `dir` changes or adds, read as
/// a load reads it: a manifest that does not evaluate, or a spec
/// that reads an attribute nothing declares, is refused.
fn overlaid_specs(dir: &Path, target: &str) -> Result<usize> {
    ensure!(dir.is_dir(), "{} is no directory", dir.display());
    let mut patterns = poem_compiler::kernels::builtin_patterns(target).to_vec();
    let mut specs = poem_compiler::kernels::builtin_specs(target).to_vec();
    let built_in: HashSet<[u8; 32]> = specs.iter().map(|spec| spec.impl_hash).collect();
    poem_compiler::kernels::try_overlay_user_dir(dir, target, &mut patterns, &mut specs)
        .map_err(|why| anyhow!("{why}"))?;
    let laid = (specs.iter())
        .filter(|spec| !built_in.contains(&spec.impl_hash))
        .count();
    ensure!(
        laid > 0,
        "{} lays no kernel over the built-in ones of `{target}` (looked in {})",
        dir.display(),
        dir.join(target).display()
    );
    Ok(laid)
}
