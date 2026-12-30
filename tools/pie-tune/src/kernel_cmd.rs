//! `pie-tune kernel`: inspect built-in static kernel catalogs, export hot `CoverTask`
//! specs, build offline recipes, and verify drop-in packs in an isolated worker
//! process.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Subcommand};

use crate::ui::{Answer, Mark, Palette};

#[derive(Debug, Clone, Default)]
pub struct KernelGlobals {
    pub log_level: String,
    pub kernels_dir: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
}

#[derive(Subcommand, Debug)]
pub enum KernelCmd {
    /// List active built-in and `--kernels-dir` overlaid kernel specs for a target.
    List(ListArgs),

    /// Validate a `.poem` pattern or kernel manifest (`pattern_def` / `optim` / `kernel`).
    Check(CheckArgs),

    /// Export uncovered hot trace spans for a model as `CoverTask` JSON files.
    Export(ExportArgs),

    /// Run an offline kernel recipe build (`build.sh` or `Makefile`) in a pack folder.
    Build(BuildArgs),

    /// Verify a drop-in kernel folder out-of-process (`.poem`, binary/ABI, safety gates).
    Test(TestArgs),

    /// Internal out-of-process worker invoked by `pie-tune kernel test` for crash isolation.
    #[command(hide = true, name = "verify-internal")]
    VerifyInternal(TestArgs),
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
pub struct ExportArgs {
    /// Catalog model name (e.g. `qwen3(layers=2,size=0p6b)`).
    #[arg(long)]
    pub model: String,
    /// Target backend (`cuda`, `rocm`, `metal`, `gpu`, `xla`).
    #[arg(short = 't', long, default_value = "cuda")]
    pub target: String,
    /// Output directory where `CoverTask` JSON files are written.
    #[arg(short = 'o', long)]
    pub out: PathBuf,
    /// Minimum span recurrence count to emit a `CoverTask`.
    #[arg(long, default_value_t = 1)]
    pub min_occurrences: usize,
}

#[derive(Args, Debug)]
pub struct BuildArgs {
    /// Drop-in kernel pack folder containing `build.sh` or `Makefile`.
    pub dir: PathBuf,
}

#[derive(Args, Debug)]
pub struct TestArgs {
    /// Drop-in kernel pack folder containing `<target>/**/*.poem`.
    pub dir: PathBuf,
    /// Backend target (`cuda`, `rocm`, `metal`, `gpu`, `xla`).
    #[arg(short = 't', long, default_value = "cuda")]
    pub target: String,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct CoverTask {
    pub task_id: String,
    pub model: String,
    pub target: String,
    pub span: [u32; 2],
    pub occurrences: usize,
    pub ops: Vec<String>,
    pub buckets: Vec<u32>,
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

pub fn run(cmd: KernelCmd, globals: &KernelGlobals) -> Result<Answer> {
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
        KernelCmd::Export(args) => {
            let tasks =
                export_cover_tasks(&args.model, &args.target, &args.out, args.min_occurrences)?;
            Ok(Answer::report(SimpleReport {
                action: "export".into(),
                detail: format!(
                    "wrote {} CoverTask JSON file(s) for `{}` ({}) to {}",
                    tasks.len(),
                    args.model,
                    args.target,
                    args.out.display()
                ),
            }))
        }
        KernelCmd::Build(args) => {
            let tool = run_offline_recipe_build(&args.dir)?;
            Ok(Answer::report(SimpleReport {
                action: "build".into(),
                detail: format!("built recipe in {} via {tool}", args.dir.display()),
            }))
        }
        KernelCmd::Test(args) => {
            ensure!(
                args.dir.is_dir(),
                "kernel pack directory {} does not exist",
                args.dir.display()
            );
            // Spawn our own binary with `kernel verify-internal` so a buggy `.so`
            // crash/SIGSEGV is cleanly isolated out-of-process!
            let exe = std::env::current_exe().context("resolve current pie-tune executable")?;
            let mut cmd = Command::new(exe);
            if !globals.log_level.is_empty() {
                cmd.arg("--log-level").arg(&globals.log_level);
            }
            if let Some(kd) = &globals.kernels_dir {
                cmd.arg("--kernels-dir").arg(kd);
            }
            if let Some(md) = &globals.models_dir {
                cmd.arg("--models-dir").arg(md);
            }
            cmd.args(["kernel", "verify-internal", "--target", &args.target, "--"])
                .arg(args.dir.as_os_str());
            let out = cmd
                .output()
                .context("spawn out-of-process `pie-tune kernel verify-internal`")?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                let stdout = String::from_utf8_lossy(&out.stdout);
                bail!(
                    "out-of-process kernel verification failed ({}):\n{}{}",
                    out.status,
                    stdout,
                    stderr
                );
            }
            Ok(Answer::report(SimpleReport {
                action: "test".into(),
                detail: format!(
                    "verified {} for target `{}` in isolated worker process",
                    args.dir.display(),
                    args.target
                ),
            }))
        }
        KernelCmd::VerifyInternal(args) => {
            let verified = verify_pack_dir(&args.dir, &args.target)?;
            Ok(Answer::report(SimpleReport {
                action: "verify-internal".into(),
                detail: format!(
                    "validated {verified} kernel spec(s) in {} (target={})",
                    args.dir.display(),
                    args.target
                ),
            }))
        }
    }
}

/// Traces `model`, annotates built-in covers for `target`, profiles remaining
/// uncovered hot spans, and writes `task_NNN.json` files into `out_dir`.
pub fn export_cover_tasks(
    model: &str,
    target: &str,
    out_dir: &Path,
    min_occurrences: usize,
) -> Result<Vec<CoverTask>> {
    let platform = match target {
        "cuda" | "rocm" => poem::Platform::Cuda,
        "metal" => poem::Platform::Metal,
        "gpu" | "vulkan" => poem::Platform::Vulkan,
        "wgpu" => poem::Platform::Wgpu,
        "xla" => poem::Platform::Xla,
        "cerebras" => poem::Platform::Cerebras,
        other => bail!("unknown target `{other}`"),
    };
    let raw =
        poem_compiler::catalog::trace_of(model, poem::Dtype::Bf16, poem::Dtype::Bf16, platform);
    let catalog = poem_compiler::kernels::load_catalog(target);
    let annotated = poem_compiler::fuse::select::annotate_specs(raw, &catalog, &BTreeMap::new());
    let spans = poem_exec::profile::profile_uncovered(&annotated, min_occurrences.max(1));

    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("create export dir {}", out_dir.display()))?;
    let mut tasks = Vec::with_capacity(spans.len());
    for (idx, sp) in spans.into_iter().enumerate() {
        let Some(first) = sp.occurrences.first() else {
            continue;
        };
        let ops: Vec<String> = (first.start..first.end)
            .filter_map(|ni| annotated.nodes.get(ni as usize))
            .map(|n| {
                use poem_ir::Operands as _;
                n.op.name().to_owned()
            })
            .collect();
        let task = CoverTask {
            task_id: format!("task_{idx:03}"),
            model: model.to_owned(),
            target: target.to_owned(),
            span: [first.start, first.end],
            occurrences: sp.occurrences.len(),
            ops,
            buckets: vec![1, 4, 8, 16, 32, 64, 128, 256],
        };
        let path = out_dir.join(format!("{}.json", task.task_id));
        let json = serde_json::to_string_pretty(&task)?;
        std::fs::write(&path, json).with_context(|| format!("write {}", path.display()))?;
        tasks.push(task);
    }
    Ok(tasks)
}

/// Runs an offline build recipe (`build.sh` or `Makefile`) inside `dir`.
pub fn run_offline_recipe_build(dir: &Path) -> Result<&'static str> {
    let script = dir.join("build.sh");
    if script.is_file() {
        let status = Command::new("sh")
            .arg(&script)
            .current_dir(dir)
            .status()
            .with_context(|| format!("execute {}", script.display()))?;
        if !status.success() {
            bail!("`build.sh` in {} failed with {status}", dir.display());
        }
        return Ok("build.sh");
    }
    let makefile = dir.join("Makefile");
    if makefile.is_file() {
        let status = Command::new("make")
            .current_dir(dir)
            .status()
            .with_context(|| format!("execute `make` in {}", dir.display()))?;
        if !status.success() {
            bail!("`make` in {} failed with {status}", dir.display());
        }
        return Ok("Makefile");
    }
    bail!(
        "no offline build recipe (`build.sh` or `Makefile`) found in {}",
        dir.display()
    )
}

fn has_manifest_files(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() && has_manifest_files(&p) {
            return true;
        }
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e, "poem" | "star"))
        {
            return true;
        }
    }
    false
}

/// Verifies all `.poem` patterns/manifests, binary payloads, and Layer-2 `.so`
/// C-ABI vtables inside `dir` for `target`.
pub fn verify_pack_dir(dir: &Path, target: &str) -> Result<usize> {
    ensure!(
        dir.is_dir(),
        "kernel pack directory {} does not exist",
        dir.display()
    );
    let target_dir = dir.join(target);
    let patterns_dir = dir.join("patterns");
    ensure!(
        has_manifest_files(&target_dir) || has_manifest_files(&patterns_dir),
        "no `.poem` kernel manifests found under {}/{target} or {}/patterns",
        dir.display(),
        dir.display()
    );
    let mut patterns = poem_compiler::kernels::builtin_patterns(target).to_vec();
    let mut specs = poem_compiler::kernels::builtin_specs(target).to_vec();
    let before_hashes: BTreeMap<(String, String), [u8; 32]> = specs
        .iter()
        .map(|s| ((s.symbol.clone(), s.form.clone()), s.impl_hash))
        .collect();

    poem_compiler::kernels::try_overlay_user_dir(dir, target, &mut patterns, &mut specs)
        .map_err(|e| anyhow::anyhow!("overlay validation failed: {e}"))?;

    let mut verified = 0usize;
    for spec in &specs {
        let key = (spec.symbol.clone(), spec.form.clone());
        let is_user = before_hashes.get(&key) != Some(&spec.impl_hash);
        if !is_user {
            continue;
        }
        verify_impl_artifacts(&spec.symbol, &spec.impl_)?;
        verified += 1;
    }
    Ok(verified)
}

fn verify_impl_artifacts(symbol: &str, kimpl: &poem_ir::KernelImpl) -> Result<()> {
    match kimpl {
        poem_ir::KernelImpl::Builtin => Ok(()),
        poem_ir::KernelImpl::ByBucketRows(arms) => {
            if arms.is_empty() {
                bail!("`{symbol}` has empty `by_bucket_rows` table");
            }
            for arm in arms {
                verify_impl_artifacts(symbol, &arm.impl_)?;
            }
            Ok(())
        }
        poem_ir::KernelImpl::CudaLaunch(g)
        | poem_ir::KernelImpl::RocmLaunch(g)
        | poem_ir::KernelImpl::MetalLaunch(g)
        | poem_ir::KernelImpl::GpuLaunch(g) => {
            if g.binary_bytes.is_empty() {
                bail!("`{symbol}` binary `{}` is empty", g.binary);
            }
            if g.passes.is_empty() {
                bail!("`{symbol}` declares 0 launch passes");
            }
            Ok(())
        }
        poem_ir::KernelImpl::MosaicCall(m) => {
            if m.mlir_body.is_empty() {
                bail!("`{symbol}` Mosaic MLIR `{}` is empty", m.mlir_path);
            }
            Ok(())
        }
        poem_ir::KernelImpl::PoemConfigure(cfg) => {
            if cfg.variants.is_empty() {
                bail!("`{symbol}` declares 0 `configure` variants");
            }
            if cfg.manifest_source.is_empty() {
                bail!("`{symbol}` has empty `.poem` configure source");
            }
            Ok(())
        }
        poem_ir::KernelImpl::Launch(plan) => {
            if plan.passes.is_empty() {
                bail!("`{symbol}` declares 0 launch passes");
            }
            Ok(())
        }
        poem_ir::KernelImpl::SoPlugin { library, entry, .. } => {
            let mut reg = pie_kernel_abi::loader::PluginRegistry::new();
            reg.load_and_register(symbol, Path::new(library), entry)
                .with_context(|| {
                    format!("ABI validation failed for `{symbol}` (`{library}` :: `{entry}`)")
                })?;
            Ok(())
        }
    }
}
