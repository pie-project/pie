//! Offline `.zt` serving artifact converter and inspector (`ztensor`).

use daemon::ui;

mod check;
mod facts;
mod import;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, anyhow};
use checkpoint::executor::Progress;
use checkpoint::file::meta::{SOURCE_KEY, VERSION_KEY};
use checkpoint::file::read::{parse_metadata, read_meta};
use clap::{Args, Parser, Subcommand};
use ui::{Align, Answer, Bar, JsonProgress, Mark, Palette, Row, Table};

use check::{Checked, Families, Verdict};
use import::{ImportOptions, Observer, Outcome, PlatformChoice};

#[derive(Parser, Debug)]
#[command(
    name = "ztensor",
    version,
    about = "Offline `.zt` serving artifact converter, compatibility checker, and inspector",
    disable_help_subcommand = true
)]
struct Cli {
    /// Optional explicit config file (`config.toml`) from which `[engine].type` and `[runtime].models_dir` are read.
    #[arg(long, short = 'c', global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    /// Optional `.poem` model catalog overlay directory.
    #[arg(long, global = true, value_name = "DIR")]
    models_dir: Option<PathBuf>,

    /// Emit machine-readable JSON output.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Convert a local Safetensors/GGUF checkpoint into a stamped `.zt` serving artifact.
    #[command(visible_alias = "pack")]
    Import(ImportArgs),

    /// Inspect a `.zt` serving artifact's stamp, provenance, tensors, and generative metadata.
    #[command(visible_alias = "inspect")]
    Info {
        /// Path to a `.zt` serving artifact (or directory containing one).
        path: PathBuf,
    },

    /// Check whether a local checkpoint or adapter directory is supported by the catalog.
    Check(CheckArgs),

    /// List every model architecture family supported by the catalog.
    Families,
}

#[derive(Args, Debug)]
pub struct ImportArgs {
    /// Local checkpoint directory (`config.json` + `*.safetensors`) or `.gguf` / `.zt` file.
    pub source: String,

    /// Output `.zt` file or target directory (defaults to `./<specialized>.zt`).
    #[arg(long, short = 'o', value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Target backend platform (`cuda`, `rocm`, `metal`, `vulkan`, `wgpu`, `xla`, `cerebras`).
    #[arg(long, short = 'p', value_name = "PLATFORM")]
    pub platform: Option<String>,

    /// Optional auxiliary head checkpoint directory (`mtp`, `dflash`, `eagle`, ...).
    #[arg(long, value_name = "PATH")]
    pub aux: Option<String>,

    /// Explicit deployment name (`--deployment '?'` lists all deployments).
    #[arg(long, short = 'd', value_name = "NAME", conflicts_with = "spec")]
    pub deployment: Option<String>,

    /// A model's program, by its entry (`qwen35_d0p8b`, or a `.poem` path),
    /// imported to the target `--weights` states, or as the checkpoint is
    /// stored where none is given.
    #[arg(long, value_name = "ENTRY")]
    pub spec: Option<String>,

    /// The precision `--spec`'s target holds its weights at (`bf16`, `u4g64`,
    /// `e4m3tile128a8`, ...), each group as the model lays it out.
    #[arg(long, value_name = "PRECISION", requires = "spec")]
    pub weights: Option<String>,

    /// The dtype `--spec`'s target keeps its kv cache at (default bf16).
    #[arg(long, value_name = "DTYPE", requires = "spec")]
    pub kv: Option<String>,

    /// The parts `--spec`'s target serves (`vision`), comma-separated; as
    /// stored, it serves those the checkpoint holds.
    #[arg(
        long,
        value_name = "PART,...",
        value_delimiter = ',',
        requires = "weights"
    )]
    pub parts: Vec<String>,

    /// The drafter `--spec`'s target drafts by (`mtp`, `dflash`, ...); none
    /// named, it drafts by itself where it can.
    #[arg(long, value_name = "DRAFTER", requires = "spec")]
    pub drafter: Option<String>,

    /// Plan and report peak disk without writing an artifact.
    #[arg(long)]
    pub dry_run: bool,

    /// Overwrite an existing artifact even when up-to-date.
    #[arg(long)]
    pub force: bool,

    /// Delete source weight files after successful conversion and verification.
    #[arg(long, conflicts_with = "consume_source")]
    pub delete_source: bool,

    /// Hole-punch / release source ranges as they are decoded to halve peak disk usage.
    #[arg(long, conflicts_with = "keep_source")]
    pub consume_source: bool,

    /// Explicitly preserve source files (default).
    #[arg(long, conflicts_with_all = ["delete_source", "consume_source"])]
    pub keep_source: bool,

    /// Exit when standard input closes, so an import never outlives the program that started it.
    #[arg(long)]
    pub parent_stdin: bool,
}

#[derive(Args, Debug)]
pub struct CheckArgs {
    /// Local checkpoint/adapter directory or `.zt` serving artifact.
    #[arg(required_unless_present = "many")]
    pub source: Option<String>,

    /// Target backend platform (`cuda`, `rocm`, `metal`, `vulkan`, `wgpu`, `xla`, `cerebras`).
    #[arg(long, short = 'p', value_name = "PLATFORM")]
    pub platform: Option<String>,

    /// Read directory paths from stdin (one per line) and emit JSONL results.
    #[arg(long, conflicts_with = "source")]
    pub many: bool,
}

struct CliObserver {
    bar: Bar,
    current: String,
    convert_json: Option<JsonProgress>,
}

impl CliObserver {
    fn new(json: bool) -> Self {
        Self {
            bar: Bar::new(),
            current: String::new(),
            convert_json: json.then(|| JsonProgress::new("convert")),
        }
    }
}

impl Observer for CliObserver {
    fn on_convert_progress(&mut self, progress: &Progress<'_>) {
        if let Some(name) = progress.finalized {
            self.current = name.to_string();
        }
        if let Some(json) = &self.convert_json {
            json.emit(progress.read_bytes, progress.total_read_bytes);
            return;
        }
        self.bar.draw(
            progress.read_bytes,
            progress.total_read_bytes,
            &self.current,
        );
    }

    fn on_convert_finish(&mut self) {
        self.bar.finish();
    }
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct FamiliesReport(Families);

impl ui::Report for FamiliesReport {
    fn render(&self, _: &Palette) {
        for family in &self.0.families {
            println!(
                "{:<20} {:<16} {}",
                family.model_type,
                family.package,
                family.models.join(", ")
            );
        }
    }
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct CheckedReport(Checked);

impl ui::Report for CheckedReport {
    fn render(&self, _: &Palette) {
        let verdict = match self.0.verdict {
            Verdict::Ready => "ready",
            Verdict::Convert => "convert",
            Verdict::Unsupported => "unsupported",
        };
        println!("{}: {verdict}", self.0.source);
        for (label, value) in [
            ("deployment", self.0.deployment.clone()),
            ("backend", self.0.backend.clone()),
            ("package", self.0.package.clone()),
            ("base", self.0.base.clone()),
            ("reason", self.0.reason.clone()),
        ] {
            if let Some(value) = value {
                println!("  {label:<10} {value}");
            }
        }
    }
}

#[derive(serde::Serialize)]
struct CheckFailed<'a> {
    source: &'a str,
    error: String,
}

#[derive(serde::Serialize)]
struct ArtifactInfo {
    path: PathBuf,
    files: Vec<PathBuf>,
    shards: usize,
    bytes: u64,
    tensors: usize,
    deployment: Option<String>,
    backend: Option<String>,
    package: Option<String>,
    written_by: Option<String>,
    source: Option<String>,
    generative: Option<facts::GenerativeFacts>,
}

impl ui::Report for ArtifactInfo {
    fn render(&self, palette: &Palette) {
        println!("{}", palette.bold(ui::short_path(&self.path)));
        let mut table = Table::new([Align::Left, Align::Left], 1);
        let mut row = |k: &str, v: String| table.push(Row::new(Mark::Plain, [k.to_string(), v]));
        if let Some(deployment) = self.deployment.as_ref().filter(|d| !d.is_empty()) {
            row("deployment", deployment.clone());
        }
        if let Some(backend) = &self.backend {
            row("backend", backend.clone());
        }
        if let Some(pkg) = &self.package
            && !pkg.is_empty()
        {
            row("package", pkg.clone());
        }
        row("size", ui::bytes(self.bytes));
        row("tensors", self.tensors.to_string());
        row(
            "files",
            match self.shards {
                0 => "one".to_string(),
                n => format!("root + {n} shards"),
            },
        );
        if let Some(source) = &self.source {
            row("source", source.clone());
        }
        if let Some(written_by) = &self.written_by {
            row("written by", format!("pie {written_by}"));
        }
        table.print(palette);

        if let Some(generative) = &self.generative {
            println!("\n{}", palette.bold("Generative"));
            let mut table = Table::new([Align::Left, Align::Left], 1);
            let mut row =
                |k: &str, v: String| table.push(Row::new(Mark::Plain, [k.to_string(), v]));
            if let Some(latent) = &generative.latent {
                row("latent", latent.line());
            }
            if let Some(schedule) = &generative.schedule {
                row("schedule", schedule.line());
                row("train steps", schedule.train_steps.to_string());
            }
            if !generative.facts.is_empty() {
                row("facts", generative.facts.join("; "));
            }
            if !generative.inputs.is_empty() {
                row("inputs", generative.inputs.join(", "));
            }
            if !generative.switches.is_empty() {
                row("switches", generative.switches.join("; "));
            }
            table.print(palette);
        }
    }
}

fn apply_catalog_overlay(models_dir: Option<&Path>, config_path: Option<&Path>) -> Result<()> {
    if let Some(dir) = models_dir {
        runtime::catalog::overlay_dir(dir).map_err(|e| anyhow!("{}", e.0))?;
        return Ok(());
    }
    if let Some(cfg_path) = config_path {
        let text = std::fs::read_to_string(cfg_path)
            .with_context(|| format!("cannot read config {}", cfg_path.display()))?;
        let doc: toml::Value = toml::from_str(&text)
            .with_context(|| format!("invalid TOML in {}", cfg_path.display()))?;
        if let Some(dir) = doc
            .get("runtime")
            .and_then(|r| r.get("models_dir"))
            .and_then(toml::Value::as_str)
        {
            runtime::catalog::overlay_dir(Path::new(dir)).map_err(|e| anyhow!("{}", e.0))?;
        }
    }
    Ok(())
}

fn inspect_artifact(path: &Path) -> Result<ArtifactInfo> {
    let root = if path.is_dir() {
        let mut found = checkpoint::file::read::discover_zt_files(path);
        if found.is_empty() {
            anyhow::bail!("no `.zt` files found in {}", path.display());
        }
        found.remove(0)
    } else {
        if !path.is_file() {
            anyhow::bail!("no `.zt` file at {}", path.display());
        }
        path.to_path_buf()
    };

    let metadata =
        parse_metadata(&root).map_err(|e| anyhow!("cannot read {}: {e}", root.display()))?;
    let files: Vec<PathBuf> = metadata
        .files
        .iter()
        .map(|f| PathBuf::from(&f.path))
        .collect();
    let bytes: u64 = files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    let tensors = metadata.weights().count();
    let stamp = checkpoint::file::serve::stamp_of(&root)?;
    let deployment = stamp.as_ref().map(|s| s.deployment.clone());
    let backend = stamp.as_ref().map(|s| s.backend.clone());
    let package = stamp.as_ref().map(|s| s.package.clone());
    let written_by = read_meta(&metadata, VERSION_KEY)?.and_then(|b| String::from_utf8(b).ok());
    let source = read_meta(&metadata, SOURCE_KEY)?.and_then(|b| String::from_utf8(b).ok());
    let trace_platform = backend
        .as_deref()
        .and_then(|b| import::parse_platform(b).ok())
        .unwrap_or_else(import::default_host_platform);
    let generative = facts::of_artifact(&root, deployment.as_deref(), trace_platform);

    Ok(ArtifactInfo {
        path: root,
        shards: files.len().saturating_sub(1),
        files,
        bytes,
        tensors,
        deployment,
        backend,
        package,
        written_by,
        source,
        generative,
    })
}

fn main() -> ExitCode {
    ui::die_quietly_on_closed_pipe();
    let cli = Cli::parse();
    let json_mode = cli.json;
    match execute(cli) {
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

fn resolve_platform_choice(
    explicit: Option<&str>,
    config: Option<&Path>,
) -> Result<PlatformChoice> {
    match explicit {
        Some(word) => Ok(PlatformChoice::Explicit(import::parse_platform(word)?)),
        None => match config {
            Some(path) => Ok(PlatformChoice::ConfigFile {
                path: path.to_path_buf(),
            }),
            None => Ok(PlatformChoice::Auto),
        },
    }
}

fn exit_when_stdin_closes(who: &'static str) {
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        eprintln!("{who}: standard input closed; stopping");
        std::process::exit(1);
    });
}

fn execute(cli: Cli) -> Result<ExitCode> {
    if matches!(&cli.command, Command::Import(args) if args.parent_stdin) {
        exit_when_stdin_closes("import");
    }
    apply_catalog_overlay(cli.models_dir.as_deref(), cli.config.as_deref())?;

    let answer = match cli.command {
        Command::Import(args) => {
            let platform =
                resolve_platform_choice(args.platform.as_deref(), cli.config.as_deref())?;
            let opts = ImportOptions {
                source: args.source,
                aux: args.aux,
                deployment: args.deployment,
                spec: args.spec.map(|entry| import::SpecTarget {
                    entry,
                    weights: args.weights,
                    kv: args.kv,
                    parts: args.parts,
                    drafter: args.drafter,
                }),
                out: args.out,
                dry_run: args.dry_run,
                force: args.force,
                delete_source: args.delete_source,
                consume_source: args.consume_source,
                keep_source: args.keep_source,
                platform,
            };
            let mut observer = CliObserver::new(cli.json);
            match import::run(opts, &mut observer)? {
                Outcome::Did(msg) => Answer::did(msg),
                Outcome::Noop(msg) => Answer::noop(msg),
            }
        }
        Command::Info { path } => Answer::report(inspect_artifact(&path)?),
        Command::Families => Answer::report(FamiliesReport(check::families())),
        Command::Check(args) => {
            let choice = resolve_platform_choice(args.platform.as_deref(), cli.config.as_deref())?;
            let platform = import::resolve_platform(&choice)?;
            if !args.many {
                let source = args.source.as_deref().unwrap_or_default();
                let checked = check::check(source, platform)?;
                Answer::report(CheckedReport(checked))
            } else {
                let lines: Vec<String> = std::io::stdin()
                    .lock()
                    .lines()
                    .collect::<std::io::Result<_>>()
                    .context("reading the sources on standard input")?;
                check::check_many(&lines, platform, |source, res| {
                    let line = match res {
                        Ok(checked) => serde_json::to_string(&checked),
                        Err(why) => serde_json::to_string(&CheckFailed {
                            source,
                            error: format!("{why:#}"),
                        }),
                    };
                    if let Ok(line) = line {
                        let mut out = std::io::stdout().lock();
                        let _ = writeln!(out, "{line}");
                    }
                });
                Answer::quiet()
            }
        }
    };

    let code = answer.code();
    ui::present(answer, cli.json)?;
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_import_and_pack_alias_with_platform_and_out() {
        let parsed = Cli::parse_from([
            "ztensor",
            "pack",
            "/models/qwen",
            "-o",
            "/tmp/qwen.wgpu.zt",
            "--platform",
            "wgpu",
            "--deployment",
            "gemma4-e4b-vision-bf16-kv-bf16",
        ]);
        match parsed.command {
            Command::Import(args) => {
                assert_eq!(args.source, "/models/qwen");
                assert_eq!(args.out.as_deref(), Some(Path::new("/tmp/qwen.wgpu.zt")));
                assert_eq!(args.platform.as_deref(), Some("wgpu"));
                assert_eq!(
                    args.deployment.as_deref(),
                    Some("gemma4-e4b-vision-bf16-kv-bf16")
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
