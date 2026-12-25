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
use checkpoint::file::read::parse_metadata;
use checkpoint::file::serve::{SOURCE_KEY, VERSION_KEY};
use clap::{Args, Parser, Subcommand};
use ui::{Align, Answer, Bar, JsonProgress, Mark, Palette, Row, Table};

use check::{Checked, Families, Verdict};
use import::{ImportOptions, Observer, Outcome};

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
    /// Convert a local Safetensors/GGUF checkpoint into a `.zt` serving artifact of a model entry.
    #[command(visible_alias = "pack")]
    Import(ImportArgs),

    /// Inspect a `.zt` serving artifact: its layout, entry, provenance, tensors, and what its model publishes.
    #[command(visible_alias = "inspect")]
    Info {
        /// Path to a `.zt` serving artifact (or directory containing one).
        path: PathBuf,

        /// The architecture serving it (`qwen35.poem`), for what its model
        /// publishes.
        #[arg(long, value_name = "FILE|PATH")]
        arch: Option<String>,

        /// One of the architecture's arguments (`-a size=4b`). Repeatable.
        #[arg(short = 'a', long = "arg", value_name = "KEY=VAL", requires = "arch")]
        args: Vec<String>,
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

    /// Optional auxiliary head checkpoint directory (`mtp`, `dflash`, `eagle`, ...).
    #[arg(long, value_name = "PATH")]
    pub aux: Option<String>,

    /// The architecture the checkpoint is imported for: a model file
    /// (`qwen35.poem`, one of `share/pie/models`) or a path to one. None
    /// named, the entry that reads the checkpoint as it is stored.
    #[arg(long, value_name = "FILE|PATH")]
    pub arch: Option<String>,

    /// One of the arguments the architecture's `def model(...)` takes
    /// (`-a size=4b`): a TOML scalar, else the text as written. Repeatable.
    /// An import writes the canonical artifact, each weight as the program
    /// declares it, at `--precision` where one is named: it takes no
    /// deployment's parts or kv.
    #[arg(short = 'a', long = "arg", value_name = "KEY=VAL", requires = "arch")]
    pub args: Vec<String>,

    /// The target its weights are imported to (`u4g64`): each group at the
    /// dtype the model's `precisions(target)` states, else at it; a weight
    /// the release stores quantized is kept as stored. None named, each as
    /// the release stores it. The artifact holds them so: serving it names
    /// none.
    #[arg(long, value_name = "DTYPE", requires = "arch", value_parser = parse_precision)]
    pub precision: Option<poem::Dtype>,

    /// The importer reading the checkpoint onto `--arch` (`importers/qwen35.poem`,
    /// loading its family's `../models/<family>.poem` for its `config`);
    /// unnamed, the one beside the installed models of the entry's stem, or
    /// the entry's own reads.
    #[arg(long, value_name = "PATH", requires = "arch")]
    pub importer: Option<PathBuf>,

    /// Plan and report peak disk without writing an artifact.
    #[arg(long)]
    pub dry_run: bool,

    /// Overwrite an existing artifact even when up-to-date.
    #[arg(long)]
    pub force: bool,

    /// Delete source weight files after successful conversion and verification.
    #[arg(long, conflicts_with = "consume_source")]
    pub delete_source: bool,

    /// Hole-punch / release source ranges as they are decoded to halve peak disk usage. The source
    /// is gone once read, whether or not the artifact loads on this machine: name the platform it
    /// is for (`--platform`) when that is another machine's.
    #[arg(long, conflicts_with = "keep_source")]
    pub consume_source: bool,

    /// Explicitly preserve source files (default).
    #[arg(long, conflicts_with_all = ["delete_source", "consume_source"])]
    pub keep_source: bool,

    /// Exit when standard input closes, so an import never outlives the program that started it.
    #[arg(long)]
    pub parent_stdin: bool,

    /// The platform the artifact is for (`cuda`, `rocm`, `metal`, `vulkan`, `wgpu`, `xla`, `cerebras`),
    /// needed when it is for another machine than this one: an import that does not load on it is
    /// refused. Typed here, `metal` also lays the rows of gated units in the order Metal's kernels
    /// read: the artifact then starts faster there and loads on no other platform. None named (here
    /// or as the config's `[engine].type`), an artifact that loads on any platform is kept, and each
    /// platform it does not load on is warned of last.
    #[arg(long, short = 'p', value_name = "PLATFORM")]
    pub platform: Option<String>,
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

    /// The architecture serving a `.zt` (`qwen35.poem`), as `[model] arch`.
    #[arg(long, value_name = "FILE|PATH")]
    pub arch: Option<String>,

    /// One of the architecture's arguments (`-a size=4b`). Repeatable.
    #[arg(short = 'a', long = "arg", value_name = "KEY=VAL", requires = "arch")]
    pub args: Vec<String>,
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
            ("reads", self.0.reads.clone()),
            ("laid", self.0.laid.clone()),
            ("stale", self.0.stale.clone()),
            ("package", self.0.package.clone()),
            ("base", self.0.base.clone()),
            ("reason", self.0.reason.clone()),
            ("unchecked", self.0.unchecked.clone()),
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
    entry: Option<String>,
    written_by: Option<String>,
    source: Option<String>,
    served: Option<facts::ServedFacts>,
}

impl ui::Report for ArtifactInfo {
    fn render(&self, palette: &Palette) {
        println!("{}", palette.bold(ui::short_path(&self.path)));
        let mut table = Table::new([Align::Left, Align::Left], 1);
        let mut row = |k: &str, v: String| table.push(Row::new(Mark::Plain, [k.to_string(), v]));
        if let Some(entry) = &self.entry {
            row("entry", entry.clone());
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

        if let Some(served) = &self.served {
            println!("\n{}", palette.bold("Model"));
            let mut table = Table::new([Align::Left, Align::Left], 1);
            let mut row =
                |k: &str, v: String| table.push(Row::new(Mark::Plain, [k.to_string(), v]));
            let meta = served.meta_lines();
            if !meta.is_empty() {
                row("meta", meta.join("; "));
            }
            if !served.inputs.is_empty() {
                row("inputs", served.inputs.join(", "));
            }
            if !served.switches.is_empty() {
                row("switches", served.switches.join("; "));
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

/// The architecture `--arch` and its `-a` arguments state, if any.
fn arch_of(file: Option<&str>, args: &[String]) -> Result<Option<runtime::arch::Arch>> {
    file.map(|file| {
        runtime::arch::parse_args(args)
            .map(|args| runtime::arch::Arch::new(file, args))
            .map_err(|why| anyhow!(why))
    })
    .transpose()
}

fn inspect_artifact(path: &Path, arch: Option<&runtime::arch::Arch>) -> Result<ArtifactInfo> {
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
    let attributes = checkpoint::file::zt::read_attributes(&root)?;
    let written_by = attributes.get(VERSION_KEY).cloned();
    let source = attributes.get(SOURCE_KEY).cloned();
    let trace_platform = import::default_host_platform();
    let served = facts::of_artifact(&root, arch, trace_platform);
    let entry = arch.map(|arch| format!("{}{}", arch.file, arch.flags()));

    Ok(ArtifactInfo {
        path: root,
        shards: files.len().saturating_sub(1),
        files,
        bytes,
        tensors,
        entry,
        written_by,
        source,
        served,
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

/// The dtype `--precision` spells (`u4g64`).
fn parse_precision(spelled: &str) -> Result<poem::Dtype, String> {
    poem::star::dtype_of(spelled).ok_or_else(|| format!("`{spelled}` names no dtype"))
}

/// The program `--arch` and `-a` name, whose canonical artifact the import
/// writes: `-a` carries the arguments of its family's `def model(...)`
/// alone, as an import takes no deployment's.
fn spec_target(
    arch: Option<&str>,
    args: &[String],
    importer: Option<PathBuf>,
) -> Result<Option<import::SpecTarget>> {
    let Some(file) = arch else {
        return Ok(None);
    };
    Ok(Some(import::SpecTarget {
        arch: runtime::arch::Arch::new(
            file,
            runtime::arch::parse_args(args).map_err(|why| anyhow!(why))?,
        ),
        importer,
    }))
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
            let opts = ImportOptions {
                source: args.source,
                aux: args.aux,
                spec: spec_target(args.arch.as_deref(), &args.args, args.importer)?,
                precision: args.precision,
                out: args.out,
                dry_run: args.dry_run,
                force: args.force,
                delete_source: args.delete_source,
                consume_source: args.consume_source,
                keep_source: args.keep_source,
                platform: check::named_platform(args.platform.as_deref(), cli.config.as_deref())?,
                rows_for: (args.platform.as_deref())
                    .map(import::parse_platform)
                    .transpose()?,
            };
            let mut observer = CliObserver::new(cli.json);
            match import::run(opts, &mut observer)? {
                Outcome::Did(msg) => Answer::did(msg),
                Outcome::Noop(msg) => Answer::noop(msg),
            }
        }
        Command::Info { path, arch, args } => {
            let arch = arch_of(arch.as_deref(), &args)?;
            Answer::report(inspect_artifact(&path, arch.as_ref())?)
        }
        Command::Families => Answer::report(FamiliesReport(check::families())),
        Command::Check(args) => {
            let platform = check::platform_of(args.platform.as_deref(), cli.config.as_deref())?;
            let arch = arch_of(args.arch.as_deref(), &args.args)?;
            if !args.many {
                let source = args.source.as_deref().unwrap_or_default();
                let checked = check::check(source, platform, arch.as_ref())?;
                Answer::report(CheckedReport(checked))
            } else {
                let lines: Vec<String> = std::io::stdin()
                    .lock()
                    .lines()
                    .collect::<std::io::Result<_>>()
                    .context("reading the sources on standard input")?;
                check::check_many(&lines, platform, arch.as_ref(), |source, res| {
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
    fn cli_parses_import_and_pack_alias_with_out() {
        let parsed = Cli::parse_from([
            "ztensor",
            "pack",
            "/models/qwen",
            "-o",
            "/tmp/qwen.zt",
            "--arch",
            "gemma4.poem",
            "-a",
            "size=e4b",
            "--arg",
            "vision=false",
        ]);
        match parsed.command {
            Command::Import(args) => {
                assert_eq!(args.source, "/models/qwen");
                assert_eq!(args.out.as_deref(), Some(Path::new("/tmp/qwen.zt")));
                assert_eq!(args.arch.as_deref(), Some("gemma4.poem"));
                let target = spec_target(args.arch.as_deref(), &args.args, args.importer)
                    .unwrap()
                    .unwrap();
                assert_eq!(target.arch.args.to_string(), "size=e4b vision=false");
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
