use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use artifact::check::{Checked, Families, Verdict};
use artifact::import::{ImportOptions, Observer, Outcome, PlatformChoice};
use artifact::{facts, fmt, hf, paths, store};
use checkpoint::executor::Progress;
use clap::{Args, Subcommand};

use crate::ui::{Align, Answer, Bar, JsonProgress, Mark, Palette, Row, Table};

pub mod reload;

#[derive(Args, Debug)]
pub struct ImportArgs {
    pub source: String,
    #[arg(long, value_name = "SOURCE")]
    pub aux: Option<String>,
    #[arg(long, value_name = "NAME", conflicts_with = "aux")]
    pub drafter: Option<String>,
    #[arg(long, value_name = "NAME")]
    pub deployment: Option<String>,
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[arg(long)]
    pub dry_run: bool,
    #[arg(long)]
    pub force: bool,
    #[arg(long, conflicts_with = "consume_source")]
    pub delete_source: bool,
    #[arg(long, conflicts_with = "keep_source")]
    pub consume_source: bool,
    #[arg(long)]
    pub keep_source: bool,
    /// The commit to import, by its full sha; the hub must resolve it to itself.
    #[arg(long, value_name = "COMMIT")]
    pub revision: Option<String>,
    /// Exit when standard input closes, so an import never outlives the program that started it.
    #[arg(long)]
    pub parent_stdin: bool,
}

#[derive(Args, Debug)]
pub struct CheckArgs {
    /// A Hugging Face repository (`owner/name`) or a folder on this machine.
    #[arg(required_unless_present = "many")]
    pub source: Option<String>,
    /// The commit to check, by its full sha.
    #[arg(long, value_name = "COMMIT")]
    pub revision: Option<String>,
    /// The tokens one chat holds, which the memory need is planned at.
    #[arg(long, default_value_t = 32768)]
    pub context: u32,
    /// Read sources from standard input, one a line as `<source> [<commit>]`,
    /// and print one JSON line for each as its check ends.
    #[arg(long, conflicts_with = "source")]
    pub many: bool,
}

#[derive(Args, Debug)]
pub struct FetchArgs {
    /// The adapter's Hugging Face repository (`owner/name`).
    pub repo: String,
    /// The commit to fetch, by its full sha.
    #[arg(long, value_name = "COMMIT")]
    pub revision: String,
    /// The folder its files are linked into.
    #[arg(long)]
    pub out: PathBuf,
    /// Exit when standard input closes.
    #[arg(long)]
    pub parent_stdin: bool,
}

#[derive(Subcommand, Debug)]
pub enum ModelCmd {
    List,

    Info {
        name: String,
    },
    Import(ImportArgs),
    /// Writes a checkpoint's weights over a running server's model, in place.
    Reload(reload::ReloadArgs),
    Remove {
        name: String,
        #[arg(long, short = 'y')]
        yes: bool,
    },
    /// Every architecture this build's packages hold models of.
    Families,
    /// Whether an import takes a repository or a folder, and whether this Mac holds it, before a weight is downloaded.
    Check(CheckArgs),
    /// An adapter's files at a pinned commit, hash-checked, linked into a folder.
    Fetch(FetchArgs),
}

pub(crate) struct CliObserver {
    json: bool,
    bar: Bar,
    current: String,
    convert_json: Option<JsonProgress>,
}

impl CliObserver {
    pub(crate) fn new(json: bool) -> Self {
        Self {
            json,
            bar: Bar::new(),
            current: String::new(),
            convert_json: json.then(|| JsonProgress::new("convert")),
        }
    }
}

impl Observer for CliObserver {
    fn fetch_snapshot(
        &mut self,
        repo_id: &str,
        revision: Option<&str>,
        allow: &[String],
    ) -> Result<PathBuf> {
        fetch_snapshot(repo_id, revision, allow, self.json)
    }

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

impl crate::ui::Report for FamiliesReport {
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

impl crate::ui::Report for CheckedReport {
    fn render(&self, _: &Palette) {
        let verdict = match self.0.verdict {
            Verdict::Ready => "ready",
            Verdict::Convert => "convert",
            Verdict::Unsupported => "unsupported",
        };
        println!("{}: {verdict}", self.0.repo);
        for (label, value) in [
            ("deployment", self.0.deployment.clone()),
            ("base", self.0.base.clone()),
            ("needs", self.0.need_bytes.map(crate::ui::bytes)),
            ("reason", self.0.reason.clone()),
        ] {
            if let Some(value) = value {
                println!("  {label:<10} {value}");
            }
        }
    }
}

fn exit_when_stdin_closes(who: &'static str) {
    // Stopping here leaves what a kill leaves: the next import resumes
    // the download, and discards a source a conversion was consuming.
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        eprintln!("{who}: standard input closed; stopping");
        std::process::exit(1);
    });
}

#[derive(serde::Serialize)]
struct CheckFailed<'a> {
    repo: &'a str,
    error: String,
}

pub fn run(cmd: ModelCmd, global: &crate::args::GlobalArgs, json: bool) -> Result<Answer> {
    match cmd {
        ModelCmd::List => list(),
        ModelCmd::Info { name } => info(name),
        ModelCmd::Import(args) => {
            if args.parent_stdin {
                exit_when_stdin_closes("import");
            }
            let platform = match crate::args::config_path(global) {
                Some((path, origin)) => PlatformChoice::ConfigFile {
                    path,
                    origin: origin.describe(),
                },
                None => PlatformChoice::Auto,
            };
            let opts = ImportOptions {
                source: args.source,
                aux: args.aux,
                drafter: args.drafter,
                deployment: args.deployment,
                out: args.out,
                dry_run: args.dry_run,
                force: args.force,
                delete_source: args.delete_source,
                consume_source: args.consume_source,
                keep_source: args.keep_source,
                revision: args.revision,
                platform,
            };
            let mut observer = CliObserver::new(json);
            match artifact::import::run(opts, &mut observer)? {
                Outcome::Did(msg) => Ok(Answer::did(msg)),
                Outcome::Noop(msg) => Ok(Answer::noop(msg)),
            }
        }
        ModelCmd::Reload(args) => reload::run(args, global),
        ModelCmd::Remove { name, yes } => remove(name, yes),
        ModelCmd::Families => Ok(Answer::report(FamiliesReport(artifact::check::families()))),
        ModelCmd::Check(args) => {
            if !args.many {
                let source = args.source.as_deref().unwrap_or_default();
                let checked =
                    artifact::check::check(source, args.revision.as_deref(), args.context)?;
                Ok(Answer::report(CheckedReport(checked)))
            } else {
                let lines: Vec<String> = std::io::stdin()
                    .lock()
                    .lines()
                    .collect::<std::io::Result<_>>()
                    .context("reading the sources on standard input")?;
                artifact::check::check_many(&lines, args.context, |source, res| {
                    let line = match res {
                        Ok(checked) => serde_json::to_string(&checked),
                        Err(why) => serde_json::to_string(&CheckFailed {
                            repo: source,
                            error: format!("{why:#}"),
                        }),
                    };
                    if let Ok(line) = line {
                        let mut out = std::io::stdout().lock();
                        let _ = writeln!(out, "{line}");
                    }
                });
                Ok(Answer::quiet())
            }
        }
        ModelCmd::Fetch(args) => {
            if args.parent_stdin {
                exit_when_stdin_closes("fetch");
            }
            artifact::check::fetch_adapter(
                &args.repo,
                &args.revision,
                &args.out,
                |repo, rev, allow| fetch_snapshot(repo, rev, allow, json),
            )?;
            Ok(Answer::did(format!(
                "fetched {}@{} into {}",
                args.repo,
                args.revision,
                crate::ui::short_path(&args.out)
            )))
        }
    }
}

fn hub_dir() -> PathBuf {
    hf::resolve_cache_dir()
}

fn dirname_to_repo_id(dir: &str) -> Option<String> {
    let stripped = dir.strip_prefix("models--")?;
    let parts: Vec<&str> = stripped.split("--").collect();
    match parts.len() {
        1 => Some(parts[0].to_string()),
        2 => Some(format!("{}/{}", parts[0], parts[1])),
        _ => None,
    }
}

fn check_pie_compatibility(repo_dir: &Path) -> (bool, String) {
    let snapshots = repo_dir.join("snapshots");
    let snapshot = match std::fs::read_dir(&snapshots) {
        Ok(it) => it
            .filter_map(|e| e.ok())
            .find(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
            .map(|e| e.path()),
        Err(_) => None,
    };
    let Some(snap) = snapshot else {
        return (false, "no snapshot".to_string());
    };
    let pipeline = checkpoint::file::diffusers::is_pipeline(&snap);
    let weights = pipeline
        || std::fs::read_dir(&snap).is_ok_and(|entries| {
            entries.filter_map(|entry| entry.ok()).any(|entry| {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                name.ends_with(".safetensors") || name.ends_with(".zt")
            })
        });
    if !weights {
        return (false, "no safetensors".to_string());
    }
    let Some(platform) = tune::this_box() else {
        return (false, "no engine".to_string());
    };
    match runtime::engine::load::identify(&snap, platform) {
        Ok(deployment) => (true, deployment.to_string()),
        Err(_) if pipeline => (false, "(no deployment)".to_string()),
        Err(_) => (false, "no deployment".to_string()),
    }
}

#[derive(serde::Serialize)]
pub struct ModelList {
    store: PathBuf,
    artifacts: Vec<Artifact>,
    snapshots_dir: PathBuf,
    snapshots: Vec<Snapshot>,
    snapshot_bytes: u64,
    dead: Option<DeadWeight>,
}

#[derive(serde::Serialize)]
struct DeadWeight {
    dir: PathBuf,
    files: usize,
    bytes: u64,
}

#[derive(serde::Serialize)]
struct Artifact {
    name: String,
    address: String,
    deployment: Option<String>,
    backend: Option<String>,
    root: PathBuf,
    shards: usize,
    bytes: u64,
    tensors: usize,
    written_by: Option<String>,
    source: Option<String>,
    runtimes: Vec<RuntimeBuild>,
    generative: Option<facts::GenerativeFacts>,
}

#[derive(serde::Serialize)]
struct RuntimeBuild {
    key: String,
    bytes: u64,
    runtime_quant: Option<String>,
}

#[derive(serde::Serialize)]
struct Snapshot {
    repo_id: String,
    servable: bool,
    detail: String,
    bytes: u64,
}

impl crate::ui::Report for ModelList {
    fn render(&self, palette: &Palette) {
        println!("Artifacts ({}):", self.store.display());
        if self.artifacts.is_empty() {
            println!(
                "  {}",
                palette.dim("(none — `pie model import <org>/<name>`)")
            );
        }
        let mut table = Table::new(
            [
                Align::Left,
                Align::Right,
                Align::Right,
                Align::Left,
                Align::Left,
            ],
            1,
        );
        for artifact in &self.artifacts {
            let shards = match artifact.shards {
                0 => String::new(),
                n => format!(" +{n}"),
            };
            let landing = match (&artifact.deployment, &artifact.backend) {
                (Some(deployment), Some(backend)) => format!("{deployment} · {backend}"),
                (Some(deployment), None) => deployment.clone(),
                _ => "unstamped".to_string(),
            };
            let from = artifact
                .source
                .as_deref()
                .map(|s| format!("← {s},"))
                .unwrap_or_default();
            let by = artifact
                .written_by
                .as_deref()
                .map(|v| format!("pie {v}"))
                .unwrap_or_else(|| "provenance missing".to_string());
            table.push(Row::new(
                Mark::Plain,
                [
                    artifact.address.clone(),
                    crate::ui::bytes(artifact.bytes),
                    format!("{} tensors{shards}", artifact.tensors),
                    landing,
                    format!("{from}{by}"),
                ],
            ));
            if let Some(generative) = &artifact.generative {
                table.push(Row::new(
                    Mark::Plain,
                    [
                        "  generative".to_string(),
                        String::new(),
                        if generative.text_to_image() {
                            "text-to-image".to_string()
                        } else {
                            String::new()
                        },
                        generative.summary(),
                        String::new(),
                    ],
                ));
            }
            for runtime in &artifact.runtimes {
                let quant = runtime
                    .runtime_quant
                    .as_deref()
                    .map(|q| format!(", {q}"))
                    .unwrap_or_default();
                table.push(Row::new(
                    Mark::Plain,
                    [
                        format!("  runtime/{}", runtime.key),
                        crate::ui::bytes(runtime.bytes),
                        String::new(),
                        String::new(),
                        format!("built{quant}"),
                    ],
                ));
            }
        }
        table.print(palette);

        if self.snapshots.is_empty() {
            return;
        }
        println!(
            "\nRaw snapshots ({}, {}):",
            self.snapshots_dir.display(),
            crate::ui::bytes(self.snapshot_bytes)
        );
        let mut table = Table::new([Align::Left, Align::Right, Align::Left], 1);
        for snapshot in &self.snapshots {
            table.push(Row::new(
                if snapshot.servable {
                    Mark::Plain
                } else {
                    Mark::Absent
                },
                [
                    snapshot.repo_id.clone(),
                    crate::ui::bytes(snapshot.bytes),
                    snapshot.detail.clone(),
                ],
            ));
        }
        table.print(palette);
        if self.snapshots.iter().any(|snapshot| snapshot.servable) {
            println!(
                "  {}",
                palette.dim(
                    "The deployment shown is the one an import picks by itself; `pie model import \
                     <repo> --deployment <NAME>` imports as another (`--deployment '?'` lists every deployment this \
                     build ships)."
                )
            );
        }

        if let Some(dead) = &self.dead {
            println!(
                "\nDead weight ({}, {}):",
                dead.dir.display(),
                crate::ui::bytes(dead.bytes)
            );
            println!(
                "  {} file(s) from before the artifact became the serving file. \
                 A boot reads its planes out of the model's own `.zt` now and \
                 opens none of these — they are safe to delete, and nothing here \
                 deletes them.",
                dead.files,
            );
        }
    }
}

fn dead_weight() -> Option<DeadWeight> {
    let dir = paths::pie_home().join("cache").join("weights");
    let mut files = 0usize;
    let mut bytes = 0u64;
    for entry in std::fs::read_dir(&dir).ok()?.filter_map(|it| it.ok()) {
        let path = entry.path();
        let dead = path.extension().is_some_and(|extension| {
            extension.eq_ignore_ascii_case("tiers") || extension.eq_ignore_ascii_case("weights")
        });
        if dead && path.is_file() {
            files += 1;
            bytes += entry.metadata().map_or(0, |meta| meta.len());
        }
    }
    (files > 0).then_some(DeadWeight { dir, files, bytes })
}

fn list() -> Result<Answer> {
    let artifacts = store::entries()?;
    let hub = hub_dir();
    let mut snapshots: Vec<Snapshot> = match std::fs::read_dir(&hub) {
        Ok(entries) => entries
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let repo_id = dirname_to_repo_id(&name)?;
                let (servable, detail) = check_pie_compatibility(&e.path());
                Some(Snapshot {
                    repo_id,
                    servable,
                    detail,
                    bytes: store::staging_bytes(&e.path()),
                })
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    snapshots.sort_by(|a, b| a.repo_id.cmp(&b.repo_id));

    Ok(Answer::report(ModelList {
        store: store::dir(),
        artifacts: artifacts
            .into_iter()
            .map(|e| Artifact {
                address: e.address().to_string(),
                shards: e.shards(),
                runtimes: e
                    .runtimes
                    .iter()
                    .map(|r| RuntimeBuild {
                        key: r.key.clone(),
                        bytes: r.bytes,
                        runtime_quant: r.runtime_quant.clone(),
                    })
                    .collect(),
                generative: facts::of(e.deployment.as_deref()),
                name: e.name,
                deployment: e.deployment,
                backend: e.backend,
                root: e.root,
                bytes: e.bytes,
                tensors: e.tensors,
                written_by: e.written_by,
                source: e.source,
            })
            .collect(),
        snapshots_dir: hub,
        snapshot_bytes: snapshots.iter().map(|s| s.bytes).sum(),
        snapshots,
        dead: dead_weight(),
    }))
}

fn one(name: &str) -> Result<store::Entry> {
    match store::find(name)? {
        store::Resolved::One(entry) => Ok(*entry),
        store::Resolved::Missing => bail!(
            "no artifact {name:?} in {}; `pie model list` shows what is there",
            store::dir().display()
        ),
        store::Resolved::Ambiguous(candidates) => bail!(
            "{name:?} names {} artifacts of one model, not one: {}. Name the \
             one you mean — that is what the rest of the filename is for, and \
             `pie model list` prints each in full.",
            candidates.len(),
            candidates
                .iter()
                .map(|candidate| format!("`{candidate}`"))
                .collect::<Vec<_>>()
                .join(", "),
        ),
    }
}

fn info(name: String) -> Result<Answer> {
    let entry = one(&name)?;
    Ok(Answer::report(ModelInfo {
        deployment: entry.deployment.clone(),
        backend: entry.backend.clone(),
        address: entry.address().to_string(),
        shards: entry.shards(),
        runtimes: entry
            .runtimes
            .iter()
            .map(|r| RuntimeBuild {
                key: r.key.clone(),
                bytes: r.bytes,
                runtime_quant: r.runtime_quant.clone(),
            })
            .collect(),
        generative: facts::of(entry.deployment.as_deref()).map(|mut generative| {
            if let Some(trace) = entry.deployment.as_deref().and_then(facts::traced) {
                generative.inputs = facts::inputs(&trace);
                generative.switches = facts::switches(&trace);
            }
            generative
        }),
        name: entry.name,
        root: entry.root,
        files: entry.files,
        bytes: entry.bytes,
        tensors: entry.tensors,
        written_by: entry.written_by,
        source: entry.source,
    }))
}

#[derive(serde::Serialize)]
pub struct ModelInfo {
    name: String,
    address: String,
    deployment: Option<String>,
    backend: Option<String>,
    root: PathBuf,
    files: Vec<PathBuf>,
    shards: usize,
    bytes: u64,
    tensors: usize,
    written_by: Option<String>,
    source: Option<String>,
    runtimes: Vec<RuntimeBuild>,
    generative: Option<facts::GenerativeFacts>,
}

impl crate::ui::Report for ModelInfo {
    fn render(&self, palette: &Palette) {
        println!("{}", palette.bold(&self.address));
        let mut table = Table::new([Align::Left, Align::Left], 1);
        let mut row = |k: &str, v: String| table.push(Row::new(Mark::Plain, [k.to_string(), v]));
        if self.address != self.name {
            row("model", self.name.clone());
        }
        if let Some(deployment) = &self.deployment {
            row("deployment", deployment.clone());
        }
        if let Some(backend) = &self.backend {
            row("backend", backend.clone());
        }
        row("size", crate::ui::bytes(self.bytes));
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
        row("path", crate::ui::short_path(&self.root));
        for runtime in &self.runtimes {
            let quant = runtime
                .runtime_quant
                .as_deref()
                .map(|q| format!(" ({q})"))
                .unwrap_or_default();
            row(
                "runtime",
                format!(
                    "{} — {}{quant}",
                    runtime.key,
                    crate::ui::bytes(runtime.bytes)
                ),
            );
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
                if !schedule.pinned_sigmas.is_empty() {
                    row(
                        "sigmas",
                        schedule
                            .pinned_sigmas
                            .iter()
                            .map(|s| format!("{s:.4}"))
                            .collect::<Vec<_>>()
                            .join(", "),
                    );
                }
                row("train steps", schedule.train_steps.to_string());
            }
            if !generative.inputs.is_empty() {
                row("inputs", generative.inputs.join(", "));
            }
            if !generative.switches.is_empty() {
                row("switches", generative.switches.join("; "));
            }
            table.print(palette);

            if generative.text_to_image() {
                println!(
                    "  {}",
                    palette.dim(
                        "this deployment binds the standard `latents` and `timestep` inputs: \
                         `pie run text-to-media -- --prompt \"...\"` drives it."
                    )
                );
            }
        }

        if let Some(deployment) = &self.deployment {
            println!(
                "  {}",
                palette.dim(format!(
                    "imported as `{deployment}`; `pie model import <source> --deployment <NAME>` imports \
                     the same source as another deployment (`--deployment '?'` lists every deployment this build \
                     ships)."
                ))
            );
        }
        println!(
            "\n{}",
            palette.dim(format!("[model]\nmodel = \"{}\"", self.address))
        );
    }
}

pub(crate) fn fetch_snapshot(
    repo_id: &str,
    revision: Option<&str>,
    allow: &[String],
    json: bool,
) -> Result<PathBuf> {
    fmt::parse_repo_id(repo_id)?;
    println!("Fetching {repo_id}");

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let label = repo_id.to_string();
    let revision = revision.map(str::to_string);
    let allow = allow.to_vec();
    let progress = ProgressBar::new(json);
    let sink = progress.sink();
    let snapshot_path = runtime.block_on(async move {
        hf::snapshot_download(&label, revision.as_deref(), &allow, sink).await
    });
    progress.finish();
    let snapshot_path = snapshot_path?;
    println!(
        "{} fetched to {}{}",
        crate::ui::Mark::Did.render(&crate::ui::Palette::for_stream(crate::ui::Stream::Stdout)),
        crate::ui::short_path(&snapshot_path),
        progress.summary()
    );
    Ok(snapshot_path)
}

#[derive(Clone)]
struct ProgressBar {
    inner: std::sync::Arc<ProgressBarInner>,
}

struct ProgressBarInner {
    total_files: AtomicU64,
    total_bytes: AtomicU64,
    bytes_done: AtomicU64,
    /// The wanted bytes already on disk when the download started.
    held: AtomicU64,
    started: Instant,
    last_draw: Mutex<Instant>,
    finished: AtomicBool,
    is_tty: bool,
    /// Under the global `--json`, progress is JSON lines on stdout instead of the bar.
    json: Option<crate::ui::JsonProgress>,
}

impl ProgressBarInner {
    fn draw(&self) {
        if let Some(json) = &self.json {
            let held = self.held.load(Ordering::Relaxed);
            json.emit(
                held + self.bytes_done.load(Ordering::Relaxed),
                held + self.total_bytes.load(Ordering::Relaxed),
            );
            return;
        }
        if !self.is_tty {
            return;
        }
        let now = Instant::now();
        {
            let mut last = self.last_draw.lock().unwrap();
            if now.duration_since(*last).as_millis() < 100 {
                return;
            }
            *last = now;
        }
        let done = self.bytes_done.load(Ordering::Relaxed);
        let total = self.total_bytes.load(Ordering::Relaxed);
        let elapsed = now.duration_since(self.started).as_secs_f64().max(0.001);
        let rate = done as f64 / elapsed;
        let pct = if total > 0 {
            (done as f64 / total as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let bar_width = 30usize;
        let filled = (pct * bar_width as f64).round() as usize;
        let bar: String = "█".repeat(filled) + &"░".repeat(bar_width - filled);
        let eta = if total > done && rate > 1.0 && elapsed > 2.0 {
            let remaining = std::time::Duration::from_secs_f64((total - done) as f64 / rate);
            format!(" {} left", crate::ui::duration(remaining))
        } else {
            String::new()
        };
        let body = format!(
            "  {bar} {pct:>5.1}% {done} / {total} @ {rate}{eta}",
            pct = pct * 100.0,
            done = crate::ui::bytes(done),
            total = crate::ui::bytes(total),
            rate = crate::ui::rate(rate),
        );
        eprint!("\r\x1b[K{}", crate::ui::clip(&body, crate::ui::width()));
        let _ = std::io::stderr().flush();
    }
}

impl hf::Progress for ProgressBarInner {
    fn start(&self, files: u64, bytes: u64, held: u64) {
        self.total_files.store(files, Ordering::Relaxed);
        self.total_bytes.store(bytes, Ordering::Relaxed);
        self.held.store(held, Ordering::Relaxed);
        self.draw();
    }

    fn advance(&self, bytes: u64) {
        self.bytes_done.fetch_add(bytes, Ordering::Relaxed);
        self.draw();
    }
}

impl ProgressBar {
    fn new(json: bool) -> Self {
        Self {
            inner: std::sync::Arc::new(ProgressBarInner {
                total_files: AtomicU64::new(0),
                total_bytes: AtomicU64::new(0),
                bytes_done: AtomicU64::new(0),
                held: AtomicU64::new(0),
                started: Instant::now(),
                last_draw: Mutex::new(Instant::now()),
                finished: AtomicBool::new(false),
                is_tty: std::io::stderr().is_terminal(),
                json: json.then(|| crate::ui::JsonProgress::new("download")),
            }),
        }
    }

    fn sink(&self) -> std::sync::Arc<dyn hf::Progress> {
        self.inner.clone()
    }

    fn finish(&self) {
        self.inner.finished.store(true, Ordering::Relaxed);
        if self.inner.is_tty {
            eprint!("\r\x1b[K");
            let _ = std::io::stderr().flush();
        }
    }

    fn summary(&self) -> String {
        let moved = self.inner.bytes_done.load(Ordering::Relaxed);
        if moved == 0 {
            return String::new();
        }
        format!(
            " ({} in {})",
            crate::ui::bytes(moved),
            crate::ui::duration(self.inner.started.elapsed())
        )
    }
}

fn remove(name: String, skip_confirm: bool) -> Result<Answer> {
    let entry = one(&name)?;

    let files = entry.files.len() + entry.runtimes.iter().map(|r| r.files.len()).sum::<usize>();
    let derived = match entry.runtimes.len() {
        0 => String::new(),
        n => format!(", {n} build(s)"),
    };
    let what = format!(
        "artifact {name} ({}, {files} file(s){derived})",
        crate::ui::bytes(entry.total_bytes()),
    );

    if !skip_confirm
        && !crate::ui::confirm(
            &format!("Remove {what}?"),
            &format!("pie model remove {name} --yes"),
        )?
    {
        return Ok(Answer::noop("aborted; nothing was removed"));
    }

    store::remove(&entry)?;
    Ok(Answer::did(format!("removed {what}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn the_row_override_parses_as_a_name_and_is_absent_by_default() {
        #[derive(Parser)]
        struct Just {
            #[command(flatten)]
            args: ImportArgs,
        }

        let plain = Just::parse_from(["pie", "google/gemma-4-E4B-it"]).args;
        assert_eq!(plain.deployment, None, "no flag is no override");

        let named = Just::parse_from([
            "pie",
            "google/gemma-4-E4B-it",
            "--deployment",
            "gemma4-e4b-vision-bf16-kv-bf16",
        ])
        .args;
        assert_eq!(
            named.deployment.as_deref(),
            Some("gemma4-e4b-vision-bf16-kv-bf16")
        );

        assert!(Just::try_parse_from(["pie", "google/gemma-4-E4B-it", "--deployment"]).is_err());
    }
}
