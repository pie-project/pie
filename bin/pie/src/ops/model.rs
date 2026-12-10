use std::io::{BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use checkpoint::executor::Progress;
use clap::{Args, Subcommand};
use daemon::paths;
use server::store;

use crate::ui::{Align, Answer, Bar, JsonProgress, Mark, Palette, Row, Table};

pub mod check;
pub mod facts;
pub mod import;
pub mod reload;

use check::{Checked, Families, Verdict};
use import::{ImportOptions, Observer, Outcome, PlatformChoice};

#[derive(Args, Debug)]
pub struct ImportArgs {
    /// Local checkpoint directory (`config.json` + `*.safetensors`) or `.gguf` / `.zt` file.
    pub source: String,
    #[arg(long, value_name = "PATH")]
    pub aux: Option<String>,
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
    /// Exit when standard input closes, so an import never outlives the program that started it.
    #[arg(long)]
    pub parent_stdin: bool,
}

#[derive(Args, Debug)]
pub struct CheckArgs {
    /// A local checkpoint or adapter directory on this machine.
    #[arg(required_unless_present = "many")]
    pub source: Option<String>,
    /// The tokens one chat holds, which the memory need is planned at.
    #[arg(long, default_value_t = 32768)]
    pub context: u32,
    /// Read local directory paths from standard input, one per line,
    /// and print one JSON line for each as its check ends.
    #[arg(long, conflicts_with = "source")]
    pub many: bool,
}

#[derive(Subcommand, Debug)]
pub enum ModelCmd {
    List,

    Info {
        name: String,
    },
    Import(ImportArgs),
    /// Writes a local checkpoint's weights over a running server's model, in place.
    Reload(reload::ReloadArgs),
    Remove {
        name: String,
        #[arg(long, short = 'y')]
        yes: bool,
    },
    /// Every architecture this build's packages hold models of.
    Families,
    /// Whether an import takes a local checkpoint directory, and whether this machine holds it.
    Check(CheckArgs),
}

pub(crate) struct CliObserver {
    bar: Bar,
    current: String,
    convert_json: Option<JsonProgress>,
}

impl CliObserver {
    pub(crate) fn new(json: bool) -> Self {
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
        println!("{}: {verdict}", self.0.source);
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
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
        eprintln!("{who}: standard input closed; stopping");
        std::process::exit(1);
    });
}

#[derive(serde::Serialize)]
struct CheckFailed<'a> {
    source: &'a str,
    error: String,
}

pub fn run(cmd: ModelCmd, global: &daemon::GlobalArgs, json: bool) -> Result<Answer> {
    match cmd {
        ModelCmd::List => list(),
        ModelCmd::Info { name } => info(name),
        ModelCmd::Import(args) => {
            if args.parent_stdin {
                exit_when_stdin_closes("import");
            }
            let platform = match daemon::config_path(global) {
                Some((path, origin)) => PlatformChoice::ConfigFile {
                    path,
                    origin: origin.describe(),
                },
                None => PlatformChoice::Auto,
            };
            let opts = ImportOptions {
                source: args.source,
                aux: args.aux,
                deployment: args.deployment,
                out: args.out,
                dry_run: args.dry_run,
                force: args.force,
                delete_source: args.delete_source,
                consume_source: args.consume_source,
                keep_source: args.keep_source,
                platform,
            };
            let mut observer = CliObserver::new(json);
            match import::run(opts, &mut observer)? {
                Outcome::Did(msg) => Ok(Answer::did(msg)),
                Outcome::Noop(msg) => Ok(Answer::noop(msg)),
            }
        }
        ModelCmd::Reload(args) => reload::run(args, global),
        ModelCmd::Remove { name, yes } => remove(name, yes),
        ModelCmd::Families => Ok(Answer::report(FamiliesReport(check::families()))),
        ModelCmd::Check(args) => {
            if !args.many {
                let source = args.source.as_deref().unwrap_or_default();
                let checked = check::check(source, args.context)?;
                Ok(Answer::report(CheckedReport(checked)))
            } else {
                let lines: Vec<String> = std::io::stdin()
                    .lock()
                    .lines()
                    .collect::<std::io::Result<_>>()
                    .context("reading the sources on standard input")?;
                check::check_many(&lines, args.context, |source, res| {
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
                Ok(Answer::quiet())
            }
        }
    }
}

#[derive(serde::Serialize)]
pub struct ModelList {
    store: PathBuf,
    artifacts: Vec<Artifact>,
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

impl crate::ui::Report for ModelList {
    fn render(&self, palette: &Palette) {
        println!("Artifacts ({}):", self.store.display());
        if self.artifacts.is_empty() {
            println!(
                "  {}",
                palette.dim("(none — `pie model import <checkpoint-dir>`)")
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
    let store_dir = paths::artifacts_dir();
    let artifacts = store::entries_in(&store_dir)?;

    Ok(Answer::report(ModelList {
        store: store_dir,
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
        dead: dead_weight(),
    }))
}

fn one(name: &str) -> Result<store::Entry> {
    let store_dir = paths::artifacts_dir();
    match store::find_in(&store_dir, name)? {
        store::Resolved::One(entry) => Ok(*entry),
        store::Resolved::Missing => bail!(
            "no artifact {name:?} in {}; `pie model list` shows what is there",
            store_dir.display()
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

        let plain = Just::parse_from(["pie", "/models/gemma-4-E4B-it"]).args;
        assert_eq!(plain.deployment, None, "no flag is no override");

        let named = Just::parse_from([
            "pie",
            "/models/gemma-4-E4B-it",
            "--deployment",
            "gemma4-e4b-vision-bf16-kv-bf16",
        ])
        .args;
        assert_eq!(
            named.deployment.as_deref(),
            Some("gemma4-e4b-vision-bf16-kv-bf16")
        );

        assert!(Just::try_parse_from(["pie", "/models/gemma-4-E4B-it", "--deployment"]).is_err());
    }
}
