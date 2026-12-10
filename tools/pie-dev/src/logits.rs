//! Teacher-forced logit dump diagnostics (`pie-dev logits`).

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;
use daemon::paths;
use server::store;

#[derive(Args, Debug)]
pub struct LogitsArgs {
    /// Imported model name (e.g. `Qwen--Qwen3-0.6B`) or path to a `.zt` archive / directory.
    #[arg(long)]
    pub model: String,

    /// Comma-separated token IDs to teacher-force (e.g. `151644,872,198,9707`).
    #[arg(long, value_delimiter = ',', num_args = 1..)]
    pub tokens: Vec<u32>,

    /// Explicit catalog deployment name; inferred from the `.zt` serving stamp when omitted.
    #[arg(long)]
    pub deployment: Option<String>,

    /// Number of leading tokens to run as one prefill step before single-token
    /// teacher-forced decode (default: 1, teacher-forcing every position).
    #[arg(long, default_value_t = 1)]
    pub prefill: usize,

    /// Number of top vocabulary candidates to record per position.
    #[arg(long, default_value_t = 5)]
    pub top_k: usize,

    /// GPU device ordinal (default: 0).
    #[arg(long, default_value_t = 0)]
    pub device: i32,

    /// Skip device measurements at load (`[engine] measure = false`).
    #[arg(long)]
    pub no_measure: bool,

    /// Write JSONL output to a file instead of stdout.
    #[arg(long, value_name = "PATH")]
    pub out: Option<PathBuf>,

    /// Also write contiguous little-endian `f32` logit rows (`[steps, vocab_size]`).
    #[arg(long, value_name = "PATH")]
    pub dump_logits: Option<PathBuf>,
}

fn resolve_artifact_and_deployment(
    model: &str,
    explicit_deployment: Option<&str>,
) -> Result<(PathBuf, String)> {
    let candidate = Path::new(model);
    let artifact = if candidate.is_file() {
        candidate.to_path_buf()
    } else if candidate.is_dir() {
        let archive = candidate.join(store::ARCHIVE_FILE);
        if archive.is_file() {
            archive
        } else {
            let roots = checkpoint::file::read::discover_zt_files(candidate);
            roots
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("no `.zt` archive found under `{}`", candidate.display()))?
        }
    } else {
        let store_dir = paths::artifacts_dir();
        let direct = store::archive_path_in(&store_dir, model);
        if direct.is_file() {
            direct
        } else {
            let entries = store::entries_in(&store_dir)?;
            let needle = model.to_lowercase();
            let found = entries
                .into_iter()
                .find(|e| {
                    e.name.eq_ignore_ascii_case(model)
                        || e.address().eq_ignore_ascii_case(model)
                        || e.name.to_lowercase().contains(&needle)
                })
                .ok_or_else(|| {
                    anyhow!(
                        "model `{model}` not found as a path or imported artifact in `{}`",
                        store_dir.display()
                    )
                })?;
            found.root
        }
    };

    let deployment = match explicit_deployment {
        Some(dep) => dep.to_owned(),
        None => checkpoint::file::serve::stamp_of(&artifact)
            .with_context(|| format!("reading serving stamp from `{}`", artifact.display()))?
            .map(|s| s.deployment)
            .ok_or_else(|| {
                anyhow!(
                    "`{}` carries no serving stamp; pass `--deployment <name>` explicitly",
                    artifact.display()
                )
            })?,
    };
    Ok((artifact, deployment))
}

pub fn run(args: LogitsArgs) -> Result<()> {
    if args.tokens.is_empty() {
        bail!("`--tokens` requires at least one token ID");
    }
    let (artifact, deployment) =
        resolve_artifact_and_deployment(&args.model, args.deployment.as_deref())?;
    let profiles_dir = paths::pie_home().join("profiles");
    let profiles = profiles_dir.exists().then_some(profiles_dir.as_path());
    let steps = tune::teacher_forced_logits(
        &artifact,
        &deployment,
        &args.tokens,
        args.prefill,
        args.top_k,
        args.device,
        profiles,
        !args.no_measure,
        args.dump_logits.as_deref(),
    )
    .map_err(|e| anyhow!("{e}"))?;

    let mut jsonl = String::new();
    for step in &steps {
        jsonl.push_str(&serde_json::to_string(step)?);
        jsonl.push('\n');
    }

    if let Some(out_path) = &args.out {
        let mut file = std::fs::File::create(out_path)
            .with_context(|| format!("creating `{}`", out_path.display()))?;
        file.write_all(jsonl.as_bytes())?;
        println!(
            "✓ wrote {} teacher-forced steps ({deployment}) to {}",
            steps.len(),
            out_path.display()
        );
        return Ok(());
    }

    print!("{jsonl}");
    Ok(())
}
