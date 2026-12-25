//! Teacher-forced logit dump diagnostics (`pie-doctor logits`).

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;

#[derive(Args, Debug)]
pub struct LogitsArgs {
    /// The `.zt` artifact served, as `[model] weights`.
    #[arg(long)]
    pub weights: PathBuf,

    /// Comma-separated token IDs to teacher-force (e.g. `151644,872,198,9707`).
    #[arg(long, value_delimiter = ',', num_args = 1..)]
    pub tokens: Vec<u32>,

    /// The architecture serving the artifact (`qwen35.poem`), as `[model]
    /// arch`.
    #[arg(long, value_name = "FILE|PATH")]
    pub arch: Option<String>,

    /// One of the architecture's arguments (`-a size=d0p8b`), as `[model]
    /// args`. Repeatable.
    #[arg(short = 'a', long = "arg", value_name = "KEY=VAL")]
    pub args: Vec<String>,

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

    /// Explicit tuning profile `.toml` file or profiles directory (defaults to `<cache_dir>/profiles`).
    #[arg(long, value_name = "PATH")]
    pub profile: Option<PathBuf>,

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

/// The artifact `weights` names, and the deployment `arch` serves it as.
fn resolve_artifact_and_deployment(
    weights: &Path,
    arch: Option<&str>,
    args: &[String],
) -> Result<(PathBuf, runtime::catalog::Deployment)> {
    let arch = arch
        .map(|file| {
            runtime::arch::parse_args(args)
                .map(|args| runtime::arch::Arch::new(file, args))
                .map_err(|why| anyhow!(why))
        })
        .transpose()?;
    anyhow::ensure!(
        arch.is_some() || args.is_empty(),
        "`-a` states arguments of no `--arch`"
    );
    let artifact = server::weights::resolve(&weights.to_string_lossy(), arch.as_ref())?
        .path()
        .to_path_buf();
    let arch = arch.ok_or_else(|| {
        anyhow!(
            "{} is served by the architecture that reads it: state it with `--arch` \
             and its `-a` arguments",
            artifact.display()
        )
    })?;
    let deployment = tune::served(&artifact, &arch, "cuda").map_err(|why| anyhow!("{why}"))?;
    Ok((artifact, deployment))
}

pub fn run(
    args: LogitsArgs,
    config_path: Option<&Path>,
    cache_dir_override: Option<&Path>,
    models_dir_cli_set: bool,
    kernels_dir_cli_set: bool,
    json_mode: bool,
) -> Result<()> {
    if args.tokens.is_empty() {
        bail!("`--tokens` requires at least one token ID");
    }

    let cfg_doc: Option<toml::Value> = match config_path {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading config `{}`", path.display()))?;
            Some(
                toml::from_str(&text)
                    .with_context(|| format!("parsing TOML in `{}`", path.display()))?,
            )
        }
        None => None,
    };
    // The logits are CUDA's (and ROCm's) alone: a config naming another
    // engine is refused, not answered by CUDA in its place.
    if let Some(kind) = cfg_doc
        .as_ref()
        .and_then(|d| d.get("engine"))
        .and_then(|e| e.get("type"))
        .and_then(toml::Value::as_str)
        .filter(|kind| !matches!(*kind, "cuda" | "rocm"))
    {
        bail!(
            "`pie-doctor logits` runs on the CUDA and ROCm engines only, and this config names \
             `{kind}`: serve it on `{kind}` with `pie-server` instead"
        );
    }

    if !models_dir_cli_set
        && let Some(dir) = cfg_doc
            .as_ref()
            .and_then(|d| d.get("runtime"))
            .and_then(|r| r.get("models_dir"))
            .and_then(toml::Value::as_str)
    {
        runtime::catalog::overlay_dir(Path::new(dir)).map_err(|e| anyhow!("{}", e.0))?;
    }
    if !kernels_dir_cli_set
        && let Some(dir) = cfg_doc
            .as_ref()
            .and_then(|d| d.get("engine"))
            .and_then(|e| e.get("kernels_dir"))
            .and_then(toml::Value::as_str)
    {
        poem_compiler::kernels::set_kernel_overlay_dir(Some(PathBuf::from(dir)));
    }

    let (artifact, deployment) =
        resolve_artifact_and_deployment(&args.weights, args.arch.as_deref(), &args.args)?;
    let named = deployment.to_string();

    let cfg_profile = cfg_doc
        .as_ref()
        .and_then(|d| d.get("engine"))
        .and_then(|e| e.get("profile"))
        .and_then(toml::Value::as_str)
        .map(PathBuf::from);
    let effective_cache = cache_dir_override
        .map(Path::to_path_buf)
        .or_else(|| {
            cfg_doc
                .as_ref()
                .and_then(|d| d.get("runtime"))
                .and_then(|r| r.get("cache_dir"))
                .and_then(toml::Value::as_str)
                .map(PathBuf::from)
        })
        .unwrap_or_else(daemon::paths::default_cache_dir);
    let default_profiles = effective_cache.join("profiles");

    let explicit_profile = args.profile.as_deref().or(cfg_profile.as_deref());
    let profiles = match explicit_profile {
        Some(path) => {
            if !path.exists() {
                bail!("profile path `{}` does not exist", path.display());
            }
            Some(path)
        }
        None => default_profiles
            .exists()
            .then_some(default_profiles.as_path()),
    };
    let memory: server::config::MemoryConfig = cfg_doc
        .as_ref()
        .and_then(|d| d.get("engine"))
        .and_then(|e| e.get("memory"))
        .cloned()
        .map(toml::Value::try_into)
        .transpose()
        .context("reading `[engine.memory]`")?
        .unwrap_or_default();
    let steps = tune::teacher_forced_logits(
        &artifact,
        &deployment,
        &args.tokens,
        args.prefill,
        args.top_k,
        args.device,
        memory.residency().device,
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
        if json_mode {
            println!(
                "{}",
                serde_json::json!({
                    "ok": true,
                    "deployment": named,
                    "steps": steps.len(),
                    "out": out_path.display().to_string(),
                })
            );
        } else {
            println!(
                "✓ wrote {} teacher-forced steps ({named}) to {}",
                steps.len(),
                out_path.display()
            );
        }
        return Ok(());
    }

    print!("{jsonl}");
    Ok(())
}
