//! Local checkpoint, `.zt` artifact, or adapter compatibility checking (`ztensor families`, `ztensor check`).

use std::path::Path;

use anyhow::{Result, bail};
use runtime::engine::load::Platform;
use serde::{Deserialize, Serialize};

/// The checks `--many` runs at once.
const AT_ONCE: usize = 8;

/// What a local source folder is.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    /// A whole model.
    Model,
    /// Weights that ride on a base model.
    Adapter,
}

/// What this build does with a source.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Verdict {
    /// An import takes it as stored (or the `.zt` artifact is ready to serve).
    Ready,
    /// An import takes it only by quantizing it again, for the deployment named.
    Convert,
    /// Nothing here loads it; `reason` says why.
    Unsupported,
}

/// An adapter's facts, as its own files state them.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Adapter {
    /// The kind of adapter: `lora` and the rest, or a Stanza program's name.
    #[serde(rename = "type")]
    pub kind: String,
    /// What it attaches to.
    pub targets: Vec<String>,
    /// Its rank, where it has one.
    pub rank: Option<u64>,
}

/// One local check's answer.
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Checked {
    /// The local source path as given.
    pub source: String,
    /// A model or an adapter.
    pub kind: Kind,
    /// What this build does with it.
    pub verdict: Verdict,
    /// Why it is unsupported.
    pub reason: Option<String>,
    /// What a load may still refuse a ready model for.
    pub unchecked: Option<String>,
    /// The stored formats of a `.zt` its platform's kernels do not read as they
    /// are, and what each lands as there.
    pub reads: Option<String>,
    /// That its rows are laid in the order one platform's kernels read, and
    /// so load on no other.
    pub laid: Option<String>,
    /// That it was imported by other rules than are held now, and should be
    /// again.
    pub stale: Option<String>,
    /// The package whose model it is.
    pub package: Option<String>,
    /// The deployment an import builds (or the `.zt` artifact serves).
    pub deployment: Option<String>,
    /// The target backend platform (`cuda`, `metal`, `vulkan`, `wgpu`, ...).
    pub backend: Option<String>,
    /// The deployment's weight dtype, as its name spells it.
    pub quant: Option<String>,
    /// The model an adapter rides on.
    pub base: Option<String>,
    /// An adapter's facts.
    pub adapter: Option<Adapter>,
}

/// Checks local folder paths concurrently (`AT_ONCE` worker threads) and invokes `on_each`
/// with `(source, Result<Checked>)` as each finishes.
pub fn check_many<S, F>(
    lines: &[S],
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
    on_each: F,
) where
    S: AsRef<str> + Sync,
    F: Fn(&str, Result<Checked>) + Sync,
{
    let next = std::sync::Mutex::new(
        lines
            .iter()
            .map(|l| l.as_ref().trim())
            .filter(|l| !l.is_empty()),
    );
    std::thread::scope(|scope| {
        for _ in 0..AT_ONCE {
            scope.spawn(|| {
                loop {
                    let Some(source) = next.lock().expect("sources poisoned").next() else {
                        return;
                    };
                    on_each(source, check(source, platform, arch));
                }
            });
        }
    });
}

/// Every family this build ships an entry for.
#[derive(Serialize)]
pub struct Families {
    /// One entry per family.
    pub families: Vec<Family>,
}

/// One family's entry.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Family {
    /// The family: its entry's stem, as `--arch` names its file.
    pub model_type: String,
    /// The entry's file.
    pub package: String,
    /// The sizes its `def model(size = ...)` takes, none for an entry of one.
    pub models: Vec<String>,
    /// Its models make images rather than text.
    pub generative: bool,
}

pub fn families() -> Families {
    let families = runtime::catalog::entries()
        .into_iter()
        .filter_map(|stem| {
            let program = runtime::catalog::open_entry(&stem, &poem::Args::new(), None).ok()?;
            let generative = serde_json::from_str::<serde_json::Value>(&program.meta())
                .is_ok_and(|meta| meta.get("latent").is_some());
            Some(Family {
                package: format!("{stem}.poem"),
                models: program.sizes(),
                model_type: stem,
                generative,
            })
        })
        .collect();
    Families { families }
}

/// The engine a check asks about: `--platform`, else the config's
/// `[engine] type`, else this host's.
pub fn platform_of(explicit: Option<&str>, config: Option<&Path>) -> Result<Platform> {
    Ok(named_platform(explicit, config)?.unwrap_or_else(crate::import::default_host_platform))
}

/// The platform the user names: `explicit`, else the `[engine].type` of the
/// config at `config`; none where neither names one.
pub fn named_platform(explicit: Option<&str>, config: Option<&Path>) -> Result<Option<Platform>> {
    if let Some(word) = explicit {
        return crate::import::parse_platform(word).map(Some);
    }
    let Some(path) = config else {
        return Ok(None);
    };
    let doc = std::fs::read_to_string(path)
        .map_err(|why| anyhow::anyhow!("cannot read config {}: {why}", path.display()))?;
    configured_platform(&doc)
        .map_err(|why| anyhow::anyhow!("the config at {}: {why:#}", path.display()))
}

fn configured_platform(doc: &str) -> Result<Option<Platform>> {
    let file: toml::Value =
        toml::from_str(doc).map_err(|why| anyhow::anyhow!("the config is not TOML: {why}"))?;
    let Some(kind) = file
        .get("engine")
        .and_then(|e| e.get("type"))
        .and_then(toml::Value::as_str)
    else {
        return Ok(None);
    };
    crate::import::parse_platform(kind).map(Some)
}

/// Checks a local checkpoint/adapter directory or packed `.zt` artifact at
/// `source`: a `.zt` as the architecture `arch` serves it.
pub fn check(
    source: &str,
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
) -> Result<Checked> {
    runtime::catalog::require().map_err(|why| anyhow::anyhow!("{why}"))?;
    let path = Path::new(source);
    if path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zt"))
    {
        return Ok(of_zt_file(source, path, platform, arch));
    }
    if !path.is_dir() {
        bail!("{source}: expected a local checkpoint/adapter directory or `.zt` artifact");
    }
    Ok(of_folder(source, path, platform, arch))
}

pub(crate) fn of_zt_file(
    source: &str,
    path: &Path,
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    let checked = blank(source, Kind::Model);
    // A `.zt` is served by the architecture that binds its tensors.
    let Some(arch) = arch else {
        return unsupported(
            checked,
            "it is served by the architecture that reads it: state it with `--arch \
             <family>.poem` and its `-a` arguments",
        );
    };
    let entry = match arch.open() {
        Ok(program) => program.identity(),
        Err(why) => {
            return unsupported(
                checked,
                &format!(
                    "`--arch {}{}` is no program this build serves: {}",
                    arch.file,
                    arch.flags(),
                    why.0
                ),
            );
        }
    };
    match entry_serves(arch, path, platform) {
        Ok(served) => {
            let checked = Checked {
                package: Some(entry),
                reads: reads(path, &served, platform),
                laid: laid(path, platform),
                stale: runtime::catalog::rules_changed(arch, path).or_else(|| {
                    let source = checkpoint::file::snapshot::open(path).ok()?;
                    served.held_apart(&source)
                }),
                ..checked
            };
            admitted(checked, &served, platform)
        }
        Err(e) => unsupported(checked, &format!("{e:#}")),
    }
}

/// [`Checked::reads`] of the artifact at `path`: `i8g32 as u8g32 (170
/// weights)`, `i8g32 widened (4 weights)`, a table by what its gather reads.
fn reads(path: &Path, served: &runtime::catalog::Deployment, platform: Platform) -> Option<String> {
    let source = checkpoint::file::snapshot::open(path).ok()?;
    let formats = poem_compiler::catalog::artifact_formats(&source).ok()?;
    let trace = served.trace(platform);
    let tables: Vec<&str> = trace.gathered_tables().map(|p| p.name.as_str()).collect();
    let mut told = std::collections::BTreeMap::<String, usize>::new();
    for (name, stored) in formats {
        let axes = source.tensor(&name).map_or(0, |t| t.shape().len());
        let word = |dtype: poem_ir::Dtype| poem::star::precision_word(dtype.into());
        let read = (platform.reads_stored(stored, axes))
            .filter(|read| !tables.contains(&name.as_str()) || platform.gathers_stored(*read));
        let lands = match read {
            Some(read) if read == stored => continue,
            Some(read) => format!("{} as {}", word(stored), word(read)),
            None => format!("{} widened", word(stored)),
        };
        *told.entry(lands).or_default() += 1;
    }
    let told: Vec<String> = (told.into_iter())
        .map(|(lands, weights)| format!("{lands} ({weights} weights)"))
        .collect();
    (!told.is_empty()).then(|| told.join(", "))
}

/// [`Checked::laid`] of the artifact at `path`, which loads on `platform`.
fn laid(path: &Path, platform: Platform) -> Option<String> {
    let source = checkpoint::file::snapshot::open(path).ok()?;
    let weights = (source.names())
        .filter(|name| poem::import::interleaved_in(&source, name).is_some())
        .count();
    (weights > 0).then(|| format!("for {platform:?} alone ({weights} weights in its row order)"))
}

/// The architecture `arch` serving the artifact at `path` imported to a
/// target of it, every plane it reads held.
fn entry_serves(
    arch: &runtime::arch::Arch,
    path: &Path,
    platform: Platform,
) -> Result<runtime::catalog::Deployment> {
    let served = runtime::catalog::serve_program(arch, path, Some(platform), &[])
        .map_err(|why| anyhow::anyhow!("{}", why.0))?;
    runtime::catalog::clear_program();
    let source =
        runtime::engine::load::open_source(path, served.program().program.checkpoint_files())?;
    let contract = served
        .contract(&source, platform)
        .map_err(|why| anyhow::anyhow!("{why}"))?;
    // What the engine's load compiles of it first.
    let target = checkpoint::plan::StorageTarget::for_backend(storage(platform), 0, 1);
    checkpoint::plan::compile(
        &crate::import::checkpoint_metadata(path)?,
        &contract,
        target,
    )?;
    Ok(served)
}

fn storage(platform: Platform) -> checkpoint::types::BackendKind {
    use checkpoint::types::BackendKind;
    match platform {
        Platform::Cuda => BackendKind::Cuda,
        Platform::Metal => BackendKind::Metal,
        Platform::Vulkan => BackendKind::Vulkan,
        Platform::Wgpu => BackendKind::Wgpu,
        Platform::Xla => BackendKind::Xla,
        Platform::Cerebras => BackendKind::Cerebras,
    }
}

/// The precision an entry's deployment is packed at: the last it states.
fn quant_of(served: &runtime::catalog::Deployment) -> Option<String> {
    let last = served.deploy.weights.iter().last()?;
    Some(poem::star::precision_word(*last))
}

fn of_folder(
    source: &str,
    dir: &Path,
    platform: Platform,
    arch: Option<&runtime::arch::Arch>,
) -> Checked {
    if dir.join("stanza.json").is_file() {
        return stanza(source, dir, platform);
    }
    if dir.join("adapter_config.json").is_file() {
        return peft(source, dir);
    }
    if !dir.join("config.json").is_file() {
        let zts = checkpoint::file::read::discover_zt_files(dir);
        if let [only] = zts.as_slice() {
            return of_zt_file(source, only, platform, arch);
        }
    }
    model(source, dir, platform)
}

fn blank(source: &str, kind: Kind) -> Checked {
    Checked {
        source: source.to_string(),
        kind,
        verdict: Verdict::Unsupported,
        reason: None,
        unchecked: None,
        reads: None,
        laid: None,
        stale: None,
        package: None,
        deployment: None,
        backend: None,
        quant: None,
        base: None,
        adapter: None,
    }
}

fn unsupported(mut checked: Checked, reason: &str) -> Checked {
    checked.verdict = Verdict::Unsupported;
    checked.reason = Some(reason.to_string());
    checked.deployment = None;
    checked.backend = None;
    checked.unchecked = None;
    checked
}

/// What `trace`, `platform`'s, asks that no kernel of that engine runs, where
/// a shared crate tells it: all of Metal's, and f16 rows on an engine that
/// computes none. `None` says nothing of the rest.
pub(crate) fn lacks_a_kernel(platform: Platform, trace: poem_ir::Trace) -> Option<String> {
    let why = match platform {
        Platform::Metal => poem_exec::metal::admit(&poem_exec::metal::a16(trace)).err()?,
        Platform::Vulkan | Platform::Wgpu | Platform::Xla => {
            format!("`{}` lands f16 rows", trace.computes_f16()?)
        }
        Platform::Cuda | Platform::Cerebras => return None,
    };
    Some(format!("this model asks for what no kernel runs: {why}"))
}

/// `served` as `platform`'s engine would load it: ready, or refused by what
/// that load refuses before it reads a weight.
fn admitted(
    checked: Checked,
    served: &runtime::catalog::Deployment,
    platform: Platform,
) -> Checked {
    let ready = Checked {
        verdict: Verdict::Ready,
        backend: Some(format!("{platform:?}").to_lowercase()),
        deployment: Some(served.name.clone()),
        quant: quant_of(served),
        ..checked
    };
    let trace = match served.try_trace(platform) {
        Ok(trace) => trace,
        Err(why) => return unsupported(ready, &why.0),
    };
    if let Some(why) = lacks_a_kernel(platform, trace) {
        return unsupported(ready, &why);
    }
    let unchecked = match platform {
        Platform::Metal => {
            "whether it fits in memory, the kernels attention reads its KV cache by, and what \
             only reading the weights tells"
        }
        _ => {
            "whether it fits in memory, and whether this engine has a kernel for every op at \
             these weights"
        }
    };
    Checked {
        unchecked: Some(unchecked.to_string()),
        ..ready
    }
}

fn model(source_name: &str, dir: &Path, platform: Platform) -> Checked {
    let checked = blank(source_name, Kind::Model);
    let config: serde_json::Value = match std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|text| {
            serde_json::from_str(&checkpoint::file::snapshot::python_literals(&text)).ok()
        }) {
        Some(config) => config,
        None => return unsupported(checked, "it states no `config.json`"),
    };
    let opened = runtime::engine::load::open_source(dir, None)
        .and_then(|source| Ok((source, crate::import::checkpoint_metadata(dir)?)));
    // A model entry reads it as it is stored, or several alike: one is then
    // the import's to name (`--arch`).
    if let Ok((source, metadata)) = &opened {
        use runtime::catalog::Unidentified;
        match runtime::catalog::identify_entry(dir, source, metadata) {
            Ok(served) => {
                let checked = Checked {
                    package: Some(served.origin_name().to_string()),
                    ..checked
                };
                return admitted(checked, &served, platform);
            }
            Err(several @ Unidentified::Several { .. }) => {
                return Checked {
                    verdict: Verdict::Ready,
                    backend: Some(format!("{platform:?}").to_lowercase()),
                    reason: Some(several.naming_each(|entry| crate::import::naming(dir, entry))),
                    unchecked: Some("which of them it is, and all a load asks of that one".into()),
                    ..checked
                };
            }
            Err(none @ Unidentified::NoImporters) => {
                return unsupported(checked, &none.to_string());
            }
            Err(Unidentified::None { .. }) => {}
        }
    }
    if let Err(why) = opened {
        return unsupported(checked, &format!("{why:#}"));
    }
    unsupported(checked, &no_deployment(&config))
}

fn no_deployment(config: &serde_json::Value) -> String {
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let quantized = config
        .get("quantization_config")
        .or_else(|| config.get("quantization"));
    match quantized {
        Some(quantization) => format!(
            "no deployment of the `{model_type}` models reads its quantization ({})",
            quantization_words(quantization)
        ),
        None => format!(
            "no deployment of the `{model_type}` models reads its weights as stored \
             (another size or layout than this build's models)"
        ),
    }
}

fn quantization_words(quantization: &serde_json::Value) -> String {
    let words: Vec<String> = ["quant_method", "bits", "group_size"]
        .iter()
        .filter_map(|key| {
            let value = quantization.get(*key)?;
            Some(match value {
                serde_json::Value::String(text) => text.clone(),
                other => format!("{key} {other}"),
            })
        })
        .collect();
    if words.is_empty() {
        "stated in its configuration".to_string()
    } else {
        words.join(", ")
    }
}

#[derive(Deserialize)]
struct Stanza {
    model: String,
    package: String,
    stanza: String,
    banks: Vec<Bank>,
}

#[derive(Deserialize)]
struct Bank {
    name: String,
    shape: Vec<u64>,
}

fn stanza(source: &str, dir: &Path, platform: Platform) -> Checked {
    let checked = blank(source, Kind::Adapter);
    let stated: Stanza = match std::fs::read(dir.join("stanza.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    {
        Some(stated) => stated,
        None => return unsupported(checked, "its `stanza.json` cannot be read"),
    };
    let mut targets: Vec<String> = Vec::new();
    for bank in &stated.banks {
        let target = bank
            .name
            .split('.')
            .skip_while(|word| *word == "layers" || word.bytes().all(|b| b.is_ascii_digit()))
            .collect::<Vec<_>>();
        let target = target[..target.len().saturating_sub(1)].join(".");
        if !targets.contains(&target) {
            targets.push(target);
        }
    }
    let checked = Checked {
        base: Some(stated.model.clone()),
        package: Some(stated.package.clone()),
        adapter: Some(Adapter {
            kind: stated.stanza.clone(),
            targets,
            rank: stated
                .banks
                .iter()
                .find(|bank| bank.name.ends_with(".lora_a"))
                .and_then(|bank| bank.shape.first().copied()),
        }),
        ..checked
    };
    let Ok(base) = runtime::catalog::open_spec(&stated.model) else {
        return unsupported(
            checked,
            &format!("this build ships no `{}` for it to ride on", stated.model),
        );
    };
    let trace = match base.trace(&stated.model, platform, &poem::star::Knobs::default()) {
        Ok(trace) => trace,
        Err(why) => return unsupported(checked, &format!("{why:#}")),
    };
    let registered: Vec<&str> = trace
        .banks
        .iter()
        .filter(|bank| bank.kind == poem_ir::BankKind::Adapter)
        .map(|bank| bank.name.as_str())
        .collect();
    match stated
        .banks
        .iter()
        .find(|bank| !registered.contains(&bank.name.as_str()))
    {
        Some(bank) => unsupported(
            checked,
            &format!(
                "`{}`'s program has no attachment point for its bank `{}`",
                stated.model, bank.name
            ),
        ),
        None => Checked {
            verdict: Verdict::Ready,
            ..checked
        },
    }
}

#[derive(Deserialize)]
struct Peft {
    base_model_name_or_path: Option<String>,
    peft_type: Option<String>,
    #[serde(default)]
    target_modules: serde_json::Value,
    r: Option<u64>,
}

fn peft(source: &str, dir: &Path) -> Checked {
    let checked = blank(source, Kind::Adapter);
    let stated: Peft = match std::fs::read(dir.join("adapter_config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    {
        Some(stated) => stated,
        None => return unsupported(checked, "its `adapter_config.json` cannot be read"),
    };
    let targets = match stated.target_modules {
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(|item| item.as_str().map(str::to_string))
            .collect(),
        serde_json::Value::String(pattern) => vec![pattern],
        _ => Vec::new(),
    };
    let kind = stated
        .peft_type
        .unwrap_or_else(|| "lora".to_string())
        .to_ascii_lowercase();
    let checked = Checked {
        base: stated.base_model_name_or_path,
        adapter: Some(Adapter {
            kind: kind.clone(),
            targets,
            rank: stated.r,
        }),
        ..checked
    };
    unsupported(
        checked,
        &format!(
            "this build reads no PEFT {kind} adapter: no program here names its target modules \
             as attachment points"
        ),
    )
}

#[cfg(test)]
mod platform_tests {
    use super::*;

    /// A check refuses what the engine's load does, on a host of any kind, and
    /// a ready one says what is left to the load.
    #[test]
    fn a_check_refuses_what_a_metal_load_refuses() {
        let asked = |name: &str, platform| {
            let served = poem_compiler::catalog::deployment(name).expect("the catalog holds it");
            admitted(blank(name, Kind::Model), served, platform)
        };
        let ready = asked("f5_tts(size=base)-f16-kv-bf16", Platform::Metal);
        assert_eq!((ready.verdict, ready.reason), (Verdict::Ready, None));
        assert!(ready.unchecked.is_some());
        let refused = asked("f5_tts(size=base)-bf16-kv-bf16", Platform::Metal);
        assert_eq!(refused.verdict, Verdict::Unsupported);
        assert!(refused.reason.is_some_and(|why| why.contains("F16")));
    }

    /// A check asks of the engine the config boots, not this build's first.
    #[test]
    fn the_config_engine_names_the_engine_checked() {
        for (kind, want) in [
            ("vulkan", Platform::Vulkan),
            ("wgpu", Platform::Wgpu),
            ("cuda", Platform::Cuda),
            ("metal", Platform::Metal),
        ] {
            let doc = format!("[engine]\ntype = \"{kind}\"\ndevice = [\"{kind}:0\"]\n");
            assert_eq!(configured_platform(&doc).unwrap(), Some(want), "{kind}");
        }
        assert_eq!(configured_platform("").unwrap(), None);
        assert_eq!(
            configured_platform("[server]\nlisten = \"127.0.0.1:1\"\n").unwrap(),
            None
        );
        assert!(configured_platform("[engine]\ntype = \"abacus\"\n").is_err());
    }
}
