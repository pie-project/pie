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
pub fn check_many<S, F>(lines: &[S], platform: Platform, on_each: F)
where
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
                    on_each(source, check(source, platform));
                }
            });
        }
    });
}

/// Every architecture this build's packages hold models of.
#[derive(Serialize)]
pub struct Families {
    /// One entry per architecture and package.
    pub families: Vec<Family>,
}

/// The models of one architecture in one package.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Family {
    /// The architecture, as a checkpoint's `model_type` states it.
    pub model_type: String,
    /// The package that holds them.
    pub package: String,
    /// The package's models of it, miniatures left out.
    pub models: Vec<String>,
    /// Its models make images rather than text.
    pub generative: bool,
}

pub fn families() -> Families {
    let catalog = runtime::catalog::catalog();
    let mut families: Vec<Family> = Vec::new();
    for (package, model) in catalog.models() {
        if model.mini || model.arch.is_empty() {
            continue;
        }
        let generative = catalog
            .deployments()
            .filter(|deployment| deployment.model.id == model.id)
            .any(|deployment| {
                serde_json::from_str::<serde_json::Value>(&deployment.meta())
                    .is_ok_and(|meta| meta.get("latent").is_some())
            });
        match families
            .iter_mut()
            .find(|f| f.model_type == model.arch && f.package == package.name())
        {
            Some(family) => family.models.push(model.id.clone()),
            None => families.push(Family {
                model_type: model.arch.clone(),
                package: package.name().to_string(),
                models: vec![model.id.clone()],
                generative,
            }),
        }
    }
    Families { families }
}

/// The engine a check asks about: `--platform`, else the config's
/// `[engine] type`, else this host's.
pub fn platform_of(explicit: Option<&str>, config: Option<&Path>) -> Result<Platform> {
    if let Some(word) = explicit {
        return crate::import::parse_platform(word);
    }
    let Some(path) = config else {
        return Ok(crate::import::default_host_platform());
    };
    let doc = std::fs::read_to_string(path)
        .map_err(|why| anyhow::anyhow!("cannot read config {}: {why}", path.display()))?;
    Ok(configured_platform(&doc)
        .map_err(|why| anyhow::anyhow!("the config at {}: {why:#}", path.display()))?
        .unwrap_or_else(crate::import::default_host_platform))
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

/// Checks a local checkpoint/adapter directory or packed `.zt` artifact at `source`.
pub fn check(source: &str, platform: Platform) -> Result<Checked> {
    runtime::catalog::require().map_err(|why| anyhow::anyhow!("{why}"))?;
    let path = Path::new(source);
    if path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("zt"))
    {
        return Ok(of_zt_file(source, path, platform));
    }
    if !path.is_dir() {
        bail!("{source}: expected a local checkpoint/adapter directory or `.zt` artifact");
    }
    Ok(of_folder(source, path, platform))
}

pub(crate) fn of_zt_file(source: &str, path: &Path, platform: Platform) -> Checked {
    let checked = blank(source, Kind::Model);
    // One imported for an architecture is served by it, as stored.
    let source = match checkpoint::file::serve::source_of(path) {
        Ok(Some(source)) => source,
        Ok(None) => {
            return unsupported(
                checked,
                "it records no architecture it was imported for; import it again with \
                 `ztensor import --arch <family>.poem`",
            );
        }
        Err(e) => return unsupported(checked, &format!("cannot read `.zt` header: {e}")),
    };
    let arch = runtime::arch::Arch::recorded(&source);
    let entry = match arch.open() {
        Ok(program) => program.identity(),
        Err(why) => {
            return unsupported(
                checked,
                &format!(
                    "it was imported for `--arch {}{}`, which this build serves no program of: {}",
                    arch.file,
                    arch.flags(),
                    why.0
                ),
            );
        }
    };
    match entry_serves(&arch, path, platform) {
        Ok(served) => {
            let quant = quant_of(&served);
            Checked {
                verdict: Verdict::Ready,
                package: Some(entry),
                backend: Some(format!("{platform:?}").to_lowercase()),
                deployment: Some(served.name),
                quant,
                ..checked
            }
        }
        Err(e) => unsupported(checked, &format!("{e:#}")),
    }
}

/// The architecture `arch` serving the artifact at `path` imported to a
/// target of it, every plane it reads held.
fn entry_serves(
    arch: &runtime::arch::Arch,
    path: &Path,
    platform: Platform,
) -> Result<runtime::catalog::Deployment> {
    let served = runtime::catalog::serve_program(arch, path, Some(platform))
        .map_err(|why| anyhow::anyhow!("{}", why.0))?;
    runtime::catalog::clear_program();
    let source = runtime::engine::load::open_source(path)?;
    served
        .contract(&source, platform)
        .map_err(|why| anyhow::anyhow!("{why}"))?;
    Ok(served)
}

/// The precision an entry's deployment is packed at: the last it states.
fn quant_of(served: &runtime::catalog::Deployment) -> Option<String> {
    let last = served.deploy.weights.iter().last()?;
    Some(poem::star::precision_word(*last))
}

fn of_folder(source: &str, dir: &Path, platform: Platform) -> Checked {
    if dir.join("stanza.json").is_file() {
        return stanza(source, dir, platform);
    }
    if dir.join("adapter_config.json").is_file() {
        return peft(source, dir);
    }
    if !dir.join("config.json").is_file() {
        let zts = checkpoint::file::read::discover_zt_files(dir);
        if let [only] = zts.as_slice() {
            return of_zt_file(source, only, platform);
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
    checked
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
    let opened = runtime::engine::load::open_source(dir)
        .and_then(|source| Ok((source, runtime::engine::load::checkpoint_metadata(dir)?)));
    // A model entry reads it as it is stored, or several alike: one is then
    // the import's to name (`--arch`).
    if let Ok((source, metadata)) = &opened {
        use runtime::catalog::Unidentified;
        let ready = Checked {
            verdict: Verdict::Ready,
            backend: Some(format!("{platform:?}").to_lowercase()),
            ..blank(source_name, Kind::Model)
        };
        match runtime::catalog::identify_entry(dir, source, metadata) {
            Ok(served) => {
                return Checked {
                    package: Some(served.origin_name().to_string()),
                    deployment: Some(served.name.clone()),
                    quant: quant_of(&served),
                    ..ready
                };
            }
            Err(several @ Unidentified::Several { .. }) => {
                return Checked {
                    reason: Some(several.naming_each(|entry| crate::import::naming(dir, entry))),
                    ..ready
                };
            }
            Err(Unidentified::None { .. }) => {}
        }
    }
    let matched = opened.map(|(source, metadata)| matched(&source, &metadata, platform));
    let (deployment, verdict) = match matched {
        Ok(Ok(matched)) => matched,
        Ok(Err(Some(deployment))) => {
            return unsupported(
                checked,
                &format!(
                    "only `{deployment}` reads it, and that deployment quantizes activations, \
                     which the {platform:?} engine does not"
                ),
            );
        }
        Ok(Err(None)) => return unsupported(checked, &no_deployment(&config)),
        Err(why) => return unsupported(checked, &format!("{why:#}")),
    };
    let catalog = runtime::catalog::catalog();
    let package = catalog
        .parse(&deployment)
        .map(|d| d.origin_name().to_string());
    let quant = deployment
        .split("-kv-")
        .next()
        .and_then(|weights| weights.rsplit('-').next())
        .map(str::to_string);
    Checked {
        verdict,
        package,
        deployment: Some(deployment),
        backend: Some(format!("{platform:?}").to_lowercase()),
        quant,
        ..checked
    }
}

fn matched(
    source: &ztensor::Source,
    metadata: &checkpoint::file::Metadata,
    platform: runtime::engine::load::Platform,
) -> Result<(String, Verdict), Option<String>> {
    let mut convert = None;
    let mut activations = None;
    for deployment in runtime::catalog::catalog().candidates_of(source, platform) {
        // The deployment reads the checkpoint, and lands on it as an
        // import tiles it.
        let Ok(contract) = deployment.contract(source, platform) else {
            continue;
        };
        let target = checkpoint::plan::StorageTarget {
            tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
            ..checkpoint::plan::StorageTarget::default()
        };
        if checkpoint::plan::compile(metadata, &contract, target).is_err() {
            continue;
        }
        let name = deployment.name.clone();
        if platform == runtime::engine::load::Platform::Metal
            && deployment.deploy.weights.iter().any(|w| w.act.is_some())
        {
            activations.get_or_insert(name);
            continue;
        }
        if runtime::catalog::requantizes(&contract).is_none() {
            return Ok((name, Verdict::Ready));
        }
        convert.get_or_insert(name);
    }
    convert
        .map(|name| (name, Verdict::Convert))
        .ok_or(activations)
}

fn no_deployment(config: &serde_json::Value) -> String {
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let plain = |word: &str| word.replace('_', "");
    let known = runtime::catalog::catalog().models().any(|(_, model)| {
        !model.arch.is_empty()
            && (plain(&model.arch) == plain(model_type)
                || model_type.starts_with(&format!("{}_", model.arch)))
    });
    if !known {
        return format!("no package in this build holds a `{model_type}` architecture");
    }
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
    let catalog = runtime::catalog::catalog();
    let Some(base) = catalog
        .deployments()
        .find(|deployment| deployment.model.id == stated.model)
    else {
        return unsupported(
            checked,
            &format!("this build ships no `{}` for it to ride on", stated.model),
        );
    };
    let trace = match base.try_trace(platform) {
        Ok(trace) => trace,
        Err(why) => return unsupported(checked, &why.to_string()),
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
