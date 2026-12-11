//! Local checkpoint or adapter compatibility and memory-fit checking (`pie model families`, `pie model check <dir>`).

use std::path::Path;

use anyhow::{Result, bail};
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
    /// An import takes it as stored.
    Ready,
    /// An import takes it only by quantizing it again, for the deployment named.
    Convert,
    /// Nothing here loads it; `reason` says why.
    Unsupported,
}

/// How a model's need compares with this Mac.
#[allow(clippy::enum_variant_names)]
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum Fits {
    /// It needs at most half of this Mac's memory.
    Fits,
    /// It is within what Pie may take, but needs more than half of this Mac's memory.
    Most,
    /// It needs more than Pie may take here, so a boot refuses it.
    TooLarge,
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
    /// The deployment an import builds.
    pub deployment: Option<String>,
    /// The deployment's weight dtype, as its name spells it.
    pub quant: Option<String>,
    /// What a boot of it at `--context` needs of this Mac.
    pub need_bytes: Option<u64>,
    /// How that need compares with this Mac.
    pub fits: Option<Fits>,
    /// The model an adapter rides on.
    pub base: Option<String>,
    /// An adapter's facts.
    pub adapter: Option<Adapter>,
}

/// Checks local folder paths concurrently (`AT_ONCE` worker threads) and invokes `on_each`
/// with `(source, Result<Checked>)` as each finishes.
pub fn check_many<S, F>(lines: &[S], context: u32, on_each: F)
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
                    on_each(source, check(source, context));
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
            .any(|deployment| deployment.try_generative().ok().flatten().is_some());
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

/// Checks a local checkpoint or adapter directory at `source`.
pub fn check(source: &str, context: u32) -> Result<Checked> {
    let path = Path::new(source);
    if !path.is_dir() {
        bail!("{source}: expected a local checkpoint or adapter directory");
    }
    Ok(of_folder(source, path, context))
}

fn of_folder(source: &str, dir: &Path, context: u32) -> Checked {
    if dir.join("stanza.json").is_file() {
        return stanza(source, dir);
    }
    if dir.join("adapter_config.json").is_file() {
        return peft(source, dir);
    }
    model(source, dir, context)
}

fn blank(source: &str, kind: Kind) -> Checked {
    Checked {
        source: source.to_string(),
        kind,
        verdict: Verdict::Unsupported,
        reason: None,
        package: None,
        deployment: None,
        quant: None,
        need_bytes: None,
        fits: None,
        base: None,
        adapter: None,
    }
}

fn unsupported(mut checked: Checked, reason: &str) -> Checked {
    checked.verdict = Verdict::Unsupported;
    checked.reason = Some(reason.to_string());
    checked.deployment = None;
    checked.need_bytes = None;
    checked.fits = None;
    checked
}

fn model(source: &str, dir: &Path, context: u32) -> Checked {
    let checked = blank(source, Kind::Model);
    let config: serde_json::Value = match std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    {
        Some(config) => config,
        None => return unsupported(checked, "it states no `config.json`"),
    };
    let Some(platform) = tune::this_box() else {
        return unsupported(checked, "this pie binary carries no engine");
    };
    let matched = runtime::engine::load::open_source(dir).and_then(|source| {
        let metadata = runtime::engine::load::checkpoint_metadata(dir)?;
        Ok(matched(&source, &metadata, platform))
    });
    let (deployment, verdict) = match matched {
        Ok(Ok(matched)) => matched,
        Ok(Err(Some(deployment))) => {
            return unsupported(
                checked,
                &format!(
                    "only `{deployment}` reads it, and that deployment quantizes activations, \
                     which Pie's Metal engine does not"
                ),
            );
        }
        Ok(Err(None)) => return unsupported(checked, &no_deployment(&config)),
        Err(why) => return unsupported(checked, &format!("{why:#}")),
    };
    let catalog = runtime::catalog::catalog();
    let package = catalog
        .parse(&deployment)
        .map(|d| d.package.name().to_string());
    let quant = deployment
        .split("-kv-")
        .next()
        .and_then(|weights| weights.rsplit('-').next())
        .map(str::to_string);
    let mut checked = Checked {
        verdict,
        package,
        quant,
        ..checked
    };
    match need(&deployment, context) {
        Ok(Some((bytes, fits))) => {
            checked.need_bytes = Some(bytes);
            checked.fits = Some(fits);
        }
        Ok(None) => {}
        Err(why) => {
            return unsupported(
                checked,
                &format!("this Mac cannot plan `{deployment}`: {why:#}"),
            );
        }
    }
    checked.deployment = Some(deployment);
    checked
}

fn matched(
    source: &ztensor::Source,
    metadata: &checkpoint::file::Metadata,
    platform: runtime::engine::load::Platform,
) -> Result<(String, Verdict), Option<String>> {
    let mut convert = None;
    let mut activations = None;
    for deployment in runtime::catalog::catalog().candidates_of(source, platform) {
        let Ok((name, contract)) = runtime::engine::load::conversion_contract_named(
            source,
            metadata,
            platform,
            &deployment.name,
        ) else {
            continue;
        };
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

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn need(deployment: &str, context: u32) -> Result<Option<(u64, Fits)>> {
    let (need, memory) = tune::metal_need(deployment, context)?;
    let bytes = need.bytes();
    let fits = if bytes > need.ceiling {
        Fits::TooLarge
    } else if bytes > memory / 2 {
        Fits::Most
    } else {
        Fits::Fits
    };
    Ok(Some((bytes, fits)))
}

#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
fn need(_deployment: &str, _context: u32) -> Result<Option<(u64, Fits)>> {
    Ok(None)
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

fn stanza(source: &str, dir: &Path) -> Checked {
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
    let trace = match base.try_trace(runtime::engine::load::Platform::Metal) {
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
