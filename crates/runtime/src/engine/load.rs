use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use checkpoint::contract::ModelContract;
use checkpoint::file::Metadata;
use checkpoint::file::read::parse_metadata;
use checkpoint::file::serve::stamp_of;
use checkpoint::file::zt;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};

pub use poem_ir::{Platform, Trace};

use crate::catalog::{Deployment, catalog};

pub fn deployment(name: &str) -> Result<Deployment> {
    if let Some(served) = crate::catalog::served_program().filter(|d| d.name == name) {
        return Ok(served);
    }
    catalog()
        .parse(name)
        .ok_or_else(|| anyhow!("{}", no_such_deployment(name)))
}

/// The trace each rank of the deployment `name` runs.
pub fn trace(name: &str, platform: Platform) -> Result<Trace> {
    deployment(name)?
        .try_trace(platform)
        .map_err(|why| anyhow!("`{name}` does not serve on {platform:?}: {why}"))
}

fn no_such_deployment(name: &str) -> String {
    format!(
        "{name:?} names no deployment of a model this build ships; it lists:\n  {}",
        catalog()
            .deployments()
            .map(|deployment| deployment.name.as_str())
            .collect::<Vec<_>>()
            .join("\n  ")
    )
}

/// What a deployment config changes about the deployment its checkpoint
/// states: a checkpoint fixes the model, the precision its weights are stored
/// at and the parts and drafter it carries; a config may leave parts off,
/// serve without the drafter, store the kv at another dtype, and split across
/// ranks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Overrides {
    /// The precision the config expects; a checkpoint stored at another is
    /// refused rather than re-quantized.
    pub precision: Option<Vec<poem::Precision>>,
    pub kv: Option<poem_ir::Dtype>,
    pub off: Vec<String>,
    /// `Some(None)` serves without the checkpoint's drafter.
    pub drafter: Option<Option<String>>,
    pub tp: Option<u32>,
    /// The expert-parallel ranks the deployment spreads its routed experts
    /// over, each running its own tokens.
    pub ep: Option<u32>,
    /// Which of those ranks loads: its slots of each routed bank, its own
    /// disk tier.
    pub rank: Option<u32>,
    /// Slots each expert rank holds past its share of a layer's experts,
    /// for replicas of the busiest.
    pub expert_replicas: Option<u32>,
    /// A YaRN factor to stretch the model's native context by, where its
    /// package turns one; unstated, the factor the checkpoint's config.json
    /// states, where its package does not already scale its rotation.
    pub yarn: Option<u32>,
    /// The native context `yarn` stretches, where the config states it; else
    /// the length the checkpoint's config.json declares.
    pub yarn_original: Option<u32>,
}

/// The YaRN factor the config.json `config` states (`rope_scaling` or
/// `rope_parameters`, whole), if it states one that stretches.
#[must_use]
pub fn yarn_of(config: &[u8]) -> Option<u32> {
    let config: serde_json::Value = serde_json::from_slice(config).ok()?;
    let text = config
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(&config);
    let rope = ["rope_scaling", "rope_parameters"]
        .iter()
        .find_map(|key| text.get(*key).or_else(|| config.get(*key)))?;
    let kind = rope
        .get("rope_type")
        .or_else(|| rope.get("type"))
        .and_then(serde_json::Value::as_str)?;
    let factor = rope.get("factor").and_then(serde_json::Value::as_f64)?;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a whole factor past one, checked below"
    )]
    (kind == "yarn" && factor > 1.0 && factor.fract() == 0.0 && factor < 1024.0)
        .then_some(factor as u32)
}

/// Whether some rotation of `trace` is scaled already: at stated
/// frequencies, or by a package's own YaRN.
fn scales_its_rotation(trace: &Trace) -> bool {
    use poem_ir::{Elemwise, Operation, Turn};
    trace.nodes.iter().any(|node| {
        matches!(
            &node.op,
            Operation::Elemwise(
                Elemwise::Rope { freqs: Some(_), .. }
                    | Elemwise::Rope {
                        turn: Turn::Yarn { .. } | Turn::Last { yarn: Some(_), .. },
                        ..
                    }
            )
        )
    })
}

/// The config.json an artifact carries, if any.
fn carried_config(artifact: &Path) -> Option<Vec<u8>> {
    let metadata = parse_metadata(artifact).ok()?;
    checkpoint::file::read::read_meta(&metadata, checkpoint::file::meta::CONFIG_OBJECT)
        .ok()
        .flatten()
}

/// Expected trunk layer count (`num_hidden_layers` from `config.json` / carried
/// `.zt` metadata, or `deploy.layers` / `model.layers` from the shipped catalog)
/// for validating PP block recovery before cutting stages.
#[must_use]
pub fn expected_layers(checkpoint: &Path, deployment_name: &str) -> Option<u32> {
    let config_bytes = if checkpoint.is_dir() {
        std::fs::read(checkpoint.join("config.json")).ok()
    } else {
        carried_config(checkpoint)
    };
    if let Some(bytes) = config_bytes
        && let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(n) = doc
            .get("num_hidden_layers")
            .or_else(|| {
                doc.get("text_config")
                    .and_then(|t| t.get("num_hidden_layers"))
            })
            .and_then(serde_json::Value::as_u64)
        && let Ok(n) = u32::try_from(n)
        && n > 0
    {
        return Some(n);
    }
    deployment(deployment_name)
        .ok()
        .map(|d| d.deploy.layers.unwrap_or(d.model.layers))
        .filter(|&n| n > 0)
}

/// The deployment `base` becomes under `overrides`, checked on `platform`.
pub fn compose(base: &str, overrides: &Overrides, platform: Platform) -> Result<String> {
    let base = deployment(base)?;
    let deploy = composed(&base.name, base.deploy.clone(), overrides)?;
    let composed = base.with(deploy);
    composed
        .check(platform)
        .map_err(|why| anyhow!("`{}` does not serve on {platform:?}: {why}", composed.name))?;
    Ok(composed.name)
}

/// The deployment `deploy`, which `base` names, becomes under `overrides`.
fn composed(
    base: &str,
    mut deploy: poem::star::Deploy,
    overrides: &Overrides,
) -> Result<poem::star::Deploy> {
    if let Some(precision) = &overrides.precision
        && *precision != deploy.weights
    {
        return Err(anyhow!(
            "`{base}` stores its weights at {:?} and the config asks for {precision:?}; import \
             the checkpoint at that precision to serve it",
            deploy.weights
        ));
    }
    if let Some(kv) = overrides.kv {
        deploy.kv = kv;
    }
    for part in &overrides.off {
        if !deploy.parts.iter().any(|have| have == part) {
            return Err(anyhow!(
                "the config leaves {part} off and `{base}` carries none"
            ));
        }
        deploy.parts.retain(|have| have != part);
    }
    match &overrides.drafter {
        None => {}
        Some(None) => deploy.drafter = None,
        Some(Some(drafter)) if deploy.drafter.as_deref() == Some(drafter.as_str()) => {}
        Some(Some(drafter)) => {
            return Err(anyhow!(
                "the config drafts with {drafter} and `{base}` carries {}; import the \
                 checkpoint with that drafter to serve it",
                deploy.drafter.as_deref().unwrap_or("no drafter")
            ));
        }
    }
    if let Some(tp) = overrides.tp {
        deploy.tp = tp;
    }
    if let Some(ep) = overrides.ep {
        deploy.ep = ep;
    }
    if let Some(factor) = overrides.yarn {
        deploy.yarn = Some(factor);
    }
    Ok(deploy)
}

/// The package the artifact's stamp names, from the catalog: what serves it.
pub fn carried(path: &Path) -> Result<Arc<poem::star::Package>> {
    let stamp = stamp_of(path)?.ok_or_else(|| anyhow!("{path:?} carries no serving stamp"))?;
    if stamp.package.is_empty() {
        return Err(anyhow!(
            "{path:?} names no model package; import the checkpoint again with this build"
        ));
    }
    if let Some(stem) = stamp.package.strip_suffix(".poem") {
        return Err(anyhow!(
            "{path:?} was imported to a target of the model entry `{}`: serve it by that \
             entry, as stored (`[model] spec = \"{stem}\"`)",
            stamp.package
        ));
    }
    let package = crate::catalog::package(&stamp.package).ok_or_else(|| {
        anyhow!(
            "{path:?} was imported with the package `{}`, which pie's models do not \
             hold{}{}",
            stamp.package,
            match crate::catalog::overlay_path() {
                Some(models) => format!(" (it reads {models:?} over what pie ships)"),
                None => match crate::catalog::require() {
                    Ok(()) => String::new(),
                    Err(why) => format!(" ({why})"),
                },
            },
            match crate::catalog::entry_replacing(&stamp.deployment) {
                Some(entry) => format!(
                    ": `{}` is served by the model entry `{entry}` now; import the checkpoint \
                     again with `--spec {entry} --weights <PRECISION>`",
                    stamp.deployment
                ),
                None => String::new(),
            }
        )
    })?;
    Ok(package)
}

/// What `artifact` serves under `overrides`: name, rank count and trace, all
/// from the package its stamp names.
pub fn packaged(
    artifact: &Path,
    overrides: &Overrides,
    platform: Platform,
) -> Result<(String, u32, Trace)> {
    packaged_inner(artifact, overrides, platform, true)
}

fn packaged_inner(
    artifact: &Path,
    overrides: &Overrides,
    platform: Platform,
    lower: bool,
) -> Result<(String, u32, Trace)> {
    let package = carried(artifact)?;
    let stamp =
        stamp_of(artifact)?.ok_or_else(|| anyhow!("{artifact:?} carries no serving stamp"))?;
    if package.digest() != stamp.package_digest {
        tracing::warn!(
            ?artifact,
            package = stamp.package,
            "the package differs from the one the artifact was imported with; it serves if its \
             layout is the same, and `ztensor import` writes the artifact again if not"
        );
    }
    let (model, base) = package.manifest().parse(&stamp.deployment).ok_or_else(|| {
        anyhow!(
            "{artifact:?} was imported as `{}`, which its package `{}` names no deployment of",
            stamp.deployment,
            package.name()
        )
    })?;
    let deploy = composed(&stamp.deployment, base, overrides)?;
    model.admits(&deploy)?;
    let name = model.name(&deploy);
    let trace = package
        .trace(&model.id, &deploy, &name, platform)
        .map_err(|why| anyhow!("`{name}` does not serve on {platform:?}: {why:#}"))?;
    if !lower {
        return Ok((name, deploy.tp, trace));
    }
    let replicas = overrides.expert_replicas.unwrap_or(0);
    let trace = poem_compiler::catalog::lowered_with(trace, &deploy, replicas).map_err(|why| {
        anyhow!(
            "`{name}` does not split across {} tensor and {} expert ranks: {why}",
            deploy.tp,
            deploy.ep
        )
    })?;
    Ok((name, deploy.tp, trace))
}

/// How the deployment `name` of `artifact` is served, by name through the
/// catalog or else through the artifact's package: what a config picks by.
#[must_use]
pub fn deploy_of(artifact: &Path, name: &str) -> Option<poem::star::Deploy> {
    if let Ok(deployment) = deployment(name) {
        return Some(deployment.deploy);
    }
    let package = carried(artifact).ok()?;
    let (_, deploy) = package.manifest().parse(name)?;
    Some(deploy)
}

pub fn open_source(checkpoint: &Path) -> Result<ztensor::Source> {
    checkpoint::file::snapshot::open(checkpoint)
        .with_context(|| format!("open the checkpoint {checkpoint:?}"))
}

pub fn identify(checkpoint: &Path, platform: Platform) -> Result<String> {
    if stamp_of(checkpoint)?.is_some() {
        return verify_artifact(checkpoint, platform);
    }
    let source = open_source(checkpoint)?;
    let metadata = checkpoint_metadata(checkpoint)?;
    let cat = catalog();
    first_fit(&metadata, platform, cat.fits(&source, platform)).map_err(|misses| {
        anyhow!(
            "{checkpoint:?} matches no deployment this build ships:\n  {}",
            misses.join("\n  ")
        )
    })
}

/// The first of `fits` (each deployment, in catalog order, and how it reads
/// the checkpoint `metadata` describes) that lands on this platform and
/// leaves the fewest of its tensors unread; else why each does not.
fn first_fit(
    metadata: &Metadata,
    platform: Platform,
    fits: impl Iterator<
        Item = (
            Deployment,
            std::result::Result<ModelContract, poem::import::Error>,
        ),
    >,
) -> std::result::Result<String, Vec<String>> {
    let target = checkpoint::plan::StorageTarget::for_backend(backend_of(platform), 0, 1);
    let mut misses: Vec<String> = Vec::new();
    let mut best: Option<(usize, String)> = None;
    for (deployment, read) in fits {
        // Metal multiplies activations as they are: a deployment that quantizes them is CUDA's.
        if platform == Platform::Metal && deployment.deploy.weights.iter().any(|w| w.act.is_some())
        {
            misses.push(format!(
                "{}: quantizes its activations, which Metal does not",
                deployment.name
            ));
            continue;
        }
        let contract = match read {
            Ok(contract) => contract,
            Err(why) => {
                misses.push(format!("{}: {why}", deployment.name));
                continue;
            }
        };
        match checkpoint::plan::compile(metadata, &contract, target.clone()) {
            Ok(_) => {
                let left = unread(metadata, &contract);
                if left == 0 {
                    return Ok(deployment.name.clone());
                }
                if best.as_ref().is_none_or(|(fewest, _)| left < *fewest) {
                    best = Some((left, deployment.name.clone()));
                }
            }
            Err(why) => misses.push(format!("{}: {why}", deployment.name)),
        }
    }
    best.map(|(_, name)| name).ok_or(misses)
}

/// How many of the tensors `metadata` lists no plane of `contract` reads.
///
/// A deployment that fits a checkpoint while leaving some of its tensors
/// unread is a weaker reading of it than one that reads them: a 12-layer
/// encoder fits a 6-layer deployment of the same width (it reads layers
/// 0..6 and drops the rest), and nothing but the count of what is left over
/// tells the two apart when no configuration states the depth. Leftovers are
/// not refused outright: releases carry tensors no deployment reads (a BERT
/// pooler, a `position_ids` buffer, a vision tower a text deployment skips).
fn unread(metadata: &Metadata, contract: &ModelContract) -> usize {
    let read: std::collections::HashSet<&str> = contract
        .tensors
        .iter()
        .flat_map(|tensor| tensor.expr.sources())
        .collect();
    metadata
        .weights()
        .filter(|tensor| !read.contains(tensor.name.as_str()))
        .count()
}

pub fn verify_artifact(artifact: &Path, platform: Platform) -> Result<String> {
    let (name, tp, trace) = packaged(artifact, &Overrides::default(), platform)?;
    let source = open_source(artifact)?;
    let metadata = checkpoint_metadata(artifact)?;
    let contract =
        poem::import::own_contract(&source, &trace.params, tp, platform).map_err(|why| {
            if let poem::import::Error::Missing(ref missing) = why {
                let stale_digest = checkpoint::file::serve::stamp_of(artifact)
                    .ok()
                    .flatten()
                    .and_then(|stamp| {
                        let pkg = crate::catalog::package(&stamp.package)?;
                        Some(
                            !stamp.package_digest.is_empty()
                                && stamp.package_digest != pkg.digest(),
                        )
                    })
                    .unwrap_or(false);
                if stale_digest || poem::import::is_older_layout_plane(&source, missing) {
                    return anyhow!(
                        "this package was imported with an older layout; re-import with \
                         `ztensor import --force -d {name}` ({artifact:?} misses `{missing}`)"
                    );
                }
            }
            anyhow!("{artifact:?} does not hold every plane of `{name}`: {why}")
        })?;
    let target = checkpoint::plan::StorageTarget::for_backend(backend_of(platform), 0, 1);
    checkpoint::plan::compile(&metadata, &contract, target)
        .map_err(|why| anyhow!("{artifact:?} does not land as `{name}`: {why}"))?;
    Ok(name)
}

fn backend_of(platform: Platform) -> checkpoint::types::BackendKind {
    match platform {
        Platform::Metal => checkpoint::types::BackendKind::Metal,
        Platform::Vulkan => checkpoint::types::BackendKind::Vulkan,
        Platform::Wgpu => checkpoint::types::BackendKind::Wgpu,
        Platform::Xla => checkpoint::types::BackendKind::Xla,
        Platform::Cerebras => checkpoint::types::BackendKind::Cerebras,
        Platform::Cuda => checkpoint::types::BackendKind::Cuda,
    }
}

#[must_use]
pub fn conversion_contract(
    source: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
) -> Option<(String, ModelContract)> {
    let target = convert_target();
    let cat = catalog();
    // A deployment that lands the checkpoint's own codes is preferred; one
    // that re-quantizes some plane of it, or widens its codes to a float
    // plane, is taken only when none does (a quantized release at a grouping
    // no deployment ships as stored), the one re-coding the fewest first.
    // Among those alike, the one leaving the fewest of the checkpoint's
    // tensors unread (`unread`) wins, the catalog's order breaking ties: a
    // deployment that reads a prefix of the layers is not taken over one
    // that reads them all.
    let mut best: Option<((usize, usize), String, ModelContract)> = None;
    for deployment in cat.candidates_of(source, platform) {
        let contract = match deployment.contract(source, platform) {
            Ok(contract) => contract,
            Err(why) => {
                tracing::debug!(
                    deployment = %deployment.name,
                    "identify: does not read this source: {why}"
                );
                continue;
            }
        };
        let requantized = requantized_planes(&contract) + widened_planes(source, &contract);
        if best
            .as_ref()
            .is_some_and(|((fewest, _), _, _)| *fewest < requantized)
        {
            continue;
        }
        if requantized > 0 {
            tracing::debug!(
                deployment = %deployment.name,
                "identify: reads it only by re-coding {requantized} quantized plane(s); kept as a fallback"
            );
        }
        match checkpoint::plan::compile(metadata, &contract, target.clone()) {
            Ok(_) => {
                let key = (requantized, unread(metadata, &contract));
                if key == (0, 0) {
                    return Some((deployment.name, contract));
                }
                if best.as_ref().is_none_or(|(fewest, _, _)| key < *fewest) {
                    if key.1 > 0 {
                        tracing::debug!(
                            deployment = %deployment.name,
                            "identify: leaves {} of the checkpoint's tensors unread; kept \
                             unless another reads more of them",
                            key.1
                        );
                    }
                    best = Some((key, deployment.name, contract));
                }
            }
            Err(why) => {
                tracing::debug!(
                    deployment = %deployment.name,
                    "identify: reads it but does not compile: {why}"
                );
            }
        }
    }
    best.map(|(_, name, contract)| (name, contract))
}

/// How many of `contract`'s float planes decode MLX affine codes the
/// checkpoint stores: a bf16 deployment reads a 4-bit release only by
/// widening it, where a 4-bit one lands its codes.
fn widened_planes(source: &ztensor::Source, contract: &ModelContract) -> usize {
    use checkpoint::types::Encoding;
    use std::collections::{HashMap, HashSet};
    let by_name: HashMap<&str, &checkpoint::contract::TensorContract> = contract
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let codes = |name: &str| {
        name.strip_suffix(".weight").is_some_and(|stem| {
            source.get(&format!("{stem}.scales")).is_some()
                && source.get(&format!("{stem}.biases")).is_some()
        })
    };
    // Whether `t` reads MLX codes, directly or through the planes it reads.
    let reads_codes = |t: &checkpoint::contract::TensorContract| {
        let mut seen = HashSet::new();
        let mut stack = vec![t];
        while let Some(t) = stack.pop() {
            if !seen.insert(t.name.as_str()) {
                continue;
            }
            if t.expr.sources().iter().any(|name| codes(name)) {
                return true;
            }
            stack.extend(
                t.expr
                    .outputs()
                    .iter()
                    .filter_map(|name| by_name.get(name).copied()),
            );
        }
        false
    };
    contract
        .tensors
        .iter()
        .filter(|t| matches!(t.visibility, checkpoint::contract::Visibility::Public))
        .filter(|t| matches!(t.encoding, Encoding::Raw(_)))
        .filter(|t| reads_codes(t))
        .count()
}

/// How many of `contract`'s published planes are quantized from codes the
/// checkpoint stores quantized otherwise: the fallback re-quantizing the
/// fewest stays closest to the release.
fn requantized_planes(contract: &ModelContract) -> usize {
    use checkpoint::types::Encoding;
    contract
        .tensors
        .iter()
        .filter(|stored| {
            stored.name.strip_suffix(".stored").is_some_and(|name| {
                matches!(stored.encoding, Encoding::Quant(_))
                    && contract
                        .tensors
                        .iter()
                        .any(|t| t.name == name && matches!(t.encoding, Encoding::Quant(_)))
            })
        })
        .count()
        + usize::from(
            poem_compiler::catalog::requantizes(contract).is_some()
                && !contract.tensors.iter().any(|t| t.name.ends_with(".stored")),
        )
}

fn convert_target() -> checkpoint::plan::StorageTarget {
    checkpoint::plan::StorageTarget {
        tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
        ..checkpoint::plan::StorageTarget::default()
    }
}

pub fn conversion_contract_named(
    source: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
    name: &str,
) -> Result<(String, ModelContract)> {
    let deployment = deployment(name)?;
    let contract = deployment
        .contract(source, platform)
        .map_err(|why| anyhow!("`{}` does not read this checkpoint: {why}", deployment.name))?;
    checkpoint::plan::compile(metadata, &contract, convert_target()).map_err(|why| {
        anyhow!(
            "`{}` reads this checkpoint but does not land on it: {why}",
            deployment.name
        )
    })?;
    Ok((deployment.name, contract))
}

pub fn checkpoint_metadata(checkpoint: &Path) -> Result<Metadata> {
    if checkpoint.is_dir() {
        parse_metadata(checkpoint).map_err(|error| anyhow!("reading {checkpoint:?}: {error}"))
    } else {
        zt::parse(checkpoint).map_err(|error| anyhow!("reading {checkpoint:?}: {error}"))
    }
}

/// The contract `trace`'s params land from `checkpoint` by, as this build's
/// catalog reads it (`Catalog::contract_for`).
pub fn contract_for(
    trace: &Trace,
    checkpoint: &Path,
) -> std::result::Result<ModelContract, String> {
    // an artifact whose package the catalog lacks: refused here, naming the
    // models directory the catalog reads; one it holds is read by that
    // package alone, no other loaded
    // The program served reads the checkpoint it was made over.
    if let Some(served) = crate::catalog::served_program().filter(|d| d.name == trace.name) {
        let source = checkpoint::file::snapshot::open(checkpoint)
            .map_err(|e| format!("open the checkpoint {checkpoint:?}: {e}"))?;
        return served.contract(&source, trace.platform).map_err(|error| {
            format!(
                "the import contract for {:?} does not fit {checkpoint:?}: {error}",
                trace.name
            )
        });
    }
    if let Ok(Some(stamp)) = stamp_of(checkpoint) {
        let package = carried(checkpoint).map_err(|error| format!("{error:#}"))?;
        let source = checkpoint::file::snapshot::open(checkpoint)
            .map_err(|e| format!("open the checkpoint {checkpoint:?}: {e}"))?;
        return poem_compiler::catalog::stamped_contract(
            &package, &stamp, &source, trace, checkpoint,
        );
    }
    catalog().contract_for(trace, checkpoint)
}

/// The load of the deployment `checkpoint` states, under the config's
/// `overrides`.
pub fn request(
    overrides: &Overrides,
    checkpoint: &Path,
    platform: Platform,
    budgets: Budgets,
    residency: Residency,
    ordinal: i32,
    frames_in_flight: u8,
) -> Result<LoadRequest> {
    request_inner(
        overrides,
        checkpoint,
        platform,
        budgets,
        residency,
        ordinal,
        frames_in_flight,
        true,
    )
}

/// Like [`request`], but returns the canonical pre-TP/pre-tile [`Trace`]
/// (preserving `Split::Inferred`) for distributed PP / heterogeneous-TP
/// projection via `poem_compiler::project::project_all_stages`.
#[allow(clippy::too_many_arguments)]
pub fn request_unlowered(
    overrides: &Overrides,
    checkpoint: &Path,
    platform: Platform,
    budgets: Budgets,
    residency: Residency,
    ordinal: i32,
    frames_in_flight: u8,
) -> Result<LoadRequest> {
    request_inner(
        overrides,
        checkpoint,
        platform,
        budgets,
        residency,
        ordinal,
        frames_in_flight,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn request_inner(
    overrides: &Overrides,
    checkpoint: &Path,
    platform: Platform,
    budgets: Budgets,
    residency: Residency,
    ordinal: i32,
    frames_in_flight: u8,
    lower: bool,
) -> Result<LoadRequest> {
    let trace = if let Some(served) = crate::catalog::served_program() {
        // A program serves its checkpoint as stored, on one rank: of a
        // config, its kv alone.
        let deploy = composed(&served.name, served.deploy.clone(), overrides)?;
        if deploy.tp != 1 || deploy.ep != 1 {
            return Err(anyhow!(
                "`{}` serves a checkpoint on one rank; {} tensor and {} expert ranks band \
                 their shares out of an artifact",
                served.name,
                deploy.tp,
                deploy.ep
            ));
        }
        let served = served.with(deploy);
        crate::catalog::serve(served.clone());
        tracing::info!(
            deployment = served.name,
            entry = served.origin_name(),
            ?checkpoint,
            "serving its program"
        );
        if lower {
            served.try_trace(platform)
        } else {
            served.recorded(platform)
        }
        .map_err(|why| anyhow!("`{}` does not serve on {platform:?}: {why}", served.name))?
    } else if stamp_of(checkpoint)?.is_some() {
        let (mut name, _, mut trace) = packaged_inner(checkpoint, overrides, platform, lower)?;
        // A YaRN the checkpoint's config.json states and its package does
        // not turn on its own is served as the deployment's stretch, where
        // the package takes one; never twice.
        if overrides.yarn.is_none()
            && let Some(factor) = carried_config(checkpoint).as_deref().and_then(yarn_of)
            && !scales_its_rotation(&trace)
        {
            let stretched = Overrides {
                yarn: Some(factor),
                ..overrides.clone()
            };
            match packaged_inner(checkpoint, &stretched, platform, lower) {
                Ok((n, _, t)) => {
                    tracing::info!(
                        deployment = n,
                        factor,
                        "the checkpoint's config.json stretches its context by YaRN"
                    );
                    (name, trace) = (n, t);
                }
                Err(why) => tracing::warn!(
                    deployment = name,
                    factor,
                    "the checkpoint's config.json states a YaRN this package does not turn \
                     ({why:#}); serving its native rotation"
                ),
            }
        }
        tracing::info!(deployment = name, ?checkpoint, "serving its package");
        trace
    } else {
        let base = identify(checkpoint, platform)?;
        let name = compose(&base, overrides, platform)?;
        tracing::info!(deployment = name, identified = base, ?checkpoint, "serving");
        if lower {
            self::trace(&name, platform)?
        } else {
            let dep = deployment(&name)?;
            dep.recorded(platform)
                .map_err(|why| anyhow!("`{name}` does not serve on {platform:?}: {why}"))?
        }
    };
    Ok(LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(checkpoint.to_path_buf()),
        budgets,
        residency,
        ordinal,
        frames_in_flight,
        // The step builder's rules: the engine computes the set of step
        // compositions it will be sent from them before its arm walk.
        steps: ::engine::StepRules::runtime(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_checkpoint_no_row_reads(path: &Path) {
        let mut writer = ztensor::Writer::create(path).expect("create the checkpoint");
        writer
            .add(
                "a.tensor.no.model.in.this.catalog.reads",
                vec![1u64],
                ztensor::Leaf::U8,
                &[0u8],
            )
            .expect("write the stranger");
        writer.finish().expect("finish the checkpoint");
    }

    /// A sparse safetensors snapshot of a Hugging Face BertModel 384 wide
    /// and `layers` deep (all-MiniLM-L6-v2's and bge-small-en-v1.5's
    /// geometry), its pooler included and no config.json beside it: only
    /// the header is written, the data a hole.
    fn a_bert_snapshot(dir: &Path, layers: usize) {
        let (hidden, inter) = (384u64, 1536u64);
        let mut tensors: Vec<(String, Vec<u64>)> = vec![
            (
                "embeddings.word_embeddings.weight".into(),
                vec![30522, hidden],
            ),
            (
                "embeddings.position_embeddings.weight".into(),
                vec![512, hidden],
            ),
            (
                "embeddings.token_type_embeddings.weight".into(),
                vec![2, hidden],
            ),
            ("embeddings.LayerNorm.weight".into(), vec![hidden]),
            ("embeddings.LayerNorm.bias".into(), vec![hidden]),
            ("pooler.dense.weight".into(), vec![hidden, hidden]),
            ("pooler.dense.bias".into(), vec![hidden]),
        ];
        for l in 0..layers {
            let n = |leaf: &str| format!("encoder.layer.{l}.{leaf}");
            for proj in [
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            ] {
                tensors.push((n(&format!("{proj}.weight")), vec![hidden, hidden]));
                tensors.push((n(&format!("{proj}.bias")), vec![hidden]));
            }
            tensors.extend([
                (n("intermediate.dense.weight"), vec![inter, hidden]),
                (n("intermediate.dense.bias"), vec![inter]),
                (n("output.dense.weight"), vec![hidden, inter]),
                (n("output.dense.bias"), vec![hidden]),
            ]);
            for norm in ["attention.output.LayerNorm", "output.LayerNorm"] {
                tensors.push((n(&format!("{norm}.weight")), vec![hidden]));
                tensors.push((n(&format!("{norm}.bias")), vec![hidden]));
            }
        }
        let mut header = String::from("{");
        let mut offset = 0u64;
        for (index, (name, shape)) in tensors.iter().enumerate() {
            let bytes = shape.iter().product::<u64>() * 4;
            if index > 0 {
                header.push(',');
            }
            let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                dims.join(","),
                offset + bytes
            ));
            offset += bytes;
        }
        header.push('}');
        std::fs::create_dir_all(dir).expect("create the snapshot directory");
        let path = dir.join("model.safetensors");
        let mut head = (header.len() as u64).to_le_bytes().to_vec();
        head.extend_from_slice(header.as_bytes());
        std::fs::write(&path, &head).expect("write the header");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(head.len() as u64 + offset))
            .expect("leave the data a hole");
    }

    #[test]
    fn a_deeper_checkpoint_is_not_read_as_a_shallower_entry_of_its_width() {
        for (layers, expected) in [(12, "bge_small_en_v1p5"), (6, "all_minilm_l6_v2")] {
            let dir = tempfile::tempdir().expect("a scratch directory");
            a_bert_snapshot(dir.path(), layers);
            let source = open_source(dir.path()).expect("open the snapshot");
            let metadata = checkpoint_metadata(dir.path()).expect("read the snapshot");

            let served =
                crate::catalog::identify_entry(dir.path(), &source, &metadata, Platform::Cuda)
                    .unwrap_or_else(|why| {
                        panic!("{layers} layers are read by no one entry: {why}")
                    });
            assert_eq!(served.model.id, expected, "{layers} layers");
            let contract = served
                .contract(&source, Platform::Cuda)
                .expect("the entry reads the snapshot");
            assert_eq!(
                unread(&metadata, &contract),
                2,
                "`{expected}` leaves only the pooler unread"
            );
        }
    }

    #[test]
    fn load_every_case() {
        an_unknown_row_name_is_refused_with_the_catalog();
        a_row_that_does_not_read_the_checkpoint_refuses_by_name();
        the_unnamed_door_still_answers_nothing_for_a_checkpoint_no_row_reads();
        the_rows_first_fits_wins_hides_are_reachable_by_name();
    }

    fn an_unknown_row_name_is_refused_with_the_catalog() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("stranger.zt");
        a_checkpoint_no_row_reads(&path);
        let source = ztensor::Source::open(&path).expect("open the checkpoint");
        let metadata = checkpoint_metadata(&path).expect("read the checkpoint");

        let why = conversion_contract_named(&source, &metadata, Platform::Cuda, "gemma4-vision")
            .expect_err("a name no row carries cannot resolve to a row")
            .to_string();
        assert!(
            why.contains("gemma4-vision"),
            "the refusal names what was asked for: {why}"
        );
        let cat = catalog();
        let ships = cat
            .deployments()
            .next()
            .expect("a catalog of at least one row");
        assert!(
            why.contains(ships.name.as_str()),
            "and lists the rows this build ships: {why}"
        );
    }

    fn a_row_that_does_not_read_the_checkpoint_refuses_by_name() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("stranger.zt");
        a_checkpoint_no_row_reads(&path);
        let source = ztensor::Source::open(&path).expect("open the checkpoint");
        let metadata = checkpoint_metadata(&path).expect("read the checkpoint");

        let cat = catalog();
        let row = cat.deployments().next().expect("a one-rank row");
        let why = conversion_contract_named(&source, &metadata, Platform::Cuda, &row.name)
            .expect_err("no row reads a checkpoint of one stranger")
            .to_string();
        assert!(
            why.contains(row.name.as_str()),
            "the refusal names the row that was asked for: {why}"
        );
        assert!(
            why.contains("does not read this checkpoint") || why.contains("does not land on it"),
            "and says which half of the reading failed: {why}"
        );
    }

    fn the_unnamed_door_still_answers_nothing_for_a_checkpoint_no_row_reads() {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = dir.path().join("stranger.zt");
        a_checkpoint_no_row_reads(&path);
        let source = ztensor::Source::open(&path).expect("open the checkpoint");
        let metadata = checkpoint_metadata(&path).expect("read the checkpoint");

        assert!(conversion_contract(&source, &metadata, Platform::Cuda).is_none());
    }

    fn the_rows_first_fits_wins_hides_are_reachable_by_name() {
        for name in [
            "gemma4-e4b-vision-bf16-kv-bf16",
            "glm53-flash-u8g64-u2g64-kv-bf16",
        ] {
            assert!(
                catalog().deployment(name).is_some(),
                "`{name}` is the row this override exists to reach, and the \
                 catalog no longer ships it under that name"
            );
        }
    }
}
