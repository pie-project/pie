use std::path::Path;

use anyhow::{Context, Result, anyhow};
use checkpoint::contract::ModelContract;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};

pub use crate::pipeline::standard::guest_code;
pub use poem_ir::{Platform, Trace};

use crate::catalog::Deployment;

/// The deployment `name` names: the program served, which is the one
/// deployment a process serves.
pub fn deployment(name: &str) -> Result<Deployment> {
    crate::catalog::served_program()
        .filter(|d| d.name == name)
        .ok_or_else(|| anyhow!("{name:?} names no deployment: no program serves it"))
}

/// The trace each rank of the deployment `name` runs.
pub fn trace(name: &str, platform: Platform) -> Result<Trace> {
    deployment(name)?
        .try_trace(platform)
        .map_err(|why| anyhow!("`{name}` does not serve on {platform:?}: {why}"))
}

/// What a deployment config changes about the deployment its checkpoint
/// states: a checkpoint fixes the model, the precision its weights are stored
/// at and the parts and drafter it carries; a config may leave parts off,
/// store the kv at another dtype, and split across ranks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Overrides {
    pub kv: Option<poem_ir::Dtype>,
    pub off: Vec<String>,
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
    /// Whether rows may be taken back from every state (`[runtime]
    /// retraction`): `poem_ir::Facts::retracts`.
    pub retraction: bool,
}

/// The trunk layer count the deployment `deployment_name` states, which a
/// pipeline's block recovery is checked against before it cuts stages.
#[must_use]
pub fn expected_layers(deployment_name: &str) -> Option<u32> {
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
    if let Some(tp) = overrides.tp {
        deploy.tp = tp;
    }
    if let Some(ep) = overrides.ep {
        deploy.ep = ep;
    }
    Ok(deploy)
}

/// How the deployment `name` is served, where this build serves one so
/// named: what a config picks by.
#[must_use]
pub fn deploy_of(name: &str) -> Option<poem::star::Deploy> {
    deployment(name).ok().map(|deployment| deployment.deploy)
}

/// The checkpoint at `checkpoint`, of a release directory the files `files`
/// a program's import names alone, where it names them.
pub fn open_source(checkpoint: &Path, files: Option<&[Vec<String>]>) -> Result<ztensor::Source> {
    checkpoint::file::snapshot::open_read(checkpoint, files)
        .with_context(|| format!("open the checkpoint {checkpoint:?}"))
}

/// Whether `checkpoint` is a `.zt` container, whose tensors a program
/// binds by name.
pub(crate) fn is_artifact(checkpoint: &Path) -> bool {
    checkpoint::file::serve::is_artifact(checkpoint)
}

/// Why `checkpoint` is not served where no program serves it: it is no
/// `.zt` container (pie serves those alone), or the boot names no program
/// to bind its tensors (`[model] arch` and `args`).
fn refuse_an_artifact_no_program_serves(checkpoint: &Path) -> anyhow::Error {
    if !is_artifact(checkpoint) {
        return not_an_artifact(checkpoint);
    }
    anyhow!(
        "{checkpoint:?} is served by the program that reads it: state it (`[model] arch` \
         and `args`)"
    )
}

/// Why `checkpoint`, no `.zt` artifact, is not served.
pub(crate) fn not_an_artifact(checkpoint: &Path) -> anyhow::Error {
    anyhow!(
        "{checkpoint:?} is no `.zt` artifact, and pie serves artifacts alone: import it with \
         `ztensor import --arch <file.poem> {} -o <out.zt>`",
        checkpoint.display()
    )
}

/// The contract `trace`'s params land from `checkpoint` by: the served
/// program's, over the artifact it was made over.
pub fn contract_for(
    trace: &Trace,
    checkpoint: &Path,
) -> std::result::Result<ModelContract, String> {
    if !is_artifact(checkpoint) {
        return Err(format!("{:#}", not_an_artifact(checkpoint)));
    }
    // The program served reads the artifact it was made over, each
    // pipeline stage of it too.
    let (base, ranks) = crate::catalog::strip_pp_suffix(&trace.name);
    if let Some(mut served) = crate::catalog::served_program().filter(|d| d.name == base) {
        // A stage cuts by its own ranks, which its name states, and lands
        // the weights it holds alone.
        let stage = base != trace.name;
        if stage {
            served.deploy.tp = ranks.unwrap_or(1);
        }
        let source = checkpoint::file::snapshot::open(checkpoint)
            .map_err(|e| format!("open the checkpoint {checkpoint:?}: {e}"))?;
        let mut contract = served.contract(&source, trace.platform).map_err(|error| {
            format!(
                "the import contract for {:?} does not fit {checkpoint:?}: {error}",
                trace.name
            )
        })?;
        poem::import::expert_tables_name_experts(checkpoint, &contract, trace)
            .map_err(|why| format!("{checkpoint:?} is not served: {why}"))?;
        if stage {
            let read: Vec<String> = trace.params.iter().map(|p| p.name.clone()).collect();
            poem::import::prune(&mut contract, &read);
        }
        return Ok(contract);
    }
    Err(format!(
        "{:#}",
        refuse_an_artifact_no_program_serves(checkpoint)
    ))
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
    mut residency: Residency,
    ordinal: i32,
    frames_in_flight: u8,
    lower: bool,
) -> Result<LoadRequest> {
    let (trace, meta) = if let Some(served) = crate::catalog::served_program() {
        // A program serves its checkpoint as stored, on one rank but for a
        // canonical artifact's: of a config, its kv and ranks alone.
        let deploy = composed(&served.name, served.deploy.clone(), overrides)?;
        // A program serves a canonical artifact alone, whose ranks each cut
        // their share of it at load.
        let canonical = served.program().stored() == crate::catalog::Stored::Canonical;
        if !canonical || !is_artifact(checkpoint) {
            return Err(not_an_artifact(checkpoint));
        }
        let served = served.with(deploy);
        crate::catalog::serve(served.clone());
        tracing::info!(
            deployment = served.name,
            entry = served.origin_name(),
            ?checkpoint,
            "serving its program"
        );
        for stream in unsounded_streams_of(&served.meta()) {
            tracing::warn!(
                deployment = served.name,
                stream,
                "it denoises this stream beside its clip and states no `latent.sound` decoding \
                 it: its clips are served silent"
            );
        }
        let mut trace = if lower {
            served.try_trace(platform)
        } else {
            served.recorded(platform)
        }
        .map_err(|why| anyhow!("`{}` does not serve on {platform:?}: {why}", served.name))?;
        if let Some(why) = served.lacks_f16(platform, &trace) {
            return Err(anyhow!(
                "`{}` does not serve on {platform:?}: {why}",
                served.name
            ));
        }
        crate::inferlet::passes::stated_at_load(&mut trace, &served.meta())?;
        trace.facts.retracts = overrides.retraction;
        residency.adapters = adapters_of(&served, platform)?;
        (trace, served.meta())
    } else {
        return Err(refuse_an_artifact_no_program_serves(checkpoint));
    };
    let budgets = within_position_table(budgets, trace.position_limit(), &meta)?;
    Ok(LoadRequest {
        trace,
        checkpoint: Checkpoint::Path(checkpoint.to_path_buf()),
        budgets,
        residency,
        ordinal,
        frames_in_flight,
        // The step builder's rules: the engine computes the set of step
        // compositions it will be sent from them before its arm walk.
        steps: ::engine::StepRules {
            draft_depth: draft_depth_of(&meta),
            period_us: poem::meta::period_us(&meta).unwrap_or(0),
            ..::engine::StepRules::runtime()
        },
        contract: None,
    })
}

/// The adapters served beside `served`: each one's planes at the banks of its
/// program, whole, in their dtype; a bank an adapter leaves alone, none.
fn adapters_of(served: &Deployment, platform: Platform) -> Result<::engine::Adapters> {
    let adapters = crate::adapters::served();
    let places = &served.program().knobs.adapters;
    if places.is_empty() {
        return Ok(::engine::Adapters::default());
    }
    let recorded = served.recorded(platform).map_err(|why| anyhow!("{why}"))?;
    let plane = |fitted: &crate::adapters::Fitted, bank: &poem_ir::BankDecl| {
        let shape: Vec<usize> = bank.shape.iter().map(|&n| n as usize).collect();
        let values = fitted.plane(&bank.name, &shape)?;
        let bytes = match bank.dtype {
            poem_ir::Dtype::F32 => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            poem_ir::Dtype::F16 => (values.iter())
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect(),
            _ => (values.iter())
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect(),
        };
        Some(::engine::AdapterPlane {
            bank: bank.name.clone(),
            bytes,
        })
    };
    let banks = || recorded.banks.iter();
    let served = (adapters.iter().enumerate())
        .map(|(id, adapter)| ::engine::AdapterRegistration {
            id: id as u32,
            planes: banks()
                .filter_map(|bank| plane(&adapter.fitted, bank))
                .collect(),
        })
        .collect();
    Ok(::engine::Adapters {
        served,
        brought: crate::adapters::brought(),
    })
}

/// `budgets` with a context the model has a position for: no longer than its
/// learned position table's `limit`, or the context its program's `meta`
/// states where that is longer (a decoder's memory, which reads no table).
/// One stated past it is refused: a device reads a position past the table
/// as its first row.
fn within_position_table(mut budgets: Budgets, limit: Option<u32>, meta: &str) -> Result<Budgets> {
    let declared = poem::meta::context(meta).and_then(|len| u32::try_from(len).ok());
    let Some(limit) = limit.map(|rows| rows.max(declared.unwrap_or(0))) else {
        return Ok(budgets);
    };
    if budgets.max_context > limit {
        if budgets.context_from == ::engine::load::ContextFrom::Stated {
            return Err(anyhow!(
                "[engine] max_context = {}: this model reads its positions from a learned \
                 table and serves {limit} tokens a sequence at most; state {limit} or fewer, or \
                 omit it for the model's own context",
                budgets.max_context
            ));
        }
        budgets.max_context = limit;
    }
    Ok(budgets)
}

/// The drafts a drafting lane carries past its token, as the program's
/// `meta` (JSON) states them (`draft.depth`): zero where it drafts none.
fn draft_depth_of(meta: &str) -> u32 {
    serde_json::from_str::<serde_json::Value>(meta)
        .ok()
        .and_then(|meta| meta.pointer("/draft/depth")?.as_u64())
        .and_then(|depth| u32::try_from(depth).ok())
        .unwrap_or(0)
}

/// The streams a program's `meta` (JSON) denoises beside its clip
/// (`latent.stream_rates`) that no decode it states reads out as the
/// clip's sound (`latent.sound.stream`): their samples are dropped.
fn unsounded_streams_of(meta: &str) -> Vec<String> {
    let Ok(meta) = serde_json::from_str::<serde_json::Value>(meta) else {
        return Vec::new();
    };
    let sounded = meta
        .pointer("/latent/sound/stream")
        .and_then(|s| s.as_str());
    (meta
        .pointer("/latent/stream_rates")
        .and_then(|r| r.as_object()))
    .into_iter()
    .flatten()
    .map(|(stream, _)| stream)
    .filter(|stream| Some(stream.as_str()) != sounded)
    .cloned()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem_ir::Dtype;

    /// The programs whose context passes one of their position tables: a
    /// lane of another reading is longer than the table's. Each one's driver
    /// states its lanes' positions from the host, or none, so admission holds
    /// a lane to the table it reads (`admit_pass_positions`).
    const HOST_POSITIONS: [&str; 11] = [
        "bart",          // its decoder's tokens counted past a memory of up to 1024
        "flito",         // its cube's cells and its latents; its picture reads none
        "florence2",     // its decoder's tokens counted past its picture and prompt
        "flux",          // CLIP's 77 beside T5, which reads no table
        "hunyuan_video", // CLIP's 77 beside its LLaMA
        "kokoro",        // PLBERT's 512; its text convolutions read none
        "ltx2",          // its connectors' 1024 registers beside its Gemma
        // its encoder's 1500, a fire for each 30 seconds of a clip, padded to them
        "moss_transcribe_diarize",
        "sam2",    // its picture's cells; its prompt's tokens read none
        "sd35",    // two CLIPs' 77 beside T5
        "whisper", // its decoder's 448 beside a memory of 1500
    ];

    /// Every program with a learned position table serves no context past it,
    /// on every engine's rule: unstated it is shortened to it, stated past it
    /// the load is refused by both numbers. A context longer than the tables
    /// is one the program states for a memory beside its decoder, whose lanes
    /// are held to their table each (`LaneClass::positions`).
    #[test]
    fn no_program_serves_a_context_past_its_position_table() {
        use ::engine::load::{ContextRule, FireCeiling};
        let formats = [(Dtype::Bf16, Dtype::Bf16)];
        // (its family, whether a table bounds its context, whether one is
        // shorter than the context it serves)
        let read = poem_compiler::testing::over_traced(&formats, Platform::Xla, |row, trace| {
            let stem = row.name.split(['(', '-']).next().unwrap_or(&row.name);
            let meta = row.meta();
            let declared = poem::meta::context(&meta).and_then(|len| u32::try_from(len).ok());
            let shortest = trace
                .position_tables()
                .into_iter()
                .map(|(_, rows)| rows)
                .min();
            let served = match trace.position_limit() {
                Some(limit) => limit.max(declared.unwrap_or(0)),
                None => u32::MAX,
            };
            let longer = shortest.is_some_and(|rows| rows < served);
            let Some(limit) = trace.position_limit() else {
                return (stem.to_string(), false, longer);
            };
            let most = limit.max(declared.unwrap_or(0));
            for context in [ContextRule::Fixed, ContextRule::Binds, ContextRule::Fits] {
                let asked = |stated| {
                    let ceiling = FireCeiling {
                        lanes: 64,
                        tokens: 2608,
                        page_size: None,
                        context,
                    };
                    let budgets = Budgets::of_ceiling(ceiling, stated, declared);
                    within_position_table(budgets, trace.position_limit(), &meta)
                };
                let served = asked(None).unwrap().max_context;
                assert!(
                    served <= most,
                    "`{stem}` serves {served} of {most} positions"
                );
                assert_eq!(asked(Some(most.max(16))).unwrap().max_context, most.max(16));
                let refused = asked(Some(most + 1)).unwrap_err().to_string();
                assert!(
                    refused.contains(&format!("max_context = {}", most + 1))
                        && refused.contains(&format!("serves {most} tokens a sequence at most")),
                    "{refused}"
                );
            }
            (stem.to_string(), true, longer)
        });
        for stem in ["bart", "bert", "clip", "gpt2", "siglip2", "xlm_roberta"] {
            assert!(
                read.iter().any(|(b, bounded, _)| *bounded && b == stem),
                "`{stem}` reads a table"
            );
        }
        let mut longer: Vec<&str> = (read.iter())
            .filter(|(.., longer)| *longer)
            .map(|(stem, ..)| stem.as_str())
            .collect();
        longer.sort_unstable();
        longer.dedup();
        assert_eq!(
            longer, HOST_POSITIONS,
            "the programs whose context passes one of their position tables. For a new one, look \
             who feeds that table's positions: a lane whose positions the host sees is refused past \
             the table, and the program is named here with its reason; one whose positions the \
             device computes (`Port::Positions` on a channel a pass writes) is held by the context \
             alone, and reads wrong rows past the table"
        );
    }

    #[test]
    fn a_stream_denoised_beside_a_clip_and_decoded_by_nothing_is_named() {
        let silent = r#"{"latent": {"stream_rates": {"audio": 25}}}"#;
        assert_eq!(unsounded_streams_of(silent), ["audio"]);
        let sounded =
            r#"{"latent": {"stream_rates": {"audio": 25}, "sound": {"stream": "audio"}}}"#;
        assert!(unsounded_streams_of(sounded).is_empty());
        assert!(unsounded_streams_of(r#"{"latent": {"channels": 16}}"#).is_empty());
        assert!(unsounded_streams_of("not json").is_empty());
    }

    #[test]
    fn a_drafting_lane_carries_the_depth_the_program_s_meta_states() {
        assert_eq!(draft_depth_of(r#"{"draft": {"depth": 2}}"#), 2);
        assert_eq!(draft_depth_of(r#"{"draft": {"block": {"rows": 16}}}"#), 0);
        assert_eq!(draft_depth_of("{}"), 0);
        assert_eq!(draft_depth_of("not json"), 0);
    }
}
