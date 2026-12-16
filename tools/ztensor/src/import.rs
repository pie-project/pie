use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::contract::{BiasBy, Expr, ModelContract, ScaleFactor, TensorContract, TensorType};
use checkpoint::executor::Progress;
use checkpoint::executor::sink::TensorSink;
use checkpoint::file::meta::CONFIG_OBJECT;
use checkpoint::file::meta::{SOURCE_ENCODING_KEY, SOURCE_KEY, VERSION_KEY, meta_name};
use checkpoint::file::read::{parse_attributes, parse_metadata};
use checkpoint::file::write::Writer;
use checkpoint::file::{Attributes, Metadata, RawTensor};
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, LoadPlan, StorageInstr, StorageTarget};
use checkpoint::types::{
    CheckpointFormat, DType, Encoding, FileId, TensorDecl, TensorId, Visibility,
};
use checkpoint::verify::ContractView;
use runtime::engine::load::Platform;

pub const AUX_PREFIX: &str = "aux.";

pub(crate) fn pie_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// How an import selects the target backend [`Platform`] to stamp and prepare for.
#[derive(Debug, Clone, Default)]
pub enum PlatformChoice {
    /// Default host platform (`metal` on Apple silicon, `cuda` elsewhere).
    #[default]
    Auto,
    /// Explicit target platform (`--platform`).
    Explicit(Platform),
    /// Read `engine.type` from an explicit TOML config file (`--config`).
    ConfigFile { path: PathBuf },
}

#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub source: String,
    pub aux: Option<String>,
    pub deployment: Option<String>,
    /// A program imported to a target (`--spec`), in place of a deployment
    /// named.
    pub spec: Option<SpecTarget>,
    pub out: Option<PathBuf>,
    pub dry_run: bool,
    pub force: bool,
    pub delete_source: bool,
    pub consume_source: bool,
    pub keep_source: bool,
    pub platform: PlatformChoice,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    Did(String),
    Noop(String),
}

impl Outcome {
    pub fn did(text: impl Into<String>) -> Self {
        Self::Did(text.into())
    }

    pub fn noop(text: impl Into<String>) -> Self {
        Self::Noop(text.into())
    }
}

pub trait Observer {
    fn on_convert_progress(&mut self, _progress: &Progress<'_>) {}

    fn on_convert_finish(&mut self) {}
}

#[cfg(test)]
pub struct NoopObserver;

#[cfg(test)]
impl Observer for NoopObserver {}

struct Consumed<'a> {
    metadata: &'a Metadata,
}

impl Drop for Consumed<'_> {
    fn drop(&mut self) {
        let _ = remove_source_files(self.metadata);
    }
}

const CONSUMING_MARKER: &str = ".pie-consuming";

fn consuming_marker(source: &Path) -> PathBuf {
    if source.is_dir() {
        source.join(CONSUMING_MARKER)
    } else {
        source.parent().map_or_else(
            || PathBuf::from(CONSUMING_MARKER),
            |dir| dir.join(CONSUMING_MARKER),
        )
    }
}

/// Source files are NEVER deleted or hole-punched unless the caller explicitly
/// asks for `--consume-source` (or `--delete-source`, handled after verify).
fn should_consume_source(args: &ImportOptions) -> bool {
    !args.keep_source && !args.delete_source && args.consume_source
}

/// A program, by its entry, imported to the target its flags state, or as
/// the checkpoint is stored where they state no `weights`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecTarget {
    pub entry: String,
    pub weights: Option<String>,
    pub kv: Option<String>,
    pub parts: Vec<String>,
    pub drafter: Option<String>,
}

/// The kv dtype `spec` states.
fn kv_of(spec: &SpecTarget) -> Result<Option<poem::Dtype>> {
    let Some(kv) = &spec.kv else { return Ok(None) };
    poem::star::dtype_of(kv)
        .map(Some)
        .ok_or_else(|| anyhow!("--kv {kv}: no dtype is so spelled"))
}

/// The program `spec` names reading `opened` as it is stored
/// (`Deployment::of_program`), as one no flag names is, and served by this
/// process so the import finds it by its name: that name.
fn serve_spec_as_stored(spec: &SpecTarget, opened: &ztensor::Source) -> Result<String> {
    let entry = &spec.entry;
    let kv = kv_of(spec)?;
    let program = runtime::catalog::open_spec(entry).map_err(|why| anyhow!("--spec {}", why.0))?;
    let stem = Path::new(entry)
        .file_stem()
        .map_or(entry.clone(), |stem| stem.to_string_lossy().into_owned());
    let drafter = spec.drafter.as_deref();
    let deployment =
        runtime::catalog::Deployment::of_program(program, &stem, opened, drafter, kv, 1, 1)
            .map_err(|why| anyhow!("--spec {entry}: {}", why.0))?;
    runtime::catalog::serve(deployment);
    Ok(stem)
}

/// The program `spec` names imported to its target at `weights`
/// (`Deployment::of_target`), served by this process so the import finds it
/// by its name: that name.
fn serve_spec(spec: &SpecTarget, weights: &str) -> Result<String> {
    let entry = &spec.entry;
    let weights = poem::star::precision_of(weights)
        .ok_or_else(|| anyhow!("--weights {weights}: no precision is so spelled"))?;
    let kv = kv_of(spec)?.unwrap_or(poem::Dtype::Bf16);
    let program = runtime::catalog::open_spec(entry).map_err(|why| anyhow!("--spec {}", why.0))?;
    let deploy = poem::star::Deploy {
        weights: vec![weights],
        parts: spec.parts.clone(),
        drafter: spec.drafter.clone(),
        ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, kv)
    };
    let deployment = runtime::catalog::Deployment::of_target(program, deploy)
        .map_err(|why| anyhow!("--spec {entry}: {}", why.0))?;
    let name = deployment.name.clone();
    runtime::catalog::serve(deployment);
    Ok(name)
}

pub fn run(mut args: ImportOptions, observer: &mut dyn Observer) -> Result<Outcome> {
    // The entry as `--spec` names it (a stem or a path), what the import's
    // own check serves the artifact by again.
    let mut spec_entry = None;
    let mut picked = match &args.deployment {
        Some(_) => "named by --deployment".to_string(),
        None => "named by --spec".to_string(),
    };
    // One stating no weights is read from the checkpoint, once it is open.
    let mut as_stored = None;
    if let Some(spec) = args.spec.take() {
        if args.deployment.is_some() {
            bail!("--spec and --deployment each name what to import to: give one");
        }
        match &spec.weights {
            Some(weights) => {
                args.deployment = Some(serve_spec(&spec, weights)?);
                spec_entry = Some(spec.entry);
            }
            None => as_stored = Some(spec),
        }
    }
    if let Some(name) = args.deployment.as_deref() {
        runtime::engine::load::deployment(name)
            .map_err(|why| anyhow!("--deployment {name}: {why:#}"))?;
    }
    let mut source = resolve_source(&args.source)?;
    if consuming_marker(&source.path).is_file() {
        bail!(
            "{}: a consuming import of this source died partway (`{CONSUMING_MARKER}` is \
             beside it), so its weight files are holes where they were read and would \
             convert to zeros. Restore a clean local checkpoint before importing again.",
            crate::ui::short_path(&source.path)
        );
    }
    report_pipeline(&source.path)?;
    let mut metadata = parse_metadata(&source.path)
        .map_err(|err| anyhow!("cannot read {}: {err}", source.path.display()))?;
    let onto_artifact = args.aux.is_some()
        && metadata
            .files
            .iter()
            .all(|file| file.format == CheckpointFormat::Zt);
    let out_file = match &args.out {
        Some(out) => artifact_path(out, &source.name),
        None if onto_artifact => source.path.clone(),
        None => default_out_path(&source.name),
    };
    let overlay = match &args.aux {
        Some(spec) => {
            let head = resolve_source(spec)?;
            source.origin = format!("{} +aux {}", source.origin, head.origin);
            Some(stage_overlay(&head, &out_file)?)
        }
        None => None,
    };
    let source = source;

    if let Some(overlay) = overlay.as_ref().filter(|_| {
        metadata
            .files
            .iter()
            .all(|file| file.format == CheckpointFormat::Zt)
    }) {
        if let Some(spec) = &as_stored {
            bail!(
                "--spec {}: a head laid over an artifact is imported to a target: give \
                 `--weights` too",
                spec.entry
            );
        }
        return overlay_onto_artifact(&args, &source, metadata, overlay, observer);
    }

    if metadata
        .files
        .iter()
        .all(|file| file.format == CheckpointFormat::Zt)
        && !args.force
    {
        if args.delete_source {
            eprintln!("  (--delete-source has nothing to do: the source is the artifact)");
        }
        return Ok(Outcome::noop(format!(
            "{} is already pie's own format; nothing to convert",
            source.name
        )));
    }
    let platform = resolve_platform(&args.platform)?;
    let mut opened = runtime::engine::load::open_source(&source.path)?;
    if let Some(overlay) = &overlay {
        let head = ztensor::Source::open(&overlay.path)
            .with_context(|| format!("open {}", overlay.path.display()))?;
        opened = ztensor::Source::merge(vec![opened, head])
            .with_context(|| "merge the overlay into the checkpoint's name space")?;
        merge_metadata(&mut metadata, overlay.metadata.clone());
    }
    let metadata = metadata;
    let mut closest = None;
    if let Some(spec) = as_stored {
        args.deployment = Some(serve_spec_as_stored(&spec, &opened)?);
        spec_entry = Some(spec.entry);
    }
    if args.deployment.is_none() {
        match identified(&source, &opened, &metadata, platform)? {
            Ok((name, entry)) => {
                args.deployment = Some(name);
                spec_entry = Some(entry);
                picked = "identified by its weights; `--spec` names another".to_string();
            }
            Err(why) => {
                picked = format!("the first that fits, as {why}");
                closest = Some(why);
            }
        }
    }
    let args = args;
    let (deployment, contract) = choose_deployment(
        args.deployment.as_deref(),
        &opened,
        &metadata,
        platform,
        &source.path,
    )
    .map_err(|why| match closest {
        Some(closest) => why.context(closest),
        None => why,
    })?;
    let (deployment, contract) = match args.deployment {
        Some(_) => (deployment, contract),
        None => pinned_sibling(&deployment, &source, &opened, &metadata, platform)
            .unwrap_or((deployment, contract)),
    };
    let deployment = deployment.as_str();
    drop(opened);
    let serves = runtime::engine::load::deployment(deployment)?;
    eprintln!(
        "{}{}",
        picked_line(&source.name, &serves, &picked),
        Widened::over(&contract, &metadata)
            .map(|w| format!("; {w}"))
            .unwrap_or_default()
    );

    let stamp = stamp_of_deployment(deployment, platform)?;
    let final_out = specialized_path(&out_file, &source.name, &stamp, args.out.as_deref());

    let clobbered: Vec<&str> = metadata
        .files
        .iter()
        .map(|file| file.path.as_str())
        .filter(|path| same_file(Path::new(path), &final_out))
        .collect();
    if !clobbered.is_empty() {
        bail!(
            "{} is both the source and the destination; an import that overwrote \
             its own input would destroy the weights it was reading. Pass \
             `--out <path>` to write it somewhere else.",
            crate::ui::short_path(&final_out),
        );
    }

    if final_out.exists() && !args.force {
        if let Some(reason) = staleness(
            &final_out,
            platform,
            &source.origin,
            args.deployment.as_deref(),
        ) {
            eprintln!(
                "{}: rebuilding {} ({reason})",
                source.name,
                final_out.display()
            );
        } else {
            let up_to_date = format!(
                "{} is up to date at {}",
                source.name,
                crate::ui::short_path(&final_out)
            );
            if args.delete_source {
                eprintln!("{up_to_date}");
                if args.dry_run {
                    report_would_delete(&metadata);
                    return Ok(Outcome::noop("dry run: nothing was deleted"));
                }
                delete_source(&source.name, &metadata, &final_out)?;
                return Ok(Outcome::did("deleted the source files"));
            }
            return Ok(Outcome::noop(up_to_date));
        }
    }

    refuse_a_decode_of_packed_codes(deployment, &contract, &metadata)?;
    let attributes = gguf_attributes(&source, &metadata);

    let landing = checkpoint::plan::compile(&metadata, &contract, decode_target())
        .map_err(|err| anyhow!("{deployment}: the contract does not fit this checkpoint: {err}"))?;
    let split = split_contract(&contract, &landing, &metadata)?;
    let read: BTreeSet<&str> = contract
        .tensors
        .iter()
        .flat_map(|tensor| tensor.expr.sources())
        .collect();
    let unread = metadata
        .weights()
        .filter(|tensor| !read.contains(tensor.name.as_str()))
        .count();
    eprintln!(
        "convert: {deployment} lands {} plane(s): {} copied through, {} transformed here; \
         {unread} source tensor(s) no plane reads are left out",
        split.copies.len()
            + split
                .decode
                .tensors
                .iter()
                .filter(|t| t.visibility.is_public())
                .count(),
        split.copies.len(),
        split
            .decode
            .tensors
            .iter()
            .filter(|t| t.visibility.is_public())
            .count(),
    );

    let tokenizers = compile_tokenizers(&source, deployment)?;
    for (name, canonical) in &tokenizers {
        eprintln!(
            "convert: {name} compiled to {} ({} KiB)",
            tokenizer::canonical::VERSION,
            canonical.byte_size() / 1024
        );
    }
    if tokenizers.is_empty() {
        eprintln!("convert: WARNING - {}", no_tokenizer(&source));
    }
    let config = if let Some(bytes) = carry_config(&source)? {
        eprintln!(
            "convert: carrying the checkpoint's config.json ({} bytes) as {CONFIG_OBJECT}",
            bytes.len()
        );
        bytes
    } else if let Some(attributes) = attributes.as_ref().filter(|a| !a.is_empty()) {
        let bytes = attributes.to_json().into_bytes();
        eprintln!(
            "convert: no config.json beside the weights; carrying the GGUF's own \
             key-value block ({} bytes) as {CONFIG_OBJECT} instead",
            bytes.len()
        );
        bytes
    } else {
        eprintln!(
            "convert: no config.json beside the weights; carrying empty {{}} as {CONFIG_OBJECT}"
        );
        b"{}".to_vec()
    };

    let consume = should_consume_source(&args);
    if consume {
        for file in &metadata.files {
            if std::fs::symlink_metadata(&file.path).is_ok_and(|m| m.file_type().is_symlink()) {
                bail!(
                    "refusing `--consume-source` on symlinked weight file {}: \
                     hole-punching through a symlink mutates the shared target blob",
                    file.path
                );
            }
        }
    }
    let copy_bytes: u64 = split.copies.iter().map(|copy| copy.raw.span_bytes).sum();

    let mut meta: Vec<(String, Vec<u8>)> = Vec::new();
    for (name, canonical) in &tokenizers {
        for (path, bytes) in canonical.objects_under(name) {
            meta.push((meta_name(&path), bytes));
        }
    }
    meta.push((meta_name(CONFIG_OBJECT), config));
    for (folder, bytes) in carry_component_configs(&source)? {
        let object = component_config_object(&folder);
        eprintln!(
            "convert: carrying the {folder} component's config.json ({} bytes) as {object}",
            bytes.len()
        );
        meta.push((meta_name(&object), bytes));
    }

    let started = std::time::Instant::now();

    let plan = if split.decode.tensors.is_empty() {
        None
    } else {
        Some(compile_decode(&metadata, &split.decode)?)
    };
    let decode_bytes: u64 = split
        .decode
        .tensors
        .iter()
        .flat_map(|tensor| tensor.expr.sources())
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .filter_map(|name| metadata.tensor_by_name(name))
        .map(|raw| raw.span_bytes)
        .sum();

    let trace = runtime::engine::load::trace(deployment, platform)?;
    let ranked = poem_compiler::prefetch::serving_sequence(&trace, platform);
    let groups = groups_of(&landing, &trace)?;
    let entries = merge_order(
        plan.as_ref(),
        &split.copies,
        &meta,
        ranked.as_deref(),
        &groups,
    );
    let ordered = plan.as_ref().is_none_or(|plan| {
        let asked: Vec<&str> = entries
            .iter()
            .filter(|(_, from)| matches!(from, From::Decoded(_)))
            .map(|(name, _)| *name)
            .collect();
        asked == publish_order(plan)
    });

    let base = source.base();
    let ledger = consume.then(|| {
        let mut ledger = match &plan {
            Some(plan) => SourceLedger::of(plan, &base),
            None => SourceLedger::default(),
        };
        for copy in &split.copies {
            ledger.also_read(
                Path::new(copy.path),
                copy.raw.file_offset,
                copy.raw.span_bytes,
            );
        }
        ledger.sort();
        ledger
    });
    if args.dry_run {
        if args.delete_source {
            report_would_delete(&metadata);
        }
        if consume {
            eprintln!(
                "dry run: would then consume {} source weight file(s), freeing {}",
                metadata.files.len(),
                crate::ui::bytes(source_bytes(&metadata))
            );
        }
        // The artifact (and the spool) hold the decode's outputs, which a
        // dequantize or a widening lands larger than the source it reads.
        let decoded = plan
            .as_ref()
            .map_or(0, checkpoint::plan::LoadPlan::published_bytes);
        eprintln!(
            "dry run: would decode {} (reading {}) and copy {} through",
            crate::ui::bytes(decoded),
            crate::ui::bytes(decode_bytes),
            crate::ui::bytes(copy_bytes)
        );
        eprintln!(
            "{}",
            peak_sentence(
                source_bytes(&metadata),
                decoded,
                copy_bytes,
                plan.is_some() && !ordered,
                consume,
            )
        );
        return Ok(Outcome::noop(format!(
            "dry run: would write {} as `{deployment}`",
            crate::ui::short_path(&final_out)
        )));
    }
    if let Some(parent) = final_out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let staging_out = final_out.with_file_name(format!(
        ".{}.{}.partial.zt",
        final_out
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "out.zt".to_string()),
        std::process::id()
    ));
    if let Some(marker) = consume.then(|| consuming_marker(&source.path)) {
        std::fs::write(&marker, final_out.to_string_lossy().as_bytes())
            .with_context(|| format!("cannot mark {} as being consumed", marker.display()))?;
    }
    let mut spool = match &plan {
        Some(plan) if !ordered => {
            let mut spool = Spool::create(&final_out)?;
            let mut execution = checkpoint::executor::Execution::new(plan, &base)
                .streaming()
                .sink(&mut spool);
            if let Some(ledger) = &ledger {
                execution = execution.consuming(ledger);
            }
            execution
                .progress(&mut |progress| {
                    observer.on_convert_progress(&Progress {
                        read_bytes: progress.read_bytes,
                        total_read_bytes: decode_bytes + copy_bytes,
                        finalized: progress.finalized,
                    });
                })
                .run()
                .map_err(|err| anyhow!("decoding failed: {err}"))?;
            Some(spool)
        }
        _ => None,
    };

    let provenance = BTreeMap::from([
        (VERSION_KEY.to_string(), pie_version().to_string()),
        (SOURCE_KEY.to_string(), source.origin.clone()),
        (SOURCE_ENCODING_KEY.to_string(), source_encoding(&metadata)),
    ]);
    let mut writer = Writer::create_serving(&staging_out, &provenance, stamp.clone())
        .map_err(|err| anyhow!("cannot write the artifact: {err}"))?;
    for group in &groups {
        writer
            .group(
                group.object.clone(),
                group.planes.iter().cloned(),
                group.tiled,
            )
            .map_err(|err| anyhow!("cannot write the artifact: {err}"))?;
    }
    for (name, plane_of) in planes_of(&trace) {
        writer.plane_of(name, plane_of);
    }
    if consume {
        eprintln!(
            "import: consuming the source as it is read; the source files will not survive this run"
        );
    }
    // (lazily: a guard built and dropped deletes the source it guards)
    let consumed = consume.then(|| Consumed {
        metadata: &metadata,
    });
    let write_res = (|| -> Result<u64> {
        let bytes = write_artifact(
            &mut writer,
            &entries,
            plan.as_ref(),
            &base,
            spool.as_mut(),
            observer,
            decode_bytes,
            copy_bytes,
            ledger.as_ref(),
        )?;
        writer
            .finish()
            .map_err(|err| anyhow!("cannot write the artifact: {err}"))?;
        Ok(bytes)
    })();
    drop(spool);
    drop(overlay);
    let written_bytes = match write_res {
        Ok(bytes) => bytes,
        Err(err) => {
            let _ = std::fs::remove_file(&staging_out);
            return Err(err);
        }
    };
    let verified = if let Some(entry) = spec_entry.as_deref() {
        round_trips(deployment, entry, &staging_out, platform)
    } else {
        runtime::engine::load::verify_artifact(&staging_out, platform).map(drop)
    };
    if let Err(why) = verified {
        let removed = std::fs::remove_file(&staging_out).is_ok();
        bail!(
            "{}: this import wrote an artifact no boot on this box can load ({why:#}).{}",
            crate::ui::short_path(&final_out),
            if removed {
                " It has been removed."
            } else {
                " It could not be removed; delete it by hand."
            },
        );
    }
    std::fs::rename(&staging_out, &final_out)
        .with_context(|| format!("cannot move artifact into {}", final_out.display()))?;
    let out_file = final_out;

    let did = format!(
        "imported {} — {} in {} → {}",
        source.name,
        crate::ui::bytes(written_bytes),
        crate::ui::duration(started.elapsed()),
        crate::ui::short_path(&out_file)
    );
    if args.delete_source {
        delete_source(&source.name, &metadata, &out_file)?;
    }
    if let Some(consumed) = consumed {
        drop(consumed);
        let _ = std::fs::remove_file(consuming_marker(&source.path));
        eprintln!(
            "{}: consumed {} source file(s), {}",
            source.name,
            metadata.files.len(),
            crate::ui::bytes(source_bytes(&metadata))
        );
    }
    Ok(Outcome::did(did))
}

fn overlay_onto_artifact(
    args: &ImportOptions,
    source: &Source,
    mut metadata: Metadata,
    overlay: &Overlay,
    observer: &mut dyn Observer,
) -> Result<Outcome> {
    if args.out.is_some() {
        bail!(
            "an overlay onto an artifact is written in place ({}); `--out` would mean a \
             second copy of the artifact, which this command does not make",
            crate::ui::short_path(&source.path)
        );
    }
    if args.delete_source || args.consume_source {
        bail!("an overlay onto an artifact keeps the artifact; nothing is deleted or consumed");
    }
    let platform = resolve_platform(&args.platform)?;
    let base_file = source.path.clone();
    let before = checkpoint::file::serve::stamp_of(&base_file)
        .map_err(|err| anyhow!("cannot read {}: {err}", base_file.display()))?
        .ok_or_else(|| {
            anyhow!(
                "{} carries no serving stamp; an overlay lands on an artifact `ztensor \
                 import` wrote",
                crate::ui::short_path(&base_file)
            )
        })?;

    let mut opened = runtime::engine::load::open_source(&base_file)?;
    let head = ztensor::Source::open(&overlay.path)
        .with_context(|| format!("open {}", overlay.path.display()))?;
    opened = ztensor::Source::merge(vec![opened, head])
        .with_context(|| "merge the overlay into the artifact's name space")?;
    merge_metadata(&mut metadata, overlay.metadata.clone());
    let metadata = metadata;
    let (deployment, contract) = choose_deployment(
        args.deployment.as_deref(),
        &opened,
        &metadata,
        platform,
        &base_file,
    )?;
    let deployment = deployment.as_str();
    drop(opened);
    if deployment == before.deployment {
        bail!(
            "{} already serves `{deployment}`; the overlay lands on a deployment that reads the head, and \
             identification chose the one it already was",
            crate::ui::short_path(&base_file)
        );
    }
    refuse_a_decode_of_packed_codes(deployment, &contract, &metadata)?;

    // The head's tensors: those read from the overlay alone, directly or
    // through the contract's own intermediates (a widened plane quantized
    // after, say) that are the head's themselves.
    let head: BTreeSet<&str> = {
        let mut head = BTreeSet::new();
        loop {
            let before = head.len();
            for tensor in &contract.tensors {
                let sources = tensor.expr.sources();
                let outputs = tensor.expr.outputs();
                if (!sources.is_empty() || !outputs.is_empty())
                    && sources.iter().all(|name| name.starts_with(AUX_PREFIX))
                    && outputs.iter().all(|name| head.contains(name))
                {
                    head.insert(tensor.name.as_str());
                }
            }
            if head.len() == before {
                break head;
            }
        }
    };
    let is_head = |expr: &Expr| {
        let sources = expr.sources();
        let outputs = expr.outputs();
        (!sources.is_empty() || !outputs.is_empty())
            && sources.iter().all(|name| name.starts_with(AUX_PREFIX))
            && outputs.iter().all(|name| head.contains(name))
    };
    let landing = checkpoint::plan::compile(&metadata, &contract, decode_target())
        .map_err(|err| anyhow!("{deployment}: the contract does not fit this artifact: {err}"))?;
    let split = split_contract(&contract, &landing, &metadata)?;
    let copies: Vec<Copy<'_>> = split
        .copies
        .into_iter()
        .filter(|copy| copy.raw.name.starts_with(AUX_PREFIX))
        .collect();
    let decode = ModelContract {
        alignment: split.decode.alignment,
        tensors: split
            .decode
            .tensors
            .iter()
            .filter(|tensor| is_head(&tensor.expr))
            .cloned()
            .collect(),
        groups: Vec::new(),
    };
    let head_planes = copies.len()
        + decode
            .tensors
            .iter()
            .filter(|t| t.visibility.is_public())
            .count();
    let trunk_planes = contract
        .tensors
        .iter()
        .filter(|tensor| !is_head(&tensor.expr))
        .count();
    eprintln!(
        "overlay: {deployment} lands {head_planes} head plane(s) onto {} ({} copied through, {} \
         transformed here); {trunk_planes} trunk plane(s) stay where they are",
        crate::ui::short_path(&base_file),
        copies.len(),
        decode
            .tensors
            .iter()
            .filter(|t| t.visibility.is_public())
            .count(),
    );
    if head_planes == 0 {
        bail!("the overlay contributes no plane the deployment `{deployment}` reads");
    }

    let plan = if decode.tensors.is_empty() {
        None
    } else {
        Some(compile_decode(&metadata, &decode)?)
    };
    let decode_bytes: u64 = decode
        .tensors
        .iter()
        .flat_map(|tensor| tensor.expr.sources())
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .filter_map(|name| metadata.tensor_by_name(name))
        .map(|raw| raw.span_bytes)
        .sum();
    let copy_bytes: u64 = copies.iter().map(|copy| copy.raw.span_bytes).sum();
    let stamp = stamp_of_deployment(deployment, platform)?;
    let trace = runtime::engine::load::trace(deployment, platform)?;
    let ranked = poem_compiler::prefetch::serving_sequence(&trace, platform);
    let groups = groups_of(&landing, &trace)?;
    let entries = merge_order(plan.as_ref(), &copies, &[], ranked.as_deref(), &groups);
    let ordered = plan.as_ref().is_none_or(|plan| {
        let asked: Vec<&str> = entries
            .iter()
            .filter(|(_, from)| matches!(from, From::Decoded(_)))
            .map(|(name, _)| *name)
            .collect();
        asked == publish_order(plan)
    });
    if args.dry_run {
        return Ok(Outcome::noop(format!(
            "dry run: would append {} decoded and {} copied through to {} and restamp it `{deployment}`",
            crate::ui::bytes(
                plan.as_ref()
                    .map_or(0, checkpoint::plan::LoadPlan::published_bytes)
            ),
            crate::ui::bytes(copy_bytes),
            crate::ui::short_path(&base_file)
        )));
    }

    let started = std::time::Instant::now();
    let base = source.base();
    let mut spool = match &plan {
        Some(plan) if !ordered => {
            let mut spool = Spool::create(&base_file)?;
            checkpoint::executor::Execution::new(plan, &base)
                .streaming()
                .sink(&mut spool)
                .progress(&mut |progress| {
                    observer.on_convert_progress(&Progress {
                        read_bytes: progress.read_bytes,
                        total_read_bytes: decode_bytes + copy_bytes,
                        finalized: progress.finalized,
                    });
                })
                .run()
                .map_err(|err| anyhow!("decoding the head failed: {err}"))?;
            Some(spool)
        }
        _ => None,
    };
    let held = std::fs::metadata(&base_file)
        .with_context(|| format!("stat {}", base_file.display()))?
        .len();
    let provenance = BTreeMap::from([
        (VERSION_KEY.to_string(), pie_version().to_string()),
        (SOURCE_KEY.to_string(), source.origin.clone()),
    ]);
    let restore = |why: anyhow::Error| -> anyhow::Error {
        match std::fs::OpenOptions::new()
            .write(true)
            .open(&base_file)
            .and_then(|file| file.set_len(held))
        {
            Ok(()) => anyhow!(
                "{why:#}. {} was cut back to its {} bytes and is as it was.",
                crate::ui::short_path(&base_file),
                held
            ),
            Err(cut) => anyhow!(
                "{why:#}. {} could NOT be cut back to its {} bytes ({cut}); truncate it \
                 by hand to restore the artifact.",
                crate::ui::short_path(&base_file),
                held
            ),
        }
    };
    let outcome = (|| -> Result<u64> {
        let mut writer = Writer::append_serving(&base_file, &provenance, stamp.clone())
            .map_err(|err| anyhow!("cannot append to the artifact: {err}"))?;
        for group in &groups {
            writer
                .group(
                    group.object.clone(),
                    group.planes.iter().cloned(),
                    group.tiled,
                )
                .map_err(|err| anyhow!("cannot append to the artifact: {err}"))?;
        }
        for (name, plane_of) in planes_of(&trace) {
            writer.plane_of(name, plane_of);
        }
        let written = write_artifact(
            &mut writer,
            &entries,
            plan.as_ref(),
            &base,
            spool.as_mut(),
            observer,
            decode_bytes,
            copy_bytes,
            None,
        )?;
        writer
            .finish()
            .map_err(|err| anyhow!("cannot finish the artifact: {err}"))?;
        Ok(written)
    })();
    drop(spool);
    let written_bytes = outcome.map_err(restore)?;

    let renamed = match base_file
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| checkpoint::serving::Name::parse(name).ok())
    {
        Some(name) => {
            let renamed = base_file
                .parent()
                .unwrap_or(Path::new("."))
                .join(checkpoint::serving::Name::of(&stamp, &name.slug).render());
            std::fs::rename(&base_file, &renamed)
                .with_context(|| format!("cannot rename the artifact to {}", renamed.display()))?;
            renamed
        }
        None => base_file.clone(),
    };
    if let Err(why) = runtime::engine::load::verify_artifact(&renamed, platform) {
        bail!(
            "{}: the overlaid artifact does not load as `{deployment}` ({why:#}); cut it back to \
             {held} bytes and rename it for `{}` to restore the artifact",
            crate::ui::short_path(&renamed),
            before.deployment
        );
    }
    Ok(Outcome::did(format!(
        "overlaid {} — {} in {} → {}",
        overlay.path.display(),
        crate::ui::bytes(written_bytes),
        crate::ui::duration(started.elapsed()),
        crate::ui::short_path(&renamed)
    )))
}

struct Overlay {
    path: PathBuf,
    metadata: Metadata,
}

impl Drop for Overlay {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn stage_overlay(head: &Source, out_file: &Path) -> Result<Overlay> {
    let metadata = parse_metadata(&head.path)
        .map_err(|err| anyhow!("cannot read {}: {err}", head.path.display()))?;
    if let Some(parent) = out_file.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot create {}", parent.display()))?;
    }
    let path = out_file.with_extension("aux.zt");
    let mut writer = Writer::create(&path, &BTreeMap::new())
        .map_err(|err| anyhow!("cannot stage the overlay at {}: {err}", path.display()))?;
    let groups = checkpoint::file::read::parse_groups(&head.path)
        .map_err(|err| anyhow!("cannot read {}: {err}", head.path.display()))?;
    for (object, planes) in groups {
        let planes = planes.into_iter().map(|name| format!("{AUX_PREFIX}{name}"));
        writer
            .group(format!("{AUX_PREFIX}{object}"), planes, false)
            .map_err(|err| anyhow!("cannot stage '{object}': {err}"))?;
    }
    let mut tensors: Vec<&RawTensor> = metadata.weights().collect();
    tensors.sort_by_cached_key(|raw| writer.order_key(&format!("{AUX_PREFIX}{}", raw.name)));
    let mut copied = 0u64;
    for (id, raw) in tensors.iter().enumerate() {
        let file = metadata
            .files
            .iter()
            .find(|file| file.id == raw.file_id)
            .ok_or_else(|| anyhow!("'{}' points at a file the overlay lacks", raw.name))?;
        let mut bytes = vec![0u8; usize::try_from(raw.span_bytes)?];
        std::fs::File::open(&file.path)
            .and_then(|f| read_exact_at(&f, &mut bytes, raw.file_offset))
            .with_context(|| format!("cannot read '{}' from {}", raw.name, file.path))?;
        let decl = TensorDecl {
            id: TensorId(u32::try_from(id)?),
            name: format!("{AUX_PREFIX}{}", raw.name),
            shape: raw.shape.clone(),
            encoding: raw.encoding.clone(),
            alignment: 1,
            visibility: Visibility::default(),
        };
        writer
            .add_tensor(&decl, &bytes)
            .map_err(|err| anyhow!("cannot stage '{}': {err}", decl.name))?;
        copied += raw.span_bytes;
    }
    writer
        .finish()
        .map_err(|err| anyhow!("cannot stage the overlay: {err}"))?;
    let staged = checkpoint::file::zt::parse(&path)
        .map_err(|err| anyhow!("cannot read back {}: {err}", path.display()))?;
    eprintln!(
        "convert: overlaying {} tensor(s) ({}) from {} under `{AUX_PREFIX}`",
        tensors.len(),
        crate::ui::bytes(copied),
        crate::ui::short_path(&head.path),
    );
    Ok(Overlay {
        path,
        metadata: staged,
    })
}

fn merge_metadata(base: &mut Metadata, extra: Metadata) {
    let files = u32::try_from(base.files.len()).expect("a file count inside u32");
    let tensors = u32::try_from(base.tensors.len()).expect("a tensor count inside u32");
    for mut file in extra.files {
        file.id = FileId(file.id.0 + files);
        base.files.push(file);
    }
    for mut tensor in extra.tensors {
        tensor.id = TensorId(tensor.id.0 + tensors);
        tensor.file_id = FileId(tensor.file_id.0 + files);
        base.tensors.push(tensor);
    }
}

struct Copy<'a> {
    decl: &'a TensorDecl,
    raw: &'a RawTensor,
    path: &'a str,
}

struct Split<'a> {
    copies: Vec<Copy<'a>>,
    decode: ModelContract,
}

fn split_contract<'a>(
    contract: &'a ModelContract,
    landing: &'a LoadPlan,
    metadata: &'a Metadata,
) -> Result<Split<'a>> {
    let produced_for: BTreeSet<&str> = contract
        .tensors
        .iter()
        .flat_map(|tensor| tensor.expr.outputs())
        .collect();
    // A weight whose zero points decode keeps its scales in the decode too,
    // so the decode's contract pairs the two.
    let offset: BTreeSet<&str> = contract
        .tensors
        .iter()
        .filter(|tensor| !matches!(tensor.expr, Expr::Src(_)))
        .filter_map(|tensor| tensor.zero_points.as_deref())
        .collect();
    let mut copies = Vec::new();
    let mut decode = Vec::new();
    for tensor in &contract.tensors {
        let paired = tensor
            .scales
            .as_ref()
            .is_some_and(|scales| offset.contains(scales.of.as_str()));
        let leg = match &tensor.expr {
            Expr::Src(leg)
                if tensor.visibility.is_public()
                    && !paired
                    && !produced_for.contains(tensor.name.as_str()) =>
            {
                leg.as_str()
            }
            _ => {
                decode.push(tensor.clone());
                continue;
            }
        };
        let decl = landing
            .tensors
            .iter()
            .find(|decl| decl.name == tensor.name)
            .ok_or_else(|| anyhow!("the plan declares no '{}'", tensor.name))?;
        let raw = metadata
            .tensor_by_name(leg)
            .ok_or_else(|| anyhow!("'{leg}' is in the contract but not the checkpoint"))?;
        let path = metadata
            .files
            .iter()
            .find(|file| file.id == raw.file_id)
            .map(|file| file.path.as_str())
            .ok_or_else(|| anyhow!("'{leg}' points at a file the checkpoint lacks"))?;
        copies.push(Copy { decl, raw, path });
    }
    Ok(Split {
        copies,
        decode: ModelContract {
            alignment: contract.alignment,
            tensors: decode,
            groups: contract.groups.clone(),
        },
    })
}

fn refuse_a_decode_of_packed_codes(
    deployment: &str,
    contract: &ModelContract,
    metadata: &Metadata,
) -> Result<()> {
    for tensor in &contract.tensors {
        if !tensor.visibility.is_public() {
            continue;
        }
        if decodes_a_packed_plane(&tensor.expr, metadata, contract) {
            bail!(
                "{deployment}: `{}` decodes a plane the checkpoint stores packed, and the artifact \
                 keeps a packed plane as stored",
                tensor.name
            );
        }
    }
    Ok(())
}

fn decode_target() -> StorageTarget {
    StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        max_tile_bytes: 64 << 20,
        ..StorageTarget::default()
    }
}

fn compile_decode(
    metadata: &Metadata,
    contract: &checkpoint::contract::ModelContract,
) -> Result<checkpoint::plan::LoadPlan> {
    let plan = checkpoint::plan::compile_streaming(metadata, contract, decode_target())
        .map_err(|err| anyhow!("cannot compile the decode: {err}"))?;
    if let Err(violations) =
        checkpoint::verify::verify_plan(&plan, Some(&ContractView::of(contract)))
    {
        let listed: Vec<String> = violations.iter().map(ToString::to_string).collect();
        bail!(
            "the compiled decode does not honour its contract:\n  {}",
            listed.join("\n  ")
        );
    }
    Ok(plan)
}

fn gguf_attributes(source: &Source, metadata: &Metadata) -> Option<Attributes> {
    if !metadata
        .files
        .iter()
        .any(|file| file.format == CheckpointFormat::Gguf)
    {
        return None;
    }
    parse_attributes(&source.path).ok()
}

fn report_would_delete(metadata: &Metadata) {
    let bytes = source_bytes(metadata);
    eprintln!(
        "dry run: would then delete {} source weight file(s), freeing {} MB",
        metadata.files.len(),
        bytes / (1 << 20)
    );
}

fn delete_source(repo_id: &str, metadata: &Metadata, artifact: &Path) -> Result<()> {
    let verified = checkpoint::file::zt::verify(artifact).map_err(|err| {
        anyhow!(
            "refusing to delete the source: {} does not verify: {err}",
            artifact.display()
        )
    })?;

    remove_source_files(metadata)?;
    eprintln!(
        "{repo_id}: artifact verified ({verified} tensors), deleted {} source file(s), freed {}",
        metadata.files.len(),
        crate::ui::bytes(source_bytes(metadata))
    );
    Ok(())
}

/// Deletes the source's files and the shard index beside each. An index left
/// over deleted shards reads as weights to the next import, which then
/// neither fetches them again nor finds them.
fn remove_source_files(metadata: &Metadata) -> Result<()> {
    remove_files_and_indexes(metadata.files.iter().map(|file| Path::new(&file.path)))
}

fn remove_files_and_indexes<'a>(files: impl IntoIterator<Item = &'a Path>) -> Result<()> {
    let mut dirs = BTreeSet::new();
    for file in files {
        remove_cache_file(file)?;
        dirs.extend(file.parent());
    }
    for dir in dirs {
        let index = dir.join("model.safetensors.index.json");
        if index.exists() {
            remove_cache_file(&index)?;
        }
    }
    Ok(())
}

fn source_bytes(metadata: &Metadata) -> u64 {
    metadata.files.iter().map(|file| file.size_bytes).sum()
}

fn peak_disk(source: u64, decode: u64, copy: u64, consume: bool) -> u64 {
    let artifact = decode.saturating_add(copy);
    if consume {
        source.max(artifact)
    } else {
        source.saturating_add(artifact)
    }
}

fn peak_sentence(source: u64, decode: u64, copy: u64, spooled: bool, consume: bool) -> String {
    let peak = peak_disk(source, decode, copy, consume);
    let both = peak_disk(source, decode, copy, false);
    let one = peak_disk(source, decode, copy, true);
    let spool = if spooled {
        format!(
            " This checkpoint's schedule is NOT ascending, so the decoded set ({}) is \
             spooled to disk first and the pool sits at its peak for two passes rather \
             than one; the spool itself adds nothing, because it is released as the \
             artifact takes it.",
            crate::ui::bytes(decode),
        )
    } else {
        String::new()
    };
    if consume {
        format!(
            "dry run: `--consume-source` releases each source range as it is read, so the \
             source shrinks while the artifact grows — peak use is about {}, where holding \
             both at once would be {}.{spool}",
            crate::ui::bytes(peak),
            crate::ui::bytes(both),
        )
    } else {
        format!(
            "dry run: peak use is the source ({}) plus the artifact as it grows, about {} \
             in all. `--consume-source` would bring that down to about {}.{spool}",
            crate::ui::bytes(source),
            crate::ui::bytes(both),
            crate::ui::bytes(one),
        )
    }
}

/// Deletes `path` itself (never following symlinks to shared target blobs);
/// a file already gone is ignored.
fn remove_cache_file(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(why) => Err(why).with_context(|| format!("cannot delete {}", path.display())),
    }
}

use checkpoint::consume::{SourceLedger, release};

#[cfg(unix)]
fn read_exact_at(file: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, at)
}

#[cfg(windows)]
fn read_exact_at(file: &std::fs::File, buf: &mut [u8], at: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        match file.seek_read(&mut buf[done..], at + done as u64) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "the checkpoint ends inside a span",
                ));
            }
            Ok(n) => done += n,
            Err(why) if why.kind() == std::io::ErrorKind::Interrupted => {}
            Err(why) => return Err(why),
        }
    }
    Ok(())
}

pub(crate) struct Spool {
    path: PathBuf,
    file: std::fs::File,
    index: BTreeMap<String, (u64, u64)>,
    offset: u64,
}

impl Spool {
    // The spool is this import's alone, the way the artifact it feeds is
    // written through a per-process `.partial` file. Two imports of one model
    // into one store lay their planes out identically, so a spool they shared
    // would let the neighbour's `read` punch holes through planes this import
    // has yet to read back; the zeros then carry their own digests through
    // every check on the way to being served.
    pub(crate) fn create(out_file: &Path) -> Result<Self> {
        static OPENED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let name = out_file
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "out.zt".to_string());
        let path = out_file.with_file_name(format!(
            ".{name}.{}.{}.spool",
            std::process::id(),
            OPENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("cannot create {}", parent.display()))?;
        }
        let file = std::fs::File::options()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("cannot create spool {}", path.display()))?;
        Ok(Self {
            path,
            file,
            index: BTreeMap::new(),
            offset: 0,
        })
    }

    pub(crate) fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let (offset, len) = *self
            .index
            .get(name)
            .ok_or_else(|| anyhow!("the plan declared '{name}' but produced nothing"))?;
        let mut bytes = vec![0u8; len as usize];
        use std::io::{Read, Seek, SeekFrom};
        self.file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| self.file.read_exact(&mut bytes))
            .with_context(|| format!("cannot read '{name}' back from the spool"))?;

        self.index.remove(name);
        release(&self.file, offset, len);
        Ok(bytes)
    }
}

impl Drop for Spool {
    fn drop(&mut self) {
        std::fs::remove_file(&self.path).ok();
    }
}

impl TensorSink for Spool {
    fn publish(
        &mut self,
        name: &str,
        bytes: &[u8],
    ) -> std::result::Result<(), checkpoint::error::Error> {
        use std::io::Write;
        self.file.write_all(bytes).map_err(|err| {
            checkpoint::error::Error::Checkpoint(format!(
                "cannot spool '{name}' to {}: {err}",
                self.path.display()
            ))
        })?;
        self.index
            .insert(name.to_string(), (self.offset, bytes.len() as u64));
        self.offset += bytes.len() as u64;
        Ok(())
    }
}

fn source_encoding(metadata: &checkpoint::file::Metadata) -> String {
    let mut seen: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for tensor in metadata.weights() {
        seen.insert(match &tensor.encoding {
            checkpoint::types::Encoding::Raw(dtype)
                if checkpoint::types::is_block_scaled(*dtype) =>
            {
                format!("quant:{}", format!("{dtype:?}").to_lowercase())
            }
            checkpoint::types::Encoding::Raw(dtype) => {
                format!("raw:{}", format!("{dtype:?}").to_lowercase())
            }
            checkpoint::types::Encoding::Quant(spec) => {
                let name = format!("{:?}", spec.scheme);
                format!(
                    "quant:{}",
                    name.strip_prefix("Gguf").unwrap_or(&name).to_lowercase()
                )
            }
        });
    }
    seen.into_iter().collect::<Vec<_>>().join(",")
}

pub struct Source {
    pub path: PathBuf,
    pub name: String,
    pub origin: String,
}

impl Source {
    pub(crate) fn base(&self) -> PathBuf {
        if self.path.is_file() {
            self.path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."))
        } else {
            self.path.clone()
        }
    }
}

pub fn resolve_source(source: &str) -> Result<Source> {
    let path = Path::new(source);
    if !path.exists() {
        bail!("{source}: local checkpoint directory or file does not exist");
    }
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let name = if canonical.is_file() {
        canonical
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("model")
            .to_string()
    } else {
        canonical
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("model")
            .to_string()
    };
    // Absolute: the plan's shard paths already carry a relative source's
    // directory, and the walk joins them onto `base()` again
    // (`src/m/src/m/model.safetensors`).
    Ok(Source {
        path: std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
        name,
        origin: canonical.display().to_string(),
    })
}

fn same_file(a: &Path, b: &Path) -> bool {
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon(a) == canon(b)
}

/// The stamp an artifact of `deployment` is written with.
fn stamp_of_deployment(deployment: &str, platform: Platform) -> Result<checkpoint::serving::Stamp> {
    let row = runtime::engine::load::deployment(deployment)?;
    // A program's target is served as stored, by the entry the boot names:
    // its stamp names that entry, a hint a mismatched spec is refused by,
    // and no deployment.
    if let Some(served) = row.program() {
        return Ok(checkpoint::serving::Stamp::of(&backend_word(platform), "")
            .with_package(served.program.entry(), &row.digest()));
    }
    Ok(
        checkpoint::serving::Stamp::of(&backend_word(platform), deployment)
            .with_package(row.origin_name(), &row.digest()),
    )
}

/// Whether the artifact at `artifact`, a program's target imported to
/// `deployment`, serves as that target: the program `entry` names (as
/// `--spec` names it) serving it as stored (`Deployment::of_artifact`)
/// lands its planes as the target does.
fn round_trips(deployment: &str, entry: &str, artifact: &Path, platform: Platform) -> Result<()> {
    let target = runtime::engine::load::deployment(deployment)?;
    let src = checkpoint::file::snapshot::open(artifact)
        .map_err(|e| anyhow!("open {artifact:?}: {e}"))?;
    let wanted = target
        .try_trace(platform)
        .map_err(|why| anyhow!("`{deployment}` does not build on {platform:?}: {}", why.0))?;
    let wanted = poem::import::own_contract(&src, &wanted.params, target.deploy.tp, platform)
        .map_err(|why| anyhow!("it does not hold every plane of `{deployment}`: {why}"))?;
    let formats = poem_compiler::catalog::artifact_formats(&src)
        .map_err(|why| anyhow!("{why}"))?
        .ok_or_else(|| anyhow!("it states no plane's format"))?;
    if target.program().is_none() {
        bail!("`{deployment}` is no program's target");
    }
    let program = runtime::catalog::open_spec(entry).map_err(|why| anyhow!("{}", why.0))?;
    let stored = runtime::catalog::Deployment::of_artifact(
        program,
        &target.name,
        &src,
        &formats,
        target.deploy.drafter.as_deref(),
        Some(target.deploy.kv),
        target.deploy.tp,
        target.deploy.ep,
        platform,
    )
    .map_err(|why| anyhow!("its entry does not serve it as stored: {}", why.0))?;
    let got = stored
        .contract(&src, platform)
        .map_err(|why| anyhow!("served as stored, it does not land: {why}"))?;
    if got != wanted {
        bail!(
            "served as stored, it lands otherwise than `{deployment}` does (its parts {:?}, \
             drafter {:?}, weights {:?}; the target's {:?}, {:?}, {:?})",
            stored.deploy.parts,
            stored.deploy.drafter,
            stored.deploy.weights,
            target.deploy.parts,
            target.deploy.drafter,
            target.deploy.weights
        );
    }
    Ok(())
}

pub(crate) fn default_out_path(name: &str) -> PathBuf {
    PathBuf::from(".").join(format!("{name}.zt"))
}

pub(crate) fn artifact_path(out: &Path, name: &str) -> PathBuf {
    if out
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("zt"))
    {
        out.to_path_buf()
    } else {
        out.join(format!("{name}.zt"))
    }
}

/// What an import that finds no tokenizer says.
fn no_tokenizer(source: &Source) -> String {
    format!(
        "no tokenizer with the weights: the artifact will carry none, and will serve token \
         ids alone. To have it read text, {} and import again",
        runtime::model::tokenizers::wanted(&source.path)
    )
}

fn backend_word(platform: Platform) -> String {
    format!("{platform:?}").to_lowercase()
}

fn specialized_path(
    written: &Path,
    slug: &str,
    stamp: &checkpoint::serving::Stamp,
    out: Option<&Path>,
) -> PathBuf {
    if out.is_some_and(|out| {
        out.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zt"))
    }) {
        return written.to_path_buf();
    }
    match written.parent() {
        Some(directory) => directory.join(checkpoint::serving::Name::of(stamp, slug).render()),
        None => written.to_path_buf(),
    }
}

/// The model entry that reads `opened`, served by this process as the
/// checkpoint is stored so the import finds it by its name: that name and the
/// entry. Where none does, why, for a package to be tried; where several read
/// it alike, the import is refused.
fn identified(
    source: &Source,
    opened: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
) -> Result<std::result::Result<(String, String), runtime::catalog::Unidentified>> {
    use runtime::catalog::Unidentified;
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    match runtime::catalog::identify_entry(&source.path, opened, metadata, platform) {
        Ok(served) => {
            let name = served.name.clone();
            runtime::catalog::serve(served);
            Ok(Ok((name.clone(), name)))
        }
        Err(several @ Unidentified::Several { .. }) => {
            bail!(
                "{}: {}",
                crate::ui::short_path(&source.path),
                several.naming_each(|entry| naming(&source.path, entry, platform))
            )
        }
        Err(none) => Ok(Err(none)),
    }
}

/// What imports `source`, in one line: the model entry or the older package,
/// and `how` it was picked.
fn picked_line(source: &str, serves: &runtime::catalog::Deployment, how: &str) -> String {
    let what = if serves.program().is_some() {
        "the model entry"
    } else {
        "the older package"
    };
    let or_none = |words: Vec<&str>| match words.is_empty() {
        true => "none".to_string(),
        false => words.join("+"),
    };
    format!(
        "{source}: imported by {what} `{}` as `{}` (parts {}, drafter {}), {how}",
        serves.origin_name(),
        serves.name,
        or_none(serves.deploy.parts.iter().map(String::as_str).collect()),
        or_none(serves.deploy.drafter.iter().map(String::as_str).collect()),
    )
}

/// The weights a checkpoint stores as codes that land as wider floats, and
/// the bytes that adds.
#[derive(Debug, PartialEq, Eq)]
struct Widened {
    weights: usize,
    added: u64,
}

impl std::fmt::Display for Widened {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} weight(s) stored as codes are decoded to a wider dtype, {} more than stored",
            self.weights,
            crate::ui::bytes(self.added)
        )
    }
}

impl Widened {
    fn over(contract: &ModelContract, metadata: &Metadata) -> Option<Widened> {
        let declared: BTreeMap<&str, &TensorContract> = contract
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        let held: BTreeMap<&str, &RawTensor> =
            metadata.weights().map(|t| (t.name.as_str(), t)).collect();
        let float =
            |e: &Encoding| matches!(e, Encoding::Raw(DType::F32 | DType::F16 | DType::Bf16));
        // Each plane landing as floats, and what it reads through the planes
        // between.
        let mut planes: Vec<(u64, BTreeSet<&str>)> = Vec::new();
        for tensor in &contract.tensors {
            if !tensor.visibility.is_public() || !float(&tensor.encoding) {
                continue;
            }
            let Some(landed) = tensor.shape.as_ref().and_then(|shape| {
                TensorType::new(shape.clone(), tensor.encoding.clone())
                    .byte_size()
                    .ok()
            }) else {
                continue;
            };
            let mut reads = BTreeSet::new();
            let mut open = vec![tensor];
            let mut seen = BTreeSet::new();
            while let Some(at) = open.pop() {
                reads.extend(at.expr.sources());
                for name in at.expr.outputs() {
                    if seen.insert(name) {
                        open.extend(declared.get(name));
                    }
                }
            }
            if reads
                .iter()
                .any(|name| held.get(name).is_some_and(|t| !float(&t.encoding)))
            {
                planes.push((landed, reads));
            }
        }
        // A tensor several planes read (a bank's rows) is shared among them.
        let mut readers: BTreeMap<&str, u64> = BTreeMap::new();
        for (_, reads) in &planes {
            for name in reads {
                *readers.entry(name).or_default() += 1;
            }
        }
        let mut widened = Widened {
            weights: 0,
            added: 0,
        };
        for (landed, reads) in &planes {
            let stored: u64 = reads
                .iter()
                .filter_map(|name| Some(held.get(name)?.span_bytes / readers[name]))
                .sum();
            if *landed > stored {
                widened.weights += 1;
                widened.added += landed - stored;
            }
        }
        (widened.weights > 0).then_some(widened)
    }
}

/// The command importing `checkpoint` as the entry `entry` for `platform`.
pub(crate) fn naming(checkpoint: &Path, entry: &str, platform: Platform) -> String {
    let platform = format!("{platform:?}").to_lowercase();
    format!("ztensor import {checkpoint:?} --spec {entry} --platform {platform}")
}

fn choose_deployment(
    named: Option<&str>,
    opened: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
    checkpoint: &Path,
) -> Result<(String, ModelContract)> {
    let Some(name) = named else {
        return runtime::engine::load::conversion_contract(opened, metadata, platform)
            .map(|(name, contract)| (name.to_string(), contract))
            .ok_or_else(|| refuse_a_source_no_deployment_in_this_build_claims(checkpoint));
    };
    runtime::engine::load::conversion_contract_named(opened, metadata, platform, name).map_err(
        |why| {
            anyhow!(
                "--deployment {name}: {why:#}\n\
                 This import converts for the deployment named and for no other; drop \
                 `--deployment` to convert {} for the first one whose contract fits it.",
                crate::ui::short_path(checkpoint),
            )
        },
    )
}

/// A sibling of `chosen` (the same deployment of another model) whose
/// tokenizer contract pins markers this checkpoint's tokenizer holds at their
/// ids, where `chosen` pins none: two releases whose weights and
/// configuration match (Qwen3.6-27B and Qwen3.8-27B) are told apart by their
/// tokenizers alone, and the one that pins its own is the more specific.
fn pinned_sibling(
    chosen: &str,
    source: &Source,
    opened: &ztensor::Source,
    metadata: &Metadata,
    platform: Platform,
) -> Option<(String, ModelContract)> {
    let first = runtime::catalog::deployment(chosen)?;
    if !first.model.tokenizer.pinned.is_empty() {
        return None;
    }
    let suffix = chosen.strip_prefix(first.model.id.as_str())?;
    if source.path.is_file() {
        return None;
    }
    let (tokenizer, _) = (runtime::model::tokenizers::unstated(&source.path).ok()?).found?;
    // A release's own chat template, where it ships one: a sibling whose
    // template takes a reasoning effort is not the release whose template
    // takes none (mlx-community's Qwen3.6 conversions carry Qwen3.8's
    // tokenizer, pins and all).
    let shipped = shipped_chat_template(source);
    runtime::catalog::deployments()
        .into_iter()
        .find_map(|other| {
            let pins = &other.model.tokenizer.pinned;
            if other.model.id == first.model.id
                || pins.is_empty()
                || other.model.arch != first.model.arch
                || other.name.strip_prefix(other.model.id.as_str()) != Some(suffix)
            {
                return None;
            }
            let contract = tokenizer::contract::Contract {
                markers: other.markers(),
                pinned: pins.clone(),
            };
            contract.verify(&tokenizer).ok()?;
            let effort = |d: &runtime::catalog::Deployment| {
                d.model
                    .template
                    .as_ref()
                    .is_some_and(|t| t.reasoning_effort)
            };
            if effort(&other)
                && !effort(&first)
                && shipped
                    .as_deref()
                    .is_some_and(|t| !t.contains("reasoning_effort"))
            {
                return None;
            }
            runtime::engine::load::conversion_contract_named(
                opened,
                metadata,
                platform,
                &other.name,
            )
            .ok()
            .map(|(name, contract)| (name.to_string(), contract))
        })
}

/// The chat template `source` ships: `chat_template.jinja`, or the
/// `chat_template` string of its `tokenizer_config.json`.
fn shipped_chat_template(source: &Source) -> Option<String> {
    if source.path.is_file() {
        return None;
    }
    if let Ok(text) = std::fs::read_to_string(source.path.join("chat_template.jinja")) {
        return Some(text);
    }
    let config = std::fs::read_to_string(source.path.join("tokenizer_config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_str(&config).ok()?;
    config
        .get("chat_template")
        .and_then(|t| t.as_str())
        .map(str::to_string)
}

fn refuse_a_source_no_deployment_in_this_build_claims(checkpoint: &Path) -> anyhow::Error {
    anyhow!(
        "{}: no deployment this build ships claims this checkpoint, so nothing here can say \
         what its planes are. The import performs a deployment's whole landing, so the artifact \
         would hold the source's own tensors under the source's own names — a file that \
         converts, verifies and opens, and that no boot on any box with this catalog can \
         load. `ztensor families` lists supported architectures.",
        crate::ui::short_path(checkpoint),
    )
}

pub fn parse_platform(word: &str) -> Result<Platform> {
    match word.trim().to_ascii_lowercase().as_str() {
        "cuda" | "rocm" | "cpu" => Ok(Platform::Cuda),
        "metal" => Ok(Platform::Metal),
        "vulkan" => Ok(Platform::Vulkan),
        "wgpu" => Ok(Platform::Wgpu),
        "xla" => Ok(Platform::Xla),
        "cerebras" => Ok(Platform::Cerebras),
        other => bail!(
            "unknown platform `{other}`; expected one of: cuda, rocm, metal, vulkan, wgpu, xla, cerebras"
        ),
    }
}

#[must_use]
pub fn default_host_platform() -> Platform {
    if cfg!(target_vendor = "apple") {
        Platform::Metal
    } else {
        Platform::Cuda
    }
}

/// Resolves the backend [`Platform`] an artifact is written for according to [`PlatformChoice`].
pub fn resolve_platform(choice: &PlatformChoice) -> Result<Platform> {
    match choice {
        PlatformChoice::Auto => Ok(default_host_platform()),
        PlatformChoice::Explicit(platform) => Ok(*platform),
        PlatformChoice::ConfigFile { path } => {
            let doc = std::fs::read_to_string(path)
                .map_err(|why| anyhow!("cannot read config {}: {why}", path.display()))?;
            Ok(configured_platform(&doc)
                .with_context(|| format!("the config at {}", path.display()))?
                .unwrap_or_else(default_host_platform))
        }
    }
}

fn configured_platform(doc: &str) -> Result<Option<Platform>> {
    let file: toml::Value = toml::from_str(doc).context("the config is not TOML")?;
    let Some(kind) = file
        .get("engine")
        .and_then(|e| e.get("type"))
        .and_then(toml::Value::as_str)
    else {
        return Ok(None);
    };
    parse_platform(kind).map(Some)
}

fn decodes_a_packed_plane(expr: &Expr, checkpoint: &Metadata, contract: &ModelContract) -> bool {
    let mut decodes = false;
    expr.visit(&mut |node| {
        let operand = match node {
            Expr::Cast {
                src,
                to: Encoding::Raw(_),
                ..
            } => src,
            Expr::Scale {
                src,
                factor: ScaleFactor::PerBlock { .. },
            } => src,
            Expr::Bias {
                src,
                by: BiasBy::PerBlock { .. },
            } => src,
            _ => return,
        };
        match yields(operand, checkpoint, contract) {
            Some(Encoding::Raw(_)) => {}
            // A self-contained block (K-quants, PTQ1_0) carries its own
            // factors and decodes on its own: Bonsai's ternary token table is
            // gathered whole, so it lands decoded beside layers kept as stored.
            Some(Encoding::Quant(spec)) if spec.scheme.is_self_contained() => {}
            _ => decodes = true,
        }
    });
    decodes
}

fn yields<'a>(
    expr: &'a Expr,
    checkpoint: &'a Metadata,
    contract: &'a ModelContract,
) -> Option<&'a Encoding> {
    match expr {
        Expr::Src(name) => checkpoint.tensor_by_name(name).map(|held| &held.encoding),
        Expr::Out(name) => contract
            .tensors
            .iter()
            .find(|declared| declared.name == *name)
            .map(|declared| &declared.encoding),
        Expr::Fill { ty, .. } | Expr::Const { ty, .. } => Some(&ty.encoding),
        Expr::Cast { to, .. } => Some(to),
        Expr::Sum { .. } => Some(&Encoding::Raw(DType::F32)),
        Expr::Transmute { to, .. } | Expr::Repack { to, .. } => Some(&to.encoding),
        Expr::Slice { src, .. }
        | Expr::Stride { src, .. }
        | Expr::Gather { src, .. }
        | Expr::Shard { src, .. }
        | Expr::Experts { src, .. }
        | Expr::Select { src, .. }
        | Expr::Scale { src, .. }
        | Expr::Unary { src, .. }
        | Expr::Bias { src, .. } => yields(src, checkpoint, contract),
        Expr::Concat { parts, .. } => parts
            .first()
            .and_then(|leg| yields(leg, checkpoint, contract)),
        Expr::SrcIndexed(_) => None,
    }
}

pub(crate) fn carry_config(source: &Source) -> Result<Option<Vec<u8>>> {
    if source.path.is_file() {
        return Ok(None);
    }
    let candidates: [&str; 3] = if checkpoint::file::diffusers::is_pipeline(&source.path) {
        [
            checkpoint::file::diffusers::PIPELINE_INDEX,
            checkpoint::file::diffusers::MODULAR_PIPELINE_INDEX,
            "config.json",
        ]
    } else {
        [
            "config.json",
            checkpoint::file::diffusers::PIPELINE_INDEX,
            checkpoint::file::diffusers::MODULAR_PIPELINE_INDEX,
        ]
    };
    for name in candidates {
        let path = source.path.join(name);
        if !path.exists() {
            continue;
        }
        let raw =
            std::fs::read(&path).with_context(|| format!("cannot read {}", path.display()))?;
        if let Err(err) = serde_json::from_slice::<serde_json::Value>(&raw) {
            // Python's json writes `Infinity` and `NaN` bare; the carried
            // config is spelled as JSON reads it.
            let text = String::from_utf8_lossy(&raw);
            let spelled = checkpoint::file::snapshot::python_literals(&text);
            serde_json::from_str::<serde_json::Value>(&spelled)
                .map_err(|_| anyhow!("cannot parse {}: {err}", path.display()))?;
            return Ok(Some(spelled.into_bytes()));
        }
        return Ok(Some(raw));
    }
    Ok(None)
}

pub(crate) fn carry_component_configs(source: &Source) -> Result<Vec<(String, Vec<u8>)>> {
    if !checkpoint::file::diffusers::is_pipeline(&source.path) {
        return Ok(Vec::new());
    }
    Ok(checkpoint::file::diffusers::configs(&source.path)
        .map_err(|err| anyhow!("cannot read {}: {err}", source.path.display()))?
        .into_iter()
        .filter(|(folder, _)| !folder.is_empty())
        .collect())
}

fn component_config_object(folder: &str) -> String {
    let root = CONFIG_OBJECT.strip_suffix("/config").unwrap_or("model");
    format!("{root}/{folder}/config")
}

fn report_pipeline(path: &Path) -> Result<()> {
    use checkpoint::file::diffusers;

    if !diffusers::is_pipeline(path) {
        return Ok(());
    }
    let components = diffusers::components(path)
        .map_err(|err| anyhow!("cannot read {}: {err}", path.display()))?;
    eprintln!(
        "convert: {} is a diffusers pipeline of {} component(s)",
        crate::ui::short_path(path),
        components.len()
    );
    for component in &components {
        let bytes: u64 = component
            .weights
            .iter()
            .filter_map(|file| std::fs::metadata(file).ok())
            .map(|meta| meta.len())
            .sum();
        eprintln!(
            "convert:   {:<16} -> `{}` {} file(s), {} ({} {})",
            component.folder,
            component.prefix,
            component.weights.len(),
            crate::ui::bytes(bytes),
            component.library,
            component.class,
        );
    }
    for bundle in bundles_beside(path) {
        eprintln!(
            "convert:   {bundle} sits beside them and is NOT read: a pipeline's \
             weights are its components, and a single-file bundle is the same \
             weights again for another tool"
        );
    }
    Ok(())
}

fn bundles_beside(path: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let mut found: Vec<String> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == "safetensors"))
        .filter_map(|path| Some(path.file_name()?.to_string_lossy().into_owned()))
        .collect();
    found.sort();
    found
}

/// The tokenizers an artifact of `deployment` carries, each with the name
/// its objects go under: those its program states, all of them, or the one
/// an older package finds beside the weights.
fn compile_tokenizers(
    source: &Source,
    deployment: &str,
) -> Result<Vec<(String, tokenizer::canonical::CanonicalTokenizer)>> {
    let target = runtime::engine::load::deployment(deployment)?;
    if let Some(served) = target.program()
        && !served.program.tokenizers().is_empty()
    {
        return runtime::model::tokenizers::compiled(&served.program, &source.path).with_context(
            || {
                format!(
                    "{}: the artifact is not written, because one without a working tokenizer \
                     cannot serve",
                    source.name
                )
            },
        );
    }
    let one = compile_tokenizer(source)?;
    Ok(one
        .map(|one| ("tokenizer".to_string(), one))
        .into_iter()
        .collect())
}

fn compile_tokenizer(source: &Source) -> Result<Option<tokenizer::canonical::CanonicalTokenizer>> {
    let read = runtime::model::tokenizers::unstated(&source.path).map_err(|err| {
        anyhow!(
            "{err:#}\n\
             pie compiles every tokenizer into one of a small number of modern \
             pipelines, and this one is outside that set. The artifact is not \
             written, because one without a working tokenizer cannot serve."
        )
    })?;
    if let Some(why) = &read.unread {
        eprintln!("convert: WARNING - {why}");
    }
    let Some((tokenizer, from)) = read.found else {
        return Ok(None);
    };
    eprintln!("convert: the tokenizer is read from {}", from.display());
    (tokenizer.to_canonical().map(Some))
        .map_err(|err| anyhow!("cannot serialize {}: {err:#}", from.display()))
}

fn staleness(
    artifact: &Path,
    platform: Platform,
    source: &str,
    asked: Option<&str>,
) -> Option<String> {
    let stamp = match checkpoint::file::serve::stamp_of(artifact) {
        Ok(Some(stamp)) => stamp,
        Ok(None) => return Some("it carries no serving stamp".to_string()),
        Err(err) => return Some(format!("its serving stamp does not read back: {err}")),
    };
    if stamp.deployment.is_empty() {
        return Some(format!(
            "it was imported to a target of the entry `{}`, which its stamp does not record",
            stamp.package
        ));
    }
    if let Some(asked) = asked.filter(|asked| *asked != stamp.deployment) {
        return Some(format!(
            "it serves `{}` and `--deployment {asked}` was asked for",
            stamp.deployment
        ));
    }
    let wanted = match stamp_of_deployment(&stamp.deployment, platform) {
        Ok(wanted) => wanted,
        Err(_) => {
            return Some(format!(
                "this build ships no deployment named `{}`",
                stamp.deployment
            ));
        }
    };
    if stamp.package != wanted.package {
        return Some(format!(
            "it was imported with the package `{}` and `{}` holds that deployment now",
            stamp.package, wanted.package
        ));
    }
    if stamp.package_digest != wanted.package_digest {
        return Some(format!(
            "the package `{}` changed since it was imported",
            stamp.package
        ));
    }
    if let Err(mismatch) = stamp.check(&wanted) {
        return Some(mismatch.to_string());
    }
    let attributes = match checkpoint::file::zt::read_attributes(artifact) {
        Ok(attributes) => attributes,
        Err(err) => return Some(format!("cannot read its provenance: {err}")),
    };
    match attributes.get(SOURCE_KEY) {
        None => Some("it records no source".to_string()),
        Some(recorded) if recorded != source => {
            Some(format!("the source changed: {recorded} → {source}"))
        }
        Some(_) => None,
    }
}

enum From<'a> {
    Decoded(&'a TensorDecl),
    Copy(&'a Copy<'a>),
    Meta(&'a [u8]),
}

struct Group {
    object: String,
    planes: Vec<String>,
    tiled: bool,
}

/// What each plane the trace reads stands for in its weight: the weight's
/// format by its dtype's spelling, and the plane's role in it. A companion
/// plane a trace also reads as a param of its own keeps its role.
fn planes_of(
    trace: &runtime::engine::load::Trace,
) -> BTreeMap<String, ztensor::format::plane_of::PlaneOf> {
    use ztensor::format::plane_of::{PlaneOf, Role};
    let mut planes = BTreeMap::new();
    let of = |param: &poem::Param, role| PlaneOf {
        format: param.weight_format().spelling().to_string(),
        role,
    };
    for param in &trace.params {
        for (name, role) in [
            (poem::scales_name(&param.name), Role::Scales),
            (poem::biases_name(&param.name), Role::Biases),
            (poem::global_scales_name(&param.name), Role::GlobalScales),
            (poem::input_scales_name(&param.name), Role::InputScales),
        ] {
            planes.insert(name, of(param, role));
        }
    }
    for param in &trace.params {
        planes
            .entry(param.name.clone())
            .or_insert_with(|| of(param, Role::Codes));
    }
    planes
}

fn groups_of(plan: &LoadPlan, trace: &runtime::engine::load::Trace) -> Result<Vec<Group>> {
    let name_of = |id: TensorId| {
        plan.tensors
            .get(id.0 as usize)
            .filter(|decl| decl.id == id)
            .or_else(|| plan.tensors.iter().find(|decl| decl.id == id))
            .map(|decl| decl.name.clone())
            .ok_or_else(|| {
                anyhow!(
                    "the plan attaches tensor {} and declares no such tensor",
                    id.0
                )
            })
    };
    let mut groups = Vec::with_capacity(plan.attachments.len());
    for attachment in &plan.attachments {
        let object = name_of(attachment.tensor)?;
        let mut planes = vec![object.clone(), name_of(attachment.scale_tensor)?];
        if let Some(zero) = attachment.zero_point_tensor {
            planes.push(name_of(zero)?);
        }
        let tiled = trace.params.iter().any(|param| {
            param.name == object && param.dtype == checkpoint::types::DType::U4g64tiled
        });
        groups.push(Group {
            object,
            planes,
            tiled,
        });
    }
    Ok(groups)
}

fn publish_order(plan: &LoadPlan) -> Vec<&str> {
    plan.schedule
        .iter()
        .filter_map(|id| match plan.instrs.get(id.0 as usize) {
            Some(StorageInstr::Finalize { id: at, name, .. }) if at == id => Some(name.as_str()),
            _ => None,
        })
        .collect()
}

fn merge_order<'a>(
    plan: Option<&'a LoadPlan>,
    copies: &'a [Copy<'a>],
    meta: &'a [(String, Vec<u8>)],
    ranked: Option<&[String]>,
    groups: &[Group],
) -> Vec<(&'a str, From<'a>)> {
    let mut entries: Vec<(&'a str, From<'a>)> = Vec::new();
    if let Some(plan) = plan {
        for decl in plan
            .tensors
            .iter()
            .filter(|decl| decl.visibility.is_public())
        {
            entries.push((&decl.name, From::Decoded(decl)));
        }
    }
    for copy in copies {
        entries.push((&copy.decl.name, From::Copy(copy)));
    }
    for (name, bytes) in meta {
        entries.push((name.as_str(), From::Meta(bytes)));
    }
    let rank: BTreeMap<&str, usize> = ranked
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at))
        .collect();
    let member: BTreeMap<&str, (&str, usize)> = groups
        .iter()
        .flat_map(|group| {
            group
                .planes
                .iter()
                .enumerate()
                .map(|(at, plane)| (plane.as_str(), (group.object.as_str(), at)))
        })
        .collect();
    entries.sort_by_key(|(name, _)| {
        let (head, at) = member.get(name).copied().unwrap_or((name, 0));
        (rank.get(head).copied().unwrap_or(usize::MAX), head, at)
    });
    entries
}

#[allow(clippy::too_many_arguments)]
fn write_artifact<'a>(
    writer: &mut Writer,
    entries: &[(&'a str, From<'a>)],
    plan: Option<&'a LoadPlan>,
    base: &Path,
    spool: Option<&'a mut Spool>,
    progress: &mut dyn Observer,
    decode_bytes: u64,
    copy_bytes: u64,
    consume: Option<&SourceLedger>,
) -> Result<u64> {
    let chunks = plan_chunks(entries);
    let lane_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(chunks.len().max(1));
    let decode_read = std::sync::atomic::AtomicU64::new(match spool {
        Some(_) => decode_bytes,
        None => 0,
    });
    std::thread::scope(|scope| {
        let mut decoded = match (plan, spool) {
            (Some(plan), None) => {
                let (to, from) = std::sync::mpsc::sync_channel(1);
                let decode_read = &decode_read;
                scope.spawn(move || {
                    decode_into(plan, base, &to, consume, &|read, _total| {
                        decode_read.store(read, std::sync::atomic::Ordering::Relaxed);
                    })
                });
                let asked = entries
                    .iter()
                    .filter(|(_, from)| matches!(from, From::Decoded(_)))
                    .map(|(name, _)| (*name).to_string())
                    .collect();
                Decoded::Streamed { from, asked }
            }
            (_, Some(spool)) => Decoded::Spooled(spool),
            (None, None) => Decoded::Nothing,
        };
        let mut lanes = Vec::with_capacity(lane_count);
        for lane in 0..lane_count {
            let (filled, take_filled) = std::sync::mpsc::sync_channel(DEPTH);
            let (recycle, take_recycled) = std::sync::mpsc::sync_channel(DEPTH);
            for _ in 0..DEPTH {
                let _ = recycle.send(vec![0u8; CHUNK as usize]);
            }
            let chunks = &chunks;
            scope.spawn(move || {
                read_lane(chunks, lane, lane_count, consume, &filled, &take_recycled)
            });
            lanes.push((take_filled, recycle));
        }
        let outcome = merge_entries(
            writer,
            entries,
            &chunks,
            &mut decoded,
            &lanes,
            progress,
            &decode_read,
            decode_bytes,
            copy_bytes,
        );
        drop(lanes);
        drop(decoded);
        outcome
    })
}

const CHUNK: u64 = 16 << 20;

const DEPTH: usize = 4;

type Lane = (
    std::sync::mpsc::Receiver<std::io::Result<Vec<u8>>>,
    std::sync::mpsc::SyncSender<Vec<u8>>,
);

#[allow(clippy::too_many_arguments)]
fn merge_entries(
    writer: &mut Writer,
    entries: &[(&str, From<'_>)],
    chunks: &[Chunk<'_>],
    decoded: &mut Decoded<'_>,
    lanes: &[Lane],
    progress: &mut dyn Observer,
    decode_read: &std::sync::atomic::AtomicU64,
    decode_bytes: u64,
    copy_bytes: u64,
) -> Result<u64> {
    let mut copied = 0u64;
    let mut written_bytes = 0u64;
    let mut next = 0usize;
    for (name, entry) in entries {
        match entry {
            From::Decoded(decl) => {
                let bytes = decoded.take(name)?;
                writer
                    .add_tensor(decl, &bytes)
                    .map_err(|err| anyhow!("cannot write '{name}': {err}"))?;
                written_bytes += bytes.len() as u64;
                progress.on_convert_progress(&Progress {
                    read_bytes: decode_read.load(std::sync::atomic::Ordering::Relaxed) + copied,
                    total_read_bytes: decode_bytes + copy_bytes,
                    finalized: Some(name),
                });
            }
            From::Meta(bytes) => {
                let path = name
                    .strip_prefix(checkpoint::file::meta::META_PREFIX)
                    .expect("metadata entries carry the namespace prefix");
                writer
                    .add_meta(path, bytes)
                    .map_err(|err| anyhow!("cannot write '{name}': {err}"))?;
                written_bytes += bytes.len() as u64;
            }
            From::Copy(copy) => {
                writer
                    .begin_tensor(copy.decl, copy.raw.span_bytes)
                    .map_err(|err| anyhow!("cannot write '{name}': {err}"))?;
                let mut remaining = copy.raw.span_bytes;
                while remaining > 0 {
                    let (filled, recycle) = &lanes[next % lanes.len()];
                    let buffer = filled
                        .recv()
                        .map_err(|_| anyhow!("a reader stopped before '{name}'"))?
                        .with_context(|| format!("cannot read '{name}' from {}", copy.path))?;
                    let take = chunks[next].len;
                    next += 1;
                    writer
                        .write(&buffer[..take])
                        .map_err(|err| anyhow!("cannot write '{name}': {err}"))?;
                    let _ = recycle.send(buffer);
                    remaining -= take as u64;
                    copied += take as u64;
                    progress.on_convert_progress(&Progress {
                        read_bytes: decode_read.load(std::sync::atomic::Ordering::Relaxed) + copied,
                        total_read_bytes: decode_bytes + copy_bytes,
                        finalized: Some(name),
                    });
                }
                writer
                    .end_tensor()
                    .map_err(|err| anyhow!("cannot write '{name}': {err}"))?;
                written_bytes += copy.raw.span_bytes;
            }
        }
    }
    progress.on_convert_finish();
    Ok(written_bytes)
}

struct Chunk<'a> {
    path: &'a str,
    offset: u64,
    len: usize,
}

fn plan_chunks<'a>(entries: &[(&str, From<'a>)]) -> Vec<Chunk<'a>> {
    let mut chunks = Vec::new();
    for (_, entry) in entries {
        let From::Copy(copy) = entry else {
            continue;
        };
        let mut offset = copy.raw.file_offset;
        let mut remaining = copy.raw.span_bytes;
        while remaining > 0 {
            let len = remaining.min(CHUNK);
            chunks.push(Chunk {
                path: copy.path,
                offset,
                len: len as usize,
            });
            offset += len;
            remaining -= len;
        }
    }
    chunks
}

fn read_lane(
    chunks: &[Chunk<'_>],
    lane: usize,
    lane_count: usize,
    consume: Option<&SourceLedger>,
    filled: &std::sync::mpsc::SyncSender<std::io::Result<Vec<u8>>>,
    recycled: &std::sync::mpsc::Receiver<Vec<u8>>,
) {
    let mut open: std::collections::HashMap<&str, std::fs::File> = std::collections::HashMap::new();
    for chunk in chunks.iter().skip(lane).step_by(lane_count) {
        let Ok(mut buffer) = recycled.recv() else {
            return;
        };
        let read = read_chunk(&mut open, chunk, &mut buffer, consume);
        if filled.send(read.map(|()| buffer)).is_err() {
            return;
        }
    }
}

fn read_chunk<'a>(
    open: &mut std::collections::HashMap<&'a str, std::fs::File>,
    chunk: &Chunk<'a>,
    buffer: &mut [u8],
    consume: Option<&SourceLedger>,
) -> std::io::Result<()> {
    let file = match open.entry(chunk.path) {
        std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
        std::collections::hash_map::Entry::Vacant(slot) => slot.insert(
            std::fs::OpenOptions::new()
                .read(true)
                .write(consume.is_some())
                .open(chunk.path)?,
        ),
    };
    read_exact_at(file, &mut buffer[..chunk.len], chunk.offset)?;
    if let Some(ledger) = consume
        && ledger.last_read(Path::new(chunk.path), chunk.offset, chunk.len as u64)
    {
        release(file, chunk.offset, chunk.len as u64);
    }
    Ok(())
}

enum Decoded<'a> {
    Streamed {
        from: std::sync::mpsc::Receiver<std::result::Result<(String, Vec<u8>), String>>,
        asked: BTreeSet<String>,
    },
    Spooled(&'a mut Spool),
    Nothing,
}

impl Decoded<'_> {
    fn take(&mut self, name: &str) -> Result<Vec<u8>> {
        match self {
            Self::Streamed { from, asked } => loop {
                let (produced, bytes) = from
                    .recv()
                    .map_err(|_| anyhow!("the decode stopped before '{name}'"))?
                    .map_err(|err| anyhow!("decoding failed: {err}"))?;
                if produced == name {
                    break Ok(bytes);
                }
                if asked.contains(&produced) {
                    break Err(anyhow!(
                        "the decode produced '{produced}' where the artifact wants '{name}', \
                         so its schedule is not the artifact's order"
                    ));
                }
            },
            Self::Spooled(spool) => spool.read(name),
            Self::Nothing => bail!("'{name}' decodes, but no decode ran"),
        }
    }
}

fn decode_into(
    plan: &checkpoint::plan::LoadPlan,
    base: &Path,
    to: &std::sync::mpsc::SyncSender<std::result::Result<(String, Vec<u8>), String>>,
    consume: Option<&SourceLedger>,
    watch: &(dyn Fn(u64, u64) + Sync),
) {
    let mut sink = Handoff { to };
    let mut execution = checkpoint::executor::Execution::new(plan, base)
        .streaming()
        .sink(&mut sink);
    if let Some(ledger) = consume {
        execution = execution.consuming(ledger);
    }
    let outcome = execution
        .progress(&mut |progress| watch(progress.read_bytes, progress.total_read_bytes))
        .run();
    if let Err(err) = outcome {
        let _ = to.send(Err(err.to_string()));
    }
}

struct Handoff<'a> {
    to: &'a std::sync::mpsc::SyncSender<std::result::Result<(String, Vec<u8>), String>>,
}

impl TensorSink for Handoff<'_> {
    fn publish(
        &mut self,
        name: &str,
        bytes: &[u8],
    ) -> std::result::Result<(), checkpoint::error::Error> {
        self.to
            .send(Ok((name.to_string(), bytes.to_vec())))
            .map_err(|_| {
                checkpoint::error::Error::Checkpoint(format!(
                    "the artifact writer stopped before '{name}'"
                ))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An artifact is for the engine the config boots, not this build's
    /// first: a wgpu deployment in a build with Vulkan too imports for wgpu.
    #[test]
    fn the_config_engine_names_the_artifact_backend() {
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

    #[test]
    fn import_every_case() {
        a_banks_planes_publish_in_schedule_order_not_declaration_order();
        the_dry_run_states_one_checkpoint_of_peak_when_the_decode_releases();
        relative_directory_takes_its_canonical_folder_name();
        #[cfg(unix)]
        a_destination_that_is_the_source_is_recognized_through_a_symlink();
        #[cfg(unix)]
        remove_cache_file_never_deletes_symlink_target();
        an_unknown_deployment_name_is_refused_with_the_catalog();
        a_deployment_that_does_not_read_the_checkpoint_refuses_by_name();
        the_chosen_row_is_in_the_filename_the_dry_run_reports();
        two_imports_beside_one_output_spool_apart();
        a_consumed_source_leaves_no_index_over_its_shards();
        import_never_deletes_or_consumes_source_without_explicit_flag();
        what_imports_a_checkpoint_is_said_in_one_line();
        codes_landing_as_wider_floats_are_counted_with_what_they_add();
    }

    fn what_imports_a_checkpoint_is_said_in_one_line() {
        let package = runtime::engine::load::deployment("gemma4-e4b-vision-bf16-kv-bf16").unwrap();
        let said = picked_line("gemma", &package, "named by --deployment");
        assert!(
            said.starts_with("gemma: imported by the older package `")
                && said.contains("as `gemma4-e4b-vision-bf16-kv-bf16` (parts vision")
                && said.ends_with(", named by --deployment")
                && !said.contains('\n'),
            "{said}"
        );
        let entry = runtime::catalog::Deployment::of_target(
            runtime::catalog::open_spec("qwen35_d0p8b").unwrap(),
            poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
        )
        .unwrap();
        let said = picked_line("qwen", &entry, "identified by its weights");
        assert!(
            said.starts_with("qwen: imported by the model entry `qwen35_d0p8b"),
            "{said}"
        );
    }

    /// Six-bit codes decoded to bf16 through a plane between; a plane kept as
    /// codes, and one stored as floats, add nothing.
    fn codes_landing_as_wider_floats_are_counted_with_what_they_add() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.zt");
        let mut writer = ztensor::Writer::create(&path).unwrap();
        for (name, shape, leaf, bytes) in [
            ("kept", vec![64u64, 32], ztensor::Leaf::U32, 64 * 32 * 4),
            ("norm", vec![64], ztensor::Leaf::BF16, 64 * 2),
            ("table", vec![64, 48], ztensor::Leaf::U32, 64 * 48 * 4),
            ("table.scales", vec![64, 4], ztensor::Leaf::BF16, 64 * 4 * 2),
        ] {
            writer.add(name, shape, leaf, &vec![0u8; bytes]).unwrap();
        }
        writer.finish().unwrap();
        let metadata = runtime::engine::load::checkpoint_metadata(&path).unwrap();
        let bf16 = Encoding::Raw(DType::Bf16);
        let between = TensorContract::new(
            "between",
            Expr::src("table".to_string()).scale_per_block(Expr::src("table.scales".to_string())),
            vec![64, 256],
            bf16.clone(),
        )
        .internal();
        let mut contract = ModelContract {
            alignment: 64,
            tensors: vec![
                TensorContract::new(
                    "kept",
                    Expr::src("kept".to_string()),
                    vec![64, 32],
                    Encoding::Raw(DType::U32),
                ),
                TensorContract::new(
                    "norm",
                    Expr::src("norm".to_string()),
                    vec![64],
                    bf16.clone(),
                ),
            ],
            groups: Vec::new(),
        };
        assert_eq!(Widened::over(&contract, &metadata), None);
        contract.tensors.push(between);
        contract.tensors.push(TensorContract::new(
            "table",
            Expr::out("between".to_string()),
            vec![64, 256],
            bf16,
        ));
        let widened = Widened::over(&contract, &metadata).unwrap();
        assert_eq!(
            widened,
            Widened {
                weights: 1,
                added: 64 * 256 * 2 - (64 * 48 * 4 + 64 * 4 * 2),
            }
        );
    }

    fn import_never_deletes_or_consumes_source_without_explicit_flag() {
        let base_args =
            |delete_source: bool, consume_source: bool, keep_source: bool| ImportOptions {
                source: "/tmp/local-model".to_string(),
                delete_source,
                consume_source,
                keep_source,
                ..ImportOptions::default()
            };
        assert!(
            !should_consume_source(&base_args(false, false, false)),
            "default import must never consume or delete a local source"
        );
        // `--delete-source` deletes only after verification, never via hole-punching consume.
        assert!(!should_consume_source(&base_args(true, false, false)));
        // `--consume-source` opts in explicitly unless `--keep-source` is set.
        assert!(should_consume_source(&base_args(false, true, false)));
        assert!(!should_consume_source(&base_args(false, true, true)));

        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        std::fs::write(&shard, b"precious-weights").unwrap();
        let args = base_args(false, false, false);
        let consumed = should_consume_source(&args);
        assert!(!consumed);
        assert_eq!(std::fs::read(&shard).unwrap(), b"precious-weights");
    }

    fn a_consumed_source_leaves_no_index_over_its_shards() {
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("snapshot");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(snapshot.join("model.safetensors.index.json"), b"{}").unwrap();
        let shard = snapshot.join("model-00001.safetensors");
        std::fs::write(&shard, b"").unwrap();
        // A drafter head is overlaid from a spool the import already released.
        let released = dir.path().join("archive.aux.zt");
        remove_files_and_indexes([shard.as_path(), released.as_path()]).unwrap();
        assert!(
            std::fs::read_dir(&snapshot).unwrap().next().is_none(),
            "the snapshot keeps an index over shards that are gone"
        );
    }

    fn two_imports_beside_one_output_spool_apart() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("archive.zt");
        let mut first = Spool::create(&out).unwrap();
        first.publish("plane", b"first").unwrap();
        let mut second = Spool::create(&out).unwrap();
        second.publish("plane", b"other").unwrap();
        assert_eq!(second.read("plane").unwrap(), b"other");
        assert_eq!(
            first.read("plane").unwrap(),
            b"first",
            "a second import beside the same output neither truncates this one's spool \
             nor punches holes through what it has yet to read back"
        );
        let spools = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".spool"))
            .count();
        assert_eq!(
            spools, 2,
            "each import spools beside the output under its own name"
        );
        drop((first, second));
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            0,
            "and takes its spool with it"
        );
    }

    fn a_banks_planes_publish_in_schedule_order_not_declaration_order() {
        use checkpoint::types::{BufferId, DType, InstrId};

        let decl = |at: u32, name: &str| TensorDecl {
            id: TensorId(at),
            name: name.to_string(),
            shape: vec![4, 4],
            encoding: Encoding::Raw(DType::Bf16),
            alignment: 64,
            visibility: Visibility::Public,
        };
        let finalize = |at: u32, name: &str| StorageInstr::Finalize {
            id: InstrId(at),
            tensor: BufferId(at),
            name: name.to_string(),
        };
        let plan = LoadPlan {
            target: decode_target(),
            passes: Vec::new(),
            files: Vec::new(),
            sources: Vec::new(),
            tensors: vec![decl(0, "w"), decl(1, "w.scales"), decl(2, "w.biases")],
            buffers: Vec::new(),
            instrs: vec![
                finalize(0, "w.scales"),
                finalize(1, "w.biases"),
                finalize(2, "w"),
            ],
            schedule: vec![InstrId(0), InstrId(1), InstrId(2)],
            memory: checkpoint::plan::MemoryPlan::default(),
            attachments: Vec::new(),
            groups: Vec::new(),
        };

        assert_eq!(publish_order(&plan), ["w.scales", "w.biases", "w"]);
        let declared: Vec<&str> = plan.tensors.iter().map(|d| d.name.as_str()).collect();
        assert_ne!(
            publish_order(&plan),
            declared,
            "the declarations are exactly what this gate must NOT be read off"
        );
    }

    fn the_dry_run_states_one_checkpoint_of_peak_when_the_decode_releases() {
        let source = 96_520_617_030u64;
        let decode = 96_282_000_000u64;
        let copy = 245_366_784u64;

        let before = peak_disk(source, decode, copy, false);
        assert_eq!(before, source + decode + copy);
        assert_eq!(crate::ui::bytes(before), "180GiB");

        let after = peak_disk(source, decode, copy, true);
        assert_eq!(after, decode + copy);
        assert!(
            after > source,
            "the artifact is the larger copy on this one"
        );
        assert_eq!(crate::ui::bytes(after), "89.9GiB");
        assert!(
            before > 2 * after - (1 << 30),
            "the flag has to be worth about half: {before} before, {after} after"
        );

        let said = peak_sentence(source, decode, copy, true, true);
        assert!(
            said.contains("peak use is about 89.9GiB, where holding both at once would be 180GiB."),
            "the dry run has to print the peak it computed, and printed: {said}"
        );
        assert!(
            said.contains("`--consume-source` releases each source range as it is read"),
            "and has to say what makes the difference, so an operator can tell \
             whether it applies to them: {said}"
        );
        assert!(
            said.contains("schedule is NOT ascending")
                && said.contains("the spool itself adds nothing"),
            "a spooled import sits at its peak for two passes and the line says so: {said}"
        );

        let unconsumed = peak_sentence(source, decode, copy, true, false);
        assert!(
            unconsumed.contains("about 180GiB in all")
                && unconsumed.contains("down to about 89.9GiB"),
            "{unconsumed}"
        );
    }

    fn relative_directory_takes_its_canonical_folder_name() {
        let dir = tempfile::tempdir().unwrap();
        let named = dir.path().join("Qwen3-0.6B");
        std::fs::create_dir_all(&named).unwrap();
        let through_dot = named.join(".");
        let resolved = resolve_source(&through_dot.to_string_lossy()).unwrap();
        assert_eq!(resolved.name, "Qwen3-0.6B");
    }

    #[cfg(unix)]
    fn remove_cache_file_never_deletes_symlink_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("shared-blob.safetensors");
        std::fs::write(&target, b"precious").unwrap();
        let link = dir.path().join("model.safetensors");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        remove_cache_file(&link).unwrap();
        assert!(!link.exists());
        assert_eq!(std::fs::read(&target).unwrap(), b"precious");
    }

    #[cfg(unix)]
    fn a_destination_that_is_the_source_is_recognized_through_a_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("archive.zt");
        std::fs::write(&real, b"weights").unwrap();
        let link = dir.path().join("alias.zt");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        assert!(same_file(&real, &real));
        assert!(same_file(&link, &real), "a symlink is not a second file");
        assert!(same_file(&dir.path().join("./archive.zt"), &real));
        assert!(!same_file(&dir.path().join("other.zt"), &real));
        assert!(!same_file(&dir.path().join("nowhere.zt"), &real));
    }

    fn an_unknown_deployment_name_is_refused_with_the_catalog() {
        let why = runtime::engine::load::deployment("gemma4-vision")
            .map(|_| ())
            .expect_err("no deployment carries that name")
            .to_string();
        assert!(why.contains("gemma4-vision"), "{why}");
        assert!(
            why.contains("gemma4-e4b-vision-bf16-kv-bf16"),
            "the refusal lists the deployments this build ships, which is how an \
             operator finds the one they meant: {why}"
        );
        let listed = runtime::engine::load::deployment("?")
            .map(|_| ())
            .expect_err("`?` is not a deployment")
            .to_string();
        assert!(
            listed.contains("gemma4-e4b-vision-bf16-kv-bf16"),
            "{listed}"
        );
    }

    fn a_deployment_that_does_not_read_the_checkpoint_refuses_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stranger.zt");
        let mut writer = ztensor::Writer::create(&path).unwrap();
        writer
            .add(
                "a.tensor.no.model.in.this.catalog.reads",
                vec![1u64],
                ztensor::Leaf::U8,
                &[0u8],
            )
            .unwrap();
        writer.finish().unwrap();

        let source = ztensor::Source::open(&path).unwrap();
        let metadata = runtime::engine::load::checkpoint_metadata(&path).unwrap();
        let asked = "gemma4-e4b-vision-bf16-kv-bf16";

        assert!(
            choose_deployment(None, &source, &metadata, Platform::Vulkan, &path).is_err(),
            "a checkpoint of one stranger is claimed by no deployment"
        );

        let why = format!(
            "{:#}",
            choose_deployment(Some(asked), &source, &metadata, Platform::Vulkan, &path)
                .expect_err("the named deployment does not read this checkpoint")
        );
        assert!(
            why.contains(asked) && why.contains("--deployment"),
            "the refusal names the deployment that was asked for, and the flag that \
             asked for it: {why}"
        );
        assert!(
            why.contains("for no other"),
            "and says plainly that nothing fell back: {why}"
        );
    }

    fn the_chosen_row_is_in_the_filename_the_dry_run_reports() {
        let stamp = checkpoint::serving::Stamp::of("vulkan", "gemma4-e4b-vision-bf16-kv-bf16");
        let written = Path::new("/data/models/google--gemma-4-E4B-it/archive.zt");
        assert_eq!(
            specialized_path(written, "google--gemma-4-E4B-it", &stamp, None),
            Path::new(
                "/data/models/google--gemma-4-E4B-it/\
                 google--gemma-4-e4b-it.gemma4-e4b-vision-bf16-kv-bf16.vulkan.zt"
            ),
        );
        let text = checkpoint::serving::Stamp::of("vulkan", "gemma4-e4b-bf16-kv-bf16");
        assert_ne!(
            specialized_path(written, "google--gemma-4-E4B-it", &stamp, None),
            specialized_path(written, "google--gemma-4-E4B-it", &text, None),
        );
        let out = Path::new("/tmp/mine.zt");
        assert_eq!(specialized_path(out, "whatever", &stamp, Some(out)), out);
    }

    #[test]
    fn an_import_that_will_prepare_refuses_a_source_no_deployment_claims() {
        fn write_snapshot(dir: &Path, dtype: &str) {
            let (hidden, heads, kv_heads, head_dim, intermediate, vocab) =
                (64i64, 4i64, 2i64, 16i64, 96i64, 128i64);
            let mut tensors: Vec<(String, Vec<i64>)> = vec![
                ("model.embed_tokens.weight".into(), vec![vocab, hidden]),
                ("model.norm.weight".into(), vec![hidden]),
                ("lm_head.weight".into(), vec![vocab, hidden]),
            ];
            for layer in 0..2 {
                let p = format!("model.layers.{layer}");
                tensors.extend([
                    (format!("{p}.input_layernorm.weight"), vec![hidden]),
                    (
                        format!("{p}.self_attn.q_proj.weight"),
                        vec![heads * head_dim, hidden],
                    ),
                    (
                        format!("{p}.self_attn.k_proj.weight"),
                        vec![kv_heads * head_dim, hidden],
                    ),
                    (
                        format!("{p}.self_attn.v_proj.weight"),
                        vec![kv_heads * head_dim, hidden],
                    ),
                    (
                        format!("{p}.self_attn.o_proj.weight"),
                        vec![hidden, heads * head_dim],
                    ),
                    (format!("{p}.post_attention_layernorm.weight"), vec![hidden]),
                    (
                        format!("{p}.mlp.gate_proj.weight"),
                        vec![intermediate, hidden],
                    ),
                    (
                        format!("{p}.mlp.up_proj.weight"),
                        vec![intermediate, hidden],
                    ),
                    (
                        format!("{p}.mlp.down_proj.weight"),
                        vec![hidden, intermediate],
                    ),
                ]);
            }
            let width = match dtype {
                "BF16" | "F16" => 2u64,
                "F32" => 4u64,
                other => panic!("unsupported fixture dtype {other}"),
            };
            let mut header = String::from("{");
            let mut offset = 0u64;
            for (index, (name, shape)) in tensors.iter().enumerate() {
                let elements: i64 = shape.iter().product();
                let nbytes = elements as u64 * width;
                if index > 0 {
                    header.push(',');
                }
                let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
                header.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                    dims.join(","),
                    offset + nbytes
                ));
                offset += nbytes;
            }
            header.push('}');
            let mut file = Vec::with_capacity(8 + header.len() + offset as usize);
            file.extend_from_slice(&(header.len() as u64).to_le_bytes());
            file.extend_from_slice(header.as_bytes());
            file.extend(std::iter::repeat_n(0u8, offset as usize));
            std::fs::create_dir_all(dir).expect("create snapshot dir");
            std::fs::write(dir.join("model.safetensors"), file).expect("write snapshot");
            std::fs::write(
                dir.join("config.json"),
                r#"{"model_type":"llama3","architectures":["LlamaForCausalLM"],
                    "num_hidden_layers":2,"head_dim":16,"num_attention_heads":4,
                    "num_key_value_heads":2,"hidden_size":64,"vocab_size":128,
                    "intermediate_size":96,"max_position_embeddings":2048,
                    "rope_theta":10000.0,"rms_norm_eps":1e-6,
                    "tie_word_embeddings":false}"#,
            )
            .expect("write config");
        }

        let staging = tempfile::tempdir().expect("staging");
        write_snapshot(staging.path(), "F32");
        let store = tempfile::tempdir().expect("store");
        let artifact = store.path().join("converted.zt");

        let answered = run(
            ImportOptions {
                source: staging.path().to_string_lossy().into_owned(),
                deployment: None,
                out: Some(artifact.clone()),
                ..ImportOptions::default()
            },
            &mut NoopObserver,
        );
        let Err(why) = answered else {
            panic!("an import that will prepare wrote an artifact nothing in this build can serve");
        };
        let said = format!("{why:#}");
        for expected in ["no deployment this build ships claims", "ztensor families"] {
            assert!(
                said.contains(expected),
                "the refusal has to name the source, the fact and the fix; it said {said:?}"
            );
        }
        assert!(
            !artifact.exists(),
            "the refusal has to come before the write, not after it"
        );
    }

    /// A program imported to a target (`--spec`) writes an artifact its
    /// entry serves as stored: each object states its format, the stamp
    /// names the entry alone, and the import's own check is that round trip.
    /// Held by each test that imports a program: a process serves one.
    static SERVED: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A two-matrix program's entry, written in `home` with the libraries it
    /// loads.
    fn tiny_lm(home: &Path) -> PathBuf {
        let lib = home.join("lib");
        std::fs::create_dir_all(&lib).expect("lib");
        std::fs::write(
            lib.join("checkpoints.poem"),
            include_str!("../../../models/lib/checkpoints.poem"),
        )
        .expect("checkpoints.poem");
        std::fs::write(
            lib.join("codec.poem"),
            include_str!("../../../models/lib/codec.poem"),
        )
        .expect("codec.poem");
        let entry = home.join("tiny_lm.poem");
        std::fs::write(
            &entry,
            r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")

MODEL = model(
    struct(embed = embed(64, 16), head = linear(16, 64), layers = [1, 2, 3]),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");
        entry
    }

    /// A GGUF of `tiny_lm`'s two matrices, holding no tokenizer of its own.
    fn tiny_gguf(path: &Path) {
        let string = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        string(&mut out, "general.architecture");
        out.extend(8u32.to_le_bytes());
        string(&mut out, "tiny");
        for (at, name) in ["embed.weight", "head.weight"].into_iter().enumerate() {
            string(&mut out, name);
            out.extend(2u32.to_le_bytes());
            out.extend(16u64.to_le_bytes());
            out.extend(64u64.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend((at as u64 * 4096).to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(32) + 8192, 0);
        std::fs::write(path, out).expect("gguf");
    }

    #[test]
    fn a_lone_gguf_is_imported_with_the_tokenizer_beside_it() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let entry = tiny_lm(home.path());
        let folder = home.path().join("gguf");
        std::fs::create_dir(&folder).expect("folder");
        let gguf = folder.join("tiny.gguf");
        tiny_gguf(&gguf);
        let artifact = home.path().join("tiny.zt");
        let carried = || {
            let options = ImportOptions {
                source: gguf.to_string_lossy().into_owned(),
                spec: Some(SpecTarget {
                    entry: entry.to_string_lossy().into_owned(),
                    weights: None,
                    kv: None,
                    parts: Vec::new(),
                    drafter: None,
                }),
                out: Some(artifact.clone()),
                force: true,
                platform: PlatformChoice::Explicit(Platform::Cuda),
                ..ImportOptions::default()
            };
            run(options, &mut NoopObserver).unwrap_or_else(|why| panic!("{why:#}"));
            let written = checkpoint::file::read::parse_metadata(&artifact).expect("artifact");
            (written.meta_objects())
                .filter(|object| object.name.contains("/tokenizer/"))
                .count()
        };

        // None beside it: an artifact without one, and the folder named.
        assert_eq!(carried(), 0);
        let source = Source {
            path: gguf.clone(),
            name: "tiny".to_string(),
            origin: String::new(),
        };
        let why = no_tokenizer(&source);
        assert!(why.contains(&folder.display().to_string()), "{why}");

        // GPT-2's spelling of each byte: itself where it prints, else the
        // next character past the bytes.
        let mut past = 255;
        let atoms = (0..=255u8).enumerate().map(|(id, byte)| {
            let atom = match byte {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE.. => char::from(byte),
                _ => {
                    past += 1;
                    char::from_u32(past).expect("a character")
                }
            };
            (atom.to_string(), serde_json::json!(id))
        });
        let mut vocab: serde_json::Map<String, serde_json::Value> = atoms.collect();
        vocab.insert("ab".to_string(), serde_json::json!(256));
        let tokenizer = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": false, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": false, "use_regex": true},
            "model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]}
        });
        std::fs::write(folder.join("tokenizer.json"), tokenizer.to_string()).expect("tokenizer");
        assert_eq!(carried(), tokenizer::canonical::OBJECTS.len());
    }

    #[test]
    fn a_program_s_target_imports_to_an_artifact_its_entry_serves_as_stored() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let entry = tiny_lm(home.path());
        let snapshot = home.path().join("snapshot");
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        let header = r#"{"embed.weight":{"dtype":"BF16","shape":[64,16],"data_offsets":[0,2048]},"head.weight":{"dtype":"BF16","shape":[64,16],"data_offsets":[2048,4096]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend(std::iter::repeat_n(0u8, 4096));
        std::fs::write(snapshot.join("model.safetensors"), file).expect("weights");

        // To a target, and, none stated, as the checkpoint is stored.
        for weights in [Some("bf16"), None] {
            let artifact = home.path().join("tiny.zt");
            run(
                ImportOptions {
                    source: snapshot.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        entry: entry.to_string_lossy().into_owned(),
                        weights: weights.map(str::to_string),
                        kv: None,
                        parts: Vec::new(),
                        drafter: None,
                    }),
                    out: Some(artifact.clone()),
                    force: true,
                    platform: PlatformChoice::Explicit(Platform::Cuda),
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
            .unwrap_or_else(|why| panic!("{why:#}"));

            let stamp = checkpoint::file::serve::stamp_of(&artifact)
                .expect("stamp")
                .expect("a stamp");
            assert_eq!(stamp.package, "tiny_lm.poem");
            assert_eq!(stamp.deployment, "");
            // Its records: the layout, and the entry it was imported for
            // with the program's digest then.
            let layout = checkpoint::file::serve::layout_of(&artifact)
                .expect("layout")
                .expect("a layout");
            assert_eq!(layout, checkpoint::layout::Layout::of("cuda"));
            let source = checkpoint::file::serve::source_of(&artifact)
                .expect("source")
                .expect("a source");
            assert_eq!(source.entry, "tiny_lm");
            assert!(!source.digest.is_empty());
            assert_eq!(source.digest, stamp.package_digest);
            // An entry this build ships no program of is named.
            let checked = crate::check::of_zt_file("tiny.zt", &artifact);
            let reason = checked.reason.unwrap_or_default();
            assert!(reason.contains("`tiny_lm`"), "{reason}");
            let src = checkpoint::file::snapshot::open(&artifact).expect("open");
            let formats = poem_compiler::catalog::artifact_formats(&src)
                .expect("formats")
                .expect("stated");
            assert_eq!(
                formats.keys().map(String::as_str).collect::<Vec<_>>(),
                ["embed", "head"]
            );
            let served = runtime::catalog::serve_program(
                &entry.to_string_lossy(),
                &artifact,
                None,
                Some(Platform::Cuda),
            )
            .unwrap_or_else(|why| panic!("{}", why.0));
            assert_eq!(
                served.deploy.weights,
                vec![poem::Precision::from(poem::Dtype::Bf16)]
            );
            runtime::catalog::clear_program();
        }
        a_weight_of_each_block_format_is_served_from_its_artifact_as_it_was_stored(home.path());
    }

    /// The artifact of a checkpoint holding one projection in each format
    /// whose factors are planes of their own states that format of it, and
    /// its entry plans the artifact by it: the codes of five of them are the
    /// same raw `e4m3`. (Not MXFP4, whose codes are of its own dtype, and
    /// which no shared reader takes as a projection.)
    fn a_weight_of_each_block_format_is_served_from_its_artifact_as_it_was_stored(home: &Path) {
        use poem::Dtype;
        let entry = home.join("block_lm.poem");
        std::fs::write(
            &entry,
            r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.proj(s.embed(inputs.tokens()))))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.proj, "proj.weight", quantized = "read")
    read_weight(b, s.head, "head.weight")

MODEL = model(
    struct(embed = embed(64, 256), proj = linear(256, 128, group = "proj"), head = linear(128, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
    acts = [dtype.fp8b128a8, dtype.fp8b32a8g32, dtype.mxfp8a8g32],
)
"#,
        )
        .expect("entry");
        // Each as a release spells it: the codes, then what scales them.
        type Plane = (&'static str, &'static str, &'static [u64], u64);
        let formats: [(Dtype, &[Plane]); 6] = [
            (
                Dtype::E4m3tile128,
                &[
                    ("proj.weight", "F8_E4M3", &[128, 256], 1),
                    ("proj.weight_scale_inv", "F32", &[1, 2], 4),
                ],
            ),
            (
                Dtype::E4m3g128,
                &[
                    ("proj.weight", "F8_E4M3", &[128, 256], 1),
                    ("proj.weight_scale", "F32", &[128, 1], 4),
                ],
            ),
            (
                Dtype::Fp8b128,
                &[
                    ("proj.weight", "F8_E4M3", &[128, 256], 1),
                    ("proj.scale", "F8_E8M0", &[1, 2], 1),
                ],
            ),
            (
                Dtype::Fp8b32,
                &[
                    ("proj.weight", "F8_E4M3", &[128, 256], 1),
                    ("proj.scale", "F8_E8M0", &[4, 8], 1),
                ],
            ),
            (
                Dtype::Mxfp8,
                &[
                    ("proj.weight", "F8_E4M3", &[128, 256], 1),
                    ("proj.weight_scale_inv", "U8", &[128, 8], 1),
                ],
            ),
            (
                Dtype::Nvfp4,
                &[
                    ("proj.weight", "U8", &[128, 128], 1),
                    ("proj.weight_scale", "F8_E4M3", &[128, 16], 1),
                    ("proj.weight_scale_2", "F32", &[], 4),
                    ("proj.input_scale", "F32", &[], 4),
                ],
            ),
        ];
        for (format, planes) in formats {
            let dir = home.join(format!("{format:?}"));
            std::fs::create_dir_all(&dir).expect("snapshot");
            let mut header = Vec::new();
            let mut at = 0;
            let plain: [Plane; 2] = [
                ("embed.weight", "BF16", &[64, 256], 2),
                ("head.weight", "BF16", &[64, 128], 2),
            ];
            for (name, dtype, shape, width) in plain.iter().chain(planes) {
                let end = at + shape.iter().product::<u64>() * width;
                header.push(format!(
                    r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{end}]}}"#
                ));
                at = end;
            }
            let header = format!("{{{}}}", header.join(","));
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(header.as_bytes());
            file.extend(std::iter::repeat_n(0u8, at as usize));
            std::fs::write(dir.join("model.safetensors"), file).expect("weights");

            let artifact = home.join(format!("{format:?}.zt"));
            run(
                ImportOptions {
                    source: dir.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        entry: entry.to_string_lossy().into_owned(),
                        weights: None,
                        kv: None,
                        parts: Vec::new(),
                        drafter: None,
                    }),
                    out: Some(artifact.clone()),
                    force: true,
                    platform: PlatformChoice::Explicit(Platform::Cuda),
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
            .unwrap_or_else(|why| panic!("{format:?}: {why:#}"));

            let src = checkpoint::file::snapshot::open(&artifact).expect("open");
            let stated = poem_compiler::catalog::artifact_formats(&src)
                .expect("formats")
                .expect("stated");
            assert_eq!(stated["proj"], format);
            let served = runtime::catalog::serve_program(
                &entry.to_string_lossy(),
                &artifact,
                None,
                Some(Platform::Cuda),
            )
            .unwrap_or_else(|why| panic!("{format:?}: {}", why.0));
            let trace = served.trace(Platform::Cuda);
            let proj = trace
                .params
                .iter()
                .find(|p| p.name == "proj")
                .expect("proj");
            assert_eq!(proj.weight_format(), format);
            let contract = runtime::engine::load::contract_for(&trace, &artifact)
                .unwrap_or_else(|why| panic!("{format:?}: {why}"));
            let metadata = parse_metadata(&artifact).expect("metadata");
            checkpoint::plan::compile(&metadata, &contract, decode_target())
                .unwrap_or_else(|why| panic!("{format:?}: {why}"));
            runtime::catalog::clear_program();
        }
    }
}
