use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::contract::{BiasBy, Expr, ModelContract, ScaleFactor, TensorContract, TensorType};
use checkpoint::executor::Progress;
use checkpoint::executor::sink::TensorSink;
use checkpoint::file::read::{parse_attributes, parse_metadata};
use checkpoint::file::serve::{
    CONFIG_OBJECT, GATE_UP_BLOCK_KEY, JOINED_KEY, RULES_KEY, SOURCE_ENCODING_KEY, SOURCE_KEY,
    VERSION_KEY,
};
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

#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub source: String,
    pub aux: Option<String>,
    /// The program imported to a target (`--arch`); none named, the entry
    /// that reads the checkpoint, as it is stored.
    pub spec: Option<SpecTarget>,
    /// The target the program's weights are imported to (`--precision`):
    /// each group at the dtype the model's `precisions(target)` states, else
    /// at it. None named, each weight as the release stores it.
    pub precision: Option<poem::Dtype>,
    pub out: Option<PathBuf>,
    pub dry_run: bool,
    pub force: bool,
    pub delete_source: bool,
    pub consume_source: bool,
    pub keep_source: bool,
    /// The platform the user names the artifact for (`--platform`, or the
    /// config's `[engine].type`): an artifact that does not load on it is
    /// refused. None named, one that loads on any platform is kept.
    pub platform: Option<Platform>,
    /// The platform whose kernels' row order the artifact is laid in, to load
    /// on no other: the one typed (`--platform`), never a config's.
    pub rows_for: Option<Platform>,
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

/// The tensors a source checkpoint (a snapshot directory) or a `.zt` holds.
pub(crate) fn checkpoint_metadata(path: &Path) -> Result<checkpoint::file::Metadata> {
    let read = if path.is_dir() {
        checkpoint::file::read::parse_metadata(path)
    } else {
        checkpoint::file::zt::parse(path)
    };
    read.map_err(|error| anyhow!("reading {path:?}: {error}"))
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

/// A program, by its architecture and the arguments its `def model(...)`
/// is called with, whose canonical artifact an import writes: each weight
/// as the program declares it, for no deployment.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecTarget {
    pub arch: runtime::arch::Arch,
    /// The importer reading the release onto the architecture
    /// (`--importer`); none named, the entry's own reads.
    pub importer: Option<PathBuf>,
}

/// The program `spec` names reading `opened` as it is stored
/// (`Deployment::of_program`), served by this process so the import finds it
/// by its name: that name. Its drafter and kv are the program's own, as its
/// arguments state them: an import reads no deployment's.
fn serve_spec_as_stored(spec: &SpecTarget, opened: &ztensor::Source) -> Result<String> {
    let entry = &spec.arch.file;
    let program = spec
        .arch
        .open_with_importer(spec.importer.as_deref())
        .map_err(|why| anyhow!("--arch {}", why.0))?;
    let stem = entry_stem(program.entry());
    let deployment =
        runtime::catalog::Deployment::of_program(program, &stem, opened, None, None, 1, 1)
            .map_err(|why| anyhow!("--arch {entry}: {}", why.0))?;
    runtime::catalog::serve(deployment);
    Ok(stem)
}

/// [`serve_spec_as_stored`], its weights imported to `target` instead
/// (`Deployment::of_program_at`): refused, naming the targets the model
/// takes, before a weight is read. A weight the release stores quantized is
/// kept as stored, and said so.
fn serve_spec_at(
    spec: &SpecTarget,
    opened: &ztensor::Source,
    target: poem::Dtype,
) -> Result<String> {
    let program = spec
        .arch
        .open_with_importer(spec.importer.as_deref())
        .map_err(|why| anyhow!("--arch {}", why.0))?;
    let stem = entry_stem(program.entry());
    let (deployment, kept) =
        runtime::catalog::Deployment::of_program_at(program, &stem, opened, target)
            .map_err(|why| anyhow!("--precision {}: {}", poem::star::word(target), why.0))?;
    if !kept.is_empty() {
        let mut at: BTreeMap<String, usize> = BTreeMap::new();
        for precision in kept.values() {
            *at.entry(poem::star::precision_word(*precision))
                .or_default() += 1;
        }
        let at: Vec<String> = at
            .iter()
            .map(|(word, n)| format!("{n} at {word}"))
            .collect();
        eprintln!(
            "convert: --precision {}: the release stores {} weight(s) quantized ({}), kept as \
             stored, not quantized again",
            poem::star::word(target),
            kept.len(),
            at.join(", ")
        );
    }
    runtime::catalog::serve(deployment);
    Ok(stem)
}

pub fn run(mut args: ImportOptions, observer: &mut dyn Observer) -> Result<Outcome> {
    // The deployment imported to and the architecture `--arch` and `-a`
    // name, what the import's own check serves the artifact by again.
    let mut named = None;
    let mut picked = "named by --arch".to_string();
    // Read from the checkpoint as it is stored, once it is open.
    let as_stored = args.spec.take();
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
    // The files the named program's import reads, where it names them: a
    // release shipping several checkpoints beside each other, its tensors
    // named alike, is read by the one the program is, the others not.
    let files = match &as_stored {
        Some(spec) if source.path.is_dir() => spec
            .arch
            .open_with_importer(spec.importer.as_deref())
            .map_err(|why| anyhow!("--arch {}", why.0))?
            .checkpoint_files()
            .map(<[String]>::to_vec),
        _ => None,
    };
    let mut metadata = match &files {
        Some(files) => checkpoint::file::read::parse_metadata_files(&source.path, files),
        None => parse_metadata(&source.path),
    }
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
    if onto_artifact {
        bail!(
            "{}: a head is laid over the checkpoint an artifact is imported from, not over the \
             artifact: import that checkpoint again with `--aux`",
            crate::ui::short_path(&source.path)
        );
    }
    let overlay = match &args.aux {
        Some(spec) => {
            let head = resolve_source(spec)?;
            source.origin = format!("{} +aux {}", source.origin, head.origin);
            Some(stage_overlay(&head, &out_file)?)
        }
        None => None,
    };
    let source = source;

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
    let mut opened = runtime::engine::load::open_source(&source.path, files.as_deref())?;
    if let Some(overlay) = &overlay {
        let head = ztensor::Source::open(&overlay.path)
            .with_context(|| format!("open {}", overlay.path.display()))?;
        opened = ztensor::Source::merge(vec![opened, head])
            .with_context(|| "merge the overlay into the checkpoint's name space")?;
        merge_metadata(&mut metadata, overlay.metadata.clone());
    }
    let metadata = metadata;
    if let Some(mut spec) = as_stored {
        if let Some(args) = args_told(&spec, &source, &opened, &metadata)? {
            picked = format!("named by --arch, the checkpoint telling {args}");
            spec.arch.args = args;
        }
        let stem = match args.precision {
            Some(target) => serve_spec_at(&spec, &opened, target)?,
            None => serve_spec_as_stored(&spec, &opened)?,
        };
        named = Some((stem, spec.arch));
    } else if let Some(target) = args.precision {
        bail!(
            "--precision {}: a target is the program's to lay out, so `--arch` names it",
            poem::star::word(target)
        );
    }
    let (deployment, arch) = match named {
        Some(named) => named,
        None => {
            picked = "identified by its weights; `--arch` names another".to_string();
            identified(&source, &opened, &metadata)?
        }
    };
    let args = args;
    let serves = runtime::engine::load::deployment(&deployment)?;
    let contract = serves
        .canonical_contract(&opened, args.rows_for)
        .map_err(|why| {
            let program = &serves.program().program;
            let tune = match (program.names_size(), program.restating(&opened)) {
                (true, Some(args)) => {
                    format!("; a tune of it built so is imported with `-a {}`", {
                        args.to_string().replace(' ', " -a ")
                    })
                }
                (false, _) if !program.sizes().is_empty() => {
                    "; a tune of one of its sizes is imported as the one `-a size=...` names"
                        .to_string()
                }
                _ => String::new(),
            };
            anyhow!("`{deployment}` does not read this checkpoint: {why}{tune}")
        })?;
    let consulted = poem::import::consulted();
    for differs in poem::import::format::differing() {
        eprintln!(
            "convert: WARNING - it is imported and served as `{deployment}`, as named, though \
             {differs}"
        );
    }
    runtime::catalog::whole(&serves.program().program, &opened, &contract)
        .map_err(|why| anyhow!("`{deployment}` does not read this checkpoint: {why}"))?;
    for told in requantized(&contract, &opened)? {
        eprintln!("convert: {told}");
    }
    let declared = serves
        .declared_weights()
        .map_err(|why| anyhow!("`{deployment}`: {why}"))?;
    let interleaved = serves.stored_rows(args.rows_for);
    let deployment = deployment.as_str();
    let arch = &arch;
    drop(opened);
    eprintln!(
        "{}{}",
        picked_line(&source.name, &serves, &picked),
        Widened::over(&contract, &metadata)
            .map(|w| format!("; {w}"))
            .unwrap_or_default()
    );

    let records = checkpoint::layout::Records::canonical();
    let final_out = entry_path(&out_file, &entry_of(deployment)?, args.out.as_deref());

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
            &source.origin,
            deployment,
            arch,
            &serves,
            &interleaved,
            args.platform,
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
                if let Some(kept) = source_kept(
                    &round_trips(deployment, arch, &final_out, args.platform)?,
                    args.platform,
                ) {
                    return Ok(Outcome::noop(format!("{up_to_date}\n{kept}")));
                }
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
    let read = read_of(&contract, &consulted);
    let left_out = Unread::of(&metadata, &read, &source.path);
    let unread = left_out.count();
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

    let mut meta: Vec<(String, &'static str, Vec<u8>)> = Vec::new();
    for (name, canonical) in &tokenizers {
        for (path, bytes) in canonical.objects_under(name) {
            meta.push((path, ztensor::vocab::TOKENIZER, bytes));
        }
    }
    meta.push((CONFIG_OBJECT.to_string(), ztensor::vocab::CONFIG, config));
    for (folder, bytes) in carry_component_configs(&source)? {
        let object = component_config_object(&folder);
        eprintln!(
            "convert: carrying the {folder} component's config.json ({} bytes) as {object}",
            bytes.len()
        );
        meta.push((object, ztensor::vocab::CONFIG, bytes));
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

    let groups = groups_of(&landing, &declared)?;
    let entries = merge_order(plan.as_ref(), &split.copies, &meta, None, &groups);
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
        // What it lands each weight at, its planes' bytes by its dtype, and
        // the artifact's size.
        let weights: Vec<(&str, poem::Dtype)> = (declared.iter())
            .map(|w| (w.name.as_str(), w.dtype))
            .collect();
        let at = landed_at(&weights, &contract, &landing);
        eprintln!(
            "dry run: would land its weights {}: {} in all",
            at.join(", "),
            crate::ui::bytes(decoded + copy_bytes)
        );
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
        left_out.say();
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

    let mut provenance = BTreeMap::from([
        (VERSION_KEY.to_string(), pie_version().to_string()),
        (SOURCE_KEY.to_string(), source.origin.clone()),
        (SOURCE_ENCODING_KEY.to_string(), source_encoding(&metadata)),
    ]);
    if let Some(importer) = serves.program().program.importer() {
        provenance.insert(RULES_KEY.into(), poem::star::rules::digest(&importer)?);
    }
    let mut writer = Writer::create_serving(&staging_out, &provenance, records.clone())
        .map_err(|err| anyhow!("cannot write the artifact: {err}"))?;
    for group in &groups {
        writer
            .group_as(
                group.object.clone(),
                group.planes.iter().cloned(),
                group.term.clone(),
            )
            .map_err(|err| anyhow!("cannot write the artifact: {err}"))?;
    }
    if let (Some(platform), false) = (args.rows_for, interleaved.is_empty()) {
        eprintln!(
            "import: laid for {platform:?} ({} weights in its kernels' row order); it loads on no \
             other platform. Import it without `--platform` for one that loads on any",
            interleaved.len()
        );
    }
    for join in serves.stored_joins() {
        let stated = poem::import::stating_join(&join);
        writer.state(join.name, JOINED_KEY, stated);
    }
    for (name, block) in &interleaved {
        writer.state(name.clone(), GATE_UP_BLOCK_KEY, u64::from(*block).into());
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
    let refused = match round_trips(deployment, arch, &staging_out, args.platform) {
        Ok(refused) => refused,
        Err(why) => {
            let removed = std::fs::remove_file(&staging_out).is_ok();
            bail!(
                "{}: this import wrote an artifact {why:#}.{}",
                crate::ui::short_path(&final_out),
                if removed {
                    " It has been removed."
                } else {
                    " It could not be removed; delete it by hand."
                },
            );
        }
    };
    std::fs::rename(&staging_out, &final_out)
        .with_context(|| format!("cannot move artifact into {}", final_out.display()))?;
    let out_file = final_out;

    // Each platform it does not load on is said after the rest, the last
    // the user reads.
    let mut did = format!(
        "imported {} — {} in {} → {}",
        source.name,
        crate::ui::bytes(written_bytes),
        crate::ui::duration(started.elapsed()),
        crate::ui::short_path(&out_file)
    );
    let loads: Vec<String> = (PROVEN_ON.into_iter())
        .chain(args.platform.filter(|named| !PROVEN_ON.contains(named)))
        .filter(|platform| refused.iter().all(|(p, _)| p != platform))
        .map(|platform| format!("{platform:?}"))
        .collect();
    for (platform, why) in &refused {
        did.push_str(&format!(
            "\nWARNING: {} does not load on {platform:?}: {why}. It loads on {}.",
            crate::ui::short_path(&out_file),
            loads.join(", ")
        ));
    }
    match source_kept(&refused, args.platform) {
        Some(kept) if args.delete_source => did.push_str(&format!("\n{kept}")),
        _ if args.delete_source => delete_source(&source.name, &metadata, &out_file)?,
        _ => {}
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
    left_out.say();
    Ok(Outcome::did(did))
}

/// What the import of `contract` reads of the source: its planes'
/// expressions', its banks' too, the block factors a cast of a release's
/// FP8 plane is scaled by, which only the contract's `factors` name, and
/// the tensors it `consulted` the values of to decide how it reads others.
fn read_of<'a>(contract: &'a ModelContract, consulted: &'a BTreeSet<String>) -> BTreeSet<&'a str> {
    (contract.tensors.iter())
        .chain(contract.groups.iter().flat_map(|group| &group.tensors))
        .flat_map(|tensor| tensor.expr.sources())
        .chain(contract.factors.values().map(String::as_str))
        .chain(consulted.iter().map(String::as_str))
        .collect()
}

/// Each dtype the weights land at: how many weights, and the bytes of the
/// planes they own (a plane's shape where the contract states none, from
/// the plan it lands by). A dtype one of whose planes has no size known
/// states no bytes.
fn landed_at(
    weights: &[(&str, poem::Dtype)],
    contract: &ModelContract,
    landing: &LoadPlan,
) -> Vec<String> {
    let dtype_of: BTreeMap<&str, poem::Dtype> = weights.iter().copied().collect();
    let landed: BTreeMap<&str, &TensorDecl> = (landing.tensors.iter())
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    let mut at: BTreeMap<String, (usize, Option<u64>)> = BTreeMap::new();
    for (_, dtype) in weights {
        at.entry(poem::star::word(*dtype)).or_insert((0, Some(0))).0 += 1;
    }
    for plane in contract.tensors.iter().filter(|t| t.visibility.is_public()) {
        let mut owner = Some(plane.name.as_str());
        let dtype = loop {
            match owner {
                Some(name) if dtype_of.contains_key(name) => break dtype_of.get(name),
                Some(name) => owner = name.rsplit_once('.').map(|(head, _)| head),
                None => break None,
            }
        };
        let Some(dtype) = dtype else { continue };
        let bytes = match plane.shape.as_deref() {
            Some(shape) => checkpoint::types::encoding_nbytes(shape, &plane.encoding),
            None => (landed.get(plane.name.as_str())).and_then(|tensor| {
                checkpoint::types::encoding_nbytes(&tensor.shape, &tensor.encoding)
            }),
        };
        let sum = &mut at.entry(poem::star::word(*dtype)).or_insert((0, Some(0))).1;
        *sum = sum.zip(bytes).map(|(sum, bytes)| sum + bytes);
    }
    (at.iter())
        .map(|(word, (n, bytes))| match bytes {
            Some(bytes) => format!("{n} at {word} ({})", crate::ui::bytes(*bytes)),
            None => format!("{n} at {word} (its size unknown)"),
        })
        .collect()
}

/// The source's tensors no plane reads: by the shape of their names (each
/// all-digit segment `*`) where the part of the release they lie in (a
/// component's directory, else a file's name, its shard numbers `*`) holds
/// a tensor a plane reads, else by that part, which the model takes nothing
/// of.
#[derive(Debug, Default, PartialEq, Eq)]
struct Unread {
    named: BTreeMap<String, usize>,
    parts: BTreeMap<String, usize>,
}

impl Unread {
    /// The shapes of names a line spells out before it counts the rest.
    const NAMED: usize = 20;

    fn of(metadata: &Metadata, read: &BTreeSet<&str>, base: &Path) -> Unread {
        let part_of = |tensor: &RawTensor| {
            let path = (metadata.files.iter())
                .find(|file| file.id == tensor.file_id)
                .map_or("", |file| file.path.as_str());
            let relative = Path::new(path)
                .strip_prefix(base)
                .unwrap_or(Path::new(path));
            match relative.parent().and_then(|dir| dir.components().next()) {
                Some(dir) => format!("{}/", dir.as_os_str().to_string_lossy()),
                None => (relative
                    .to_string_lossy()
                    .split(|c: char| c.is_ascii_digit()))
                .filter(|piece| !piece.is_empty())
                .collect::<Vec<_>>()
                .join("*"),
            }
        };
        let taken: BTreeSet<String> = (metadata.weights())
            .filter(|tensor| read.contains(tensor.name.as_str()))
            .map(part_of)
            .collect();
        let mut unread = Unread::default();
        for tensor in (metadata.weights()).filter(|tensor| !read.contains(tensor.name.as_str())) {
            let part = part_of(tensor);
            let (at, key) = if taken.contains(&part) {
                let shape: Vec<&str> = (tensor.name.split('.'))
                    .map(
                        |segment| match segment.bytes().all(|b| b.is_ascii_digit()) {
                            true if !segment.is_empty() => "*",
                            _ => segment,
                        },
                    )
                    .collect();
                (&mut unread.named, shape.join("."))
            } else {
                (&mut unread.parts, part)
            };
            *at.entry(key).or_default() += 1;
        }
        unread
    }

    fn count(&self) -> usize {
        self.named.values().chain(self.parts.values()).sum()
    }

    fn sentence(&self) -> Option<String> {
        if self.count() == 0 {
            return None;
        }
        let mut said = Vec::new();
        let counted = |(name, n): (&String, &usize)| match n {
            1 => name.clone(),
            n => format!("{name} ({n})"),
        };
        if !self.named.is_empty() {
            let mut names = (self.named.iter().take(Self::NAMED))
                .map(counted)
                .collect::<Vec<_>>()
                .join(", ");
            if self.named.len() > Self::NAMED {
                names.push_str(&format!(" and {} more", self.named.len() - Self::NAMED));
            }
            said.push(names);
        }
        if !self.parts.is_empty() {
            let parts: Vec<String> = (self.parts.iter())
                .map(|(part, n)| format!("{part} ({n})"))
                .collect();
            said.push(format!(
                "of parts the model takes nothing from, {}",
                parts.join(", ")
            ));
        }
        Some(format!(
            "convert: WARNING - {} source tensor(s) no plane reads were left out: {}",
            self.count(),
            said.join("; ")
        ))
    }

    fn say(&self) {
        if let Some(sentence) = self.sentence() {
            eprintln!("{sentence}");
        }
    }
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
            .group(format!("{AUX_PREFIX}{object}"), planes)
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
            factors: contract.factors.clone(),
        },
    })
}

/// A line for each format `contract` lands at values other than the ones
/// stored, by the weights it does so to, a layer's number as `*`.
fn requantized(
    contract: &checkpoint::contract::ModelContract,
    src: &ztensor::Source,
) -> Result<Vec<String>> {
    let mut told: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for (name, from, to) in poem::import::requantized(contract, src)? {
        let from =
            checkpoint::gguf_name(from).map_or_else(|| format!("{from:?}"), str::to_uppercase);
        told.entry((from, poem::star::word(to)))
            .or_default()
            .push(name);
    }
    Ok(told
        .into_iter()
        .map(|((from, to), names)| {
            let layers = |name: &String| {
                let parts = name.split('.').map(|part| match part.parse::<u32>() {
                    Ok(_) => "*",
                    Err(_) => part,
                });
                parts.collect::<Vec<_>>().join(".")
            };
            let which: std::collections::BTreeSet<String> = names.iter().map(layers).collect();
            format!(
                "{} weight(s) stored {from} are rounded to {to}: {}",
                names.len(),
                which.into_iter().collect::<Vec<_>>().join(", ")
            )
        })
        .collect())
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

/// The platforms whose load contract an import proves its artifact builds.
const PROVEN_ON: [Platform; 3] = [Platform::Cuda, Platform::Metal, Platform::Vulkan];

/// Each platform in [`PROVEN_ON`], and `named` where it is another, that
/// the artifact at `artifact`, a program's target imported to `deployment`,
/// does not serve on as that target, with why: on it the program `arch`
/// serving it as stored (`Deployment::of_canonical`) builds no load
/// contract, the artifact lacks a plane the contract reads, or the engine
/// has no kernel for an op at these weights, where that is told without it
/// ([`crate::check::lacks_a_kernel`]).
fn refusals(
    deployment: &str,
    arch: &runtime::arch::Arch,
    artifact: &Path,
    named: Option<Platform>,
) -> Result<Vec<(Platform, String)>> {
    let target = runtime::engine::load::deployment(deployment)?;
    let src = checkpoint::file::snapshot::open(artifact)
        .map_err(|e| anyhow!("open {artifact:?}: {e}"))?;
    let metadata = crate::import::checkpoint_metadata(artifact)?;
    let formats = poem_compiler::catalog::artifact_formats(&src).map_err(|why| anyhow!("{why}"))?;
    let platforms = PROVEN_ON
        .into_iter()
        .chain(named.filter(|named| !PROVEN_ON.contains(named)));
    let mut refused = Vec::new();
    for platform in platforms {
        let program = arch.open().map_err(|why| anyhow!("{}", why.0))?;
        let lands = runtime::catalog::Deployment::of_canonical(
            program,
            &target.name,
            &src,
            &formats,
            target.deploy.drafter.as_deref(),
            Some(target.deploy.kv),
            target.deploy.tp,
            target.deploy.ep,
            platform,
            &[],
        )
        .map_err(|why| {
            format!(
                "the program does not serve these weights as they are stored ({})",
                why.0
            )
        })
        .and_then(|stored| {
            let contract = stored
                .contract(&src, platform)
                .map_err(|why| format!("its weights do not lay out there ({why})"))?;
            checkpoint::plan::compile(&metadata, &contract, decode_target())
                .map(|_| ())
                .map_err(|why| {
                    format!(
                        "a weight is stored in a form that platform reads only converted, \
                         and its load converts no such weight ({why})"
                    )
                })?;
            let trace = stored.try_trace(platform).map_err(|why| why.0)?;
            crate::check::lacks_a_kernel(platform, trace).map_or(Ok(()), Err)
        });
        if let Err(why) = lands {
            refused.push((platform, why));
        }
    }
    Ok(refused)
}

/// Why `--delete-source` keeps the source, where it does: the artifact does
/// not load on this machine's platform (`refused` holds it) and the user
/// named none, so the source may be all this machine can serve.
fn source_kept(refused: &[(Platform, String)], named: Option<Platform>) -> Option<String> {
    let host = default_host_platform();
    (named.is_none() && refused.iter().any(|(platform, _)| *platform == host)).then(|| {
        format!(
            "WARNING: the source is kept: the artifact does not load on this machine \
             ({host:?}). Name the platform it is for (`--platform`) to delete the source."
        )
    })
}

/// Whether the artifact at `artifact` serves as `deployment`: it loads on
/// some platform in [`PROVEN_ON`], and on `named` where the user names
/// one. The platforms it does not load on are returned, each with why.
fn round_trips(
    deployment: &str,
    arch: &runtime::arch::Arch,
    artifact: &Path,
    named: Option<Platform>,
) -> Result<Vec<(Platform, String)>> {
    let refused = refusals(deployment, arch, artifact, named)?;
    if let Some((platform, why)) = named.and_then(|named| refused.iter().find(|(p, _)| *p == named))
    {
        bail!("that does not load on {platform:?}, the platform it is for: {why}");
    }
    let checked = PROVEN_ON.len() + usize::from(named.is_some_and(|n| !PROVEN_ON.contains(&n)));
    if refused.len() == checked {
        let each: Vec<String> = (refused.iter())
            .map(|(platform, why)| format!("on {platform:?}, {why}"))
            .collect();
        bail!("no platform loads: {}", each.join("; "));
    }
    Ok(refused)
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

/// The entry `deployment`, a program's target, serves by: its entry file's
/// stem, as `--arch` names its file.
fn entry_of(deployment: &str) -> Result<String> {
    let row = runtime::engine::load::deployment(deployment)?;
    let served = row.program();
    let entry = served.program.entry();
    let stem = Path::new(entry)
        .file_stem()
        .map_or(entry, |stem| stem.to_str().unwrap_or(entry));
    // Its arguments too, as `[model] spec` states them to serve it.
    Ok(poem_compiler::catalog::program_spelling(
        stem,
        served.program.args(),
    ))
}

/// Where an import into a directory lands: `<entry>.zt` beside what it
/// wrote, the one artifact of that entry there; an `--out` naming a `.zt`
/// file lands as named.
fn entry_path(written: &Path, entry: &str, out: Option<&Path>) -> PathBuf {
    if out.is_some_and(|out| {
        out.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zt"))
    }) {
        return written.to_path_buf();
    }
    match written.parent() {
        Some(directory) => directory.join(format!("{entry}.zt")),
        None => written.to_path_buf(),
    }
}

/// The arguments the architecture `spec` names reads `opened` under where its
/// own leave its size or its form untold and those are others than its
/// defaults. Refused where several sizes read it alike and nothing it states
/// tells which it is.
fn args_told(
    spec: &SpecTarget,
    source: &Source,
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> Result<Option<poem::Args>> {
    let program = (spec.arch.open_with_importer(spec.importer.as_deref()))
        .map_err(|why| anyhow!("--arch {}", why.0))?;
    let told = runtime::catalog::args_told(&program, &source.path, opened, metadata);
    told.map_err(|several| {
        anyhow!(
            "{}: {}",
            crate::ui::short_path(&source.path),
            several.naming_each(|entry| naming(&source.path, entry))
        )
    })
}

/// The model entry that reads `opened`, served by this process as the
/// checkpoint is stored so the import finds it by its name: that name and the
/// entry. Where none does, or several read it alike, the import is refused.
fn identified(
    source: &Source,
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> Result<(String, runtime::arch::Arch)> {
    use runtime::catalog::Unidentified;
    runtime::catalog::require().map_err(|why| anyhow!("{why}"))?;
    match runtime::catalog::identify_entry(&source.path, opened, metadata) {
        Ok(served) => {
            let name = served.name.clone();
            // At the size it was told to be, which its name spells and its
            // file's does not.
            let args = served.program().program.args().clone();
            let entry = served.origin_name().to_string();
            runtime::catalog::serve(served);
            let arch = runtime::arch::Arch::new(&entry, args);
            Ok((name, arch))
        }
        Err(several @ Unidentified::Several { .. }) => bail!(
            "{}: {}",
            crate::ui::short_path(&source.path),
            several.naming_each(|entry| naming(&source.path, entry))
        ),
        Err(none) => bail!(
            "{}: {none}. An import lands the checkpoint as a model entry reads it, so with \
             none there is nothing to land it as; name its architecture with `--arch \
             <family>.poem -a size=...`, or `ztensor families` lists those this build ships",
            crate::ui::short_path(&source.path)
        ),
    }
}

/// What imports `source`, in one line: the model entry, and `how` it was
/// picked.
fn picked_line(source: &str, serves: &runtime::catalog::Deployment, how: &str) -> String {
    let or_none = |words: Vec<&str>| match words.is_empty() {
        true => "none".to_string(),
        false => words.join("+"),
    };
    format!(
        "{source}: imported by the model entry `{}` as `{}` (parts {}, drafter {}), {how}",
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

/// The command importing `checkpoint` as the entry `entry`.
pub(crate) fn naming(checkpoint: &Path, entry: &str) -> String {
    let (stem, args) = entry.split_once('(').unwrap_or((entry, ""));
    let args: String = (args.trim_end_matches(')').split(','))
        .filter(|arg| !arg.is_empty())
        .map(|arg| format!(" -a {arg}"))
        .collect();
    format!("ztensor import --arch {stem}.poem{args} {checkpoint:?}")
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
        Expr::Cast { to, .. } | Expr::Coded { to, .. } => Some(to),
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
/// its objects go under: those its program states, all of them, or, where
/// it states none, the one beside the weights.
fn compile_tokenizers(
    source: &Source,
    deployment: &str,
) -> Result<Vec<(String, tokenizer::canonical::CanonicalTokenizer)>> {
    let target = runtime::engine::load::deployment(deployment)?;
    let served = target.program();
    if !served.program.tokenizers().is_empty() {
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

/// Why the artifact at `artifact` is not the one this import would write,
/// from `source`, as `deployment` of the architecture `arch`; none where
/// it is.
fn staleness(
    artifact: &Path,
    source: &str,
    deployment: &str,
    arch: &runtime::arch::Arch,
    serves: &runtime::catalog::Deployment,
    interleaved: &[(String, u32)],
    named: Option<Platform>,
) -> Option<String> {
    let attributes = match checkpoint::file::zt::read_attributes(artifact) {
        Ok(attributes) => attributes,
        Err(err) => return Some(format!("cannot read its provenance: {err}")),
    };
    if let Some(changed) = runtime::catalog::rules_changed(arch, artifact) {
        return Some(changed);
    }
    match attributes.get(SOURCE_KEY) {
        None => return Some("it records no source".to_string()),
        Some(recorded) if recorded != source => {
            return Some(format!("the source changed: {recorded} → {source}"));
        }
        Some(_) => {}
    }
    // Each weight at the dtype this import lands it at (`--precision`'s, or
    // as stored): an artifact holding one at another is imported again.
    let read = checkpoint::file::snapshot::open(artifact)
        .map_err(|e| format!("{e}"))
        .and_then(|src| Ok((poem_compiler::catalog::artifact_formats(&src)?, src)));
    let (formats, src) = match read {
        Ok(read) => read,
        Err(why) => return Some(format!("cannot read its formats: {why}")),
    };
    if let Some(apart) = serves.held_apart(&src) {
        return Some(apart);
    }
    let declared = match serves.declared_weights() {
        Ok(declared) => declared,
        Err(why) => return Some(format!("`{deployment}`: {why}")),
    };
    if let Some(weight) = declared.iter().find(|w| {
        let wanted = interleaved.iter().find(|(name, _)| *name == w.name);
        formats.contains_key(&w.name)
            && poem::import::interleaved_in(&src, &w.name) != wanted.map(|(_, block)| *block)
    }) {
        return Some(format!(
            "`{}`'s rows are not in the order this import lays them",
            weight.name
        ));
    }
    if let Some(weight) = declared.iter().find(|w| {
        formats
            .get(&w.name)
            .is_some_and(|stored| *stored != w.dtype)
    }) {
        return Some(format!(
            "`{}` is stored {:?}, and this import lands it at {:?}",
            weight.name, formats[&weight.name], weight.dtype
        ));
    }
    round_trips(deployment, arch, artifact, named)
        .err()
        .map(|why| format!("it does not land as `{deployment}`: {why:#}"))
}

/// The stem of the entry `entry` names: `qwen35(size=d0p8b)` of itself, or of a
/// path to its `.poem`.
fn entry_stem(entry: &str) -> String {
    Path::new(entry).file_stem().map_or_else(
        || entry.to_string(),
        |stem| stem.to_string_lossy().into_owned(),
    )
}

enum From<'a> {
    Decoded(&'a TensorDecl),
    Copy(&'a Copy<'a>),
    Profiled(&'static str, &'a [u8]),
}

struct Group {
    object: String,
    planes: Vec<String>,
    /// The object's type where its codes' own does not state its format.
    term: Option<ztensor::Term>,
}

/// Each quantized weight's planes, kept together as one object whose type
/// states its format: a canonical artifact tiles none. A format whose codes
/// are plain elements, its scales a tensor beside them (block FP8), is
/// typed by its declared format.
fn groups_of(plan: &LoadPlan, declared: &[poem::Weight]) -> Result<Vec<Group>> {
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
        groups.push(Group {
            object,
            planes,
            term: None,
        });
    }
    let held: BTreeSet<&str> = plan.tensors.iter().map(|decl| decl.name.as_str()).collect();
    for weight in declared.iter().filter(|w| w.dtype.elem().is_none()) {
        let scales = poem::scales_name(&weight.name);
        if groups.iter().any(|group| group.object == weight.name)
            || !held.contains(weight.name.as_str())
            || !held.contains(scales.as_str())
        {
            continue;
        }
        let term = ztensor::Term::parse(weight.dtype.term()).map_err(|why| {
            anyhow!(
                "`{}`: its format `{}` is no type: {why}",
                weight.name,
                weight.dtype.term()
            )
        })?;
        groups.push(Group {
            object: weight.name.clone(),
            planes: vec![weight.name.clone(), scales],
            term: Some(term),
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
    meta: &'a [(String, &'static str, Vec<u8>)],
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
    for (name, profile, bytes) in meta {
        entries.push((name.as_str(), From::Profiled(profile, bytes)));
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
            From::Profiled(profile, bytes) => {
                writer
                    .add_profiled(profile, name, bytes)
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

    #[test]
    fn an_entry_at_a_size_is_named_by_its_file_and_that_size() {
        let named = naming(Path::new("x"), "lfm2_moe(size=1p2b)");
        assert_eq!(
            named,
            "ztensor import --arch lfm2_moe.poem -a size=1p2b \"x\""
        );
    }

    #[test]
    fn import_every_case() {
        a_banks_planes_publish_in_schedule_order_not_declaration_order();
        #[cfg(unix)]
        a_destination_that_is_the_source_is_recognized_through_a_symlink();
        #[cfg(unix)]
        remove_cache_file_never_deletes_symlink_target();
        two_imports_beside_one_output_spool_apart();
        a_consumed_source_leaves_no_index_over_its_shards();
        import_never_deletes_or_consumes_source_without_explicit_flag();
        codes_landing_as_wider_floats_are_counted_with_what_they_add();
        a_tensor_no_plane_reads_is_named_and_a_part_read_of_nothing_counted();
        the_block_factors_a_cast_is_scaled_by_are_read();
        a_plane_the_contract_states_no_shape_of_is_sized_by_its_plan();
    }

    /// A release's FP8 plane read through a cast reads the block factors
    /// the contract's `factors` name beside it, which no expression names;
    /// a tensor the import consulted the values of is read too.
    fn the_block_factors_a_cast_is_scaled_by_are_read() {
        let bf16 = Encoding::Raw(DType::Bf16);
        let mut contract = ModelContract {
            alignment: 64,
            tensors: vec![TensorContract::new(
                "kv_b",
                Expr::src("kv_b.weight".to_string()).cast(bf16.clone()),
                vec![8, 8],
                bf16,
            )],
            groups: Vec::new(),
            factors: Default::default(),
        };
        contract.factors.insert(
            "kv_b.weight".to_string(),
            "kv_b.weight_scale_inv".to_string(),
        );
        assert_eq!(
            read_of(&contract, &BTreeSet::new()),
            ["kv_b.weight", "kv_b.weight_scale_inv"].into()
        );
        let consulted = ["blocks.0.mlp.up_proj.g_idx".to_string()].into();
        assert!(read_of(&contract, &consulted).contains("blocks.0.mlp.up_proj.g_idx"));
    }

    /// A plane the contract states no shape of is sized by the plan it
    /// lands by; one neither sizes leaves its dtype no sum.
    fn a_plane_the_contract_states_no_shape_of_is_sized_by_its_plan() {
        let bf16 = Encoding::Raw(DType::Bf16);
        let mut shapeless =
            TensorContract::new("b", Expr::src("b".to_string()), vec![8], bf16.clone());
        shapeless.shape = None;
        let mut lost = TensorContract::new("c", Expr::src("c".to_string()), vec![8], bf16.clone());
        lost.shape = None;
        let contract = ModelContract {
            alignment: 64,
            tensors: vec![
                TensorContract::new("a", Expr::src("a".to_string()), vec![4], bf16.clone()),
                shapeless,
                lost,
            ],
            groups: Vec::new(),
            factors: Default::default(),
        };
        let mut landing = LoadPlan::empty(decode_target());
        landing.tensors.push(TensorDecl {
            id: TensorId(0),
            name: "b".to_string(),
            shape: vec![8],
            encoding: bf16,
            alignment: 64,
            visibility: Visibility::Public,
        });
        let weights = [("a", poem::Dtype::Bf16), ("b", poem::Dtype::Bf16)];
        assert_eq!(
            landed_at(&weights, &contract, &landing),
            ["2 at bf16 (24B)"]
        );
        let weights = [
            ("a", poem::Dtype::Bf16),
            ("b", poem::Dtype::Bf16),
            ("c", poem::Dtype::U8g64),
        ];
        assert_eq!(
            landed_at(&weights, &contract, &landing),
            ["2 at bf16 (24B)", "1 at u8g64 (its size unknown)"]
        );
    }

    /// A tensor no plane reads beside ones that are, two layers' buffers of
    /// one shape of name, a second shard of a component read in its first,
    /// and a component read of nothing: the line names the tensor and the
    /// shapes, the shard's tensor among them, and counts the component by
    /// its directory.
    fn a_tensor_no_plane_reads_is_named_and_a_part_read_of_nothing_counted() {
        let base = Path::new("/release");
        let file = |id, path: &str| checkpoint::file::File {
            id: FileId(id),
            path: path.to_string(),
            size_bytes: 0,
            format: CheckpointFormat::Safetensors,
        };
        let tensor = |id, name: &str, file| RawTensor {
            id: TensorId(id),
            name: name.to_string(),
            file_id: FileId(file),
            file_offset: 0,
            span_bytes: 0,
            shape: vec![4],
            encoding: Encoding::Raw(DType::Bf16),
            profile: None,
            factors: None,
        };
        let metadata = Metadata {
            files: vec![
                file(0, "/release/model-00001-of-00002.safetensors"),
                file(1, "/release/model-00002-of-00002.safetensors"),
                file(
                    2,
                    "/release/transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
                ),
                file(
                    3,
                    "/release/transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
                ),
                file(4, "/release/vae/diffusion_pytorch_model.safetensors"),
            ],
            tensors: vec![
                tensor(0, "decoder.norm.weight", 0),
                tensor(1, "decoder.register_tokens", 1),
                tensor(2, "layers.0.rotary_emb.inv_freq", 0),
                tensor(3, "layers.1.rotary_emb.inv_freq", 1),
                tensor(4, "blocks.0.proj.weight", 2),
                tensor(5, "blocks.1.gate", 3),
                tensor(6, "vae.conv_in.weight", 4),
                tensor(7, "vae.conv_out.weight", 4),
            ],
        };
        let read: BTreeSet<&str> = ["decoder.norm.weight", "blocks.0.proj.weight"].into();
        let unread = Unread::of(&metadata, &read, base);
        assert_eq!(unread.count(), 6);
        assert_eq!(
            unread.sentence().as_deref(),
            Some(
                "convert: WARNING - 6 source tensor(s) no plane reads were left out: \
                 blocks.*.gate, decoder.register_tokens, layers.*.rotary_emb.inv_freq (2); \
                 of parts the model takes nothing from, vae/ (2)"
            )
        );
        let all: BTreeSet<&str> = metadata.weights().map(|t| t.name.as_str()).collect();
        assert_eq!(Unread::of(&metadata, &all, base).sentence(), None);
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
        let metadata = crate::import::checkpoint_metadata(&path).unwrap();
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
            factors: Default::default(),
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
                out: Some(artifact.clone()),
                ..ImportOptions::default()
            },
            &mut NoopObserver,
        );
        let Err(why) = answered else {
            panic!("an import that will prepare wrote an artifact nothing in this build can serve");
        };
        let said = format!("{why:#}");
        for expected in ["nothing to land it as", "`--arch", "ztensor families"] {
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
    /// entry serves as stored: each object states its format, its source
    /// record names the entry, and the import's own check is that round trip.
    /// Held by each test that imports a program: a process serves one.
    static SERVED: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A two-matrix program's entry, written in `home` with the libraries it
    /// loads.
    fn tiny_lm(home: &Path) -> PathBuf {
        let lib = home.join("lib");
        std::fs::create_dir_all(&lib).expect("lib");
        std::fs::write(
            lib.join("checkpoints.poem"),
            include_str!("../../../importers/lib/codec.poem"),
        )
        .expect("checkpoints.poem");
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

def model():
    return program(
    struct(embed = embed(64, 16), head = linear(16, 64), layers = [1, 2, 3]),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");
        entry
    }

    /// A routed bank imports stacked as its program declares it, `[E, N, K]`
    /// (experts, out rows, in columns), each expert's rows at its own index
    /// along the leading axis: the importer stacks a release's per-expert
    /// matrices, and nothing past the import stacks or permutes them.
    #[test]
    fn a_routed_bank_is_stored_stacked_experts_by_out_by_in() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        tiny_lm(home.path());
        let entry = home.path().join("tiny_moe.poem");
        std::fs::write(
            &entry,
            r#"
load("./lib/checkpoints.poem", "read_weight", "read_stack")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    read_stack(b, s.bank, [["experts.{}.w".format(e)] for e in range(4)])

def model():
    return program(
    struct(embed = embed(64, 16), head = linear(16, 64), bank = expert_bank(4, 8, 16)),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");

        // Each expert's [8, 16] bf16 matrix, every byte its index plus one.
        let (experts, rows, cols) = (4usize, 8usize, 16usize);
        let leg = rows * cols * 2;
        let mut header = serde_json::Map::new();
        let mut at = 0usize;
        let mut place = |name: String, shape: Vec<usize>, len: usize| {
            header.insert(
                name,
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [at, at + len]}),
            );
            at += len;
        };
        place("embed.weight".into(), vec![64, 16], 2048);
        place("head.weight".into(), vec![64, 16], 2048);
        for e in 0..experts {
            place(format!("experts.{e}.w"), vec![rows, cols], leg);
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut data = vec![0u8; 4096];
        for e in 0..experts {
            data.extend(std::iter::repeat_n(e as u8 + 1, leg));
        }
        let snapshot = home.path().join("snapshot");
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend(data);
        std::fs::write(snapshot.join("model.safetensors"), file).expect("weights");

        let artifact = home.path().join("tiny_moe.zt");
        run(
            ImportOptions {
                source: snapshot.to_string_lossy().into_owned(),
                spec: Some(SpecTarget {
                    arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                    importer: None,
                }),
                out: Some(artifact.clone()),
                force: true,
                ..ImportOptions::default()
            },
            &mut NoopObserver,
        )
        .unwrap_or_else(|why| panic!("{why:#}"));

        let src = ztensor::Source::open(&artifact).expect("the artifact opens");
        let bank = src
            .tensor("bank")
            .expect("the bank is stored under its own name");
        assert_eq!(bank.shape(), [experts as u64, rows as u64, cols as u64]);
        let bytes = bank.map().expect("the bank maps");
        assert_eq!(bytes.len(), experts * leg);
        for (e, expert) in bytes.chunks(leg).enumerate() {
            assert!(
                expert.iter().all(|&byte| byte == e as u8 + 1),
                "expert {e}'s rows are not at index {e} of the leading axis"
            );
        }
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
                    arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                    importer: None,
                }),
                out: Some(artifact.clone()),
                force: true,
                ..ImportOptions::default()
            };
            run(options, &mut NoopObserver).unwrap_or_else(|why| panic!("{why:#}"));
            let written = checkpoint::file::read::parse_metadata(&artifact).expect("artifact");
            (written.profiled())
                .filter(|object| object.profile.as_deref() == Some(ztensor::vocab::TOKENIZER))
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

    /// A program declaring a projection at a quantized dtype is imported as
    /// it declares it: a release's bf16 projection lands as a u4g64 plane,
    /// for no deployment. Qwen 3.5's `dtype` declares its trunk's so.
    #[test]
    fn a_projection_declared_u4g64_is_imported_to_a_u4g64_plane() {
        let declared = poem_compiler::catalog::parse(
            "qwen35(layers=4,size=d0p8b,trunk_dtype=u4g64)-bf16-kv-bf16",
        )
        .expect("qwen35 takes a dtype")
        .declared_weights()
        .expect("declared");
        let at = |name: &str| {
            declared
                .iter()
                .find(|w| w.name == name)
                .unwrap_or_else(|| panic!("`{name}` is declared"))
                .dtype
        };
        assert_eq!(at("layers.3.attn.o_proj"), poem::Dtype::U4g64);
        assert_eq!(at("layers.0.mlp.gate_up"), poem::Dtype::U4g64);
        assert_eq!(at("layers.0.mlp.down"), poem::Dtype::U4g64);
        assert_eq!(at("embed"), poem::Dtype::Bf16);

        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let entry = home.path().join("tiny_u4.poem");
        std::fs::write(
            &entry,
            r#"
def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    b.read(s.embed, "embed.weight")
    b.read(s.head, "head.weight")

def model():
    return program(
    struct(embed = embed(64, 64), head = linear(64, 64, dtype.u4g64), layers = [1]),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");
        let snapshot = home.path().join("snapshot");
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        let header = r#"{"embed.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[0,8192]},"head.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[8192,16384]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend(std::iter::repeat_n(0u8, 16384));
        std::fs::write(snapshot.join("model.safetensors"), file).expect("weights");
        let artifact = home.path().join("tiny_u4.zt");
        run(
            ImportOptions {
                source: snapshot.to_string_lossy().into_owned(),
                spec: Some(SpecTarget {
                    arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                    importer: None,
                }),
                out: Some(artifact.clone()),
                force: true,
                ..ImportOptions::default()
            },
            &mut NoopObserver,
        )
        .unwrap_or_else(|why| panic!("{why:#}"));
        let src = checkpoint::file::snapshot::open(&artifact).expect("open");
        let formats = poem_compiler::catalog::artifact_formats(&src).expect("formats");
        assert_eq!(
            formats.get("head"),
            Some(&poem::Dtype::U4g64),
            "{formats:?}"
        );
        assert_eq!(
            formats.get("embed"),
            Some(&poem::Dtype::Bf16),
            "{formats:?}"
        );
        runtime::catalog::clear_program();
    }

    /// `--delete-source` keeps the source where the artifact does not load
    /// on this machine and the user named no platform it is for; naming one
    /// is the user's word that the artifact is for another machine.
    #[test]
    fn a_source_is_kept_where_its_artifact_does_not_load_here_and_none_is_named() {
        let here = vec![(default_host_platform(), "no kernel".to_string())];
        let kept = source_kept(&here, None).expect("the source is kept");
        assert!(kept.contains("the source is kept"), "{kept}");
        assert_eq!(source_kept(&here, Some(default_host_platform())), None);
        assert_eq!(source_kept(&here, Some(Platform::Vulkan)), None);
        assert_eq!(source_kept(&[], None), None);
    }

    /// An artifact laying a weight out as bare e4m3 codes, its scales
    /// another object, is refused at load by the weight's name, on every
    /// platform, as a layout to import again; it panics nowhere.
    #[test]
    fn a_weight_stored_as_bare_codes_is_refused_by_name_at_load() {
        use checkpoint::types::{Encoding, TensorDecl, TensorId};
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let entry = home.path().join("tiny_split.poem");
        std::fs::write(
            &entry,
            r#"
def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    b.read(s.embed, "embed.weight")
    b.read(s.head, "head.weight")

def model():
    return program(
    struct(embed = embed(64, 64), head = linear(64, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");
        let artifact = home.path().join("split.zt");
        let mut writer =
            checkpoint::file::write::Writer::create(&artifact, &Default::default()).expect("opens");
        let planes: [(&str, poem::Dtype, Vec<i64>, usize); 3] = [
            ("embed", poem::Dtype::Bf16, vec![64, 64], 2),
            ("head", poem::Dtype::E4m3, vec![64, 64], 1),
            ("head.scales", poem::Dtype::F32, vec![1, 1], 4),
        ];
        for (id, (name, dtype, shape, width)) in planes.into_iter().enumerate() {
            let bytes = vec![0u8; shape.iter().product::<i64>() as usize * width];
            let decl = TensorDecl {
                id: TensorId(u32::try_from(id).expect("an id")),
                name: name.to_string(),
                shape,
                encoding: Encoding::Raw(dtype),
                alignment: 1,
                visibility: Default::default(),
            };
            writer.add_tensor(&decl, &bytes).expect("a plane");
        }
        writer
            .add_profiled(ztensor::vocab::CONFIG, CONFIG_OBJECT, b"{}")
            .expect("its config");
        writer.finish().expect("it closes");

        let arch = runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new());
        for platform in PROVEN_ON {
            let why = runtime::catalog::serve_program(&arch, &artifact, Some(platform), &[])
                .err()
                .unwrap_or_else(|| panic!("on {platform:?}, a bare plane of codes serves"));
            assert!(
                why.0.contains("`head` is stored as bare e4m3 elements")
                    && why.0.contains("Import it again."),
                "on {platform:?}: {}",
                why.0
            );
        }
        runtime::catalog::clear_program();
    }

    /// An import told a platform whose kernels read a gated unit's rows
    /// interleaved lays them so, for that platform to read as they lie and
    /// every other to refuse; told none, it lays them in row order.
    #[test]
    fn a_gated_unit_is_laid_in_the_row_order_of_the_platform_told() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        tiny_lm(home.path());
        std::fs::write(
            home.path().join("lib/mlp.poem"),
            include_str!("../../../models/lib/mlp.poem"),
        )
        .expect("mlp.poem");
        let entry = home.path().join("tiny_gated.poem");
        std::fs::write(
            &entry,
            r#"
load("./lib/checkpoints.poem", "read_weight")
load("./lib/mlp.poem", "gating", "glu")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    output("logits", s.head(s.down(glu(s.gate(x), gating.swiglu(), up = s.up(x)))))

def checkpoints(b, s):
    for name in ["embed", "gate", "up", "down", "head"]:
        read_weight(b, getattr(s, name), name + ".weight")

def model():
    return program(
    struct(
        embed = embed(64, 128),
        gate = linear(128, 128),
        up = linear(128, 128),
        down = linear(128, 128),
        head = linear(128, 64),
        layers = [1],
    ),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");
        let tensors = [
            ("embed", [64, 128]),
            ("gate", [128, 128]),
            ("up", [128, 128]),
            ("down", [128, 128]),
            ("head", [64, 128]),
        ];
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, shape) in &tensors {
            let start = data.len();
            let count: usize = shape.iter().product();
            data.extend((0..count).flat_map(|at| (0x3c00 + (at / 128) as u16).to_le_bytes()));
            header.insert(
                format!("{name}.weight"),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let header = serde_json::Value::Object(header).to_string();
        let snapshot = home.path().join("snapshot");
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        let file = [
            &(header.len() as u64).to_le_bytes(),
            header.as_bytes(),
            &data,
        ]
        .concat();
        std::fs::write(snapshot.join("model.safetensors"), file).expect("weights");

        let out = home.path().join("gated.zt");
        let import = |platform| {
            let options = ImportOptions {
                source: snapshot.to_string_lossy().into_owned(),
                spec: Some(SpecTarget {
                    arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                    importer: None,
                }),
                out: Some(out.clone()),
                platform,
                rows_for: platform,
                ..ImportOptions::default()
            };
            let did = run(options, &mut NoopObserver).unwrap_or_else(|why| panic!("{why:#}"));
            let src = checkpoint::file::snapshot::open(&out).expect("it opens");
            let name = "gate_up";
            let rows = src
                .get(name)
                .expect("it is stored joined")
                .bytes()
                .expect("its rows");
            let arch = runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new());
            let metal = Some(Platform::Metal);
            let served = runtime::catalog::serve_program(&arch, &out, metal, &[])
                .unwrap_or_else(|why| panic!("{}", why.0));
            let contract = served.contract(&src, Platform::Metal);
            let lies = contract.expect("Metal reads it").reads_as_stored(name);
            let block = poem::import::interleaved_in(&src, name);
            (did, rows.to_vec(), block, lies)
        };
        let (_, plain, block, lies) = import(None);
        assert_eq!((block, lies), (None, false), "Metal lays it at load");
        let (did, laid, block, lies) = import(Some(Platform::Metal));
        assert!(lies, "Metal reads it where it lies");
        let block = u64::from(block.expect("it is laid as Metal reads it"));
        for row in 0..256 {
            let at = poem_ir::gate_up_row(row, 256, block) as usize * 256;
            let from = row as usize * 256;
            assert_eq!(laid[at..at + 256], plain[from..from + 256], "row {row}");
        }
        assert!(
            matches!(&did, Outcome::Did(said) if said.contains("does not load on Cuda: ")
                && said.contains("again without `--platform metal`")),
            "{did:?}"
        );
        assert!(matches!(import(Some(Platform::Metal)).0, Outcome::Noop(_)));
        assert_eq!(import(None).1, plain, "told no platform, it is laid again");
        runtime::catalog::clear_program();
    }

    /// An artifact that loads on some platform but not on every one is
    /// kept, each other platform warned of; one asked for a platform it
    /// does not load on is refused and removed. A split of f16 rows by heads
    /// has a kernel on CUDA and none on Metal, and Vulkan computes no f16.
    #[test]
    fn an_artifact_kept_loads_on_some_platform_and_on_the_one_named() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        tiny_lm(home.path());
        let entry = home.path().join("tiny_f16.poem");
        std::fs::write(
            &entry,
            r#"
load("./lib/checkpoints.poem", "read_weight")

def forward(s, inputs):
    rows = s.embed(inputs.tokens()).cast(dtype.f16)
    left, _ = ops.gather.split_heads(rows, 2, 16, 16)
    output("logits", s.head(left.cast(dtype.bf16)))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")

def model():
    return program(
    struct(embed = embed(64, 64), head = linear(32, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
)
"#,
        )
        .expect("entry");
        let snapshot = home.path().join("snapshot");
        std::fs::create_dir_all(&snapshot).expect("snapshot");
        let header = r#"{"embed.weight":{"dtype":"BF16","shape":[64,64],"data_offsets":[0,8192]},"head.weight":{"dtype":"BF16","shape":[64,32],"data_offsets":[8192,12288]}}"#;
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend(std::iter::repeat_n(0u8, 12288));
        std::fs::write(snapshot.join("model.safetensors"), file).expect("weights");
        let import = |out: &Path, platform| {
            run(
                ImportOptions {
                    source: snapshot.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    out: Some(out.to_path_buf()),
                    force: true,
                    platform,
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
        };

        let kept = home.path().join("kept.zt");
        let said = match import(&kept, None).unwrap_or_else(|why| panic!("{why:#}")) {
            Outcome::Did(said) => said,
            other => panic!("it imports: {other:?}"),
        };
        assert!(kept.is_file(), "an artifact CUDA loads is kept");
        let last = said.lines().last().unwrap_or_default();
        assert!(
            said.contains("does not load on Metal: ")
                && last.contains("does not load on Vulkan: ")
                && said.matches("`gather.split_heads`").count() == 1
                && last.ends_with("It loads on Cuda."),
            "the platforms it does not load on are said last: {said}"
        );
        let named = home.path().join("for_cuda.zt");
        import(&named, Some(Platform::Cuda)).unwrap_or_else(|why| panic!("{why:#}"));
        assert!(
            named.is_file(),
            "an artifact the named platform loads is kept"
        );

        let refused = home.path().join("for_metal.zt");
        let why = import(&refused, Some(Platform::Metal))
            .expect_err("an artifact the named platform does not load is refused");
        let why = format!("{why:#}");
        assert!(
            why.contains("does not load on Metal, the platform it is for"),
            "{why}"
        );
        assert!(why.contains("It has been removed."), "{why}");
        assert!(!refused.exists(), "the refused artifact is removed");
        runtime::catalog::clear_program();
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

        // Each weight as the program declares it: no target.
        {
            let artifact = home.path().join("tiny.zt");
            run(
                ImportOptions {
                    source: snapshot.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    out: Some(artifact.clone()),
                    force: true,
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
            .unwrap_or_else(|why| panic!("{why:#}"));

            // Its configuration is the object the config profile names.
            let written = checkpoint::file::read::parse_metadata(&artifact).expect("metadata");
            let config = written
                .profiled_object(CONFIG_OBJECT)
                .expect("a configuration");
            assert_eq!(config.profile.as_deref(), Some(ztensor::vocab::CONFIG));
            assert_eq!(
                checkpoint::file::read::read_object(&written, CONFIG_OBJECT).expect("read"),
                Some(b"{}".to_vec())
            );
            // It names no program: the one serving it is stated.
            let checked = crate::check::of_zt_file("tiny.zt", &artifact, Platform::Cuda, None);
            let reason = checked.reason.unwrap_or_default();
            assert!(reason.contains("`--arch"), "{reason}");
            let src = checkpoint::file::snapshot::open(&artifact).expect("open");
            let formats = poem_compiler::catalog::artifact_formats(&src).expect("formats");
            assert_eq!(
                formats.keys().map(String::as_str).collect::<Vec<_>>(),
                ["embed", "head"]
            );
            let served = runtime::catalog::serve_program(
                &runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                &artifact,
                Some(Platform::Cuda),
                &[],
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

    /// `--precision` imports each group at the dtype the model's
    /// `precisions(target)` states, else at the target: a release's bf16
    /// projection lands as u4g64 planes, its table and head wide. A target
    /// a weight cannot be held at is refused by the weight's name before an
    /// artifact is written, with the targets the model takes; a weight the
    /// release stores quantized is kept as stored.
    #[test]
    fn an_import_at_a_precision_lays_each_group_as_the_model_states() {
        use poem::Dtype;
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let home = home.path();
        tiny_lm(home);
        let entry = |k: u64| {
            let entry = home.join(format!("held_{k}.poem"));
            std::fs::write(
                &entry,
                format!(
                    r#"
load("./lib/checkpoints.poem", "read_weight", "told")

def forward(s, inputs):
    output("logits", s.head(s.proj(s.embed(inputs.tokens()))))

def read(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.proj, "proj.weight", quantized = "read")
    read_weight(b, s.head, "head.weight")

def checkpoints(b, s):
    return [checkpoint("hf", told = told, recognizes = lambda ckpt: has("proj.weight"), extra = read)]

def model():
    def precisions(target):
        return {{"table": compute(target), "head": compute(target)}}

    return program(
    struct(embed = embed(64, {k}, group = "table"), proj = linear({k}, 128, group = "proj"), head = linear(128, 64, group = "head"), layers = [1]),
    forward,
    checkpoints = checkpoints,
    precisions = precisions,
)
"#
                ),
            )
            .expect("entry");
            entry
        };
        type Plane = (&'static str, &'static str, Vec<u64>, u64);
        let release = |name: &str, planes: &[Plane]| {
            let dir = home.join(name);
            std::fs::create_dir_all(&dir).expect("snapshot");
            let mut header = Vec::new();
            let mut at = 0;
            for (name, dtype, shape, width) in planes {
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
            dir
        };
        let wide = |k: u64| -> Vec<Plane> {
            vec![
                ("embed.weight", "BF16", vec![64, k], 2),
                ("proj.weight", "BF16", vec![128, k], 2),
                ("head.weight", "BF16", vec![64, 128], 2),
            ]
        };
        let import = |entry: &Path, dir: &Path, out: &Path| {
            run(
                ImportOptions {
                    source: dir.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    precision: Some(Dtype::U4g64),
                    out: Some(out.to_path_buf()),
                    force: true,
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
        };
        let formats = |artifact: &Path| {
            let src = checkpoint::file::snapshot::open(artifact).expect("open");
            poem_compiler::catalog::artifact_formats(&src).expect("formats")
        };

        // The projection at u4g64, its codes and each group's scale and
        // offset; the table and the head at bf16, as the model states.
        let artifact = home.join("held.zt");
        import(&entry(256), &release("wide", &wide(256)), &artifact)
            .unwrap_or_else(|why| panic!("{why:#}"));
        let stated = formats(&artifact);
        assert_eq!(stated["proj"], Dtype::U4g64, "{stated:?}");
        assert_eq!(stated["embed"], Dtype::Bf16, "{stated:?}");
        assert_eq!(stated["head"], Dtype::Bf16, "{stated:?}");
        let metadata = parse_metadata(&artifact).expect("metadata");
        let bytes = |name: &str| metadata.tensor_by_name(name).map(|t| t.span_bytes);
        assert_eq!(bytes("proj"), Some(128 * 256 / 2));
        assert_eq!(bytes("embed"), Some(64 * 256 * 2));
        let factors: u64 = metadata
            .weights()
            .filter(|t| t.name.starts_with("proj."))
            .map(|t| t.span_bytes)
            .sum();
        assert_eq!(factors, 2 * 128 * (256 / 64) * 2);

        // A projection contracting over 96 is no whole number of u4g64's
        // groups: refused by its name, with what the model takes, and no
        // artifact written.
        let refused = home.join("refused.zt");
        let why = import(&entry(96), &release("narrow", &wide(96)), &refused)
            .expect_err("a contraction of 96 is no whole number of 64-code groups");
        let why = format!("{why:#}");
        for named in [
            "--precision u4g64",
            "`proj` contracts over 96",
            "it takes",
            "u4g32",
        ] {
            assert!(why.contains(named), "{named}: {why}");
        }
        assert!(!refused.exists());

        // A release's block FP8 projection is kept as it is stored.
        let mut fp8 = wide(256);
        fp8[1] = ("proj.weight", "F8_E4M3", vec![128, 256], 1);
        fp8.push(("proj.weight_scale_inv", "F32", vec![1, 2], 4));
        let kept = home.join("kept.zt");
        import(&entry(256), &release("fp8", &fp8), &kept).unwrap_or_else(|why| panic!("{why:#}"));
        let stated = formats(&kept);
        assert_eq!(stated["proj"], Dtype::E4m3tile128, "{stated:?}");
        assert_eq!(stated["head"], Dtype::Bf16, "{stated:?}");
        runtime::catalog::clear_program();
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
load("./lib/checkpoints.poem", "read_weight", "told")

def forward(s, inputs):
    output("logits", s.head(s.proj(s.embed(inputs.tokens()))))

def read(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.proj, "proj.weight", quantized = "read")
    read_weight(b, s.head, "head.weight")

def checkpoints(b, s):
    return [checkpoint("hf", told = told, recognizes = lambda ckpt: has("proj.weight"), extra = read)]

def model():
    return program(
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
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    out: Some(artifact.clone()),
                    force: true,
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
            .unwrap_or_else(|why| panic!("{format:?}: {why:#}"));

            let src = checkpoint::file::snapshot::open(&artifact).expect("open");
            let stated = poem_compiler::catalog::artifact_formats(&src).expect("formats");
            assert_eq!(stated["proj"], format);
            let served = runtime::catalog::serve_program(
                &runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                &artifact,
                Some(Platform::Cuda),
                &[],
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
            // Block FP8's codes are scaled by the plane their object's type
            // states, read from it as the import recorded it: no name beside
            // them is looked for.
            let codes = metadata.tensor_by_name("proj").expect("proj");
            let factors = (format != Dtype::Nvfp4).then(|| "proj.scales".to_string());
            assert_eq!(codes.factors, factors, "{format:?}");
            assert_eq!(
                checkpoint::file::typed_factors(&src, "proj"),
                Some(factors.clone()),
                "{format:?}"
            );
            let sources = checkpoint::file::Sources::new(&metadata);
            assert_eq!(
                sources.fp8_block_scale(codes).map(|t| t.name.clone()),
                factors,
                "{format:?}"
            );
            checkpoint::plan::compile(&metadata, &contract, decode_target())
                .unwrap_or_else(|why| panic!("{format:?}: {why}"));
            runtime::catalog::clear_program();
        }
    }
}
