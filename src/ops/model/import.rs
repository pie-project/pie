use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;

use checkpoint::contract::{BiasBy, Expr, ModelContract, ScaleFactor};
use checkpoint::executor::Progress;
use checkpoint::executor::sink::TensorSink;
use checkpoint::file::meta::{SOURCE_ENCODING_KEY, SOURCE_KEY, VERSION_KEY, meta_name};
use checkpoint::file::read::{parse_attributes, parse_metadata};
use checkpoint::file::write::Writer;
use checkpoint::file::{Attributes, Metadata, RawTensor};
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, LoadPlan, StorageInstr, StorageTarget};
use checkpoint::types::{CheckpointFormat, Encoding, FileId, TensorDecl, TensorId, Visibility};
use checkpoint::verify::ContractView;
use runtime::engine::load::Platform;
use server::weights::CONFIG_OBJECT;

pub const AUX_PREFIX: &str = "aux.";

pub(crate) fn pie_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[derive(Args, Debug)]
pub struct ImportArgs {
    pub source: String,
    #[arg(long, value_name = "SOURCE")]
    pub aux: Option<String>,
    #[arg(long, value_name = "NAME", conflicts_with = "aux")]
    pub drafter: Option<String>,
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
    /// The commit to import, by its full sha; the hub must resolve it to itself.
    #[arg(long, value_name = "COMMIT")]
    pub revision: Option<String>,
    /// Exit when standard input closes, so an import never outlives the program that started it.
    #[arg(long)]
    pub parent_stdin: bool,
}

struct Consumed<'a> {
    metadata: &'a Metadata,
    /// The drafter head's own files, when pie fetched them for this import.
    head: Option<Metadata>,
}

impl Drop for Consumed<'_> {
    fn drop(&mut self) {
        let _ = remove_source_files(self.metadata);
        if let Some(head) = &self.head {
            let _ = remove_source_files(head);
        }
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

/// Source files (including shared `~/.cache/huggingface` snapshots) are NEVER
/// deleted or hole-punched unless the caller explicitly asks for
/// `--consume-source` (or `--delete-source`, handled separately after verify).
fn should_consume_source(args: &ImportArgs, _source_fetched: bool) -> bool {
    !args.keep_source && !args.delete_source && args.consume_source
}

pub fn run(
    mut args: ImportArgs,
    global: &crate::args::GlobalArgs,
    json: bool,
) -> Result<crate::ui::Answer> {
    if args.parent_stdin {
        // Stopping here leaves what a kill leaves: the next import resumes
        // the download, and discards a source a conversion was consuming.
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
            eprintln!("import: standard input closed; stopping");
            std::process::exit(1);
        });
    }
    let wanted = args.source.to_ascii_lowercase().replace("--", "/");
    let for_target: Vec<&poem::star::Published> = runtime::catalog::catalog()
        .published()
        .filter(|p| p.target.to_ascii_lowercase() == wanted)
        .collect();
    let drafter = match args.drafter.take() {
        Some(name) if name.eq_ignore_ascii_case("none") => None,
        Some(name) => Some(name),
        None if args.aux.is_none() && args.deployment.is_none() => for_target.first().map(|p| {
            println!(
                "import: {} publishes the `{}` drafter for {}; importing with it \
                     (`--drafter none` imports without)",
                p.deployment, p.drafter, args.source
            );
            p.drafter.clone()
        }),
        None => None,
    };
    if let Some(name) = drafter {
        let Some(published) = for_target
            .iter()
            .find(|p| p.drafter.eq_ignore_ascii_case(&name))
        else {
            let known: Vec<String> = for_target
                .iter()
                .map(|p| format!("`{}` ({})", p.drafter, p.head))
                .collect();
            bail!(
                "--drafter {name}: no published head of that name for {} in this build; {}",
                args.source,
                if known.is_empty() {
                    "this build knows no head for that target — pass the head with `--aux` and \
                     the deployment with `--deployment`"
                        .to_string()
                } else {
                    format!("it knows {}", known.join(", "))
                }
            );
        };
        args.aux = Some(published.head.to_string());
        if args.deployment.is_none() {
            args.deployment = Some(published.deployment.to_string());
        }
    }
    if let Some(name) = args.deployment.as_deref() {
        runtime::engine::load::deployment(name)
            .map_err(|why| anyhow!("--deployment {name}: {why:#}"))?;
    }
    let mut source = resolve_source(&args.source, args.revision.as_deref(), json)?;
    if consuming_marker(&source.path).is_file() {
        bail!(
            "{}: a consuming import of this source died partway (`{CONSUMING_MARKER}` is \
             beside it), so its weight files are holes where they were read and would \
             convert to zeros. Delete the snapshot and fetch it again — a re-download alone \
             does not notice, since the files keep their sizes.",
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
        None => store_path(&source.name),
    };
    let mut overlay = match &args.aux {
        Some(spec) => {
            let head = resolve_source(spec, None, json)?;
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
        return overlay_onto_artifact(&args, &source, metadata, overlay, global, json);
    }

    let clobbered: Vec<&str> = metadata
        .files
        .iter()
        .map(|file| file.path.as_str())
        .filter(|path| same_file(Path::new(path), &out_file))
        .collect();
    if !clobbered.is_empty() {
        bail!(
            "{} is both the source and the destination; an import that overwrote \
             its own input would destroy the weights it was reading. Pass \
             `--out <path>` to write it somewhere else.",
            crate::ui::short_path(&out_file),
        );
    }
    if metadata
        .files
        .iter()
        .all(|file| file.format == CheckpointFormat::Zt)
        && !args.force
    {
        if args.delete_source {
            println!("  (--delete-source has nothing to do: the source is the artifact)");
        }
        // An artifact imported before its programs were compiled at import
        // gets them here.
        if let Ok(platform) = engine_or_refuse(global) {
            for file in &metadata.files {
                prepare_neural_engine(Path::new(&file.path), platform);
            }
        }
        return Ok(crate::ui::Answer::noop(format!(
            "{} is already pie's own format; nothing to convert",
            source.name
        )));
    }
    let platform = engine_or_refuse(global)?;
    if out_file.exists() && !args.force {
        if let Some(reason) = staleness(
            &out_file,
            platform,
            &source.origin,
            args.deployment.as_deref(),
        ) {
            println!(
                "{}: rebuilding {} ({reason})",
                source.name,
                out_file.display()
            );
        } else {
            let up_to_date = format!(
                "{} is up to date at {}",
                source.name,
                crate::ui::short_path(&out_file)
            );
            if args.delete_source {
                println!("{up_to_date}");
                if args.dry_run {
                    report_would_delete(&metadata);
                    return Ok(crate::ui::Answer::noop("dry run: nothing was deleted"));
                }
                delete_source(&source.name, &metadata, &out_file)?;
                return Ok(crate::ui::Answer::did("deleted the source files"));
            }
            return Ok(crate::ui::Answer::noop(up_to_date));
        }
    }

    let mut opened = runtime::engine::load::open_source(&source.path)?;
    if let Some(overlay) = &overlay {
        let head = ztensor::Source::open(&overlay.path)
            .with_context(|| format!("open {}", overlay.path.display()))?;
        opened = ztensor::Source::merge(vec![opened, head])
            .with_context(|| "merge the overlay into the checkpoint's name space")?;
        merge_metadata(&mut metadata, overlay.metadata.clone());
    }
    let metadata = metadata;
    let (deployment, contract) = choose_deployment(
        args.deployment.as_deref(),
        &opened,
        &metadata,
        platform,
        &source.path,
    )?;
    let deployment = deployment.as_str();
    drop(opened);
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
    println!(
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

    let tokenizer = compile_tokenizer(&source, &metadata)?;
    match &tokenizer {
        Some(canonical) => println!(
            "convert: tokenizer compiled to {} ({} KiB)",
            tokenizer::canonical::VERSION,
            canonical.byte_size() / 1024
        ),
        None => println!(
            "convert: no tokenizer beside the weights — the artifact will carry none, \
             and serving it needs one from elsewhere"
        ),
    }
    let config = match carry_config(&source)? {
        Some(bytes) => {
            println!(
                "convert: carrying the checkpoint's config.json ({} bytes) as {CONFIG_OBJECT}",
                bytes.len()
            );
            Some(bytes)
        }
        None => match attributes.as_ref().filter(|a| !a.is_empty()) {
            Some(attributes) => {
                let bytes = attributes.to_json().into_bytes();
                println!(
                    "convert: no config.json beside the weights; carrying the GGUF's own \
                     key-value block ({} bytes) as {CONFIG_OBJECT} instead",
                    bytes.len()
                );
                Some(bytes)
            }
            None => {
                println!(
                    "convert: no config.json beside the weights; carrying empty {{}} as {CONFIG_OBJECT}"
                );
                Some(b"{}".to_vec())
            }
        },
    };

    let consume = should_consume_source(&args, source.fetched);
    let copy_bytes: u64 = split.copies.iter().map(|copy| copy.raw.span_bytes).sum();

    let mut meta: Vec<(String, Vec<u8>)> = Vec::new();
    if let Some(canonical) = &tokenizer {
        for (path, bytes) in canonical.objects() {
            meta.push((meta_name(path), bytes.to_vec()));
        }
    }
    if let Some(config) = &config {
        meta.push((meta_name(CONFIG_OBJECT), config.clone()));
    }
    for (folder, bytes) in carry_component_configs(&source)? {
        let object = component_config_object(&folder);
        println!(
            "convert: carrying the {folder} component's config.json ({} bytes) as {object}",
            bytes.len()
        );
        meta.push((meta_name(&object), bytes));
    }

    let started = std::time::Instant::now();
    let mut bar = ProgressLine::new(json);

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

    let stamp = stamp_of_deployment(deployment, platform)?;
    let trace = runtime::engine::load::trace(deployment, platform)?;
    let ranked = tune::serving_sequence(&trace);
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
            println!(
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
        println!(
            "dry run: would decode {} (reading {}) and copy {} through",
            crate::ui::bytes(decoded),
            crate::ui::bytes(decode_bytes),
            crate::ui::bytes(copy_bytes)
        );
        println!(
            "{}",
            peak_sentence(
                source_bytes(&metadata),
                decoded,
                copy_bytes,
                plan.is_some() && !ordered,
                consume,
            )
        );
        return Ok(crate::ui::Answer::noop(format!(
            "dry run: would write {} as `{deployment}`",
            crate::ui::short_path(&specialized_path(
                &out_file,
                &source.name,
                &stamp,
                args.out.as_deref()
            ))
        )));
    }
    if let Some(marker) = consume.then(|| consuming_marker(&source.path)) {
        std::fs::write(&marker, out_file.to_string_lossy().as_bytes())
            .with_context(|| format!("cannot mark {} as being consumed", marker.display()))?;
    }
    let mut spool = match &plan {
        Some(plan) if !ordered => {
            let mut spool = Spool::create(&out_file)?;
            let mut execution = checkpoint::executor::Execution::new(plan, &base)
                .streaming()
                .sink(&mut spool);
            if let Some(ledger) = &ledger {
                execution = execution.consuming(ledger);
            }
            execution
                .progress(&mut |progress| {
                    bar.render(&Progress {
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
    let mut writer = Writer::create_serving(&out_file, &provenance, stamp.clone())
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
    if consume {
        println!(
            "import: consuming the source as it is read; {} will not survive this run",
            if source.fetched {
                "the snapshot just downloaded"
            } else {
                "the source files"
            }
        );
    }
    let head = overlay.as_mut().and_then(|overlay| overlay.fetched.take());
    let consumed = consume.then(|| Consumed {
        metadata: &metadata,
        head,
    });
    let written_bytes = write_artifact(
        &mut writer,
        &entries,
        plan.as_ref(),
        &base,
        spool.as_mut(),
        &mut bar,
        decode_bytes,
        copy_bytes,
        ledger.as_ref(),
    )?;
    writer
        .finish()
        .map_err(|err| anyhow!("cannot write the artifact: {err}"))?;
    drop(spool);
    drop(overlay);
    let out_file = name_the_specialization(out_file, &source.name, &stamp, args.out.as_deref())?;
    if let Err(why) = runtime::engine::load::verify_artifact(&out_file, platform) {
        let removed = std::fs::remove_file(&out_file).is_ok();
        bail!(
            "{}: this import wrote an artifact no boot on this box can load ({why:#}).{}",
            crate::ui::short_path(&out_file),
            if removed {
                " It has been removed."
            } else {
                " It could not be removed; delete it by hand."
            },
        );
    }

    prepare_neural_engine(&out_file, platform);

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
        println!(
            "{}: consumed {} source file(s), {}",
            source.name,
            metadata.files.len(),
            crate::ui::bytes(source_bytes(&metadata))
        );
    }
    let _ = global;
    Ok(crate::ui::Answer::did(did))
}

fn overlay_onto_artifact(
    args: &ImportArgs,
    source: &Source,
    mut metadata: Metadata,
    overlay: &Overlay,
    global: &crate::args::GlobalArgs,
    json: bool,
) -> Result<crate::ui::Answer> {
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
    let platform = engine_or_refuse(global)?;
    let base_file = source.path.clone();
    let before = checkpoint::file::serve::stamp_of(&base_file)
        .map_err(|err| anyhow!("cannot read {}: {err}", base_file.display()))?
        .ok_or_else(|| {
            anyhow!(
                "{} carries no serving stamp; an overlay lands on an artifact `pie model \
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
    println!(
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
    let ranked = tune::serving_sequence(&trace);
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
        return Ok(crate::ui::Answer::noop(format!(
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
    let mut bar = ProgressLine::new(json);
    let base = source.base();
    let mut spool = match &plan {
        Some(plan) if !ordered => {
            let mut spool = Spool::create(&base_file)?;
            checkpoint::executor::Execution::new(plan, &base)
                .streaming()
                .sink(&mut spool)
                .progress(&mut |progress| {
                    bar.render(&Progress {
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
        let written = write_artifact(
            &mut writer,
            &entries,
            plan.as_ref(),
            &base,
            spool.as_mut(),
            &mut bar,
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
    prepare_neural_engine(&renamed, platform);
    Ok(crate::ui::Answer::did(format!(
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
    /// The head's source, when pie downloaded it: consumed with the target.
    fetched: Option<Metadata>,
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
    println!(
        "convert: overlaying {} tensor(s) ({}) from {} under `{AUX_PREFIX}`",
        tensors.len(),
        crate::ui::bytes(copied),
        crate::ui::short_path(&head.path),
    );
    Ok(Overlay {
        path,
        metadata: staged,
        fetched: head.fetched.then_some(metadata),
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
    println!(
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
    println!(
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

/// Deletes `path` and the blob it links to; a file already gone (a spool
/// the import released as it read) is deleted.
fn remove_cache_file(path: &Path) -> Result<()> {
    let stat = match std::fs::symlink_metadata(path) {
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        stat => stat.with_context(|| format!("cannot stat {}", path.display()))?,
    };
    let target = stat
        .file_type()
        .is_symlink()
        .then(|| std::fs::canonicalize(path).ok())
        .flatten();
    std::fs::remove_file(path).with_context(|| format!("cannot delete {}", path.display()))?;
    if let Some(target) = target {
        std::fs::remove_file(&target)
            .with_context(|| format!("cannot delete {}", target.display()))?;
    }
    Ok(())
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

pub(crate) struct ProgressLine {
    bar: crate::ui::Bar,
    current: String,
    /// Under the global `--json`, progress is JSON lines on stdout instead of the bar.
    json: Option<crate::ui::JsonProgress>,
}

impl ProgressLine {
    pub(crate) fn new(json: bool) -> Self {
        Self {
            bar: crate::ui::Bar::new(),
            current: String::new(),
            json: json.then(|| crate::ui::JsonProgress::new("convert")),
        }
    }

    pub(crate) fn render(&mut self, progress: &Progress<'_>) {
        if let Some(name) = progress.finalized {
            self.current = name.to_string();
        }
        if let Some(json) = &self.json {
            json.emit(progress.read_bytes, progress.total_read_bytes);
            return;
        }
        self.bar.draw(
            progress.read_bytes,
            progress.total_read_bytes,
            &self.current,
        );
    }

    pub(crate) fn finish(&mut self) {
        self.bar.finish();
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

pub(crate) struct Source {
    pub(crate) path: PathBuf,
    pub(crate) name: String,
    pub(crate) origin: String,
    pub(crate) fetched: bool,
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

pub(crate) fn resolve_source(source: &str, revision: Option<&str>, json: bool) -> Result<Source> {
    let path = Path::new(source);
    if path.exists() {
        if revision.is_some() {
            bail!("--revision pins a commit on the hub, and {source} is a path on this machine");
        }
        let name = if path.is_file() {
            store_archive_name(path).unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("model")
                    .to_string()
            })
        } else {
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("model")
                .to_string()
        };
        let origin = std::fs::canonicalize(path)
            .unwrap_or_else(|_| path.to_path_buf())
            .display()
            .to_string();
        return Ok(Source {
            path: path.to_path_buf(),
            name: store_name(&name),
            origin,
            fetched: false,
        });
    }

    let (snapshot, fetched) = resolve_snapshot(source, revision, json)?;
    Ok(Source {
        path: snapshot,
        name: store_name(source),
        origin: source.to_string(),
        fetched,
    })
}

fn resolve_snapshot(repo_id: &str, revision: Option<&str>, json: bool) -> Result<(PathBuf, bool)> {
    if let Some(revision) = revision
        && (revision.len() != 40
            || !revision
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
    {
        bail!(
            "--revision {revision}: name the commit by its full sha, 40 lowercase hex \
             digits; a branch or a tag can move"
        );
    }
    let repo_dir = crate::local::hf::resolve_cache_dir()
        .join(format!("models--{}", repo_id.replace('/', "--")));
    discard_consumed(&repo_dir)?;
    let snapshots = repo_dir.join("snapshots");
    if let Some(revision) = revision {
        let path = snapshots.join(revision);
        let fetched = !has_weights(&path);
        if fetched {
            crate::ops::model::fetch_snapshot(
                repo_id,
                Some(revision),
                &crate::local::hf::runtime_snapshot_allow_patterns(),
                json,
            )?;
        }
        return Ok((path, fetched));
    }
    let mut fetched = !snapshots.exists();
    if fetched {
        crate::ops::model::fetch_snapshot(
            repo_id,
            None,
            &crate::local::hf::runtime_snapshot_allow_patterns(),
            json,
        )?;
    }
    let entries = std::fs::read_dir(&snapshots)
        .map_err(|_| anyhow!("{repo_id} is neither a path nor a model any registry has"))?;
    let snapshot = entries
        .filter_map(|entry| entry.ok())
        .find(|entry| entry.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|entry| entry.path());
    let Some(path) = snapshot else {
        bail!("{repo_id} has no snapshot under {}", snapshots.display())
    };
    // A snapshot an earlier download left without its weights fetches the rest.
    if !fetched && !has_weights(&path) {
        crate::ops::model::fetch_snapshot(
            repo_id,
            None,
            &crate::local::hf::runtime_snapshot_allow_patterns(),
            json,
        )?;
        fetched = true;
    }
    Ok((path, fetched))
}

/// A consuming import that died left this download's blobs as holes the
/// size of the weights, which a re-download takes as present; pie fetched
/// it, so pie deletes it and fetches it again.
fn discard_consumed(repo_dir: &Path) -> Result<()> {
    let consumed = std::fs::read_dir(repo_dir.join("snapshots")).is_ok_and(|mut entries| {
        entries.any(|entry| entry.is_ok_and(|e| consuming_marker(&e.path()).is_file()))
    });
    if consumed {
        std::fs::remove_dir_all(repo_dir)
            .with_context(|| format!("cannot delete {}", repo_dir.display()))?;
    }
    Ok(())
}

/// Every weight file the snapshot names is there: an index whose download
/// stopped before its shards landed is not a snapshot with weights.
fn has_weights(snapshot: &Path) -> bool {
    checkpoint::file::read::discover_safetensors_files(snapshot)
        .is_ok_and(|files| files.iter().all(|file| file.is_file()))
        || checkpoint::file::read::discover_zt_file(snapshot).is_some()
}

fn store_name(repo_id: &str) -> String {
    repo_id.replace('/', "--")
}

fn same_file(a: &Path, b: &Path) -> bool {
    let canon = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canon(a) == canon(b)
}

fn store_archive_name(path: &Path) -> Option<String> {
    if path.file_name()? != crate::local::store::ARCHIVE_FILE {
        return None;
    }
    Some(path.parent()?.file_name()?.to_str()?.to_string())
}

/// The stamp an artifact of `deployment` is written with.
fn stamp_of_deployment(deployment: &str, platform: Platform) -> Result<checkpoint::serving::Stamp> {
    let row = runtime::engine::load::deployment(deployment)?;
    Ok(
        checkpoint::serving::Stamp::of(&backend_word(platform), deployment)
            .with_package(row.package.name(), &row.package.digest()),
    )
}

pub(crate) fn store_path(name: &str) -> PathBuf {
    crate::local::store::archive_path(name)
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

fn tokenizer_path(source: &Source) -> Option<PathBuf> {
    if source.path.is_file() {
        return None;
    }
    for dir in [source.path.clone(), source.path.join("tokenizer")] {
        let json = dir.join("tokenizer.json");
        if json.exists() {
            return Some(json);
        }
        let tiktoken = dir.join("tiktoken.model");
        if tiktoken.exists() {
            return Some(tiktoken);
        }
    }
    None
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

fn name_the_specialization(
    written: PathBuf,
    slug: &str,
    stamp: &checkpoint::serving::Stamp,
    out: Option<&Path>,
) -> Result<PathBuf> {
    let renamed = specialized_path(&written, slug, stamp, out);
    if renamed == written {
        return Ok(written);
    }
    std::fs::rename(&written, &renamed)
        .map_err(|why| anyhow!("cannot name the artifact {}: {why}", renamed.display()))?;
    Ok(renamed)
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

fn refuse_a_source_no_deployment_in_this_build_claims(checkpoint: &Path) -> anyhow::Error {
    anyhow!(
        "{}: no deployment this build ships claims this checkpoint, so nothing here can say \
         what its planes are. The import performs a deployment's whole landing, so the artifact \
         would hold the source's own tensors under the source's own names — a file that \
         converts, verifies and opens, and that no boot on any box with this catalog can \
         load. `pie model list` prints what a checkpoint identifies as.",
        crate::ui::short_path(checkpoint),
    )
}

/// The backend an artifact is written for: the engine the config names
/// (`engine.type`), which is the one that boots it, else this build's own.
fn engine_or_refuse(global: &crate::args::GlobalArgs) -> Result<Platform> {
    let (doc, label) = match crate::args::config_path(global) {
        Some((path, origin)) => {
            let doc = std::fs::read_to_string(&path).map_err(|why| {
                anyhow!(
                    "cannot read the config ({}) {}: {why}",
                    origin.describe(),
                    path.display()
                )
            })?;
            (Some(doc), Some(path))
        }
        None => (None, None),
    };
    let platform = configured_platform(doc.as_deref()).with_context(|| match &label {
        Some(path) => format!("the config at {}", path.display()),
        None => "engine selection".to_string(),
    })?;
    let Some(platform) = platform.or_else(tune::this_box) else {
        bail!(
            "this pie binary carries no engine, so it cannot say which setup to convert \
             for — and an artifact IS a setup: the backend is stamped in it and printed \
             in its name, and a boot refuses when it disagrees. Rebuild with --features \
             set to cuda or metal."
        );
    };
    if !compiled_in(platform) {
        let source = label
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "the build".to_string());
        bail!(
            "the config at {} names the {} engine and this pie binary carries none; \
             rebuild with --features {}",
            source,
            platform.backend(),
            platform.backend()
        );
    }
    Ok(platform)
}

/// The platform the config document `doc` names in `engine.type`; `None`
/// where there is no document or it names no engine.
fn configured_platform(doc: Option<&str>) -> Result<Option<Platform>> {
    use server::config::EngineKind;
    let Some(doc) = doc else {
        return Ok(None);
    };
    let file: toml::Value = toml::from_str(doc).context("the config is not TOML")?;
    let Some(kind) = server::config::schema::lookup(&file, "engine.type") else {
        return Ok(None);
    };
    let kind: EngineKind = kind
        .clone()
        .try_into()
        .map_err(|why| anyhow!("`engine.type` names no engine: {why}"))?;
    Ok(Some(match kind {
        EngineKind::Cuda => Platform::Cuda,
        EngineKind::Metal => Platform::Metal,
        EngineKind::Vulkan => Platform::Vulkan,
        EngineKind::Wgpu => Platform::Wgpu,
        EngineKind::Xla => Platform::Xla,
        EngineKind::Cerebras => Platform::Cerebras,
        EngineKind::Cpu => Platform::Cuda,
    }))
}

/// Whether this build carries `platform`'s engine.
fn compiled_in(platform: Platform) -> bool {
    server::backend::flavor::compiled_embedded()
        .iter()
        .any(|&(name, built)| built && name == platform.backend())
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
        if !matches!(
            yields(operand, checkpoint, contract),
            Some(Encoding::Raw(_))
        ) {
            decodes = true;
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
        serde_json::from_slice::<serde_json::Value>(&raw)
            .map_err(|err| anyhow!("cannot parse {}: {err}", path.display()))?;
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
    println!(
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
        println!(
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
        println!(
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

pub(crate) fn compile_tokenizer(
    source: &Source,
    metadata: &Metadata,
) -> Result<Option<tokenizer::canonical::CanonicalTokenizer>> {
    let Some(path) = tokenizer_path(source) else {
        return gguf_tokenizer(source, metadata);
    };

    let tokenizer = tokenizer::Tokenizer::from_file(&path).map_err(|err| {
        anyhow!(
            "cannot compile {}: {err:#}\n\
             pie compiles every tokenizer into one of a small number of modern \
             pipelines, and this one is outside that set. The artifact is not \
             written, because one without a working tokenizer cannot serve.",
            path.display()
        )
    })?;
    tokenizer
        .to_canonical()
        .map(Some)
        .map_err(|err| anyhow!("cannot serialize {}: {err:#}", path.display()))
}

fn gguf_tokenizer(
    source: &Source,
    metadata: &Metadata,
) -> Result<Option<tokenizer::canonical::CanonicalTokenizer>> {
    if !metadata
        .files
        .iter()
        .any(|file| file.format == CheckpointFormat::Gguf)
    {
        return Ok(None);
    }
    let tables = checkpoint::file::read::parse_tokenizer(&source.path)?;
    if tables.is_empty() {
        return Ok(None);
    }
    let compiled = tokenizer::loader::gguf::from_tables(&tokenizer::loader::gguf::Tables {
        model: &tables.model,
        pre: tables.pre.as_deref(),
        tokens: &tables.tokens,
        token_types: &tables.token_types,
        merges: &tables.merges,
    })
    .and_then(|tokenizer| tokenizer.to_canonical());
    match compiled {
        Ok(canonical) => Ok(Some(canonical)),
        Err(why) => {
            println!("convert: WARNING - this GGUF's own tokenizer does not compile: {why:#}");
            Ok(None)
        }
    }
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
    progress: &mut ProgressLine,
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
    progress: &mut ProgressLine,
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
                progress.render(&Progress {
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
                    progress.render(&Progress {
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
    progress.finish();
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
            assert_eq!(
                configured_platform(Some(&doc)).unwrap(),
                Some(want),
                "{kind}"
            );
        }
        assert_eq!(configured_platform(None).unwrap(), None);
        assert_eq!(
            configured_platform(Some("[server]\nlisten = \"127.0.0.1:1\"\n")).unwrap(),
            None
        );
        assert!(configured_platform(Some("[engine]\ntype = \"abacus\"\n")).is_err());
    }

    #[test]
    fn import_every_case() {
        a_banks_planes_publish_in_schedule_order_not_declaration_order();
        the_dry_run_states_one_checkpoint_of_peak_when_the_decode_releases();
        a_store_archive_takes_its_name_from_its_directory();
        #[cfg(unix)]
        a_destination_that_is_the_source_is_recognized_through_a_symlink();
        the_row_override_parses_as_a_name_and_is_absent_by_default();
        an_unknown_deployment_name_is_refused_with_the_catalog();
        a_deployment_that_does_not_read_the_checkpoint_refuses_by_name();
        the_chosen_row_is_in_the_filename_the_dry_run_reports();
        two_imports_beside_one_output_spool_apart();
        a_download_a_dead_import_consumed_is_discarded_whole();
        a_consumed_source_leaves_no_index_over_its_shards();
        import_never_deletes_or_consumes_source_without_explicit_flag();
    }

    fn import_never_deletes_or_consumes_source_without_explicit_flag() {
        let base_args = |delete_source: bool, consume_source: bool, keep_source: bool| ImportArgs {
            source: "Qwen/Qwen3-0.6B".to_string(),
            aux: None,
            drafter: None,
            deployment: None,
            out: None,
            dry_run: false,
            force: false,
            delete_source,
            consume_source,
            keep_source,
            revision: None,
            parent_stdin: false,
        };
        // Even when `source.fetched` is true (e.g. HuggingFace snapshot in shared cache),
        // importing without `--delete-source` or `--consume-source` must NEVER consume/delete it.
        assert!(
            !should_consume_source(&base_args(false, false, false), true),
            "default import must never consume or delete a fetched HF snapshot"
        );
        assert!(
            !should_consume_source(&base_args(false, false, false), false),
            "default import must never consume or delete a local source"
        );
        // `--delete-source` deletes only after verification, never via hole-punching consume.
        assert!(!should_consume_source(&base_args(true, false, false), true));
        // `--consume-source` opts in explicitly unless `--keep-source` is set.
        assert!(should_consume_source(&base_args(false, true, false), false));
        assert!(!should_consume_source(&base_args(false, true, true), true));

        // Guard check on a real temp HF snapshot directory: default flags keep every shard intact.
        let dir = tempfile::tempdir().unwrap();
        let shard = dir.path().join("model.safetensors");
        std::fs::write(&shard, b"precious-weights").unwrap();
        let args = base_args(false, false, false);
        let consumed = should_consume_source(&args, true);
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

    fn a_download_a_dead_import_consumed_is_discarded_whole() {
        let dir = tempfile::tempdir().unwrap();
        let repo = |name: &str, consumed: bool| {
            let repo = dir.path().join(name);
            let snapshot = repo.join("snapshots/abc");
            std::fs::create_dir_all(&snapshot).unwrap();
            std::fs::create_dir_all(repo.join("blobs")).unwrap();
            std::fs::write(repo.join("blobs/weights"), b"").unwrap();
            if consumed {
                std::fs::write(snapshot.join(CONSUMING_MARKER), b"").unwrap();
            }
            discard_consumed(&repo).unwrap();
            repo.exists()
        };
        assert!(
            !repo("models--a--consumed", true),
            "the blobs it holed go with the snapshot, or a re-download would keep them"
        );
        assert!(repo("models--a--whole", false), "a whole download stays");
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

    fn a_store_archive_takes_its_name_from_its_directory() {
        assert_eq!(
            store_archive_name(Path::new(
                "/home/u/.pie/artifacts/Qwen--Qwen3-0.6B/archive.zt"
            ))
            .as_deref(),
            Some("Qwen--Qwen3-0.6B")
        );
        assert_eq!(store_archive_name(Path::new("/data/qwen.zt")), None);
        assert_eq!(store_archive_name(Path::new("archive.gguf")), None);
        assert_eq!(store_archive_name(Path::new("archive.zt")), None);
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

    fn the_row_override_parses_as_a_name_and_is_absent_by_default() {
        use clap::Parser;

        #[derive(Parser)]
        struct Just {
            #[command(flatten)]
            args: ImportArgs,
        }

        let plain = Just::parse_from(["pie", "google/gemma-4-E4B-it"]).args;
        assert_eq!(plain.deployment, None, "no flag is no override");

        let named = Just::parse_from([
            "pie",
            "google/gemma-4-E4B-it",
            "--deployment",
            "gemma4-e4b-vision-bf16-kv-bf16",
        ])
        .args;
        assert_eq!(
            named.deployment.as_deref(),
            Some("gemma4-e4b-vision-bf16-kv-bf16")
        );

        assert!(Just::try_parse_from(["pie", "google/gemma-4-E4B-it", "--deployment"]).is_err());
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
        let written = Path::new("/home/u/.pie/artifacts/google--gemma-4-E4B-it/archive.zt");
        assert_eq!(
            specialized_path(written, "google--gemma-4-E4B-it", &stamp, None),
            Path::new(
                "/home/u/.pie/artifacts/google--gemma-4-E4B-it/\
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
}

/// Compiles the Neural Engine programs `artifact` serves with on this Mac,
/// so its first boot finds them cached. No engine boots and nothing runs on
/// the GPU: the load's own site choice and compile jobs, over the
/// artifact's metadata (`server::standalone::prepare_neural_engine`), so a
/// server already serving here is not disturbed. Nothing here is required:
/// a Mac without a Neural Engine or another target does nothing, and a
/// compile that fails leaves the artifact as imported, its first boot
/// compiling them as before.
fn prepare_neural_engine(artifact: &Path, platform: Platform) {
    if platform != Platform::Metal || !server::standalone::neural_engine_here() {
        return;
    }
    eprintln!("compiling Neural Engine programs for this Mac (first boot will skip this)");
    let started = std::time::Instant::now();
    match server::standalone::prepare_neural_engine(artifact, &crate::paths::pie_home()) {
        Ok(0) => eprintln!(
            "no Neural Engine program to compile: this model runs on the GPU here ({})",
            crate::ui::duration(started.elapsed())
        ),
        Ok(programs) => eprintln!(
            "{programs} Neural Engine program(s) ready in {}",
            crate::ui::duration(started.elapsed())
        ),
        Err(why) => eprintln!(
            "warning: the Neural Engine programs were not compiled ({why:#}); the first boot \
             will compile them"
        ),
    }
}
