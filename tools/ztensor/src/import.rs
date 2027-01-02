use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use checkpoint::contract::{BiasBy, Expr, ModelContract, ScaleFactor, TensorContract};
use checkpoint::executor::Progress;
use checkpoint::executor::sink::TensorSink;
use checkpoint::file::read::parse_metadata;
use checkpoint::file::serve::Pointers;
use checkpoint::file::write::Writer;
use checkpoint::file::{Metadata, RawTensor};
use checkpoint::plan::{CONVERT_TILE_MAP_MASK, LoadPlan, StorageInstr, StorageTarget};
use checkpoint::types::{
    CheckpointFormat, DType, Encoding, FileId, QuantScheme, QuantSpec, TensorDecl, TensorId,
    Visibility,
};
use checkpoint::verify::ContractView;
use runtime::engine::load::Platform;

use crate::beside::{Beside, Fetch, gather};
use crate::runs::Run;

pub const AUX_PREFIX: &str = "aux.";

#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub source: String,
    pub aux: Option<String>,
    /// The program imported to a target (`--arch`); none named, the entry
    /// that reads the checkpoint, as it is stored.
    pub spec: Option<SpecTarget>,
    /// The target the program's weights are imported to (`--precision`):
    /// each as its family's importer lays it out there. None named, each weight as the release stores it.
    pub precision: Option<poem::Dtype>,
    /// Whether a weight the release stores quantized is decoded and imported
    /// to the target too (`--recode`).
    pub recode: bool,
    pub out: Option<PathBuf>,
    pub dry_run: bool,
    /// Whether nothing another release holds is fetched (`--offline`).
    pub offline: bool,
    /// The parts of the model a release that lacks them is imported without.
    pub without: Vec<String>,
    pub force: bool,
    pub delete_source: bool,
    pub consume_source: bool,
    pub keep_source: bool,
    /// The platform the user names the artifact for (`--platform`, or the
    /// config's `[engine].type`): an artifact that does not load on it is
    /// refused. None named, one that loads on any platform is kept.
    pub platform: Option<crate::check::Engine>,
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

/// Says what `deployment`'s program warns of, and which of its products
/// compute plain, and why.
fn say_of(deployment: &runtime::catalog::Deployment, opened: &ztensor::Source) {
    let held = &deployment.served;
    let plain = (held.program).computes_plain(opened, &held.knobs.precisions);
    for line in held.program.warns().into_iter().chain(plain) {
        eprintln!("import: {line}");
    }
}

/// The program `spec` names reading `opened` as it is stored
/// (`Deployment::of_program`), served by this process so the import finds it
/// by its name: that name. Its drafter and kv are the program's own, as its
/// arguments state them: an import reads no deployment's.
fn serve_spec_as_stored(spec: &SpecTarget, opened: &ztensor::Source) -> Result<String> {
    let (stem, deployment) = spec_as_stored(spec, opened)?;
    say_of(&deployment, opened);
    runtime::catalog::serve(deployment);
    Ok(stem)
}

/// The program `spec` names reading `opened` as it is stored, and its name.
fn spec_as_stored(
    spec: &SpecTarget,
    opened: &ztensor::Source,
) -> Result<(String, runtime::catalog::Deployment)> {
    let entry = &spec.arch.file;
    let program = spec
        .arch
        .open_with_importer(spec.importer.as_deref())
        .map_err(arch_refused)?;
    let stem = entry_stem(program.entry());
    let deployment =
        runtime::catalog::Deployment::of_program(program, &stem, opened, None, None, 1, 1)
            .map_err(|why| anyhow!("--arch {entry}: {}", why.0))?;
    Ok((stem, deployment))
}

/// [`serve_spec_as_stored`], its weights imported to `target` instead
/// (`Deployment::of_program_at`): refused, naming the targets the model
/// takes, before a weight is read. A weight the release stores quantized is
/// kept as stored, or, where the import recodes, decoded and quantized again:
/// those it stores so, `recodes` ([`codes_of`]); and said so.
fn serve_spec_at(
    spec: &SpecTarget,
    opened: &ztensor::Source,
    target: poem::Dtype,
    recodes: Option<&BTreeMap<String, poem::Precision>>,
) -> Result<String> {
    let program = spec
        .arch
        .open_with_importer(spec.importer.as_deref())
        .map_err(arch_refused)?;
    let stem = entry_stem(program.entry());
    let (deployment, coded) = runtime::catalog::Deployment::of_program_at(
        program,
        &stem,
        opened,
        target,
        recodes.is_some(),
    )
    .map_err(|why| anyhow!("--precision {}: {}", poem::star::word(target), why.0))?;
    say_of(&deployment, opened);
    let plain = (deployment.program().program)
        .ungrouped(target, &deployment.served.knobs)
        .map_err(|why| anyhow!("{why:#}"))?;
    if !plain.is_empty() {
        let widths: BTreeSet<String> = plain.iter().map(|(_, k)| k.to_string()).collect();
        let widths: Vec<String> = widths.into_iter().collect();
        let names: Vec<String> = plain.into_iter().map(|(path, _)| path).collect();
        eprintln!(
            "convert: --precision {}: {} weight(s) are no whole number of its groups wide ({}) and \
             stay plain, the rest is coded: {}",
            poem::star::word(target),
            names.len(),
            widths.join(", "),
            poem_compiler::catalog::across_layers(&names)
        );
    }
    if let Some(codes) = recodes {
        for line in recoded(codes, &deployment.served.knobs.precisions) {
            eprintln!("convert: --recode: {line}");
        }
        if codes.is_empty() {
            eprintln!("convert: --recode: the release stores no weight quantized");
        }
    } else if !coded.is_empty() {
        let mut at: BTreeMap<String, usize> = BTreeMap::new();
        for precision in coded.values() {
            *at.entry(poem::star::precision_word(*precision))
                .or_default() += 1;
        }
        let at: Vec<String> = at
            .iter()
            .map(|(word, n)| format!("{n} at {word}"))
            .collect();
        eprintln!(
            "convert: --precision {}: the release stores {} weight(s) quantized ({}), kept as \
             stored, not quantized again (`--recode` decodes and quantizes them)",
            poem::star::word(target),
            coded.len(),
            at.join(", ")
        );
    }
    runtime::catalog::serve(deployment);
    Ok(stem)
}

/// The weights the release `opened` stores quantized, each with the precision
/// it is stored at, as the form of `spec` that keeps its codes reads it: the
/// form an import that recodes takes reads them as values, and tells none.
fn codes_of(
    spec: &SpecTarget,
    source: &Path,
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> Result<BTreeMap<String, poem::Precision>> {
    let mut kept = spec.clone();
    if let Some(args) = args_told(spec, source, opened, metadata, false)? {
        kept.arch.args = args;
    }
    let program = (kept.arch.open_with_importer(kept.importer.as_deref())).map_err(arch_refused)?;
    let mut codes = (program.stored_precisions(opened))
        .map_err(|why| anyhow!("--arch {}: {why:#}", program.entry()))?;
    codes.retain(|_, at| poem::compute_dtype(at.dtype) != Some(at.dtype));
    Ok(codes)
}

/// Why `--arch` names no program, told of it once.
fn arch_refused(why: runtime::catalog::Refused) -> anyhow::Error {
    anyhow!("--arch {}", why.0.trim_start_matches("--arch "))
}

/// A line for each format of `coded`, weights the release stores quantized,
/// and the dtype `at` stores them at decoded: how many, and which.
fn recoded(
    coded: &BTreeMap<String, poem::Precision>,
    at: &BTreeMap<String, poem::Precision>,
) -> Vec<String> {
    let mut told: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    for (name, from) in coded {
        let to = at.get(name).map_or(poem::Dtype::Bf16, |to| to.dtype);
        // (a family may state its own codes for a weight whatever the target)
        if to == from.dtype {
            continue;
        }
        let word = poem::star::word;
        told.entry((word(from.dtype), word(to)))
            .or_default()
            .push(name.clone());
    }
    told.into_iter()
        .map(|((from, to), names)| {
            format!(
                "{} weight(s) stored {from} are decoded and stored {to}: {}",
                names.len(),
                poem_compiler::catalog::across_layers(&names)
            )
        })
        .collect()
}

pub fn run(args: ImportOptions, observer: &mut dyn Observer) -> Result<Outcome> {
    run_as(args, observer, "named by --arch")
}

/// [`run`], the entry `args` names picked `how`.
fn run_as(mut args: ImportOptions, observer: &mut dyn Observer, how: &str) -> Result<Outcome> {
    if args.recode && args.precision.is_none() {
        bail!(
            "--recode: `--precision` names the target the release's quantized weights are \
             decoded and quantized again to"
        );
    }
    // The deployment imported to and the architecture `--arch` and `-a`
    // name, what the import's own check serves the artifact by again.
    let mut named = None;
    let mut picked = how.to_string();
    // Read from the checkpoint as it is stored, once it is open.
    let mut as_stored = args.spec.take();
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
    // What of it another release holds is looked for and fetched.
    let fetch = match (args.dry_run, args.offline) {
        (_, true) => Fetch::Never,
        (true, _) => Fetch::Told,
        _ => Fetch::ByHf,
    };
    let told = || Outcome::noop("  dry run: the rest is planned once that is there".to_string());
    let by_arch = as_stored.is_some();
    let mut told_size = false;
    if let Some(spec) = &mut as_stored
        && let Some((args, size)) = at_size_told(spec, &source.path)?
    {
        picked = format!("{how}, the checkpoint telling size={size}");
        spec.arch.args = args;
        told_size = true;
    }
    let mut beside = match &as_stored {
        Some(spec) if source.path.is_dir() => {
            let program =
                (spec.arch.open_with_importer(spec.importer.as_deref())).map_err(arch_refused)?;
            match gather(&program, &source.path, fetch)? {
                Some(beside) => beside,
                None => return Ok(told()),
            }
        }
        _ => Beside::default(),
    };
    let files = beside.files.take();
    // (a release's name for a file may be all that tells it from another)
    for names in files.iter().flatten() {
        let held = names.iter().find(|name| source.path.join(name).is_file());
        eprintln!("convert: reads `{}`", held.unwrap_or(&names[0]));
    }
    let metadata = match &files {
        Some(files) => checkpoint::file::read::parse_metadata_files(&source.path, files),
        None => parse_metadata(&source.path),
    };
    // A release no entry is told for by its weights may be one's by its files.
    let folder = source.path.clone();
    let by_files = |why: anyhow::Error| -> Result<Option<SpecTarget>> {
        let arch = match by_arch || !folder.is_dir() {
            true => None,
            false => crate::beside::named_by_files(&folder),
        };
        let importer = None;
        (arch.map(|arch| Some(SpecTarget { arch, importer }))).ok_or(why)
    };
    let mut metadata = match metadata {
        Ok(metadata) => metadata,
        Err(err) => {
            args.spec = by_files(anyhow!("cannot read {}: {err}", source.path.display()))?;
            return run_as(args, observer, crate::beside::BY_FILES);
        }
    };
    if files.is_none()
        && metadata
            .files
            .iter()
            .all(|file| file.format == CheckpointFormat::Pt)
    {
        let torch: Vec<String> = (metadata.files.iter())
            .filter_map(|file| {
                Some(
                    Path::new(&file.path)
                        .file_name()?
                        .to_string_lossy()
                        .into_owned(),
                )
            })
            .collect();
        eprintln!(
            "convert: the release holds torch files alone: their tensors are read from {}",
            torch.join(", ")
        );
    }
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
    let mut opened = match runtime::engine::load::open_source(&source.path, files.as_deref()) {
        Ok(opened) => opened,
        Err(why) => {
            args.spec = by_files(why)?;
            return run_as(args, observer, crate::beside::BY_FILES);
        }
    };
    if let Some(overlay) = &overlay {
        let head = ztensor::Source::open(&overlay.path)
            .with_context(|| format!("open {}", overlay.path.display()))?;
        opened = ztensor::Source::merge(vec![opened, head])
            .with_context(|| "merge the overlay into the checkpoint's name space")?;
        merge_metadata(&mut metadata, overlay.metadata.clone());
    }
    let metadata = metadata;
    let mut size_named = false;
    // A part told to be left out that the release holds some of alone (a
    // folder of some of its shards) is passed over as if it held none.
    let mut passed_over = Vec::new();
    if let Some(spec) = as_stored.as_ref().filter(|_| !args.without.is_empty()) {
        let program = (spec.arch.open_with_importer(spec.importer.as_deref()))
            .map_err(|why| anyhow!("--arch {}", why.0))?;
        let half = program.half_held(&opened, &args.without)?;
        for (part, held) in half {
            eprintln!(
                "convert: --without {part}: the {} weight(s) of it the release holds are left out",
                held.len()
            );
            opened = opened.keeping(|name| !held.iter().any(|of| of == name));
            passed_over.push(part);
        }
    }
    if let Some(mut spec) = as_stored {
        size_named = spec.arch.args.get("size").is_some() && !told_size;
        let recodes = match args.recode {
            true => Some(codes_of(&spec, &source.path, &opened, &metadata)?),
            false => None,
        };
        if let Some(args) = args_told(&spec, &source.path, &opened, &metadata, args.recode)? {
            picked = format!("{how}, the checkpoint telling {args}");
            spec.arch.args = args;
        }
        let stem = match args.precision {
            Some(target) => serve_spec_at(&spec, &opened, target, recodes.as_ref())?,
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
            let (stem, arch) = match identified(&source, &opened, &metadata) {
                Ok(identified) => identified,
                Err(why) => {
                    args.spec = by_files(why)?;
                    return run_as(args, observer, crate::beside::BY_FILES);
                }
            };
            let program = arch.open().map_err(|why| anyhow!("{}", why.0))?;
            if source.path.is_dir() && program.files_read_at(&source.path).is_some() {
                // One that names the files it reads is read by those.
                args.spec = Some(SpecTarget {
                    arch,
                    importer: None,
                });
                return run_as(args, observer, &picked);
            }
            (stem, arch)
        }
    };
    let args = args;
    let serves = runtime::engine::load::deployment(&deployment)?;
    let contract = reads(&serves, &deployment, &opened)?;
    let without: Vec<String> = (args.without.iter())
        .filter(|part| !passed_over.contains(part))
        .cloned()
        .collect();
    every_part_filled(&serves.program().program, &opened, &without, &passed_over)?;
    let mut read = (contract.tensors.iter()).flat_map(|tensor| tensor.expr.sources());
    if overlay.is_some() && !read.any(|name| name.starts_with(AUX_PREFIX)) {
        bail!(
            "`{deployment}` reads nothing of the head `--aux` gives: name the drafter it is, and \
             the size it drafts for, `--arch {} -a size=... -a drafter=...`",
            serves.origin_name()
        );
    }
    drafter_held(&serves)?;
    crate::misnamed::refused(&serves.program().program, args.precision)?;
    let consulted = poem::import::consulted();
    for differs in poem::import::format::differing() {
        eprintln!(
            "convert: WARNING - it is imported and served as `{deployment}`, as named, though \
             {differs}"
        );
    }
    let holds = |name: &str| source.path.join(name).exists();
    // (a folder with the release's `.gitattributes` is all of the release)
    let filtered = !holds(".gitattributes") && !holds("chat_template.jinja");
    if !size_named && holds("tokenizer_config.json") && filtered {
        let program = &serves.program().program;
        let others = runtime::catalog::told_from_by_template(serves.origin_name(), program);
        if !others.is_empty() {
            eprintln!(
                "convert: WARNING - it is imported as `{deployment}` by the chat template \
                 `tokenizer_config.json` states, and by another would be `{}`: a \
                 `chat_template.jinja`, which goes before that one, is not in the folder. If the \
                 release has one, add it and import again",
                others.join("` or `")
            );
        }
    }
    let head_left =
        runtime::catalog::head_left(&serves.program().program, &opened, &contract, size_named);
    if let Some((head, without)) = &head_left {
        let without = match without.is_empty() {
            true => String::new(),
            false => format!(", without its {}", without.join(" and ")),
        };
        eprintln!(
            "convert: the release holds a draft head this import leaves out; \
             `--arch {} -a drafter={head}` takes it{without}",
            serves.origin_name()
        );
    }
    for told in requantized(&contract, &opened)? {
        eprintln!("convert: {told}");
    }
    let declared = serves
        .declared_weights()
        .map_err(|why| anyhow!("`{deployment}`: {why}"))?;
    let deployment = deployment.as_str();
    let arch = &arch;
    let driver = (serves.program().program.driver(Some(&opened))?)
        .map(|(file, args)| {
            Ok::<_, serde_json::Error>(runtime::arch::Driver {
                file,
                args: serde_json::from_str(&args)?,
            })
        })
        .transpose()?;
    drop(opened);
    eprintln!("{}", picked_line(&source.name, &serves, &picked));
    if let Some(target) = args.precision {
        let served = serves.program();
        for (at, bytes) in served.program.coded_encoders(target, &served.knobs)? {
            let bytes = crate::ui::bytes(bytes);
            eprintln!("convert: text encoder: {} bits, {bytes}", at.bits());
        }
        if let Some((at, bytes)) = served.program.plain_denoiser(target, &served.knobs)? {
            let (at, bytes) = (poem::star::word(at), crate::ui::bytes(bytes));
            eprintln!("convert: denoiser: {at}, {bytes}");
        }
    }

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
        let kept = format!(
            "{} is kept; `--force` writes it anew",
            crate::ui::short_path(&final_out)
        );
        return Ok(Outcome::noop(if args.delete_source {
            // Nothing in it says which release it was imported from.
            format!("{kept}. The source is kept too: only an import that writes it deletes it")
        } else {
            kept
        }));
    }

    runs_somewhere(&serves, args.platform)?;
    let platform = args.platform.map(|engine| engine.platform);
    refuse_a_decode_of_packed_codes(deployment, &contract, &metadata)?;

    let landing = checkpoint::plan::compile(&metadata, &contract, decode_target())
        .map_err(|err| anyhow!("{deployment}: the contract does not fit this checkpoint: {err}"))?;
    let widened = Widened::over(&contract, &landing.tensors, &metadata);
    let served = serves.program();
    for w in &widened {
        let saving = w
            .saving(&widened, &served.program, &served.knobs)
            .unwrap_or_default();
        eprintln!("convert: {w}{saving}");
    }
    if !landing.float8.is_empty() {
        eprintln!(
            "convert: {} weight(s) are stored plain float8, no scale beside them, and land as \
             they are: {}",
            landing.float8.len(),
            poem_compiler::catalog::across_layers(&landing.float8)
        );
    }
    let mut split = split_contract(&contract, &landing, &metadata)?;
    let read = read_of(&contract, &consulted);
    let stated = crate::left_out::stated(&serves.program().program, &metadata, &read, &source.path);
    for line in &stated.lines {
        eprintln!("convert: {line}");
    }
    // What none of those lines speaks for, nor the draft head's, whose tensors
    // lie under its word.
    let of_head = |name: &str| {
        let word = name.split('.').next();
        head_left
            .as_ref()
            .is_some_and(|(head, _)| word == Some(head.as_str()))
    };
    let names = metadata.weights().map(|tensor| tensor.name.as_str());
    let known: BTreeSet<&str> = (read.iter().chain(&stated.tensors).copied())
        .chain(names.filter(|name| of_head(name)))
        .collect();
    let left_out = Unread::of(&metadata, &known, &source.path);
    let unread = match left_out.count() {
        0 => String::new(),
        n => format!("; {n} source tensor(s) no plane reads are left out"),
    };
    eprintln!(
        "convert: {deployment} lands {} plane(s): {} copied through, {} transformed here{unread}",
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

    // (of a folder read by `--arch`, they are gathered with its files)
    if !(by_arch && source.path.is_dir()) {
        let served = runtime::engine::load::deployment(deployment)?;
        match gather(&served.program().program, &source.path, fetch)? {
            Some(found) => beside.tokenizers = found.tokenizers,
            None => return Ok(told()),
        }
    }
    let tokenizers = compile_tokenizers(&source, deployment, &beside.tokenizers)?;
    for (name, canonical) in &tokenizers {
        eprintln!(
            "convert: {name} compiled to {} ({} KiB)",
            tokenizer::canonical::VERSION,
            canonical.byte_size() / 1024
        );
    }
    // (a model that states none reads no text)
    if tokenizers.is_empty() && !serves.program().program.tokenizers().is_empty() {
        eprintln!("convert: WARNING - {}", no_tokenizer(&source));
    }
    let consume = should_consume_source(&args);
    if consume && let Some(file) = beside.outside.first() {
        bail!(
            "`--consume-source` would read holes into {}, which is another release's",
            file.display()
        );
    }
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
    let copy_bytes: u64 = split.copies.iter().map(Copy::bytes).sum();

    let mut meta: Vec<(String, &'static str, Vec<u8>)> = Vec::new();
    for (name, canonical) in &tokenizers {
        for (path, bytes) in canonical.objects_under(name) {
            meta.push((path, ztensor::vocab::TOKENIZER, bytes));
        }
    }

    let started = std::time::Instant::now();

    let raws = crate::runs::by_name(&metadata);
    let landed: BTreeMap<&str, &TensorDecl> = (landing.tensors.iter())
        .map(|decl| (decl.name.as_str(), decl))
        .collect();
    // (a source read more than once is let go by the whole plan alone)
    let bands = match consume {
        true => Vec::new(),
        false => crate::bands::cut(
            &mut split.decode,
            crate::bands::BAND,
            |name| {
                let stored = raws.get(name).map(|raw| raw.shape.clone());
                stored.or_else(|| landed.get(name).map(|decl| decl.shape.clone()))
            },
            |band| compile_decode(&metadata, band).is_ok(),
        ),
    };
    let mut banded: Vec<&TensorDecl> = Vec::new();
    for bands in &bands {
        let first = compile_decode(&metadata, &bands[0])?;
        let own = (first.tensors.iter()).filter(|decl| decl.visibility.is_public());
        banded.extend(own.filter_map(|decl| landed.get(decl.name.as_str()).copied()));
    }
    let plan = if split.decode.tensors.is_empty() {
        None
    } else {
        Some(compile_decode(&metadata, &split.decode)?)
    };
    let decode_bytes: u64 = (split.decode.tensors.iter())
        .chain(bands.iter().flatten().flat_map(|band| &band.tensors))
        .flat_map(|tensor| tensor.expr.sources())
        .collect::<BTreeSet<&str>>()
        .into_iter()
        .filter_map(|name| raws.get(name))
        .map(|raw| raw.span_bytes)
        .sum();

    let groups = groups_of(&landing, &declared)?;
    let entries = merge_order(plan.as_ref(), &banded, &split.copies, &meta, None, &groups);
    let in_order = plan.as_ref().is_none_or(|plan| {
        let asked: Vec<&str> = entries
            .iter()
            .filter(|(_, from)| matches!(from, From::Decoded(_)))
            .map(|(name, _)| *name)
            .collect();
        asked == publish_order(plan)
    });
    let ordered = bands.is_empty() && in_order;

    let base = source.base();
    let ledger = consume.then(|| {
        let mut ledger = match &plan {
            Some(plan) => SourceLedger::of(plan, &base),
            None => SourceLedger::default(),
        };
        for run in split.copies.iter().flat_map(|copy| &copy.runs) {
            if let Some(path) = run.path {
                ledger.also_read(Path::new(path), run.offset, run.len);
            }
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
        let by_bands: u64 = (banded.iter())
            .filter_map(|t| checkpoint::types::encoding_nbytes(&t.shape, &t.encoding))
            .sum();
        let whole = plan.as_ref().map_or(0, LoadPlan::published_bytes);
        let decoded = whole + by_bands;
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
                !ordered,
                consume,
            )
        );
        // What is copied streams; what decodes is held whole, one at a time.
        let largest = plan.as_ref().and_then(|plan| {
            (plan.tensors.iter())
                .filter_map(|t| {
                    let bytes = checkpoint::types::encoding_nbytes(&t.shape, &t.encoding)?;
                    Some((bytes, &t.name))
                })
                .max()
        });
        if let Some((bytes, name)) = largest {
            eprintln!(
                "dry run: the largest tensor it computes, and holds whole in memory, is `{name}` \
                 ({})",
                crate::ui::bytes(bytes)
            );
        }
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
    let mut spool = (!ordered).then(|| Spool::create(&final_out)).transpose()?;
    if let Some(spool) = &mut spool {
        let mut done = 0;
        let mut run = |plan: &LoadPlan| -> Result<()> {
            let mut read = 0;
            let mut execution = checkpoint::executor::Execution::new(plan, &base)
                .streaming()
                .sink(spool);
            if let Some(ledger) = &ledger {
                execution = execution.consuming(ledger);
            }
            execution
                .progress(&mut |progress| {
                    read = progress.read_bytes;
                    observer.on_convert_progress(&Progress {
                        read_bytes: (done + read).min(decode_bytes),
                        total_read_bytes: decode_bytes + copy_bytes,
                        finalized: progress.finalized,
                    });
                })
                .run()
                .map_err(|err| anyhow!("decoding failed: {err}"))?;
            done += read;
            Ok(())
        };
        if let Some(plan) = &plan {
            run(plan)?;
        }
        for band in bands.iter().flatten() {
            run(&compile_decode(&metadata, band)?)?;
        }
    }

    let program = &serves.program().program;
    let named = runtime::arch::Arch::new(&arch.file, program.args().clone());
    let pointers = Pointers {
        poem: Some(named.pointer()),
        driver: driver.map(|driver| driver.pointer()),
    };
    let mut writer = Writer::create_serving(&staging_out, &pointers, records.clone())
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
    for table in read_by_rows(&serves, platform) {
        writer.read_by_rows(table);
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
    let refused = match round_trips(deployment, arch, &staging_out, platform) {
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
        .chain(platform.filter(|named| !PROVEN_ON.contains(named)))
        .filter(|platform| refused.iter().all(|(p, _)| p != platform))
        .map(|platform| format!("{platform:?}"))
        .collect();
    let f32s = arch.open().map_err(|why| anyhow!("{}", why.0))?.compute() == Some(poem::Dtype::F32);
    for (platform, why) in &refused {
        did.push_str(&format!(
            "\nWARNING: {} does not load on {platform:?}: {why}.",
            crate::ui::short_path(&out_file),
        ));
        if !f32s {
            did.push_str(&format!(" It loads on {}.", loads.join(", ")));
        }
    }
    if f32s {
        did.push_str(
            "\nIt computes in f32, as the cpu engine does; whether another engine has every \
             kernel for it, its load says.",
        );
    }
    match source_kept(&refused, platform) {
        Some(kept) if args.delete_source => did.push_str(&format!("\n{kept}")),
        _ if args.delete_source => {
            // (another release's files are not the source's to delete)
            let mut own = metadata.clone();
            (own.files).retain(|file| !beside.outside.iter().any(|at| at == Path::new(&file.path)));
            delete_source(&source.name, &own, &out_file)?;
        }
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
/// expressions', the block factors a cast of a release's
/// FP8 plane is scaled by, which only the contract's `factors` name, and
/// the tensors it `consulted` the values of to decide how it reads others.
fn read_of<'a>(contract: &'a ModelContract, consulted: &'a BTreeSet<String>) -> BTreeSet<&'a str> {
    (contract.tensors.iter())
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
        // (a packed leg's `weight_shape` states what the leg's own extents do)
        let left = |tensor: &&RawTensor| {
            let name = tensor.name.as_str();
            !read.contains(name)
                && !name
                    .strip_suffix("_shape")
                    .is_some_and(|w| read.contains(w))
        };
        let mut unread = Unread::default();
        for tensor in metadata.weights().filter(left) {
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
    // Absolute, as the release's own path: a release of several files is read
    // from its folder, where a relative one is looked for.
    let path = std::path::absolute(out_file)?.with_extension("aux.zt");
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
    /// Its bytes, in order.
    runs: Vec<Run<'a>>,
}

impl Copy<'_> {
    fn bytes(&self) -> u64 {
        self.runs.iter().map(|run| run.len).sum()
    }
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
    let decl_of: BTreeMap<&str, &TensorDecl> = (landing.tensors.iter())
        .map(|decl| (decl.name.as_str(), decl))
        .collect();
    let landed = |name: &str| {
        let decl = decl_of.get(name)?;
        checkpoint::types::encoding_nbytes(&decl.shape, &decl.encoding)
    };
    let raws = crate::runs::by_name(metadata);
    let mut joined = crate::runs::joined(contract, metadata, landed);
    let mut copies = Vec::new();
    let mut decode = Vec::new();
    for tensor in &contract.tensors {
        if let (Some(runs), Some(decl)) = (
            joined.remove(&tensor.name),
            decl_of.get(tensor.name.as_str()),
        ) {
            copies.push(Copy { decl, runs });
            continue;
        }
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
        let decl = (decl_of.get(tensor.name.as_str()).copied())
            .ok_or_else(|| anyhow!("the plan declares no '{}'", tensor.name))?;
        let raw = (raws.get(leg).copied())
            .ok_or_else(|| anyhow!("'{leg}' is in the contract but not the checkpoint"))?;
        let path = metadata
            .files
            .iter()
            .find(|file| file.id == raw.file_id)
            .map(|file| file.path.as_str())
            .ok_or_else(|| anyhow!("'{leg}' points at a file the checkpoint lacks"))?;
        let run = Run {
            path: Some(path),
            offset: raw.file_offset,
            len: raw.span_bytes,
        };
        copies.push(Copy {
            decl,
            runs: vec![run],
        });
    }
    Ok(Split {
        copies,
        decode: ModelContract {
            alignment: contract.alignment,
            tensors: decode,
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
            format!(
                "{} weight(s) stored {from} are rounded to {to}: {}",
                names.len(),
                poem_compiler::catalog::across_layers(&names)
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

/// That an import of `source` lands what `served` reads of it: the plan it
/// runs by, compiled.
pub(crate) fn lands(
    served: &runtime::catalog::Deployment,
    source: &ztensor::Source,
    metadata: &Metadata,
) -> Result<()> {
    every_part_filled(&served.program().program, source, &[], &[])?;
    let contract = served.canonical_contract(source)?;
    checkpoint::plan::compile(metadata, &contract, decode_target())?;
    Ok(())
}

fn decode_target() -> StorageTarget {
    StorageTarget {
        tile_map_mask: CONVERT_TILE_MAP_MASK,
        max_tile_bytes: 64 << 20,
        ..StorageTarget::default()
    }
}

pub(crate) fn compile_decode(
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
    /// Where each tensor's bytes lie, a piece a band of its rows.
    index: BTreeMap<String, Vec<(u64, u64)>>,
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
        let mut bytes = Vec::with_capacity(self.bytes(name)? as usize);
        self.each(name, |piece| {
            bytes.extend_from_slice(piece);
            Ok(())
        })?;
        Ok(bytes)
    }

    fn bytes(&self, name: &str) -> Result<u64> {
        let pieces = (self.index.get(name))
            .ok_or_else(|| anyhow!("the plan declared '{name}' but produced nothing"))?;
        Ok(pieces.iter().map(|(_, len)| len).sum())
    }

    /// Hands `take` the bytes of `name` in order, no more than [`CHUNK`] at
    /// once, and lets them go.
    fn each(&mut self, name: &str, mut take: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut buffer = Vec::new();
        for (offset, len) in self.index.remove(name).unwrap_or_default() {
            let mut at = 0;
            while at < len {
                buffer.resize((len - at).min(CHUNK) as usize, 0);
                self.file
                    .seek(SeekFrom::Start(offset + at))
                    .and_then(|_| self.file.read_exact(&mut buffer))
                    .with_context(|| format!("cannot read '{name}' back from the spool"))?;
                take(&buffer)?;
                at += buffer.len() as u64;
            }
            release(&self.file, offset, len);
        }
        Ok(())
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
        (self.index.entry(name.to_string()).or_default()).push((self.offset, bytes.len() as u64));
        self.offset += bytes.len() as u64;
        Ok(())
    }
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
        let absent = "local checkpoint directory or file does not exist";
        // (what may be a release's name on Hugging Face: two words and no more)
        let word = |text: &str| text.starts_with(|c: char| c.is_ascii_alphanumeric());
        match source.split_once('/') {
            Some((of, name)) if word(of) && word(name) && !name.contains('/') => bail!(
                "{source}: {absent}; a release of that name on Hugging Face is fetched by `hf \
                 download {source} --local-dir {name}`, and imported from there"
            ),
            _ => bail!("{source}: {absent}"),
        }
    }
    // A part of a split GGUF stands for them all, by the first.
    let split = (path.is_file())
        .then(|| checkpoint::file::read::split_shard_name(path))
        .flatten();
    let parts = split
        .is_some()
        .then(|| checkpoint::file::read::gguf_shard_set(path));
    let parts = parts.transpose()?.unwrap_or_default();
    let path = parts.first().map_or(path, PathBuf::as_path);
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let name = if let Some((name, ..)) = split {
        name
    } else if canonical.is_file() {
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
            // (what the engine's own load compiles)
            let target =
                checkpoint::plan::StorageTarget::for_backend(crate::check::storage(platform), 0, 1);
            checkpoint::plan::compile(&metadata, &contract, target)
                .map(|_| ())
                .map_err(|why| {
                    format!(
                        "a weight is stored in a form that platform reads only converted, \
                         and its load converts no such weight ({why})"
                    )
                })?;
            let trace = stored.try_trace(platform).map_err(|why| why.0)?;
            crate::check::lacks_a_kernel(&stored, platform.into(), trace, &formats)
                .map_or(Ok(()), Err)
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

/// The tables `serves` reads a few rows a token of, on the platform `named`
/// or the first in [`PROVEN_ON`] that runs it.
fn read_by_rows(serves: &runtime::catalog::Deployment, named: Option<Platform>) -> Vec<String> {
    let platforms = named.map_or(PROVEN_ON.to_vec(), |named| vec![named]);
    let trace = (platforms.into_iter()).find_map(|platform| serves.plain_trace(platform).ok());
    let Some(trace) = trace else {
        return Vec::new();
    };
    (poem_ir::residency::residency(&trace)
        .iter()
        .zip(&trace.params))
    .filter(|(read, _)| matches!(read, poem_ir::residency::Residency::Rows(_)))
    .map(|(_, param)| param.name.clone())
    .collect()
}

/// Refuses `serves` before a weight is read where its ops, or its experts at
/// what they are stored at, ask what the platform `named` does not run, or,
/// none named, what no platform in [`PROVEN_ON`] runs.
fn runs_somewhere(
    serves: &runtime::catalog::Deployment,
    named: Option<crate::check::Engine>,
) -> Result<()> {
    let formats = crate::check::formats_of(serves);
    let lacks = |engine: crate::check::Engine| match serves.plain_trace(engine.platform) {
        Ok(trace) => crate::check::lacks_a_kernel(serves, engine, trace, &formats),
        Err(why) => Some(why.0),
    };
    if let Some(engine) = named {
        let on = match engine.rocm {
            true => "Rocm".to_string(),
            false => format!("{:?}", engine.platform),
        };
        return match lacks(engine) {
            Some(why) => bail!("nothing is written: it would not load on {on}: {why}"),
            None => Ok(()),
        };
    }
    let mut refused = Vec::new();
    for platform in PROVEN_ON {
        match lacks(platform.into()) {
            Some(why) => refused.push(format!("on {platform:?}, {why}")),
            None => return Ok(()),
        }
    }
    bail!(
        "nothing is written: no platform would load it: {}",
        refused.join("; ")
    )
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

/// The argument of `program` that leaves its part `part` out where it is
/// false: the one named as the part is, else one that is true.
fn switched_off_by(program: &poem::star::Program, part: &str) -> Option<String> {
    let on = (program.arguments())
        .filter(|(_, value)| **value == poem::Arg::Bool(true))
        .map(|(name, _)| name);
    let without = |name: &&str| {
        let args = (program.args().clone()).with(name, poem::Arg::Bool(false));
        let other = program.with_args(&args);
        other.is_ok_and(|other| other.parts().all(|held| held != part))
    };
    std::iter::once(part)
        .chain(on)
        .find(without)
        .map(ToString::to_string)
}

/// Refuses a release holding nothing of a part `program` serves, unless
/// `without` names it.
fn every_part_filled(
    program: &poem::star::Program,
    opened: &ztensor::Source,
    without: &[String],
    passed_over: &[String],
) -> Result<()> {
    let mut unfilled = program.unfilled(opened)?;
    unfilled.retain(|(part, _)| !passed_over.contains(part));
    let lacks = |part: &str| unfilled.iter().any(|(unfilled, _)| unfilled == part);
    if let Some(held) = without.iter().find(|part| !lacks(part)) {
        let parts: Vec<&str> = program.parts().collect();
        match parts.contains(&held.as_str()) {
            true => bail!(
                "--without {held}: the release holds it, and `--without` names what a release \
                 lacks.{}",
                match switched_off_by(program, held) {
                    Some(arg) => format!(" `-a {arg}=false` imports the model without it"),
                    None => " The model has no argument that leaves it out".to_string(),
                }
            ),
            false => bail!(
                "--without {held}: the model has no such part; it has {}",
                if parts.is_empty() {
                    "none".to_string()
                } else {
                    parts.join(", ")
                }
            ),
        }
    }
    let missed: Vec<&(String, String)> = (unfilled.iter())
        .filter(|(part, _)| !without.contains(part))
        .collect();
    if missed.is_empty() {
        return Ok(());
    }
    let named: Vec<String> = (missed.iter())
        .map(|(part, first)| format!("  `{part}`: no `{first}`, nor any other weight of it"))
        .collect();
    let flags: Vec<String> = (missed.iter())
        .map(|(part, _)| format!("--without {part}"))
        .collect();
    bail!(
        "the release holds nothing of what the model serves by:\n{}\nIf a file is missing from the \
         folder, add it; to import the model without, name it: `{}`",
        named.join("\n"),
        flags.join(" ")
    )
}

/// Refuses a drafter named (`-a drafter=...`) whose head the release holds
/// nothing of: the model would land without it, and nothing would say so.
fn drafter_held(serves: &runtime::catalog::Deployment) -> Result<()> {
    let program = &serves.program().program;
    let Some(poem::Arg::Str(named)) = program.args().get("drafter") else {
        return Ok(());
    };
    let weighs = program.exclusive().iter().flatten().any(|d| d == named)
        && !program.weightless().contains(named);
    if weighs && serves.deploy.drafter.as_ref() != Some(named) {
        bail!(
            "the release holds nothing of the drafter `{named}`: where its head is released \
             apart, give its folder by `--aux`; else name no drafter, or another"
        );
    }
    Ok(())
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

/// How `serves`, `deployment` by name, reads every weight it needs of
/// `opened`; refused, with what it does not find or what the checkpoint
/// states otherwise.
fn reads(
    serves: &runtime::catalog::Deployment,
    deployment: &str,
    opened: &ztensor::Source,
) -> Result<ModelContract> {
    let program = &serves.program().program;
    let contract = serves.canonical_contract(opened).map_err(|why| {
        let tune = match (program.names_size(), program.restating(opened)) {
            (true, Some(args)) => format!("; a tune of it built so is imported with `-a {}`", {
                args.to_string().replace(' ', " -a ")
            }),
            (false, _) if !program.sizes().is_empty() => {
                "; a tune of one of its sizes is imported as the one `-a size=...` names"
                    .to_string()
            }
            _ => String::new(),
        };
        anyhow!("`{deployment}` does not read this checkpoint: {why}{tune}")
    })?;
    runtime::catalog::whole(program, opened, &contract)
        .map_err(|why| anyhow!("`{deployment}` does not read this checkpoint: {why}"))?;
    Ok(contract)
}

/// The architecture `arch` reading the release at `dir` as an import of it
/// as it is stored would, or why that import is refused.
pub(crate) fn read_as(
    arch: &runtime::arch::Arch,
    dir: &Path,
    opened: &ztensor::Source,
    metadata: &Metadata,
) -> Result<runtime::catalog::Deployment> {
    let mut spec = SpecTarget {
        arch: arch.clone(),
        importer: None,
    };
    if let Some(args) = args_told(&spec, dir, opened, metadata, false)? {
        spec.arch.args = args;
    }
    let (_, served) = spec_as_stored(&spec, opened)?;
    reads(&served, &served.name, opened)?;
    Ok(served)
}

/// The arguments the architecture `spec` names reads `opened` under where its
/// own leave its size or its form untold and those are others than its
/// defaults. Refused where several sizes read it alike and nothing it states
/// tells which it is.
fn args_told(
    spec: &SpecTarget,
    source: &Path,
    opened: &ztensor::Source,
    metadata: &Metadata,
    recodes: bool,
) -> Result<Option<poem::Args>> {
    let program = (spec.arch.open_with_importer(spec.importer.as_deref())).map_err(arch_refused)?;
    let told = runtime::catalog::args_told(&program, source, opened, metadata, recodes);
    told.map_err(|several| {
        anyhow!(
            "{}: {}",
            crate::ui::short_path(source),
            several.naming_each(|entry| naming(source, entry))
        )
    })
}

/// The arguments of `spec` with the size the checkpoint at `source` tells, and
/// that size, where they name none and the entry's default takes them not: a
/// drafter only another size has. None where it opens as it is.
///
/// # Errors
///
/// The size the checkpoint tells does not take them either.
fn at_size_told(spec: &SpecTarget, source: &Path) -> Result<Option<(poem::Args, poem::Arg)>> {
    let under = |args: &poem::Args| SpecTarget {
        arch: runtime::arch::Arch::new(&spec.arch.file, args.clone()),
        importer: spec.importer.clone(),
    };
    let open = |args: &poem::Args| (under(args).arch).open_with_importer(spec.importer.as_deref());
    let args = &spec.arch.args;
    if args.get("size").is_some() {
        return Ok(None);
    }
    let Err(why) = open(args) else {
        return Ok(None);
    };
    // The size is told by the arguments the default does take.
    let taken = (args.iter()).fold(poem::Args::new(), |taken, (key, value)| {
        let with = taken.clone().with(key, value.clone());
        if open(&with).is_ok() { with } else { taken }
    });
    let Ok(program) = open(&taken) else {
        return Err(arch_refused(why));
    };
    let at = |size: poem::Arg| args.clone().with("size", size);
    let files = program.files_read_at(source);
    let opened = runtime::engine::load::open_source(source, files)?;
    let metadata = match files {
        Some(files) => checkpoint::file::read::parse_metadata_files(source, files)?,
        None => parse_metadata(source)?,
    };
    let told = args_told(&under(&taken), source, &opened, &metadata, false)?;
    let Some(size) = told.and_then(|told| told.get("size").cloned()) else {
        return Err(arch_refused(why));
    };
    let args = at(size.clone());
    open(&args).map_err(arch_refused)?;
    Ok(Some((args, size)))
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
        Err(broken @ Unidentified::Broken { .. }) => {
            bail!("{}: {broken}", crate::ui::short_path(&source.path))
        }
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

/// The weights a checkpoint stores as codes of one width that land wider, at
/// floats of one dtype or as the same codes in more bits, and the bytes that
/// adds.
#[derive(Debug, PartialEq, Eq)]
struct Widened {
    bits: u64,
    to: String,
    /// Whether they land as the codes they are.
    coded: bool,
    weights: Vec<String>,
    elements: u64,
    landed: u64,
    added: u64,
}

impl std::fmt::Display for Widened {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} weight(s) stored as {}-bit codes are held as {}{}, {} more than stored: {}",
            self.weights.len(),
            self.bits,
            self.to,
            if self.coded {
                ", each code as it is in more bits"
            } else {
                ""
            },
            crate::ui::bytes(self.added),
            poem_compiler::catalog::across_layers(&self.weights)
        )
    }
}

impl Widened {
    /// The argument importing these weights as codes, what it saves, and what
    /// else it quantizes: `--precision` at the narrowest affine codes as wide
    /// as theirs, where the import lays every one of them at it. `all` is
    /// every weight the import widens.
    fn saving(
        &self,
        all: &[Widened],
        program: &poem::star::Program,
        knobs: &poem::star::Knobs,
    ) -> Option<String> {
        if self.coded {
            return None;
        }
        let (target, bits) = match self.bits {
            ..=4 => (poem::Dtype::U4g64, 4),
            _ => (poem::Dtype::U8g64, 8),
        };
        let coded = |p: &poem::Precision| poem::compute_dtype(p.dtype) != Some(p.dtype);
        let mut knobs = knobs.clone();
        knobs.precisions.retain(|_, p| coded(p));
        let laid = program.laid(target, &knobs).ok()?;
        let taken = |name: &String| laid.get(name).is_some_and(coded);
        if !self.weights.iter().all(taken) {
            return None;
        }
        let plain = (laid.keys())
            .filter(|name| !knobs.precisions.contains_key(*name))
            .filter(|name| !all.iter().any(|w| w.weights.contains(*name)))
            .count();
        // A bf16 scale and bias a group of 64.
        let held = self.elements * bits / 8 + self.elements / 16;
        let also = match plain {
            0 => String::new(),
            n => format!(", and quantizes {n} weight(s) stored as floats"),
        };
        Some(format!(
            "; `--precision {}` (with `--arch`) saves {} of it{also}",
            poem::star::word(target),
            crate::ui::bytes(self.landed.saturating_sub(held)),
        ))
    }

    /// Those of `contract`, each plane at the extents it lands at (`landed`,
    /// its plan's: a contract may leave a plane's to be inferred).
    fn over(contract: &ModelContract, landed: &[TensorDecl], metadata: &Metadata) -> Vec<Widened> {
        let extents: BTreeMap<&str, &[i64]> = (landed.iter())
            .map(|plane| (plane.name.as_str(), &plane.shape[..]))
            .collect();
        let declared: BTreeMap<&str, &TensorContract> = contract
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t))
            .collect();
        let held: BTreeMap<&str, &RawTensor> =
            metadata.weights().map(|t| (t.name.as_str(), t)).collect();
        let float =
            |e: &Encoding| matches!(e, Encoding::Raw(DType::F32 | DType::F16 | DType::Bf16));
        let affine = |e: &Encoding| {
            let spec = |spec: &QuantSpec| spec.scheme == QuantScheme::MlxAffineU4;
            matches!(e, Encoding::Quant(held) if spec(held))
        };
        // Each plane landing as floats or affine codes, and what it reads
        // through the planes between.
        let mut planes: Vec<(&TensorContract, &[i64], u64, BTreeSet<&str>)> = Vec::new();
        for tensor in &contract.tensors {
            let coded = affine(&tensor.encoding);
            if !tensor.visibility.is_public() || !(coded || float(&tensor.encoding)) {
                continue;
            }
            let shape = (tensor.shape.as_deref()).or(extents.get(tensor.name.as_str()).copied());
            let Some((shape, landed)) = shape.and_then(|shape| {
                let landed = checkpoint::types::encoding_nbytes(shape, &tensor.encoding)?;
                Some((shape, landed))
            }) else {
                continue;
            };
            let mut reads = BTreeSet::new();
            let mut decoded = false;
            let mut open = vec![tensor];
            let mut seen = BTreeSet::new();
            while let Some(at) = open.pop() {
                reads.extend(at.expr.sources());
                at.expr
                    .visit(&mut |node| decoded |= matches!(node, Expr::Scale { .. }));
                for name in at.expr.outputs() {
                    if seen.insert(name) {
                        open.extend(declared.get(name));
                    }
                }
            }
            // (codes made of decoded values are rounded: `requantized` says so)
            if !(coded && decoded)
                && reads
                    .iter()
                    .any(|name| held.get(name).is_some_and(|t| !float(&t.encoding)))
            {
                planes.push((tensor, shape, landed, reads));
            }
        }
        // A tensor several planes read (a bank's rows) is shared among them.
        let mut readers: BTreeMap<&str, u64> = BTreeMap::new();
        for (.., reads) in &planes {
            for name in reads {
                *readers.entry(name).or_default() += 1;
            }
        }
        let mut widened: BTreeMap<(u64, String), Widened> = BTreeMap::new();
        for (tensor, shape, landed, reads) in planes {
            let mut stored = 0;
            // The codes are the most of what is stored as no float: scales
            // may be codes themselves.
            let mut codes: BTreeMap<String, u64> = BTreeMap::new();
            for name in reads {
                let Some(raw) = held.get(name) else { continue };
                let bytes = raw.span_bytes / readers[name];
                stored += bytes;
                if !float(&raw.encoding) {
                    *codes.entry(format!("{:?}", raw.encoding)).or_default() += bytes;
                }
            }
            if landed <= stored {
                continue;
            }
            let elements: u64 = shape.iter().map(|&n| n as u64).product();
            let codes = codes.into_values().max().unwrap_or_default();
            let bits = (8 * codes + elements / 2) / elements;
            let to = match &tensor.encoding {
                Encoding::Raw(at) => format!("{at:?}").to_lowercase(),
                Encoding::Quant(spec) => {
                    format!(
                        "u{}g{}",
                        spec.normalized_bits(),
                        spec.normalized_group_size()
                    )
                }
            };
            let of = (widened.entry((bits, to.clone()))).or_insert_with(|| Widened {
                bits,
                to,
                coded: affine(&tensor.encoding),
                weights: Vec::new(),
                elements: 0,
                landed: 0,
                added: 0,
            });
            of.weights.push(tensor.name.clone());
            of.elements += elements;
            of.landed += landed;
            of.added += landed - stored;
        }
        widened.into_values().collect()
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
        | Expr::Scale { src, .. }
        | Expr::Unary { src, .. }
        | Expr::Bias { src, .. } => yields(src, checkpoint, contract),
        Expr::Concat { parts, .. } => parts
            .first()
            .and_then(|leg| yields(leg, checkpoint, contract)),
    }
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
    outside: &BTreeMap<String, PathBuf>,
) -> Result<Vec<(String, tokenizer::canonical::CanonicalTokenizer)>> {
    let target = runtime::engine::load::deployment(deployment)?;
    let served = target.program();
    if !served.program.tokenizers().is_empty() {
        return runtime::model::tokenizers::compiled(&served.program, &source.path, outside)
            .with_context(|| {
                format!(
                    "{}: the artifact is not written, because one without a working tokenizer \
                     cannot serve",
                    source.name
                )
            });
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
    banded: &[&'a TensorDecl],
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
    for decl in banded {
        entries.push((&decl.name, From::Decoded(decl)));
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
                let unwritten = |err| anyhow!("cannot write '{name}': {err}");
                if let Decoded::Spooled(spool) = decoded {
                    let bytes = spool.bytes(name)?;
                    writer.begin_tensor(decl, bytes).map_err(unwritten)?;
                    spool.each(name, |piece| writer.write(piece).map_err(unwritten))?;
                    writer.end_tensor().map_err(unwritten)?;
                    written_bytes += bytes;
                } else {
                    let bytes = decoded.take(name)?;
                    writer.add_tensor(decl, &bytes).map_err(unwritten)?;
                    written_bytes += bytes.len() as u64;
                }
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
                    .begin_tensor(copy.decl, copy.bytes())
                    .map_err(|err| anyhow!("cannot write '{name}': {err}"))?;
                let mut remaining = copy.bytes();
                while remaining > 0 {
                    let (filled, recycle) = &lanes[next % lanes.len()];
                    let buffer = filled
                        .recv()
                        .map_err(|_| anyhow!("a reader stopped before '{name}'"))?
                        .with_context(|| {
                            let path = chunks[next].path.unwrap_or_default();
                            format!("cannot read '{name}' from {path}")
                        })?;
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
                written_bytes += copy.bytes();
            }
        }
    }
    progress.on_convert_finish();
    Ok(written_bytes)
}

struct Chunk<'a> {
    /// The file it is read from; zeros where it is of none.
    path: Option<&'a str>,
    offset: u64,
    len: usize,
}

fn plan_chunks<'a>(entries: &[(&str, From<'a>)]) -> Vec<Chunk<'a>> {
    let mut chunks = Vec::new();
    for (_, entry) in entries {
        let From::Copy(copy) = entry else {
            continue;
        };
        for run in &copy.runs {
            let mut offset = run.offset;
            let mut remaining = run.len;
            while remaining > 0 {
                let len = remaining.min(CHUNK);
                chunks.push(Chunk {
                    path: run.path,
                    offset,
                    len: len as usize,
                });
                offset += len;
                remaining -= len;
            }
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
    let Some(path) = chunk.path else {
        buffer[..chunk.len].fill(0);
        return Ok(());
    };
    let file = match open.entry(path) {
        std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
        std::collections::hash_map::Entry::Vacant(slot) => slot.insert(
            std::fs::OpenOptions::new()
                .read(true)
                .write(consume.is_some())
                .open(path)?,
        ),
    };
    read_exact_at(file, &mut buffer[..chunk.len], chunk.offset)?;
    if let Some(ledger) = consume
        && ledger.last_read(Path::new(path), chunk.offset, chunk.len as u64)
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
            factors: Default::default(),
        };
        assert_eq!(Widened::over(&contract, &[], &metadata), []);
        contract.tensors.push(between);
        // Its extents the plan's to infer, as a bank's joined rows are.
        contract.tensors.push(TensorContract::inferred(
            "table",
            Expr::out("between".to_string()),
            bf16.clone(),
        ));
        let landed = TensorDecl {
            id: TensorId(0),
            name: "table".into(),
            shape: vec![64, 256],
            encoding: bf16,
            alignment: 64,
            visibility: Default::default(),
        };
        assert_eq!(
            Widened::over(&contract, &[landed], &metadata),
            [Widened {
                bits: 6,
                to: "bf16".into(),
                coded: false,
                weights: vec!["table".into()],
                elements: 64 * 256,
                landed: 64 * 256 * 2,
                added: 64 * 256 * 2 - (64 * 48 * 4 + 64 * 4 * 2),
            }]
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
            float8: Vec::new(),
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
load("./lib/checkpoints.poem", "read_bank", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    read_bank(b, s.bank, [["experts.{}.w".format(e)] for e in range(4)])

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

    /// A table joined of a release's shards and zero rows, written as they are
    /// read, states the blocks of the table held whole, though a shard ends
    /// within one: a page each, as a token reads a row of it.
    #[test]
    fn a_table_joined_of_shards_states_the_blocks_of_one_held_whole() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        tiny_lm(home.path());
        // 64 rows of 128 bytes, the last three of them zeros.
        let row = 128usize;
        let mut table: Vec<u8> = (0..61 * row).map(|at| (at % 97) as u8).collect();
        table.resize(64 * row, 0);
        let import = |name: &str, legs: &str, shards: &[(&str, usize)]| {
            let entry = home.path().join(format!("{name}.poem"));
            let program = r#"
load("./lib/checkpoints.poem", "read_expr", "read_weight")

def forward(s, inputs):
    output("logits", s.head(s.embed(inputs.tokens())))

def checkpoints(b, s):
    read_expr(b, s.embed, LEGS)
    read_weight(b, s.head, "head.weight")

def model():
    return program(
    struct(embed = embed(64, 64), head = linear(64, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
)
"#;
            std::fs::write(&entry, program.replace("LEGS", legs)).expect("entry");
            let mut header = serde_json::Map::new();
            let mut at = 0;
            for &(shard, rows) in shards.iter().chain(&[("head.weight", 64)]) {
                let to = at + rows * row;
                header.insert(
                    shard.into(),
                    serde_json::json!({"dtype": "BF16", "shape": [rows, 64], "data_offsets": [at, to]}),
                );
                at = to;
            }
            let header = serde_json::Value::Object(header).to_string();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(header.as_bytes());
            file.extend_from_slice(&table[..at - 64 * row]);
            file.extend(std::iter::repeat_n(0u8, 64 * row));
            let snapshot = home.path().join(name);
            std::fs::create_dir_all(&snapshot).expect("snapshot");
            std::fs::write(snapshot.join("model.safetensors"), file).expect("weights");
            let out = home.path().join(format!("{name}.zt"));
            run(
                ImportOptions {
                    source: snapshot.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    out: Some(out.clone()),
                    force: true,
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            )
            .unwrap_or_else(|why| panic!("{why:#}"));
            let artifact = checkpoint::file::serve::Artifact::open(&out).expect("it opens");
            artifact.verify(&["embed"]).expect("its blocks are stated");
            let blob = &artifact.manifest().objects["embed"].blob;
            let blocks = blob.blocks.as_ref().expect("blocks");
            let file = std::fs::read(&out).expect("the artifact");
            let digests = blocks.digests(blob.length);
            assert_eq!(
                file[blob.offset as usize..][..blob.length as usize],
                table[..],
                "{name}"
            );
            let digests = file[digests.start as usize..digests.end as usize].to_vec();
            (blocks.size, digests)
        };
        let whole = import(
            "whole",
            r#"["embed"], lambda: src("embed")"#,
            &[("embed", 64)],
        );
        assert_eq!(whole.0, checkpoint::ROW_BLOCK_BYTES);
        let joined = r#"["embed.0", "embed.1"], lambda: concat(0, [src("embed.0"), src("embed.1"), fill(0.0, [3, 64], stored("embed.0"))])"#;
        assert_eq!(
            import("joined", joined, &[("embed.0", 33), ("embed.1", 28)]),
            whole
        );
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
        let import_with = |args: poem::Args, out: &Path, platform| {
            run(
                ImportOptions {
                    source: snapshot.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), args),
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
        let import = |out: &Path, platform| import_with(poem::Args::new(), out, platform);

        let kept = home.path().join("kept.zt");
        let said = match import(&kept, None).unwrap_or_else(|why| panic!("{why:#}")) {
            Outcome::Did(said) => said,
            other => panic!("it imports: {other:?}"),
        };
        // The table a token reads a row of states its blocks by the page.
        let artifact = checkpoint::file::serve::Artifact::open(&kept).expect("kept");
        let block = |object| artifact.blocks(object).expect("blocks").block_bytes();
        assert_eq!(block("embed"), checkpoint::ROW_BLOCK_BYTES);
        assert_eq!(block("head"), checkpoint::BLOCK_BYTES);
        assert!(kept.is_file(), "an artifact CUDA loads is kept");
        let last = said.lines().last().unwrap_or_default();
        assert!(
            said.contains("does not load on Metal: ")
                && last.contains("does not load on Vulkan: ")
                && said.matches("`gather.split_heads`").count() == 1
                && last.ends_with("It loads on Cuda."),
            "the platforms it does not load on are said last: {said}"
        );
        // Asked for in f32, no card is named as one it loads on.
        let f32s = poem::Args::new().with("dtype", poem::Arg::Str("f32".into()));
        let said = match import_with(f32s, &home.path().join("f32.zt"), None) {
            Ok(Outcome::Did(said)) => said,
            other => panic!("it imports: {other:?}"),
        };
        assert!(
            said.ends_with("whether another engine has every kernel for it, its load says.")
                && !said.contains("It loads on"),
            "{said}"
        );
        let named = home.path().join("for_cuda.zt");
        import(&named, Some(Platform::Cuda.into())).unwrap_or_else(|why| panic!("{why:#}"));
        assert!(
            named.is_file(),
            "an artifact the named platform loads is kept"
        );

        let refused = home.path().join("for_metal.zt");
        let why = import(&refused, Some(Platform::Metal.into()))
            .expect_err("an artifact the named platform does not load is refused");
        let why = format!("{why:#}");
        assert!(
            why.contains("nothing is written: it would not load on Metal"),
            "{why}"
        );
        assert!(!refused.exists(), "it is refused before it is written");
        runtime::catalog::clear_program();
    }

    /// A release of a model that sees: the argument that leaves its eyes out
    /// is no fault of an importer's that names them; `--without` says which
    /// argument that is where the release holds them, and passes over a half
    /// of them.
    #[test]
    fn a_part_is_left_out_by_its_argument_or_where_the_release_lacks_it() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let write = |path: &str, text: &str| {
            let path = home.path().join(path);
            std::fs::create_dir_all(path.parent().expect("a folder")).expect("folders");
            std::fs::write(&path, text).expect("a file");
            path
        };
        let codec = include_str!("../../../importers/lib/codec.poem");
        write("importers/lib/codec.poem", codec);
        let entry = write(
            "models/seer.poem",
            r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    if s.vision != None:
        output("vision", s.vision.norm(s.vision.proj(x)))
    output("logits", s.head(x))

def config(vision = True):
    return struct(vision = vision)

def model(vision = True):
    eyes = struct(proj = linear(16, 16), norm = linear(16, 16)) if vision else None
    return program(
        struct(embed = embed(64, 16), head = linear(16, 64), vision = eyes),
        forward,
        parts = {"vision": "vision"} if vision else {},
    )
"#,
        );
        write(
            "importers/seer.poem",
            r#"
load("./lib/codec.poem", "read_weight")

def checkpoints(b, s, _c):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    if s.vision != None:
        read_weight(b, s.vision.proj, "vision.proj.weight", part = "vision")
        read_weight(b, s.vision.norm, "vision.norm.weight", part = "vision")

def precisions(target, _c):
    return {"vision.**": dtype.bf16}
"#,
        );
        let release = |name: &str, held: &[&str]| {
            let mut tensors = serde_json::Map::new();
            let mut at = 0;
            for tensor in held {
                let rows = if tensor.starts_with("vision") { 16 } else { 64 };
                let end = at + rows * 16 * 2;
                let stated = serde_json::json!({
                    "dtype": "BF16", "shape": [rows, 16], "data_offsets": [at, end],
                });
                tensors.insert((*tensor).to_string(), stated);
                at = end;
            }
            let header = serde_json::Value::Object(tensors).to_string();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header.as_bytes());
            file.resize(file.len() + at, 0);
            let dir = home.path().join(name);
            std::fs::create_dir_all(&dir).expect("release");
            std::fs::write(dir.join("model.safetensors"), file).expect("weights");
            dir
        };
        let [text, eyes] = [
            ["embed.weight", "head.weight"],
            ["vision.norm.weight", "vision.proj.weight"],
        ];
        let whole = release("whole", &[text, eyes].concat());
        let half = release("half", &[&text[..], &eyes[..1]].concat());
        let import = |source: &Path, args: poem::Args, without: &[&str]| {
            let options = ImportOptions {
                source: source.to_string_lossy().into_owned(),
                spec: Some(SpecTarget {
                    arch: runtime::arch::Arch::new(&entry.to_string_lossy(), args),
                    importer: None,
                }),
                out: Some(home.path().join("seer.zt")),
                without: without.iter().map(ToString::to_string).collect(),
                dry_run: true,
                ..ImportOptions::default()
            };
            run(options, &mut NoopObserver).map_err(|why| format!("{why:#}"))
        };
        let blind = || poem::Args::new().with("vision", poem::Arg::Bool(false));
        import(&whole, poem::Args::new(), &[]).expect("whole");
        import(&whole, blind(), &[]).expect("its argument leaves the part out");
        let why = import(&whole, poem::Args::new(), &["vision"]).unwrap_err();
        assert!(why.contains("`-a vision=false`"), "{why}");
        let why = import(&half, poem::Args::new(), &[]).unwrap_err();
        assert!(why.contains("vision.proj.weight"), "{why}");
        import(&half, poem::Args::new(), &["vision"]).expect("half a part is passed over");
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

            // It names the program serving it, and holds its tensors alone.
            let (named, driver) =
                runtime::arch::Arch::of_artifact(&artifact).expect("it names its .poem");
            assert_eq!(
                (named.file.as_str(), driver),
                (&*entry.to_string_lossy(), None)
            );
            let checked =
                crate::check::of_zt_file("tiny.zt", &artifact, Platform::Cuda.into(), None);
            assert!(checked.package.is_some(), "{:?}", checked.reason);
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

    /// `--precision` imports a layer's product at the target, its table and
    /// head wide: a release's bf16 projection lands as u4g64 planes. A target
    /// a weight cannot be held at is refused by the weight's name before an
    /// artifact is written, with the targets the model takes; a weight the
    /// release stores quantized is kept as stored.
    #[test]
    fn an_import_at_a_precision_lays_a_layer_s_product_there() {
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
    output("logits", ops.linear.lm_head(s.layers[0](s.embed(inputs.tokens())), s.head))

def read(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.layers[0], "proj.weight", quantized = "read")
    read_weight(b, s.head, "head.weight")

def checkpoints(b, s):
    return [checkpoint("hf", told = told, recognizes = lambda ckpt: has("proj.weight"), extra = read)]

def model():
    return program(
    struct(embed = embed(64, {k}), layers = [linear({k}, 128)], head = linear(128, 64)),
    forward,
    checkpoints = checkpoints,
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
        let import = |entry: &Path, dir: &Path, out: &Path, platform: Option<Platform>| {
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
                    platform: platform.map(Into::into),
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
        // offset; the table and the head at bf16.
        let artifact = home.join("held.zt");
        import(&entry(256), &release("wide", &wide(256)), &artifact, None)
            .unwrap_or_else(|why| panic!("{why:#}"));
        let stated = formats(&artifact);
        assert_eq!(stated["layers.0"], Dtype::U4g64, "{stated:?}");
        assert_eq!(stated["embed"], Dtype::Bf16, "{stated:?}");
        assert_eq!(stated["head"], Dtype::Bf16, "{stated:?}");
        let metadata = parse_metadata(&artifact).expect("metadata");
        let bytes = |name: &str| metadata.tensor_by_name(name).map(|t| t.span_bytes);
        assert_eq!(bytes("layers.0"), Some(128 * 256 / 2));
        assert_eq!(bytes("embed"), Some(64 * 256 * 2));
        let factors: u64 = metadata
            .weights()
            .filter(|t| t.name.starts_with("layers.0."))
            .map(|t| t.span_bytes)
            .sum();
        assert_eq!(factors, 2 * 128 * (256 / 64) * 2);

        // A projection contracting over 96 is no whole number of u4g64's
        // groups: refused by its name, with what the model takes, and no
        // artifact written.
        let refused = home.join("refused.zt");
        let why = import(&entry(96), &release("narrow", &wide(96)), &refused, None)
            .expect_err("a contraction of 96 is no whole number of 64-code groups");
        let why = format!("{why:#}");
        for named in [
            "--precision u4g64",
            "`layers.0` contracts over 96",
            "it takes",
            "in its place, u4g32 does",
        ] {
            assert!(why.contains(named), "{named}: {why}");
        }
        assert!(!refused.exists());

        // A release's block FP8 projection is kept as it is stored.
        let mut fp8 = wide(256);
        fp8[1] = ("proj.weight", "F8_E4M3", vec![128, 256], 1);
        fp8.push(("proj.weight_scale_inv", "F32", vec![1, 2], 4));
        let kept = home.join("kept.zt");
        let fp8 = release("fp8", &fp8);
        import(&entry(256), &fp8, &kept, None).unwrap_or_else(|why| panic!("{why:#}"));
        let stated = formats(&kept);
        assert_eq!(stated["layers.0"], Dtype::E4m3tile128, "{stated:?}");
        assert_eq!(stated["head"], Dtype::Bf16, "{stated:?}");

        // Its product reads its activations as they are, which CUDA has no
        // kernel for over FP8 codes: no import for it is written.
        let why = import(&entry(256), &fp8, &refused, Some(Platform::Cuda))
            .expect_err("a plain product over FP8 codes loads on no CUDA engine");
        let why = format!("{why:#}");
        assert!(why.contains("`layers.0`, stored as E4m3"), "{why}");
        assert!(!refused.exists());
        runtime::catalog::clear_program();
    }

    /// A mixture's release in `home`: a projection in block FP8, its two experts
    /// too where `coded`, the rest bf16.
    fn fp8_mixture(home: &Path, coded: bool) -> PathBuf {
        let dir = home.join(if coded { "coded" } else { "partly" });
        std::fs::create_dir_all(&dir).expect("snapshot");
        let mut header = Vec::new();
        let mut body: Vec<u8> = Vec::new();
        let mut put = |name: &str, dtype: &str, shape: &[u64], byte: &[u8]| {
            let at = body.len();
            let count = shape.iter().product::<u64>() as usize;
            body.extend(byte.iter().copied().cycle().take(count * byte.len()));
            header.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{}]}}"#,
                body.len()
            ));
        };
        for (name, shape) in [
            ("embed.weight", [64, 128]),
            ("router.weight", [2, 128]),
            ("head.weight", [64, 128]),
        ] {
            put(name, "BF16", &shape, &0x3f80u16.to_le_bytes());
        }
        for name in ["up", "experts.0", "experts.1"] {
            if !coded && name != "up" {
                let half = 0x3f80u16.to_le_bytes();
                put(&format!("{name}.weight"), "BF16", &[128, 128], &half);
                continue;
            }
            put(&format!("{name}.weight"), "F8_E4M3", &[128, 128], &[0x38]);
            // (Qwen3 8B's factors are bf16, a mixture's f32)
            let (scale, at) = match name {
                "up" => (&0.5f32.to_le_bytes()[2..], "BF16"),
                _ => (&0.5f32.to_le_bytes()[..], "F32"),
            };
            put(&format!("{name}.weight_scale_inv"), at, &[1, 1], scale);
        }
        let header = format!("{{{}}}", header.join(","));
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&body);
        std::fs::write(dir.join("model.safetensors"), file).expect("weights");
        dir
    }

    /// A release's block-FP8 projection and experts are kept as stored by an
    /// import to a target, which Vulkan, streaming experts out of the file,
    /// does not load: the import for it is refused with the flags of one that
    /// it does. Asked to recode, each is decoded and stored at the target.
    #[test]
    fn an_import_that_recodes_quantizes_a_release_s_codes_again() {
        use poem::Dtype;
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let home = home.path();
        tiny_lm(home);
        let entry = home.join("coded_moe.poem");
        std::fs::write(
            &entry,
            r#"
load("./lib/checkpoints.poem", "read_bank", "read_weight", "told")

def forward(s, inputs):
    x = s.layers[0].up(s.embed(inputs.tokens()))
    routes, weights = ops.linear.moe_route(s.layers[0].router(x), 2, 1, routing.softmax())
    y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, s.layers[0].bank, routes, 1), weights)
    output("logits", ops.linear.lm_head(y, s.head))

def read(b, s):
    l = s.layers[0]
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, l.up, "up.weight")
    read_weight(b, l.router, "router.weight")
    read_bank(b, l.bank, [["experts.{}.weight".format(e)] for e in range(2)])
    read_weight(b, s.head, "head.weight")

def checkpoints(b, s):
    return [checkpoint("hf", told = told, recognizes = lambda ckpt: has("up.weight"), extra = read)]

# (the release is no default size, and its products take a precision)
_dtype = dtype

SIZES = {"other": 64, "own": 128}

def model(size = "other", dtype = None, drafter = None):
    n = SIZES[size]
    if drafter not in [None, size]:
        fail("this size drafts by {} alone".format(size))
    acts = getattr(_dtype, dtype) if dtype != None else None
    layer = struct(up = linear(n, n, dtype = acts), router = linear(n, 2), bank = expert_bank(2, n, n))
    return program(
        struct(embed = embed(64, n), layers = [layer], head = linear(n, 64)),
        forward,
        checkpoints = checkpoints,
    )
"#,
        )
        .expect("entry");
        let dir = fp8_mixture(home, true);
        let import = |out: &Path, precision, recode, platform: Option<Platform>| {
            let done = run(
                ImportOptions {
                    source: dir.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    precision,
                    recode,
                    out: Some(out.to_path_buf()),
                    force: true,
                    platform: platform.map(Into::into),
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            );
            done.map(|_| {
                let src = checkpoint::file::snapshot::open(out).expect("open");
                poem_compiler::catalog::artifact_formats(&src).expect("formats")
            })
            .map_err(|why| format!("{why:#}"))
        };
        let coded = ["layers.0.up", "layers.0.bank"];
        let out = home.join("out.zt");
        let to = Some(Dtype::U8g64);
        let kept = import(&out, to, false, None).unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(coded.map(|name| kept[name]), [Dtype::E4m3tile128; 2]);

        let nowhere = home.join("nowhere.zt");
        let refused = import(&nowhere, to, false, Some(Platform::Vulkan));
        let why = refused.expect_err("Vulkan streams no block-FP8 expert");
        for named in [
            "nothing is written",
            "1 in e4m3tile128 (layers.*.bank)",
            "--precision u8g64 --recode",
        ] {
            assert!(why.contains(named), "{named}: {why}");
        }
        assert!(!nowhere.exists());

        let recoded = import(&out, to, true, Some(Platform::Vulkan));
        let recoded = recoded.unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(coded.map(|name| recoded[name]), [Dtype::U8g64; 2]);
        assert_eq!(recoded["embed"], Dtype::Bf16);

        let why = import(&out, None, true, None).expect_err("recoded to nothing named");
        assert!(
            why.contains("--recode") && why.contains("--precision"),
            "{why}"
        );
        // A drafter the default size has not is judged at the release's own.
        let drafting = |drafter: &str| {
            let args = poem::Args::new().with("drafter", poem::Arg::Str(drafter.into()));
            let arch = runtime::arch::Arch::new(&entry.to_string_lossy(), args);
            let importer = None;
            at_size_told(&SpecTarget { arch, importer }, &dir)
        };
        let (_, size) = drafting("own").expect("its size has it").expect("told");
        assert_eq!(size, poem::Arg::Str("own".into()));
        let why = drafting("neither").expect_err("no size has it");
        assert!(format!("{why:#}").contains("drafts by"), "{why:#}");
        runtime::catalog::clear_program();
    }

    /// A family whose importer keeps a release's experts in their codes in one
    /// of its forms, whatever the target, and decodes them in another (Inkling's
    /// `packed`): an import that recodes takes the one that decodes them, says
    /// what it decodes, and is what a refusal of the other names. A form stated
    /// is the one taken.
    #[test]
    fn an_import_that_recodes_takes_the_form_that_keeps_no_codes() {
        use poem::Dtype;
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let home = home.path();
        let [model, importer] = ["models", "importers"].map(|of| home.join(of).join("formed.poem"));
        let lib = home.join("importers/lib");
        for dir in [&home.join("models"), &lib] {
            std::fs::create_dir_all(dir).expect("a directory");
        }
        let codec = include_str!("../../../importers/lib/codec.poem");
        std::fs::write(lib.join("codec.poem"), codec).expect("the codec");
        let program = r#"
def forward(s, inputs):
    l = s.layers[0]
    x = l.up(s.embed(inputs.tokens()))
    routes, weights = ops.linear.moe_route(l.router(x), 2, 1, routing.softmax())
    y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, l.bank, routes, 1), weights)
    output("logits", ops.linear.lm_head(y, s.head))

FORMS = {"packed": [True, False]}

def config(packed = False):
    return struct(packed = packed)

def model(packed = False):
    layer = struct(up = linear(128, 128), router = linear(128, 2), bank = expert_bank(2, 128, 128))
    return program(struct(embed = embed(64, 128), layers = [layer], head = linear(128, 64)), forward)
"#;
        std::fs::write(&model, program).expect("the model");
        let reads = r#"
load("./lib/codec.poem", "read_bank", "read_from", "read_weight")

def checkpoints(b, s, c):
    def read(b, s):
        l = s.layers[0]
        read_weight(b, s.embed, "embed.weight")
        read_weight(b, l.up, "up.weight")
        read_weight(b, l.router, "router.weight")
        read_weight(b, s.head, "head.weight")
        experts = [["experts.{}.weight".format(e)] for e in range(2)]
        held = dtype.e4m3tile128 if c.packed else dtype.bf16
        read_from(b, [(l.bank, experts)], lambda: read_bank(b, l.bank, experts), held = held)

    return [checkpoint("hf", recognizes = lambda ckpt: has("up.weight"), extra = read)]

def precisions(target, c):
    return {"layers.*.bank": dtype.e4m3tile128} if c.packed else {}
"#;
        std::fs::write(&importer, reads).expect("the importer");
        let dir = fp8_mixture(home, true);
        let out = home.join("out.zt");
        let import = |args: &[&str], recode, platform: Option<Platform>| {
            let args = poem::Args::parse(args.iter().copied()).expect("the arguments parse");
            let done = run(
                ImportOptions {
                    source: dir.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&model.to_string_lossy(), args),
                        importer: Some(importer.clone()),
                    }),
                    precision: Some(Dtype::U8g64),
                    recode,
                    out: Some(out.clone()),
                    force: true,
                    platform: platform.map(Into::into),
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            );
            done.map(|_| {
                let src = checkpoint::file::snapshot::open(&out).expect("open");
                let held = poem_compiler::catalog::artifact_formats(&src).expect("formats");
                ["layers.0.up", "layers.0.bank"].map(|name| held[name])
            })
            .map_err(|why| format!("{why:#}"))
        };
        let coded = Dtype::E4m3tile128;
        assert_eq!(import(&[], false, None), Ok([coded; 2]));
        let why = import(&[], false, Some(Platform::Vulkan)).expect_err("the experts are kept");
        assert!(why.contains("--precision u8g64 --recode"), "{why}");
        let anew = import(&[], true, Some(Platform::Vulkan));
        assert_eq!(anew, Ok([Dtype::U8g64; 2]));
        let stated = import(&["packed=true"], true, None);
        assert_eq!(stated, Ok([Dtype::U8g64, coded]));

        // What it says it decodes is what the release stores so.
        let spec = SpecTarget {
            arch: runtime::arch::Arch::new(&model.to_string_lossy(), poem::Args::new()),
            importer: Some(importer.clone()),
        };
        let at = |name: &str| (name.to_string(), poem::Precision::of(Dtype::U8g64));
        let at = BTreeMap::from(["layers.0.up", "layers.0.bank"].map(at));
        for (release, says) in [
            (
                dir.clone(),
                "2 weight(s) stored e4m3tile128 are decoded and stored u8g64: layers.*.bank, layers.*.up",
            ),
            (
                fp8_mixture(home, false),
                "1 weight(s) stored e4m3tile128 are decoded and stored u8g64: layers.*.up",
            ),
        ] {
            let src = checkpoint::file::snapshot::open(&release).expect("the release opens");
            let metadata = parse_metadata(&release).expect("its header reads");
            let codes = codes_of(&spec, &release, &src, &metadata);
            assert_eq!(recoded(&codes.expect("a form reads it"), &at), [says]);
        }
        runtime::catalog::clear_program();
    }

    /// A release's FP8 lands at the values its factors make, however an
    /// importer lays it out: an expression's gather and join, rows gathered,
    /// exponents stored as bytes. Plain float8, beside no scale, lands as it
    /// is; a scale by a name no reader knows is refused.
    #[test]
    fn a_release_s_fp8_lands_under_its_factors_however_it_is_laid() {
        let _served = SERVED
            .lock()
            .expect("another import test failed while serving its program");
        let home = tempfile::tempdir().expect("home");
        let home = home.path();
        tiny_lm(home);
        // Codes of one in the first 128 rows and of two past them.
        let codes: Vec<u8> = (0..256 * 256)
            .map(|at| [0x38, 0x40][at / (128 * 256)])
            .collect();
        let half = |count: usize| 0.5f32.to_le_bytes().repeat(count);
        type Plane<'a> = (&'a str, &'a str, Vec<u64>, Vec<u8>);
        let blocks: Plane = ("up.weight_scale_inv", "F32", vec![2, 2], half(4));
        let exponents: Plane = ("up.weight_scale", "U8", vec![256, 8], vec![126; 256 * 8]);
        let odd: Plane = ("up.odd_scale", "F32", vec![1], half(1));
        // A plane of half the rows, an exponent a 32-square block of it.
        let halved: [Plane; 2] = [
            (
                "half.weight",
                "F8_E4M3",
                vec![128, 256],
                vec![0x38; 128 * 256],
            ),
            ("half.scale", "F8_E8M0", vec![4, 8], vec![126; 4 * 8]),
        ];
        let twice = r#"b.read_expr(s.up, concat(0, [src("half.weight")] * 2))"#;
        let [blocks, exponents, odd] = [[blocks], [exponents], [odd]];
        let turned = "list(range(128, 256)) + list(range(0, 128))";
        let reads = |how: &str| how.replace("ROWS", turned);
        let expression = reads(r#"b.read_expr(s.up, src("up.weight").gather(0, ROWS))"#);
        let joined = r#"b.read_expr(s.up, concat(0, [src("up.weight").slice(0, 128, 128), src("up.weight").slice(0, 0, 128)]))"#;
        let rows = reads(r#"read_weight(b, s.up, "up.weight", rows = ROWS, quantized = "read")"#);
        let gathered = reads(r#"b.read_gathered(s.up, "up.weight", ROWS)"#);
        let plain = r#"read_weight(b, s.up, "up.weight", quantized = "read")"#;
        for (what, how, beside, want) in [
            (
                "an expression's rows",
                &*expression,
                &blocks[..],
                Ok([1.0, 0.5]),
            ),
            ("an expression's join", joined, &blocks[..], Ok([1.0, 0.5])),
            ("rows a reader keeps", &*rows, &blocks[..], Ok([1.0, 0.5])),
            ("rows gathered", &*gathered, &blocks[..], Ok([1.0, 0.5])),
            ("exponents as bytes", plain, &exponents[..], Ok([0.5, 1.0])),
            (
                "exponents as bytes, gathered",
                &*rows,
                &exponents[..],
                Ok([1.0, 0.5]),
            ),
            ("plain float8", plain, &[], Ok([1.0, 2.0])),
            ("plain float8, gathered", &*rows, &[], Ok([2.0, 1.0])),
            (
                "a plane joined with itself",
                twice,
                &halved[..],
                Ok([0.5, 0.5]),
            ),
            (
                "a scale of no known name",
                plain,
                &odd[..],
                Err("up.odd_scale"),
            ),
        ] {
            let entry = home.join("fp8_lm.poem");
            let text = r#"
load("./lib/checkpoints.poem", "read_weight", "told")

def forward(s, inputs):
    output("logits", ops.linear.lm_head(s.up(s.embed(inputs.tokens())), s.head))

def read(b, s):
    read_weight(b, s.embed, "embed.weight")
    read_weight(b, s.head, "head.weight")
    if b.reads_weights:
        HOW
    else:
        b.reads_leaf(s.up, "NOTED", yields = dtype.bf16)

def checkpoints(b, s):
    return [checkpoint("hf", told = told, recognizes = lambda ckpt: has("up.weight"), extra = read)]

def model():
    return program(
        struct(embed = embed(64, 256), up = linear(256, 256), head = linear(256, 64)),
        forward,
        checkpoints = checkpoints,
    )
"#;
            let noted = match how.contains("half.weight") {
                true => "half.weight",
                false => "up.weight",
            };
            std::fs::write(&entry, text.replace("HOW", how).replace("NOTED", noted))
                .expect("entry");
            let ones = 0x3f80u16.to_le_bytes().repeat(64 * 256);
            let mut planes: Vec<Plane> = vec![
                ("embed.weight", "BF16", vec![64, 256], ones.clone()),
                ("head.weight", "BF16", vec![64, 256], ones),
                ("up.weight", "F8_E4M3", vec![256, 256], codes.clone()),
            ];
            planes.extend(beside.iter().cloned());
            let dir = home.join("release");
            std::fs::create_dir_all(&dir).expect("snapshot");
            let (mut header, mut body) = (Vec::new(), Vec::new());
            for (name, dtype, shape, bytes) in &planes {
                let at = body.len();
                body.extend_from_slice(bytes);
                header.push(format!(
                    r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{}]}}"#,
                    body.len()
                ));
            }
            let header = format!("{{{}}}", header.join(","));
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(header.as_bytes());
            file.extend_from_slice(&body);
            std::fs::write(dir.join("model.safetensors"), file).expect("weights");

            let out = home.join("out.zt");
            let done = run(
                ImportOptions {
                    source: dir.to_string_lossy().into_owned(),
                    spec: Some(SpecTarget {
                        arch: runtime::arch::Arch::new(&entry.to_string_lossy(), poem::Args::new()),
                        importer: None,
                    }),
                    out: Some(out.clone()),
                    force: true,
                    ..ImportOptions::default()
                },
                &mut NoopObserver,
            );
            let landed = done.map_err(|why| format!("{why:#}")).map(|_| {
                let metadata = parse_metadata(&out).expect("metadata");
                let up = metadata.tensor_by_name("up").expect("it holds `up`");
                assert_eq!(up.span_bytes, 256 * 256 * 2, "{what}: `up` at bf16");
                let file = std::fs::read(&out).expect("the artifact");
                let values = &file[up.file_offset as usize..][..up.span_bytes as usize];
                let at = |row: usize| {
                    let le = &values[row * 256 * 2..][..2];
                    f32::from_bits(u32::from(u16::from_le_bytes([le[0], le[1]])) << 16)
                };
                assert!((0..256).all(|row| at(row) == at(row / 128 * 128)), "{what}");
                [at(0), at(128)]
            });
            match want {
                Ok(want) => assert_eq!(landed, Ok(want), "{what}"),
                Err(named) => {
                    let why = landed.expect_err(what);
                    assert!(why.contains(named), "{what}: {why}");
                }
            }
        }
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

def dtype_of(word):
    return getattr(dtype, word) if word != None else None

def model(dtype = None):
    return program(
    struct(embed = embed(64, 256), proj = linear(256, 128, dtype_of(dtype)), head = linear(128, 64), layers = [1]),
    forward,
    checkpoints = checkpoints,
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
            // (by the arguments the import read off the release)
            let args = runtime::catalog::served_program()
                .expect("the import served its program")
                .program()
                .program
                .args()
                .clone();
            assert_eq!(args.get("dtype").is_some(), format != Dtype::Nvfp4);
            let served = runtime::catalog::serve_program(
                &runtime::arch::Arch::new(&entry.to_string_lossy(), args),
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
