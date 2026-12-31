//! The model catalog this process serves: the models shipped with pie
//! (`share/pie/models`, as `daemon::paths::share_dirs` finds it, read once;
//! the directory `PIE_MODELS_DIR` names in its place),
//! with an explicit overlay directory ([`overlay_dir`], `[runtime]
//! models_dir`) or explicit files ([`overlay`]) over them. A browser has no
//! files: its page gives the models shipped too ([`ship`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use poem::star::{Shelf, Source};
pub(crate) use poem_compiler::catalog::models_dirs;
pub use poem_compiler::catalog::{Deployment, Refused, Stored, Tree, requantizes, strip_pp_suffix};
pub use poem_compiler::identify::Unidentified;

/// The models one directory ships, as first read from it.
struct Shipped {
    /// None where no such directory is: nothing is shipped then, but what
    /// [`ship`] gave.
    dir: Option<PathBuf>,
    tree: Tree,
}

impl Shipped {
    fn read(dir: Option<PathBuf>) -> Result<Shipped, Refused> {
        let tree = match &dir {
            Some(dir) => Tree::read(dir)?,
            None => Tree::default(),
        };
        Ok(Shipped::of(dir, tree))
    }

    fn of(dir: Option<PathBuf>, tree: Tree) -> Shipped {
        Shipped { dir, tree }
    }
}

/// The models shipped, read again only where another directory is stated
/// (`daemon::paths::set_share_dir`) or one appears.
static SHIPPED: RwLock<Option<Arc<Shipped>>> = RwLock::new(None);

fn read_shipped() -> Result<Arc<Shipped>, Refused> {
    let dir = models_dirs().into_iter().find(|dir| dir.is_dir());
    let held = SHIPPED
        .read()
        .expect("the shipped models lock poisoned")
        .clone();
    if let Some(held) = held.filter(|held| held.dir == dir) {
        return Ok(held);
    }
    let read = Arc::new(Shipped::read(dir)?);
    *SHIPPED.write().expect("the shipped models lock poisoned") = Some(Arc::clone(&read));
    Ok(read)
}

/// Ships `files`, each named by its path under a models directory, for a host
/// with no `share/pie` (a browser's page). Refuses one no such directory holds.
pub fn ship(files: impl IntoIterator<Item = (String, String)>) -> Result<(), Refused> {
    let tree = Tree::default().overlay(files)?;
    *SHIPPED.write().expect("the shipped models lock poisoned") =
        Some(Arc::new(Shipped::of(None, tree)));
    Ok(())
}

/// The models shipped, none where they cannot be read: [`require`] is what
/// says so to the one who can mend it.
fn shipped() -> Arc<Shipped> {
    read_shipped().unwrap_or_else(|why| {
        tracing::warn!("the models shipped with pie cannot be read: {why}");
        Arc::new(Shipped::of(None, Tree::default()))
    })
}

/// Refuses a process that has no models: none shipped, and none overlaid.
///
/// # Errors
///
/// Names the places looked, or the file that cannot be read.
pub fn require() -> Result<(), Refused> {
    if is_overlaid() || !read_shipped()?.tree.packages.is_empty() {
        return Ok(());
    }
    let looked: Vec<String> = models_dirs()
        .iter()
        .map(|dir| dir.display().to_string())
        .collect();
    Err(Refused(if looked.is_empty() {
        "no models: the page gave none".to_string()
    } else {
        format!(
            "no models: none of {} holds any. They ship beside pie as `share/pie/models`; \
             PIE_MODELS_DIR names a directory of them in its place",
            looked.join(", ")
        )
    }))
}

/// Where the programs this process serves are read from, for its log: the
/// models directory, and the overlay over it.
#[must_use]
pub fn programs_source() -> String {
    let shipped = shipped();
    let mut said = match (&shipped.dir, shipped.tree.packages.is_empty()) {
        (Some(dir), _) => format!("programs from {}", dir.display()),
        (None, false) => "programs the page gave".to_string(),
        (None, true) => "no programs shipped".to_string(),
    };
    let overlaid = OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref()
        .map(|o| (o.dir.clone(), o.files.len()));
    match overlaid {
        Some((Some(dir), _)) => said += &format!(", {} over them", dir.display()),
        Some((None, files)) => said += &format!(", {files} files the page gave over them"),
        None => {}
    }
    said
}

struct ActiveOverlay {
    dir: Option<PathBuf>,
    files: Vec<(String, String)>,
}

static OVERLAID: RwLock<Option<ActiveOverlay>> = RwLock::new(None);

/// The models shipped with pie, as files.
#[must_use]
pub fn shipped_tree() -> Tree {
    shipped().tree.clone()
}

/// The name the file at `path` is shipped with pie by, where it is one of
/// those (`share/pie/models/<name>`) and no overlaid file is served in its
/// place.
#[must_use]
pub(crate) fn shipped_as(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    let at = shipped().dir.as_ref()?.join(name);
    let one = at.canonicalize().ok()? == path.canonicalize().ok()?;
    let overlaid = (OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref())
    .is_some_and(|over| over.files.iter().any(|(file, _)| file == name));
    (one && !overlaid).then(|| name.to_string())
}

/// The directory currently overlaid onto the shipped catalog, if any.
#[must_use]
pub fn overlay_path() -> Option<PathBuf> {
    OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref()
        .and_then(|o| o.dir.clone())
}

/// Serves the shipped packages with `files` over them, for a host with no
/// models directory on disk (such as a browser tab): each is named by its
/// relative `.poem` path. Refuses a package that does not load.
pub fn overlay(files: impl IntoIterator<Item = (String, String)>) -> Result<(), Refused> {
    let mut files: Vec<(String, String)> = files.into_iter().collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut guard = OVERLAID.write().expect("the catalog overlay lock poisoned");
    if guard.is_some() {
        return Err(Refused("the catalog is already overlaid".to_string()));
    }
    shipped_tree().overlay(files.clone())?;
    *guard = Some(ActiveOverlay { dir: None, files });
    Ok(())
}

/// Serves the shipped packages with every `.poem` file under `dir` overlaid
/// in memory. Refuses if `dir` cannot be read or any overlaid package fails to
/// load. Re-reads `.poem` files so edits on disk take effect across restarts,
/// while skipping Starlark re-evaluation when file contents are unchanged.
/// Never writes to `dir`.
pub fn overlay_dir(dir: &Path) -> Result<(), Refused> {
    let mut files = on_disk(dir).map_err(|why| {
        Refused(format!(
            "cannot read models overlay {}: {why}",
            dir.display()
        ))
    })?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    {
        let guard = OVERLAID.read().expect("the catalog overlay lock poisoned");
        if let Some(active) = guard.as_ref()
            && active.dir.as_deref() == Some(dir)
            && active.files == files
        {
            return Ok(());
        }
    }
    shipped_tree().overlay(files.clone())?;
    let mut guard = OVERLAID.write().expect("the catalog overlay lock poisoned");
    *guard = Some(ActiveOverlay {
        dir: Some(dir.to_path_buf()),
        files,
    });
    Ok(())
}

/// Applies or clears a directory-backed catalog overlay (`[runtime] models_dir`),
/// leaving any explicit file-list [`overlay`] (used by browser pages) intact
/// when `dir` is `None`.
pub fn set_overlay_dir(dir: Option<&Path>) -> Result<(), Refused> {
    match dir {
        Some(path) => overlay_dir(path),
        None => {
            let mut guard = OVERLAID.write().expect("the catalog overlay lock poisoned");
            if guard.as_ref().is_some_and(|o| o.dir.is_some()) {
                *guard = None;
            }
            Ok(())
        }
    }
}

/// The `.poem` files under `dir`, by relative slash-separated path below it.
fn on_disk(dir: &Path) -> std::io::Result<Vec<(String, String)>> {
    fn walk(dir: &Path, below: &str, out: &mut Vec<(String, String)>) -> std::io::Result<()> {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            let Some(file) = path.file_name().and_then(|f| f.to_str()) else {
                continue;
            };
            if path.is_dir() {
                walk(&path, &format!("{below}{file}/"), out)?;
            } else if file.ends_with(".poem") {
                out.push((format!("{below}{file}"), std::fs::read_to_string(&path)?));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(dir, "", &mut out)?;
    Ok(out)
}

/// The deployment `name` names: the program served.
#[must_use]
pub fn deployment(name: &str) -> Option<Deployment> {
    served_program().filter(|d| d.name == name)
}

/// The deployment a program serves, where the boot names one (`[model]
/// arch`): what every lookup of a deployment by its name finds first.
static PROGRAM: RwLock<Option<Deployment>> = RwLock::new(None);

/// The program the entry `spec` names: a path where it holds a `/` or ends
/// `.poem`, opened as it is; else the stem of an entry shipped with pie
/// (`share/pie/models/<stem>.poem`).
/// Under an overlay a stem is the overlaid files' first.
pub fn open_spec(spec: &str) -> Result<poem::star::Program, Refused> {
    // An installed entry may be spelled with its arguments: `qwen35(size=d4b)`.
    if !spec.contains('/')
        && !spec.ends_with(".poem")
        && let Some((stem, args)) = poem_compiler::catalog::spelled_program(spec)
    {
        return open_entry(stem, &args, None);
    }
    open_entry(spec, &poem::Args::new(), None)
}

/// [`open_spec`], its entry's `def model(...)` called with `args`, a
/// release read onto it by the importer at `importer` where one is given
/// (an entry built on a family it loads, read as that family's releases
/// are), else by the one beside its entry.
pub fn open_entry(
    spec: &str,
    args: &poem::Args,
    importer: Option<&Path>,
) -> Result<poem::star::Program, Refused> {
    // An entry is served bare: `{entry}-{deploy}` is the catalog's test
    // spelling of a target, not a name a server serves.
    if !spec.contains('/')
        && !spec.ends_with(".poem")
        && let Some((entry, _)) = spec.split_once('-')
    {
        return Err(Refused(format!(
            "`{spec}` spells a deployment, the catalog's test spelling of a target: serve the \
             bare entry `{entry}` with the checkpoint it serves"
        )));
    }
    if !spec.contains('/') && !spec.ends_with(".poem") {
        return held_entry(spec, args, importer).unwrap_or_else(|| {
            require()?;
            Err(Refused(match shipped().dir.as_deref() {
                Some(dir) => format!(
                    "`{spec}` names no model entry: {} is no entry",
                    dir.join(format!("{spec}.poem")).display()
                ),
                None => format!("`{spec}` names no model entry: none of those given is so named"),
            }))
        });
    }
    let path = PathBuf::from(spec);
    let root = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let entry = path
        .file_name()
        .and_then(|f| f.to_str())
        .ok_or_else(|| Refused(format!("`{spec}` names no file")))?;
    let source = poem::star::Source::dir(root);
    match importer {
        Some(importer) => poem::star::Program::open_with_importer(&source, entry, args, importer),
        None => poem::star::Program::open_with_args(&source, entry, args),
    }
    .map_err(|e| Refused(format!("`{spec}` ({path:?}): {e:#}")))
}

/// The entries this process serves, each by its stem: those shipped with
/// pie, an overlaid file of an entry's name in its place, and the overlay's
/// own beside them.
#[must_use]
pub fn entries() -> Vec<String> {
    let mut stems: Vec<String> = shipped()
        .tree
        .packages
        .iter()
        .filter(|(_, files)| matches!(&files[..], [(_, text)] if poem::star::is_entry(text)))
        .map(|(name, _)| name.clone())
        .collect();
    for (path, text) in overlay_files() {
        if let Some(stem) = path.strip_suffix(".poem")
            && !stem.contains('/')
        {
            stems.retain(|held| held != stem);
            if poem::star::is_entry(&text) {
                stems.push(stem.to_string());
            }
        }
    }
    stems
}

/// The entry that reads the checkpoint at `checkpoint` (a directory or a
/// GGUF, `source` opened and `metadata` described), serving it as stored, of
/// those shipped or overlaid: told by its tensors' names and shapes, and, among
/// entries those do not tell apart, by whether each one's statement of its
/// tokenizer reads the release's. An entry that does not open (a file being
/// edited) is passed over with a warning, and named where none is found.
pub fn identify_entry(
    checkpoint: &Path,
    source: &ztensor::Source,
    metadata: &checkpoint::file::Metadata,
) -> Result<Deployment, Unidentified> {
    let mut shelf = Shelf::over(held_source()).with_importers(importers());
    let stems = entries();
    let mut shut: Vec<(String, String)> = Vec::new();
    let programs = stems.iter().filter_map(|stem| {
        let opened = shelf.open(&format!("{stem}.poem"));
        match opened {
            Ok(program) => Some((stem.as_str(), program)),
            Err(why) => {
                tracing::warn!("the model entry `{stem}` does not open, passed over: {why:#}");
                shut.push((stem.clone(), format!("{why:#}")));
                None
            }
        }
    });
    let held = |file: &str| checkpoint.join(file).is_file();
    let ruled_out = |program: &_| crate::tokenizers::refuses(program, checkpoint);
    let found =
        poem_compiler::identify::identify_entry(programs, source, metadata, held, ruled_out)
            .map_err(|why| unread(why, &shut))?;
    for (part, whole) in &found.within {
        tracing::debug!(
            "`{part}` reads {checkpoint:?} too, and only a piece of what `{whole}` reads: left out"
        );
    }
    Ok(found.served)
}

pub use poem_compiler::identify::{files_tell, head_left, told_from_by_template, whole};

/// The arguments `program`, its size or a form of it untold by its own, reads
/// the checkpoint at `checkpoint` under, by an import that `recodes` or not
/// ([`poem_compiler::identify::args_told`]).
///
/// # Errors
///
/// Several of its sizes read it, and nothing it states tells which it is.
pub fn args_told(
    program: &poem::star::Program,
    checkpoint: &Path,
    source: &ztensor::Source,
    metadata: &checkpoint::file::Metadata,
    recodes: bool,
) -> Result<Option<poem::Args>, Unidentified> {
    let entry = program.entry();
    let entry = entry.strip_suffix(".poem").unwrap_or(entry);
    let held = |file: &str| checkpoint.join(file).is_file();
    let ruled_out = |program: &_| crate::tokenizers::refuses(program, checkpoint);
    poem_compiler::identify::args_told(entry, program, source, metadata, recodes, held, ruled_out)
}

/// `why` no entry was found, with those of `shut` that did not open: the one
/// that reads the checkpoint may be among them.
fn unread(why: Unidentified, shut: &[(String, String)]) -> Unidentified {
    let (Unidentified::None { closest }, Some((entry, fault))) = (&why, shut.first()) else {
        return why;
    };
    let more = match shut.len() {
        1 => String::new(),
        n => format!(" (and {} more do not)", n - 1),
    };
    let miss = format!("`{entry}` was passed over, as it does not open{more}: {fault}");
    Unidentified::None {
        closest: Some(match closest {
            Some((near, lacks)) => (near.clone(), format!("{lacks}; {miss}")),
            None => (entry.clone(), miss),
        }),
    }
}

fn is_overlaid() -> bool {
    !overlay_files().is_empty()
}

fn overlay_files() -> Vec<(String, String)> {
    OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref()
        .map(|o| o.files.clone())
        .unwrap_or_default()
}

/// The entries and libraries shipped, the overlay's files over them, as one
/// directory: an entry may load another (a chat tune, its base's dimensions).
fn held_source() -> Source {
    let overlay = overlay_files();
    let shipped = shipped();
    if let Some(dir) = shipped.dir.as_deref().filter(|_| overlay.is_empty()) {
        return Source::dir(dir);
    }
    let mut files: BTreeMap<String, String> = shipped
        .tree
        .packages
        .iter()
        .filter(|(_, files)| files.len() == 1)
        .flat_map(|(_, files)| files)
        .chain(&shipped.tree.library)
        .map(|(f, s)| {
            let path = f.strip_prefix("//").unwrap_or(f);
            (path.to_string(), s.clone())
        })
        .collect();
    files.extend(overlay);
    Source::files(files).expect("the files of one directory are named apart")
}

/// The entry `stem` the overlay holds or pie ships (`models/<stem>.poem`),
/// opened over the libraries of both, read by the importer at `importer`
/// where one is given; none where neither holds a file so named.
fn held_entry(
    stem: &str,
    args: &poem::Args,
    importer: Option<&Path>,
) -> Option<Result<poem::star::Program, Refused>> {
    let file = format!("{stem}.poem");
    let shipped = shipped();
    let ships =
        shipped.tree.packages.iter().any(|(name, files)| {
            name == stem && matches!(&files[..], [(only, _)] if *only == file)
        });
    if !ships && !overlay_files().iter().any(|(path, _)| *path == file) {
        return None;
    }
    let source = held_source();
    Some(
        match importer {
            Some(importer) => {
                poem::star::Program::open_with_importer(&source, &file, args, importer)
            }
            None => poem::star::Program::open_with_importers(&source, &file, args, &importers()),
        }
        .map_err(|e| Refused(format!("`{stem}`: {e:#}"))),
    )
}

/// The directories of importers the held entries are read by, each the
/// `importers/` beside a models directory: the overlay's, then the shipped
/// one's. An entry is read by the first holding its importer.
fn importers() -> Vec<PathBuf> {
    let overlay = OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref()
        .and_then(|o| o.dir.clone());
    overlay
        .into_iter()
        .chain(shipped().dir.clone())
        .filter_map(|models| Some(models.parent()?.join("importers")))
        .filter(|dir| dir.is_dir())
        .collect()
}

/// Serves the architecture `arch` names under its arguments over the
/// checkpoint at `checkpoint`, its kv at `args.kv_dtype`, else the model's
/// own: the deployment every lookup by its name finds from now on. A `.zt`
/// is a container of tensors the program binds by name, each laid out for
/// `platform` at load: arguments that read fewer of them (fewer layers)
/// serve, and a tensor the program reads and the file lacks is refused by
/// name; a weight stored at a format in `unread`, which the serving engine
/// has no kernel for as stored, is held widened, and a program that computes
/// in f16 where no argument says so computes in bf16 on a platform with no f16
/// kernels, or where its f16 products read codes, which a line says. A
/// release is read through the program's own import.
pub fn serve_program(
    arch: &crate::arch::Arch,
    checkpoint: &Path,
    platform: Option<poem::Platform>,
    unread: &[poem::Unread],
) -> Result<Deployment, Refused> {
    let kv = arch.kv()?;
    let mut program = arch.open()?;
    if let Some(platform) = platform
        && checkpoint::file::serve::is_artifact(checkpoint)
    {
        program = without_f16(program, arch, platform)?;
    }
    // Named by its entry and its arguments, as an import spells it.
    let stem = Path::new(program.entry())
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let name = poem_compiler::catalog::program_spelling(stem, program.args());
    // A release is read as its import reads it: the files it names alone.
    let src = checkpoint::file::snapshot::open_read(checkpoint, program.files_read_at(checkpoint))
        .map_err(|e| Refused(format!("open the checkpoint {checkpoint:?}: {e}")))?;
    let deployment = if checkpoint::file::serve::is_artifact(checkpoint) {
        let formats = checkpoint::file::formats::artifact_formats(&src)
            .map_err(|why| Refused(format!("{checkpoint:?}: {why}")))?;
        let platform = platform.ok_or_else(|| {
            Refused(format!(
                "{checkpoint:?} is laid out at load for the platform it is served on, and \
                 the boot names none"
            ))
        })?;
        let halves = poem_compiler::catalog::f16_by_default(&program);
        let served = Deployment::of_canonical(
            program, &name, &src, &formats, None, kv, 1, 1, platform, unread,
        )?;
        let args = served.served.program.args();
        let halves: Vec<String> = (halves.iter())
            .filter(|arg| args.get(arg).is_some())
            .map(|arg| format!("{arg}=bf16"))
            .collect();
        if !halves.is_empty() {
            tracing::warn!(
                "{}: its weights are stored in codes, which no engine reads in f16: `{name}` \
                 computes in bf16, as `{}` states",
                checkpoint.display(),
                halves.join(" ")
            );
        }
        for widened in served.widened(&src, &formats) {
            tracing::warn!("{}: {widened}", checkpoint.display());
        }
        if let Some(apart) = served.held_apart(&src) {
            tracing::warn!("{}: {apart}", checkpoint.display());
        }
        served
    } else {
        Deployment::of_program(program, &name, &src, None, kv, 1, 1)?
    };
    let held = &deployment.served;
    let plain = (held.program).computes_plain(&src, &held.knobs.precisions);
    for line in held.program.warns().into_iter().chain(plain) {
        tracing::warn!("{line}");
    }
    serve(deployment.clone());
    Ok(deployment)
}

/// `program`, `arch` opened, as `platform` computes it: in bf16 where it
/// computes in f16 unstated and the platform has no f16 kernels.
fn without_f16(
    program: poem::star::Program,
    arch: &crate::arch::Arch,
    platform: poem::Platform,
) -> Result<poem::star::Program, Refused> {
    let unstated = poem_compiler::catalog::f16_unstated(&program, platform);
    if unstated.is_empty() {
        return Ok(program);
    }
    let mut arch = arch.clone();
    for name in &unstated {
        arch.args.set(name, poem::Arg::Str("bf16".into()));
    }
    let stated: Vec<String> = unstated.iter().map(|name| format!("{name}=bf16")).collect();
    tracing::warn!(
        "`{}` computes in f16 as released, and {platform:?} has no f16 kernels: it computes in \
         bf16 here, as `{}` states",
        program.entry(),
        stated.join(" ")
    );
    arch.open()
}

/// Serves `deployment`, a program's, in place of the one served: what a
/// load composes of it under the config.
pub fn serve(deployment: Deployment) {
    *PROGRAM
        .write()
        .expect("the served program's lock is poisoned") = Some(deployment);
}

/// The deployment a program serves, where one is served.
#[must_use]
pub fn served_program() -> Option<Deployment> {
    PROGRAM
        .read()
        .expect("the served program's lock is poisoned")
        .clone()
}

/// Serves no program: lookups find the catalog's deployments alone.
pub fn clear_program() {
    *PROGRAM
        .write()
        .expect("the served program's lock is poisoned") = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Held by each test reading the process's catalog: one overlaying it
    /// ([`set_overlay_dir`]) would otherwise show the others its entries.
    fn catalog() -> std::sync::MutexGuard<'static, ()> {
        static CATALOG: std::sync::Mutex<()> = std::sync::Mutex::new(());
        CATALOG.lock().expect("the catalog lock is poisoned")
    }

    #[test]
    fn every_shipped_entry_opens_by_its_name() {
        let _catalog = catalog();
        let entries = entries();
        assert!(entries.iter().any(|stem| stem == "qwen35"));
        let shut: Vec<String> = entries
            .iter()
            .filter_map(|stem| open_spec(stem).err().map(|why| why.0))
            .collect();
        assert!(shut.is_empty(), "{}", shut.join("\n"));
        // As a browser's page gives them: one set of files, no directory.
        let mut files: Vec<(String, String)> = Vec::new();
        let tree = shipped_tree();
        for (file, text) in tree
            .packages
            .iter()
            .flat_map(|(_, f)| f)
            .chain(&tree.library)
        {
            let path = file.strip_prefix("//").unwrap_or(file);
            files.push((path.to_string(), text.clone()));
        }
        let mut shelf = Shelf::over(Source::files(files).unwrap());
        for stem in &entries {
            if let Err(why) = shelf.open(&format!("{stem}.poem")) {
                panic!("{stem}: {why:#}");
            }
        }
    }

    #[test]
    fn an_overlaid_entry_and_library_are_what_a_stem_opens() {
        let _catalog = catalog();
        let dir = std::env::temp_dir().join(format!("pie-overlaid-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("lib")).unwrap();
        std::fs::write(
            dir.join("mine.poem"),
            "load(\"./lib/mine.poem\", \"graph\")\ndef model():\n    return program(struct(), graph)\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("lib/mine.poem"),
            "def graph(s, inputs):\n    return None\n",
        )
        .unwrap();
        set_overlay_dir(Some(&dir)).unwrap();
        let mine = open_spec("mine").map(|p| p.entry().to_string());
        let embeds = open_spec("qwen35(size=d0p8b)").map(|p| p.identity());
        set_overlay_dir(None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(mine.unwrap(), "mine.poem");
        assert_eq!(embeds.unwrap(), "qwen35.poem size=d0p8b");
        assert!(open_spec("mine").is_err());
    }

    #[test]
    fn an_overlay_refuses_what_a_models_directory_cannot_hold() {
        let _catalog = catalog();
        for path in ["notes.txt", ".poem", "a/b/c.poem"] {
            let refused = shipped_tree().overlay([(path.to_string(), String::new())]);
            assert!(refused.is_err(), "{path}");
        }
    }
}
