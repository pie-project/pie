//! The model catalog this build serves: in-memory built-in packages by default,
//! with optional explicit overlay files ([`overlay`]) or an explicit overlay
//! directory ([`overlay_dir`], `[runtime] models_dir`). Zero disk seeding.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use poem::star::{Package, Shelf, Source};
pub use poem_compiler::catalog::{Catalog, Deployment, Refused, Tree, requantizes};
pub use poem_compiler::identify::Unidentified;

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/packages.rs"));
}

struct ActiveOverlay {
    dir: Option<PathBuf>,
    files: Vec<(String, String)>,
    catalog: Arc<Catalog>,
}

static OVERLAID: RwLock<Option<ActiveOverlay>> = RwLock::new(None);

/// Every embedded package, loaded once the first time something asks for the
/// whole un-overlaid catalog: a boot asks only for the package it serves
/// ([`package`]).
static CATALOG: OnceLock<Arc<Catalog>> = OnceLock::new();

/// The packages [`package`] loaded on their own from [`embedded_tree`], before
/// the whole catalog was: each by name, `None` for one that does not load.
static SERVED: LazyLock<Mutex<BTreeMap<String, Option<Arc<Package>>>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

#[must_use]
pub fn embedded_tree() -> Tree {
    Tree {
        packages: embedded::PACKAGES
            .iter()
            .map(|(name, files)| {
                (
                    (*name).to_string(),
                    files
                        .iter()
                        .map(|(f, s)| ((*f).to_string(), (*s).to_string()))
                        .collect(),
                )
            })
            .collect(),
        library: embedded::LIBRARY
            .iter()
            .map(|(f, s)| ((*f).to_string(), (*s).to_string()))
            .collect(),
    }
}

/// The embedded packages alone.
#[must_use]
pub fn embedded() -> Catalog {
    Catalog::from_tree(&embedded_tree())
        .unwrap_or_else(|why| panic!("this build's packages do not load: {why}"))
}

fn active_overlay() -> Option<Arc<Catalog>> {
    OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref()
        .map(|o| Arc::clone(&o.catalog))
}

/// The directory currently overlaid onto the embedded catalog, if any.
#[must_use]
pub fn overlay_path() -> Option<PathBuf> {
    OVERLAID
        .read()
        .expect("the catalog overlay lock poisoned")
        .as_ref()
        .and_then(|o| o.dir.clone())
}

/// Serves the embedded packages with `files` over them, for a host with no
/// models directory on disk (such as a browser tab): each is named by its
/// relative `.poem` path. Refuses a package that does not load.
pub fn overlay(files: impl IntoIterator<Item = (String, String)>) -> Result<(), Refused> {
    let mut files: Vec<(String, String)> = files.into_iter().collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut guard = OVERLAID.write().expect("the catalog overlay lock poisoned");
    if guard.is_some() {
        return Err(Refused("the catalog is already overlaid".to_string()));
    }
    let catalog = Arc::new(overlaid(files.clone())?);
    *guard = Some(ActiveOverlay {
        dir: None,
        files,
        catalog,
    });
    Ok(())
}

/// Serves the embedded packages with every `.poem` file under `dir` overlaid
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
    let catalog = Arc::new(overlaid(files.clone())?);
    let mut guard = OVERLAID.write().expect("the catalog overlay lock poisoned");
    *guard = Some(ActiveOverlay {
        dir: Some(dir.to_path_buf()),
        files,
        catalog,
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

fn overlaid(files: impl IntoIterator<Item = (String, String)>) -> Result<Catalog, Refused> {
    let catalog = Catalog::from_tree(&embedded_tree().overlay(files)?)?;
    match template_faults(&catalog).into_iter().next() {
        Some(why) => Err(why),
        None => Ok(catalog),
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

/// The package `name`, as the catalog serves it: from the active overlay or
/// whole catalog once loaded, else that package alone from [`embedded_tree`]
/// with the `//lib/` files it loads, so a boot does not load every package to
/// serve one.
pub fn package(name: &str) -> Option<Arc<Package>> {
    if let Some(catalog) = active_overlay().or_else(|| CATALOG.get().cloned()) {
        return catalog.package(name).cloned();
    }
    let mut served = SERVED.lock().expect("the served catalog lock poisoned");
    if let Some(found) = served.get(name) {
        return found.clone();
    }
    let found = alone(name);
    served.insert(name.to_string(), found.clone());
    found
}

fn alone(name: &str) -> Option<Arc<Package>> {
    let package = match Catalog::one_of_tree(&embedded_tree(), name)? {
        Ok(package) => package,
        Err(why) => panic!("this build's packages do not load: {why}"),
    };
    Some(Arc::new(package))
}

/// Each model whose template names a format or a setting the runtime does
/// not ship. The catalog still lists it; registering it refuses.
pub fn template_faults(catalog: &Catalog) -> Vec<Refused> {
    catalog
        .models()
        .filter_map(|(package, model)| {
            crate::model::template_of(model)?.check().err().map(|why| {
                Refused(format!(
                    "`{}` in the package `{}`: {why}",
                    model.id,
                    package.name()
                ))
            })
        })
        .collect()
}

pub fn catalog() -> Arc<Catalog> {
    active_overlay().unwrap_or_else(|| Arc::clone(CATALOG.get_or_init(|| Arc::new(embedded()))))
}

#[must_use]
pub fn deployment(name: &str) -> Option<Deployment> {
    if let Some(served) = served_program().filter(|d| d.name == name) {
        return Some(served);
    }
    catalog().deployment(name).cloned()
}

pub fn deployments() -> Vec<Deployment> {
    catalog().deployments().cloned().collect()
}

/// The deployment a program serves, where the boot names one (`[model]
/// spec`): what every lookup of a deployment by its name finds first.
static PROGRAM: RwLock<Option<Deployment>> = RwLock::new(None);

/// The program `spec` names, as `[model] spec` (or the CLI's `<spec>`)
/// states it: a path where it holds a `/` or ends `.poem`, opened as it is;
/// else an entry's stem, `<exe>/../share/pie/models/<stem>.poem`, or, in a
/// workspace build, `<exe>/../../models/<stem>.poem`, or the one this build
/// embeds. Under an overlay a stem is the overlaid files' first.
pub fn open_spec(spec: &str) -> Result<poem::star::Program, Refused> {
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
    let path = if spec.contains('/') || spec.ends_with(".poem") {
        PathBuf::from(spec)
    } else {
        if is_overlaid()
            && let Some(opened) = embedded_entry(spec)
        {
            return opened;
        }
        let candidates = beside_this(spec);
        match candidates.iter().find(|p| p.is_file()) {
            Some(path) => path.clone(),
            // A host with no models beside it (a browser's) opens the
            // entry this build embeds.
            None => {
                return embedded_entry(spec).unwrap_or_else(|| {
                    Err(Refused(format!(
                        "`{spec}` names no model entry: none of {candidates:?} is a file, and \
                         this build embeds none so named"
                    )))
                });
            }
        }
    };
    let root = path.parent().unwrap_or(Path::new("."));
    let entry = path
        .file_name()
        .and_then(|f| f.to_str())
        .ok_or_else(|| Refused(format!("`{spec}` names no file")))?;
    poem::star::Program::open(&poem::star::Source::dir(root), entry)
        .map_err(|e| Refused(format!("`{spec}` ({path:?}): {e:#}")))
}

/// Where the entry `stem` is looked for beside this executable: nowhere on a
/// host that cannot say where it is (a browser's).
fn beside_this(stem: &str) -> Vec<PathBuf> {
    let Ok(exe) = std::env::current_exe() else {
        return Vec::new();
    };
    let dir = exe.parent().unwrap_or(Path::new("."));
    let file = format!("{stem}.poem");
    vec![
        dir.join("../share/pie/models").join(&file),
        dir.join("../../models").join(&file),
    ]
}

/// The entries this build embeds, each by its stem.
pub fn entries() -> &'static [&'static str] {
    static ENTRIES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
        embedded::PACKAGES
            .iter()
            .filter(|(_, files)| matches!(files, [(_, text)] if poem::star::is_entry(text)))
            .map(|(name, _)| *name)
            .collect()
    });
    &ENTRIES
}

/// The embedded entry that replaced the older package's deployment `older`
/// (`qwen35-d0.8b-u4g64-kv-bf16`), where its size is one: an entry spells an
/// older model id with `_` for `-` and `p` for `.`.
pub fn entry_replacing(older: &str) -> Option<&'static str> {
    let spelled = older.replace('-', "_").replace('.', "p");
    entries()
        .iter()
        .copied()
        .filter(|stem| {
            spelled
                .strip_prefix(stem)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
        })
        .max_by_key(|stem| stem.len())
}

/// The entry that reads the checkpoint at `checkpoint` (a directory or a
/// GGUF, `source` opened and `metadata` described), serving it as stored, of
/// those this build embeds: told by its tensors' names and shapes, and, among
/// entries those do not tell apart, by whether each one's statement of its
/// tokenizer reads the release's. An entry that does not open (a file being
/// edited) is passed over with a warning, and named where none is found.
pub fn identify_entry(
    checkpoint: &Path,
    source: &ztensor::Source,
    metadata: &checkpoint::file::Metadata,
    platform: poem::Platform,
) -> Result<Deployment, Unidentified> {
    // Each entry as `open_spec` opens it: the file beside this executable,
    // else the one embedded.
    let mut shelves: BTreeMap<Option<PathBuf>, Shelf> = BTreeMap::new();
    let overlaid = is_overlaid();
    let mut stems: Vec<String> = entries().iter().map(|stem| stem.to_string()).collect();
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
    let mut shut: Vec<(String, String)> = Vec::new();
    let programs = stems.iter().filter_map(|stem| {
        let beside = (!overlaid)
            .then(|| beside_this(stem))
            .and_then(|paths| paths.into_iter().find(|path| path.is_file()))
            .and_then(|path| path.parent().map(Path::to_path_buf));
        let opened = shelves
            .entry(beside.clone())
            .or_insert_with(|| {
                Shelf::over(match &beside {
                    Some(dir) => Source::dir(dir),
                    None => embedded_source(),
                })
            })
            .open(&format!("{stem}.poem"));
        match opened {
            Ok(program) => Some((stem.as_str(), program)),
            Err(why) => {
                tracing::warn!("the model entry `{stem}` does not open, passed over: {why:#}");
                shut.push((stem.clone(), format!("{why:#}")));
                None
            }
        }
    });
    let found = poem_compiler::identify::identify_entry(
        programs,
        source,
        metadata,
        |program| crate::model::tokenizers::refuses(program, checkpoint),
        platform,
    )
    .map_err(|why| unread(why, &shut))?;
    for (part, whole) in &found.within {
        tracing::debug!(
            "`{part}` reads {checkpoint:?} too, and only a piece of what `{whole}` reads: left out"
        );
    }
    Ok(found.served)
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

/// The entries and libraries this build embeds, the overlay's files over
/// them, as one directory: an entry may load another (a chat tune, its base's
/// dimensions).
fn embedded_source() -> Source {
    let mut files: BTreeMap<String, String> = embedded::PACKAGES
        .iter()
        .filter(|(_, files)| files.len() == 1)
        .flat_map(|(_, files)| files.iter())
        .chain(embedded::LIBRARY)
        .map(|(f, s)| {
            let path = f.strip_prefix("//").unwrap_or(f);
            (path.to_string(), (*s).to_string())
        })
        .collect();
    files.extend(overlay_files());
    Source::files(files).expect("the files a build embeds are named apart")
}

/// The entry `stem` the overlay holds or this build embeds
/// (`models/<stem>.poem`), opened over the libraries of both; none where
/// neither holds an entry so named.
fn embedded_entry(stem: &str) -> Option<Result<poem::star::Program, Refused>> {
    let file = format!("{stem}.poem");
    let overlaid = overlay_files().iter().any(|(path, _)| *path == file);
    let embeds = |(name, files): &(&str, &[(&str, &str)])| {
        *name == stem && files.len() == 1 && files[0].0 == file
    };
    if !overlaid && !embedded::PACKAGES.iter().any(embeds) {
        return None;
    }
    let opened = poem::star::Program::open(&embedded_source(), &file)
        .map_err(|e| Refused(format!("`{stem}` (embedded): {e:#}")));
    Some(opened)
}

/// Serves the program `spec` names over the checkpoint at `checkpoint`
/// (a directory, a GGUF, or an artifact a program's target was imported
/// to), as the checkpoint stores it, its kv at `kv`, else the model's own:
/// the deployment every lookup by its name finds from now on. An artifact
/// is lowered for `platform`, else the backend its stamp names; one a
/// package's deployment was imported to serves by its stamp, not so, and
/// one stating another program's entry is refused by name.
pub fn serve_program(
    spec: &str,
    checkpoint: &Path,
    kv: Option<poem::Dtype>,
    platform: Option<poem::Platform>,
) -> Result<Deployment, Refused> {
    let stamp = checkpoint::file::serve::stamp_of(checkpoint).ok().flatten();
    if let Some(stamp) = &stamp
        && !stamp.package.ends_with(".poem")
    {
        return Err(Refused(format!(
            "`{spec}` serves a checkpoint (a directory, a GGUF, or an artifact a program's \
             target was imported to); {checkpoint:?} is a package's artifact, which serves by \
             its stamp: state no spec to serve it"
        )));
    }
    let program = open_spec(spec)?;
    if let Some(stamp) = &stamp
        && stamp.package != program.entry()
    {
        return Err(Refused(format!(
            "`{spec}` is the entry `{}`, and {checkpoint:?} was imported from the entry `{}`",
            program.entry(),
            stamp.package
        )));
    }
    let src = checkpoint::file::snapshot::open(checkpoint)
        .map_err(|e| Refused(format!("open the checkpoint {checkpoint:?}: {e}")))?;
    let name = Path::new(program.entry())
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(spec)
        .to_string();
    let formats = poem_compiler::catalog::artifact_formats(&src)
        .map_err(|why| Refused(format!("{checkpoint:?}: {why}")))?;
    let deployment = match formats {
        Some(formats) => {
            let platform = platform
                .or_else(|| {
                    let backend = stamp.as_ref()?.backend.as_str();
                    [
                        poem::Platform::Cuda,
                        poem::Platform::Metal,
                        poem::Platform::Wgpu,
                        poem::Platform::Vulkan,
                        poem::Platform::Xla,
                        poem::Platform::Cerebras,
                    ]
                    .into_iter()
                    .find(|p| p.backend() == backend)
                })
                .ok_or_else(|| {
                    Refused(format!(
                        "{checkpoint:?} is an artifact, its planes lowered for one platform, \
                         and neither the boot nor its stamp names which"
                    ))
                })?;
            Deployment::of_artifact(program, &name, &src, &formats, None, kv, 1, 1, platform)?
        }
        None => Deployment::of_program(program, &name, &src, None, kv, 1, 1)?,
    };
    serve(deployment.clone());
    Ok(deployment)
}

/// Serves `deployment`, a program's, in place of the one served: what a
/// load composes of it under the config.
pub fn serve(deployment: Deployment) {
    debug_assert!(deployment.program().is_some());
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

    #[test]
    fn the_embedded_catalog_loads_its_program_entries_left_out() {
        // `build.rs` embeds every top-level `.poem` of `models/`, a program's
        // entry (`qwen35_tiny.poem`) among them: the catalog leaves it out.
        let tree = embedded_tree();
        assert!(tree.packages.iter().any(|(n, _)| n == "qwen35_tiny"));
        let catalog = embedded();
        assert!(catalog.package("qwen4").is_some());
        assert!(catalog.package("qwen35_tiny").is_none());
    }

    #[test]
    fn every_embedded_entry_opens_by_its_name() {
        // As a server with no models beside it opens one: each alone, over
        // what this build embeds.
        assert!(
            beside_this("qwen35_tiny").iter().all(|path| !path.exists()),
            "models lie beside this test"
        );
        let shut: Vec<String> = entries()
            .iter()
            .filter_map(|stem| open_spec(stem).err().map(|why| why.0))
            .collect();
        assert!(shut.is_empty(), "{}", shut.join("\n"));
        // An older package is no entry.
        let package = embedded::PACKAGES
            .iter()
            .find(|(_, files)| files.len() > 1)
            .map(|(name, _)| *name);
        if let Some(name) = package {
            assert!(embedded_entry(name).is_none(), "{name}");
        }
    }

    #[test]
    fn an_entry_that_does_not_open_is_named_where_none_is_found() {
        let none = |closest| Unidentified::None { closest };
        let shut = [("broken".to_string(), "line 3: no".to_string())];
        assert_eq!(unread(none(None), &[]).to_string(), none(None).to_string());
        let why = unread(none(None), &shut).to_string();
        assert!(
            why.contains("`broken`") && why.contains("line 3: no"),
            "{why}"
        );
        let near = Some(("near".to_string(), "no `w`".to_string()));
        let why = unread(none(near), &shut).to_string();
        assert!(why.contains("`near`") && why.contains("`broken`"), "{why}");
    }

    #[test]
    fn an_overlaid_entry_and_library_are_what_a_stem_opens() {
        let dir = std::env::temp_dir().join(format!("pie-overlaid-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("lib")).unwrap();
        std::fs::write(
            dir.join("mine.poem"),
            "load(\"./lib/mine.poem\", \"graph\")\nMODEL = model(struct(), graph)\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("lib/mine.poem"),
            "def graph(s, inputs):\n    return None\n",
        )
        .unwrap();
        set_overlay_dir(Some(&dir)).unwrap();
        let mine = open_spec("mine").map(|p| p.entry().to_string());
        let embeds = open_spec("qwen35_tiny").map(|p| p.entry().to_string());
        set_overlay_dir(None).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(mine.unwrap(), "mine.poem");
        assert_eq!(embeds.unwrap(), "qwen35_tiny.poem");
        assert!(open_spec("mine").is_err());
    }

    #[test]
    fn an_older_deployment_is_replaced_by_the_entry_of_its_size() {
        for (older, entry) in [
            ("qwen35-d0.8b-vision-mtp-bf16-kv-bf16", Some("qwen35_d0p8b")),
            ("qwen36-35b-a3b-u4g64-kv-bf16", Some("qwen36_35b_a3b")),
            (
                "qwen36-35b-a3b-mini-u4g64-kv-bf16",
                Some("qwen36_35b_a3b_mini"),
            ),
            (
                "qwen36-35b-a3b-mini64-u4g64-kv-bf16",
                Some("qwen36_35b_a3b_mini64"),
            ),
            (
                "qwen3-next-80b-a3b-bf16-kv-bf16-tp2",
                Some("qwen3_next_80b_a3b"),
            ),
            ("bge-small-en-v1.5-u8g64-kv-bf16", Some("bge_small_en_v1p5")),
            ("modernbert-base-mlm-bf16-kv-bf16", Some("modernbert_base")),
            (
                "snowflake-arctic-embed-l-v2.0-bf16-kv-bf16",
                Some("snowflake_arctic_embed_l_v2p0"),
            ),
            ("qwen35-d7b-bf16-kv-bf16", None),
            ("", None),
        ] {
            assert_eq!(entry_replacing(older), entry, "{older}");
        }
    }

    #[test]
    fn an_overlay_of_a_program_entry_replaces_the_package_it_names() {
        let entry = "MODEL = model(struct(), lambda s, inputs: None)\n";
        let catalog = overlaid([("glm5.poem".to_string(), entry.to_string())]).unwrap();
        assert!(catalog.package("glm5").is_none());
        assert!(catalog.package("qwen4").is_some());
    }

    #[test]
    fn an_overlay_replaces_and_adds_packages() {
        let embedded = embedded_tree();
        let tree = embedded
            .clone()
            .overlay([
                ("qwen4.poem".to_string(), "# edited\n".to_string()),
                ("yours/model.poem".to_string(), "# mine\n".to_string()),
                ("lib/mine.poem".to_string(), "# shared\n".to_string()),
            ])
            .unwrap();
        let files = |name: &str| &tree.packages.iter().find(|(n, _)| n == name).unwrap().1;
        assert_eq!(files("qwen4")[0].1, "# edited\n");
        assert_eq!(files("yours")[0].0, "model.poem");
        assert!(tree.library.iter().any(|(f, _)| f == "//lib/mine.poem"));
        assert_eq!(tree.packages.len(), embedded.packages.len() + 1);
        assert!(tree.packages.is_sorted());
    }

    #[test]
    fn an_overlay_of_a_good_package_serves() {
        let embedded = embedded_tree();
        let (_, files) = embedded
            .packages
            .iter()
            .find(|(n, _)| n == "qwen4")
            .unwrap();
        let edited = format!("# edited\n{}", files[0].1);
        let catalog = overlaid([("qwen4.poem".to_string(), edited)]).unwrap();
        assert!(catalog.package("qwen4").is_some());
    }

    #[test]
    fn an_overlay_refuses_what_a_models_directory_cannot_hold() {
        for path in ["notes.txt", ".poem", "a/b/c.poem"] {
            let refused = embedded_tree().overlay([(path.to_string(), String::new())]);
            assert!(refused.is_err(), "{path}");
        }
    }

    #[test]
    fn an_overlay_refuses_a_package_that_does_not_load() {
        let broken = overlaid([("qwen4.poem".to_string(), "def (\n".to_string())]);
        assert!(broken.err().unwrap().0.contains("qwen4"));
    }

    #[test]
    fn on_disk_reads_overlay_files_without_writing() {
        let tmp = tempfile::tempdir().unwrap();
        let embedded = embedded_tree();
        let (_, files) = embedded
            .packages
            .iter()
            .find(|(n, _)| n == "qwen4")
            .unwrap();
        std::fs::write(
            tmp.path().join("qwen4.poem"),
            format!("# custom\n{}", files[0].1),
        )
        .unwrap();
        let loaded = overlaid(on_disk(tmp.path()).unwrap()).unwrap();
        assert!(loaded.package("qwen4").is_some());
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);
    }
}
