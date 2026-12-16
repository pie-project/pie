//! A model package: its files, each evaluated with the DSL's globals and
//! frozen, so a deployment's layout, forward and formats are functions a
//! trace or an import calls. A file's name says nothing of what it holds: the
//! package's entries (`MODELS`, `layout`, `forward`, `formats`, …)
//! are found in whichever one file defines each, so a package may be one file
//! or several. What a stage's builtins read (the trace being recorded, the
//! checkpoint being read) is there only while the runtime calls that stage's
//! entry, and a builtin called outside it says so.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use starlark::environment::{FrozenModule, Globals, GlobalsBuilder, LibraryExtension, Module};
use starlark::eval::{Evaluator, ReturnFileLoader};
use starlark::syntax::{AstModule, Dialect};
use starlark::values::{FrozenHeapName, OwnedFrozenValue};

use crate::star::manifest::Manifest;
use crate::star::module::{Stage, StageGuard};
use crate::star::source::{Source, normalize};

/// The globals every file of a package is evaluated with: Starlark's own
/// library, and every stage's builtins.
pub(crate) fn globals() -> &'static Globals {
    static ALL: LazyLock<Globals> = LazyLock::new(|| {
        base()
            .with(crate::star::manifest::manifest)
            .with(crate::star::layout::layout)
            .with(crate::star::module::globals)
            .with(crate::star::state::globals)
            .with(crate::star::generative::generative)
            .with(crate::star::forward::forward)
            .with(crate::star::forward::ops)
            .with(crate::star::formats::formats)
            .with(crate::star::program::globals)
            .with(crate::star::program::aliases)
            .with(crate::star::media::globals)
            .with(crate::star::tokenizers::globals)
            .build()
    });
    &ALL
}

/// What every stage may use: Starlark's own library with structs, the
/// dtypes and float rounding.
pub(crate) fn base() -> GlobalsBuilder {
    GlobalsBuilder::extended_by(&[
        LibraryExtension::StructType,
        LibraryExtension::Map,
        LibraryExtension::Filter,
        LibraryExtension::Print,
    ])
    .with(crate::star::layout::numbers)
    .with(crate::star::layout::dtypes)
}

/// A model package, its files frozen.
pub struct Package {
    name: String,
    /// Each file by the name it was given (`//lib/…` as it was spelled), for
    /// the digest and [`Package::files`].
    sources: BTreeMap<String, String>,
    /// Each file by its path under the package's root (`lib/…`), which a
    /// `load` names.
    modules: BTreeMap<String, FrozenModule>,
    /// What each file binds by `load`, which is another file's, not its own.
    loaded: BTreeMap<String, BTreeSet<String>>,
    manifest: Manifest,
}

impl Package {
    /// The package `name` of `files` (file name, source). A name is a path
    /// under the package's root, `//lib/x` and `//pie/codec.poem` spelling
    /// `lib/x` and `lib/codec.poem`.
    pub fn new(name: &str, files: &[(&str, &str)]) -> anyhow::Result<Package> {
        // By path, each with the name it is spelled by in the digest: the
        // first given, the codec always by its older one, so a release's
        // digest does not move with the codec's file.
        let mut spelled: BTreeMap<String, (String, String)> = BTreeMap::new();
        for (file, text) in files {
            let key = normalize(None, file)?;
            let spelling = if key == CODEC_PATH {
                CODEC_SPELLING.to_string()
            } else {
                (*file).to_string()
            };
            match spelled.get(&key) {
                Some((_, held)) if held != text => anyhow::bail!(
                    "the package `{name}` holds two texts of `{key}` (one as `{file}`)"
                ),
                Some(_) => {}
                None => {
                    spelled.insert(key, (spelling, (*text).to_string()));
                }
            }
        }
        spelled
            .entry(CODEC_PATH.to_string())
            .or_insert_with(|| (CODEC_SPELLING.to_string(), CODEC.to_string()));
        let source = Source::Files(
            spelled
                .iter()
                .map(|(key, (_, text))| (key.clone(), text.clone()))
                .collect(),
        );
        let mut evaluated = Evaluated::default();
        // The package's own files, and the importer's codecs it is always
        // read with; a library file is frozen only as one of these loads it,
        // so a catalog does not evaluate every `lib/` file once a package.
        for file in spelled
            .keys()
            .filter(|file| !is_library(file) || *file == CODEC_PATH)
        {
            if *file != CODEC_PATH
                && let Some(text) = source_text(&source, file)
                && is_entry(text)
            {
                anyhow::bail!(
                    "`{name}/{file}` binds `MODEL`: it is a program's entry, which \
                     `Program::open` reads, not a package's file"
                );
            }
            evaluated.freeze(name, file, &source, Stage::TopLevel, &mut Vec::new())?;
        }
        let Evaluated {
            modules, loaded, ..
        } = evaluated;
        let manifest = match defining(name, &modules, &loaded, "SPECS")? {
            Some(file) => Manifest::of(name, &modules[file])?,
            None => Manifest::default(),
        };
        // A library file no file of the package loads is not the package's:
        // its digest follows what it reads, not every file `lib/` holds.
        let sources = spelled
            .into_iter()
            .filter(|(file, _)| !is_library(file) || modules.contains_key(file))
            .map(|(_, spelled)| spelled)
            .collect();
        Ok(Package {
            name: name.to_string(),
            sources,
            modules,
            loaded,
            manifest,
        })
    }

    /// The package's own files: not the importer's codecs, which every
    /// package is built with and its digest still follows.
    pub fn files(&self) -> impl Iterator<Item = (&str, &str)> {
        self.sources
            .iter()
            .filter(|(f, s)| !(*f == CODEC_SPELLING && *s == CODEC))
            .map(|(f, s)| (f.as_str(), s.as_str()))
    }

    /// A digest of the name and files (the library files among them those
    /// it loads): what an artifact records of its package.
    #[must_use]
    pub fn digest(&self) -> String {
        let mut hasher = blake3::Hasher::new();
        hasher.update(self.name.as_bytes());
        for (file, source) in &self.sources {
            hasher.update(&[0]);
            hasher.update(file.as_bytes());
            hasher.update(&[0]);
            hasher.update(source.as_bytes());
        }
        hasher.finalize().to_hex().to_string()
    }

    /// What the package states of itself in its `MODELS` (and `PUBLISHED`).
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The package's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The entry `name` (`layout`, `forward`, …): what the one file that
    /// defines it defines, or none if no file does.
    pub(crate) fn entry(&self, name: &str) -> anyhow::Result<Option<OwnedFrozenValue>> {
        Ok(
            match defining(&self.name, &self.modules, &self.loaded, name)? {
                Some(file) => Some(self.modules[file].get(name)?),
                None => None,
            },
        )
    }

    /// The entry `name`, which the package must define.
    pub(crate) fn required(&self, name: &str) -> anyhow::Result<OwnedFrozenValue> {
        self.entry(name)?
            .ok_or_else(|| anyhow::anyhow!("the package `{}` defines no `{name}`", self.name))
    }

    /// A symbol exported by the importer's codecs (`lib/codec.poem`, e.g. `mapped`).
    pub(crate) fn codec_symbol(&self, name: &str) -> anyhow::Result<OwnedFrozenValue> {
        self.modules
            .get(CODEC_PATH)
            .ok_or_else(|| anyhow::anyhow!("codec module `{CODEC_PATH}` missing"))?
            .get(name)
            .map_err(|e| anyhow::anyhow!("codec symbol `{name}` missing: {e}"))
    }
}

fn source_text<'s>(source: &'s Source, key: &str) -> Option<&'s str> {
    match source {
        Source::Files(files) => files.get(key).map(String::as_str),
        Source::Dir(_) => None,
    }
}

/// Files evaluated and frozen, each once, by its path under the root.
#[derive(Default)]
pub(crate) struct Evaluated {
    pub(crate) modules: BTreeMap<String, FrozenModule>,
    /// What each file binds by `load`, which is another file's, not its own.
    pub(crate) loaded: BTreeMap<String, BTreeSet<String>>,
    /// Each file as it was evaluated, in order: once each.
    pub(crate) order: Vec<String>,
    /// The files each file loads, by their paths, in order.
    pub(crate) loads: BTreeMap<String, Vec<String>>,
}

impl Evaluated {
    /// The files `file` was evaluated with, itself last, in the order they
    /// are evaluated in when it is the first: what each loads before it.
    pub(crate) fn order_of(&self, file: &str) -> Vec<String> {
        fn visit(of: &Evaluated, file: &str, order: &mut Vec<String>) {
            if order.iter().any(|f| f == file) {
                return;
            }
            for load in &of.loads[file] {
                visit(of, load, order);
            }
            order.push(file.to_string());
        }
        let mut order = Vec::new();
        visit(self, file, &mut order);
        order
    }

    /// Keeps the libraries' files, and each file one of them loads (a
    /// library may load an entry's file, as a family over another's does),
    /// for the programs evaluated next; drops the rest.
    pub(crate) fn keep_libraries(&mut self) {
        let kept: BTreeSet<String> = (self.modules.keys())
            .filter(|file| is_library(file))
            .flat_map(|file| self.order_of(file))
            .collect();
        self.modules.retain(|file, _| kept.contains(file));
    }

    /// Evaluate the file at `file` (a key of `source`) and what it loads, in
    /// `stage`, each file once; `loading` is the chain of loads that led here.
    pub(crate) fn freeze(
        &mut self,
        label: &str,
        file: &str,
        source: &Source,
        stage: Stage,
        loading: &mut Vec<String>,
    ) -> anyhow::Result<()> {
        let strict = stage == Stage::Declare;
        if self.modules.contains_key(file) {
            return Ok(());
        }
        if loading.iter().any(|f| f == file) {
            anyhow::bail!(
                "`{label}/{file}` loads itself: {} → {file}",
                loading.join(" → ")
            );
        }
        let text = source.read(file)?;
        let ast = AstModule::parse(&format!("{label}/{file}"), text, &Dialect::Extended)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        loading.push(file.to_string());
        let mut keys: Vec<(String, String)> = Vec::new();
        for load in ast.loads() {
            self.loaded
                .entry(file.to_string())
                .or_default()
                .extend(load.symbols.keys().map(|local| (*local).to_string()));
            let relative = load.module_id.starts_with("./") || load.module_id.starts_with("../");
            // The shared helpers under `lib/` load each other as the older
            // packages do (`//lib/…`, `//pie/…`), so that their texts, and
            // the older packages' digests with them, stay as they are while
            // both styles are served. A program's own files load relatively.
            // TODO: once no package of the older style is left, spell
            // `lib/`'s loads relatively and drop this allowance.
            let shared = is_library(file)
                && (load.module_id.starts_with("//lib/") || load.module_id.starts_with("//pie/"));
            if strict && !relative && !shared {
                anyhow::bail!(
                    "`{label}/{file}` loads `{}`: a program's file loads by a path relative \
                     to itself, starting `./` or `../` (`//lib/…` and `//pie/…` are for the \
                     shared helpers under `lib/` and the older packages; bare names for the \
                     older packages only)",
                    load.module_id
                );
            }
            let key = source
                .resolve(Some(file), load.module_id)
                .map_err(|why| anyhow::anyhow!("`{label}/{file}`: {why}"))?;
            self.freeze(label, &key, source, stage, loading)?;
            keys.push((load.module_id.to_string(), key));
        }
        loading.pop();
        self.loads.insert(
            file.to_string(),
            keys.iter().map(|(_, key)| key.clone()).collect(),
        );
        let loads_map = keys
            .iter()
            .map(|(id, key)| (id.as_str(), &self.modules[key]))
            .collect();
        let loader = ReturnFileLoader {
            modules: &loads_map,
        };
        let globals = globals();
        let frozen = Module::with_temp_heap(|module| -> anyhow::Result<FrozenModule> {
            {
                let _stage = StageGuard::enter(stage);
                let mut eval = Evaluator::new(&module);
                eval.set_loader(&loader);
                eval.eval_module(ast, globals)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            module
                .freeze_named(FrozenHeapName::User(Box::new(format!("{label}/{file}"))))
                .map_err(|e| anyhow::anyhow!("{e:?}"))
        })?;
        self.modules.insert(file.to_string(), frozen);
        self.order.push(file.to_string());
        Ok(())
    }
}

/// Whether the file at `key` is a library's: a helper, whose names are never
/// a package's entries.
pub(crate) fn is_library(key: &str) -> bool {
    key.starts_with("lib/")
}

/// Whether `text` is a program's entry: a file that defines `model` taking
/// the program's arguments ([`entry_parameters`]) or binds `MODEL` at its top, and binds no
/// `SPECS` (a package's file, in the older style, may define the first only
/// beside the second).
#[must_use]
pub fn is_entry(text: &str) -> bool {
    let Ok(ast) = AstModule::parse("entry", text.to_string(), &Dialect::Extended) else {
        return false;
    };
    let bound = top_level_bindings(&ast);
    (bound.contains("MODEL") || entry_parameters(&ast).is_some()) && !bound.contains("SPECS")
}

/// The files of the models directory `models` an entry may load: every file
/// under its `lib/`, keyed `lib/<name>`, and every file at its top that
/// binds neither `MODEL` nor `SPECS` (an older package), keyed by its name: a
/// family's code, wherever it lives, a family's `def model(...)` entry among
/// them, since another entry may load it. For a test that opens an entry,
/// its text edited, beside them.
///
/// # Errors
///
/// A directory or file that cannot be read.
pub fn shared_files(models: &std::path::Path) -> anyhow::Result<Vec<(String, String)>> {
    let poems = |dir: &std::path::Path| -> anyhow::Result<Vec<(String, String)>> {
        let mut files = Vec::new();
        for file in std::fs::read_dir(dir).map_err(|why| anyhow::anyhow!("{dir:?}: {why}"))? {
            let path = file?.path();
            if path.is_file() && path.extension().is_some_and(|ext| ext == "poem") {
                let name = path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .to_string();
                let text = std::fs::read_to_string(&path)
                    .map_err(|why| anyhow::anyhow!("{path:?}: {why}"))?;
                files.push((name, text));
            }
        }
        Ok(files)
    };
    let mut files: Vec<(String, String)> = poems(&models.join("lib"))?
        .into_iter()
        .map(|(name, text)| (format!("lib/{name}"), text))
        .collect();
    for (name, text) in poems(models)? {
        let shared = AstModule::parse(&name, text.clone(), &Dialect::Extended)
            .map(|ast| top_level_bindings(&ast))
            .is_ok_and(|bound| !bound.contains("MODEL") && !bound.contains("SPECS"));
        if shared {
            files.push((name, text));
        }
    }
    files.sort();
    Ok(files)
}

/// The names `ast` binds at its top: by assignment, `def` or `load`.
pub(crate) fn top_level_bindings(ast: &AstModule) -> BTreeSet<String> {
    use starlark::syntax::ast::{AssignTargetP, StmtP};
    fn targets(
        target: &AssignTargetP<starlark::syntax::ast::AstNoPayload>,
        out: &mut BTreeSet<String>,
    ) {
        match target {
            AssignTargetP::Identifier(ident) => {
                out.insert(ident.node.ident.clone());
            }
            AssignTargetP::Tuple(items) => {
                for item in items {
                    targets(&item.node, out);
                }
            }
            AssignTargetP::Index(_) | AssignTargetP::Dot(..) => {}
        }
    }
    fn walk(stmt: &starlark::syntax::ast::AstStmt, out: &mut BTreeSet<String>) {
        match &stmt.node {
            StmtP::Statements(stmts) => {
                for stmt in stmts {
                    walk(stmt, out);
                }
            }
            StmtP::Assign(assign) => targets(&assign.lhs.node, out),
            StmtP::Def(def) => {
                out.insert(def.name.node.ident.clone());
            }
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    walk(ast.statement(), &mut out);
    for load in ast.loads() {
        out.extend(load.symbols.keys().map(|local| (*local).to_string()));
    }
    out
}

/// The parameters of the `def model(...)` at the top of `ast`, where it
/// defines one an entry's arguments call: each parameter has a default (or
/// is `*args` or `**kwargs`), the call passing keywords alone. The older
/// packages' `def model(c, deploy)` is none.
pub(crate) fn entry_parameters(ast: &AstModule) -> Option<Vec<String>> {
    use starlark::syntax::ast::{ParameterP, StmtP};
    fn find(
        stmt: &starlark::syntax::ast::AstStmt,
    ) -> Option<&starlark::syntax::ast::DefP<starlark::syntax::ast::AstNoPayload>> {
        match &stmt.node {
            StmtP::Statements(stmts) => stmts.iter().find_map(find),
            StmtP::Def(def) if def.name.node.ident == "model" => Some(def),
            _ => None,
        }
    }
    let def = find(ast.statement())?;
    let mut names = Vec::new();
    for param in &def.params {
        match &param.node {
            ParameterP::Normal(_, _, None) => return None,
            ParameterP::Normal(name, _, Some(_))
            | ParameterP::Args(name, _)
            | ParameterP::KwArgs(name, _) => names.push(name.node.ident.clone()),
            ParameterP::Slash | ParameterP::NoArgs => {}
        }
    }
    Some(names)
}

/// Where the importer's codecs sit under a root, and the name a package's
/// digest spells them by.
pub(crate) const CODEC_PATH: &str = "lib/codec.poem";
const CODEC_SPELLING: &str = "//pie/codec.poem";

/// The importer's codecs: how a release stores its quantized weights.
/// Embedded until the models directory is read at boot.
pub(crate) const CODEC: &str = include_str!("../../../../models/lib/codec.poem");

/// The one file of the package's own (`modules` but its libraries) that
/// defines `name`, or none; two that do are refused, for an entry is the
/// package's, not a file's.
fn defining<'m>(
    package: &str,
    modules: &'m BTreeMap<String, FrozenModule>,
    loaded: &BTreeMap<String, BTreeSet<String>>,
    name: &str,
) -> anyhow::Result<Option<&'m str>> {
    let mut found = modules
        .iter()
        .filter(|(file, module)| {
            !is_library(file)
                && module.names().any(|n| n.as_str() == name)
                && !loaded.get(*file).is_some_and(|names| names.contains(name))
        })
        .map(|(file, _)| file.as_str());
    let first = found.next();
    if let Some(second) = found.next() {
        anyhow::bail!(
            "the package `{package}` defines `{name}` in both `{}` and `{second}`; an entry is \
             defined once",
            first.expect("a first before a second")
        );
    }
    Ok(first)
}
