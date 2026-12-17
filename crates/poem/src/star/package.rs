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
use starlark::values::FrozenHeapName;

use crate::star::module::{Stage, StageGuard};
use crate::star::source::Source;

/// The globals every file of a package is evaluated with: Starlark's own
/// library, and every stage's builtins.
pub(crate) fn globals() -> &'static Globals {
    static ALL: LazyLock<Globals> = LazyLock::new(|| {
        base()
            .with(crate::star::layout::layout)
            .with(crate::star::module::globals)
            .with(crate::star::state::globals)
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
/// the program's arguments ([`entry_parameters`]) or binds `MODEL` at its top.
#[must_use]
pub fn is_entry(text: &str) -> bool {
    let Ok(ast) = AstModule::parse("entry", text.to_string(), &Dialect::Extended) else {
        return false;
    };
    let bound = top_level_bindings(&ast);
    bound.contains("MODEL") || entry_parameters(&ast).is_some()
}

/// The files of the models directory `models` an entry may load: every file
/// under its `lib/`, keyed `lib/<name>`, and every file at its top that
/// binds no `MODEL`, keyed by its name: a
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
            .is_ok_and(|bound| !bound.contains("MODEL"));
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

/// The importer's codecs: how a release stores its quantized weights.
/// Embedded until the models directory is read at boot.
pub(crate) const CODEC: &str = include_str!("../../../../models/lib/codec.poem");
