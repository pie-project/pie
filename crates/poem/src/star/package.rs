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
            .with(crate::star::media::globals)
            .with(crate::star::tokenizers::globals)
            .build()
    });
    &ALL
}

/// The names of Starlark's own library, which it documents itself.
pub(crate) fn base_library() -> std::collections::BTreeSet<String> {
    (Globals::standard().names())
        .chain(library().build().names())
        .map(|name| name.as_str().to_string())
        .collect()
}

fn library() -> GlobalsBuilder {
    GlobalsBuilder::extended_by(&[
        LibraryExtension::StructType,
        LibraryExtension::Map,
        LibraryExtension::Filter,
        LibraryExtension::Print,
        LibraryExtension::Json,
    ])
}

/// What every stage may use: Starlark's own library with structs and JSON,
/// the dtypes and float rounding.
pub(crate) fn base() -> GlobalsBuilder {
    library()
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
            // The shared helpers under `lib/` load each other as `//lib/…`:
            // the kernel manifests evaluate them under that prefix. A
            // program's own files load relatively.
            let shared = is_library(file) && load.module_id.starts_with("//lib/");
            if strict && !relative && !shared {
                anyhow::bail!(
                    "`{label}/{file}` loads `{}`: a program's file loads by a path relative \
                     to itself, starting `./` or `../` (`//lib/…` is for the shared helpers \
                     under `lib/`)",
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

/// Whether the file at `key` is a library's: a helper under a `lib/`
/// directory (the root's, or a tree's under it: `models/lib/`), whose names
/// are never a package's entries.
pub(crate) fn is_library(key: &str) -> bool {
    key.starts_with("lib/") || key.contains("/lib/")
}

/// Whether `text` is a program's entry: a file that defines `model` taking
/// the program's arguments ([`entry_parameters`]).
#[must_use]
pub fn is_entry(text: &str) -> bool {
    AstModule::parse("entry", text.to_string(), &Dialect::Extended)
        .is_ok_and(|ast| entry_parameters(&ast).is_some())
}

/// The files of the models directory `models` an entry may load: every file
/// under its `lib/`, keyed `lib/<name>`, and every file at its top, keyed by
/// its name: a family's code, wherever it lives, a family's `def model(...)`
/// entry among them, since another entry may load it. For a test that opens an entry,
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
    files.extend(poems(models)?);
    files.sort();
    Ok(files)
}

/// The literal defaults of the `def model(...)` at the top of `ast` (a
/// string, number or bool; `None` and computed ones are left out).
pub(crate) fn entry_defaults(ast: &AstModule) -> crate::Args {
    use starlark::syntax::ast::{AstLiteral, ExprP, ParameterP, StmtP};
    fn find(
        stmt: &starlark::syntax::ast::AstStmt,
    ) -> Option<&starlark::syntax::ast::DefP<starlark::syntax::ast::AstNoPayload>> {
        match &stmt.node {
            StmtP::Statements(stmts) => stmts.iter().find_map(find),
            StmtP::Def(def) if def.name.node.ident == "model" => Some(def),
            _ => None,
        }
    }
    let mut args = crate::Args::new();
    let Some(def) = find(ast.statement()) else {
        return args;
    };
    for param in &def.params {
        let ParameterP::Normal(name, _, Some(default)) = &param.node else {
            continue;
        };
        let arg = match &default.node {
            ExprP::Literal(AstLiteral::String(s)) => crate::Arg::Str(s.node.clone()),
            ExprP::Literal(AstLiteral::Int(i)) => match i.node.to_string().parse() {
                Ok(i) => crate::Arg::Int(i),
                Err(_) => continue,
            },
            ExprP::Literal(AstLiteral::Float(f)) => crate::Arg::Float(f.node),
            ExprP::Identifier(id) if id.node.ident == "True" => crate::Arg::Bool(true),
            ExprP::Identifier(id) if id.node.ident == "False" => crate::Arg::Bool(false),
            _ => continue,
        };
        args.set(&name.node.ident, arg);
    }
    args
}

/// The parameters of the `def model(...)` at the top of `ast`, where it
/// defines one an entry's arguments call: each parameter has a default (or
/// is `*args` or `**kwargs`), the call passing keywords alone.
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
