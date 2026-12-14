//! A program: one entry file that binds `MODEL = model(state, forward, ...)`,
//! evaluated alone with the files it loads, each once. It names no
//! deployment and states no `SPECS`; its sizes are its entry's arguments.
//!
//! A program's files are evaluated where a layout is declared, so the entry
//! may build its weights (`embed`, `linear`, `struct`, …) at its top, and they
//! load each other only by paths relative to themselves (`./`, `../`).

use std::collections::BTreeMap;
use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::coerce::Coerce;
use starlark::environment::{FrozenModule, GlobalsBuilder};
use starlark::starlark_complex_value;
use starlark::values::none::NoneOr;
use starlark::values::{
    Freeze, FreezeResult, Freezer, FrozenValue, Heap, NoSerialize, OwnedFrozenValue, StarlarkValue,
    Trace, Value, ValueLike,
};
use starlark_derive::{starlark_module, starlark_value};

use crate::star::module::Stage;
use crate::star::package::{Evaluated, top_level_bindings};
use crate::star::source::Source;
use crate::star::tokenizers::{Reads, SpecValue};
use starlark::environment::Module;
use starlark::eval::Evaluator;
use tokenizer::TokenizerSpec;

/// A program's model: its state, the forward it runs over it, and how its
/// checkpoints are read onto it.
#[derive(Debug, Clone, ProvidesStaticType, Trace, NoSerialize, Allocative, Coerce)]
#[repr(C)]
pub(crate) struct ModelGen<V> {
    pub(crate) state: V,
    pub(crate) forward: V,
    pub(crate) checkpoints: V,
}

impl<V: fmt::Display> fmt::Display for ModelGen<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "model({})", self.state)
    }
}

impl<'v> Freeze for ModelGen<Value<'v>> {
    type Frozen = ModelGen<FrozenValue>;
    fn freeze(self, freezer: &Freezer) -> FreezeResult<Self::Frozen> {
        Ok(ModelGen {
            state: self.state.freeze(freezer)?,
            forward: self.forward.freeze(freezer)?,
            checkpoints: self.checkpoints.freeze(freezer)?,
        })
    }
}

starlark_complex_value!(pub(crate) Model);

#[starlark_value(type = "model")]
impl<'v, V: ValueLike<'v>> StarlarkValue<'v> for ModelGen<V>
where
    Self: ProvidesStaticType<'v>,
{
    fn get_attr(&self, attribute: &str, _heap: Heap<'v>) -> Option<Value<'v>> {
        match attribute {
            "state" => Some(self.state.to_value()),
            "forward" => Some(self.forward.to_value()),
            "checkpoints" => Some(self.checkpoints.to_value()),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["checkpoints".into(), "forward".into(), "state".into()]
    }
}

#[starlark_module]
pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    /// A program's model: declared state `state`, the `forward(s, inputs)` it
    /// runs over it, and `checkpoints(b, s)`, how a checkpoint is read onto
    /// it. A program's entry binds one as `MODEL`.
    fn model<'v>(
        #[starlark(require = pos)] state: Value<'v>,
        #[starlark(require = pos)] forward: Value<'v>,
        #[starlark(require = named, default = NoneOr::None)] checkpoints: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let callable =
            |v: Value<'v>| v.get_type() == "function" || v.get_type() == "builtin_function";
        if !callable(forward) {
            anyhow::bail!(
                "`model(state, forward)`: `forward` is a function, not {}",
                forward.get_type()
            );
        }
        let checkpoints = checkpoints.into_option().unwrap_or_else(Value::new_none);
        if !checkpoints.is_none() && !callable(checkpoints) {
            anyhow::bail!(
                "`model(..., checkpoints = ...)`: `checkpoints` is a function, not {}",
                checkpoints.get_type()
            );
        }
        Ok(heap.alloc(Model {
            state,
            forward,
            checkpoints,
        }))
    }
}

/// A program: its entry and every file it loads, each evaluated once, and
/// the `MODEL` its entry binds.
pub struct Program {
    entry: String,
    modules: BTreeMap<String, FrozenModule>,
    order: Vec<String>,
    model: OwnedFrozenValue,
    tokenizers: BTreeMap<String, (TokenizerSpec, Vec<String>)>,
}

impl std::fmt::Debug for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Program")
            .field("entry", &self.entry)
            .field("files", &self.order)
            .finish_non_exhaustive()
    }
}

impl Program {
    /// The program whose entry is the file at `entry` under `source`.
    pub fn open(source: &Source, entry: &str) -> anyhow::Result<Program> {
        let key = source.resolve(None, entry)?;
        let text = source.read(&key)?;
        let ast =
            starlark::syntax::AstModule::parse(&key, text, &starlark::syntax::Dialect::Extended)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        let bound = top_level_bindings(&ast);
        if bound.contains("SPECS") {
            anyhow::bail!(
                "`{key}` binds `SPECS`: it is a package in the older style, which `Package` reads, \
                 not a program's entry"
            );
        }
        if !bound.contains("MODEL") {
            anyhow::bail!("`{key}` binds no `MODEL`: a program's entry binds `MODEL = model(...)`");
        }
        let mut evaluated = Evaluated::default();
        evaluated.freeze("", &key, source, Stage::Declare, &mut Vec::new())?;
        let Evaluated { modules, order, .. } = evaluated;
        let model = modules[&key]
            .get("MODEL")
            .map_err(|e| anyhow::anyhow!("`{key}`: {e}"))?;
        if model.value().downcast_ref::<FrozenModel>().is_none() {
            anyhow::bail!(
                "`{key}` binds `MODEL` to {}, not `model(state, forward, ...)`",
                model.value().get_type()
            );
        }
        let tokenizers = tokenizers_of(&key, &model)?;
        Ok(Program {
            entry: key,
            modules,
            order,
            model,
            tokenizers,
        })
    }

    /// The entry's path under its source's root.
    #[must_use]
    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// Every file of the program, by its path under the root, as each was
    /// evaluated: once each, the entry last.
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.order.iter().map(String::as_str)
    }

    /// The names of the fields of the model's state, when its state is a
    /// `struct`.
    #[must_use]
    pub fn state_fields(&self) -> Vec<String> {
        let model = self.frozen_model();
        starlark::values::structs::StructRef::from_value(model.state.to_value())
            .map(|s| s.iter().map(|(k, _)| k.as_str().to_string()).collect())
            .unwrap_or_default()
    }

    /// Whether the model states how its checkpoints are read.
    #[must_use]
    pub fn reads_checkpoints(&self) -> bool {
        !self.frozen_model().checkpoints.is_none()
    }

    /// Whether the program's files define `name`, a module's top-level name.
    #[must_use]
    pub fn defines(&self, file: &str, name: &str) -> bool {
        self.modules
            .get(file)
            .is_some_and(|m| m.names().any(|n| n.as_str() == name))
    }

    /// The model's tokenizers: each field of its state that holds one, by the
    /// field's name, with the paths `checkpoints(b, s)` reads it from (none
    /// when it states none, so the checkpoint's source must be given apart).
    #[must_use]
    pub fn tokenizers(&self) -> &BTreeMap<String, (TokenizerSpec, Vec<String>)> {
        &self.tokenizers
    }

    fn frozen_model(&self) -> &FrozenModel {
        self.model
            .value()
            .downcast_ref::<FrozenModel>()
            .expect("`open` checked `MODEL` is a model")
    }
}

/// The tokenizers of the model `model` binds (the entry at `entry`): the
/// fields of its state that hold one, and where its `checkpoints(b, s)` reads
/// each from. Only `b.read_tokenizer` is answered while they are read.
fn tokenizers_of(
    entry: &str,
    model: &OwnedFrozenValue,
) -> anyhow::Result<BTreeMap<String, (TokenizerSpec, Vec<String>)>> {
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("`open` checked `MODEL` is a model");
    let mut fields: Vec<(String, FrozenValue, TokenizerSpec)> = Vec::new();
    if let Some(s) = starlark::values::structs::FrozenStructRef::from_value(frozen.state) {
        for (name, value) in s.iter() {
            if let Some(spec) = value.to_value().downcast_ref::<SpecValue>() {
                fields.push((name.as_str().to_string(), value, spec.0.clone()));
            }
        }
    }
    let mut paths = BTreeMap::new();
    if !frozen.checkpoints.is_none() && !fields.is_empty() {
        let reads = Reads::new(fields.iter().map(|(n, v, _)| (n.clone(), *v)).collect());
        paths = Module::with_temp_heap(|module| -> anyhow::Result<_> {
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(model);
            let model = model
                .downcast_ref::<Model>()
                .map(|m| (m.state, m.checkpoints))
                .or_else(|| {
                    model
                        .downcast_ref::<FrozenModel>()
                        .map(|m| (m.state.to_value(), m.checkpoints.to_value()))
                })
                .expect("`open` checked `MODEL` is a model");
            let b = heap.alloc(reads);
            {
                let _stage = crate::star::module::StageGuard::enter(Stage::Formats);
                let mut eval = Evaluator::new(&module);
                eval.eval_function(model.1, &[b, model.0], &[])
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "`{entry}`: `checkpoints(b, s)` while its tokenizers are read (only \
                             `b.read_tokenizer` is answered yet): {e}"
                        )
                    })?;
            }
            let reads = b
                .downcast_ref::<Reads>()
                .expect("the builder is the one allocated");
            Ok(reads.take())
        })?;
    }
    Ok(fields
        .into_iter()
        .map(|(name, _, spec)| {
            let read = paths.remove(&name).unwrap_or_default();
            (name, (spec, read))
        })
        .collect())
}
