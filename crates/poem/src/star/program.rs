//! A program: one entry file that binds `MODEL = model(state, forward, ...)`,
//! evaluated alone with the files it loads, each once. It names no
//! deployment and states no `SPECS`; its sizes are its entry's arguments.
//!
//! A program's files are evaluated where a layout is declared, so the entry
//! may build its weights (`embed`, `linear`, `struct`, …) at its top, and they
//! load each other only by paths relative to themselves (`./`, `../`).

use std::collections::{BTreeMap, BTreeSet};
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
use crate::star::values::DtypeValue;
use crate::{Dtype, Platform, Trace as Recorded};
use checkpoint::contract::ModelContract;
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
    /// The kv dtype the model prefers where its deployment states none.
    pub(crate) kv: V,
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
            kv: self.kv.freeze(freezer)?,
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
            "kv" => Some(self.kv.to_value()),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "checkpoints".into(),
            "forward".into(),
            "kv".into(),
            "state".into(),
        ]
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
        #[starlark(require = named, default = NoneOr::None)] kv: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let kv = kv.into_option().unwrap_or_else(Value::new_none);
        if !kv.is_none() && kv.downcast_ref::<DtypeValue>().is_none() {
            anyhow::bail!(
                "`model(..., kv = ...)`: `kv` is a dtype, not {}",
                kv.get_type()
            );
        }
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
            kv,
        }))
    }
}

/// A program: its entry and every file it loads, each evaluated once, and
/// the `MODEL` its entry binds.
pub struct Program {
    source: Source,
    entry: String,
    modules: BTreeMap<String, FrozenModule>,
    order: Vec<String>,
    model: OwnedFrozenValue,
    tokenizers: BTreeMap<String, (TokenizerSpec, Vec<String>)>,
    parts: PartReads,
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
        // An in-memory source without the importer's codecs is read with the
        // ones embedded, as a package is.
        let with_codec;
        let source = match source {
            Source::Files(files) if !files.contains_key(crate::star::package::CODEC_PATH) => {
                let mut files = files.clone();
                files.insert(
                    crate::star::package::CODEC_PATH.to_string(),
                    crate::star::package::CODEC.to_string(),
                );
                with_codec = Source::Files(files);
                &with_codec
            }
            source => source,
        };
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
        // Read once to check it and name its tokenizers, the dtypes a
        // deployment states not known yet: a trace reads it again with them.
        let (modules, order, model) = evaluate(source, &key, &Knobs::default())?;
        let (tokenizers, parts) = stated_of(&key, &model)?;
        Ok(Program {
            source: source.clone(),
            entry: key,
            modules,
            order,
            model,
            tokenizers,
            parts,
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

    /// The kv dtype the model prefers (`model(..., kv = ...)`), if it states one.
    #[must_use]
    pub fn kv(&self) -> Option<Dtype> {
        self.frozen_model()
            .kv
            .to_value()
            .downcast_ref::<DtypeValue>()
            .map(|d| d.0)
    }

    /// The trace named `name` the model records on `platform` under
    /// `knobs`: its kv kept at the knob's dtype, else the model's own, else
    /// bf16; its weights that state no dtype at the knob's compute dtype,
    /// else bf16.
    pub fn trace(&self, name: &str, platform: Platform, knobs: &Knobs) -> anyhow::Result<Recorded> {
        let knobs = self.resolved(knobs);
        let dead = self.dead(&knobs)?;
        let (_, _, model) = evaluate(&self.source, &self.entry, &knobs)?;
        let _held = Held::set(&knobs);
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(&model);
            let (state, forward) = parts_of(model);
            let state = without(state, &dead, heap)?;
            let root = heap.alloc(crate::star::module::Module {
                state,
                forward,
                spec: Value::new_none(),
                primary: Value::new_none(),
            });
            let m = {
                let _stage = crate::star::module::StageGuard::enter(Stage::Declare);
                crate::star::paths::named(heap, root)?
            };
            let states = crate::star::state::declared(m);
            crate::star::run::traced_root(name, states, &mut eval, m, platform)
        })
    }

    /// The contract that reads `src` onto the model under `knobs`, by its
    /// `checkpoints(b, s)`: `b` the checkpoint's reads, `s` its state named.
    pub fn import(
        &self,
        src: &ztensor::Source,
        platform: Platform,
        knobs: &Knobs,
    ) -> Result<ModelContract, crate::import::Error> {
        self.import_lowered(src, platform, knobs, &crate::Lowering::default())
    }

    /// [`Program::import`], its weights stored as the compiler lowers them
    /// (`lowering`), as [`crate::star::Package::import_lowered`] stores a
    /// package's.
    pub fn import_lowered(
        &self,
        src: &ztensor::Source,
        platform: Platform,
        knobs: &Knobs,
        lowering: &crate::Lowering,
    ) -> Result<ModelContract, crate::import::Error> {
        use crate::star::formats;
        let illegible = |detail: String| crate::import::Error::Illegible {
            name: self.entry.clone(),
            detail,
        };
        /// What an import reads while it runs, cleared after.
        struct Reading;
        impl Drop for Reading {
            fn drop(&mut self) {
                formats::JOINS.with(|j| j.borrow_mut().clear());
                formats::TILED.with(|t| t.borrow_mut().clear());
                formats::CUTS.with(|c| c.borrow_mut().clear());
                formats::SOURCE.with(|s| *s.borrow_mut() = None);
                crate::star::tokenizers::IMPORTING.with(|i| *i.borrow_mut() = None);
            }
        }
        let knobs = self.resolved(knobs);
        let dead = self.dead(&knobs).map_err(|e| illegible(format!("{e:#}")))?;
        let (_, _, model) =
            evaluate(&self.source, &self.entry, &knobs).map_err(|e| illegible(format!("{e:#}")))?;
        let fields = tokenizer_fields(&model)
            .into_iter()
            .map(|(name, value, _)| (name, value))
            .collect();
        formats::JOINS.with(|j| *j.borrow_mut() = lowering.joins.clone());
        formats::TILED.with(|t| *t.borrow_mut() = lowering.tiled.clone());
        formats::CUTS.with(|c| *c.borrow_mut() = lowering.cuts.clone());
        formats::SOURCE.with(|s| *s.borrow_mut() = Some(formats::Snapshot::of(src)));
        crate::star::tokenizers::IMPORTING.with(|i| {
            *i.borrow_mut() = Some(crate::star::tokenizers::Importing {
                fields,
                read: BTreeMap::new(),
            });
        });
        let _reading = Reading;
        let _held = Held::set(&knobs);
        let mut contract = Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(&model);
            let (state, forward) = parts_of(model);
            let state = without(state, &dead, heap).map_err(|e| illegible(format!("{e:#}")))?;
            let checkpoints = checkpoints_of(model);
            if checkpoints.is_none() {
                return Err(illegible(
                    "the model states no `checkpoints(b, s)` to read a checkpoint by".to_string(),
                ));
            }
            let root = heap.alloc(crate::star::module::Module {
                state,
                forward,
                spec: Value::new_none(),
                primary: Value::new_none(),
            });
            let m = {
                let _stage = crate::star::module::StageGuard::enter(Stage::Declare);
                crate::star::paths::named(heap, root).map_err(|e| illegible(format!("{e:#}")))?
            };
            let _stage = crate::star::module::StageGuard::enter(Stage::Formats);
            let stated = crate::star::paths::stated(m)
                .iter()
                .map(crate::import::stated)
                .collect::<Result<Vec<_>, _>>()?;
            let named = crate::star::module::Module::from_value(m)
                .expect("`paths::named` keeps the root a module")
                .state;
            formats::READS.with(|r| r.borrow_mut().clear());
            formats::missed();
            let b = heap.alloc(formats::ReadsHandle);
            eval.eval_function(checkpoints, &[b, named], &[]).map_err(
                |e| match formats::missed() {
                    Some(name) => crate::import::Error::Missing(name),
                    None => illegible(format!("{e}")),
                },
            )?;
            let reads = formats::READS.with(|r| std::mem::take(&mut *r.borrow_mut()));
            let tiled = formats::TILED.with(|t| t.borrow().clone());
            let mut built = crate::import::Builder::new(src, 1, platform).tiling(&tiled);
            for t in stated {
                formats::Read::Push(t).onto(&mut built)?;
            }
            for read in reads {
                read.onto(&mut built)?;
            }
            Ok(built.build())
        })?;
        for join in &lowering.joins {
            crate::import::join_read(src, &mut contract, join).map_err(&illegible)?;
        }
        if let Some(read) = &lowering.read {
            crate::import::prune(&mut contract, read);
        }
        Ok(contract)
    }

    /// The model's parts: the fields of its state a `read_*(..., part = ...)`
    /// reads under.
    pub fn parts(&self) -> impl Iterator<Item = &str> {
        self.parts.keys().map(String::as_str)
    }

    /// The parts `src` holds: each whose every weight it holds. One holding
    /// none of its weights is left out; one holding some, refused with
    /// those it misses.
    pub fn live_parts(&self, src: &ztensor::Source) -> anyhow::Result<BTreeSet<String>> {
        let names: BTreeSet<&str> = src.names().collect();
        let held = |(name, prefix): &(String, bool)| {
            if *prefix {
                names.iter().any(|n| n.starts_with(name.as_str()))
            } else {
                names.contains(name.as_str())
            }
        };
        let mut live = BTreeSet::new();
        for (part, reads) in &self.parts {
            let missing: Vec<&str> = reads
                .iter()
                .filter(|read| !held(read))
                .map(|(name, _)| name.as_str())
                .collect();
            if missing.is_empty() {
                live.insert(part.clone());
            } else if missing.len() < reads.len() {
                anyhow::bail!(
                    "`{}`: the checkpoint holds some of the part `{part}`'s weights and misses {}",
                    self.entry,
                    missing.join(", ")
                );
            }
        }
        Ok(live)
    }

    /// The parts a deployment serves from `src`: `wanted` (a config's
    /// `parts`), each of which `src` must hold, or, `None`, every part it
    /// holds.
    pub fn serving_parts(
        &self,
        src: &ztensor::Source,
        wanted: Option<&[String]>,
    ) -> anyhow::Result<BTreeSet<String>> {
        let live = self.live_parts(src)?;
        let Some(wanted) = wanted else {
            return Ok(live);
        };
        for part in wanted {
            if !self.parts.contains_key(part) {
                anyhow::bail!("`{}` has no part `{part}`", self.entry);
            }
            if !live.contains(part) {
                anyhow::bail!(
                    "`{}`: the part `{part}` is asked for, and the checkpoint holds none of its \
                     weights",
                    self.entry
                );
            }
        }
        Ok(wanted.iter().cloned().collect())
    }

    /// The parts `knobs` cuts: those the model has and it does not serve.
    fn dead(&self, knobs: &Knobs) -> anyhow::Result<BTreeSet<String>> {
        let Some(served) = &knobs.parts else {
            return Ok(BTreeSet::new());
        };
        if let Some(stray) = served.iter().find(|p| !self.parts.contains_key(*p)) {
            anyhow::bail!("`{}` has no part `{stray}` to serve", self.entry);
        }
        Ok(self
            .parts
            .keys()
            .filter(|p| !served.contains(*p))
            .cloned()
            .collect())
    }

    /// `knobs` with the kv dtype resolved: the knob's, else the model's, else bf16.
    fn resolved(&self, knobs: &Knobs) -> Knobs {
        Knobs {
            kv: Some(knobs.kv.or_else(|| self.kv()).unwrap_or(Dtype::Bf16)),
            ..knobs.clone()
        }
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
/// Tokenizers by field: their specs and the paths they are read from.
type Tokenizers = BTreeMap<String, (TokenizerSpec, Vec<String>)>;
/// The tensors each part reads, by part: a name, or a prefix (`true`).
type PartReads = BTreeMap<String, Vec<(String, bool)>>;

/// What `checkpoints(b, s)` of the model `model` binds (the entry at `entry`)
/// states with no checkpoint at hand: its tokenizers, the fields of its state
/// that hold one, and where it reads each from; and the tensors each of its
/// parts reads, each part a field of its state.
fn stated_of(entry: &str, model: &OwnedFrozenValue) -> anyhow::Result<(Tokenizers, PartReads)> {
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("`open` checked `MODEL` is a model");
    let fields = tokenizer_fields(model);
    let (mut paths, parts) = if frozen.checkpoints.is_none() {
        (BTreeMap::new(), BTreeMap::new())
    } else {
        let reads = Reads::new(fields.iter().map(|(n, v, _)| (n.clone(), *v)).collect());
        Module::with_temp_heap(|module| -> anyhow::Result<_> {
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(model);
            let (state, _) = parts_of(model);
            let checkpoints = checkpoints_of(model);
            let b = heap.alloc(reads);
            {
                let _stage = crate::star::module::StageGuard::enter(Stage::Formats);
                let mut eval = Evaluator::new(&module);
                eval.eval_function(checkpoints, &[b, state], &[])
                    .map_err(|e| {
                        anyhow::anyhow!(
                            "`{entry}`: `checkpoints(b, s)` with no checkpoint at hand (its \
                             tokenizers and parts named, no weight read): {e}"
                        )
                    })?;
            }
            let reads = b
                .downcast_ref::<Reads>()
                .expect("the builder is the one allocated");
            Ok((reads.take(), reads.take_parts()))
        })?
    };
    let state_fields = state_fields_of(model);
    for part in parts.keys() {
        if !state_fields.iter().any(|f| f == part) {
            anyhow::bail!(
                "`{entry}`: the part `{part}` is no field of the model's state; a part is the \
                 field `s.{part}` its weights hang under"
            );
        }
    }
    let tokenizers = fields
        .into_iter()
        .map(|(name, _, spec)| {
            let read = paths.remove(&name).unwrap_or_default();
            (name, (spec, read))
        })
        .collect();
    Ok((tokenizers, parts))
}

/// The names of the fields of `model`'s state, when it is a struct.
fn state_fields_of(model: &OwnedFrozenValue) -> Vec<String> {
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("a program's `MODEL` is a model");
    starlark::values::structs::FrozenStructRef::from_value(frozen.state)
        .map(|s| s.iter().map(|(k, _)| k.as_str().to_string()).collect())
        .unwrap_or_default()
}

/// `state` with each field of `dead` set to `None`: a part the checkpoint
/// does not hold, served without.
fn without<'v>(
    state: Value<'v>,
    dead: &BTreeSet<String>,
    heap: Heap<'v>,
) -> anyhow::Result<Value<'v>> {
    if dead.is_empty() {
        return Ok(state);
    }
    let s = starlark::values::structs::StructRef::from_value(state)
        .ok_or_else(|| anyhow::anyhow!("a model with parts has a struct state"))?;
    let fields: Vec<(String, Value<'v>)> = s
        .iter()
        .map(|(k, v)| {
            let k = k.as_str().to_string();
            let v = if dead.contains(&k) {
                Value::new_none()
            } else {
                v
            };
            (k, v)
        })
        .collect();
    Ok(heap.alloc(starlark::values::structs::AllocStruct(fields)))
}

/// What a deployment states that a model's declarations read: the dtype its
/// kv is kept in and the one its weights compute in, where they state none.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Knobs {
    pub kv: Option<Dtype>,
    pub compute: Option<Dtype>,
    /// The precision a leaf weight (`linear`, `embed`, `expert_bank`) that
    /// states none is held at, by its name; one not named computes at
    /// `compute`.
    pub precisions: BTreeMap<String, crate::Precision>,
    /// The parts the deployment serves; `None` serves every part the model
    /// has. A part not served is cut: its field of the state is `None`.
    pub parts: Option<BTreeSet<String>>,
}

/// The dtypes a program's declarations read, set while it is evaluated or
/// traced, and the ones before restored after.
struct Held {
    compute: Option<Dtype>,
    kv: Option<Dtype>,
    precisions: BTreeMap<String, crate::Precision>,
}

impl Held {
    fn set(knobs: &Knobs) -> Held {
        let compute = knobs.compute.unwrap_or(Dtype::Bf16);
        let kv = knobs.kv.unwrap_or(Dtype::Bf16);
        Held {
            compute: crate::star::layout::COMPUTE.with(|c| c.replace(Some(compute))),
            kv: crate::star::layout::KV.with(|c| c.replace(Some(kv))),
            precisions: crate::star::layout::PRECISIONS
                .with(|p| p.replace(knobs.precisions.clone())),
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        crate::star::layout::COMPUTE.with(|c| c.set(self.compute));
        crate::star::layout::KV.with(|c| c.set(self.kv));
        crate::star::layout::PRECISIONS
            .with(|p| *p.borrow_mut() = std::mem::take(&mut self.precisions));
    }
}

/// The files of the program whose entry is `key`, evaluated under `knobs`,
/// and the model its entry binds.
fn evaluate(
    source: &Source,
    key: &str,
    knobs: &Knobs,
) -> anyhow::Result<(
    BTreeMap<String, FrozenModule>,
    Vec<String>,
    OwnedFrozenValue,
)> {
    let _held = Held::set(knobs);
    let mut evaluated = Evaluated::default();
    evaluated.freeze("", key, source, Stage::Declare, &mut Vec::new())?;
    let Evaluated { modules, order, .. } = evaluated;
    let model = modules[key]
        .get("MODEL")
        .map_err(|e| anyhow::anyhow!("`{key}`: {e}"))?;
    if model.value().downcast_ref::<FrozenModel>().is_none() {
        anyhow::bail!(
            "`{key}` binds `MODEL` to {}, not `model(state, forward, ...)`",
            model.value().get_type()
        );
    }
    Ok((modules, order, model))
}

/// The state and forward of `model`, a model value on a heap.
fn parts_of(model: Value<'_>) -> (Value<'_>, Value<'_>) {
    if let Some(m) = model.downcast_ref::<Model>() {
        return (m.state, m.forward);
    }
    let m = model
        .downcast_ref::<FrozenModel>()
        .expect("a program's `MODEL` is a model");
    (m.state.to_value(), m.forward.to_value())
}

/// The fields of `model`'s state that hold a tokenizer: name, value, spec.
fn tokenizer_fields(model: &OwnedFrozenValue) -> Vec<(String, FrozenValue, TokenizerSpec)> {
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("a program's `MODEL` is a model");
    let mut fields = Vec::new();
    if let Some(s) = starlark::values::structs::FrozenStructRef::from_value(frozen.state) {
        for (name, value) in s.iter() {
            if let Some(spec) = value.to_value().downcast_ref::<SpecValue>() {
                fields.push((name.as_str().to_string(), value, spec.0.clone()));
            }
        }
    }
    fields
}

/// The `checkpoints` of `model`, a model value on a heap.
fn checkpoints_of(model: Value<'_>) -> Value<'_> {
    if let Some(m) = model.downcast_ref::<Model>() {
        return m.checkpoints;
    }
    model
        .downcast_ref::<FrozenModel>()
        .expect("a program's `MODEL` is a model")
        .checkpoints
        .to_value()
}

/// Whether `new` (a program's trace) serves every lane `old` (the older
/// deployment's) does: for each pick of a value for every switch they
/// declare, the two pinned to it hash alike ([`poem_ir::lane::lane_hash`]).
/// The number of lanes compared, or the first lane that differs and how.
///
/// # Errors
///
/// The two declare other switches, or a lane differs.
pub fn same_lanes(old: &Recorded, new: &Recorded) -> Result<usize, String> {
    use poem_ir::lane::{lane_hash, pinned};
    let switches = |t: &Recorded| -> Vec<(String, Vec<String>)> {
        let mut s: Vec<_> = t
            .facts
            .switches
            .iter()
            .map(|d| (d.name.clone(), d.values.clone()))
            .collect();
        s.sort();
        s
    };
    let declared = switches(old);
    if declared != switches(new) {
        return Err(format!(
            "the older deployment declares the switches {declared:?}, the program {:?}",
            switches(new)
        ));
    }
    let mut picks: Vec<Vec<(&str, &str)>> = vec![Vec::new()];
    for (name, values) in &declared {
        picks = picks
            .into_iter()
            .flat_map(|pick| {
                values.iter().map(move |v| {
                    let mut pick = pick.clone();
                    pick.push((name.as_str(), v.as_str()));
                    pick
                })
            })
            .collect();
    }
    for pick in &picks {
        let (a, b) = (pinned(old, pick)?, pinned(new, pick)?);
        if lane_hash(&a) != lane_hash(&b) {
            let how = poem_ir::canon::difference(&a, &b)
                .unwrap_or_else(|| "their normal forms differ".to_string());
            return Err(format!("the lane {pick:?} differs: {how}"));
        }
    }
    Ok(picks.len())
}
