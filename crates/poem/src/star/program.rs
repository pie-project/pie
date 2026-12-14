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

use starlark::values::dict::AllocDict;

use crate::star::media::Media;

use crate::star::formats::PartReads;
use crate::star::module::Stage;
use crate::star::package::{Evaluated, top_level_bindings};
use crate::star::source::Source;
use crate::star::tokenizers::SpecValue;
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
    /// The model's parts: each part's name and the field of its state it
    /// is, which a deployment may serve without.
    pub(crate) parts: V,
    /// Each part's media, by the part's name.
    pub(crate) media: V,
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
            parts: self.parts.freeze(freezer)?,
            media: self.media.freeze(freezer)?,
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
            "parts" => Some(self.parts.to_value()),
            "media" => Some(self.media.to_value()),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "checkpoints".into(),
            "forward".into(),
            "kv".into(),
            "media".into(),
            "parts".into(),
            "state".into(),
        ]
    }
}

#[starlark_module]
pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    /// A program's model: declared state `state`, the `forward(s, inputs)` it
    /// runs over it, and `checkpoints(b, s)`, how a checkpoint is read onto
    /// it; `parts`, each part's name and the field of its state it is
    /// (`{"vision": "tower"}`), which a deployment may serve without, its
    /// weights read by `read_*(..., part = "vision")`; `media`, each part's
    /// media by the part's name (`{"vision": media.image(...)}`). A
    /// program's entry binds one as `MODEL`.
    fn model<'v>(
        #[starlark(require = pos)] state: Value<'v>,
        #[starlark(require = pos)] forward: Value<'v>,
        #[starlark(require = named, default = NoneOr::None)] checkpoints: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] kv: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] parts: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] media: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let parts = parts
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocDict::EMPTY));
        let named = dict_entries(parts).ok_or_else(|| {
            anyhow::anyhow!(
                "`model(..., parts = ...)` maps each part's name to the field of the state it is \
                 (`{{\"vision\": \"tower\"}}`), not {}",
                parts.get_type()
            )
        })?;
        let mut fields = BTreeSet::new();
        for (part, field) in &named {
            let (Some(_), Some(field)) = (part.unpack_str(), field.unpack_str()) else {
                anyhow::bail!(
                    "`model(..., parts = ...)` maps a part's name to a field's, both strings: \
                     not {part}: {field}"
                );
            };
            if !fields.insert(field.to_string()) {
                anyhow::bail!("`model(..., parts = ...)` names the field `{field}` for two parts");
            }
        }
        let media = media
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocDict::EMPTY));
        let stated = dict_entries(media).ok_or_else(|| {
            anyhow::anyhow!(
                "`model(..., media = ...)` maps a part's name to its media, not {}",
                media.get_type()
            )
        })?;
        for (part, value) in &stated {
            let declared = part
                .unpack_str()
                .is_some_and(|p| named.iter().any(|(n, _)| n.unpack_str() == Some(p)));
            if !declared {
                anyhow::bail!(
                    "`model(..., media = ...)`: {part} is no part `parts` names; a media is a part's"
                );
            }
            if value
                .downcast_ref::<crate::star::media::MediaValue>()
                .is_none()
            {
                anyhow::bail!(
                    "`model(..., media = ...)`: the part {part}'s media is a `media.image(...)`, \
                     not {}",
                    value.get_type()
                );
            }
        }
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
            parts,
            media,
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
    /// Each part's field of the state, by the part's name.
    fields: BTreeMap<String, String>,
    media: BTreeMap<String, Media>,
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
        let (tokenizers, read) = stated_of(&key, &model, None)?;
        let fields = state_fields_of(&model);
        let mut parts = PartReads::new();
        let declared = declared_parts(&model);
        for (part, field) in &declared {
            if !fields.contains(field) {
                anyhow::bail!(
                    "`{key}`: the part `{part}` is the field `{field}`, which the model's state \
                     has not; a part is the field of the state its weights hang under"
                );
            }
            let names = read.get(part).cloned().unwrap_or_default();
            parts.insert(part.clone(), names);
        }
        let media = declared_media(&model);
        Ok(Program {
            source: source.clone(),
            entry: key,
            modules,
            order,
            model,
            tokenizers,
            parts,
            fields: declared,
            media,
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
            let tiled = formats::TILED.with(|t| t.borrow().clone());
            let build = |reads: Vec<formats::Read>| -> Result<ModelContract, crate::import::Error> {
                let mut built = crate::import::Builder::new(src, 1, platform).tiling(&tiled);
                for t in &stated {
                    formats::Read::Push(t.clone()).onto(&mut built)?;
                }
                for read in reads {
                    read.onto(&mut built)?;
                }
                Ok(built.build())
            };
            let missed = |e: starlark::Error| match formats::missed() {
                Some(name) => crate::import::Error::Missing(name),
                None => illegible(format!("{e}")),
            };
            formats::READS.with(|r| r.borrow_mut().clear());
            formats::missed();
            let b = heap.alloc(formats::ReadsHandle);
            let listed = eval
                .eval_function(checkpoints, &[b, named], &[])
                .map_err(missed)?;
            let body = formats::READS.with(|r| std::mem::take(&mut *r.borrow_mut()));
            if listed.is_none() {
                return build(body);
            }
            if !body.is_empty() {
                return Err(illegible(
                    "`checkpoints(b, s)` reads weights in its body and lists formats too; a \
                     program reads them in one or the other"
                        .to_string(),
                ));
            }
            let listed = Listed::of(listed, heap).map_err(|e| illegible(format!("{e:#}")))?;
            let eval = std::cell::RefCell::new(eval);
            let formats_read = listed
                .into_iter()
                .map(|format| {
                    let (eval, build, missed) = (&eval, &build, &missed);
                    let said = format.name.clone();
                    let recognizes = format.recognizes;
                    crate::import::format::Format::new(
                        format.name,
                        move |_src| {
                            eval.borrow_mut()
                                .eval_function(
                                    recognizes,
                                    &[heap.alloc(formats::SourceHandle)],
                                    &[],
                                )
                                .ok()
                                .and_then(|v| v.unpack_bool())
                                .unwrap_or(false)
                        },
                        move || {
                            formats::READS.with(|r| r.borrow_mut().clear());
                            formats::missed();
                            let b = heap.alloc(formats::ReadsHandle);
                            eval.borrow_mut()
                                .eval_function(format.extra, &[b, named], &[])
                                .map_err(|e| match missed(e) {
                                    crate::import::Error::Illegible { detail, .. } => {
                                        crate::import::Error::Illegible {
                                            name: said.clone(),
                                            detail,
                                        }
                                    }
                                    other => other,
                                })?;
                            build(formats::READS.with(|r| std::mem::take(&mut *r.borrow_mut())))
                        },
                    )
                })
                .collect();
            crate::import::format::read_one(&self.entry, src, formats_read)
        })?;
        extents_agree(&contract, src).map_err(&illegible)?;
        for join in &lowering.joins {
            crate::import::join_read(src, &mut contract, join).map_err(&illegible)?;
        }
        if let Some(read) = &lowering.read {
            crate::import::prune(&mut contract, read);
        }
        Ok(contract)
    }

    /// The model's parts, by name: what a `read_*(..., part = ...)` reads
    /// under, each a field of its state.
    pub fn parts(&self) -> impl Iterator<Item = &str> {
        self.parts.keys().map(String::as_str)
    }

    /// The media of each part `knobs` serves (every part, where it names
    /// none), by the part's name: a cut part's media goes with it.
    pub fn media(&self, knobs: &Knobs) -> BTreeMap<String, Media> {
        self.media
            .iter()
            .filter(|(part, _)| {
                knobs
                    .parts
                    .as_ref()
                    .is_none_or(|served| served.contains(*part))
            })
            .map(|(part, media)| (part.clone(), media.clone()))
            .collect()
    }

    /// The parts `src` holds: each whose every weight it holds. One holding
    /// none of its weights is left out; one holding some, refused with
    /// those it misses.
    pub fn live_parts(&self, src: &ztensor::Source) -> anyhow::Result<BTreeSet<String>> {
        // The tensors each part reads in the format that recognizes `src`.
        let (_, parts) = stated_of(&self.entry, &self.model, Some(src))?;
        let names: BTreeSet<&str> = src.names().collect();
        let held = |(name, prefix): &(String, bool)| {
            if *prefix {
                names.iter().any(|n| n.starts_with(name.as_str()))
            } else {
                names.contains(name.as_str())
            }
        };
        let mut live = BTreeSet::new();
        for part in self.parts.keys() {
            // A part its format reads nothing of is not in that format's
            // checkpoints: served without.
            let Some(reads) = parts.get(part).filter(|reads| !reads.is_empty()) else {
                continue;
            };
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

    /// The fields of the state `knobs` cuts: those of the parts the model
    /// has and it does not serve.
    fn dead(&self, knobs: &Knobs) -> anyhow::Result<BTreeSet<String>> {
        let Some(served) = &knobs.parts else {
            return Ok(BTreeSet::new());
        };
        if let Some(stray) = served.iter().find(|p| !self.parts.contains_key(*p)) {
            anyhow::bail!("`{}` has no part `{stray}` to serve", self.entry);
        }
        Ok(self
            .fields
            .iter()
            .filter(|(p, _)| !served.contains(*p))
            .map(|(_, field)| field.clone())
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
/// Whether each weight `contract` reads whole from one tensor of `src`, as
/// it is stored, is declared at that tensor's extents: what a program checks
/// a checkpoint by, where an older package checked the configuration it
/// states. A dimension stated otherwise (a hidden size, a vocabulary) fails
/// here, naming the tensor, the shape declared and the shape stored; a read
/// that slices, joins or unpacks is checked when its contract is planned.
fn extents_agree(contract: &ModelContract, src: &ztensor::Source) -> Result<(), String> {
    for tensor in &contract.tensors {
        let (checkpoint::contract::Expr::Src(name), Some(declared)) = (&tensor.expr, &tensor.shape)
        else {
            continue;
        };
        if !matches!(tensor.encoding, checkpoint::types::Encoding::Raw(_)) {
            continue;
        }
        let Some(stored) = src.get(name) else {
            continue;
        };
        let stored: Vec<i64> = stored
            .shape()
            .iter()
            .map(|&n| i64::try_from(n).unwrap_or(i64::MAX))
            .collect();
        if stored != *declared {
            return Err(format!(
                "`{}` is declared {declared:?} and the checkpoint stores `{name}` as {stored:?}",
                tensor.name
            ));
        }
    }
    Ok(())
}

/// One format a program's `checkpoints(b, s)` lists: a checkpoint holding
/// the tensors `recognizes` asks of is one of it, and `extra(b, s)` reads it.
struct Listed<'v> {
    name: String,
    recognizes: Value<'v>,
    extra: Value<'v>,
}

impl<'v> Listed<'v> {
    /// The formats `listed` (what `checkpoints(b, s)` returned) states. A
    /// program's format is recognized by the tensors a checkpoint holds and
    /// read by `extra`: it states no configuration a checkpoint must agree
    /// with (a dimension it disagrees on fails on the extents its tensors
    /// are read at) and no declarative `map`.
    fn of(listed: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Vec<Listed<'v>>> {
        let items = listed.iterate(heap).map_err(|e| {
            anyhow::anyhow!(
                "`checkpoints(b, s)` returns a list of `checkpoint(...)` formats or None: {e}"
            )
        })?;
        items
            .map(|format| {
                let field = |name: &str| -> anyhow::Result<Value<'v>> {
                    format.get_attr(name, heap).ok().flatten().ok_or_else(|| {
                        anyhow::anyhow!(
                            "a listed format is a `checkpoint(...)`, not {}",
                            format.get_type()
                        )
                    })
                };
                let name = field("name")?
                    .unpack_str()
                    .expect("`checkpoint` names its format kind")
                    .to_string();
                if !field("states")?.is_none() {
                    anyhow::bail!(
                        "a program's `{name}` format states a configuration; a program's \
                         checkpoints are checked by the extents their tensors are read at, \
                         not by the configuration they state"
                    );
                }
                if field("map")?.length().unwrap_or(0) > 0 {
                    anyhow::bail!(
                        "a program's `{name}` format maps tensors declaratively; a program reads \
                         them in its `extra(b, s)`"
                    );
                }
                let recognizes = field("recognizes")?;
                if recognizes.is_none() {
                    anyhow::bail!(
                        "a program's `{name}` format states no `recognizes`: a format is known \
                         by the tensors its checkpoints hold"
                    );
                }
                let extra = field("extra")?;
                if extra.is_none() {
                    anyhow::bail!(
                        "a program's `{name}` format reads nothing: it states no `extra`"
                    );
                }
                Ok(Listed {
                    name,
                    recognizes,
                    extra,
                })
            })
            .collect()
    }
}

/// Tokenizers by field: their specs and the paths they are read from.
type Tokenizers = BTreeMap<String, (TokenizerSpec, Vec<String>)>;

/// What `checkpoints(b, s)` of the model `model` binds (the entry at `entry`)
/// states while it is probed, no weight read: its tokenizers, the fields of
/// its state that hold one, and where it reads each from; and the tensors
/// each of its parts reads, each part a field of its state. The formats it
/// lists are probed only with a checkpoint at hand (`src`): the one that
/// recognizes it.
fn stated_of(
    entry: &str,
    model: &OwnedFrozenValue,
    src: Option<&ztensor::Source>,
) -> anyhow::Result<(Tokenizers, PartReads)> {
    use crate::star::formats;
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("`open` checked `MODEL` is a model");
    let fields = tokenizer_fields(model);
    if frozen.checkpoints.is_none() {
        return Ok((
            fields
                .into_iter()
                .map(|(name, _, spec)| (name, (spec, Vec::new())))
                .collect(),
            BTreeMap::new(),
        ));
    }
    /// What a probe sets while it runs, cleared after.
    struct Probing;
    impl Drop for Probing {
        fn drop(&mut self) {
            formats::PROBING.with(|p| *p.borrow_mut() = None);
            formats::SOURCE.with(|s| *s.borrow_mut() = None);
            formats::READS.with(|r| r.borrow_mut().clear());
            crate::star::tokenizers::IMPORTING.with(|i| *i.borrow_mut() = None);
        }
    }
    formats::PROBING.with(|p| *p.borrow_mut() = Some(BTreeMap::new()));
    formats::SOURCE.with(|s| {
        *s.borrow_mut() = Some(src.map_or_else(formats::Snapshot::empty, formats::Snapshot::of));
    });
    crate::star::tokenizers::IMPORTING.with(|i| {
        *i.borrow_mut() = Some(crate::star::tokenizers::Importing {
            fields: fields.iter().map(|(n, v, _)| (n.clone(), *v)).collect(),
            read: BTreeMap::new(),
        });
    });
    let _probing = Probing;
    let _held = Held::set(&Knobs {
        kv: Some(frozen_kv(frozen).unwrap_or(Dtype::Bf16)),
        ..Knobs::default()
    });
    Module::with_temp_heap(|module| -> anyhow::Result<()> {
        let heap = module.heap();
        let model = heap.access_owned_frozen_value(model);
        let (state, forward) = parts_of(model);
        let checkpoints = checkpoints_of(model);
        let root = heap.alloc(crate::star::module::Module {
            state,
            forward,
            spec: Value::new_none(),
            primary: Value::new_none(),
        });
        let named = {
            let _stage = crate::star::module::StageGuard::enter(Stage::Declare);
            let m = crate::star::paths::named(heap, root)?;
            crate::star::module::Module::from_value(m)
                .expect("`paths::named` keeps the root a module")
                .state
        };
        let _stage = crate::star::module::StageGuard::enter(Stage::Formats);
        let mut eval = Evaluator::new(&module);
        let b = heap.alloc(formats::ReadsHandle);
        let probed = |e: starlark::Error| {
            anyhow::anyhow!(
                "`{entry}`: `checkpoints(b, s)` while it is probed (its tokenizers and parts \
                 named, no weight read): {e}"
            )
        };
        let listed = eval
            .eval_function(checkpoints, &[b, named], &[])
            .map_err(probed)?;
        if listed.is_none() {
            return Ok(());
        }
        let listed = Listed::of(listed, heap)?;
        // A format reads by what its checkpoint holds (`has`, `shape`), so it
        // is probed only over a checkpoint at hand: the one that recognizes it.
        let probed_formats: Vec<&Listed<'_>> = match src {
            None => Vec::new(),
            Some(_) => {
                let mut recognized = Vec::new();
                for format in &listed {
                    let holds = eval
                        .eval_function(format.recognizes, &[heap.alloc(formats::SourceHandle)], &[])
                        .map_err(probed)?
                        .unpack_bool()
                        .unwrap_or(false);
                    if holds {
                        recognized.push(format);
                    }
                }
                if recognized.len() > 1 {
                    anyhow::bail!(
                        "`{entry}`: {} all recognize this checkpoint; a format recognizes what \
                         only its checkpoints hold",
                        recognized
                            .iter()
                            .map(|f| f.name.as_str())
                            .collect::<Vec<_>>()
                            .join(" and ")
                    );
                }
                recognized
            }
        };
        for format in probed_formats {
            eval.eval_function(format.extra, &[b, named], &[])
                .map_err(|e| {
                    anyhow::anyhow!("`{entry}`: its `{}` format, probed: {e}", format.name)
                })?;
        }
        Ok(())
    })?;
    let parts = formats::PROBING
        .with(|p| p.borrow_mut().take())
        .expect("the probe holds its parts until it ends");
    let mut paths = crate::star::tokenizers::IMPORTING
        .with(|i| i.borrow_mut().take())
        .map(|i| i.read)
        .unwrap_or_default();
    let declared = declared_parts(model);
    if let Some(part) = parts.keys().find(|p| !declared.contains_key(*p)) {
        anyhow::bail!(
            "`{entry}`: part `{part}` is read but not declared in model(parts=): a model names \
             the parts a deployment may serve without"
        );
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

/// The dtype `model` keeps its kv in, if it states one.
fn frozen_kv(model: &FrozenModel) -> Option<Dtype> {
    model.kv.downcast_ref::<DtypeValue>().map(|d| d.0)
}

/// The entries of `dict`, if it is one.
fn dict_entries<'v>(dict: Value<'v>) -> Option<Vec<(Value<'v>, Value<'v>)>> {
    starlark::values::dict::DictRef::from_value(dict).map(|d| d.iter().collect())
}

/// The parts `model` declares (`model(..., parts = {...})`): each part's
/// name and the field of its state it is.
fn declared_parts(model: &OwnedFrozenValue) -> BTreeMap<String, String> {
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("a program's `MODEL` is a model");
    let text = |v: Value<'_>| v.unpack_str().map(str::to_string);
    dict_entries(frozen.parts.to_value())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(k, v)| Some((text(k)?, text(v)?)))
        .collect()
}

/// The media `model` states for each of its parts, by the part's name.
fn declared_media(model: &OwnedFrozenValue) -> BTreeMap<String, Media> {
    let frozen = model
        .value()
        .downcast_ref::<FrozenModel>()
        .expect("a program's `MODEL` is a model");
    dict_entries(frozen.media.to_value())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(k, v)| {
            let media = v.downcast_ref::<crate::star::media::MediaValue>()?;
            Some((k.unpack_str()?.to_string(), media.0.clone()))
        })
        .collect()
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
