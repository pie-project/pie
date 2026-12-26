//! A program: one entry file that defines `def model(...)` returning
//! `program(state, forward, ...)`, evaluated alone with the files it loads, each once. It names no
//! deployment; its sizes are its entry's arguments.
//!
//! A program's files are evaluated where a layout is declared, so the entry
//! may build its weights (`embed`, `linear`, `struct`, …) at its top, and they
//! load each other only by paths relative to themselves (`./`, `../`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Bound;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::coerce::Coerce;
use starlark::environment::{FrozenModule, GlobalsBuilder};
use starlark::values::float::StarlarkFloat;
use starlark::values::none::NoneOr;
use starlark::values::{
    Freeze, FreezeResult, Freezer, FrozenValue, Heap, NoSerialize, OwnedFrozenValue, StarlarkValue,
    Trace, Value, ValueLike,
};
use starlark::{starlark_complex_value, starlark_simple_value};
use starlark_derive::{starlark_module, starlark_value};

use starlark::values::dict::AllocDict;
use starlark::values::list::{AllocList, ListRef, UnpackList};

use crate::star::media::{Image, Media};

use crate::args::KV_DTYPE;
use crate::star::formats::PartReads;
use crate::star::module::Stage;
use crate::star::package::Evaluated;
use crate::star::source::Source;
use crate::star::tokenizers::SpecValue;
use crate::star::values::DtypeValue;
use crate::{Arg, Args};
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
    /// The dtype its release computes in where it states one
    /// (`dtype.f16`): a weight stating no dtype, under no target, is held
    /// at it.
    pub(crate) compute: V,
    /// The model's parts: each part's name and the field (or fields) of
    /// its state it is, which a deployment may serve without.
    pub(crate) parts: V,
    /// Each part's media, by the part's name.
    pub(crate) media: V,
    /// The groups of parts of which at most one is served each.
    pub(crate) exclusive: V,
    /// The fields of its state its drafting heads are (`["mtp"]`): what
    /// they hold alone no trunk layer reads.
    pub(crate) drafting: V,
    /// `precisions(target)`: the dtype each group of weights is imported
    /// to where a deployment imports them to `target`, or `None`.
    pub(crate) precisions: V,
    /// How it computes over the dtypes it stores: a list of acted
    /// precisions (`dtype.e4m3tile128a8`), each a stored dtype and the
    /// quantization of the activations a product over it reads.
    pub(crate) acts: V,
    /// What it publishes of itself to its guests (`{"latent": {"channels":
    /// 32}}`): a dict of plain values the host passes on as JSON, unread.
    pub(crate) meta: V,
    /// The arguments its entry's `model(...)` was called with, as a dict:
    /// what an importer computes the family's `config(**m.args)` from.
    /// `None` but as an importer is handed it.
    pub(crate) args: V,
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
            compute: self.compute.freeze(freezer)?,
            parts: self.parts.freeze(freezer)?,
            media: self.media.freeze(freezer)?,
            exclusive: self.exclusive.freeze(freezer)?,
            drafting: self.drafting.freeze(freezer)?,
            precisions: self.precisions.freeze(freezer)?,
            acts: self.acts.freeze(freezer)?,
            meta: self.meta.freeze(freezer)?,
            args: self.args.freeze(freezer)?,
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
            "compute" => Some(self.compute.to_value()),
            "parts" => Some(self.parts.to_value()),
            "media" => Some(self.media.to_value()),
            "exclusive" => Some(self.exclusive.to_value()),
            "drafting" => Some(self.drafting.to_value()),
            "precisions" => Some(self.precisions.to_value()),
            "acts" => Some(self.acts.to_value()),
            "meta" => Some(self.meta.to_value()),
            "args" => Some(self.args.to_value()),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "acts".into(),
            "args".into(),
            "checkpoints".into(),
            "compute".into(),
            "drafting".into(),
            "exclusive".into(),
            "forward".into(),
            "kv".into(),
            "media".into(),
            "meta".into(),
            "parts".into(),
            "precisions".into(),
            "state".into(),
        ]
    }
}

#[starlark_module]
pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    /// A program's model: declared state `state`, the `forward(s, inputs)` it
    /// runs over it, and `checkpoints(b, s)`, how a checkpoint is read onto
    /// it; `parts`, each part's name and the field of its state it is
    /// (`{"vision": "tower"}`), a path to one below a field
    /// (`{"vision": "vlm.tower"}`), or the fields, cut and probed together
    /// (`{"audio": ["codec_dec", "codec_q"]}`), which a deployment may serve
    /// without, its weights read by `read_*(..., part = "vision")`; `media`,
    /// each part's media by the part's name (`{"vision":
    /// media.image(...)}`); `drafting`, the fields of its state (a path to
    /// one below a field, as a part's) its drafting heads are (`["mtp"]`),
    /// whose weights and states no trunk layer reads; `acts`,
    /// how it computes over the dtypes it stores (`[dtype.e4m3tile128a8]`:
    /// a product over block-FP8 codes reads e4m3 activations in 1x128
    /// blocks), which a checkpoint served as stored takes; `meta`, what it
    /// publishes of itself to its guests (`{"latent": {"channels": 32}}`), a
    /// dict of bools, ints, floats, strings, `None`, and lists and dicts of
    /// them, which the host passes on as JSON, unread. A program's entry
    /// returns one from its `def model(...)`.
    fn program<'v>(
        #[starlark(require = pos)] state: Value<'v>,
        #[starlark(require = pos)] forward: Value<'v>,
        #[starlark(require = named, default = NoneOr::None)] checkpoints: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] kv: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] compute: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] parts: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] media: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] exclusive: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] drafting: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] precisions: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] acts: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] meta: NoneOr<Value<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let parts = parts
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocDict::EMPTY));
        let exclusive = exclusive
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocList::EMPTY));
        let declared = Declared::of(parts, exclusive)?;
        declared.check_by_part(state)?;
        let drafting = drafting
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocList::EMPTY));
        drafting_of(drafting)?;
        let media = media
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocDict::EMPTY));
        let stated = dict_entries(media).ok_or_else(|| {
            anyhow::anyhow!(
                "`program(..., media = ...)` maps a part's name to its media, not {}",
                media.get_type()
            )
        })?;
        for (part, value) in &stated {
            let named = part
                .unpack_str()
                .is_some_and(|p| declared.parts.contains_key(p));
            if !named {
                anyhow::bail!(
                    "`program(..., media = ...)`: {part} is no part `parts` names; a media is a part's"
                );
            }
            if value
                .downcast_ref::<crate::star::media::MediaValue>()
                .is_none()
            {
                anyhow::bail!(
                    "`program(..., media = ...)`: the part {part}'s media is a `media.image(...)`, \
                     not {}",
                    value.get_type()
                );
            }
        }
        let kv = kv.into_option().unwrap_or_else(Value::new_none);
        if !kv.is_none() && kv.downcast_ref::<DtypeValue>().is_none() {
            anyhow::bail!(
                "`program(..., kv = ...)`: `kv` is a dtype, not {}",
                kv.get_type()
            );
        }
        let compute = compute.into_option().unwrap_or_else(Value::new_none);
        if !compute.is_none()
            && !compute
                .downcast_ref::<DtypeValue>()
                .is_some_and(|d| crate::compute_dtype(d.0) == Some(d.0))
        {
            anyhow::bail!(
                "`program(..., compute = ...)`: `compute` is a dtype a product computes in \
                 (`dtype.bf16`, `dtype.f16`, `dtype.f32`), not {compute}"
            );
        }
        let callable =
            |v: Value<'v>| v.get_type() == "function" || v.get_type() == "builtin_function";
        if !callable(forward) {
            anyhow::bail!(
                "`program(state, forward)`: `forward` is a function, not {}",
                forward.get_type()
            );
        }
        let checkpoints = checkpoints.into_option().unwrap_or_else(Value::new_none);
        if !checkpoints.is_none() && !callable(checkpoints) {
            anyhow::bail!(
                "`program(..., checkpoints = ...)`: `checkpoints` is a function, not {}",
                checkpoints.get_type()
            );
        }
        let precisions = precisions.into_option().unwrap_or_else(Value::new_none);
        if !precisions.is_none() && !callable(precisions) {
            anyhow::bail!(
                "`program(..., precisions = ...)`: `precisions` is a function of the dtype a \
                 deployment imports to, not {}",
                precisions.get_type()
            );
        }
        let acts = acts
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocList::EMPTY));
        acts_of(acts)?;
        let meta = meta
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocDict::EMPTY));
        meta_of(meta)?;
        Ok(heap.alloc(Model {
            state,
            forward,
            checkpoints,
            kv,
            compute,
            parts,
            media,
            exclusive,
            drafting,
            precisions,
            acts,
            meta,
            args: Value::new_none(),
        }))
    }

    /// A part that is the field `field` of the state, each of `without` (a
    /// path below it, `"pre_fc"`) `None` where it is served: how two parts
    /// of one `exclusive` group, never served together, share a field (MTP
    /// and EAGLE heads alike but for MTP's norms).
    fn part(
        #[starlark(require = pos)] field: String,
        #[starlark(require = named, default = UnpackList::default())] without: UnpackList<String>,
    ) -> anyhow::Result<PartField> {
        if field.split('.').any(str::is_empty) {
            anyhow::bail!("`part({field:?}, ...)`: {field:?} is no path of the state's fields");
        }
        let stray = without
            .items
            .iter()
            .find(|p| p.split('.').any(str::is_empty));
        if let Some(path) = stray {
            anyhow::bail!("`part({field:?}, without = ...)`: {path:?} is no path below the field");
        }
        Ok(PartField {
            fields: vec![field],
            without: without.items,
        })
    }

    /// A field of the state that one of several parts is, each its own
    /// value: `by_part({"dflash": a, "dflash2": b})`, the parts `parts`
    /// declares the field, one `exclusive` group's. Where one is served the
    /// field is its value: two variants of one drafter, say, each its own
    /// widths under one name.
    fn by_part<'v>(
        #[starlark(require = pos)] members: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let entries = dict_entries(members).ok_or_else(|| {
            anyhow::anyhow!(
                "`by_part(...)` maps each part's name to its value, not {}",
                members.get_type()
            )
        })?;
        if entries.is_empty() {
            anyhow::bail!("`by_part(...)` names a part at least");
        }
        let mut named = Vec::new();
        for (part, value) in entries {
            let Some(part) = part.unpack_str() else {
                anyhow::bail!("`by_part(...)`: a part's name is a string, not {part}");
            };
            if by_part_members(value).is_some() {
                anyhow::bail!("`by_part(...)`: the part `{part}`'s value is no `by_part`");
            }
            named.push((part.to_string(), value));
        }
        Ok(alloc_by_part(heap, named))
    }

    /// A value that is `value` where the part `part` is not served and
    /// `None` where it is: what a model holds only without that part (a
    /// layer's adapter, say, that its audio part does without). Anywhere
    /// in the state; decided where the parts are cut.
    fn unless_part<'v>(
        #[starlark(require = pos)] part: String,
        #[starlark(require = pos)] value: Value<'v>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        if unless_part_of(value).is_some() {
            anyhow::bail!("`unless_part({part:?}, ...)`: its value is no `unless_part`");
        }
        Ok(heap.alloc(UnlessPart {
            part: heap.alloc(part),
            value,
        }))
    }
}

/// A field of the state that one of several parts is, each part its own
/// value (`by_part({"dflash": ..., "dflash2": ...})`): where a part is
/// served, the field is that part's value; where none is, `None`. While the
/// reads are probed, each part's value is reached by `b.variant(field, part)`.
#[derive(Debug, Clone, ProvidesStaticType, Trace, NoSerialize, Allocative, Coerce)]
#[repr(C)]
pub(crate) struct ByPartGen<V> {
    /// Each part's value, by the part's name: a dict.
    pub(crate) members: V,
}

impl<V: fmt::Display> fmt::Display for ByPartGen<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "by_part({})", self.members)
    }
}

impl<'v> Freeze for ByPartGen<Value<'v>> {
    type Frozen = ByPartGen<FrozenValue>;
    fn freeze(self, freezer: &Freezer) -> FreezeResult<Self::Frozen> {
        Ok(ByPartGen {
            members: self.members.freeze(freezer)?,
        })
    }
}

starlark_complex_value!(pub(crate) ByPart);

#[starlark_value(type = "by_part")]
impl<'v, V: ValueLike<'v>> StarlarkValue<'v> for ByPartGen<V> where Self: ProvidesStaticType<'v> {}

/// Each part's value `v` holds, by the part's name, if `v` is a `by_part`.
pub(crate) fn by_part_members<'v>(v: Value<'v>) -> Option<Vec<(String, Value<'v>)>> {
    // Frozen or not: a complex value's `from_value` reads both.
    let members = ByPart::from_value(v)?.members;
    Some(
        dict_entries(members)?
            .into_iter()
            .map(|(k, v)| (k.unpack_str().unwrap_or_default().to_string(), v))
            .collect(),
    )
}

/// A `by_part` of `members`, each part's value its own.
pub(crate) fn alloc_by_part<'v>(heap: Heap<'v>, members: Vec<(String, Value<'v>)>) -> Value<'v> {
    let members = heap.alloc(AllocDict(
        members.into_iter().map(|(k, v)| (heap.alloc(k), v)),
    ));
    heap.alloc(ByPart { members })
}

/// A value the state holds only where the part `part` is not served
/// (`unless_part("audio", ...)`): `None` where it is.
#[derive(Debug, Clone, ProvidesStaticType, Trace, NoSerialize, Allocative, Coerce)]
#[repr(C)]
pub(crate) struct UnlessPartGen<V> {
    /// The part's name: a string.
    pub(crate) part: V,
    pub(crate) value: V,
}

impl<V: fmt::Display> fmt::Display for UnlessPartGen<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unless_part({}, {})", self.part, self.value)
    }
}

impl<'v> Freeze for UnlessPartGen<Value<'v>> {
    type Frozen = UnlessPartGen<FrozenValue>;
    fn freeze(self, freezer: &Freezer) -> FreezeResult<Self::Frozen> {
        Ok(UnlessPartGen {
            part: self.part.freeze(freezer)?,
            value: self.value.freeze(freezer)?,
        })
    }
}

starlark_complex_value!(pub(crate) UnlessPart);

#[starlark_value(type = "unless_part")]
impl<'v, V: ValueLike<'v>> StarlarkValue<'v> for UnlessPartGen<V> where Self: ProvidesStaticType<'v> {}

/// The part `v` is held without, and its value, if `v` is an `unless_part`.
pub(crate) fn unless_part_of<'v>(v: Value<'v>) -> Option<(String, Value<'v>)> {
    let u = UnlessPart::from_value(v)?;
    Some((u.part.unpack_str().unwrap_or_default().to_string(), u.value))
}

/// The parts the `unless_part`s below `value` name.
fn unless_parts(value: Value<'_>, out: &mut BTreeSet<String>) {
    if let Some((part, v)) = unless_part_of(value) {
        out.insert(part);
        unless_parts(v, out);
    } else if let Some(m) = crate::star::module::Module::from_value(value) {
        unless_parts(m.state, out);
    } else if let Some(members) = by_part_members(value) {
        members.into_iter().for_each(|(_, v)| unless_parts(v, out));
    } else if let Some(s) = starlark::values::structs::StructRef::from_value(value) {
        s.iter().for_each(|(_, v)| unless_parts(v, out));
    } else if let Some(l) = ListRef::from_value(value) {
        l.iter().for_each(|v| unless_parts(v, out));
    }
}

/// `value` with each `unless_part` below it decided: its value where
/// `served` does not name its part, `None` where it does; with no `served`
/// (the reads probed, every part's names noted), its value.
fn unless_decided<'v>(
    value: Value<'v>,
    served: Option<&BTreeSet<String>>,
    heap: Heap<'v>,
) -> Value<'v> {
    let mut found = BTreeSet::new();
    unless_parts(value, &mut found);
    if found.is_empty() {
        return value;
    }
    decide(value, served, heap)
}

fn decide<'v>(value: Value<'v>, served: Option<&BTreeSet<String>>, heap: Heap<'v>) -> Value<'v> {
    if let Some((part, v)) = unless_part_of(value) {
        return if served.is_some_and(|s| s.contains(&part)) {
            Value::new_none()
        } else {
            decide(v, served, heap)
        };
    }
    if let Some(m) = crate::star::module::Module::from_value(value) {
        return heap.alloc(crate::star::module::Module {
            state: decide(m.state, served, heap),
            forward: m.forward,
            spec: m.spec,
            primary: m.primary,
        });
    }
    if let Some(members) = by_part_members(value) {
        let members = members
            .into_iter()
            .map(|(part, v)| (part, decide(v, served, heap)))
            .collect();
        return alloc_by_part(heap, members);
    }
    if let Some(s) = starlark::values::structs::StructRef::from_value(value) {
        let fields: Vec<(String, Value<'v>)> = s
            .iter()
            .map(|(k, v)| (k.as_str().to_string(), decide(v, served, heap)))
            .collect();
        return heap.alloc(starlark::values::structs::AllocStruct(fields));
    }
    if let Some(l) = ListRef::from_value(value) {
        let items: Vec<Value<'v>> = l.iter().map(|v| decide(v, served, heap)).collect();
        return heap.alloc(items);
    }
    value
}

/// A part's place in the state: its fields (one, but for a part whose
/// weights hang under several, cut and probed together), and the paths
/// below its one field that are `None` where it is served.
#[derive(Debug, Clone, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct PartField {
    pub(crate) fields: Vec<String>,
    pub(crate) without: Vec<String>,
}

impl PartField {
    /// Whether `field` is one of the part's.
    fn is(&self, field: &str) -> bool {
        self.fields.iter().any(|f| f == field)
    }

    /// A field of the part and one of `other`'s that overlap, the one the
    /// other or below it (`vlm` and `vlm.tower`), if any.
    fn overlapping<'a>(&'a self, other: &'a PartField) -> Option<(&'a str, &'a str)> {
        self.fields.iter().find_map(|f| {
            other
                .fields
                .iter()
                .find(|g| within(f, g) || within(g, f))
                .map(|g| (f.as_str(), g.as_str()))
        })
    }
}

/// Whether the path `inner` (`vlm.tower`) is `outer` (`vlm`) or below it.
fn within(inner: &str, outer: &str) -> bool {
    inner == outer
        || inner
            .strip_prefix(outer)
            .is_some_and(|rest| rest.starts_with('.'))
}

/// The steps of the path `field` (`vlm.tower`): the field of the state and
/// each below it.
fn steps(field: &str) -> Vec<&str> {
    field.split('.').collect()
}

starlark_simple_value!(PartField);

impl fmt::Display for PartField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.fields.as_slice() {
            [field] => write!(f, "part({field:?}, without = {:?})", self.without),
            fields => write!(f, "{fields:?}"),
        }
    }
}

#[starlark_value(type = "part")]
impl<'v> StarlarkValue<'v> for PartField {}

/// The parts a model declares, and the groups of them served one at most.
#[derive(Debug, Clone, Default)]
struct Declared {
    parts: BTreeMap<String, PartField>,
    exclusive: Vec<Vec<String>>,
}

impl Declared {
    /// What `program(..., parts = parts, exclusive = exclusive)` declares:
    /// each part a field's name or a `part(...)`; each group's parts
    /// declared, each in one group at most; a field two parts share, theirs
    /// only where one group holds both.
    fn of(parts: Value<'_>, exclusive: Value<'_>) -> anyhow::Result<Declared> {
        let entries = dict_entries(parts).ok_or_else(|| {
            anyhow::anyhow!(
                "`program(..., parts = ...)` maps each part's name to the field of the state it is \
                 (`{{\"vision\": \"tower\"}}`), not {}",
                parts.get_type()
            )
        })?;
        let mut declared = Declared::default();
        for (name, value) in entries {
            let Some(name) = name.unpack_str() else {
                anyhow::bail!("`program(..., parts = ...)`: a part's name is a string, not {name}");
            };
            // A list of fields' names: a part whose weights hang under
            // several fields of the state, cut and probed together.
            let listed = ListRef::from_value(value).map(|l| {
                l.iter()
                    .map(|v| v.unpack_str().map(str::to_string))
                    .collect::<Option<Vec<String>>>()
            });
            let field = match (
                value.unpack_str(),
                value.downcast_ref::<PartField>(),
                listed,
            ) {
                (Some(field), _, _) => PartField {
                    fields: vec![field.to_string()],
                    without: Vec::new(),
                },
                (None, Some(part), _) => part.clone(),
                (None, None, Some(Some(fields))) => {
                    let twice = fields
                        .iter()
                        .enumerate()
                        .find(|(at, f)| fields[..*at].contains(f));
                    if fields.len() < 2 || twice.is_some() {
                        anyhow::bail!(
                            "`program(..., parts = ...)`: the part `{name}` lists two fields or \
                             more, each once, not {value}"
                        );
                    }
                    PartField {
                        fields,
                        without: Vec::new(),
                    }
                }
                (None, None, _) => anyhow::bail!(
                    "`program(..., parts = ...)`: the part `{name}` is a field's name, a list of \
                     fields' names or a `part(...)`, not {value}"
                ),
            };
            if let Some(stray) = field
                .fields
                .iter()
                .find(|f| f.split('.').any(str::is_empty))
            {
                anyhow::bail!(
                    "`program(..., parts = ...)`: the part `{name}` is {stray:?}, no path of the \
                     state's fields"
                );
            }
            declared.parts.insert(name.to_string(), field);
        }
        let not_groups = || {
            anyhow::anyhow!(
                "`program(..., exclusive = ...)` lists groups of parts' names \
                 (`[[\"mtp\", \"eagle\"]]`), not {exclusive}"
            )
        };
        let groups = ListRef::from_value(exclusive).ok_or_else(not_groups)?;
        for group in groups.iter() {
            let members: Vec<String> = ListRef::from_value(group)
                .and_then(|l| {
                    l.iter()
                        .map(|v| v.unpack_str().map(str::to_string))
                        .collect()
                })
                .ok_or_else(not_groups)?;
            // A group of one is a program's one drafter, as its arguments
            // name it.
            if members.is_empty() {
                anyhow::bail!(
                    "`program(..., exclusive = ...)`: a group holds a part or more, not {group}"
                );
            }
            for (at, member) in members.iter().enumerate() {
                if !declared.parts.contains_key(member) {
                    anyhow::bail!(
                        "`program(..., exclusive = ...)`: `{member}` is no part `parts` names"
                    );
                }
                if members[..at].contains(member) || declared.group_of(member).is_some() {
                    anyhow::bail!(
                        "`program(..., exclusive = ...)`: the part `{member}` is in one group at most, \
                         once"
                    );
                }
            }
            declared.exclusive.push(members);
        }
        for (a, pa) in &declared.parts {
            for (b, pb) in &declared.parts {
                let together =
                    declared.group_of(a).is_some() && declared.group_of(a) == declared.group_of(b);
                let shared = pa.overlapping(pb);
                match (a < b, shared, together) {
                    (true, Some((fa, fb)), false) if fa == fb => anyhow::bail!(
                        "`program(..., parts = ...)`: the parts `{a}` and `{b}` are both the field \
                         `{fa}`; parts share a field only in one `exclusive` group, never \
                         served together"
                    ),
                    (true, Some((fa, fb)), false) => anyhow::bail!(
                        "`program(..., parts = ...)`: the part `{a}` is `{fa}` and `{b}` is `{fb}`, \
                         the one within the other; parts overlap only in one `exclusive` group, \
                         never served together"
                    ),
                    _ => {}
                }
                if a < b && shared.is_some() && (pa.fields.len() > 1 || pb.fields.len() > 1) {
                    anyhow::bail!(
                        "`program(..., parts = ...)`: the parts `{a}` and `{b}` share a field, and \
                         one of them is several: parts that share a field are each that field"
                    );
                }
            }
        }
        Ok(declared)
    }

    /// Whether each `by_part` of `state` is one of its fields, its parts
    /// those `parts` declares the field: every one of them, no other.
    fn check_by_part(&self, state: Value<'_>) -> anyhow::Result<()> {
        let fields = starlark::values::structs::StructRef::from_value(state);
        let mut top = BTreeSet::new();
        for (field, value) in fields.iter().flat_map(|s| s.iter()) {
            let Some(members) = by_part_members(value) else {
                continue;
            };
            let field = field.as_str();
            top.insert(field.to_string());
            let stated: BTreeSet<&str> = members.iter().map(|(p, _)| p.as_str()).collect();
            let declared: BTreeSet<&str> = self
                .parts
                .iter()
                .filter(|(_, place)| place.is(field))
                .map(|(part, _)| part.as_str())
                .collect();
            if stated != declared {
                anyhow::bail!(
                    "`program(...)`: the field `{field}` is `by_part` of {stated:?}, and `parts` \
                     declares {declared:?} the field: a `by_part` holds the value of each part \
                     that is its field, and of no other"
                );
            }
            if let Some((part, _)) = self
                .parts
                .iter()
                .find(|(_, place)| place.is(field) && !place.without.is_empty())
            {
                anyhow::bail!(
                    "`program(...)`: the part `{part}` is `{field}` without some of it, and \
                     `{field}` is `by_part`: each part's value is its own already"
                );
            }
        }
        // A `by_part` is a field of the state, nowhere below.
        fn nested(value: Value<'_>, depth: usize) -> bool {
            if depth != 1 && by_part_members(value).is_some() {
                return true;
            }
            if let Some(m) = crate::star::module::Module::from_value(value) {
                return nested(m.state, depth + 1);
            }
            if let Some(members) = by_part_members(value) {
                return members.iter().any(|(_, v)| nested(*v, depth + 1));
            }
            if let Some(s) = starlark::values::structs::StructRef::from_value(value) {
                return s.iter().any(|(_, v)| nested(v, depth + 1));
            }
            if let Some(l) = ListRef::from_value(value) {
                return l.iter().any(|v| nested(v, depth + 1));
            }
            false
        }
        if nested(state, 0) {
            anyhow::bail!("`program(...)`: a `by_part` is a field of the state, not below one");
        }
        Ok(())
    }

    /// The `exclusive` group `part` is in, if any.
    fn group_of(&self, part: &str) -> Option<&Vec<String>> {
        self.exclusive.iter().find(|g| g.iter().any(|m| m == part))
    }
}

/// A program: its entry and every file it loads, each evaluated once, and
/// the model its entry's `def model(...)` returns.
pub struct Program {
    source: Source,
    entry: String,
    /// The arguments its entry's `model(...)` is called with.
    args: Args,
    /// Those arguments over the literal defaults of its `def model(...)`:
    /// what the program was built with, an importer's `m.args`.
    built: Args,
    /// The `checkpoints(b, s, m)` of the importer that reads a release onto
    /// it ([`importer_at`]), where there is one.
    importer: Option<OwnedFrozenValue>,
    /// The file that importer was read from.
    importer_file: Option<std::path::PathBuf>,
    /// Whether its entry's `model(...)` takes a `kv_dtype`.
    takes_kv: bool,
    modules: BTreeMap<String, FrozenModule>,
    order: Vec<String>,
    model: OwnedFrozenValue,
    tokenizers: BTreeMap<String, (TokenizerSpec, Vec<String>)>,
    /// The checkpoint's files its import reads, where it names them.
    files: Option<Vec<String>>,
    parts: PartReads,
    /// Each part's place in the state, and the groups served one at most.
    declared: Declared,
    /// The parts whose field holds no weight (a drafter's rows alone):
    /// served whatever a checkpoint holds.
    weightless: BTreeSet<String>,
    /// The group each weight declared in one (`linear(..., group = ...)`)
    /// is in, by the weight's path: what a deployment's `act` knob names.
    groups: BTreeMap<String, String>,
    /// The leaf weights stating no dtype, by path: those a deployment's
    /// precisions hold.
    /// The fields of the state that are `by_part`.
    by_part: BTreeSet<String>,
    unstated: BTreeSet<String>,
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

/// How much of a model a checkpoint holds ([`Program::held_of`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Holding {
    /// Its weights belonging to no part that the checkpoint holds a tensor
    /// of, none told to be of another shape.
    pub held: usize,
    /// Its weights belonging to no part.
    pub weights: usize,
    /// The first of them not held, and why.
    pub missed: Option<String>,
}

/// How a program fares over a checkpoint, as far as its first reads tell
/// ([`Program::fits`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fit {
    /// No format the model lists reads the checkpoint.
    Foreign,
    /// It needs a tensor the checkpoint lacks or holds at another shape.
    Misfit(String),
    /// Nothing so far: whether it reads the whole is its import's to tell.
    Likely,
}

/// Programs opened over one source, the library files they load (`lib/`)
/// evaluated once for all of them.
pub struct Shelf {
    source: Source,
    importers: Vec<std::path::PathBuf>,
    library: crate::star::package::Evaluated,
}

impl Shelf {
    #[must_use]
    pub fn over(source: Source) -> Shelf {
        Shelf {
            source,
            importers: Vec::new(),
            library: crate::star::package::Evaluated::default(),
        }
    }

    /// This shelf, each program's importer looked for in `importers`, the
    /// first directory holding one ([`Program::open_with_importers`]).
    #[must_use]
    pub fn with_importers(mut self, importers: Vec<std::path::PathBuf>) -> Shelf {
        self.importers = importers;
        self
    }

    /// [`Program::open`].
    pub fn open(&mut self, entry: &str) -> anyhow::Result<Program> {
        self.open_with_args(entry, &Args::new())
    }

    /// [`Program::open_with_args`].
    pub fn open_with_args(&mut self, entry: &str, args: &Args) -> anyhow::Result<Program> {
        Program::opened(
            &self.source,
            entry,
            args,
            Importers::In(&self.importers),
            &mut self.library,
        )
    }
}

impl Program {
    /// The program whose entry is the file at `entry` under `source`, opened
    /// with no arguments.
    pub fn open(source: &Source, entry: &str) -> anyhow::Result<Program> {
        Program::open_with_args(source, entry, &Args::new())
    }

    /// The program whose entry is the file at `entry` under `source`, its
    /// `def model(...)` called with `args` as keyword arguments: a config's
    /// `[model] args`, a command line's `-a key=value`.
    pub fn open_with_args(source: &Source, entry: &str, args: &Args) -> anyhow::Result<Program> {
        Program::opened(
            source,
            entry,
            args,
            Importers::In(&[]),
            &mut crate::star::package::Evaluated::default(),
        )
    }

    /// [`Program::open_with_args`], a release read onto it by `<entry's
    /// stem>.poem` in the first of the directories `importers` holding one,
    /// whatever `source` holds: for an entry held in memory, which has no
    /// importer beside it.
    pub fn open_with_importers(
        source: &Source,
        entry: &str,
        args: &Args,
        importers: &[std::path::PathBuf],
    ) -> anyhow::Result<Program> {
        Program::opened(
            source,
            entry,
            args,
            Importers::In(importers),
            &mut crate::star::package::Evaluated::default(),
        )
    }

    /// [`Program::open_with_args`], a release read onto it by the importer
    /// at `importer` (its `checkpoints(b, s, m)`), whatever importer the
    /// entry's directory holds.
    pub fn open_with_importer(
        source: &Source,
        entry: &str,
        args: &Args,
        importer: &std::path::Path,
    ) -> anyhow::Result<Program> {
        Program::opened(
            source,
            entry,
            args,
            Importers::File(importer),
            &mut crate::star::package::Evaluated::default(),
        )
    }

    /// [`Program::open_with_args`], the library files `library` holds
    /// evaluated already not evaluated again, and those it lacks left in it;
    /// its importer looked for in `importers` where any is given.
    fn opened(
        source: &Source,
        entry: &str,
        args: &Args,
        importers: Importers<'_>,
        library: &mut crate::star::package::Evaluated,
    ) -> anyhow::Result<Program> {
        let key = source.resolve(None, entry)?;
        let text = source.read(&key)?;
        let ast =
            starlark::syntax::AstModule::parse(&key, text, &starlark::syntax::Dialect::Extended)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        let parameters = crate::star::package::entry_parameters(&ast);
        let mut built = crate::star::package::entry_defaults(&ast);
        for (name, arg) in args.iter() {
            built.set(name, arg.clone());
        }
        let called = parameters.is_some();
        let takes_kv = parameters.is_some_and(|p| p.iter().any(|p| p == KV_DTYPE));
        if !called {
            anyhow::bail!(
                "`{key}` defines no `model` its arguments call: a program's entry defines \
                 `def model(...)`, each parameter with a default"
            );
        }
        // Read once to check it and name its tokenizers, the dtypes a
        // deployment states not known yet: a trace reads it again with them.
        let (modules, order, model) = match importers {
            // Its files are the ones it holds, whatever its arguments.
            Importers::Of(held) => {
                let knobs = Knobs::default();
                let _held = Held::set(&knobs);
                let kv = knobs.kv.unwrap_or(Dtype::Bf16);
                let model = called_model(&held.modules[&key], &key, args, kv)?;
                (held.modules.clone(), held.order.clone(), model)
            }
            _ => evaluate(source, &key, args, &Knobs::default(), library)?,
        };
        let importer_file = match importers {
            Importers::Of(held) => held.importer_file.clone(),
            Importers::In([]) => importer_at(source, &key),
            Importers::In(dirs) => dirs.iter().find_map(|dir| importer_in(dir, &key)),
            Importers::File(file) => Some(file.to_path_buf()),
        };
        let importer = match (importers, importer_file.as_deref()) {
            (Importers::Of(held), _) => held.importer.clone(),
            (_, Some(file)) => Some(imported_by(file, source)?),
            (_, None) => None,
        };
        let (tokenizers, read, files) = stated_of(&key, &model, &built, importer.as_ref(), None)?;
        let mut parts = PartReads::new();
        let declared = declared_parts(&model);
        let state = model_of(&model).state.to_value();
        for (part, place) in &declared.parts {
            for field in &place.fields {
                if below(state, &steps(field)).is_none() {
                    anyhow::bail!(
                        "`{key}`: the part `{part}` is the field `{field}`, which the model's \
                         state has not; a part is the field of the state its weights hang under"
                    );
                }
            }
            // `without` is stated of a `part(field, ...)`: one field.
            let field = &place.fields[0];
            for path in &place.without {
                let at: Vec<&str> = steps(field).into_iter().chain(path.split('.')).collect();
                if below(state, &at).is_none() {
                    anyhow::bail!(
                        "`{key}`: the part `{part}` is `{field}` without `{path}`, which is no \
                         field below `{field}`"
                    );
                }
            }
            let names = read.get(part).cloned().unwrap_or_default();
            parts.insert(part.clone(), names);
        }
        let mut unless = BTreeSet::new();
        unless_parts(state, &mut unless);
        if let Some(stray) = unless.iter().find(|p| !declared.parts.contains_key(*p)) {
            anyhow::bail!(
                "`{key}`: an `unless_part` names the part `{stray}`, which the model declares \
                 not; its `parts` name each part a value is held without"
            );
        }
        let weightless = declared
            .parts
            .iter()
            .filter(|(_, place)| {
                place
                    .fields
                    .iter()
                    .all(|f| below(state, &steps(f)).is_some_and(weightless))
            })
            .map(|(part, _)| part.clone())
            .collect();
        let mut declared_leaves = Vec::new();
        leaves(state, "", &mut declared_leaves);
        let mut groups = BTreeMap::new();
        for (path, leaf) in &declared_leaves {
            let Some(group) = &leaf.group else { continue };
            match groups.insert(path.clone(), group.clone()) {
                Some(other) if other != *group => anyhow::bail!(
                    "`{key}`: `{path}` is declared in the groups `{other}` and `{group}`; a \
                     weight one `by_part` field's parts each hold is in one group"
                ),
                _ => {}
            }
        }
        let shared: BTreeMap<&String, BTreeSet<Option<&String>>> =
            declared_leaves
                .iter()
                .fold(BTreeMap::new(), |mut m, (path, leaf)| {
                    m.entry(path).or_default().insert(leaf.group.as_ref());
                    m
                });
        if let Some((path, _)) = shared.iter().find(|(_, g)| g.len() > 1) {
            anyhow::bail!(
                "`{key}`: `{path}` is in a group in one part's value of its `by_part` field and \
                 in none in another's; a weight the parts each hold is in one group"
            );
        }
        let unstated = declared_leaves
            .iter()
            .filter(|(_, leaf)| leaf.dtype.is_none())
            .map(|(path, _)| path.clone())
            .collect();
        let by_part = starlark::values::structs::StructRef::from_value(state)
            .map(|s| {
                s.iter()
                    .filter(|(_, v)| by_part_members(*v).is_some())
                    .map(|(k, _)| k.as_str().to_string())
                    .collect()
            })
            .unwrap_or_default();
        let frozen = model_of(&model);
        if let Acts::ByGroup(by) = acts_of(frozen.acts.to_value())? {
            let declared: BTreeSet<&String> = groups.values().collect();
            if let Some(unknown) = by.keys().find(|g| !declared.contains(g)) {
                anyhow::bail!(
                    "`{key}`: `program(..., acts = ...)` names the group `{unknown}`, and the model \
                     declares {declared:?}"
                );
            }
        }
        let media = declared_media(&model);
        // Of an in-memory source, the files it is made of alone.
        let source = match source {
            Source::Files(files) => Source::Files(
                files
                    .iter()
                    .filter(|(file, _)| order.contains(file))
                    .map(|(file, text)| (file.clone(), text.clone()))
                    .collect(),
            ),
            dir => dir.clone(),
        };
        Ok(Program {
            source,
            entry: key,
            args: args.clone(),
            built,
            importer,
            importer_file,
            takes_kv,
            modules,
            order,
            model,
            tokenizers,
            files,
            parts,
            declared,
            weightless,
            groups,
            unstated,
            by_part,
            media,
        })
    }

    /// The entry's path under its source's root.
    #[must_use]
    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// The arguments the entry's `model(...)` was called with.
    #[must_use]
    pub fn args(&self) -> &Args {
        &self.args
    }

    /// The value its entry's argument `key` has: the one it was called with,
    /// else its default.
    #[must_use]
    pub fn argument(&self, key: &str) -> Option<&crate::Arg> {
        self.built.get(key)
    }

    /// Every argument its entry was built with, each the one it was called
    /// with, else its default.
    pub fn arguments(&self) -> impl Iterator<Item = (&str, &crate::Arg)> {
        self.built.iter()
    }

    /// The arguments the entry is called with under `knobs`: its own, and,
    /// where it takes a `kv_dtype` its arguments do not state, the dtype
    /// `knobs` keep the kv at, by its word (`"e4m3"`), as a command line's
    /// `-a kv_dtype=e4m3` states it.
    fn args_under(&self, knobs: &Knobs) -> Args {
        match knobs.kv {
            Some(kv) if self.takes_kv && self.args.get(KV_DTYPE).is_none() => {
                self.args.clone().with_kv(kv)
            }
            _ => self.args.clone(),
        }
    }

    /// What names the program: its entry, and its arguments where it has
    /// any (`qwen35.poem size=4b layers=2`).
    #[must_use]
    pub fn identity(&self) -> String {
        if self.args.is_empty() {
            self.entry.clone()
        } else {
            format!("{} {}", self.entry, self.args)
        }
    }

    /// Every file of the program, by its path under the root, as each was
    /// evaluated: once each, the entry last.
    pub fn files(&self) -> impl Iterator<Item = &str> {
        self.order.iter().map(String::as_str)
    }

    /// A digest of every file of the program (the files it loads among
    /// them), each by its path, and of its arguments where it has any: what
    /// an artifact records of what serves it.
    pub fn digest(&self) -> anyhow::Result<String> {
        let mut hasher = blake3::Hasher::new();
        for file in &self.order {
            hasher.update(&[0]);
            hasher.update(file.as_bytes());
            hasher.update(&[0]);
            hasher.update(self.source.read(file)?.as_bytes());
        }
        if !self.args.is_empty() {
            hasher.update(&[1]);
            hasher.update(self.args.to_string().as_bytes());
        }
        Ok(hasher.finalize().to_hex().to_string())
    }

    /// The parts whose field holds no weight (a drafter's rows alone),
    /// served whatever a checkpoint holds.
    #[must_use]
    pub fn weightless(&self) -> &BTreeSet<String> {
        &self.weightless
    }

    /// The model's depth: the length of its state's `layers`, where its
    /// state holds a list so named.
    #[must_use]
    pub fn depth(&self) -> Option<u32> {
        let model = self.frozen_model();
        let state = starlark::values::structs::StructRef::from_value(model.state.to_value())?;
        let (_, layers) = state.iter().find(|(k, _)| k.as_str() == "layers")?;
        let n = starlark::values::list::ListRef::from_value(layers)?.len();
        u32::try_from(n).ok()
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

    /// The sizes the entry's family states: its top-level `SIZES` dict's
    /// keys, in its order, each what `-a size=...` names; none where it binds
    /// no such dict (an entry of one size, or none).
    #[must_use]
    pub fn sizes(&self) -> Vec<String> {
        self.top_dict("SIZES", |key, _| Some(key))
    }

    /// Whether its arguments say which of its family's sizes it is.
    #[must_use]
    pub fn names_size(&self) -> bool {
        self.args.get("size").is_some()
    }

    /// The arguments of the entry that follow the checkpoint, each with the
    /// values it is tried at in turn, the first that reads the checkpoint
    /// taken where none is stated: its top-level `FORMS` dict
    /// (`{"packed": [True, False]}`).
    #[must_use]
    pub fn forms(&self) -> Vec<(String, Vec<crate::Arg>)> {
        self.top_dict("FORMS", |key, values| {
            let values = starlark::values::list::ListRef::from_value(values)?;
            let read = |v: Value<'_>| match (v.unpack_bool(), v.unpack_str(), v.unpack_i32()) {
                (Some(b), ..) => Some(crate::Arg::Bool(b)),
                (_, Some(s), _) => Some(crate::Arg::Str(s.to_string())),
                (.., n) => Some(crate::Arg::Int(n?.into())),
            };
            Some((key, values.iter().filter_map(read).collect()))
        })
    }

    /// What `read` makes of each entry of the dict the entry binds `name` to
    /// at its top, in its order; none where it binds no such dict.
    fn top_dict<T>(&self, name: &str, read: impl Fn(String, Value<'_>) -> Option<T>) -> Vec<T> {
        let Some(bound) = self
            .modules
            .get(&self.entry)
            .filter(|m| m.names().any(|n| n.as_str() == name))
            .and_then(|m| m.get(name).ok())
        else {
            return Vec::new();
        };
        starlark::values::dict::DictRef::from_value(bound.value())
            .map(|d| {
                d.iter()
                    .filter_map(|(k, v)| read(k.unpack_str()?.to_string(), v))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The program its entry makes of `args` in place of its own, read by
    /// its importer.
    pub fn with_args(&self, args: &Args) -> anyhow::Result<Program> {
        Program::opened(
            &self.source,
            &self.entry,
            args,
            Importers::Of(self),
            &mut crate::star::package::Evaluated::default(),
        )
    }

    /// The checkpoint's files its import reads (`b.read_files([...])` in
    /// `checkpoints`), each relative to the checkpoint's directory: none
    /// beside them is read. `None` where it names none: every container of
    /// the directory is.
    #[must_use]
    pub fn checkpoint_files(&self) -> Option<&[String]> {
        self.files.as_deref()
    }

    /// The model's tokenizers: each field of its state that holds one, by the
    /// field's name, with the paths `checkpoints(b, s)` reads it from (none
    /// when it states none, so the checkpoint's source must be given apart).
    #[must_use]
    pub fn tokenizers(&self) -> &BTreeMap<String, (TokenizerSpec, Vec<String>)> {
        &self.tokenizers
    }

    /// The quantization of the activations each group of weights reads,
    /// served as `precisions` (as stored) holds them: that of the dtypes the
    /// model states it computes over (`program(..., acts = ...)`), for every
    /// group or for that one, where a weight of the group is held at one. A
    /// member whose dtype forms no acted pair with it (a release's bf16
    /// projection beside FP8 ones) reads its activations as they are, as a
    /// group's `act` knob leaves it. Refused where the group's weights tell
    /// no one quantization: two dtypes stated over different ones, or a
    /// dtype the model does not state that would take the group's too. A
    /// deployment's `act` knob, where given, is that instead.
    pub fn stored_acts(
        &self,
        precisions: &BTreeMap<String, crate::Precision>,
    ) -> anyhow::Result<BTreeMap<String, poem_ir::ActQuant>> {
        let acts = acts_of(self.frozen_model().acts.to_value())?;
        // Each group's dtypes, and one weight held at each.
        let mut by_group: BTreeMap<&str, Vec<(Dtype, &str)>> = BTreeMap::new();
        for (name, group) in &self.groups {
            if let Some(p) = precisions.get(name) {
                let dtypes = by_group.entry(group).or_default();
                if dtypes.iter().all(|(d, _)| *d != p.dtype) {
                    dtypes.push((p.dtype, name));
                }
            }
        }
        let mut stated = BTreeMap::new();
        for (group, dtypes) in by_group {
            let of = |dtype: Dtype| {
                acts.of(group)
                    .iter()
                    .find_map(|(d, act)| (*d == dtype).then_some(*act))
            };
            let Some((first, act)) = dtypes.iter().find_map(|(d, _)| of(*d).map(|act| (*d, act)))
            else {
                continue;
            };
            let apart = dtypes.iter().find(|(d, _)| match of(*d) {
                Some(other) => other != act,
                None => crate::Precision::pairs(*d, act),
            });
            if let Some((other, _)) = apart {
                let held: Vec<String> = dtypes
                    .iter()
                    .map(|(d, name)| format!("`{name}` {d:?}"))
                    .collect();
                anyhow::bail!(
                    "`{}`: the group `{group}` holds {}, and quantizes its activations one way: \
                     the model states {act:?} over {first:?}, and {} over {other:?}",
                    self.entry,
                    held.join(", "),
                    of(*other).map_or("nothing".to_string(), |act| format!("{act:?}")),
                );
            }
            stated.insert(group.to_string(), act);
        }
        Ok(stated)
    }

    /// What the model publishes of itself to its guests (`program(..., meta =
    /// ...)`), as JSON: `{}` where it states nothing.
    #[must_use]
    pub fn meta(&self) -> String {
        meta_of(self.frozen_model().meta.to_value()).expect("checked when the model was made")
    }

    /// The kv dtype the model prefers (`program(..., kv = ...)`), if it states one.
    #[must_use]
    pub fn kv(&self) -> Option<Dtype> {
        self.frozen_model()
            .kv
            .to_value()
            .downcast_ref::<DtypeValue>()
            .map(|d| d.0)
    }

    /// The dtype the model's release computes in (`program(..., compute =
    /// ...)`), if it states one.
    #[must_use]
    pub fn compute(&self) -> Option<Dtype> {
        self.frozen_model()
            .compute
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
        self.acted(&knobs)?;
        let dead = self.dead(&knobs)?;
        let served = self.served(&knobs)?;
        let (_, _, model) = evaluate(
            &self.source,
            &self.entry,
            &self.args_under(&knobs),
            &knobs,
            &mut Evaluated::default(),
        )?;
        let policy = self.policy(&model, &knobs)?;
        let _facts = Facts::set(self.facts(&knobs, &policy)?);
        let _held = Held::with(&knobs, policy);
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(&model);
            let (state, forward) = parts_of(model);
            let state = unless_decided(state, Some(&served), heap);
            let state = without(picked(state, &served, heap)?, &dead, heap)?;
            let state = cut(state, knobs.layers, heap)?;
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
            let drafting = drafting_names(m, &drafting_of(model_in(model).drafting.to_value())?);
            let states = crate::star::state::declared(m);
            let _drafting = crate::record::Drafting::hold(drafting);
            let mut traced = crate::star::run::traced_root(name, states, &mut eval, m, platform)?;
            let image = self
                .media(&knobs)
                .into_values()
                .map(|Media::Image(image)| image)
                .next();
            traced.facts.image_block = image.as_ref().map(|image| image.block);
            traced.facts.split_picture_rows = image.as_ref().is_some_and(|image| image.split_rows);
            traced.facts.picture_rows = image.as_ref().and_then(Image::largest_span);
            let meta = self.meta();
            let picture = traced.picture_patch();
            let latent = crate::meta::latent_rows(
                &meta,
                picture.map(|(patch, _)| patch),
                picture.map_or(1, |(_, lanes)| lanes),
            );
            traced.facts.fire_rows = crate::meta::fire_rows(&meta)
                .max(whole_pass(&traced))
                .max(latent.as_ref().map(|latent| latent.most));
            // A still or a clip whose largest pass is past its default:
            // the default a fire top must hold (`Facts::default_pass`); a
            // pass of one size leaves it to `fire_rows`.
            traced.facts.default_rows = latent
                .as_ref()
                .map(|latent| latent.default)
                .filter(|&default| Some(default) < traced.facts.fire_rows);
            traced.facts.default_fire = latent.as_ref().map(|latent| latent.fire);
            traced.facts.cut_rows = latent.map_or(Vec::new(), |latent| latent.cuts);
            traced.facts.picture_ceilings = traced.values.iter().any(|decl| {
                matches!(
                    decl.def,
                    poem_ir::Def::Input(poem_ir::RuntimeInput::PictureEnds)
                )
            });
            unstretched(&self.entry, knobs.yarn)?;
            Ok(traced)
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
    /// (`lowering`).
    pub fn import_lowered(
        &self,
        src: &ztensor::Source,
        platform: Platform,
        knobs: &Knobs,
        lowering: &crate::Lowering,
    ) -> Result<ModelContract, crate::import::Error> {
        self.import_reading(
            src,
            Some(platform),
            knobs,
            lowering,
            self.importer.clone(),
            None,
        )
    }

    /// The canonical artifact `src` (as [`Program::import_canonical`] reads
    /// a release to) loaded on `platform` by `tp` ranks: each weight read by
    /// its own name, or out of the one it is stored joined in (`stored`,
    /// [`Program::import_canonical`]'s), then laid out as `lowering` lays the
    /// deployment's weights (joined, tiled, and cut to each rank's share).
    pub fn import_own(
        &self,
        src: &ztensor::Source,
        platform: Platform,
        knobs: &Knobs,
        lowering: &crate::Lowering,
        stored: &[crate::Join],
        tp: u32,
    ) -> Result<ModelContract, crate::import::Error> {
        self.import_reading(
            src,
            Some(platform),
            knobs,
            lowering,
            None,
            Some((tp, stored)),
        )
    }

    /// Each weight the program declares under `knobs`, served as they state,
    /// by its canonical name at its declared dtype, those `stored` joins as
    /// the one weight they make: what a canonical artifact stores of it.
    pub fn declared_weights(
        &self,
        knobs: &Knobs,
        stored: &[crate::Join],
    ) -> Result<Vec<crate::Weight>, crate::import::Error> {
        struct Declaring;
        impl Drop for Declaring {
            fn drop(&mut self) {
                crate::star::formats::DECLARING.with(|d| *d.borrow_mut() = None);
            }
        }
        crate::star::formats::DECLARING.with(|d| *d.borrow_mut() = Some(Vec::new()));
        let _declaring = Declaring;
        let nothing =
            ztensor::Source::merge(Vec::new()).map_err(|e| crate::import::Error::Illegible {
                name: self.entry.clone(),
                detail: format!("{e:#}"),
            })?;
        self.import_reading(
            &nothing,
            None,
            knobs,
            &crate::Lowering::default(),
            None,
            Some((1, stored)),
        )?;
        Ok(crate::star::formats::DECLARING
            .with(|d| d.borrow_mut().take())
            .unwrap_or_default())
    }

    /// The release `src` read onto the program under `knobs`, each weight by
    /// its canonical name (the path of its field in the state) at the dtype
    /// the program declares it, those `lowering` joins made one: placed for no
    /// platform, cut nowhere, what a load's own lowering then lays out. Read
    /// by the importer at `importer`, else by the entry's own ([`Program::importer`]),
    /// else by the model's own `checkpoints(b, s)`.
    pub fn import_canonical(
        &self,
        src: &ztensor::Source,
        knobs: &Knobs,
        importer: Option<&std::path::Path>,
        lowering: &crate::Lowering,
    ) -> Result<ModelContract, crate::import::Error> {
        let importer = match importer {
            Some(file) => Some(imported_by(file, &self.source).map_err(|e| {
                crate::import::Error::Illegible {
                    name: self.entry.clone(),
                    detail: format!("{e:#}"),
                }
            })?),
            None => self.importer.clone(),
        };
        self.import_reading(src, None, knobs, lowering, importer, None)
    }

    /// Whether anything reads a release onto this program: an importer, or its
    /// model's own `checkpoints(b, s)`.
    #[must_use]
    pub fn reads_releases(&self) -> bool {
        self.importer.is_some() || !self.frozen_model().checkpoints.is_none()
    }

    /// The importer that reads a release onto this program, where there is
    /// one ([`importer_at`]).
    pub fn importer(&self) -> Option<std::path::PathBuf> {
        self.importer_file.clone()
    }

    /// [`Program::import_lowered`], the release read by the importer at
    /// `importer` (its `checkpoints(b, s, m)`, `m` this program's model),
    /// or, with none, by the model's own `checkpoints(b, s)`.
    pub fn import_lowered_by(
        &self,
        src: &ztensor::Source,
        platform: Platform,
        knobs: &Knobs,
        lowering: &crate::Lowering,
        importer: Option<&std::path::Path>,
    ) -> Result<ModelContract, crate::import::Error> {
        let importer = importer
            .map(|file| imported_by(file, &self.source))
            .transpose()
            .map_err(|e| crate::import::Error::Illegible {
                name: self.entry.clone(),
                detail: format!("{e:#}"),
            })?;
        self.import_reading(src, Some(platform), knobs, lowering, importer, None)
    }

    fn import_reading(
        &self,
        src: &ztensor::Source,
        platform: Option<Platform>,
        knobs: &Knobs,
        lowering: &crate::Lowering,
        importer: Option<OwnedFrozenValue>,
        own: Option<(u32, &[crate::Join])>,
    ) -> Result<ModelContract, crate::import::Error> {
        use crate::star::formats;
        let illegible = |detail: String| crate::import::Error::Illegible {
            name: self.entry.clone(),
            detail,
        };
        let failed = |e: anyhow::Error| illegible(format!("{e:#}"));
        crate::import::forget_consulted();
        /// What an import reads while it runs, cleared after.
        struct Reading;
        impl Drop for Reading {
            fn drop(&mut self) {
                formats::JOINS.with(|j| j.borrow_mut().clear());
                formats::TILED.with(|t| t.borrow_mut().clear());
                formats::CUTS.with(|c| c.borrow_mut().clear());
                formats::SOURCE.with(|s| *s.borrow_mut() = None);
                formats::SERVED.with(|s| *s.borrow_mut() = None);
                crate::star::tokenizers::IMPORTING.with(|i| *i.borrow_mut() = None);
            }
        }
        let knobs = self.resolved(knobs);
        self.acted(&knobs).map_err(failed)?;
        let dead = self.dead(&knobs).map_err(failed)?;
        let served = self.served(&knobs).map_err(failed)?;
        let (_, _, model) = evaluate(
            &self.source,
            &self.entry,
            &self.args_under(&knobs),
            &knobs,
            &mut Evaluated::default(),
        )
        .map_err(failed)?;
        let policy = self.policy(&model, &knobs).map_err(failed)?;
        let _facts = Facts::set(self.facts(&knobs, &policy).map_err(failed)?);
        let fields = tokenizer_fields(&model)
            .into_iter()
            .map(|(name, value, _)| (name, value))
            .collect();
        formats::JOINS.with(|j| *j.borrow_mut() = lowering.joins.clone());
        formats::TILED.with(|t| *t.borrow_mut() = lowering.tiled.clone());
        formats::CUTS.with(|c| *c.borrow_mut() = lowering.cuts.clone());
        formats::SOURCE.with(|s| *s.borrow_mut() = Some(formats::Snapshot::of(src)));
        formats::SERVED.with(|s| *s.borrow_mut() = Some(served.clone()));
        crate::star::tokenizers::IMPORTING.with(|i| {
            *i.borrow_mut() = Some(crate::star::tokenizers::Importing {
                fields,
                read: BTreeMap::new(),
                files: None,
            });
        });
        let _reading = Reading;
        let _held = Held::with(&knobs, policy);
        let mut contract = Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(&model);
            let (state, forward) = parts_of(model);
            let state = unless_decided(state, Some(&served), heap);
            let state = picked(state, &served, heap)
                .and_then(|state| without(state, &dead, heap))
                .and_then(|state| cut(state, knobs.layers, heap))
                .map_err(failed)?;
            let checkpoints = match &importer {
                Some(own) => heap.access_owned_frozen_value(own),
                None => checkpoints_of(model),
            };
            if own.is_none() && checkpoints.is_none() {
                return Err(illegible(
                    "the model states no `checkpoints(b, s)` to read a checkpoint by, and no \
                     importer reads one onto it"
                        .to_string(),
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
                crate::star::paths::named(heap, root).map_err(failed)?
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
                let mut built = match platform {
                    Some(platform) => {
                        crate::import::Builder::new(src, own.map_or(1, |(tp, _)| tp), platform)
                    }
                    None => crate::import::Builder::canonical(src),
                }
                .tiling(&tiled);
                for t in &stated {
                    formats::Read::Push(t.clone()).onto(&mut built)?;
                }
                formats::yields_kept(&reads).map_err(illegible)?;
                for read in reads {
                    read.onto(&mut built)?;
                }
                built.build()
            };
            let missed = |e: starlark::Error| match formats::missed() {
                Some(name) => crate::import::Error::Missing(name),
                None => illegible(format!("{e}")),
            };
            if let Some((tp, stored)) = own {
                let mut reads = Vec::new();
                formats::own_reads(named, &mut reads);
                let declaring = formats::DECLARING.with(|d| d.borrow().is_some());
                let joins = if declaring { stored } else { &lowering.joins };
                let mut reads =
                    formats::joined_reads(reads, stored, joins, tp).map_err(illegible)?;
                if declaring {
                    let weights = reads
                        .into_iter()
                        .filter_map(|read| match read {
                            formats::Read::Own(w, _) => Some(w),
                            _ => None,
                        })
                        .collect();
                    formats::DECLARING.with(|d| *d.borrow_mut() = Some(weights));
                    return Ok(ModelContract {
                        alignment: 0,
                        tensors: Vec::new(),
                        groups: Vec::new(),
                        factors: BTreeMap::new(),
                    });
                }
                // A weight whose values the program states is pushed from
                // them (above), not read again as stored.
                reads.retain(|read| match read {
                    formats::Read::Own(w, _) => !stated.iter().any(|t| t.name == w.name),
                    _ => true,
                });
                // The program states each weight whole; a rank reads its share.
                let reads = (reads.into_iter())
                    .map(|read| match read {
                        formats::Read::Own(w, within) => {
                            crate::import::share_of(w, tp).map(|w| formats::Read::Own(w, within))
                        }
                        read => Ok(read),
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(illegible)?;
                return build(reads).map_err(|e| match e {
                    crate::import::Error::Missing(name) => crate::import::Error::Unimported(name),
                    e => e,
                });
            }
            formats::READS.with(|r| r.borrow_mut().clear());
            formats::YIELDED.with(|y| y.borrow_mut().clear());
            formats::missed();
            let b = heap.alloc(formats::ReadsHandle);
            let listed = match importer {
                Some(_) => {
                    let m = with_args(model, &self.built, heap);
                    eval.eval_function(checkpoints, &[b, named, m], &[])
                }
                None => eval.eval_function(checkpoints, &[b, named], &[]),
            }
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
            let listed = Listed::of(listed, heap).map_err(failed)?;
            let eval = std::cell::RefCell::new(eval);
            let formats_read = listed
                .into_iter()
                .map(|format| {
                    let (eval, build, missed, illegible) = (&eval, &build, &missed, &illegible);
                    let said = format.name.clone();
                    let recognizes = format.recognizes;
                    crate::import::format::Format::new(
                        format.name,
                        move |_src| {
                            let mut eval = eval.borrow_mut();
                            let source = heap.alloc(formats::SourceHandle);
                            let held = eval.eval_function(recognizes, &[source], &[]);
                            let held = held.map_err(|e| format!("{e}"))?;
                            held.unpack_bool().ok_or_else(|| {
                                format!("`recognizes` answers {held}, not whether it is one")
                            })
                        },
                        move || {
                            formats::READS.with(|r| r.borrow_mut().clear());
                            formats::YIELDED.with(|y| y.borrow_mut().clear());
                            formats::missed();
                            crate::import::layout::forget_scaled();
                            crate::import::forget_consulted();
                            let b = heap.alloc(formats::ReadsHandle);
                            let named_by = |e: crate::import::Error| match e {
                                crate::import::Error::Illegible { detail, .. } => {
                                    crate::import::Error::Illegible {
                                        name: said.clone(),
                                        detail,
                                    }
                                }
                                other => other,
                            };
                            eval.borrow_mut()
                                .eval_function(format.extra, &[b, named], &[])
                                .map_err(|e| named_by(missed(e)))?;
                            let reads =
                                formats::READS.with(|r| std::mem::take(&mut *r.borrow_mut()));
                            let layouts = layouts_of(
                                &said,
                                format.told,
                                src,
                                &reads,
                                &mut eval.borrow_mut(),
                                heap,
                            )
                            .map_err(|e| named_by(illegible(format!("{e:#}"))))?;
                            crate::import::layout::stating(layouts, || build(reads))
                        },
                    )
                    .stating(format.states)
                })
                .collect();
            crate::import::format::read_one(&self.entry, src, formats_read, self.names_size())
        })?;
        extents_agree(&contract, src).map_err(illegible)?;
        for join in &lowering.joins {
            crate::import::join_read(src, &mut contract, join).map_err(illegible)?;
        }
        crate::import::interleave_rows(&mut contract, &lowering.interleaved).map_err(illegible)?;
        crate::import::offset_zero_points(src, &mut contract);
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

    /// The tensors each weight reads in the format that reads `src`, by the
    /// weight's name; none where no format the model lists reads it.
    fn leaves(&self, src: &ztensor::Source) -> anyhow::Result<crate::star::formats::LeafReads> {
        use crate::star::formats::LEAVES;
        struct Surveyed;
        impl Drop for Surveyed {
            fn drop(&mut self) {
                LEAVES.with(|l| *l.borrow_mut() = None);
            }
        }
        LEAVES.with(|l| *l.borrow_mut() = Some(BTreeMap::new()));
        let surveyed = Surveyed;
        stated_of(
            &self.entry,
            &self.model,
            &self.built,
            self.importer.as_ref(),
            Some(src),
        )?;
        let leaves = LEAVES.with(|l| l.borrow_mut().take()).unwrap_or_default();
        drop(surveyed);
        Ok(leaves)
    }

    /// What each format the model lists states of its checkpoints.
    pub fn states(&self) -> anyhow::Result<Vec<Vec<crate::import::format::Stated>>> {
        let importer = self.importer.as_ref();
        Ok(probe(&self.entry, &self.model, &self.built, importer, None)?.states)
    }

    /// What the program computes and publishes, in one digest: two of one
    /// digest serve a checkpoint alike.
    pub fn serves(&self) -> anyhow::Result<String> {
        let trace = self.trace("", Platform::Cuda, &Knobs::default())?;
        let mut hasher = blake3::Hasher::new();
        let tokenizers: Vec<_> = self
            .tokenizers
            .iter()
            .map(|(n, (spec, _))| (n, spec))
            .collect();
        for part in [format!("{trace:?}"), self.meta(), format!("{tokenizers:?}")] {
            hasher.update(&(part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
        Ok(hasher.finalize().to_hex().to_string())
    }

    /// How many layers the size it is built at states (`layers`, of its
    /// entry's `SIZES`), where it states them.
    #[must_use]
    pub fn layers(&self) -> Option<u64> {
        let Some(crate::Arg::Str(size)) = self.argument("size") else {
            return None;
        };
        let layers = self.top_dict("SIZES", |key, dims| {
            let dims = starlark::values::structs::StructRef::from_value(dims)?;
            let (_, layers) = dims.iter().find(|(name, _)| name.as_str() == "layers")?;
            (key == *size).then_some(layers.unpack_i32()?)
        });
        u64::try_from(*layers.first()?).ok()
    }

    /// The arguments that make it state what `src` does where it computes
    /// with the number: for each it is built with otherwise, the field of its
    /// size holding that number, given the one `src` states (`theta=500000`).
    /// `None` where some number is no field's.
    #[must_use]
    pub fn restating(&self, src: &ztensor::Source) -> Option<Args> {
        use crate::import::format::{Stated, other_number, same};
        let Some(crate::Arg::Str(size)) = self.argument("size") else {
            return None;
        };
        let fields: Vec<(String, f64)> = self
            .top_dict("SIZES", |key, dims| {
                let dims = starlark::values::structs::StructRef::from_value(dims)?;
                let number = |v: Value<'_>| {
                    use starlark::values::{UnpackValue, float::UnpackFloat};
                    UnpackFloat::unpack_value_opt(v).map(|n| n.0)
                };
                let held = |(name, v): (starlark::values::StringValue<'_>, _)| {
                    Some((name.as_str().to_string(), number(v)?))
                };
                (key == *size).then(|| dims.iter().filter_map(held).collect())
            })
            .into_iter()
            .next()?;
        let differs = |program: &Program| -> Option<Vec<Stated>> {
            let states = program.states().ok()?.into_iter().flatten();
            let computed = states.filter(|stated| !stated.tells);
            Some(
                computed
                    .filter(|s| other_number(src, s).is_some())
                    .collect(),
            )
        };
        let (mut told, mut left) = (Args::new(), differs(self)?);
        while let Some((found, want)) = left.first().and_then(|s| other_number(src, s)) {
            let found = match found.fract() == 0.0 && found.abs() < 1e15 {
                #[allow(clippy::cast_possible_truncation, reason = "whole, and within an i64")]
                true => crate::Arg::Int(found as i64),
                false => crate::Arg::Float(found),
            };
            let holding = fields.iter().filter(|(_, held)| same(*held, want));
            (told, left) = holding.into_iter().find_map(|(field, _)| {
                let told = told.clone().with(field, found.clone());
                let args = told
                    .iter()
                    .fold(self.args.clone(), |args, (k, v)| args.with(k, v.clone()));
                let still = differs(&self.with_args(&args).ok()?)?;
                (still.len() < left.len()).then_some((told, still))
            })?;
        }
        let some = told.iter().next().is_some();
        some.then_some(told)
    }

    /// The tensors of layers `src` holds past the size's count of them
    /// ([`Program::layers`]), in each stack `contract` or a part of the model
    /// reads that deep: `layers.40.` where the size is 40 deep. A stack read
    /// to another depth is another's (a text encoder's, whose last layers go
    /// unread). None the model's reader passes over (`b.passes_over`), and
    /// none for a miniature, which its arguments cut to a release's first.
    pub fn left_past(
        &self,
        src: &ztensor::Source,
        contract: &ModelContract,
    ) -> anyhow::Result<Vec<String>> {
        let Some(count) = self.layers().filter(|_| self.args.get("layers").is_none()) else {
            return Ok(Vec::new());
        };
        let importer = self.importer.as_ref();
        let probed = probe(&self.entry, &self.model, &self.built, importer, Some(src))?;
        let of_a_part = |name: &str| {
            (probed.parts.values().flatten()).any(|(read, prefix)| match prefix {
                true => name.starts_with(read.as_str()),
                false => name == read,
            })
        };
        // Each number a name holds, and the name up to it.
        fn numbers(name: &str) -> impl Iterator<Item = (&str, u64)> {
            let mut at = 0;
            name.split('.').filter_map(move |segment| {
                let before = &name[..at];
                at += segment.len() + 1;
                Some((before, segment.parse().ok()?))
            })
        }
        let read: BTreeSet<&str> = (contract.tensors.iter())
            .flat_map(|t| t.expr.sources())
            .collect();
        let taken = |name: &&str| read.contains(name) || of_a_part(name);
        let mut last: BTreeMap<&str, u64> = BTreeMap::new();
        for (before, n) in src.names().filter(taken).flat_map(numbers) {
            let last = last.entry(before).or_insert(n);
            *last = n.max(*last);
        }
        let past = |name: &&str| {
            numbers(name).any(|(before, n)| n >= count && last.get(before) == Some(&(count - 1)))
                && !(probed.passed.iter()).any(|prefix| name.starts_with(prefix.as_str()))
        };
        Ok((src.names().filter(|n| !taken(n)).filter(past))
            .map(str::to_string)
            .collect())
    }

    /// Whether `src` may hold this model, told by the first read that cannot
    /// be filled: the probe ends there, so a checkpoint of another shape is
    /// told apart by the first tensor read, no contract built.
    pub fn fits(&self, src: &ztensor::Source) -> Fit {
        match self.fitted(src, true) {
            (unfit, _) if !unfit.is_empty() => Fit::Misfit(unfit[0].1.clone()),
            (_, Ok(leaves)) if leaves.is_empty() => Fit::Foreign,
            (_, Ok(_)) => Fit::Likely,
            (_, Err(why)) => Fit::Misfit(format!("{why:#}")),
        }
    }

    /// [`Program::leaves`], and the reads `src` cannot fill, the first ending
    /// the survey where it `stops`.
    fn fitted(
        &self,
        src: &ztensor::Source,
        stops: bool,
    ) -> (
        Vec<(String, String)>,
        anyhow::Result<crate::star::formats::LeafReads>,
    ) {
        use crate::star::formats::FITTING;
        struct Surveying;
        impl Drop for Surveying {
            fn drop(&mut self) {
                FITTING.with(|f| *f.borrow_mut() = None);
            }
        }
        FITTING.with(|f| {
            *f.borrow_mut() = Some(crate::star::formats::Fitting {
                stops,
                unfit: Vec::new(),
            });
        });
        let _surveying = Surveying;
        let leaves = self.leaves(src);
        let fitted = FITTING.with(|f| f.borrow_mut().take()).unwrap_or_default();
        (fitted.unfit, leaves)
    }

    /// How much of the model `src` holds, told by its tensors' names and the
    /// shapes of those read as they are stored: of the weights belonging to
    /// no part, how many it holds any tensor of, of how many, and the first
    /// it does not hold. A weight's reader may look for
    /// it under several spellings, so one held in part is told by its import
    /// ([`Program::import`]), not here. None where no format the model lists
    /// reads `src`.
    pub fn held_of(&self, src: &ztensor::Source) -> anyhow::Result<Option<Holding>> {
        let (unfit, leaves) = self.fitted(src, false);
        let leaves = leaves?;
        if leaves.is_empty() {
            return Ok(None);
        }
        let unfit_of: BTreeSet<&String> = unfit.iter().map(|(w, _)| w).collect();
        let fields: Vec<&String> = self
            .declared
            .parts
            .values()
            .flat_map(|p| p.fields.iter())
            .collect();
        let of_a_part = |name: &str| {
            fields.iter().any(|f| {
                name.strip_prefix(f.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
            })
        };
        let mut out = Holding::default();
        for (name, (_, legs, _)) in &leaves {
            if of_a_part(name) {
                continue;
            }
            out.weights += 1;
            if unfit_of.contains(name) {
                continue;
            }
            if legs.iter().any(|leg| src.get(leg).is_some()) {
                out.held += 1;
            } else if out.missed.is_none() {
                out.missed = legs
                    .first()
                    .map(|leg| format!("it misses `{name}` (no tensor `{leg}`)"));
            }
        }
        if let Some((_, why)) = unfit.into_iter().next() {
            out.missed = Some(why);
        }
        Ok(Some(out))
    }

    /// The precision each weight `src` stores is held at, served as it is
    /// stored, by the weight's name: the dtype its reader states its read
    /// yields (a release's quantized legs, the codec's `notes_leaf`), else
    /// the dtype its legs' type states (an artifact's encoding, or a plain
    /// tensor's dtype), its activations read as they are, as the format
    /// reading `src` reads it. A weight reading
    /// none of the tensors `src` holds is left out; one whose legs are
    /// stored at two dtypes is refused, and one stating its own dtype, which
    /// it holds whatever is stored, is left out. A weight stored f32 or f16
    /// is left out too: the kernels compute at one float dtype, so a
    /// release's wide tensors are read over to it at load, as a stated
    /// weight's are, rather than served at their own width beside it. What
    /// [`Knobs::precisions`] states for a deployment serving the checkpoint
    /// as it is stored.
    pub fn stored_precisions(
        &self,
        src: &ztensor::Source,
    ) -> anyhow::Result<BTreeMap<String, crate::Precision>> {
        let leaves = self.leaves(src)?;
        if !self.reads_releases() {
            anyhow::bail!(
                "`{}`: no importer is beside it, so it reads no release: that is \
                 `importers/{0}` next to the directory of models",
                self.entry
            );
        }
        if leaves.is_empty() {
            anyhow::bail!(
                "`{}`: no format the model lists reads this checkpoint, so it tells no weight's \
                 dtype",
                self.entry
            );
        }
        let stored: BTreeSet<&str> = src.names().collect();
        let mut held = BTreeMap::new();
        for (name, (_, names, yields)) in leaves {
            // A weight stating its dtype holds it, whatever is stored.
            if !self.unstated.contains(&name) {
                continue;
            }
            // A read laying its planes out anew holds the dtype it yields.
            if let Some(dtype) = yields {
                if names.iter().any(|n| src.get(n).is_some()) {
                    held.insert(name, crate::Precision::of(dtype));
                }
                continue;
            }
            // A weight stored at a plain float wider than the compute dtype
            // (a release's f32 or f16 tensors) is left out, and so held at
            // the compute dtype, read over at load as a stated weight's is:
            // the kernels compute at one float dtype, and a plan mixing a
            // wide plane into them reads its bytes at theirs.
            let mut first: Option<(String, Dtype)> = None;
            for leg in names.iter().filter(|n| src.get(n).is_some()) {
                let dtype = crate::import::stored_type(src, leg)
                    .map_err(|e| anyhow::anyhow!("`{}`: `{name}`: {e}", self.entry))?;
                match &first {
                    None => first = Some((leg.clone(), dtype)),
                    Some((was_leg, was)) if *was != dtype => anyhow::bail!(
                        "`{}`: `{name}` reads `{was_leg}` stored {was:?} and `{leg}` stored \
                         {dtype:?}; a weight served as stored holds one dtype",
                        self.entry
                    ),
                    Some(_) => {}
                }
            }
            // A read noted under a name that only begins its tensors' names
            // would leave the weight untold, and so held at the compute dtype
            // whatever is stored.
            if first.is_none()
                && let Some((stem, held)) = names.iter().find_map(|n| {
                    let below = format!("{n}.");
                    let next = (stored
                        .range::<str, _>((Bound::Included(below.as_str()), Bound::Unbounded)))
                    .next()?;
                    next.starts_with(&below).then(|| (n, next.to_string()))
                })
            {
                anyhow::bail!(
                    "`{}`: `{name}` is noted as reading `{stem}`, which the checkpoint holds as \
                     no tensor but as the stem of `{held}`: the read names the tensor whose \
                     dtype it is held at",
                    self.entry
                );
            }
            if let Some((_, dtype)) = first
                && !matches!(dtype, Dtype::F32 | Dtype::F16)
            {
                held.insert(name, crate::Precision::of(dtype));
            }
        }
        Ok(held)
    }

    /// The parts `src` holds: each whose every weight it holds, and each
    /// holding no weight at all. One holding none of its weights is left
    /// out; one holding some, refused with those it misses, unless another
    /// part of its field is held whole (EAGLE's head is MTP's without its
    /// norms: a checkpoint of it holds some of MTP's).
    pub fn live_parts(&self, src: &ztensor::Source) -> anyhow::Result<BTreeSet<String>> {
        // The tensors each part reads in the format that recognizes `src`.
        let (_, parts, _) = stated_of(
            &self.entry,
            &self.model,
            &self.built,
            self.importer.as_ref(),
            Some(src),
        )?;
        let names: BTreeSet<&str> = src.names().collect();
        let held = |(name, prefix): &(String, bool)| {
            if *prefix {
                names.iter().any(|n| n.starts_with(name.as_str()))
            } else {
                names.contains(name.as_str())
            }
        };
        // A part holding no weight (a drafter's rows alone) is served
        // whatever the checkpoint holds.
        let mut live = self.weightless.clone();
        let mut partial = Vec::new();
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
                // Two parts of one `by_part` field each held: the reads name
                // one, by what the checkpoint holds.
                let place = &self.declared.parts[part];
                let field = &place.fields[0];
                let other = live
                    .iter()
                    .find(|p| p.as_str() != part && self.declared.parts[*p].is(field));
                if let (true, Some(other)) = (self.by_part.contains(field), other) {
                    anyhow::bail!(
                        "`{}`: the checkpoint holds both `{other}` and `{part}`, parts of the \
                         `by_part` field `{field}`; its reads name the one it holds",
                        self.entry
                    );
                }
                live.insert(part.clone());
            } else if missing.len() < reads.len() {
                partial.push((part, missing.join(", ")));
            }
        }
        for (part, missing) in partial {
            let fields = &self.declared.parts[part].fields;
            if !live
                .iter()
                .any(|p| p != part && self.declared.parts[p].fields == *fields)
            {
                anyhow::bail!(
                    "`{}`: the checkpoint holds some of the part `{part}`'s weights and misses \
                     {missing}",
                    self.entry
                );
            }
        }
        Ok(live)
    }

    /// The fields of the state the part `part` is (each a path, dotted),
    /// none where the model declares no such part.
    #[must_use]
    pub fn fields_of(&self, part: &str) -> &[String] {
        self.declared
            .parts
            .get(part)
            .map_or(&[], |p| p.fields.as_slice())
    }

    /// What an artifact's planes state the model's weights are stored at,
    /// by the weight's name: each object's format (`formats`, by the
    /// object's name), held by the weight it is or by each leg of the join
    /// it is (`joins`), its tiling the lowering's, not the weight's. A
    /// weight stating its own dtype, which it holds whatever is stored, is
    /// left out, as [`Program::stored_precisions`] leaves it.
    #[must_use]
    pub fn artifact_precisions(
        &self,
        formats: &BTreeMap<String, Dtype>,
        joins: &[crate::Join],
    ) -> BTreeMap<String, crate::Precision> {
        let mut held = BTreeMap::new();
        for (object, dtype) in formats {
            let dtype = match dtype {
                Dtype::U4g64tiled => Dtype::U4g64,
                other => *other,
            };
            let legs = joins
                .iter()
                .find(|j| j.name == *object)
                .map_or_else(|| vec![object.clone()], |j| j.legs.clone());
            for leg in legs.into_iter().filter(|l| self.unstated.contains(l)) {
                held.insert(leg, crate::Precision::of(dtype));
            }
        }
        held
    }

    /// The groups of parts the model serves one of at most
    /// (`program(..., exclusive = [...])`), each in its declared order: a
    /// model's drafters, say.
    pub fn exclusive(&self) -> &[Vec<String>] {
        &self.declared.exclusive
    }

    /// The group each weight declared in one (`linear(..., group = ...)`)
    /// is in, by the weight's path: what a deployment's `act` knob names.
    pub fn groups(&self) -> &BTreeMap<String, String> {
        &self.groups
    }

    /// The precision each group of weights is held at where `knobs` import
    /// them to a target: what the model's `precisions(target)` (`model`
    /// evaluated under `knobs`) states, each a group the model declares.
    fn policy(
        &self,
        model: &OwnedFrozenValue,
        knobs: &Knobs,
    ) -> anyhow::Result<BTreeMap<String, crate::Precision>> {
        let Some(target) = knobs.weights else {
            return Ok(BTreeMap::new());
        };
        let stated_by = |model: &OwnedFrozenValue| model_of(model).precisions;
        if stated_by(model).to_value().is_none() {
            return Ok(BTreeMap::new());
        }
        let declared: BTreeSet<&String> = self.groups.values().collect();
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(model);
            let precisions = model_in(model).precisions.to_value();
            let stated = eval
                .eval_function(precisions, &[heap.alloc(DtypeValue(target))], &[])
                .map_err(|e| anyhow::anyhow!("`{}`: `precisions({target:?})`: {e}", self.entry))?;
            let entries = dict_entries(stated).ok_or_else(|| {
                anyhow::anyhow!(
                    "`{}`: `precisions({target:?})` maps a group to its dtype, not {}",
                    self.entry,
                    stated.get_type()
                )
            })?;
            let mut policy = BTreeMap::new();
            for (group, dtype) in entries {
                let group = group
                    .unpack_str()
                    .ok_or_else(|| {
                        anyhow::anyhow!("`{}`: a group is named, not {group}", self.entry)
                    })?
                    .to_string();
                if !declared.contains(&group) {
                    anyhow::bail!(
                        "`{}`: `precisions({target:?})` states the group `{group}`, and the \
                         model declares {declared:?}",
                        self.entry
                    );
                }
                policy.insert(group, crate::star::values::precision(dtype)?);
            }
            Ok(policy)
        })
    }

    /// Whether every group `knobs`' `act` names is one the model declares.
    fn acted(&self, knobs: &Knobs) -> anyhow::Result<()> {
        let declared: BTreeSet<&String> = self.groups.values().collect();
        if let Some(unknown) = knobs
            .act
            .iter()
            .flat_map(BTreeMap::keys)
            .find(|g| !declared.contains(g))
        {
            anyhow::bail!(
                "`{}`: the knob `act` names the group `{unknown}`, and the model declares \
                 {declared:?}",
                self.entry,
            );
        }
        Ok(())
    }

    /// The parts a deployment serves from `src`: `wanted` (a config's
    /// `parts`), each of which `src` must hold, or, `None`, every part it
    /// holds; and of each `exclusive` group one at most: `drafter` (a
    /// config's `drafter`), which `src` must hold, where it is the group's,
    /// else the first the checkpoint holds, in the group's order.
    pub fn serving_parts(
        &self,
        src: &ztensor::Source,
        wanted: Option<&[String]>,
        drafter: Option<&str>,
    ) -> anyhow::Result<BTreeSet<String>> {
        let live = self.live_parts(src)?;
        let asked = |part: &str| -> anyhow::Result<()> {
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
            Ok(())
        };
        let mut served = match wanted {
            None => live.clone(),
            Some(wanted) => {
                for part in wanted {
                    asked(part)?;
                }
                if let Some(group) = self
                    .declared
                    .exclusive
                    .iter()
                    .find(|g| g.iter().filter(|m| wanted.contains(m)).count() > 1)
                {
                    anyhow::bail!(
                        "`{}`: the parts asked for hold more than one of {group:?}, which are \
                         served one at most",
                        self.entry
                    );
                }
                wanted.iter().cloned().collect()
            }
        };
        if let Some(drafter) = drafter {
            let group = self.declared.group_of(drafter).ok_or_else(|| {
                anyhow::anyhow!(
                    "`{}`: `{drafter}` is no part of an `exclusive` group, which a drafter is",
                    self.entry
                )
            })?;
            asked(drafter)?;
            served.retain(|p| !group.contains(p));
            served.insert(drafter.to_string());
        }
        for group in &self.declared.exclusive {
            let mut held = group.iter().filter(|m| served.contains(*m));
            if let Some(first) = held.next().cloned() {
                served.retain(|p| !group.contains(p) || *p == first);
            }
        }
        Ok(served)
    }

    /// The paths of the state `knobs` cuts, each `None`: the field of each
    /// part it does not serve, where no part it serves is that field, and the
    /// paths below a served part's field it is without.
    fn dead(&self, knobs: &Knobs) -> anyhow::Result<Vec<Vec<String>>> {
        let served = self.served(knobs)?;
        let mut paths = Vec::new();
        let fields: BTreeSet<&String> = self
            .declared
            .parts
            .values()
            .flat_map(|p| &p.fields)
            .collect();
        for field in fields {
            let owner = self
                .declared
                .parts
                .iter()
                .find(|(part, place)| place.is(field) && served.contains(*part));
            // A field within one a served part is, or holding one, is that
            // part's to keep: the parts of one `exclusive` group may overlap.
            let kept = || {
                self.declared.parts.iter().any(|(part, place)| {
                    served.contains(part)
                        && place
                            .fields
                            .iter()
                            .any(|f| within(f, field) || within(field, f))
                })
            };
            let path = || steps(field).into_iter().map(str::to_string);
            match owner {
                None if kept() => {}
                None => paths.push(path().collect()),
                Some((_, place)) => paths.extend(
                    place
                        .without
                        .iter()
                        .map(|below| path().chain(below.split('.').map(str::to_string)).collect()),
                ),
            }
        }
        Ok(paths)
    }

    /// The parts `knobs` serve: those they name, else every part and of
    /// each `exclusive` group its first.
    fn served(&self, knobs: &Knobs) -> anyhow::Result<BTreeSet<String>> {
        Ok(match &knobs.parts {
            Some(served) => {
                if let Some(stray) = served.iter().find(|p| !self.parts.contains_key(*p)) {
                    anyhow::bail!("`{}` has no part `{stray}` to serve", self.entry);
                }
                if let Some(group) = self
                    .declared
                    .exclusive
                    .iter()
                    .find(|g| g.iter().filter(|m| served.contains(*m)).count() > 1)
                {
                    anyhow::bail!(
                        "`{}` serves one at most of {group:?}, and is asked to serve more",
                        self.entry
                    );
                }
                served.clone()
            }
            // Every part, and of each group its first.
            None => self
                .declared
                .parts
                .keys()
                .filter(|p| {
                    self.declared
                        .group_of(p)
                        .is_none_or(|g| g.first() == Some(*p))
                })
                .cloned()
                .collect(),
        })
    }

    /// Whether the model states the dtype each group of weights is
    /// imported to at a target (`precisions(target)`).
    pub fn states_precisions(&self) -> bool {
        !self.frozen_model().precisions.to_value().is_none()
    }

    /// The first weight `knobs`' target holds that contracts over no whole
    /// number of the target's groups, named with its contracted extent: a
    /// leaf of a served part stating no dtype, held neither by
    /// `knobs.precisions` nor by the model's `precisions(target)` at another
    /// dtype. `None` where every one is whole, or no target is grouped.
    pub fn ungrouped(&self, knobs: &Knobs) -> anyhow::Result<Option<String>> {
        let Some(target) = knobs.weights else {
            return Ok(None);
        };
        // (a target of no groups, which the model's policy lays out as is)
        if affine_group(target).is_none() && self.frozen_model().precisions.to_value().is_none() {
            return Ok(None);
        }
        self.first_laid(knobs, |path, leaf, dtype| {
            if leaf.dtype.is_some() {
                return None;
            }
            let group = affine_group(dtype)?;
            let k = *leaf.kind.shape().last()?;
            (!k.is_multiple_of(group)).then(|| {
                format!(
                    "`{path}` contracts over {k}, which is not a whole number of the \
                     {group}-code groups {dtype:?} holds it in"
                )
            })
        })
    }

    /// The first weight the program declares at a quantized dtype that
    /// `knobs`' target would lay out at another quantized one (its group's
    /// dtype as the model's `precisions(target)` states it, else the
    /// target), named with both: the declaration holds the weight, so a
    /// target quantizing it otherwise is refused, never silently passed
    /// over. A weight declared at a compute dtype (`dtype.bf16`), or a
    /// target laying it out at one, is no conflict. `None` where there is
    /// none, or no target.
    pub fn contradicted(&self, knobs: &Knobs) -> anyhow::Result<Option<String>> {
        if knobs.weights.is_none() {
            return Ok(None);
        }
        let quantized = |dtype: Dtype| crate::compute_dtype(dtype) != Some(dtype);
        self.first_laid(knobs, |path, leaf, laid| {
            let declared = leaf.dtype?.dtype;
            (quantized(declared) && quantized(laid) && declared != laid).then(|| {
                format!(
                    "`{path}` is declared at {declared:?}, and the target would hold it \
                     at {laid:?}"
                )
            })
        })
    }

    /// The first finding `visit` makes of a leaf weight of a part `knobs`
    /// serves and `knobs.precisions` holds none of, given the dtype its
    /// target lays it out at: its group's as the model's `precisions(target)`
    /// states it, else the target. `None` with no target.
    fn first_laid(
        &self,
        knobs: &Knobs,
        mut visit: impl FnMut(&str, &crate::star::module::DeferredLeaf, Dtype) -> Option<String>,
    ) -> anyhow::Result<Option<String>> {
        let Some(target) = knobs.weights else {
            return Ok(None);
        };
        let knobs = self.resolved(knobs);
        let (_, _, model) = evaluate(
            &self.source,
            &self.entry,
            &self.args_under(&knobs),
            &knobs,
            &mut Evaluated::default(),
        )?;
        let policy = self.policy(&model, &knobs)?;
        let unserved: Vec<&String> = self
            .declared
            .parts
            .iter()
            .filter(|(part, _)| knobs.parts.as_ref().is_some_and(|p| !p.contains(*part)))
            .flat_map(|(_, place)| &place.fields)
            .collect();
        let state = model_of(&model).state.to_value();
        let mut found = Vec::new();
        leaves(state, "", &mut found);
        for (path, leaf) in found {
            let under = |field: &&String| path == **field || path.starts_with(&format!("{field}."));
            if knobs.precisions.contains_key(&path) || unserved.iter().any(under) {
                continue;
            }
            let laid = leaf
                .group
                .as_ref()
                .and_then(|g| policy.get(g))
                .map_or(target, |p| p.dtype);
            if let Some(why) = visit(&path, leaf, laid) {
                return Ok(Some(why));
            }
        }
        Ok(None)
    }

    /// `knobs` with the kv dtype resolved: the knob's, else the model's, else bf16.
    /// The activations' quantization the model states of what `knobs`
    /// holds as stored, group by group: none where the knob `act` is given.
    /// The quantization of the activations each group of weights reads
    /// under `knobs` (held as stored, or imported to a target), as the model
    /// states it computes over what it holds: none where the knob `act` is
    /// given.
    pub fn target_acts(
        &self,
        knobs: &Knobs,
    ) -> anyhow::Result<BTreeMap<String, poem_ir::ActQuant>> {
        let knobs = self.resolved(knobs);
        let (_, _, model) = evaluate(
            &self.source,
            &self.entry,
            &self.args_under(&knobs),
            &knobs,
            &mut Evaluated::default(),
        )?;
        let policy = self.policy(&model, &knobs)?;
        self.facts(&knobs, &policy)
    }

    /// Held as stored (`knobs.precisions`) or imported to a target, each
    /// group at what `policy` (`precisions(target)`) lays it out at, else at
    /// the target.
    fn facts(
        &self,
        knobs: &Knobs,
        policy: &BTreeMap<String, crate::Precision>,
    ) -> anyhow::Result<BTreeMap<String, poem_ir::ActQuant>> {
        if knobs.act.is_some() {
            return Ok(BTreeMap::new());
        }
        let mut held = knobs.precisions.clone();
        if let Some(target) = knobs.weights {
            for (name, group) in &self.groups {
                if self.unstated.contains(name) && !held.contains_key(name) {
                    let at = policy
                        .get(group)
                        .copied()
                        .unwrap_or_else(|| crate::Precision::of(target));
                    held.insert(name.clone(), at);
                }
            }
        }
        self.stored_acts(&held)
    }

    fn resolved(&self, knobs: &Knobs) -> Knobs {
        Knobs {
            kv: Some(knobs.kv.or_else(|| self.kv()).unwrap_or(Dtype::Bf16)),
            compute: knobs.compute.or_else(|| self.compute()),
            ..knobs.clone()
        }
    }

    fn frozen_model(&self) -> &FrozenModel {
        model_of(&self.model)
    }
}

/// Whether each weight `contract` reads whole from one tensor of `src`, as
/// it is stored, is declared at that tensor's extents: what a program checks
/// a checkpoint's dimensions by. A dimension stated otherwise (a hidden size, a vocabulary) fails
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
/// the tensors `recognizes` asks of is one of it, and `extra(b, s)` reads it
/// unless its configuration disagrees with `states`.
struct Listed<'v> {
    name: String,
    recognizes: Value<'v>,
    states: Vec<crate::import::format::Stated>,
    extra: Value<'v>,
    /// How the format tells the dtype a release's quantized leg holds
    /// (`told(w, name)`), where it reads one.
    told: Value<'v>,
}

impl<'v> Listed<'v> {
    /// The formats `listed` (what `checkpoints(b, s)` returned) states. A
    /// program's format is recognized by the tensors a checkpoint holds and
    /// read by `extra`, and has no declarative `map`. What no tensor's extent
    /// shows and tells the model from another stored alike (a rope's theta)
    /// it states: `states = {"rope_theta": 1000000.0}`, each a dotted path
    /// into the checkpoint's configuration (or `chat_template`) and what the
    /// model is built with. A checkpoint stating nothing there agrees.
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
                let states = stated_values(&name, field("states")?)?;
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
                    states,
                    extra,
                    told: field("told")?,
                })
            })
            .collect()
    }
}

/// States, for each weight the format `format` reads whose read states no
/// dtype it yields, the dtype its legs hold where their stored type states
/// none (a release's quantized codes): what the format's `told(w, name)`
/// tells of each. A format reading such a leg that states no `told` is
/// refused, the leg named; so are legs told two dtypes.
fn tell_unstated<'v>(
    entry: &str,
    format: &Listed<'v>,
    src: &ztensor::Source,
    eval: &mut Evaluator<'v, '_, '_>,
    heap: Heap<'v>,
) -> anyhow::Result<()> {
    use crate::star::formats;
    for (w, names) in formats::unstated_leaves() {
        let legs: Vec<&String> = (names.iter())
            .filter(|n| src.get(n).is_some() && crate::import::stored_type(src, n).is_err())
            .collect();
        let Some(first) = legs.first() else {
            continue;
        };
        if format.told.is_none() {
            anyhow::bail!(
                "`{entry}`: its `{}` format reads `{first}` into `{}`, codes whose stored type \
                 states no dtype, and states no `told` to tell it by \
                 (`checkpoint(..., told = told)`)",
                format.name,
                w.name
            );
        }
        let value = heap.alloc(crate::star::values::WeightValue::new(w.clone()));
        let mut held: Option<(&String, Dtype)> = None;
        for leg in legs {
            let told = eval
                .eval_function(format.told, &[value, heap.alloc(leg.as_str())], &[])
                .map_err(|e| {
                    anyhow::anyhow!(
                        "`{entry}`: `{}`: its `{}` format tells `{leg}`: {e}",
                        w.name,
                        format.name
                    )
                })?;
            // A leg its format tells nothing of states no dtype: it is
            // refused below, as its stored type names none.
            if told.is_none() {
                continue;
            }
            let Some(layout) = told.downcast_ref::<formats::LayoutValue>() else {
                anyhow::bail!(
                    "`{entry}`: `{}`: its `{}` format tells `{leg}` {}, not the layout it is \
                     stored in",
                    w.name,
                    format.name,
                    told.get_type()
                );
            };
            let dtype = crate::star::values::DtypeValue(layout.0.dtype);
            let dtype = &dtype;
            match held {
                Some((was, d)) if d != dtype.0 => anyhow::bail!(
                    "`{entry}`: `{}` reads `{was}` held {d:?} and `{leg}` held {:?}; a weight \
                     served as stored holds one dtype",
                    w.name,
                    dtype.0
                ),
                _ => held = Some((leg, dtype.0)),
            }
        }
        if let Some((_, dtype)) = held {
            formats::note_leaf_yielding(&w, names, Some(dtype));
        }
    }
    Ok(())
}

/// The layout each release leg `reads` reads as quantized codes is stored
/// in, as the format `format` states it (`told(w, name)`): each leg a read
/// lays out as the Builder reads it (whole, joined, cut or stacked) whose
/// stored type states no dtype. A format reading such a leg that states no
/// `told` is refused, the leg named.
fn layouts_of<'v>(
    format: &str,
    told: Value<'v>,
    src: &ztensor::Source,
    reads: &[crate::star::formats::Read],
    eval: &mut Evaluator<'v, '_, '_>,
    heap: Heap<'v>,
) -> anyhow::Result<BTreeMap<String, crate::import::layout::Layout>> {
    use crate::star::formats::{LayoutValue, Read};
    let mut layouts = BTreeMap::new();
    for read in reads {
        let (w, legs): (&crate::Weight, Vec<&String>) = match read {
            Read::One(w, leg)
            | Read::Over(w, leg, _)
            | Read::Columns(w, leg, _, _)
            | Read::Rows(w, leg, _, _)
            | Read::Gathered(w, leg, _)
            | Read::Scaled(w, leg, _) => (w, vec![leg]),
            Read::Concat(w, legs) | Read::ConcatPadded(w, legs) => (w, legs.iter().collect()),
            Read::Stack(w, rows) => (w, rows.iter().flatten().collect()),
            Read::Expr(..) | Read::Own(..) | Read::Push(_) | Read::Extend(_) => continue,
        };
        for leg in legs {
            // A leg the checkpoint holds under no name of its own (AWQ's
            // codes are its `qweight`) is told too, where a format tells.
            let absent = src.get(leg).is_none();
            if layouts.contains_key(leg)
                || (absent && told.is_none())
                || (!absent && crate::import::stored_type(src, leg).is_ok())
            {
                continue;
            }
            if told.is_none() {
                anyhow::bail!(
                    "its `{format}` format reads `{leg}` into `{}`, codes whose stored type \
                     states no dtype, and states no `told` to tell them by \
                     (`checkpoint(..., told = told)`)",
                    w.name
                );
            }
            let value = heap.alloc(crate::star::values::WeightValue::new(w.clone()));
            let stated = eval
                .eval_function(told, &[value, heap.alloc(leg.as_str())], &[])
                .map_err(|e| {
                    anyhow::anyhow!("`{}`: its `{format}` format tells `{leg}`: {e}", w.name)
                })?;
            // A leg the format tells nothing of is read as stored.
            if stated.is_none() {
                continue;
            }
            let Some(layout) = stated.downcast_ref::<LayoutValue>() else {
                anyhow::bail!(
                    "`{}`: its `{format}` format tells `{leg}` {}, not the layout it is stored in",
                    w.name,
                    stated.get_type()
                );
            };
            layouts.insert(leg.clone(), layout.0.clone());
        }
    }
    Ok(layouts)
}

/// What a checkpoint of a program's format `name` states (`states`): a dict
/// of dotted paths to numbers, texts, `wording(...)`, or None where it states
/// nothing there.
fn stated_values(
    name: &str,
    states: Value<'_>,
) -> anyhow::Result<Vec<crate::import::format::Stated>> {
    use crate::import::format::{CHAT_TEMPLATE, Key, Stated};
    if states.is_none() {
        return Ok(Vec::new());
    }
    let dict = starlark::values::dict::DictRef::from_value(states).ok_or_else(|| {
        anyhow::anyhow!(
            "a program's `{name}` format states its configuration as a dict of paths to \
             what they hold, not {}",
            states.get_type()
        )
    })?;
    dict.iter()
        .map(|(key, want)| {
            let telltale = want.downcast_ref::<crate::star::formats::TelltaleValue>();
            let held = match telltale {
                Some(told) => Some(told.0.clone()),
                None => crate::star::formats::wanted(want),
            };
            match (key.unpack_str(), held) {
                (Some(key), Some(want)) => Ok(Stated {
                    key: Key::Config(key.to_string()),
                    want,
                    // (no program computes with the words of its prompts)
                    tells: telltale.is_some() || key == CHAT_TEMPLATE,
                }),
                _ => anyhow::bail!(
                    "a program's `{name}` format states {key} as {want}: a path into the \
                     configuration is text, and what it holds a number, a list of them, a text, \
                     a `wording(...)` or None, or a `telltale(...)` of one"
                ),
            }
        })
        .collect()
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
    built: &Args,
    importer: Option<&OwnedFrozenValue>,
    src: Option<&ztensor::Source>,
) -> anyhow::Result<(Tokenizers, PartReads, Option<Vec<String>>)> {
    let probed = probe(entry, model, built, importer, src)?;
    Ok((probed.tokenizers, probed.parts, probed.files))
}

/// What a probe of a model's `checkpoints(b, s)` finds ([`stated_of`]), and
/// what each format it lists states of its checkpoints.
#[derive(Default)]
struct Probed {
    tokenizers: Tokenizers,
    parts: PartReads,
    /// How the names it passes over begin.
    passed: Vec<String>,
    files: Option<Vec<String>>,
    states: Vec<Vec<crate::import::format::Stated>>,
}

fn probe(
    entry: &str,
    model: &OwnedFrozenValue,
    built: &Args,
    importer: Option<&OwnedFrozenValue>,
    src: Option<&ztensor::Source>,
) -> anyhow::Result<Probed> {
    use crate::star::formats;
    let frozen = model_of(model);
    let fields = tokenizer_fields(model);
    if frozen.checkpoints.is_none() && importer.is_none() {
        return Ok(Probed {
            tokenizers: (fields.into_iter())
                .map(|(name, _, spec)| (name, (spec, Vec::new())))
                .collect(),
            ..Probed::default()
        });
    }
    /// What a probe sets while it runs, cleared after.
    struct Probing;
    impl Drop for Probing {
        fn drop(&mut self) {
            // The weights read by `b`'s own methods while probed, where the
            // dtypes they are stored at are surveyed.
            formats::READS.with(|r| {
                for read in r.borrow().iter() {
                    if let Some((w, names)) = read.sources() {
                        formats::note_leaf(w, names);
                    }
                }
            });
            formats::PROBING.with(|p| *p.borrow_mut() = None);
            formats::SOURCE.with(|s| *s.borrow_mut() = None);
            formats::READS.with(|r| r.borrow_mut().clear());
            crate::star::tokenizers::IMPORTING.with(|i| *i.borrow_mut() = None);
        }
    }
    formats::PROBING.with(|p| *p.borrow_mut() = Some(BTreeMap::new()));
    formats::PASSED.with(|p| p.borrow_mut().clear());
    formats::SOURCE.with(|s| {
        *s.borrow_mut() = Some(src.map_or_else(formats::Snapshot::empty, formats::Snapshot::of));
    });
    crate::star::tokenizers::IMPORTING.with(|i| {
        *i.borrow_mut() = Some(crate::star::tokenizers::Importing {
            fields: fields.iter().map(|(n, v, _)| (n.clone(), *v)).collect(),
            read: BTreeMap::new(),
            files: None,
        });
    });
    let _probing = Probing;
    let _held = Held::set(&Knobs::default());
    let states = Module::with_temp_heap(|module| -> anyhow::Result<Vec<_>> {
        let heap = module.heap();
        let model = heap.access_owned_frozen_value(model);
        let (state, forward) = parts_of(model);
        let state = unless_decided(state, None, heap);
        let checkpoints = match importer {
            Some(own) => heap.access_owned_frozen_value(own),
            None => checkpoints_of(model),
        };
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
        let listed = match importer {
            Some(_) => {
                let m = with_args(model, built, heap);
                eval.eval_function(checkpoints, &[b, named, m], &[])
            }
            None => eval.eval_function(checkpoints, &[b, named], &[]),
        }
        .map_err(probed)?;
        if listed.is_none() {
            return Ok(Vec::new());
        }
        let listed = Listed::of(listed, heap)?;
        let states = listed.iter().map(|format| format.states.clone()).collect();
        // A format reads by what its checkpoint holds (`has`, `shape`), so it
        // is probed only over a checkpoint at hand: the one that recognizes it.
        let probed_formats: Vec<&Listed<'_>> = match src {
            None => Vec::new(),
            Some(_) => {
                let mut recognized = Vec::new();
                for format in &listed {
                    let holds = eval
                        .eval_function(format.recognizes, &[heap.alloc(formats::SourceHandle)], &[])
                        .map_err(probed)?;
                    let holds = holds.unpack_bool().ok_or_else(|| {
                        anyhow::anyhow!(
                            "`{entry}`: the `recognizes` of its `{}` format answers {holds}, not \
                             whether a checkpoint is one",
                            format.name
                        )
                    })?;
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
            if let Some(src) = src {
                formats::note_reads();
                tell_unstated(entry, format, src, &mut eval, heap)?;
            }
        }
        Ok(states)
    })?;
    let passed = formats::PASSED.with(|p| std::mem::take(&mut *p.borrow_mut()));
    let parts = formats::PROBING
        .with(|p| p.borrow_mut().take())
        .expect("the probe holds its parts until it ends");
    let (mut paths, files) = crate::star::tokenizers::IMPORTING
        .with(|i| i.borrow_mut().take())
        .map(|i| (i.read, i.files))
        .unwrap_or_default();
    let declared = declared_parts(model);
    if let Some(part) = parts.keys().find(|p| !declared.parts.contains_key(*p)) {
        anyhow::bail!(
            "`{entry}`: part `{part}` is read but not declared in program(parts=): a model names \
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
    Ok(Probed {
        tokenizers,
        parts,
        passed,
        files,
        states,
    })
}

/// The acted precisions a model states it computes over
/// (`program(..., acts = ...)`): each a stored dtype and the quantization of
/// the activations a product over it reads.
type Acted = Vec<(Dtype, poem_ir::ActQuant)>;

/// What `program(..., acts = ...)` states: for every group alike (a list of
/// acted precisions), or group by group (a dict of a group to one, or a
/// list of them).
enum Acts {
    Every(Acted),
    ByGroup(BTreeMap<String, Acted>),
}

impl Acts {
    /// The acted precisions the group `group` computes over.
    fn of(&self, group: &str) -> &[(Dtype, poem_ir::ActQuant)] {
        match self {
            Acts::Every(acted) => acted,
            Acts::ByGroup(by) => by.get(group).map_or(&[], Vec::as_slice),
        }
    }
}

/// The acts `acts` (`program(..., acts = ...)`) states.
fn acts_of(acts: Value<'_>) -> anyhow::Result<Acts> {
    let said = || {
        anyhow::anyhow!(
            "`program(..., acts = ...)` lists acted precisions (`[dtype.e4m3tile128a8]`), or \
             maps a group to one or a list of them (`{{\"experts\": dtype.nvfp4a4}}`), not {acts}"
        )
    };
    // One acted precision, or a list of them, one a dtype.
    let acted = |value: Value<'_>| -> anyhow::Result<Acted> {
        let items: Vec<Value<'_>> = match starlark::values::list::ListRef::from_value(value) {
            Some(list) => list.iter().collect(),
            None => vec![value],
        };
        let mut by_dtype: Acted = Vec::new();
        for item in items {
            let Some(crate::Precision {
                dtype,
                act: Some(act),
            }) = item
                .downcast_ref::<crate::star::values::PrecisionValue>()
                .map(|p| p.0)
            else {
                return Err(said());
            };
            if by_dtype.iter().any(|(d, _)| *d == dtype) {
                anyhow::bail!("`program(..., acts = ...)` states {dtype:?}'s activations twice");
            }
            by_dtype.push((dtype, act));
        }
        Ok(by_dtype)
    };
    if starlark::values::list::ListRef::from_value(acts).is_some() {
        return Ok(Acts::Every(acted(acts)?));
    }
    let entries = dict_entries(acts).ok_or_else(said)?;
    let mut by_group = BTreeMap::new();
    for (group, value) in entries {
        let group = group.unpack_str().ok_or_else(said)?;
        by_group.insert(group.to_string(), acted(value)?);
    }
    Ok(Acts::ByGroup(by_group))
}

/// The entries of `dict`, if it is one.
fn dict_entries<'v>(dict: Value<'v>) -> Option<Vec<(Value<'v>, Value<'v>)>> {
    starlark::values::dict::DictRef::from_value(dict).map(|d| d.iter().collect())
}

/// The parts `model` declares (`program(..., parts = {...}, exclusive =
/// [...])`): each part's place in the state, and the groups of them served
/// one at most. `model` checked them.
fn declared_parts(model: &OwnedFrozenValue) -> Declared {
    let frozen = model_of(model);
    Declared::of(frozen.parts.to_value(), frozen.exclusive.to_value())
        .expect("`program(...)` checked its parts")
}

/// The media `model` states for each of its parts, by the part's name.
fn declared_media(model: &OwnedFrozenValue) -> BTreeMap<String, Media> {
    let frozen = model_of(model);
    dict_entries(frozen.media.to_value())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|(k, v)| {
            let media = v.downcast_ref::<crate::star::media::MediaValue>()?;
            Some((k.unpack_str()?.to_string(), media.0.clone()))
        })
        .collect()
}

/// The value below `value` at `path`: a field of a struct, or of a
/// module's state, at each step; through an `unless_part`, the value it
/// holds where its part is cut.
fn below<'v>(value: Value<'v>, path: &[&str]) -> Option<Value<'v>> {
    let Some((first, rest)) = path.split_first() else {
        return Some(value);
    };
    let value = unless_part_of(value).map_or(value, |(_, v)| v);
    let value = crate::star::module::Module::from_value(value).map_or(value, |m| m.state);
    let s = starlark::values::structs::StructRef::from_value(value)?;
    let (_, child) = s.iter().find(|(k, _)| k.as_str() == *first)?;
    below(child, rest)
}

/// Whether `value` holds no weight: rows (`state(...)`) and `None` alone,
/// in structs, modules and lists. Any other leaf is taken for a weight.
fn weightless(value: Value<'_>) -> bool {
    if value.is_none() || value.get_type() == "state" {
        return true;
    }
    if let Some(m) = crate::star::module::Module::from_value(value) {
        return weightless(m.state);
    }
    if let Some(members) = by_part_members(value) {
        return members.into_iter().all(|(_, v)| weightless(v));
    }
    if let Some((_, v)) = unless_part_of(value) {
        return weightless(v);
    }
    if let Some(s) = starlark::values::structs::StructRef::from_value(value) {
        return s.iter().all(|(_, v)| weightless(v));
    }
    if let Some(l) = ListRef::from_value(value) {
        return l.iter().all(weightless);
    }
    false
}

/// Each leaf weight declared below `value` (at `path`), by the name its
/// weight is materialized at.
fn leaves<'v>(
    value: Value<'v>,
    path: &str,
    out: &mut Vec<(String, &'v crate::star::module::DeferredLeaf)>,
) {
    let at = |key: &str| {
        if path.is_empty() {
            key.to_string()
        } else {
            format!("{path}.{key}")
        }
    };
    if let Some(leaf) = value.downcast_ref::<crate::star::module::DeferredLeaf>() {
        // A biased leaf's weight is its `.w`, as it is materialized.
        let name = if leaf.bias.is_some() {
            at("w")
        } else {
            path.to_string()
        };
        out.push((name, leaf));
    } else if let Some(m) = crate::star::module::Module::from_value(value) {
        // A wrapper's primary field (a LoRA's `base`) is named as the
        // wrapper is, as it is materialized.
        match (
            m.primary.unpack_str(),
            starlark::values::structs::StructRef::from_value(m.state),
        ) {
            (Some(primary), Some(s)) => s.iter().for_each(|(k, v)| {
                let k = k.as_str();
                let field = if k == primary {
                    path.to_string()
                } else {
                    at(k)
                };
                leaves(v, &field, out);
            }),
            _ => leaves(m.state, path, out),
        }
    } else if let Some(members) = by_part_members(value) {
        // Each part's value under the one name.
        members.into_iter().for_each(|(_, v)| leaves(v, path, out));
    } else if let Some((_, v)) = unless_part_of(value) {
        leaves(v, path, out);
    } else if let Some(s) = starlark::values::structs::StructRef::from_value(value) {
        s.iter().for_each(|(k, v)| leaves(v, &at(k.as_str()), out));
    } else if let Some(l) = ListRef::from_value(value) {
        l.iter()
            .enumerate()
            .for_each(|(i, v)| leaves(v, &at(&i.to_string()), out));
    }
}

/// `value` with the value at `path` `None`: a struct, or a module's state,
/// rebuilt along the way.
fn cleared<'v>(value: Value<'v>, path: &[String], heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
    let Some((first, rest)) = path.split_first() else {
        return Ok(Value::new_none());
    };
    if value.is_none() {
        return Ok(value);
    }
    if let Some(m) = crate::star::module::Module::from_value(value) {
        let state = cleared(m.state, path, heap)?;
        return Ok(heap.alloc(crate::star::module::Module {
            state,
            forward: m.forward,
            spec: m.spec,
            primary: m.primary,
        }));
    }
    let s = starlark::values::structs::StructRef::from_value(value)
        .ok_or_else(|| anyhow::anyhow!("`{first}` is cut from {}, no struct", value.get_type()))?;
    let fields = s
        .iter()
        .map(|(k, v)| {
            let k = k.as_str().to_string();
            let v = if k == *first {
                cleared(v, rest, heap)?
            } else {
                v
            };
            Ok((k, v))
        })
        .collect::<anyhow::Result<Vec<(String, Value<'v>)>>>()?;
    Ok(heap.alloc(starlark::values::structs::AllocStruct(fields)))
}

/// A stretch (`knobs.yarn`) no rope the model states took: refused.
fn unstretched(entry: &str, yarn: Option<u32>) -> anyhow::Result<()> {
    match yarn {
        Some(factor) if !crate::star::layout::STRETCHED.with(std::cell::Cell::get) => {
            anyhow::bail!(
                "`{entry}` states no rope a stretch applies to (`stretched(native)`): it \
                 serves no `-yarn{factor}`"
            )
        }
        _ => Ok(()),
    }
}

/// `state` with its `layers` cut to the first `layers`, fewer than it
/// holds; as it is given none.
fn cut<'v>(state: Value<'v>, layers: Option<u32>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
    let Some(keep) = layers else {
        return Ok(state);
    };
    let s = starlark::values::structs::StructRef::from_value(state)
        .ok_or_else(|| anyhow::anyhow!("a cut to {keep} layers of a state with no `layers`"))?;
    let mut found = false;
    let fields = s
        .iter()
        .map(|(k, v)| {
            if k.as_str() != "layers" {
                return Ok((k.as_str().to_string(), v));
            }
            found = true;
            let all = ListRef::from_value(v)
                .ok_or_else(|| anyhow::anyhow!("the state's `layers` is no list"))?;
            let depth = all.len();
            if keep == 0 || keep as usize >= depth {
                anyhow::bail!(
                    "a cut to {keep} layers of a model {depth} deep: a cut keeps fewer, and one"
                );
            }
            let kept: Vec<Value<'v>> = all.iter().take(keep as usize).collect();
            Ok(("layers".to_string(), heap.alloc(kept)))
        })
        .collect::<anyhow::Result<Vec<(String, Value<'v>)>>>()?;
    if !found {
        anyhow::bail!("a cut to {keep} layers of a state with no `layers`");
    }
    Ok(heap.alloc(starlark::values::structs::AllocStruct(fields)))
}

/// `state` with each of its `by_part` fields the value of the part of it
/// `served` names, or `None` where none is served.
fn picked<'v>(
    state: Value<'v>,
    served: &BTreeSet<String>,
    heap: Heap<'v>,
) -> anyhow::Result<Value<'v>> {
    let Some(s) = starlark::values::structs::StructRef::from_value(state) else {
        return Ok(state);
    };
    if !s.iter().any(|(_, v)| by_part_members(v).is_some()) {
        return Ok(state);
    }
    let fields = s
        .iter()
        .map(|(k, v)| {
            let v = match by_part_members(v) {
                None => v,
                Some(members) => members
                    .into_iter()
                    .find(|(part, _)| served.contains(part))
                    .map_or_else(Value::new_none, |(_, v)| v),
            };
            (k.as_str().to_string(), v)
        })
        .collect::<Vec<_>>();
    Ok(heap.alloc(starlark::values::structs::AllocStruct(fields)))
}

/// `state` with each path of `dead` `None`: a part not served, or what a
/// served part is without.
fn without<'v>(
    state: Value<'v>,
    dead: &[Vec<String>],
    heap: Heap<'v>,
) -> anyhow::Result<Value<'v>> {
    dead.iter()
        .try_fold(state, |state, path| cleared(state, path, heap))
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
    /// The dtype the deployment imports its weights to: a leaf weight
    /// stating no dtype, and none `precisions` names, is held at its
    /// group's dtype as the model's `precisions(target)` states it, else at
    /// this.
    pub weights: Option<Dtype>,
    /// The precision each group of weights (`linear(..., group = ...)`)
    /// quantizes its activations to; a group not named reads them as they
    /// are, so none named quantizes none. `None` leaves it to the model
    /// (`program(..., acts = ...)`). Every group named is one the model declares.
    pub act: Option<BTreeMap<String, poem_ir::ActQuant>>,
    /// The model cut to its first so many layers: its state's `layers`
    /// that many long, fewer than the model's depth.
    pub layers: Option<u32>,
    /// The factor the deployment stretches the model's rope by (YaRN,
    /// `-yarn{f}`): applied to each rope the model states may be stretched
    /// (`stretched(native)`); refused where it states none.
    pub yarn: Option<u32>,
}

/// The activations' quantization a model states of what it stores, set
/// while it is traced or imported, and cleared after.
struct Facts;

impl Facts {
    fn set(acts: BTreeMap<String, poem_ir::ActQuant>) -> Facts {
        crate::star::layout::FACT_ACT.with(|a| *a.borrow_mut() = acts);
        crate::star::layout::FACT_ACTED.with(|a| a.borrow_mut().clear());
        Facts
    }
}

impl Drop for Facts {
    fn drop(&mut self) {
        crate::star::layout::FACT_ACT.with(|a| a.borrow_mut().clear());
        crate::star::layout::FACT_ACTED.with(|a| a.borrow_mut().clear());
    }
}

/// The dtypes a program's declarations read, set while it is evaluated or
/// traced, and the ones before restored after.
struct Held {
    compute: Option<Dtype>,
    precisions: BTreeMap<String, crate::Precision>,
    act: BTreeMap<String, poem_ir::ActQuant>,
    target: Option<Dtype>,
    policy: BTreeMap<String, crate::Precision>,
    stretch: Option<u32>,
    stretched: bool,
}

impl Held {
    fn set(knobs: &Knobs) -> Held {
        Held::with(knobs, BTreeMap::new())
    }

    /// [`Held::set`], each group of weights under `knobs`' target held at
    /// `policy`'s precision.
    fn with(knobs: &Knobs, policy: BTreeMap<String, crate::Precision>) -> Held {
        let compute = knobs.compute.unwrap_or(Dtype::Bf16);
        Held {
            compute: crate::star::layout::COMPUTE.with(|c| c.replace(Some(compute))),
            precisions: crate::star::layout::PRECISIONS
                .with(|p| p.replace(knobs.precisions.clone())),
            act: crate::star::layout::ACT
                .with(|a| a.replace(knobs.act.clone().unwrap_or_default())),
            target: crate::star::layout::TARGET.with(|t| t.replace(knobs.weights)),
            policy: crate::star::layout::POLICY.with(|p| p.replace(policy)),
            stretch: crate::star::layout::STRETCH.with(|s| s.replace(knobs.yarn)),
            stretched: crate::star::layout::STRETCHED.with(|s| s.replace(false)),
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        crate::star::layout::COMPUTE.with(|c| c.set(self.compute));
        crate::star::layout::PRECISIONS
            .with(|p| *p.borrow_mut() = std::mem::take(&mut self.precisions));
        crate::star::layout::ACT.with(|a| *a.borrow_mut() = std::mem::take(&mut self.act));
        crate::star::layout::TARGET.with(|t| t.set(self.target));
        crate::star::layout::POLICY.with(|p| *p.borrow_mut() = std::mem::take(&mut self.policy));
        crate::star::layout::STRETCH.with(|s| s.set(self.stretch));
        crate::star::layout::STRETCHED.with(|s| s.set(self.stretched));
    }
}

/// The files of the program whose entry is `key`, evaluated under `knobs`,
/// and the model its entry binds. The library files `library` holds, which
/// it evaluated under the same `knobs`, are read from it.
fn evaluate(
    source: &Source,
    key: &str,
    args: &Args,
    knobs: &Knobs,
    library: &mut Evaluated,
) -> anyhow::Result<(
    BTreeMap<String, FrozenModule>,
    Vec<String>,
    OwnedFrozenValue,
)> {
    let _held = Held::set(knobs);
    library.freeze("", key, source, Stage::Declare, &mut Vec::new())?;
    let order = library.order_of(key);
    let modules: BTreeMap<String, FrozenModule> = order
        .iter()
        .map(|file| (file.clone(), library.modules[file].clone()))
        .collect();
    // Every file but the entry is a library: a family's file and the
    // helpers under `lib/` alike stay evaluated for the next entry. A
    // library over the entry (a family loading another's file, opened as an
    // entry here) goes with it, as its loads name a file no longer held.
    let over: Vec<String> = library
        .modules
        .keys()
        .filter(|file| library.order_of(file).iter().any(|f| f == key))
        .cloned()
        .collect();
    library.modules.retain(|file, _| !over.contains(file));
    let model = called_model(&modules[key], key, args, knobs.kv.unwrap_or(Dtype::Bf16))?;
    Ok((modules, order, model))
}

/// [`entry_model`], refused where what the entry returns is no model.
fn called_model(
    entry: &FrozenModule,
    key: &str,
    args: &Args,
    kv: Dtype,
) -> anyhow::Result<OwnedFrozenValue> {
    let model = entry_model(entry, key, args, kv)?;
    if model.value().downcast_ref::<FrozenModel>().is_none() {
        anyhow::bail!(
            "`{key}`: `model(...)` returns {}, not `program(state, forward, ...)`",
            model.value().get_type()
        );
    }
    Ok(model)
}

/// The name of the function an entry defines, which is called with the
/// program's arguments.
const ENTRY: &str = "model";

/// The model the entry `entry` (at `key`) makes of `args`: what its
/// `def model(...)` returns, called with them as keyword arguments.
fn entry_model(
    entry: &FrozenModule,
    key: &str,
    args: &Args,
    kv: Dtype,
) -> anyhow::Result<OwnedFrozenValue> {
    let deployed = crate::star::state::DeployedKv(kv);
    let function = entry
        .get(ENTRY)
        .map_err(|e| anyhow::anyhow!("`{key}`: {e}"))?;
    Module::with_temp_heap(|module| -> anyhow::Result<OwnedFrozenValue> {
        {
            let heap = module.heap();
            let function = heap.access_owned_frozen_value(&function);
            let named: Vec<(&str, Value<'_>)> = args
                .iter()
                .map(|(name, arg)| (name, arg_value(arg, heap)))
                .collect();
            let _stage = crate::star::module::StageGuard::enter(Stage::Declare);
            let mut eval = Evaluator::new(&module);
            eval.extra = Some(&deployed);
            let model = eval
                .eval_function(function, &[], &named)
                .map_err(|e| anyhow::anyhow!("`{key}`: `model({args})`: {e}"))?;
            module.set("MODEL", model);
        }
        module
            .freeze()
            .map_err(|e| anyhow::anyhow!("`{key}`: {e:?}"))?
            .get("MODEL")
            .map_err(|e| anyhow::anyhow!("`{key}`: {e}"))
    })
}

/// The model `model` holds, which [`evaluate`] checked is one.
fn model_of(model: &OwnedFrozenValue) -> &FrozenModel {
    model_in(model.value())
}

/// [`model_of`], for a model value on a heap.
fn model_in<'v>(model: Value<'v>) -> &'v FrozenModel {
    model
        .downcast_ref::<FrozenModel>()
        .expect("`evaluate` checked the entry's model is a `program(...)`")
}

/// The state and forward of `model`, a model value on a heap.
fn parts_of(model: Value<'_>) -> (Value<'_>, Value<'_>) {
    if let Some(m) = model.downcast_ref::<Model>() {
        return (m.state, m.forward);
    }
    let m = model_in(model);
    (m.state.to_value(), m.forward.to_value())
}

/// The fields of `model`'s state that hold a tokenizer: name, value, spec.
fn tokenizer_fields(model: &OwnedFrozenValue) -> Vec<(String, FrozenValue, TokenizerSpec)> {
    let frozen = model_of(model);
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

/// Where a program's importer is found.
#[derive(Clone, Copy)]
enum Importers<'a> {
    /// `<entry's stem>.poem` in the first of these directories holding one;
    /// none given, in the `importers/` beside a directory of entries.
    In(&'a [std::path::PathBuf]),
    /// This file.
    File(&'a std::path::Path),
    /// The one of this program, whose files it holds too: it is the same
    /// entry, under other arguments.
    Of(&'a Program),
}

/// The importer of the entry `entry` of `source`: `importers/<its stem>.poem`
/// beside the directory of entries, where there is one.
fn importer_at(source: &Source, entry: &str) -> Option<std::path::PathBuf> {
    let Source::Dir(models) = source else {
        return None;
    };
    importer_in(&models.parent()?.join("importers"), entry)
}

/// The importer of the entry `entry` in the directory of importers
/// `importers`: `<its stem>.poem` there, where there is one.
fn importer_in(importers: &std::path::Path, entry: &str) -> Option<std::path::PathBuf> {
    let stem = entry.rsplit('/').next()?.strip_suffix(".poem")?;
    let file = importers.join(format!("{stem}.poem"));
    file.is_file().then_some(file)
}

/// The `checkpoints(b, s, m)` the importer at `file` defines, for a program
/// of `models`: the file evaluated with what it loads, each by a path
/// relative to it, its family's file `../models/<family>.poem` of `models`
/// (`load("../models/qwen35.poem", "config")`). Where `models` is not the
/// directory beside the importer's, the two are held together in memory,
/// so an importer reads the family it is handed.
fn imported_by(file: &std::path::Path, models: &Source) -> anyhow::Result<OwnedFrozenValue> {
    let file = file
        .canonicalize()
        .map_err(|why| anyhow::anyhow!("the importer {file:?}: {why}"))?;
    let dir = file
        .parent()
        .ok_or_else(|| anyhow::anyhow!("the importer {file:?} is in no directory"))?;
    let name = file
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow::anyhow!("the importer {file:?} has no name"))?;
    let beside = dir.parent().filter(|root| {
        dir.file_name().is_some_and(|n| n == "importers")
            && matches!(models, Source::Dir(held)
                if held.canonicalize().ok().as_deref() == Some(&root.join("models")))
    });
    let source = match beside {
        Some(root) => Source::dir(root),
        None => {
            let importers = crate::star::package::shared_files(dir)?
                .into_iter()
                .map(|(key, text)| (format!("importers/{key}"), text));
            let families = models
                .poems()?
                .into_iter()
                .map(|(key, text)| (format!("models/{key}"), text));
            Source::files(importers.chain(families))?
        }
    };
    let key = source.resolve(None, &format!("importers/{name}"))?;
    let mut library = Evaluated::default();
    library.freeze(".", &key, &source, Stage::Declare, &mut Vec::new())?;
    library.modules[&key]
        .get("checkpoints")
        .map_err(|_| anyhow::anyhow!("the importer {file:?} defines no `checkpoints(b, s, m)`"))
}

/// `model`, a program's model, holding `args` (`m.args`): what its importer
/// is handed.
fn with_args<'v>(model: Value<'v>, args: &Args, heap: Heap<'v>) -> Value<'v> {
    let m = model_in(model);
    let dict: Vec<(&str, Value<'v>)> = args
        .iter()
        .map(|(name, arg)| (name, arg_value(arg, heap)))
        .collect();
    heap.alloc(Model {
        state: m.state.to_value(),
        forward: m.forward.to_value(),
        checkpoints: m.checkpoints.to_value(),
        kv: m.kv.to_value(),
        compute: m.compute.to_value(),
        parts: m.parts.to_value(),
        media: m.media.to_value(),
        exclusive: m.exclusive.to_value(),
        drafting: m.drafting.to_value(),
        precisions: m.precisions.to_value(),
        acts: m.acts.to_value(),
        meta: m.meta.to_value(),
        args: heap.alloc(AllocDict(dict)),
    })
}

/// `arg` as a Starlark value on `heap`.
fn arg_value<'v>(arg: &Arg, heap: Heap<'v>) -> Value<'v> {
    match arg {
        Arg::Bool(b) => Value::new_bool(*b),
        Arg::Int(i) => heap.alloc(*i),
        Arg::Float(f) => heap.alloc(StarlarkFloat(*f)),
        Arg::Str(s) => heap.alloc(s.as_str()),
    }
}

fn checkpoints_of(model: Value<'_>) -> Value<'_> {
    if let Some(m) = model.downcast_ref::<Model>() {
        return m.checkpoints;
    }
    model_in(model).checkpoints.to_value()
}

/// Whether `new` (a program's trace) serves every lane `old` (another
/// trace of it) does: for each pick of a value for every switch they
/// declare, the two pinned to it hash alike ([`poem_ir::lane::lane_hash`]).
/// A switch whose arms one step reads together (a decoder's cross-attention
/// reading the memory stream beside its own tokens) is no lane's: pinned to
/// one value it would cut what the other arm feeds, so it is left unpinned,
/// and the two must leave the same switches so. The number of lanes
/// compared, or the first lane that differs and how.
///
/// # Errors
///
/// The two declare other switches, read other switches' arms together, or
/// a lane differs.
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
            "`old` declares the switches {declared:?}, the program {:?}",
            switches(new)
        ));
    }
    // The switches each reads arms of together: those a pin to one of their
    // values alone leaves a kept node reading a value it cuts.
    let joint = |t: &Recorded| -> Vec<&str> {
        declared
            .iter()
            .filter(|(name, values)| {
                values
                    .iter()
                    .any(|v| pinned(t, &[(name.as_str(), v.as_str())]).is_err())
            })
            .map(|(name, _)| name.as_str())
            .collect()
    };
    let together = joint(old);
    if together != joint(new) {
        return Err(format!(
            "`old` reads the arms of {together:?} together, the program of {:?}",
            joint(new)
        ));
    }
    let mut picks: Vec<Vec<(&str, &str)>> = vec![Vec::new()];
    for (name, values) in declared
        .iter()
        .filter(|(n, _)| !together.contains(&n.as_str()))
    {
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

/// A model's `drafting` (`program(..., drafting = ...)`): each a path of
/// its state's fields (`"mtp"`, `"vlm.draft"`), split at its dots.
fn drafting_of(v: Value<'_>) -> anyhow::Result<Vec<Vec<String>>> {
    let not_paths = || {
        anyhow::anyhow!(
            "`program(..., drafting = ...)` lists the fields of the state its drafting heads are \
             (`[\"mtp\"]`), not {v}"
        )
    };
    let list = ListRef::from_value(v).ok_or_else(not_paths)?;
    list.iter()
        .map(|item| {
            let path = item.unpack_str().ok_or_else(not_paths)?;
            if path.split('.').any(str::is_empty) {
                anyhow::bail!(
                    "`program(..., drafting = ...)`: {path:?} is no path of the state's fields"
                );
            }
            Ok(path.split('.').map(str::to_string).collect())
        })
        .collect()
}

/// The names of the weights and states the drafting heads at `paths` of the
/// named state `state` hold alone: those met below one of them and nowhere
/// else in `state`.
fn drafting_names(state: Value<'_>, paths: &[Vec<String>]) -> BTreeSet<String> {
    fn gather<'v>(
        v: Value<'v>,
        at: &mut Vec<String>,
        paths: &[Vec<String>],
        below: bool,
        drafter: &mut BTreeSet<String>,
        trunk: &mut BTreeSet<String>,
    ) {
        let below = below || paths.iter().any(|p| p == at);
        let mut held = |name: &str| {
            if below {
                drafter.insert(name.to_string());
            } else {
                trunk.insert(name.to_string());
            }
        };
        if let Some(w) = v.downcast_ref::<crate::star::values::WeightValue>() {
            held(&w.0.name);
            return;
        }
        if let Some(a) = v.downcast_ref::<crate::star::values::AdapterWeightValue>() {
            held(&a.0.name);
            return;
        }
        if let Some(s) = v.downcast_ref::<crate::star::state::StateValue>() {
            held(&s.0.name);
            return;
        }
        use starlark::values::structs::StructRef;
        use starlark::values::tuple::TupleRef;
        let mut children: Vec<(Option<String>, Value<'v>)> = Vec::new();
        if let Some(m) = crate::star::module::Module::from_value(v) {
            match (m.primary.unpack_str(), StructRef::from_value(m.state)) {
                (Some(p), Some(fields)) => children.extend(fields.iter().map(|(k, x)| {
                    let k = k.as_str();
                    ((k != p).then(|| k.to_string()), x)
                })),
                _ => children.push((None, m.state)),
            }
        } else if let Some(members) = by_part_members(v) {
            children.extend(members.into_iter().map(|(_, x)| (None, x)));
        } else if let Some(fields) = StructRef::from_value(v) {
            children.extend(
                fields
                    .iter()
                    .map(|(k, x)| (Some(k.as_str().to_string()), x)),
            );
        } else if let Some(items) = ListRef::from_value(v) {
            children.extend(
                items
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (Some(i.to_string()), x)),
            );
        } else if let Some(items) = TupleRef::from_value(v) {
            children.extend(
                items
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (Some(i.to_string()), x)),
            );
        } else if let Some(entries) = dict_entries(v) {
            children.extend(entries.into_iter().map(|(k, x)| {
                let key = k.unpack_str().map_or_else(|| k.to_string(), str::to_string);
                (Some(key), x)
            }));
        }
        for (key, x) in children {
            let pushed = key.map(|key| at.push(key)).is_some();
            gather(x, at, paths, below, drafter, trunk);
            if pushed {
                at.pop();
            }
        }
    }
    let (mut drafter, mut trunk) = (BTreeSet::new(), BTreeSet::new());
    gather(
        state,
        &mut Vec::new(),
        paths,
        false,
        &mut drafter,
        &mut trunk,
    );
    drafter.retain(|name| !trunk.contains(name));
    drafter
}

/// A model's `meta` (`program(..., meta = ...)`) as JSON: a dict keyed by
/// strings whose values are plain (a bool, an int, a finite float, a string,
/// `None`, or a list or such dict of them).
fn meta_of(v: Value<'_>) -> anyhow::Result<String> {
    if dict_entries(v).is_none() {
        anyhow::bail!(
            "`program(..., meta = ...)` is a dict of what the model publishes, not {}",
            v.get_type()
        );
    }
    fn plain(v: Value<'_>, at: &str) -> anyhow::Result<()> {
        if v.is_none() || v.get_type() == "bool" || v.get_type() == "int" {
            return Ok(());
        }
        if v.unpack_str().is_some() {
            return Ok(());
        }
        if let Some(f) = v.downcast_ref::<StarlarkFloat>() {
            if f.0.is_finite() {
                return Ok(());
            }
            anyhow::bail!(
                "`program(..., meta = ...)`: `{at}` is a finite float, not {}",
                f.0
            );
        }
        if let Some(list) = ListRef::from_value(v) {
            for (i, item) in list.iter().enumerate() {
                plain(item, &format!("{at}[{i}]"))?;
            }
            return Ok(());
        }
        if let Some(entries) = dict_entries(v) {
            for (key, item) in entries {
                let key = key.unpack_str().ok_or_else(|| {
                    let dict = if at.is_empty() {
                        "it".to_string()
                    } else {
                        format!("`{at}`")
                    };
                    anyhow::anyhow!(
                        "`program(..., meta = ...)`: {dict} is keyed by strings, not {key}"
                    )
                })?;
                let at = if at.is_empty() {
                    key.to_string()
                } else {
                    format!("{at}.{key}")
                };
                plain(item, &at)?;
            }
            return Ok(());
        }
        anyhow::bail!(
            "`program(..., meta = ...)`: `{at}` is a bool, an int, a float, a string, None, or a \
             list or dict of them, not {}",
            v.get_type()
        )
    }
    plain(v, "")?;
    v.to_json()
        .map_err(|e| anyhow::anyhow!("`program(..., meta = ...)`: {e}"))
}

/// The codes each group of an affine bank stored as `dtype` holds
/// (`declare`'s planes), `None` for a dtype stored by no such groups.
fn affine_group(dtype: Dtype) -> Option<u64> {
    match dtype {
        Dtype::U8g32 | Dtype::U4g32 | Dtype::U2g32 | Dtype::I4g32 | Dtype::I8g32 => Some(32),
        Dtype::U4g64 | Dtype::U8g64 | Dtype::U2g64 => Some(64),
        Dtype::U2g128 => Some(128),
        _ => None,
    }
}

/// The rows of the widest pass no guest cuts, as the program's inputs state
/// it, which a fire top must hold: a row input it bounds (`rows = most(n)`,
/// Whisper's encoder over its 1500 rows), which a float lane reads out in one
/// fire; those stating the lanes that pass carries (`lanes = k`) together (a
/// decoder's queries beside the latents they read); or a picture of its one
/// size ([`poem_ir::Trace::whole_pictures`]).
fn whole_pass(trace: &poem_ir::Trace) -> Option<u32> {
    let read: std::collections::BTreeSet<u32> = (trace.values.iter())
        .filter_map(|decl| match decl.def {
            poem_ir::Def::Input(poem_ir::RuntimeInput::Guest {
                id,
                axis: poem_ir::InputAxis::Row,
                ..
            }) => Some(id),
            _ => None,
        })
        .collect();
    let (mut widest, mut together) = (trace.whole_pictures(), 0u64);
    for id in read {
        let Some(input) = trace.inputs.get(id as usize) else {
            continue;
        };
        let rows = match input.rows {
            Some(poem_ir::RowCount::Exact(n)) => Some(n),
            rows => rows.and_then(poem_ir::RowCount::most),
        };
        let Some(rows) = rows.map(u64::from) else {
            continue;
        };
        widest = widest.max(rows);
        together += rows * u64::from(input.lanes.unwrap_or(0));
    }
    let rows = widest.max(together);
    (rows > 0).then(|| u32::try_from(rows).unwrap_or(u32::MAX))
}
