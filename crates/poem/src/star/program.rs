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
use starlark::values::structs::AllocStruct;

use crate::star::media::{Image, Media};

use crate::args::{DTYPE, DTYPES, EXPERTS_DTYPE, KV_DTYPE};
use crate::star::formats::PartReads;
use crate::star::module::Stage;
use crate::star::package::Evaluated;
use crate::star::source::Source;
use crate::star::stored::At;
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
    /// What a load and an import of it warn of, a line each.
    pub(crate) warns: V,
    /// What it publishes of itself to its guests (`{"latent": {"channels":
    /// 32}}`): a dict of plain values the host passes on as JSON, unread.
    pub(crate) meta: V,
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
            warns: self.warns.freeze(freezer)?,
            meta: self.meta.freeze(freezer)?,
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
            "warns" => Some(self.warns.to_value()),
            "meta" => Some(self.meta.to_value()),
            _ => None,
        }
    }

    fn dir_attr(&self) -> Vec<String> {
        vec![
            "checkpoints".into(),
            "compute".into(),
            "drafting".into(),
            "exclusive".into(),
            "forward".into(),
            "kv".into(),
            "media".into(),
            "meta".into(),
            "parts".into(),
            "state".into(),
            "warns".into(),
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
    /// whose weights and states no trunk layer reads; `warns`, the lines a
    /// load and an import of it warn with; `meta`, what it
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
        #[starlark(require = named, default = NoneOr::None)] warns: NoneOr<Value<'v>>,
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
        let warns = warns
            .into_option()
            .unwrap_or_else(|| heap.alloc(AllocList::EMPTY));
        warns_of(warns)?;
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
            warns,
            meta,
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
    /// what the program was built with, an importer's `c.args`.
    built: Args,
    /// The `checkpoints(b, s, c)` of the importer that reads a release onto
    /// it ([`importer_at`]), where there is one.
    importer: Option<Importer>,
    /// The file that importer was read from.
    importer_file: Option<std::path::PathBuf>,
    /// The arguments its entry's `model(...)` takes.
    takes: BTreeSet<String>,
    modules: BTreeMap<String, FrozenModule>,
    order: Vec<String>,
    model: OwnedFrozenValue,
    tokenizers: BTreeMap<String, (TokenizerSpec, Vec<String>)>,
    /// Where each its release does not hold lies, as its importer says it.
    elsewhere: BTreeMap<String, String>,
    /// What of a release it is served without, and where that lies.
    left_out: Vec<(String, Vec<String>)>,
    /// The checkpoint's files its import reads, where it names them.
    files: Option<Vec<Vec<String>>>,
    /// Whether a checkpoint holding none of them is read whole.
    or_whole: bool,
    /// The files beside them it does not read, and why.
    refused: BTreeMap<String, String>,
    parts: PartReads,
    /// Each part's place in the state, and the groups served one at most.
    declared: Declared,
    /// The parts whose field holds no weight (a drafter's rows alone):
    /// served whatever a checkpoint holds.
    weightless: BTreeSet<String>,
    /// The leaf weights (`linear`, `embed`, `expert_bank`), by path: those a
    /// deployment's precisions hold.
    held: BTreeSet<String>,
    /// The fields of the state that are `by_part`.
    by_part: BTreeSet<String>,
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

/// What each weight is stored at, and those left plain ([`Program::laid`]).
type LaidApart = (BTreeMap<String, crate::Precision>, Vec<(String, u64)>);

/// How a program fares over a checkpoint, as far as its first reads tell
/// ([`Program::fits`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fit {
    /// No format the model lists reads the checkpoint.
    Foreign,
    /// It needs a tensor the checkpoint lacks or holds at another shape, or
    /// its importer refuses the checkpoint in its own words.
    Misfit(String),
    /// Its importer stopped by a fault of its own, which tells nothing of the
    /// checkpoint: the error, its file and line.
    Broken(String),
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

/// What an importer's own `fail(...)` says, without the trace of where it
/// said it (`RUST_BACKTRACE` asks for that); none for any other error.
fn own_words(e: &starlark::Error) -> Option<String> {
    let starlark::ErrorKind::Fail(why) = e.kind() else {
        return None;
    };
    if std::env::var_os("RUST_BACKTRACE").is_some_and(|asked| asked != "0") {
        return None;
    }
    let why = format!("{why:#}");
    Some(why.strip_prefix("fail: ").unwrap_or(&why).to_string())
}

/// The seconds of a clip a program that speaks is seated for at the most.
const SPOKEN_SECONDS: u32 = 60;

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
    /// at `importer` (its `checkpoints(b, s, c)`), whatever importer the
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
        let called = parameters.is_some();
        let takes: BTreeSet<String> = parameters.into_iter().flatten().collect();
        for (name, arg) in args.iter() {
            // (the host's to read, where the entry names none: `host_reads`)
            if ![DTYPE, KV_DTYPE].contains(&name) || takes.contains(name) {
                built.set(name, arg.clone());
            }
        }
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
        if args.kv()?.is_some()
            && !takes.contains(KV_DTYPE)
            && !crate::star::state::keeps_kv(model_of(&model).state.to_value())
        {
            anyhow::bail!("`{key}`: `{KV_DTYPE}` is asked of a model that keeps no kv");
        }
        let Probed {
            tokenizers,
            parts: read,
            files,
            or_whole,
            refused,
            elsewhere,
            left_out,
            ..
        } = probe(&key, &model, &built, importer.as_ref(), None)?;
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
        let held = declared_leaves.into_iter().map(|(path, _)| path).collect();
        let by_part = starlark::values::structs::StructRef::from_value(state)
            .map(|s| {
                s.iter()
                    .filter(|(_, v)| by_part_members(*v).is_some())
                    .map(|(k, _)| k.as_str().to_string())
                    .collect()
            })
            .unwrap_or_default();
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
            takes,
            modules,
            order,
            model,
            tokenizers,
            elsewhere,
            left_out,
            files,
            or_whole,
            refused,
            parts,
            declared,
            weightless,
            held,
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
            Some(kv) if self.takes.contains(KV_DTYPE) && self.args.get(KV_DTYPE).is_none() => {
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
    /// (`{"packed": [True, False]}`), as the release stores it first and as
    /// plain values last, which an import that recodes takes.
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

    /// The program in the forms an import that recodes takes
    /// ([`Self::forms`]'s last).
    ///
    /// # Errors
    ///
    /// The entry does not open so.
    pub fn as_values(&self) -> anyhow::Result<Program> {
        let args = (self.forms().into_iter())
            .filter_map(|(form, mut values)| Some((form, values.pop()?)))
            .fold(self.args().clone(), |args, (form, value)| {
                args.with(&form, value)
            });
        self.with_args(&args)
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
    /// the directory is. Each is the names it may lie under, the first held
    /// read.
    #[must_use]
    pub fn checkpoint_files(&self) -> Option<&[Vec<String>]> {
        self.files.as_deref()
    }

    /// Of [`Program::checkpoint_files`], those read of a checkpoint that `held`
    /// says holds a file or not: `None` too where it holds none of them and
    /// the import reads such a one whole (`or_whole`), a release's other
    /// layout.
    pub fn files_read(&self, held: impl Fn(&str) -> bool) -> Option<&[Vec<String>]> {
        let files = self.checkpoint_files()?;
        let any = || files.iter().flatten().any(|name| held(name));
        (!self.or_whole || any()).then_some(files)
    }

    /// The file the checkpoint at `dir` holds that this program does not read,
    /// where it lacks the first of those it does, and why (`refused`).
    #[must_use]
    pub fn refused_at(&self, dir: &std::path::Path) -> Option<(&str, &str)> {
        let first = self.checkpoint_files()?.first()?;
        if first.iter().any(|name| dir.join(name).is_file()) {
            return None;
        }
        (self.refused.iter())
            .find(|(name, _)| {
                let alone = std::path::Path::new(name).file_name();
                dir.join(name).is_file() || alone.is_some_and(|at| dir.join(at).is_file())
            })
            .map(|(name, why)| (name.as_str(), why.as_str()))
    }

    /// [`Program::files_read`] of the checkpoint at `path`.
    #[must_use]
    pub fn files_read_at(&self, path: &std::path::Path) -> Option<&[Vec<String>]> {
        self.files_read(|name| path.join(name).is_file())
    }

    /// The model's tokenizers: each field of its state that holds one, by the
    /// field's name, with the paths `checkpoints(b, s)` reads it from (none
    /// when it states none, so the checkpoint's source must be given apart).
    #[must_use]
    pub fn tokenizers(&self) -> &BTreeMap<String, (TokenizerSpec, Vec<String>)> {
        &self.tokenizers
    }

    /// What of a release the program is served without, in the importer's
    /// words, each with how the names of its tensors begin, or its files and
    /// folders.
    #[must_use]
    pub fn left_out(&self) -> &[(String, Vec<String>)] {
        &self.left_out
    }

    /// The release that holds `what` (a tokenizer by its field, a file by its
    /// path), which an import reads at `path` of its own release's folder, the
    /// commit it is read at and the name it has there: as the importer states
    /// it for what its release does not hold (`elsewhere = "org/repo@commit"`,
    /// or `"org/repo@commit:file"`).
    #[must_use]
    pub fn elsewhere<'a>(
        &'a self,
        what: &str,
        path: &'a str,
    ) -> Option<crate::star::Elsewhere<'a>> {
        crate::star::tokenizers::held_at(self.elsewhere.get(what)?, path)
    }

    /// What the model publishes of itself to its guests (`program(..., meta =
    /// ...)`), as JSON: `{}` where it states nothing.
    #[must_use]
    pub fn meta(&self) -> String {
        meta_of(self.frozen_model().meta.to_value()).expect("checked when the model was made")
    }

    /// The kv dtype the program is asked to keep (`-a kv_dtype=e4m3`), whether
    /// its entry takes the argument or not, else the one the model prefers
    /// (`program(..., kv = ...)`), if it states one; f32 where neither says
    /// and it is asked to compute in f32.
    #[must_use]
    pub fn kv(&self) -> Option<Dtype> {
        let asked = self.args.kv().expect("checked when the program was opened");
        let preferred = self.frozen_model().kv.to_value();
        asked
            .or_else(|| preferred.downcast_ref::<DtypeValue>().map(|d| d.0))
            .or_else(|| self.asked().filter(|&at| at == Dtype::F32))
    }

    /// The float the program was asked to compute in (`-a dtype=f32`), if
    /// any: one naming a quantization of its products' activations is theirs.
    fn asked(&self) -> Option<Dtype> {
        self.args.get(DTYPE).and_then(float_named)
    }

    /// The dtype the model computes in: the one it is asked to, else its
    /// release's (`program(..., compute = ...)`), if it states one.
    #[must_use]
    pub fn compute(&self) -> Option<Dtype> {
        self.asked().or_else(|| self.stated_compute())
    }

    fn stated_compute(&self) -> Option<Dtype> {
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
        let dead = self.dead(&knobs)?;
        let served = self.served(&knobs)?;
        let (_, _, model) = evaluate(
            &self.source,
            &self.entry,
            &self.args_under(&knobs),
            &knobs,
            &mut Evaluated::default(),
        )?;
        let _held = Held::set(&knobs);
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(&model);
            let (state, forward) = parts_of(model);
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
            let meta = self.meta();
            let _sizes = crate::meta::Sized::hold(&meta);
            let mut traced = crate::star::run::traced_root(name, states, &mut eval, m, platform)
                .map_err(|why| self.read_unserved(why, &served))?;
            let image = self
                .media(&knobs)
                .into_values()
                .map(|Media::Image(image)| image)
                .next();
            traced.facts.image_block = image.as_ref().map(|image| image.block);
            // A trace whose readings do not resolve is refused by the compiler.
            let classes = poem_ir::resolve_classes(&traced).ok();
            traced.facts.split_picture_rows = image.is_some()
                && (classes.as_ref()).is_some_and(|classes| traced.cuts_pictures(classes));
            traced.facts.prompt_state = (classes.as_ref()).is_some_and(|classes| {
                traced.state_is_of(classes, &crate::meta::prompt_readings(&meta))
            });
            let heard = crate::meta::second_heard(&meta).filter(|&(_, voxels)| voxels > 0);
            // (a clip it is given past its ear, or to speak by)
            let given = |id: u32| {
                use poem_ir::RowCount::{Most, Sized};
                match traced.inputs.get(id as usize)?.rows {
                    Some(Most(most) | Sized { most, of: None }) if !crate::meta::draws(&meta) => {
                        crate::meta::second_given(&meta, most)
                    }
                    _ => None,
                }
            };
            for decl in &traced.values {
                if let poem_ir::Def::Input(poem_ir::RuntimeInput::Guest {
                    id,
                    axis: poem_ir::InputAxis::Voxel,
                    width,
                    ..
                }) = decl.def
                    && let Some(voxels) = (heard.filter(|&(of, _)| of == width))
                        .map(|(_, voxels)| voxels)
                        .or_else(|| given(id))
                    && !traced.facts.seconds.iter().any(|&(at, _)| at == id)
                {
                    traced.facts.seconds.push((id, voxels));
                }
            }
            traced.facts.whole_clips = crate::meta::hears_windows(&meta);
            traced.facts.speaks = crate::meta::speaks(&meta);
            // A text is spoken in clips, cut by what is seated: a minute of one
            // is seated at the most, and the rest of the room is the load's.
            if traced.facts.speaks {
                for &(id, second) in &traced.facts.seconds {
                    if let Some(poem_ir::RowCount::Most(most)) =
                        (traced.inputs.get_mut(id as usize)).and_then(|input| input.rows.as_mut())
                    {
                        *most = (*most).min(second.saturating_mul(SPOKEN_SECONDS));
                    }
                }
            }
            traced.facts.picture_rows = (image.as_ref())
                .filter(|_| !traced.facts.split_picture_rows)
                .and_then(Image::largest_span);
            let picture = traced.picture_patch();
            let guided = crate::meta::default_lanes(&meta);
            let mut latent = crate::meta::latent_rows(
                &meta,
                picture,
                // (a denoiser of a row a latent is held to its guided pair)
                if picture == Some(1) { guided } else { 1 },
            );
            // (a decoder that carries no state makes its clip in one pass)
            let carries =
                (traced.caches.iter()).any(|row| matches!(row, poem_ir::CacheRow::State { .. }));
            if let Some(latent) = latent.as_mut().filter(|_| !carries)
                && let (Some(decode), Some(whole)) = (latent.fire.decode.as_mut(), latent.whole)
            {
                decode.frames = [whole, 0];
                // (each value an f32)
                decode.beside = (latent.latent).map_or(0, |(channels, voxels)| {
                    u64::from(traced.voxels_beside(channels)) * voxels * 4
                });
            }
            // (a latent space's passes are its own to size)
            let whole = classes.as_ref().filter(|_| latent.is_none());
            let [stated, longest] = whole_pass(&traced, whole);
            // (one of no latent space, a voice's, at the length it states)
            let drawn = (picture == Some(1) && latent.is_none() && guided > 1).then_some(stated);
            let longest = longest.max(drawn.map_or(0, |rows| rows.saturating_mul(guided)));
            traced.facts.fire_rows = Some(stated.max(longest))
                .filter(|&rows| rows > 0)
                .max(latent.as_ref().map(|latent| latent.most));
            // What a fire top must hold (`Facts::default_pass`), where its
            // widest pass is past it: a still's or a clip's at its default,
            // or what its inputs state beside a longer position table; a
            // pass of one size leaves it to `fire_rows`.
            traced.facts.default_rows = latent
                .as_ref()
                .map(|latent| latent.default)
                .or_else(|| (stated < longest).then_some(stated))
                .filter(|&default| Some(default) < traced.facts.fire_rows);
            traced.facts.default_fire =
                (latent.as_ref().map(|latent| latent.fire)).or(drawn.map(|rows| {
                    poem_ir::DefaultFire {
                        lanes: guided,
                        patches: rows,
                        voxels: rows,
                        text: 0,
                        streams: 0,
                        decode: None,
                    }
                }));
            traced.facts.draws = traced.facts.default_fire.is_some() || crate::meta::draws(&meta);
            traced.facts.cut_rows = latent.map_or(Vec::new(), |latent| latent.cuts);
            traced.facts.picture_ceilings = traced.values.iter().any(|decl| {
                matches!(
                    decl.def,
                    poem_ir::Def::Input(poem_ir::RuntimeInput::PictureEnds)
                )
            });
            unstretched(&self.entry, knobs.yarn)?;
            if let Some(path) = knobs.adapters.keys().find(|path| {
                let own = |bank: &str| bank.rsplit_once('.').is_some_and(|(at, _)| at == *path);
                !traced.banks.iter().any(|held| own(&held.name))
            }) {
                anyhow::bail!(
                    "`{}`: no adapter corrects `{path}`: the forward reads its weight otherwise \
                     than by calling the `linear`, or selecting of the `expert_bank`, it is, or it \
                     has none there",
                    self.entry
                );
            }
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

    /// What its importer's functions are handed of it ([`Importer::dimensions`]).
    fn dimensions<'v>(
        &self,
        eval: &mut Evaluator<'v, '_, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let importer = self.importer.as_ref().expect("an importer asks");
        (importer.dimensions(&self.built, eval, heap))
            .map_err(|e| anyhow::anyhow!("`{}`: {e:#}", self.entry))
    }

    /// The driver its importer names (`serves`), where it names one: its
    /// file, and the arguments it reads, as a JSON object. `src` is the
    /// release imported, whose configuration they may be read from
    /// (`config_value`).
    pub fn driver(
        &self,
        src: Option<&ztensor::Source>,
    ) -> anyhow::Result<Option<(String, String)>> {
        use crate::star::formats;
        /// The release read while `serves` runs, cleared after.
        struct Reading;
        impl Drop for Reading {
            fn drop(&mut self) {
                formats::SOURCE.with(|s| *s.borrow_mut() = None);
            }
        }
        let Some(serves) = self.importer.as_ref().and_then(|i| i.serves.as_ref()) else {
            return Ok(None);
        };
        let _reading = src.map(|src| {
            formats::SOURCE.with(|s| *s.borrow_mut() = Some(formats::Snapshot::of(src)));
            Reading
        });
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let serves = heap.access_owned_frozen_value(serves);
            let named = if serves.unpack_str().is_some() {
                serves
            } else {
                let c = self.dimensions(&mut eval, heap)?;
                eval.eval_function(serves, &[c], &[]).map_err(|e| {
                    anyhow::anyhow!("`{}`: its importer's `serves(c)`: {e}", self.entry)
                })?
            };
            let refused = || {
                anyhow::anyhow!(
                    "`{}`: its importer's `serves` names no `.wasm`, alone or with a dict of its \
                     arguments: {named}",
                    self.entry
                )
            };
            let (file, args) = match starlark::values::tuple::TupleRef::from_value(named)
                .map(starlark::values::tuple::TupleRef::content)
            {
                Some([file, args]) if dict_entries(*args).is_some() => (*file, meta_of(*args)?),
                Some(_) => return Err(refused()),
                None => (named, "{}".to_string()),
            };
            let file = (file.unpack_str())
                .filter(|file| file.ends_with(".wasm"))
                .ok_or_else(refused)?;
            Ok(Some((file.to_string(), args)))
        })
    }

    /// [`Program::import_lowered`], the release read by the importer at
    /// `importer` (its `checkpoints(b, s, c)`, `c` this program's dimensions),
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
        importer: Option<Importer>,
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
                or_whole: false,
                refused: BTreeMap::new(),
                elsewhere: BTreeMap::new(),
                left_out: Vec::new(),
            });
        });
        let _reading = Reading;
        let _held = Held::set(&knobs);
        let mut contract = Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let model = heap.access_owned_frozen_value(&model);
            let (state, forward) = parts_of(model);
            let state = picked(state, &served, heap)
                .and_then(|state| without(state, &dead, heap))
                .and_then(|state| cut(state, knobs.layers, heap))
                .map_err(failed)?;
            let checkpoints = match &importer {
                Some(own) => heap.access_owned_frozen_value(&own.checkpoints),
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
                None => match own_words(&e) {
                    Some(why) => crate::import::Error::Said(why),
                    None => illegible(format!("{e}")),
                },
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
            let listed = match &importer {
                Some(importer) => {
                    let c = (importer.dimensions(&self.built, &mut eval, heap))
                        .map_err(|e| illegible(format!("{e:#}")))?;
                    eval.eval_function(checkpoints, &[b, named, c], &[])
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
            let listed = Listed::of(listed, importer.as_ref(), heap).map_err(failed)?;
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
                            let held =
                                held.map_err(|e| own_words(&e).unwrap_or_else(|| format!("{e}")))?;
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

    /// The path of each `linear` the program holds under `knobs`: what
    /// [`Knobs::adapters`] names it by.
    pub fn linears(&self, platform: Platform, knobs: &Knobs) -> anyhow::Result<BTreeSet<String>> {
        use crate::star::paths::LINEARS;
        LINEARS.with(|l| *l.borrow_mut() = Some(BTreeSet::new()));
        let traced = self.trace("", platform, knobs);
        let linears = LINEARS.with(|l| l.borrow_mut().take());
        traced.map(|_| linears.unwrap_or_default())
    }

    /// The head of a program that reads its embedding as one: the path an
    /// adapter corrects it by, its outputs and its inputs. None where its head
    /// is a `linear`, or it has several of the kind.
    fn tied_head(&self) -> anyhow::Result<Option<(String, [usize; 2])>> {
        use crate::star::paths::TIED;
        TIED.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let traced = self.trace("", Platform::Cuda, &Knobs::default());
        let tied = TIED.with(|t| t.borrow_mut().take()).unwrap_or_default();
        traced?;
        Ok(match <[_; 1]>::try_from(tied) {
            Ok([head]) => Some(head),
            Err(_) => None,
        })
    }

    /// The original context a rope of the program is turned within where no
    /// sequence past `context` is served, though the model reaches further;
    /// none where its ropes turn alike at any.
    pub fn turned_within(
        &self,
        platform: Platform,
        knobs: &Knobs,
        context: u32,
    ) -> anyhow::Result<Option<u32>> {
        use crate::star::layout::WITHIN;
        let knobs = Knobs {
            context: Some(context),
            ..knobs.clone()
        };
        WITHIN.set(None);
        self.trace("", platform, &knobs)?;
        Ok(WITHIN.take())
    }

    /// The `linear`s its importer reads of a release.
    pub fn read_linears(&self) -> anyhow::Result<Vec<Linear>> {
        let (mut leaves, adapting) = self.surveyed(BTreeMap::new(), false)?;
        Ok((adapting.linears.into_iter())
            .map(|(weight, (path, experts, shape))| Linear {
                path,
                experts,
                shape,
                tensors: (leaves.remove(&weight)).map_or(Vec::new(), |(_, names, _)| names),
            })
            .collect())
    }

    /// What its importer leaves unread, told with no release at hand: each
    /// format it cannot read by, and each weight whose values the model does
    /// not state that no format reads.
    pub fn unread(&self) -> anyhow::Result<Vec<String>> {
        // Once of a release that holds nothing beside what is read unasked, and
        // once of one that holds what is asked after.
        let (leaves, least) = self.surveyed(BTreeMap::new(), false)?;
        let (more, most) = self.surveyed(BTreeMap::new(), true)?;
        let weights = self.declared_weights(&Knobs::default(), &[])?;
        let read = |name: &str| leaves.contains_key(name) || more.contains_key(name);
        let unread = (weights.iter())
            .filter(|w| w.values.is_none() && !read(&w.name))
            .map(|w| format!("no format reads `{}`", w.name));
        let failed = least.failed.into_iter().chain(most.failed);
        Ok(failed.chain(unread).collect())
    }

    /// What the importer reads each weight of, told of a release of which
    /// `shapes` alone are known, `whole` as [`Adapting::whole`].
    fn surveyed(
        &self,
        shapes: crate::import::lay::Shapes,
        whole: bool,
    ) -> anyhow::Result<(
        crate::star::formats::LeafReads,
        crate::star::formats::Adapting,
    )> {
        use crate::star::formats::{ADAPTING, Adapting, LEAVES};
        struct Surveyed;
        impl Drop for Surveyed {
            fn drop(&mut self) {
                LEAVES.with(|l| *l.borrow_mut() = None);
                ADAPTING.with(|a| *a.borrow_mut() = None);
            }
        }
        LEAVES.with(|l| *l.borrow_mut() = Some(BTreeMap::new()));
        ADAPTING.with(|a| {
            *a.borrow_mut() = Some(Adapting {
                shapes,
                whole,
                ..Adapting::default()
            });
        });
        let _surveyed = Surveyed;
        let importer = self.importer.as_ref();
        probe(&self.entry, &self.model, &self.built, importer, None)?;
        Ok((
            LEAVES.with(|l| l.borrow_mut().take()).unwrap_or_default(),
            ADAPTING.with(|a| a.borrow_mut().take()).unwrap_or_default(),
        ))
    }

    /// Where adapters trained on a release's tensors `shapes` correct this
    /// program: each `linear` read of any of them, and of which rows and
    /// columns. No checkpoint is read; the importer says it.
    pub fn sites(&self, shapes: &crate::import::lay::Shapes) -> anyhow::Result<Sites> {
        // A trainer may have loaded the release under another prefix than it
        // is stored under: the tensor of the same layer and leaf is meant,
        // where the importer reads one such.
        let (leaves, _) = self.surveyed(shapes.clone(), false)?;
        let read: BTreeSet<&str> = (leaves.values())
            .flat_map(|(_, names, _)| names.iter().map(String::as_str))
            .collect();
        let mut named: BTreeMap<String, String> = BTreeMap::new();
        for name in shapes.keys() {
            let tail = |name: &str| name.rfind("layers.").map(|at| name[at..].to_string());
            let alike = || {
                let own = tail(name)?;
                let mut alike = read.iter().filter(|n| tail(n).as_deref() == Some(&own));
                alike.next().filter(|_| alike.next().is_none())
            };
            let stored = match read.contains(name.as_str()) {
                true => name.as_str(),
                false => alike().copied().unwrap_or(name),
            };
            anyhow::ensure!(
                named.insert(stored.to_string(), name.clone()).is_none(),
                "`{name}` and another tensor are both `{stored}` in the release"
            );
        }
        let asked = |stored: &str| named.get(stored).map_or(stored, String::as_str).to_string();
        let shapes: crate::import::lay::Shapes = (named.iter())
            .map(|(stored, name)| (stored.clone(), shapes[name]))
            .collect();
        let (leaves, adapting) = self.surveyed(shapes.clone(), false)?;
        let mut sites = Vec::new();
        let mut elsewhere = BTreeMap::new();
        for (weight, (_, names, _)) in &leaves {
            let corrected: Vec<&String> =
                names.iter().filter(|n| shapes.contains_key(*n)).collect();
            if corrected.is_empty() {
                continue;
            }
            let Some((path, experts, shape)) = adapting.linears.get(weight) else {
                elsewhere.extend(corrected.into_iter().map(|n| (asked(n), weight.clone())));
                continue;
            };
            let legs = match adapting.laid.get(weight) {
                Some(expr) => crate::import::lay::legs(expr, *shape, &shapes),
                None => Err("its importer does not say how it is laid out".to_string()),
            };
            sites.push(Site {
                path: path.clone(),
                experts: *experts,
                shape: *shape,
                legs: legs.map(|legs| {
                    (legs.into_iter())
                        .map(|leg| crate::import::lay::Leg {
                            tensor: asked(&leg.tensor),
                            ..leg
                        })
                        .collect()
                }),
            });
        }
        // A trainer names the head of a model that ties it to the embedding
        // too: the head alone is corrected, by a place of its own.
        let head = shapes.iter().find(|(name, _)| {
            let own = |site: &Site| {
                let legs = site.legs.as_ref().map_or(&[][..], Vec::as_slice);
                legs.iter().any(|leg| leg.tensor == asked(name))
            };
            name.ends_with("lm_head.weight") && !sites.iter().any(own)
        });
        if let Some((name, given)) = head
            && let Some((path, shape)) = self.tied_head()?
        {
            elsewhere.remove(&asked(name));
            let legs = match *given == shape {
                true => Ok(vec![crate::import::lay::Leg {
                    tensor: asked(name),
                    turned: false,
                    rows: (0..shape[0]).collect(),
                    cols: (0..shape[1]).collect(),
                }]),
                false => Err(format!("it is {shape:?}, and the adapter's is {given:?}")),
            };
            sites.push(Site {
                path,
                experts: 1,
                shape,
                legs,
            });
        }
        Ok(Sites {
            sites,
            elsewhere,
            failed: (adapting.failed.into_iter().next()).filter(|_| !adapting.told),
        })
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
            (_, Err(why)) => match why.downcast_ref::<crate::star::formats::Broken>() {
                Some(_) => Fit::Broken(format!("{why:#}")),
                None => Fit::Misfit(format!("{why:#}")),
            },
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
    /// stored at two dtypes is refused, and one its importer states plain
    /// whatever is stored is left out. A weight stored f32 or f16
    /// is left out too: the kernels compute at one float dtype, so a
    /// release's wide tensors are read over to it at load, as a stated
    /// weight's are, rather than served at their own width beside it. Under a
    /// float the program is asked for (`-a dtype=bf16`) none is held as it is
    /// stored, each read at that float whatever the release holds, but one its
    /// importer states in the release's codes under that float too. What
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
            if !self.held.contains(&name) {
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
        let stated = self.stated_stored(None)?;
        let mut declared = Vec::new();
        self::leaves(self.frozen_model().state.to_value(), "", &mut declared);
        let experts: BTreeSet<String> = (declared.into_iter())
            .filter(|(_, leaf)| {
                matches!(leaf.kind, crate::star::module::LeafKind::ExpertBank { .. })
            })
            .map(|(path, _)| path)
            .collect();
        held.retain(|path, _| {
            !matches!(
                stated.of(path, experts.contains(path)),
                Some((_, At::Dtype(Some(at)))) if crate::compute_dtype(at) == Some(at)
            )
        });
        // A float it is asked for is what its weights are read at, but the
        // routed experts asked for in a precision of their own, and the
        // weights its importer keeps in the release's codes under a float too.
        if let Some(asked) = self.asked() {
            let own = (self.args.get(EXPERTS_DTYPE)).is_some_and(|at| float_named(at).is_none());
            let stated = self.stated_stored(Some(asked))?;
            held.retain(|path, at| {
                let expert = experts.contains(path);
                let coded = crate::compute_dtype(at.dtype) != Some(at.dtype)
                    && matches!(
                        stated.of(path, expert),
                        Some((_, At::Dtype(Some(kept)))) if kept == at.dtype
                    );
                own && expert || coded
            });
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

    /// Of the parts `without`, those `src` holds some of and not all, each
    /// with the tensors of it `src` holds: what an import told to leave the
    /// part out passes over.
    pub fn half_held(
        &self,
        src: &ztensor::Source,
        without: &[String],
    ) -> anyhow::Result<BTreeMap<String, Vec<String>>> {
        let importer = self.importer.as_ref();
        let (_, parts, _) = stated_of(&self.entry, &self.model, &self.built, importer, Some(src))?;
        let reads = |(read, prefix): &(String, bool), name: &str| match prefix {
            true => name.starts_with(read.as_str()),
            false => name == read,
        };
        let mut half = BTreeMap::new();
        for part in without {
            let Some(of) = parts.get(part) else {
                continue;
            };
            // (a tensor another part reads too is that one's still)
            let others = || (parts.iter()).filter(|(other, _)| !without.contains(other));
            let held: Vec<String> = (src.names())
                .filter(|name| of.iter().any(|read| reads(read, name)))
                .filter(|name| !others().any(|(_, of)| of.iter().any(|read| reads(read, name))))
                .map(ToString::to_string)
                .collect();
            let whole = (of.iter()).all(|read| src.names().any(|name| reads(read, name)));
            if !held.is_empty() && !whole {
                half.insert(part.clone(), held);
            }
        }
        Ok(half)
    }

    /// The parts `src` could fill and fills nothing of, each with the first of
    /// its tensors: those its format reads weights of, that no `exclusive`
    /// group has served one at most. A deployment serves without them.
    pub fn unfilled(&self, src: &ztensor::Source) -> anyhow::Result<Vec<(String, String)>> {
        let live = self.live_parts(src)?;
        let importer = self.importer.as_ref();
        let probed = stated_of(&self.entry, &self.model, &self.built, importer, Some(src));
        let (_, parts, _) = probed?;
        let empty = |part: &&String| {
            !live.contains(*part) && !self.exclusive().iter().any(|group| group.contains(part))
        };
        Ok((self.parts.keys().filter(empty))
            .filter_map(|part| Some((part.clone(), parts.get(part)?.first()?.0.clone())))
            .collect())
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
            for leg in legs.into_iter().filter(|l| self.held.contains(l)) {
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

    /// `why` a forward failed, by the part of the model it read and `served`
    /// leaves out, where it did: that part's field is `None`.
    fn read_unserved(&self, why: anyhow::Error, served: &BTreeSet<String>) -> anyhow::Error {
        let said = format!("{why:#}");
        let read = said.contains("NoneType").then(|| {
            (self.declared.parts.iter()).find(|(part, place)| {
                !served.contains(*part)
                    && place.fields.iter().any(|f| said.contains(&format!(".{f}")))
            })
        });
        match read.flatten() {
            Some((part, _)) => why.context(format!(
                "`{}` reads its part `{part}`, which is not served: serve it, or open the \
                 program without it",
                self.entry
            )),
            None => why,
        }
    }

    /// What importing the program to `target` stores each leaf weight of what
    /// `knobs` serves at, by its path, one not named at the dtype it is
    /// computed in: `knobs.precisions` where they name it, else as its
    /// family's importer states ([`crate::star::stored`]). A plain target is
    /// asked of every weight that states no float of its own, tables and
    /// heads among them; one in codes, of the products of a repeated stack. A
    /// weight that contracts over no whole number of the groups its dtype codes
    /// it in stays at the dtype it is computed in ([`Program::ungrouped`]).
    ///
    /// # Errors
    ///
    /// Every weight asked for in codes does, the first named with its extent.
    pub fn laid(
        &self,
        target: Dtype,
        knobs: &Knobs,
    ) -> anyhow::Result<BTreeMap<String, crate::Precision>> {
        let (laid, ungrouped) = self.laid_apart(target, knobs)?;
        let coded = |p: &crate::Precision| affine_group(p.dtype).is_some();
        if let Some((path, k)) = ungrouped.first()
            && !laid.values().any(coded)
        {
            let group = affine_group(target).unwrap_or_default();
            anyhow::bail!(
                "`{path}` contracts over {k}, which is not a whole number of the \
                 {group}-code groups {target:?} holds it in, and so does every weight it would code"
            );
        }
        Ok(laid)
    }

    /// The weights [`Program::laid`] leaves plain at `target`, each with the
    /// extent it contracts over, no whole number of the target's groups.
    pub fn ungrouped(&self, target: Dtype, knobs: &Knobs) -> anyhow::Result<Vec<(String, u64)>> {
        Ok(self.laid_apart(target, knobs)?.1)
    }

    fn laid_apart(&self, target: Dtype, knobs: &Knobs) -> anyhow::Result<LaidApart> {
        let mut ungrouped = Vec::new();
        let stated = self.stated_stored(Some(target))?;
        let plain = Knobs {
            precisions: BTreeMap::new(),
            ..knobs.clone()
        };
        let traced = self.trace("", Platform::Cuda, &plain)?;
        let mut otherwise = crate::star::stored::read_otherwise(&traced);
        let model = self.frozen_model();
        let drafting = drafting_of(model.drafting.to_value())?;
        let optional: Vec<&String> = self
            .declared
            .parts
            .iter()
            .filter(|(part, _)| self.declared.group_of(part).is_none())
            .flat_map(|(_, place)| &place.fields)
            .filter(|field| !drafting.iter().any(|path| path.join(".") == **field))
            .collect();
        let under = |path: &str, field: &str| {
            path.strip_prefix(field)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
        };
        let drafters: Vec<&String> = (self.declared.parts.iter())
            .filter(|(part, place)| {
                self.declared.group_of(part).is_some()
                    || (place.fields.iter())
                        .any(|field| drafting.iter().any(|path| path.join(".") == **field))
            })
            .flat_map(|(_, place)| &place.fields)
            .collect();
        let drafts = |path: &str| drafters.iter().any(|field| under(path, field));
        otherwise.extend(crate::star::stored::joining(&traced, drafts));
        let plain = |at: Dtype| crate::compute_dtype(at) == Some(at);
        let computes = self.compute().unwrap_or(Dtype::Bf16);
        let mut laid = knobs.precisions.clone();
        let mut declared = Vec::new();
        leaves(model.state.to_value(), "", &mut declared);
        let unserved = self.unserved(knobs)?;
        declared.retain(|(path, _)| {
            !knobs.precisions.contains_key(path) && !unserved.iter().any(|field| under(path, field))
        });
        // Whether a weight is a product of the trunk's repeated stacks.
        let product = |path: &str, leaf: &crate::star::module::DeferredLeaf| {
            let table = matches!(leaf.kind, crate::star::module::LeafKind::Embed { .. });
            let expert = matches!(leaf.kind, crate::star::module::LeafKind::ExpertBank { .. });
            let wider = leaf
                .dtype
                .is_some_and(|at| at.act.is_none() && at.dtype != computes);
            let trunk = expert
                || crate::star::stored::repeated(path)
                    && !optional.iter().any(|field| under(path, field))
                || drafts(path);
            trunk && !wider && !table && !otherwise.contains(path)
        };
        let expert = |leaf: &crate::star::module::DeferredLeaf| {
            matches!(leaf.kind, crate::star::module::LeafKind::ExpertBank { .. })
        };
        // What the products of each stack weigh in bf16.
        let mut weighs: BTreeMap<&str, u64> = BTreeMap::new();
        for (path, leaf) in &declared {
            if let Some((stack, At::Stack { .. })) = stated.of(path, expert(leaf))
                && product(path, leaf)
            {
                *weighs.entry(stack).or_default() += 2 * leaf.kind.shape().iter().product::<u64>();
            }
        }
        for (path, leaf) in declared {
            let at = match stated.of(&path, expert(leaf)) {
                Some((_, At::Dtype(at))) => at.unwrap_or(Dtype::Bf16),
                Some((stack, At::Stack { dtype, gib })) => {
                    let heavy = weighs.get(stack).is_some_and(|bytes| *bytes > gib << 30);
                    if heavy && product(&path, leaf) {
                        dtype
                    } else {
                        crate::compute_dtype(dtype).unwrap_or(computes)
                    }
                }
                None if plain(target) || product(&path, leaf) => target,
                None => continue,
            };
            // One stating the float it computes in is held at that; the rest
            // are at the program's unless told otherwise.
            let floats = leaf.dtype.is_some_and(|at| at.act.is_none());
            if plain(at) && (floats || at == computes) {
                continue;
            }
            if let (Some(group), Some(k)) = (affine_group(at), leaf.kind.shape().last())
                && !k.is_multiple_of(group)
            {
                ungrouped.push((path, *k));
                continue;
            }
            laid.insert(path, crate::Precision::of(at));
        }
        Ok((laid, ungrouped))
    }

    /// The fields of the parts `knobs` does not serve.
    fn unserved(&self, knobs: &Knobs) -> anyhow::Result<Vec<&String>> {
        let served = self.served(knobs)?;
        Ok((self.declared.parts.iter())
            .filter(|(part, _)| !served.contains(*part))
            .flat_map(|(_, place)| &place.fields)
            .collect())
    }

    /// The text encoders whose layers an import to `target` lays in codes for
    /// their weight ([`crate::star::stored::At::Stack`]): what their products
    /// lie at, and the bytes of all their weights, stored as `knobs` states.
    pub fn coded_encoders(
        &self,
        target: Dtype,
        knobs: &Knobs,
    ) -> anyhow::Result<Vec<(Dtype, u64)>> {
        let stated = self.stated_stored(Some(target))?;
        let mut found: BTreeMap<&str, (Dtype, bool, u64)> = BTreeMap::new();
        for (path, at, bytes) in self.weighed(knobs)? {
            let Some((stack, At::Stack { dtype, .. })) = stated.of(&path, false) else {
                continue;
            };
            let held = found.entry(stack).or_insert((dtype, false, 0));
            held.1 |= at == dtype && crate::compute_dtype(at) != Some(at);
            held.2 += bytes;
        }
        Ok((found.into_values())
            .filter(|(_, coded, _)| *coded)
            .map(|(dtype, _, bytes)| (dtype, bytes))
            .collect())
    }

    /// The denoiser an import to the codes `target` keeps in floats whole, as
    /// the family's importer states (`"dit.**": compute(target)`): the float,
    /// and the bytes of its weights, stored as `knobs` states.
    pub fn plain_denoiser(
        &self,
        target: Dtype,
        knobs: &Knobs,
    ) -> anyhow::Result<Option<(Dtype, u64)>> {
        let plain = |at: Dtype| crate::compute_dtype(at) == Some(at);
        let stated = self.stated_stored(Some(target))?;
        let mut found = None;
        for (path, _, bytes) in self.weighed(knobs)? {
            if let Some(("dit.**", At::Dtype(Some(at)))) = stated.of(&path, false)
                && plain(at)
                && !plain(target)
            {
                found.get_or_insert((at, 0)).1 += bytes;
            }
        }
        Ok(found)
    }

    /// Each weight of the parts `knobs` serves: its path, what it is stored at
    /// and its bytes there.
    fn weighed(&self, knobs: &Knobs) -> anyhow::Result<Vec<(String, Dtype, u64)>> {
        let unserved = self.unserved(knobs)?;
        let computes = self.compute().unwrap_or(Dtype::Bf16);
        let mut declared = Vec::new();
        leaves(self.frozen_model().state.to_value(), "", &mut declared);
        declared.retain(|(path, _)| {
            !(unserved.iter())
                .filter_map(|field| path.strip_prefix(field.as_str()))
                .any(|rest| rest.starts_with('.'))
        });
        Ok((declared.into_iter())
            .filter_map(|(path, leaf)| {
                let shape = leaf.kind.shape();
                let (&row, rows) = shape.split_last()?;
                let at = knobs.precisions.get(&path).map_or(computes, |p| p.dtype);
                let row = (u32::try_from(row).ok()).and_then(|row| at.row_bytes(row));
                let bytes = row.unwrap_or_default() * rows.iter().product::<u64>();
                Some((path, at, bytes))
            })
            .collect())
    }

    /// What the family's importer states its weights are stored at under
    /// `target`, or as a release stores them (`precisions(target, c)`).
    fn stated_stored(&self, target: Option<Dtype>) -> anyhow::Result<crate::star::stored::Stored> {
        let Some(stored) = self.importer.as_ref().and_then(|i| i.stored.as_ref()) else {
            return Ok(crate::star::stored::Stored::default());
        };
        Module::with_temp_heap(|module| {
            let mut eval = Evaluator::new(&module);
            let heap = module.heap();
            let c = self.dimensions(&mut eval, heap)?;
            let stored = heap.access_owned_frozen_value(stored);
            let at = target.map_or_else(Value::new_none, |at| heap.alloc(DtypeValue(at)));
            let said = || format!("`{}`: its importer's `precisions(target, c)`", self.entry);
            let stated = eval
                .eval_function(stored, &[at, c], &[])
                .map_err(|e| anyhow::anyhow!("{}: {e}", said()))?;
            let entries = dict_entries(stated)
                .ok_or_else(|| anyhow::anyhow!("{} maps paths to dtypes, not {stated}", said()))?;
            let mut rules = Vec::new();
            for (path, dtype) in entries {
                let path = path.unpack_str().ok_or_else(|| {
                    anyhow::anyhow!("{} names weights by path, not {path}", said())
                })?;
                let one =
                    |dtype| Ok::<_, anyhow::Error>(crate::star::values::precision(dtype)?.dtype);
                let stack = starlark::values::tuple::TupleRef::from_value(dtype);
                let at = match stack.as_ref().map(|pair| pair.content()) {
                    Some(&[dtype, gib]) => At::Stack {
                        dtype: one(dtype)?,
                        gib: (gib.unpack_i32().and_then(|n| u64::try_from(n).ok())).ok_or_else(
                            || anyhow::anyhow!("{}: `{path}` past {gib} GiB", said()),
                        )?,
                    },
                    _ if dtype.is_none() => At::Dtype(None),
                    _ => At::Dtype(Some(one(dtype)?)),
                };
                rules.push((path.to_string(), at));
            }
            Ok(crate::star::stored::Stored(rules))
        })
    }

    /// The leaf weights `pattern` names as an importer's `precisions` does, or,
    /// for `experts`, every routed expert's.
    #[must_use]
    pub fn named(&self, pattern: &str) -> Vec<String> {
        let mut declared = Vec::new();
        leaves(self.frozen_model().state.to_value(), "", &mut declared);
        let stated = crate::star::stored::Stored(vec![(pattern.to_string(), At::Dtype(None))]);
        (declared.into_iter())
            .filter(|(path, leaf)| {
                let expert = matches!(leaf.kind, crate::star::module::LeafKind::ExpertBank { .. });
                expert && pattern == "experts" || stated.of(path, expert).is_some()
            })
            .map(|(path, _)| path)
            .collect()
    }

    /// The paths of [`Program::stated_stored`] at `target` that name no weight
    /// of the program: what a typo leaves. One below a drafting head
    /// (`program(..., drafting = ...)`) the program is without is that head's.
    pub fn unmatched(&self, target: Option<Dtype>) -> anyhow::Result<Vec<String>> {
        let stated = self.stated_stored(target)?;
        let below = |path: &str, head: &[String]| {
            let mut fields = path.split('.');
            head.iter().all(|field| fields.next() == Some(field))
        };
        let mut without = drafting_of(self.frozen_model().drafting.to_value())?;
        without.retain(|head| !self.held.iter().any(|w| below(w, head)));
        Ok((stated.0.into_iter())
            .map(|(pattern, _)| pattern)
            .filter(|p| !self.held.iter().any(|w| crate::star::stored::matches(p, w)))
            .filter(|p| !without.iter().any(|head| below(p, head)))
            .collect())
    }

    /// What a load and an import of it warn of (`program(..., warns = [...])`).
    #[must_use]
    pub fn warns(&self) -> Vec<String> {
        warns_of(self.frozen_model().warns.to_value()).unwrap_or_default()
    }

    /// What a load or an import of `src` says of how its products compute, its
    /// weights at `precisions`, a line each: how many of those stating a
    /// quantized `dtype` compute plain, being stored plain or in codes it does
    /// not multiply, by format; and how many compute plain though the release states a quantization of their
    /// activations.
    #[must_use]
    pub fn computes_plain(
        &self,
        src: &ztensor::Source,
        precisions: &BTreeMap<String, crate::Precision>,
    ) -> Vec<String> {
        let mut declared = Vec::new();
        leaves(self.frozen_model().state.to_value(), "", &mut declared);
        let stated = activations_stated(src);
        let (mut quantized, mut plain) = (0, Vec::new());
        let mut others: BTreeMap<String, usize> = BTreeMap::new();
        let mut unstated: BTreeMap<String, usize> = BTreeMap::new();
        for (path, leaf) in declared {
            let stored = precisions.get(&path).map(|p| p.dtype);
            if let Some(at) = leaf.dtype.filter(|at| at.act.is_some()) {
                quantized += 1;
                match stored.filter(|&held| crate::compute_dtype(held) != Some(held)) {
                    None => plain.push(path),
                    Some(held) if held != at.dtype => {
                        *others.entry(crate::star::values::word(held)).or_default() += 1;
                    }
                    Some(_) => {}
                }
            } else if let (Some(dtype), Some(act)) = (stored, stated)
                && crate::Precision::pairs(dtype, act)
            {
                let word = crate::star::values::precision_word(crate::Precision {
                    dtype,
                    act: Some(act),
                });
                *unstated.entry(word).or_default() += 1;
            }
        }
        let mut lines = Vec::new();
        if let Some(first) = plain.first() {
            lines.push(format!(
                "`{}`: {} of the {quantized} weights whose `dtype` quantizes activations are \
                 stored plain, and compute plain (`{first}` the first)",
                self.entry,
                plain.len(),
            ));
        }
        lines.extend(others.into_iter().map(|(word, n)| {
            format!(
                "`{}`: {n} weights are stored in {word}, which their `dtype` does not multiply, \
                 and compute plain",
                self.entry
            )
        }));
        lines.extend(unstated.into_iter().map(|(word, n)| {
            format!(
                "`{}`: the release computes {n} weights in `{word}`, and the program states no \
                 `dtype` for them: they compute plain",
                self.entry
            )
        }));
        lines
    }

    /// The precisions the release `src` computes its products in, as the
    /// arguments ([`DTYPES`]) its entry takes and is given none of: those of
    /// the codes `src` stores the products each one reaches in. FP8 codes are
    /// multiplied by e4m3 activations, in blocks of 128 or, under e8m0
    /// factors of 32, of 32; MXFP4 codes as wide as the release's
    /// configuration states (`quantization_config.weight_block_size`), where
    /// it states one; routed experts in NVFP4 by NVFP4 activations. An NVFP4
    /// projection reads its activations plain.
    pub fn computing(&self, src: &ztensor::Source) -> anyhow::Result<Args> {
        let open = |key: &&str| self.takes.contains(*key) && self.args.get(key).is_none();
        if !DTYPES.iter().any(open) {
            return Ok(Args::new());
        }
        self.computing_over(&self.stored_precisions(src)?, activations_stated(src))
    }

    /// [`Program::computing`] of weights stored at `stored`, MXFP4's
    /// activations quantized as `stated` where that is known.
    pub fn computing_over(
        &self,
        stored: &BTreeMap<String, crate::Precision>,
        stated: Option<poem_ir::ActQuant>,
    ) -> anyhow::Result<Args> {
        use poem_ir::ActQuant;
        let mut told = Args::new();
        let open: Vec<&str> = (DTYPES.into_iter())
            .filter(|key| self.takes.contains(*key) && self.args.get(key).is_none())
            .collect();
        if open.is_empty() {
            return Ok(told);
        }
        for key in open {
            // The products the argument reaches: those that state it, the
            // other left unstated, which would have its own products quantize
            // their activations too.
            let reaching = Arg::Str("nvfp4a4".into());
            let args = (self.args.iter())
                .filter(|(stated, _)| !DTYPES.contains(stated))
                .fold(Args::new(), |args, (stated, value)| {
                    args.with(stated, value.clone())
                });
            // A program that takes no such precision states it to no product.
            let Ok(reached) = self.with_args(&args.with(key, reaching)) else {
                continue;
            };
            let mut declared = Vec::new();
            leaves(reached.frozen_model().state.to_value(), "", &mut declared);
            // Each precision its products are stored for, and how many are.
            let mut at: Vec<(String, usize)> = Vec::new();
            for (path, leaf) in declared {
                let Some(held) = stored
                    .get(&path)
                    .filter(|_| leaf.dtype.is_some_and(|dtype| dtype.act.is_some()))
                else {
                    continue;
                };
                let act = match held.dtype {
                    Dtype::Nvfp4 => (key == EXPERTS_DTYPE).then_some(ActQuant::Nvfp4),
                    Dtype::Mxfp4 => stated,
                    Dtype::Fp8b32 | Dtype::Mxfp8 => Some(ActQuant::E4m3 { gran: 32 }),
                    _ => Some(ActQuant::E4m3 { gran: 128 }),
                };
                if let Some(act) = act.filter(|act| crate::Precision::pairs(held.dtype, *act)) {
                    let word = crate::star::values::precision_word(crate::Precision {
                        dtype: held.dtype,
                        act: Some(act),
                    });
                    match at.iter_mut().find(|(told, _)| *told == word) {
                        Some((_, products)) => *products += 1,
                        None => at.push((word, 1)),
                    }
                }
            }
            // One precision is what the argument names: that of the most
            // products it reaches, the first of two alike. The rest keep the
            // codes they are stored in and compute plain
            // ([`Program::computes_plain`]).
            let most = at.into_iter().rev().max_by_key(|(_, products)| *products);
            if let Some((word, _)) = most {
                told.set(key, Arg::Str(word));
            }
        }
        Ok(told)
    }

    /// `knobs` with the kv dtype resolved (the knob's, else the model's, else
    /// f32 where it is asked to compute in it, else bf16), and, where it is
    /// asked for a float, the weights stored in any left to be read at it.
    fn resolved(&self, knobs: &Knobs) -> Knobs {
        let asked = self.asked();
        let kv = knobs.kv.or_else(|| self.kv());
        let mut precisions = knobs.precisions.clone();
        if asked.is_some() {
            precisions.retain(|_, held| crate::compute_dtype(held.dtype) != Some(held.dtype));
        }
        Knobs {
            kv: Some(kv.unwrap_or(Dtype::Bf16)),
            compute: knobs.compute.or_else(|| self.compute()),
            precisions,
            ..knobs.clone()
        }
    }

    fn frozen_model(&self) -> &FrozenModel {
        model_of(&self.model)
    }
}

/// How `src`'s configuration states its activations quantized beside MXFP4
/// codes: in blocks as wide as `quantization_config.weight_block_size`.
fn activations_stated(src: &ztensor::Source) -> Option<poem_ir::ActQuant> {
    let at = "quantization_config.weight_block_size";
    let found = crate::import::format::configured(src.attributes()?, at)?;
    match found.as_array()?.last()?.as_u64()? {
        gran @ (32 | 128) => Some(poem_ir::ActQuant::E4m3 { gran: gran as u32 }),
        _ => None,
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
    /// (`told(w, name)`), where it reads one: its own, or the importers'.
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
    fn of(
        listed: Value<'v>,
        importer: Option<&Importer>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Vec<Listed<'v>>> {
        let shared = importer
            .and_then(|i| i.told.as_ref())
            .map_or_else(Value::new_none, |told| heap.access_owned_frozen_value(told));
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
                let own = field("told")?;
                Ok(Listed {
                    name,
                    recognizes,
                    states,
                    extra,
                    told: if own.is_none() { shared } else { own },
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
    let mut expressed;
    for read in reads {
        let (w, legs): (&crate::Weight, Vec<&String>) = match read {
            // The Builder casts what an expression lays out: the FP8 codes in
            // it are read under their factors, as a leg of its own.
            Read::Expr(w, expr) => {
                expressed = coded_sources(expr, src);
                (w, expressed.iter().collect())
            }
            Read::One(w, leg)
            | Read::Over(w, leg, _)
            | Read::Columns(w, leg, _, _)
            | Read::Rows(w, leg, _, _)
            | Read::Gathered(w, leg, _)
            | Read::Scaled(w, leg, _) => (w, vec![leg]),
            Read::Concat(w, legs) | Read::ConcatPadded(w, legs) => (w, legs.iter().collect()),
            Read::Stack(w, rows) => (w, rows.iter().flatten().collect()),
            Read::Own(..) | Read::Push(_) | Read::Extend(_) => continue,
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

/// The FP8 planes of `src` that `expr` reads.
fn coded_sources(expr: &checkpoint::contract::Expr, src: &ztensor::Source) -> Vec<String> {
    let coded = checkpoint::types::Encoding::Raw(checkpoint::types::DType::E4m3);
    (expr.sources().into_iter())
        .filter(|name| {
            crate::import::stored_encoding(src, name).is_ok_and(|stored| stored == coded)
        })
        .map(str::to_string)
        .collect()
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
                     configuration is text, and what it holds a number, a list of them where the \
                     configuration holds a list, a text, a `wording(...)` or None, or a \
                     `telltale(...)` of one. It is one of these, never one or another; a \
                     checkpoint that states nothing there agrees with any"
                ),
            }
        })
        .collect()
}

/// Tokenizers by field: their specs and the paths they are read from.
type Tokenizers = BTreeMap<String, (TokenizerSpec, Vec<String>)>;

/// The files a checkpoint is read from alone, each by the names it may have.
type FilesRead = Option<Vec<Vec<String>>>;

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
    importer: Option<&Importer>,
    src: Option<&ztensor::Source>,
) -> anyhow::Result<(Tokenizers, PartReads, FilesRead)> {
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
    files: FilesRead,
    or_whole: bool,
    refused: BTreeMap<String, String>,
    elsewhere: BTreeMap<String, String>,
    left_out: Vec<(String, Vec<String>)>,
    states: Vec<Vec<crate::import::format::Stated>>,
}

fn probe(
    entry: &str,
    model: &OwnedFrozenValue,
    built: &Args,
    importer: Option<&Importer>,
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
        let none = || formats::Snapshot::assumed().unwrap_or_else(formats::Snapshot::empty);
        *s.borrow_mut() = Some(src.map_or_else(none, formats::Snapshot::of));
    });
    crate::star::tokenizers::IMPORTING.with(|i| {
        *i.borrow_mut() = Some(crate::star::tokenizers::Importing {
            fields: fields.iter().map(|(n, v, _)| (n.clone(), *v)).collect(),
            read: BTreeMap::new(),
            files: None,
            or_whole: false,
            refused: BTreeMap::new(),
            elsewhere: BTreeMap::new(),
            left_out: Vec::new(),
        });
    });
    let _probing = Probing;
    let _held = Held::set(&Knobs::default());
    let states = Module::with_temp_heap(|module| -> anyhow::Result<Vec<_>> {
        let heap = module.heap();
        let model = heap.access_owned_frozen_value(model);
        let (state, forward) = parts_of(model);
        let checkpoints = match importer {
            Some(own) => heap.access_owned_frozen_value(&own.checkpoints),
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
            let said = format!(
                "`{entry}`: `checkpoints(b, s)` while it is probed (its tokenizers and parts \
                 named, no weight read): {e}"
            );
            formats::stopped(&e, said)
        };
        let listed = match importer {
            Some(importer) => {
                let c = importer.dimensions(built, &mut eval, heap)?;
                eval.eval_function(checkpoints, &[b, named, c], &[])
            }
            None => eval.eval_function(checkpoints, &[b, named], &[]),
        }
        .map_err(probed)?;
        if listed.is_none() {
            return Ok(Vec::new());
        }
        let listed = Listed::of(listed, importer, heap)?;
        let states = listed.iter().map(|format| format.states.clone()).collect();
        if formats::ADAPTING.with(|a| a.borrow().is_some()) {
            // No checkpoint is at hand to recognize: each format tells what
            // it can of the tensors the adapters correct.
            let (mut told, mut failed) = (false, Vec::new());
            for format in &listed {
                let read = eval.eval_function(format.extra, &[b, named], &[]);
                formats::note_reads();
                match read {
                    Ok(_) => told = true,
                    Err(e) => failed.push(format!("its `{}` format: {e}", format.name)),
                }
            }
            formats::ADAPTING.with(|a| {
                let mut a = a.borrow_mut();
                let a = a.as_mut().expect("asked above");
                (a.told, a.failed) = (told, failed);
            });
            return Ok(states);
        }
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
                    let said = format!("`{entry}`: its `{}` format, probed: {e}", format.name);
                    formats::stopped(&e, said)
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
    let (mut paths, files, or_whole, refused, elsewhere, left_out) =
        crate::star::tokenizers::IMPORTING
            .with(|i| i.borrow_mut().take())
            .map(|i| {
                (
                    i.read,
                    i.files,
                    i.or_whole,
                    i.refused,
                    i.elsewhere,
                    i.left_out,
                )
            })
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
        or_whole,
        refused,
        elsewhere,
        left_out,
        states,
    })
}

/// What of a program adapters of a release's tensors correct
/// ([`Program::sites`]).
#[derive(Clone, Debug)]
pub struct Sites {
    pub sites: Vec<Site>,
    /// The tensors no `linear` reads, each with the weight that does.
    pub elsewhere: BTreeMap<String, String>,
    /// Why no format of the importer told all it reads, where none did.
    pub failed: Option<String>,
}

/// A `linear` of a program, or an `expert_bank`.
#[derive(Clone, Debug)]
pub struct Linear {
    /// Its path: what [`Knobs::adapters`] names it by.
    pub path: String,
    /// The matrices it holds: 1, or a bank's experts.
    pub experts: usize,
    /// Its outputs, every expert's one after another, and its inputs.
    pub shape: [usize; 2],
    /// The release's tensors its importer reads it of.
    pub tensors: Vec<String>,
}

/// A `linear` or an `expert_bank` adapters correct.
#[derive(Clone, Debug)]
pub struct Site {
    /// Its path in the program: what [`Knobs::adapters`] names it by.
    pub path: String,
    /// The matrices it holds: 1, or a bank's experts.
    pub experts: usize,
    /// Its outputs, every expert's one after another, and its inputs.
    pub shape: [usize; 2],
    /// What its weight is read of, or why that cannot be told in rows and
    /// columns.
    pub legs: Result<Vec<crate::import::lay::Leg>, String>,
}

/// What reads a release onto a family's programs.
#[derive(Clone)]
struct Importer {
    checkpoints: OwnedFrozenValue,
    /// `precisions(target, c)`: what departs from how an import stores weights.
    stored: Option<OwnedFrozenValue>,
    /// `serves`: the file of the driver that answers for the family, or a
    /// function of the dimensions that returns it, alone or with the arguments
    /// the driver reads.
    serves: Option<OwnedFrozenValue>,
    /// The `config(...)` of the family's own file, where it defines one: the
    /// dimensions its `model(...)` is built of, of the same arguments.
    config: Option<OwnedFrozenValue>,
    /// The `told(w, name)` of `importers/lib/codec.poem`: how a format that
    /// states none of its own tells a release's quantized legs.
    told: Option<OwnedFrozenValue>,
}

impl Importer {
    /// What the importer's functions are handed of a program opened with
    /// `args`: the family's `config(**args)`, and beside its fields `args`,
    /// those arguments, as a dict.
    fn dimensions<'v>(
        &self,
        args: &Args,
        eval: &mut Evaluator<'v, '_, '_>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let named: Vec<(&str, Value<'v>)> = args
            .iter()
            .map(|(name, arg)| (name, arg_value(arg, heap)))
            .collect();
        let dict = heap.alloc(AllocDict(named.clone()));
        let Some(config) = &self.config else {
            return Ok(heap.alloc(ArgsAlone { args: dict }));
        };
        let c = eval
            .eval_function(heap.access_owned_frozen_value(config), &[], &named)
            .map_err(|e| anyhow::anyhow!("the family's `config(...)`: {e}"))?;
        let c = starlark::values::structs::StructRef::from_value(c).ok_or_else(|| {
            anyhow::anyhow!(
                "the family's `config(...)` returns its dimensions as a struct, not {}",
                c.get_type()
            )
        })?;
        let fields: Vec<(&str, Value<'v>)> = (c.iter().map(|(k, v)| (k.as_str(), v)))
            .chain([("args", dict)])
            .collect();
        Ok(heap.alloc(AllocStruct(fields)))
    }
}

/// What an importer is handed where its family's file defines no `config`:
/// the arguments alone. Its type's name is what asking it a dimension says.
#[derive(Debug, Clone, ProvidesStaticType, Trace, Freeze, NoSerialize, Allocative, Coerce)]
#[repr(C)]
struct ArgsAloneGen<V> {
    args: V,
}

impl<V: fmt::Display> fmt::Display for ArgsAloneGen<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "args({})", self.args)
    }
}

starlark_complex_value!(ArgsAlone);

#[starlark_value(type = "a model file that defines no `config`")]
impl<'v, V: ValueLike<'v>> StarlarkValue<'v> for ArgsAloneGen<V>
where
    Self: ProvidesStaticType<'v>,
{
    fn get_attr(&self, attribute: &str, _heap: Heap<'v>) -> Option<Value<'v>> {
        (attribute == "args").then(|| self.args.to_value())
    }

    fn dir_attr(&self) -> Vec<String> {
        vec!["args".into()]
    }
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
/// module's state, at each step.
fn below<'v>(value: Value<'v>, path: &[&str]) -> Option<Value<'v>> {
    let Some((first, rest)) = path.split_first() else {
        return Some(value);
    };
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
    /// What a leaf weight (`linear`, `embed`, `expert_bank`) is stored at, by
    /// its name; one not named is stored plain.
    pub precisions: BTreeMap<String, crate::Precision>,
    /// The parts the deployment serves; `None` serves every part the model
    /// has. A part not served is cut: its field of the state is `None`.
    pub parts: Option<BTreeSet<String>>,
    /// The model cut to its first so many layers: its state's `layers`
    /// that many long, fewer than the model's depth.
    pub layers: Option<u32>,
    /// The factor the deployment stretches the model's rope by (YaRN,
    /// `-yarn{f}`): applied to each rope the model states may be stretched
    /// (`stretched(native)`); refused where it states none.
    pub yarn: Option<u32>,
    /// The original context the deployment serves no sequence past, where that
    /// turns a rope of the model otherwise than its whole context does
    /// ([`Program::turned_within`]).
    pub context: Option<u32>,
    /// The `linear`s the deployment's adapters correct, each by its path, and
    /// the largest rank among them there: each reads its lane's adapter, and
    /// no other holds a site.
    pub adapters: BTreeMap<String, u32>,
    /// The method each of `adapters` is corrected by; one not named, LoRA.
    pub methods: BTreeMap<String, crate::star::Method>,
    /// Whether an import decodes a weight its release stores in codes of
    /// another format than the one it is stored at, to quantize it again;
    /// else it is refused.
    pub recodes: bool,
}

/// The dtypes a program's declarations read, set while it is evaluated or
/// traced, and the ones before restored after.
struct Held {
    compute: Option<Dtype>,
    precisions: BTreeMap<String, crate::Precision>,
    stretch: Option<u32>,
    stretched: bool,
    served: Option<u32>,
    adapters: BTreeMap<String, u32>,
    methods: BTreeMap<String, crate::star::Method>,
    recodes: bool,
}

impl Held {
    fn set(knobs: &Knobs) -> Held {
        let compute = knobs.compute.unwrap_or(Dtype::Bf16);
        Held {
            compute: crate::star::layout::COMPUTE.with(|c| c.replace(Some(compute))),
            precisions: crate::star::layout::PRECISIONS
                .with(|p| p.replace(knobs.precisions.clone())),
            stretch: crate::star::layout::STRETCH.with(|s| s.replace(knobs.yarn)),
            stretched: crate::star::layout::STRETCHED.with(|s| s.replace(false)),
            served: crate::star::layout::SERVED.with(|s| s.replace(knobs.context)),
            adapters: crate::star::layout::ADAPTED.with(|a| a.replace(knobs.adapters.clone())),
            methods: crate::star::method::METHODS.with(|m| m.replace(knobs.methods.clone())),
            recodes: crate::star::layout::RECODES.with(|r| r.replace(knobs.recodes)),
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        crate::star::layout::COMPUTE.with(|c| c.set(self.compute));
        crate::star::layout::PRECISIONS
            .with(|p| *p.borrow_mut() = std::mem::take(&mut self.precisions));
        crate::star::layout::STRETCH.with(|s| s.set(self.stretch));
        crate::star::layout::STRETCHED.with(|s| s.set(self.stretched));
        crate::star::layout::SERVED.with(|s| s.set(self.served));
        crate::star::layout::ADAPTED.with(|a| *a.borrow_mut() = std::mem::take(&mut self.adapters));
        crate::star::method::METHODS.with(|m| *m.borrow_mut() = std::mem::take(&mut self.methods));
        crate::star::layout::RECODES.with(|r| r.set(self.recodes));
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

/// Whether the function `function` names a parameter `name`: one that takes
/// any (`**overrides`) does not.
fn names(function: Value<'_>, name: &str) -> bool {
    use starlark::docs::{DocItem, DocMember};
    let DocItem::Member(DocMember::Function(of)) = function.documentation() else {
        return false;
    };
    (of.params.pos_or_named.iter())
        .chain(&of.params.named_only)
        .any(|param| param.name == name)
}

/// The plain float `arg` names (`f32`), if it names one.
fn float_named(arg: &crate::Arg) -> Option<Dtype> {
    let crate::Arg::Str(word) = arg else {
        return None;
    };
    crate::star::dtype_of(word).filter(|&at| crate::compute_dtype(at) == Some(at))
}

/// Whether `dtype = arg`, of an entry whose `model(...)` names no `dtype`,
/// is the host's alone to read ([`Program::compute`]): a plain float is, and
/// anything else is refused, as only the entry could say which of its
/// products it is for.
fn host_reads(key: &str, arg: &crate::Arg) -> anyhow::Result<()> {
    if float_named(arg).is_some() {
        return Ok(());
    }
    anyhow::bail!(
        "`{key}`: `dtype={arg}`: its `model(...)` takes no `dtype`, so none of its products \
         computes in another precision than its own; a plain float is every model's to \
         compute in (`dtype=f32`)"
    )
}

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
            let mut named: Vec<(&str, Value<'_>)> = Vec::new();
            for (name, arg) in args.iter() {
                if name == DTYPE && !names(function, DTYPE) {
                    host_reads(key, arg)?;
                    continue;
                }
                // (every state stating no dtype is kept at it: `Program::kv`)
                if name == KV_DTYPE && !names(function, KV_DTYPE) {
                    continue;
                }
                named.push((name, arg_value(arg, heap)));
            }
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

/// The `checkpoints(b, s, c)` the importer at `file` defines, for a program
/// of `models`: the file evaluated with what it loads, each by a path
/// relative to it, a family's file `../models/<family>.poem` of `models`.
/// Where `models` is not the
/// directory beside the importer's, the two are held together in memory,
/// so an importer reads the family it is handed.
fn imported_by(file: &std::path::Path, models: &Source) -> anyhow::Result<Importer> {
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
    // The family's dimensions, and how the shared reader tells a release's
    // legs: named by none, so that no importer has to.
    let mut beside = |key: &str, name: &str| -> anyhow::Result<Option<OwnedFrozenValue>> {
        if !source.holds(key) {
            return Ok(None);
        }
        library.freeze(".", key, &source, Stage::Declare, &mut Vec::new())?;
        Ok(library.modules[key].get(name).ok())
    };
    let config = beside(&format!("models/{name}"), "config")?;
    let told = beside("importers/lib/codec.poem", "told")?;
    let module = &library.modules[&key];
    Ok(Importer {
        config,
        told,
        checkpoints: module.get("checkpoints").map_err(|_| {
            anyhow::anyhow!("the importer {file:?} defines no `checkpoints(b, s, c)`")
        })?,
        stored: module.get("precisions").ok(),
        serves: module.get("serves").ok(),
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

/// A model's `warns` (`program(..., warns = ...)`): a line each.
fn warns_of(v: Value<'_>) -> anyhow::Result<Vec<String>> {
    let not_lines = || anyhow::anyhow!("`program(..., warns = ...)` lists strings, not {v}");
    ListRef::from_value(v)
        .ok_or_else(not_lines)?
        .iter()
        .map(|line| line.unpack_str().map(str::to_string).ok_or_else(not_lines))
        .collect()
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

/// The rows of the widest pass no guest cuts, which a fire top must hold: a
/// row input's most (Whisper's encoder over its 1500 rows), which a float
/// lane reads out in one fire; a picture of its one size
/// ([`poem_ir::Trace::whole_pictures`]); or the lanes whose rows read one
/// another ([`poem_ir::Trace::whole_rows`]): what the program states of it,
/// and with the lanes only a position table bounds.
fn whole_pass(trace: &poem_ir::Trace, classes: Option<&poem_ir::ClassTable>) -> [u32; 2] {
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
    let mut widest = trace.whole_pictures();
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
    }
    let stated = u32::try_from(widest).unwrap_or(u32::MAX);
    classes
        .map_or([0; 2], |classes| trace.whole_rows(classes))
        .map(|rows| rows.max(stated))
}
