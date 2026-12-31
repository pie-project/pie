//! A layout's weights and states named by where they sit in it:
//! `layers.3.q` is the `q` of the fourth of `layers`. A package states what a
//! weight or a state is and where it goes; its name follows.

use std::cell::RefCell;
use std::collections::HashMap;

use starlark::values::dict::{AllocDict, DictRef};
use starlark::values::list::{AllocList, ListRef};
use starlark::values::structs::{AllocStruct, StructRef};
use starlark::values::tuple::{AllocTuple, TupleRef};
use starlark::values::{Heap, Value as Star, ValueLike};

use crate::star::module::{DeferredLeaf, LeafKind, Module};
use crate::star::state::StateValue;
use crate::star::values::{AdapterWeightValue, WeightValue};

/// A canonical multi-path alias recorded when the same weight, leaf, or state
/// is visited at a second path during `paths::named`'s pre-order walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AliasOf {
    pub path: String,
    pub canonical: String,
}

/// Heads that are no `linear`: each one's path, its outputs and its inputs.
type Heads = Vec<(String, [usize; 2])>;

thread_local! {
    /// While set, each renaming: a weight's stated name and its path.
    pub(crate) static RENAMED: RefCell<Option<Vec<(String, String)>>> =
        const { RefCell::new(None) };
    /// While set, the path of each `linear` and `expert_bank`.
    pub(crate) static LINEARS: RefCell<Option<std::collections::BTreeSet<String>>> =
        const { RefCell::new(None) };
    /// The path of each `linear` of the program named last, by its weight's
    /// name.
    static BY_WEIGHT: RefCell<HashMap<String, String>> = RefCell::new(HashMap::new());
    /// While set, each head that is no `linear` of its own but the embedding
    /// read as one, by the path an adapter corrects it by.
    pub(crate) static TIED: RefCell<Option<Heads>> = const { RefCell::new(None) };
    /// While set, each canonical alias discovered during `paths::named`.
    pub(crate) static ALIASES: RefCell<Option<Vec<AliasOf>>> =
        const { RefCell::new(None) };
}

/// The path an adapter corrects the head by that reads the weight `w`: its
/// `linear`'s, or, where the embedding is read as the head, one of the head's
/// own beside it (`embed.lm_head`), which leaves the embedding as it is.
pub(crate) fn head_at(w: &crate::Weight) -> String {
    if let Some(path) = BY_WEIGHT.with(|p| p.borrow().get(&w.name).cloned()) {
        return path;
    }
    let path = format!("{}.lm_head", w.name);
    LINEARS.with(|l| {
        if let Some(linears) = l.borrow_mut().as_mut() {
            linears.insert(path.clone());
        }
    });
    TIED.with(|t| {
        if let (Some(tied), &[out, input]) = (t.borrow_mut().as_mut(), &w.shape[..]) {
            let head = (path.clone(), [out as usize, input as usize]);
            if !tied.contains(&head) {
                tied.push(head);
            }
        }
    });
    path
}

/// `f`, and every weight it named by path: the name it was stated under and
/// the path it now goes by.
pub fn renamed<R>(f: impl FnOnce() -> R) -> (R, Vec<(String, String)>) {
    RENAMED.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let out = f();
    let log = RENAMED.with(|r| r.borrow_mut().take()).unwrap_or_default();
    (out, log)
}

/// `f`, and every canonical multi-path alias discovered during `paths::named`.
pub fn aliases<R>(f: impl FnOnce() -> R) -> (R, Vec<AliasOf>) {
    ALIASES.with(|a| *a.borrow_mut() = Some(Vec::new()));
    let out = f();
    let log = ALIASES.with(|a| a.borrow_mut().take()).unwrap_or_default();
    (out, log)
}

fn record_alias(path: &str, canonical: &str) {
    if path == canonical {
        return;
    }
    ALIASES.with(|a| {
        if let Some(log) = a.borrow_mut().as_mut()
            && !log
                .iter()
                .any(|entry| entry.path == path && entry.canonical == canonical)
        {
            log.push(AliasOf {
                path: path.to_string(),
                canonical: canonical.to_string(),
            });
        }
    });
}

/// What makes two weights one: the object, a deferred leaf identity, or a name
/// a Rust caller stated.
#[derive(PartialEq, Eq, Hash)]
enum Same {
    Object(u64),
    Leaf(u64),
    Stated(String),
}

/// Which layout value `v` is, as a weight turned by it holds it: a weight
/// by its declaration, which a program's frozen model keeps (its heap
/// identity it does not), any other value by its identity.
pub(crate) fn origin(v: Star<'_>) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    match v.downcast_ref::<WeightValue>() {
        Some(w) => std::hash::Hash::hash(&("weight", w.serial()), &mut h),
        None => std::hash::Hash::hash(&v.identity(), &mut h),
    }
    std::hash::Hasher::finish(&h)
}

fn same(w: &crate::Weight, origin: u64) -> Same {
    if w.name.is_empty() {
        Same::Object(origin)
    } else {
        Same::Stated(w.name.clone())
    }
}

enum Item<'a> {
    Weight(&'a crate::Weight),
    Adapter(&'a crate::AdapterWeight),
    Leaf(&'a DeferredLeaf),
}

fn same_adapter(w: &crate::AdapterWeight, origin: u64) -> Same {
    if w.name.is_empty() {
        Same::Object(origin)
    } else {
        Same::Stated(w.name.clone())
    }
}

/// The layout `m` with each weight named by its path in it, and every
/// [`DeferredLeaf`] materialized into a callable [`Module`] at its canonical
/// path. A weight, leaf, or state met at two paths (a head tied to its
/// embedding, or shared KV state) is one object: the first pre-order path
/// owns the canonical name and subsequent visits record an [`AliasOf`].
pub(crate) fn named<'v>(heap: Heap<'v>, m: Star<'v>) -> anyhow::Result<Star<'v>> {
    BY_WEIGHT.with(|p| p.borrow_mut().clear());
    let mut seen = HashMap::new();
    let mut states = HashMap::new();
    let mut err: Option<anyhow::Error> = None;
    walk(
        heap,
        m,
        "",
        &mut |v, item, path| {
            let key = match item {
                Item::Weight(w) => same(w, origin(v)),
                Item::Adapter(a) => same_adapter(a, origin(v)),
                Item::Leaf(leaf) => Same::Leaf(leaf.leaf_id),
            };
            let canonical = seen.entry(key).or_insert_with(|| path.to_string());
            record_alias(path, canonical);
            v
        },
        &mut states,
    );
    let mut stray = None;
    let m = walk(
        heap,
        m,
        "",
        &mut |v, item, path| match item {
            Item::Weight(w) => {
                let name = seen[&same(w, origin(v))].clone();
                RENAMED.with(|r| {
                    if let Some(log) = r.borrow_mut().as_mut() {
                        log.push((w.name.clone(), name.clone()));
                    }
                });
                if name == w.name && w.turn.is_none() {
                    return v;
                }
                let mut renamed = w.clone();
                renamed.name = name;
                if let Some(t) = renamed.turn.as_deref_mut() {
                    match seen.get(&same(&t.signs, t.origin)) {
                        Some(signs) => t.signs.name = signs.clone(),
                        None => stray = Some(path.to_string()),
                    }
                }
                heap.alloc(WeightValue::new(renamed))
            }
            Item::Adapter(a) => {
                let name = seen[&same_adapter(a, origin(v))].clone();
                if name == a.name {
                    return v;
                }
                let mut renamed = a.clone();
                renamed.name = name;
                heap.alloc(AdapterWeightValue(renamed))
            }
            Item::Leaf(leaf) => {
                let name = seen[&Same::Leaf(leaf.leaf_id)].clone();
                let weight_name = if leaf.bias.is_some() {
                    format!("{name}.w")
                } else {
                    name.clone()
                };
                RENAMED.with(|r| {
                    if let Some(log) = r.borrow_mut().as_mut() {
                        log.push((String::new(), weight_name.clone()));
                        if leaf.bias.is_some() {
                            log.push((String::new(), format!("{name}.bias")));
                        }
                    }
                });
                match leaf.materialize(weight_name).and_then(|w| {
                    let b = leaf.materialize_bias(&name)?;
                    Ok((w, b))
                }) {
                    Ok((mut w, bias)) => {
                        if let Some(t) = w.turn.as_deref_mut() {
                            match seen.get(&same(&t.signs, t.origin)) {
                                Some(signs) => t.signs.name = signs.clone(),
                                None => stray = Some(path.to_string()),
                            }
                        }
                        if matches!(
                            leaf.kind,
                            LeafKind::Linear { .. } | LeafKind::ExpertBank { .. }
                        ) {
                            LINEARS.with(|l| {
                                if let Some(linears) = l.borrow_mut().as_mut() {
                                    linears.insert(name.clone());
                                }
                            });
                            crate::star::formats::note_linear(&name, &w);
                        }
                        if matches!(leaf.kind, LeafKind::Linear { .. }) {
                            BY_WEIGHT.with(|p| p.borrow_mut().insert(w.name.clone(), name.clone()));
                        }
                        let wv = heap.alloc(WeightValue::new(w));
                        let module = if let Some(b) = bias {
                            let bv = heap.alloc(WeightValue::new(b));
                            let st = heap.alloc(AllocStruct([("w", wv), ("bias", bv)]));
                            heap.alloc(Module {
                                state: st,
                                forward: leaf.forward_fn(heap),
                                spec: Star::new_none(),
                                primary: Star::new_none(),
                            })
                        } else if matches!(leaf.kind, LeafKind::ExpertBank { .. })
                            && !leaf.as_linear
                        {
                            wv
                        } else {
                            heap.alloc(Module {
                                state: wv,
                                forward: leaf.forward_fn(heap),
                                spec: Star::new_none(),
                                primary: Star::new_none(),
                            })
                        };
                        let Some(asked) = crate::star::method::asked_at(&name) else {
                            return module;
                        };
                        let biased = leaf.bias.is_some();
                        crate::star::module::adapted(heap, module, &leaf.kind, biased, &name, asked)
                            .unwrap_or_else(|why| {
                                err.get_or_insert(why);
                                v
                            })
                    }
                    Err(e) => {
                        if err.is_none() {
                            err = Some(e);
                        }
                        v
                    }
                }
            }
        },
        &mut states,
    );
    if let Some(e) = err {
        return Err(e);
    }
    match stray {
        Some(path) => anyhow::bail!("`{path}` is turned by signs its layout does not hold"),
        None => Ok(m),
    }
}

fn at(path: &str, part: &str) -> String {
    if path.is_empty() {
        part.to_string()
    } else {
        format!("{path}.{part}")
    }
}

/// `v` with each weight and deferred leaf materialized at its path, each
/// `Module` traversed transparently through its `state`, and each state named
/// by its first pre-order path.
fn walk<'v>(
    heap: Heap<'v>,
    v: Star<'v>,
    path: &str,
    visit: &mut dyn FnMut(Star<'v>, Item<'_>, &str) -> Star<'v>,
    states: &mut HashMap<u64, String>,
) -> Star<'v> {
    if let Some(w) = v.downcast_ref::<WeightValue>() {
        return visit(v, Item::Weight(&w.0), path);
    }
    if let Some(a) = v.downcast_ref::<AdapterWeightValue>() {
        return visit(v, Item::Adapter(&a.0), path);
    }
    if let Some(d) = v.downcast_ref::<DeferredLeaf>() {
        return visit(v, Item::Leaf(d), path);
    }
    if let Some(m) = Module::from_value(v) {
        let state =
            if let (Some(p), Some(s)) = (m.primary.unpack_str(), StructRef::from_value(m.state)) {
                let fields: Vec<(String, Star<'v>)> = s
                    .iter()
                    .map(|(k, x)| {
                        let k = k.as_str().to_string();
                        let child_path = if k == p {
                            path.to_string()
                        } else {
                            at(path, &k)
                        };
                        let x = walk(heap, x, &child_path, visit, states);
                        (k, x)
                    })
                    .collect();
                heap.alloc(AllocStruct(fields))
            } else {
                walk(heap, m.state, path, visit, states)
            };
        return heap.alloc(Module {
            state,
            forward: m.forward,
            spec: m.spec,
            primary: m.primary,
        });
    }
    if let Some(members) = crate::star::program::by_part_members(v) {
        // Each part's value, named alike: one field, whichever is served.
        let members = members
            .into_iter()
            .map(|(part, x)| (part, walk(heap, x, path, visit, states)))
            .collect();
        return crate::star::program::alloc_by_part(heap, members);
    }
    if let Some(s) = v.downcast_ref::<StateValue>() {
        let mut named = s.0.clone();
        let canonical = states.entry(origin(v)).or_insert_with(|| path.to_string());
        record_alias(path, canonical);
        named.name = canonical.clone();
        return heap.alloc(StateValue(named));
    }
    if let Some(s) = StructRef::from_value(v) {
        let fields: Vec<(String, Star<'v>)> = s
            .iter()
            .map(|(k, x)| {
                let k = k.as_str().to_string();
                let x = walk(heap, x, &at(path, &k), visit, states);
                (k, x)
            })
            .collect();
        return heap.alloc(AllocStruct(fields));
    }
    if let Some(l) = ListRef::from_value(v) {
        let items: Vec<Star<'v>> = l
            .iter()
            .enumerate()
            .map(|(i, x)| walk(heap, x, &at(path, &i.to_string()), visit, states))
            .collect();
        return heap.alloc(AllocList(items));
    }
    if let Some(t) = TupleRef::from_value(v) {
        let items: Vec<Star<'v>> = t
            .iter()
            .enumerate()
            .map(|(i, x)| walk(heap, x, &at(path, &i.to_string()), visit, states))
            .collect();
        return heap.alloc(AllocTuple(items));
    }
    if let Some(d) = DictRef::from_value(v) {
        let items: Vec<(Star<'v>, Star<'v>)> = d
            .iter()
            .map(|(k, x)| {
                let part = k.unpack_str().map_or_else(|| k.to_string(), str::to_string);
                (k, walk(heap, x, &at(path, &part), visit, states))
            })
            .collect();
        return heap.alloc(AllocDict(items));
    }
    v
}

/// The weights the layout `m` states the values of, each once.
pub(crate) fn stated<'v>(m: Star<'v>) -> Vec<crate::Weight> {
    fn gather<'v>(v: Star<'v>, out: &mut Vec<crate::Weight>) {
        if let Some(w) = v.downcast_ref::<WeightValue>() {
            if w.0.values.is_some() && !out.iter().any(|o| o.name == w.0.name) {
                out.push(w.0.clone());
            }
        } else if let Some(m) = Module::from_value(v) {
            gather(m.state, out);
        } else if let Some(s) = StructRef::from_value(v) {
            s.iter().for_each(|(_, x)| gather(x, out));
        } else if let Some(l) = ListRef::from_value(v) {
            l.iter().for_each(|x| gather(x, out));
        } else if let Some(t) = TupleRef::from_value(v) {
            t.iter().for_each(|x| gather(x, out));
        } else if let Some(d) = DictRef::from_value(v) {
            d.iter().for_each(|(_, x)| gather(x, out));
        }
    }
    let mut out = Vec::new();
    gather(m, &mut out);
    out
}
