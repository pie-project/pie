//! A trace specialised to one value of some of its switches: what one lane
//! of a deployment that fixes those switches runs.
//!
//! [`pinned`] reads each pinned switch's facts as constants: a node whose
//! guard they make false is cut, with the values it makes; a merge keeps the
//! arms they leave, and one left a single arm is that arm's value; the facts
//! left keep their order and close up their bits. [`lane_hash`] names a
//! trace by [`crate::canon::normal`], so two traces with one hash compute
//! the same thing, however they were recorded.

use crate::cover::RealizeGuard;
use crate::fact::Fact;
use crate::guard::Guard;
use crate::operands::Operands;
use crate::trace::{Node, Trace};
use crate::value::{Def, RuntimeInput, Selection, ValueDecl, ValueId};

/// `trace` with each switch of `pins` fixed at its value: the switch is no
/// longer declared, and none of its facts is read.
///
/// # Errors
///
/// A switch the trace does not declare, a value it does not declare it
/// over, a switch pinned twice, or a trace in which a node the pins keep
/// reads a value they cut.
pub fn pinned(trace: &Trace, pins: &[(&str, &str)]) -> Result<Trace, String> {
    let mut seen: Vec<&str> = Vec::new();
    for (name, value) in pins {
        if seen.contains(name) {
            return Err(format!("the switch `{name}` is pinned twice"));
        }
        seen.push(name);
        trace.facts.check(name, value)?;
    }
    let bits = Bits::of(trace, pins);

    // The nodes the pins keep, each with its guard folded.
    let mut node_at: Vec<Option<u32>> = Vec::with_capacity(trace.nodes.len());
    let mut kept: Vec<(usize, Guard)> = Vec::new();
    for (n, node) in trace.nodes.iter().enumerate() {
        match bits.fold(&node.guard) {
            Folded::False => node_at.push(None),
            folded => {
                node_at.push(Some(kept.len() as u32));
                kept.push((n, folded.guard()));
            }
        }
    }

    // Each value: cut, kept (with its definition folded), or the value of the
    // one arm a merge is left. A merge may read a value declared after it, so
    // merges are settled once every other value is.
    let mut fate: Vec<Option<Fate>> = trace
        .values
        .iter()
        .map(|decl| match &decl.def {
            Def::Op(n) => Some(match node_at.get(*n as usize).copied().flatten() {
                Some(at) => Fate::Kept(Def::Op(at)),
                None => Fate::Cut,
            }),
            Def::Merge(_) => None,
            Def::Input(input) => Some(match bits.input(input) {
                Some(input) => Fate::Kept(Def::Input(input)),
                None => Fate::Cut,
            }),
            other => Some(Fate::Kept(other.clone())),
        })
        .collect();
    for v in 0..fate.len() {
        settle(trace, &bits, &mut fate, v, 0)?;
    }
    let fate: Vec<Fate> = fate
        .into_iter()
        .map(|f| f.expect("every value is settled"))
        .collect();

    // The values kept, renumbered in order; one a merge resolved to an arm
    // reads as that arm.
    let mut new_id: Vec<Option<ValueId>> = vec![None; trace.values.len()];
    let mut values: Vec<ValueDecl> = Vec::new();
    for (v, f) in fate.iter().enumerate() {
        if let Fate::Kept(def) = f {
            new_id[v] = Some(ValueId(values.len() as u32));
            values.push(ValueDecl {
                def: def.clone(),
                ty: trace.values[v].ty.clone(),
            });
        }
    }
    for v in 0..fate.len() {
        if let Fate::Is(_) = fate[v] {
            new_id[v] = new_id[resolve(&fate, ValueId(v as u32)).0 as usize];
        }
    }
    let id = |old: ValueId| new_id.get(old.0 as usize).copied().flatten();
    let values = values
        .into_iter()
        .map(|decl| tree::renumbered(&decl, &id).ok_or("a merge reads a value the pins cut"))
        .collect::<Result<Vec<_>, _>>()?;

    let mut nodes = Vec::with_capacity(kept.len());
    for (n, guard) in kept {
        let op = &trace.nodes[n].op;
        let op = tree::renumbered(op, &id).ok_or_else(|| {
            let mut ins = Vec::new();
            Operands::inputs(op, &mut ins);
            let cut: Vec<String> = ins
                .iter()
                .filter(|v| id(**v).is_none())
                .map(|v| format!("v{}", v.0))
                .collect();
            format!(
                "node {n} (`{}`) is kept by the pins and reads {}, which they cut",
                Operands::name(op),
                cut.join(", ")
            )
        })?;
        nodes.push(Node { op, guard });
    }

    // An output the pins cut is not served; one kept reads the kept values.
    let mut outputs = Vec::new();
    for output in &trace.outputs {
        if id(output.value).is_none() {
            continue;
        }
        let renamed = tree::renumbered(output, &id).ok_or_else(|| {
            format!(
                "the output `{}` keeps a value whose grid the pins cut",
                output.name
            )
        })?;
        outputs.push(renamed);
    }

    let mut facts = trace.facts.clone();
    facts.table = trace
        .facts
        .table
        .iter()
        .enumerate()
        .filter(|(b, _)| bits.constant[*b].is_none())
        .map(|(_, f)| f.clone())
        .collect();
    facts
        .switches
        .retain(|decl| !pins.iter().any(|(name, _)| *name == decl.name));

    let span = |r: &std::ops::Range<u32>| {
        let before = |end: u32| node_at[..end as usize].iter().flatten().count() as u32;
        before(r.start)..before(r.end)
    };
    let mut cover_at: Vec<Option<u32>> = Vec::with_capacity(trace.covers.len());
    let mut covers = Vec::new();
    for cover in &trace.covers {
        let s = span(&cover.span);
        if s.is_empty() {
            cover_at.push(None);
            continue;
        }
        cover_at.push(Some(covers.len() as u32));
        let mut c = cover.clone();
        c.span = s;
        c.ins.retain(|v| id(*v).is_some());
        c.outs.retain(|v| id(*v).is_some());
        let mut candidates = Vec::new();
        for r in &cover.candidates {
            let mut r = r.clone();
            if let RealizeGuard::StaticFact(g) = &r.guard {
                r.guard = match bits.fold(g) {
                    Folded::False => continue,
                    Folded::True => RealizeGuard::Unconditional,
                    Folded::Guard(g) => RealizeGuard::StaticFact(g),
                };
            }
            candidates.push(
                tree::renumbered(&r, &id)
                    .ok_or("a cover's realization reads a value the pins cut")?,
            );
        }
        c.candidates = candidates;
        c.ins = c.ins.iter().map(|v| id(*v).expect("kept")).collect();
        c.outs = c.outs.iter().map(|v| id(*v).expect("kept")).collect();
        covers.push(c);
    }
    for c in &mut covers {
        c.children = c
            .children
            .iter()
            .filter_map(|child| cover_at.get(child.0 as usize).copied().flatten())
            .map(crate::cover::CoverId)
            .collect();
    }
    let cover_hints = trace
        .cover_hints
        .iter()
        .filter_map(|h| {
            let nodes = span(&h.nodes);
            (!nodes.is_empty()).then(|| crate::trace::CoverHint {
                role: h.role.clone(),
                nodes,
            })
        })
        .collect();

    Ok(Trace {
        values,
        nodes,
        outputs,
        facts,
        covers,
        cover_hints,
        ..trace.clone()
    })
}

/// A name for what `trace` computes: two traces [`crate::canon::difference`]
/// finds no difference between have one, and two it finds one between, two.
#[must_use]
pub fn lane_hash(trace: &Trace) -> String {
    blake3::hash(crate::canon::normal(trace).as_bytes())
        .to_hex()
        .to_string()
}

enum Fate {
    Cut,
    Kept(Def),
    /// A merge left one arm: that arm's value.
    Is(ValueId),
}

/// Settles the merge `v`, and first each merge it reads.
fn settle(
    trace: &Trace,
    bits: &Bits,
    fate: &mut Vec<Option<Fate>>,
    v: usize,
    depth: usize,
) -> Result<(), String> {
    if fate[v].is_some() {
        return Ok(());
    }
    if depth > trace.values.len() {
        return Err(format!("the merge v{v} reads itself"));
    }
    let Def::Merge(arms) = &trace.values[v].def else {
        unreachable!("only a merge is settled late");
    };
    let mut left: Vec<(ValueId, Guard)> = Vec::new();
    for (arm, guard) in arms {
        let folded = bits.fold(guard);
        if matches!(folded, Folded::False) {
            continue;
        }
        let at = arm.0 as usize;
        if at >= fate.len() {
            return Err(format!(
                "the merge v{v} reads v{at}, which the trace does not hold"
            ));
        }
        settle(trace, bits, fate, at, depth + 1)?;
        let arm = resolve_settled(fate, *arm);
        if matches!(fate[arm.0 as usize], Some(Fate::Cut)) {
            return Err(format!(
                "the merge v{v} keeps an arm over {:?} whose value v{} the pins cut",
                folded.guard(),
                arm.0
            ));
        }
        left.push((arm, folded.guard()));
    }
    fate[v] = Some(match &left[..] {
        [] => Fate::Cut,
        [(only, _)] => Fate::Is(*only),
        _ => Fate::Kept(Def::Merge(left)),
    });
    Ok(())
}

fn resolve_settled(fate: &[Option<Fate>], mut v: ValueId) -> ValueId {
    while let Some(Some(Fate::Is(next))) = fate.get(v.0 as usize) {
        v = *next;
    }
    v
}

fn resolve(fate: &[Fate], mut v: ValueId) -> ValueId {
    while let Some(Fate::Is(next)) = fate.get(v.0 as usize) {
        v = *next;
    }
    v
}

/// Each fact bit's constant under the pins, and the bit an unpinned one
/// takes once the pinned ones close up.
struct Bits {
    constant: Vec<Option<bool>>,
    bit: Vec<u8>,
}

enum Folded {
    True,
    False,
    Guard(Guard),
}

impl Folded {
    fn guard(self) -> Guard {
        match self {
            Folded::True => Guard::Always,
            Folded::False => !Guard::Always,
            Folded::Guard(g) => g,
        }
    }
}

impl Bits {
    fn of(trace: &Trace, pins: &[(&str, &str)]) -> Bits {
        let constant: Vec<Option<bool>> = trace
            .facts
            .table
            .iter()
            .map(|fact| match fact {
                Fact::Switch { name, value } => pins
                    .iter()
                    .find(|(pin, _)| pin == name)
                    .map(|(_, pinned)| pinned == value),
                _ => None,
            })
            .collect();
        let mut next = 0u8;
        let bit = constant
            .iter()
            .map(|c| {
                let b = next;
                if c.is_none() {
                    next += 1;
                }
                b
            })
            .collect();
        Bits { constant, bit }
    }

    fn fold(&self, guard: &Guard) -> Folded {
        match guard {
            Guard::Always => Folded::True,
            Guard::Fact(b) => match self.constant.get(*b as usize).copied().flatten() {
                Some(true) => Folded::True,
                Some(false) => Folded::False,
                None => Folded::Guard(Guard::Fact(self.bit[*b as usize])),
            },
            Guard::Not(a) => match self.fold(a) {
                Folded::True => Folded::False,
                Folded::False => Folded::True,
                Folded::Guard(g) => Folded::Guard(!g),
            },
            Guard::And(a, b) => match (self.fold(a), self.fold(b)) {
                (Folded::False, _) | (_, Folded::False) => Folded::False,
                (Folded::True, x) | (x, Folded::True) => x,
                (Folded::Guard(a), Folded::Guard(b)) => Folded::Guard(Guard::and(a, b)),
            },
            Guard::Or(a, b) => match (self.fold(a), self.fold(b)) {
                (Folded::True, _) | (_, Folded::True) => Folded::True,
                (Folded::False, x) | (x, Folded::False) => x,
                (Folded::Guard(a), Folded::Guard(b)) => Folded::Guard(Guard::or(a, b)),
            },
        }
    }

    /// `select` with its pinned bits read as constants: `None` when they
    /// select no lane.
    fn select(&self, select: Selection) -> Option<Selection> {
        let mut out = Selection::ALL;
        for b in 0..32u8 {
            let one = 1u32 << b;
            if select.mask & one == 0 {
                continue;
            }
            let want = select.value & one != 0;
            match self.constant.get(b as usize).copied().flatten() {
                Some(c) if c == want => {}
                Some(_) => return None,
                None => {
                    let to = 1u32 << self.bit[b as usize];
                    out.mask |= to;
                    if want {
                        out.value |= to;
                    }
                }
            }
        }
        Some(out)
    }

    fn input(&self, input: &RuntimeInput) -> Option<RuntimeInput> {
        Some(match *input {
            RuntimeInput::RowPermutation { select } => RuntimeInput::RowPermutation {
                select: self.select(select)?,
            },
            RuntimeInput::Geometry { kind } => RuntimeInput::Geometry {
                kind: match kind {
                    crate::value::GeomKind::GroupIndptr { select } => {
                        crate::value::GeomKind::GroupIndptr {
                            select: self.select(select)?,
                        }
                    }
                    crate::value::GeomKind::LaneIndptr { select } => {
                        crate::value::GeomKind::LaneIndptr {
                            select: self.select(select)?,
                        }
                    }
                    other => other,
                },
            },
            other => other,
        })
    }
}

/// A value of any IR type as a tree of its fields, every `ValueId` marked,
/// so one walk renumbers the values an op, a declaration, an output or a
/// cover reads.
// TODO: poem-compiler's `tree.rs` walks ops the same way; one of the two
// could serve both once the compiler reads it from here.
mod tree {
    use serde::de::value::{MapDeserializer, SeqDeserializer};
    use serde::de::{self, DeserializeOwned, IntoDeserializer};
    use serde::ser::{self, Serialize};

    use crate::value::ValueId;

    /// `x` with every value renumbered by `f`; `None` if `f` cuts one.
    pub(super) fn renumbered<T: Serialize + DeserializeOwned>(
        x: &T,
        f: &impl Fn(ValueId) -> Option<ValueId>,
    ) -> Option<T> {
        let tree = x.serialize(Ser).expect("an IR value serializes to a tree");
        let tree = walk(tree, f)?;
        Some(T::deserialize(De(tree)).expect("a renumbered IR value reads back"))
    }

    fn walk(tree: Tree, f: &impl Fn(ValueId) -> Option<ValueId>) -> Option<Tree> {
        Some(match tree {
            Tree::Id(id) => Tree::Id(f(ValueId(id))?.0),
            Tree::Some(inner) => Tree::Some(Box::new(walk(*inner, f)?)),
            Tree::Seq(items) => Tree::Seq(
                items
                    .into_iter()
                    .map(|t| walk(t, f))
                    .collect::<Option<_>>()?,
            ),
            Tree::Map(items) => Tree::Map(
                items
                    .into_iter()
                    .map(|(k, v)| Some((walk(k, f)?, walk(v, f)?)))
                    .collect::<Option<_>>()?,
            ),
            Tree::Struct(fields) => Tree::Struct(
                fields
                    .into_iter()
                    .map(|(k, v)| Some((k, walk(v, f)?)))
                    .collect::<Option<_>>()?,
            ),
            Tree::Variant(name, inner) => Tree::Variant(name, Box::new(walk(*inner, f)?)),
            leaf => leaf,
        })
    }

    #[derive(Clone, Debug)]
    enum Tree {
        Id(u32),
        F32(u32),
        F64(u64),
        Int(i128),
        Bool(bool),
        Str(String),
        Unit,
        None,
        Some(Box<Tree>),
        Seq(Vec<Tree>),
        Map(Vec<(Tree, Tree)>),
        Struct(Vec<(&'static str, Tree)>),
        Variant(&'static str, Box<Tree>),
    }

    #[derive(Debug)]
    struct Error(String);

    impl std::fmt::Display for Error {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for Error {}

    impl ser::Error for Error {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Error(msg.to_string())
        }
    }

    impl de::Error for Error {
        fn custom<T: std::fmt::Display>(msg: T) -> Self {
            Error(msg.to_string())
        }
    }

    struct Ser;
    struct Items(Vec<Tree>, Option<&'static str>);
    struct Fields(Vec<(&'static str, Tree)>, Option<&'static str>);
    struct Entries(Vec<(Tree, Tree)>, Option<Tree>);

    fn wrap(variant: Option<&'static str>, tree: Tree) -> Tree {
        match variant {
            Some(name) => Tree::Variant(name, Box::new(tree)),
            None => tree,
        }
    }

    impl ser::Serializer for Ser {
        type Ok = Tree;
        type Error = Error;
        type SerializeSeq = Items;
        type SerializeTuple = Items;
        type SerializeTupleStruct = Items;
        type SerializeTupleVariant = Items;
        type SerializeMap = Entries;
        type SerializeStruct = Fields;
        type SerializeStructVariant = Fields;

        fn serialize_bool(self, v: bool) -> Result<Tree, Error> {
            Ok(Tree::Bool(v))
        }
        fn serialize_i8(self, v: i8) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_i16(self, v: i16) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_i32(self, v: i32) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_i64(self, v: i64) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_u8(self, v: u8) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_u16(self, v: u16) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_u32(self, v: u32) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_u64(self, v: u64) -> Result<Tree, Error> {
            Ok(Tree::Int(v.into()))
        }
        fn serialize_f32(self, v: f32) -> Result<Tree, Error> {
            Ok(Tree::F32(v.to_bits()))
        }
        fn serialize_f64(self, v: f64) -> Result<Tree, Error> {
            Ok(Tree::F64(v.to_bits()))
        }
        fn serialize_char(self, v: char) -> Result<Tree, Error> {
            Ok(Tree::Str(v.to_string()))
        }
        fn serialize_str(self, v: &str) -> Result<Tree, Error> {
            Ok(Tree::Str(v.to_string()))
        }
        fn serialize_bytes(self, v: &[u8]) -> Result<Tree, Error> {
            Ok(Tree::Seq(
                v.iter().map(|b| Tree::Int((*b).into())).collect(),
            ))
        }
        fn serialize_none(self) -> Result<Tree, Error> {
            Ok(Tree::None)
        }
        fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<Tree, Error> {
            Ok(Tree::Some(Box::new(value.serialize(Ser)?)))
        }
        fn serialize_unit(self) -> Result<Tree, Error> {
            Ok(Tree::Unit)
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<Tree, Error> {
            Ok(Tree::Unit)
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
        ) -> Result<Tree, Error> {
            Ok(Tree::Variant(variant, Box::new(Tree::Unit)))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            name: &'static str,
            value: &T,
        ) -> Result<Tree, Error> {
            match (name, value.serialize(Ser)?) {
                ("ValueId", Tree::Int(id)) => Ok(Tree::Id(
                    u32::try_from(id).map_err(|_| Error("a value id fits 32 bits".into()))?,
                )),
                (_, inner) => Ok(inner),
            }
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
            value: &T,
        ) -> Result<Tree, Error> {
            Ok(Tree::Variant(variant, Box::new(value.serialize(Ser)?)))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<Items, Error> {
            Ok(Items(Vec::with_capacity(len.unwrap_or(0)), None))
        }
        fn serialize_tuple(self, len: usize) -> Result<Items, Error> {
            Ok(Items(Vec::with_capacity(len), None))
        }
        fn serialize_tuple_struct(self, _: &'static str, len: usize) -> Result<Items, Error> {
            Ok(Items(Vec::with_capacity(len), None))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<Items, Error> {
            Ok(Items(Vec::with_capacity(len), Some(variant)))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<Entries, Error> {
            Ok(Entries(Vec::with_capacity(len.unwrap_or(0)), None))
        }
        fn serialize_struct(self, _: &'static str, len: usize) -> Result<Fields, Error> {
            Ok(Fields(Vec::with_capacity(len), None))
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<Fields, Error> {
            Ok(Fields(Vec::with_capacity(len), Some(variant)))
        }
    }

    macro_rules! items {
        ($($trait:ident :: $method:ident),+) => {
            $(
                impl ser::$trait for Items {
                    type Ok = Tree;
                    type Error = Error;
                    fn $method<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
                        self.0.push(value.serialize(Ser)?);
                        Ok(())
                    }
                    fn end(self) -> Result<Tree, Error> {
                        Ok(wrap(self.1, Tree::Seq(self.0)))
                    }
                }
            )+
        };
    }

    items!(
        SerializeSeq::serialize_element,
        SerializeTuple::serialize_element,
        SerializeTupleStruct::serialize_field,
        SerializeTupleVariant::serialize_field
    );

    macro_rules! fields {
        ($($trait:ident),+) => {
            $(
                impl ser::$trait for Fields {
                    type Ok = Tree;
                    type Error = Error;
                    fn serialize_field<T: ?Sized + Serialize>(
                        &mut self,
                        key: &'static str,
                        value: &T,
                    ) -> Result<(), Error> {
                        self.0.push((key, value.serialize(Ser)?));
                        Ok(())
                    }
                    fn end(self) -> Result<Tree, Error> {
                        Ok(wrap(self.1, Tree::Struct(self.0)))
                    }
                }
            )+
        };
    }

    fields!(SerializeStruct, SerializeStructVariant);

    impl ser::SerializeMap for Entries {
        type Ok = Tree;
        type Error = Error;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Error> {
            self.1 = Some(key.serialize(Ser)?);
            Ok(())
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
            let key = self
                .1
                .take()
                .ok_or_else(|| Error("a map value comes after its key".into()))?;
            self.0.push((key, value.serialize(Ser)?));
            Ok(())
        }
        fn end(self) -> Result<Tree, Error> {
            Ok(Tree::Map(self.0))
        }
    }

    struct De(Tree);

    impl<'de> IntoDeserializer<'de, Error> for Tree {
        type Deserializer = De;
        fn into_deserializer(self) -> De {
            De(self)
        }
    }

    impl<'de> de::Deserializer<'de> for De {
        type Error = Error;

        fn deserialize_any<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            match self.0 {
                Tree::Id(id) => visitor.visit_u32(id),
                Tree::F32(bits) => visitor.visit_f32(f32::from_bits(bits)),
                Tree::F64(bits) => visitor.visit_f64(f64::from_bits(bits)),
                Tree::Int(n) => match u64::try_from(n) {
                    Ok(n) => visitor.visit_u64(n),
                    Err(_) => visitor.visit_i64(
                        i64::try_from(n)
                            .map_err(|_| Error("an integer field fits 64 bits".into()))?,
                    ),
                },
                Tree::Bool(b) => visitor.visit_bool(b),
                Tree::Str(s) => visitor.visit_string(s),
                Tree::Unit => visitor.visit_unit(),
                Tree::None => visitor.visit_none(),
                Tree::Some(inner) => visitor.visit_some(De(*inner)),
                Tree::Seq(items) => visitor.visit_seq(SeqDeserializer::new(items.into_iter())),
                Tree::Map(items) => visitor.visit_map(MapDeserializer::new(items.into_iter())),
                Tree::Struct(fields) => visitor.visit_map(MapDeserializer::new(fields.into_iter())),
                Tree::Variant(..) => Err(Error("a variant read where no enum is".into())),
            }
        }

        fn deserialize_option<V: de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            match self.0 {
                Tree::None | Tree::Unit => visitor.visit_none(),
                Tree::Some(inner) => visitor.visit_some(De(*inner)),
                other => visitor.visit_some(De(other)),
            }
        }

        fn deserialize_newtype_struct<V: de::Visitor<'de>>(
            self,
            _: &'static str,
            visitor: V,
        ) -> Result<V::Value, Error> {
            visitor.visit_newtype_struct(self)
        }

        fn deserialize_enum<V: de::Visitor<'de>>(
            self,
            _: &'static str,
            _: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Error> {
            match self.0 {
                Tree::Variant(name, inner) => visitor.visit_enum(Variant(name, *inner)),
                Tree::Str(name) => visitor.visit_enum(name.into_deserializer()),
                other => Err(Error(format!("an enum read from {other:?}"))),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf unit unit_struct seq tuple tuple_struct map struct
            identifier ignored_any
        }
    }

    struct Variant(&'static str, Tree);

    impl<'de> de::EnumAccess<'de> for Variant {
        type Error = Error;
        type Variant = De;

        fn variant_seed<S: de::DeserializeSeed<'de>>(
            self,
            seed: S,
        ) -> Result<(S::Value, De), Error> {
            let name = seed.deserialize(self.0.into_deserializer())?;
            Ok((name, De(self.1)))
        }
    }

    impl<'de> de::VariantAccess<'de> for De {
        type Error = Error;

        fn unit_variant(self) -> Result<(), Error> {
            Ok(())
        }

        fn newtype_variant_seed<S: de::DeserializeSeed<'de>>(
            self,
            seed: S,
        ) -> Result<S::Value, Error> {
            seed.deserialize(self)
        }

        fn tuple_variant<V: de::Visitor<'de>>(
            self,
            _: usize,
            visitor: V,
        ) -> Result<V::Value, Error> {
            de::Deserializer::deserialize_any(self, visitor)
        }

        fn struct_variant<V: de::Visitor<'de>>(
            self,
            _: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Error> {
            de::Deserializer::deserialize_any(self, visitor)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{lane_hash, pinned};
    use crate::canon::{difference, normal};
    use crate::cover::{Binding, Cover, CoverId, ExecCapability, Realization, RealizeGuard};
    use crate::fact::{Builtin, Fact};
    use crate::guard::Guard;
    use crate::ops::Elemwise;
    use crate::trace::{CoverHint, Node, Output, Platform, Trace};
    use crate::value::{
        Def, Dim, Dtype, GeomKind, RuntimeInput, Selection, Ty, ValueDecl, ValueId,
    };

    fn ty() -> Ty {
        Ty::Tensor {
            shape: vec![Dim::Tokens, Dim::Const(8)],
            dtype: Dtype::Bf16,
        }
    }

    fn decl(def: Def) -> ValueDecl {
        ValueDecl { def, ty: ty() }
    }

    fn cast(x: u32, y: u32, guard: Guard) -> Node {
        Node {
            op: Elemwise::Cast {
                x: ValueId(x),
                y: ValueId(y),
            }
            .into(),
            guard,
        }
    }

    fn output(name: &str, v: u32) -> Output {
        Output {
            name: name.into(),
            value: ValueId(v),
            grid: None,
            planes: vec![],
        }
    }

    fn realization(guard: RealizeGuard) -> Realization {
        Realization {
            guard,
            mode: ExecCapability::CaptureSafe,
            binding: Binding::SynthRegion(7),
            may_decline: false,
            scratch: Default::default(),
            aliases: vec![],
            layout_reqs: vec![],
            synth: None,
            call: None,
            cost_us: 1.0,
        }
    }

    /// A model whose switch `mode` (`off`, `mtp`) parts its rows: bit 0 is
    /// `mode = mtp`, bit 1 the lane drafting, bit 2 `mode = off`.
    ///
    /// v0 tokens; v1 = cast(v0) under mtp (node 0); v2 = cast(v0) under not
    /// mtp (node 1); v3 = merge(v1 | mtp, v2 | not mtp); v4 = cast(v3)
    /// (node 2); v5 = cast(v0) under drafts (node 3); v6 the lanes of
    /// drafting rows; v7 the lanes of `off` rows; v8 = cast(v0) under off
    /// and drafts (node 4).
    fn switched() -> Trace {
        let mut facts = crate::Facts::default();
        facts.declare("mode", &["off", "mtp"]).unwrap();
        let mtp = facts.switch("mode", "mtp");
        let drafts = facts.builtin(Builtin::Drafts);
        let off = facts.switch("mode", "off");
        assert_eq!(
            (mtp.clone(), drafts.clone(), off.clone()),
            (Guard::Fact(0), Guard::Fact(1), Guard::Fact(2))
        );
        Trace {
            name: "switched".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values: vec![
                decl(Def::Input(RuntimeInput::Tokens)),
                decl(Def::Op(0)),
                decl(Def::Op(1)),
                decl(Def::Merge(vec![
                    (ValueId(1), mtp.clone()),
                    (ValueId(2), !mtp.clone()),
                ])),
                decl(Def::Op(2)),
                decl(Def::Op(3)),
                decl(Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::LaneIndptr {
                        select: Selection {
                            mask: 0b010,
                            value: 0b010,
                        },
                    },
                })),
                decl(Def::Input(RuntimeInput::Geometry {
                    kind: GeomKind::LaneIndptr {
                        select: Selection {
                            mask: 0b100,
                            value: 0b100,
                        },
                    },
                })),
                decl(Def::Op(4)),
            ],
            nodes: vec![
                cast(0, 1, mtp.clone()),
                cast(0, 2, !mtp.clone()),
                cast(3, 4, Guard::Always),
                cast(0, 5, drafts.clone()),
                cast(0, 8, Guard::and(off.clone(), drafts.clone())),
            ],
            outputs: vec![
                output("logits", 4),
                output("mtp.drafts", 1),
                output("drafted", 5),
            ],
            drafter: None,
            facts,
            inputs: vec![],
            covers: vec![
                Cover {
                    span: 0..2,
                    children: vec![CoverId(1)],
                    ins: vec![ValueId(0)],
                    outs: vec![ValueId(1), ValueId(2)],
                    candidates: vec![
                        realization(RealizeGuard::StaticFact(Guard::and(
                            mtp.clone(),
                            drafts.clone(),
                        ))),
                        realization(RealizeGuard::StaticFact(!mtp.clone())),
                        realization(RealizeGuard::StaticFact(drafts.clone())),
                    ],
                },
                Cover {
                    span: 1..2,
                    children: vec![],
                    ins: vec![ValueId(0)],
                    outs: vec![ValueId(2)],
                    candidates: vec![realization(RealizeGuard::Unconditional)],
                },
                Cover {
                    span: 2..4,
                    children: vec![],
                    ins: vec![ValueId(3), ValueId(0)],
                    outs: vec![ValueId(4), ValueId(5)],
                    candidates: vec![realization(RealizeGuard::StaticFact(drafts))],
                },
            ],
            cover_hints: vec![
                CoverHint {
                    role: "mtp".into(),
                    nodes: 0..1,
                },
                CoverHint {
                    role: "tail".into(),
                    nodes: 2..5,
                },
            ],
            banks: vec![],
            ragged_axes: vec![],
        }
    }

    fn reads(t: &Trace, n: usize) -> u32 {
        match &t.nodes[n].op {
            crate::Operation::Elemwise(Elemwise::Cast { x, .. }) => x.0,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_merge_keeps_the_arms_the_pins_leave() {
        let off = pinned(&switched(), &[("mode", "off")]).unwrap();
        // v1 and node 0 are cut; v3 reads as v2, now v1.
        assert_eq!(off.nodes.len(), 4);
        assert!(off.values.iter().all(|d| !matches!(d.def, Def::Merge(_))));
        assert_eq!(off.values.len(), 7);
        assert_eq!(
            reads(&off, 1),
            1,
            "the cast after the merge reads its one arm"
        );
        assert_eq!(
            off.outputs
                .iter()
                .map(|o| (o.name.as_str(), o.value.0))
                .collect::<Vec<_>>(),
            [("logits", 2), ("drafted", 3)],
            "an output only the cut arm computes is not served"
        );

        let mtp = pinned(&switched(), &[("mode", "mtp")]).unwrap();
        assert_eq!(reads(&mtp, 1), 1, "the merge reads as the mtp arm");
        assert!(mtp.outputs.iter().any(|o| o.name == "mtp.drafts"));
        // The node under `off ∧ drafts` and the lanes of `off` rows are cut.
        assert_eq!(mtp.nodes.len(), 3);
    }

    #[test]
    fn a_merge_left_two_arms_keeps_them_under_their_folded_guards() {
        let mut t = switched();
        // A merge over three arms: mtp, drafts ∧ ¬mtp, ¬drafts ∧ ¬mtp.
        let (mtp, drafts) = (Guard::Fact(0), Guard::Fact(1));
        t.values[3].def = Def::Merge(vec![
            (ValueId(1), mtp.clone()),
            (ValueId(2), Guard::and(drafts.clone(), !mtp.clone())),
            (ValueId(5), Guard::and(!drafts, !mtp)),
        ]);
        let off = pinned(&t, &[("mode", "off")]).unwrap();
        let merge = off
            .values
            .iter()
            .find_map(|d| match &d.def {
                Def::Merge(arms) => Some(arms.clone()),
                _ => None,
            })
            .expect("two arms left keep the merge");
        assert_eq!(
            merge,
            [(ValueId(1), Guard::Fact(0)), (ValueId(4), !Guard::Fact(0))],
            "v2 is now v1 and v5, after the kept merge, v4"
        );
    }

    #[test]
    fn the_kept_nodes_close_up_and_their_values_follow() {
        let off = pinned(&switched(), &[("mode", "off")]).unwrap();
        let ops: Vec<u32> = off
            .values
            .iter()
            .filter_map(|d| match d.def {
                Def::Op(n) => Some(n),
                _ => None,
            })
            .collect();
        assert_eq!(ops, [0, 1, 2, 3]);
        // Every node's output is the value that names it.
        for (n, node) in off.nodes.iter().enumerate() {
            let mut outs = Vec::new();
            crate::operands::Operands::outputs(&node.op, &mut outs);
            for v in outs {
                assert_eq!(off.values[v.0 as usize].def, Def::Op(n as u32));
            }
        }
        crate::check(&off).unwrap();
        crate::check(&pinned(&switched(), &[("mode", "mtp")]).unwrap()).unwrap();
    }

    #[test]
    fn the_facts_left_close_up_their_bits() {
        let off = pinned(&switched(), &[("mode", "off")]).unwrap();
        assert_eq!(off.facts.table, [Fact::Builtin(Builtin::Drafts)]);
        assert!(off.facts.switches.is_empty());
        // `drafts`, bit 1, is bit 0; `off ∧ drafts` is `drafts`.
        assert_eq!(off.nodes[2].guard, Guard::Fact(0));
        assert_eq!(off.nodes[3].guard, Guard::Fact(0));
        // The pinned facts' guards are gone: `¬mtp` holds always.
        assert_eq!(off.nodes[0].guard, Guard::Always);
    }

    #[test]
    fn a_selection_reads_its_pinned_bits_as_constants() {
        let lanes = |t: &Trace| -> Vec<Selection> {
            t.values
                .iter()
                .filter_map(|d| match d.def {
                    Def::Input(RuntimeInput::Geometry {
                        kind: GeomKind::LaneIndptr { select },
                    }) => Some(select),
                    _ => None,
                })
                .collect()
        };
        let off = pinned(&switched(), &[("mode", "off")]).unwrap();
        // The drafting lanes move from bit 1 to bit 0; the `off` lanes are
        // every lane.
        assert_eq!(
            lanes(&off),
            [Selection { mask: 1, value: 1 }, Selection::ALL]
        );
        let mtp = pinned(&switched(), &[("mode", "mtp")]).unwrap();
        assert_eq!(
            lanes(&mtp),
            [Selection { mask: 1, value: 1 }],
            "no lane is `off`"
        );
    }

    #[test]
    fn a_cover_keeps_its_kept_nodes_and_folds_its_guards() {
        let off = pinned(&switched(), &[("mode", "off")]).unwrap();
        // Cover 0 spans node 1 only now, as its child does.
        assert_eq!(off.covers[0].span, 0..1);
        assert_eq!(off.covers[0].ins, [ValueId(0)]);
        assert_eq!(off.covers[0].outs, [ValueId(1)]);
        assert_eq!(
            off.covers[0]
                .candidates
                .iter()
                .map(|r| r.guard.clone())
                .collect::<Vec<_>>(),
            [
                RealizeGuard::Unconditional,
                RealizeGuard::StaticFact(Guard::Fact(0))
            ],
            "the mtp realization is cut, `¬mtp` holds always, `drafts` moves to bit 0"
        );
        assert_eq!(off.covers[0].children, [CoverId(1)]);
        assert_eq!(off.covers[2].span, 1..3);
        assert_eq!(off.covers[2].ins, [ValueId(1), ValueId(0)]);

        let mtp = pinned(&switched(), &[("mode", "mtp")]).unwrap();
        // Cover 1 spanned node 1 alone, which is cut: it goes, and so does
        // its parent's mention of it; cover 2 is cover 1 now.
        assert_eq!(mtp.covers.len(), 2);
        assert!(mtp.covers[0].children.is_empty());
        assert_eq!(mtp.covers[1].span, 1..3);
        assert_eq!(
            mtp.cover_hints
                .iter()
                .map(|h| (h.role.as_str(), h.nodes.clone()))
                .collect::<Vec<_>>(),
            [("mtp", 0..1), ("tail", 1..3)]
        );
    }

    #[test]
    fn a_pin_names_a_declared_switch_and_value_once() {
        let t = switched();
        assert!(
            pinned(&t, &[("drafter", "mtp")])
                .unwrap_err()
                .contains("no switch `drafter`")
        );
        assert!(
            pinned(&t, &[("mode", "eagle")])
                .unwrap_err()
                .contains("not `eagle`")
        );
        assert!(
            pinned(&t, &[("mode", "off"), ("mode", "mtp")])
                .unwrap_err()
                .contains("pinned twice")
        );
    }

    #[test]
    fn a_kept_node_reading_a_cut_value_is_refused() {
        let mut t = switched();
        // Node 2 reads v1, the mtp arm, on every row.
        t.nodes[2] = cast(1, 4, Guard::Always);
        let why = pinned(&t, &[("mode", "off")]).unwrap_err();
        assert!(why.contains("node 2") && why.contains("v1"), "{why}");
    }

    /// The trace an older deployment that serves `off` records: no switch,
    /// the off arm's cast on every row.
    fn recorded_off() -> Trace {
        let mut facts = crate::Facts::default();
        let drafts = facts.builtin(Builtin::Drafts);
        Trace {
            name: "switched".into(),
            platform: Platform::Cuda,
            params: vec![],
            caches: vec![],
            values: vec![
                decl(Def::Input(RuntimeInput::Tokens)),
                decl(Def::Op(0)),
                decl(Def::Op(1)),
                decl(Def::Op(2)),
                decl(Def::Op(3)),
            ],
            nodes: vec![
                cast(0, 4, Guard::and(drafts.clone(), drafts.clone())),
                cast(0, 2, Guard::Always),
                cast(2, 3, Guard::Always),
                cast(0, 1, drafts),
            ],
            outputs: vec![output("drafted", 1), output("logits", 3)],
            drafter: None,
            facts,
            inputs: vec![],
            covers: vec![],
            cover_hints: vec![],
            banks: vec![],
            ragged_axes: vec![],
        }
    }

    #[test]
    fn a_pinned_lane_hashes_as_the_trace_that_serves_it_alone() {
        let off = pinned(&switched(), &[("mode", "off")]).unwrap();
        assert_eq!(difference(&off, &recorded_off()), None);
        assert_eq!(lane_hash(&off), lane_hash(&recorded_off()));
        let mtp = pinned(&switched(), &[("mode", "mtp")]).unwrap();
        assert!(difference(&mtp, &recorded_off()).is_some());
        assert_ne!(lane_hash(&mtp), lane_hash(&recorded_off()));
    }

    #[test]
    fn normal_differs_exactly_where_difference_finds_a_difference() {
        let base = recorded_off();
        let mut variants: Vec<Trace> = vec![base.clone()];
        // Recorded in another order: the same.
        let mut reordered = base.clone();
        reordered.outputs.reverse();
        variants.push(reordered);
        // Another op on a node.
        let mut retyped = base.clone();
        retyped.nodes[2].op = Elemwise::Cast {
            x: ValueId(0),
            y: ValueId(3),
        }
        .into();
        variants.push(retyped);
        // A node under another guard.
        let mut reguarded = base.clone();
        reguarded.nodes[1].guard = Guard::Fact(0);
        variants.push(reguarded);
        // An output renamed.
        let mut renamed = base.clone();
        renamed.outputs[0].name = "drafts".into();
        variants.push(renamed);
        // Another fact.
        let mut refacted = base.clone();
        refacted.facts.table[0] = Fact::Builtin(Builtin::Scores);
        variants.push(refacted);
        // A drafter.
        let mut drafting = base.clone();
        drafting.drafter = Some(crate::trace::BlockDrafter {
            rows: 4,
            mask_token: 9,
            proposals_from: 1,
        });
        variants.push(drafting);
        // A dead node added: computes nothing anyone sees.
        let mut dead = base.clone();
        dead.values.push(decl(Def::Op(4)));
        dead.nodes.push(cast(0, 5, Guard::Always));
        variants.push(dead);
        variants.push(pinned(&switched(), &[("mode", "off")]).unwrap());
        variants.push(pinned(&switched(), &[("mode", "mtp")]).unwrap());
        variants.push(switched());

        let mut same = 0;
        for a in &variants {
            for b in &variants {
                let alike = difference(a, b).is_none();
                assert_eq!(
                    alike,
                    normal(a) == normal(b),
                    "difference {:?}\n{}\n{}",
                    difference(a, b),
                    normal(a),
                    normal(b)
                );
                same += usize::from(alike);
            }
        }
        // Each variant is like itself, and the base like its reordering,
        // its dead node and the `off` lane, each pair both ways.
        assert!(same > variants.len(), "{same}");
    }
}
