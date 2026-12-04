//! Fusion patterns written by example: a pattern is a small trace of the ops a
//! model writes, over named holes, which the compiler matches against a model's
//! trace and annotates with a non-destructive `Cover` + `BoundCall`.

use std::borrow::Cow;
use std::cell::RefCell;

use poem_ir::{
    BoundAttr, CacheRow, Def, Dim, Dtype, PatternAlt, StructKind, TensorReq, Trace, Ty, ValueId,
};

use crate::declare::{Precision, Weight};
use crate::record::{Recorder, Value};

/// A wildcard attribute. The pattern traces with a sentinel no model states
/// (a NaN payload, a width beyond any device), and the matcher binds whatever
/// the matched op holds in its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attr {
    F32(u32),
    U32(u32),
}

impl Attr {
    const F32_BASE: u32 = 0x7fc0_5000;
    const U32_BASE: u32 = 0x7a5a_0000;
    /// Anonymous wildcard `f32` (matches any `f32` without binding or unifying).
    pub const ANY_F32: u32 = 0x7fc0_5fff;
    /// Anonymous wildcard `u32` (matches any `u32` without binding or unifying).
    pub const ANY_U32: u32 = 0x7a5a_ffff;

    pub(crate) fn is_u32_sentinel(v: u32) -> bool {
        (Self::U32_BASE..=Self::ANY_U32).contains(&v)
    }
}

#[derive(Clone, Debug)]
pub struct Template {
    pub trace: Trace,
    pub names: Vec<(Cow<'static, str>, ValueId)>,
    pub exports: Vec<ValueId>,
    pub attrs: Vec<(Cow<'static, str>, Attr)>,
    pub consts: Vec<(Cow<'static, str>, BoundAttr)>,
    pub free: Vec<Cow<'static, str>>,
    pub require: Vec<(Cow<'static, str>, TensorReq)>,
    pub half_attrs: Vec<(Cow<'static, str>, Cow<'static, str>)>,
}

impl Template {
    #[must_use]
    pub fn value(&self, name: &str) -> Option<ValueId> {
        self.names
            .iter()
            .find(|(n, _)| n.as_ref() == name)
            .map(|(_, v)| *v)
    }

    #[must_use]
    pub fn to_pattern_alt(&self) -> PatternAlt {
        PatternAlt {
            trace: self.trace.clone(),
            names: self
                .names
                .iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect(),
            exports: self.exports.clone(),
            attrs: self
                .attrs
                .iter()
                .map(|(k, a)| match *a {
                    Attr::F32(bits) => (k.to_string(), true, bits),
                    Attr::U32(val) => (k.to_string(), false, val),
                })
                .collect(),
            consts: self
                .consts
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
            free: self.free.iter().map(ToString::to_string).collect(),
            require: self
                .require
                .iter()
                .map(|(k, r)| (k.to_string(), r.clone()))
                .collect(),
            half_attrs: self
                .half_attrs
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect(),
        }
    }

    #[must_use]
    pub fn from_pattern_alt(alt: PatternAlt) -> Self {
        Self {
            trace: alt.trace,
            names: alt
                .names
                .into_iter()
                .map(|(k, v)| (Cow::Owned(k), v))
                .collect(),
            exports: alt.exports,
            attrs: alt
                .attrs
                .into_iter()
                .map(|(k, is_f32, bits)| {
                    (
                        Cow::Owned(k),
                        if is_f32 {
                            Attr::F32(bits)
                        } else {
                            Attr::U32(bits)
                        },
                    )
                })
                .collect(),
            consts: alt
                .consts
                .into_iter()
                .map(|(k, v)| (Cow::Owned(k), v))
                .collect(),
            free: alt.free.into_iter().map(Cow::Owned).collect(),
            require: alt
                .require
                .into_iter()
                .map(|(k, r)| (Cow::Owned(k), r))
                .collect(),
            half_attrs: alt
                .half_attrs
                .into_iter()
                .map(|(a, b)| (Cow::Owned(a), Cow::Owned(b)))
                .collect(),
        }
    }
}

pub struct Pattern {
    rec: Recorder,
    parts: RefCell<Parts>,
}

#[derive(Default)]
struct Parts {
    names: Vec<(Cow<'static, str>, ValueId)>,
    exports: Vec<ValueId>,
    attrs: Vec<(Cow<'static, str>, Attr)>,
    consts: Vec<(Cow<'static, str>, BoundAttr)>,
    free: Vec<Cow<'static, str>>,
    require: Vec<(Cow<'static, str>, TensorReq)>,
    half_attrs: Vec<(Cow<'static, str>, Cow<'static, str>)>,
}

impl Pattern {
    fn named(&self, name: impl Into<Cow<'static, str>>, id: ValueId) {
        let name = name.into();
        let mut parts = self.parts.borrow_mut();
        assert!(
            parts.names.iter().all(|(n, _)| *n != name),
            "`{name}` names two values of one pattern"
        );
        parts.names.push((name, id));
    }

    /// A hole of the given type: it matches any value the trace holds there.
    pub fn value(&self, name: impl Into<Cow<'static, str>>, ty: Ty) -> Value {
        let v = self.rec.fresh(ty);
        self.named(name, v.id());
        v
    }

    /// A hole over rows of `width` bf16 columns.
    pub fn rows(&self, name: impl Into<Cow<'static, str>>, width: u64) -> Value {
        self.value(
            name,
            Ty::Tensor {
                shape: vec![Dim::Tokens, Dim::Const(width)],
                dtype: Dtype::Bf16,
            },
        )
    }

    /// A typed tensor hole over `[Tokens, width]` (or `[Lanes, width]`).
    pub fn tensor(
        &self,
        name: impl Into<Cow<'static, str>>,
        shape: Vec<Dim>,
        dtype: Dtype,
    ) -> Value {
        self.value(name, Ty::Tensor { shape, dtype })
    }

    /// A struct hole (e.g. `AttnPlan`, `MlaPlan`).
    pub fn struct_(&self, name: impl Into<Cow<'static, str>>, kind: StructKind) -> Value {
        self.value(name, Ty::Struct(kind))
    }

    /// A hole of one i32 per row: positions, token ids, a row's lane.
    pub fn indices(&self, name: impl Into<Cow<'static, str>>) -> Value {
        self.value(
            name,
            Ty::Tensor {
                shape: vec![Dim::Tokens],
                dtype: Dtype::I32,
            },
        )
    }

    /// A hole that matches only a weight.
    pub fn weight(
        &self,
        name: impl Into<Cow<'static, str>>,
        shape: impl IntoIterator<Item = u64>,
    ) -> Weight {
        let name = name.into();
        let w = Weight::sym(format!("pattern.{name}"), shape, Dtype::Bf16);
        let id = self.rec.weight(&w);
        self.named(name, id);
        w
    }

    /// A hole that matches only a per-request adapter bank (`Def::Bank`).
    pub fn adapter_weight(
        &self,
        name: impl Into<Cow<'static, str>>,
        shape: impl IntoIterator<Item = u64>,
    ) -> crate::AdapterWeight {
        let name = name.into();
        let w = crate::AdapterWeight::sym(format!("pattern.{name}"), shape, Dtype::Bf16);
        let id = self.rec.adapter_bank(&w);
        self.named(name, id);
        w
    }

    /// A hole that matches only a weight stored at `precision`, whose
    /// products quantize their activations as it says (its planes, an
    /// input scale's among them, holes too).
    pub fn weight_at(
        &self,
        name: impl Into<Cow<'static, str>>,
        shape: impl IntoIterator<Item = u64>,
        precision: Precision,
    ) -> Weight {
        let name = name.into();
        let w = Weight::at(format!("pattern.{name}"), shape, precision);
        let id = self.rec.weight(&w);
        self.named(name, id);
        w
    }

    /// A hole that matches only a cache/state handle.
    pub fn cache(&self, name: impl Into<Cow<'static, str>>) -> ValueId {
        let name = name.into();
        let row = format!("pattern.{name}");
        self.rec.declare_cache(CacheRow::Kv {
            name: row.clone(),
            planes: Vec::new(),
            dtype: Dtype::Bf16,
            window: None,
            head_dim: 0,
            live: None,
            shard: poem_ir::Split::Replicated,
            rows: None,
        });
        let id = self.rec.cache(&row);
        self.named(name, id);
        id
    }

    pub fn f32(&self, name: impl Into<Cow<'static, str>>) -> f32 {
        let name = name.into();
        let mut parts = self.parts.borrow_mut();
        if let Some((_, Attr::F32(bits))) = parts.attrs.iter().find(|(n, _)| *n == name) {
            return f32::from_bits(*bits);
        }
        let bits = Attr::F32_BASE + parts.attrs.len() as u32;
        parts.attrs.push((name, Attr::F32(bits)));
        f32::from_bits(bits)
    }

    pub fn u32(&self, name: impl Into<Cow<'static, str>>) -> u32 {
        let name = name.into();
        let mut parts = self.parts.borrow_mut();
        if let Some((_, Attr::U32(val))) = parts.attrs.iter().find(|(n, _)| *n == name) {
            return *val;
        }
        let value = Attr::U32_BASE + parts.attrs.len() as u32;
        parts.attrs.push((name, Attr::U32(value)));
        value
    }

    /// Anonymous wildcard `f32` (matches any float literal without unifying).
    #[must_use]
    pub fn any_f32(&self) -> f32 {
        f32::from_bits(Attr::ANY_F32)
    }

    /// Anonymous wildcard `u32` (matches any integer literal without unifying).
    #[must_use]
    pub fn any_u32(&self) -> u32 {
        Attr::ANY_U32
    }

    /// Stamp a compile-time constant attribute onto this pattern alternative.
    pub fn const_bool(&self, name: impl Into<Cow<'static, str>>, value: bool) {
        self.parts
            .borrow_mut()
            .consts
            .push((name.into(), BoundAttr::Bool(value)));
    }

    pub fn const_u32(&self, name: impl Into<Cow<'static, str>>, value: u32) {
        self.parts
            .borrow_mut()
            .consts
            .push((name.into(), BoundAttr::U32(value)));
    }

    pub fn const_f32(&self, name: impl Into<Cow<'static, str>>, value: f32) {
        self.parts
            .borrow_mut()
            .consts
            .push((name.into(), BoundAttr::F32(value)));
    }

    pub fn const_str(&self, name: impl Into<Cow<'static, str>>, value: impl Into<String>) {
        self.parts
            .borrow_mut()
            .consts
            .push((name.into(), BoundAttr::Str(value.into())));
    }

    /// Every op of the pattern matches whatever this field holds; the
    /// replacement reads it off the matched op.
    pub fn free(&self, field: impl Into<Cow<'static, str>>) {
        self.parts.borrow_mut().free.push(field.into());
    }

    /// Attach a per-alternative declarative physical tensor requirement to `slot`.
    pub fn require(&self, slot: impl Into<Cow<'static, str>>, req: TensorReq) {
        self.parts.borrow_mut().require.push((slot.into(), req));
    }

    /// Require `half_attr * 2 == full_attr` on two bound `u32` attributes.
    pub fn require_half(
        &self,
        half_attr: impl Into<Cow<'static, str>>,
        full_attr: impl Into<Cow<'static, str>>,
    ) {
        self.parts
            .borrow_mut()
            .half_attrs
            .push((half_attr.into(), full_attr.into()));
    }

    /// Names a value the pattern computes, for the replacement to read; a
    /// value only named must have no reader outside the match.
    pub fn name(&self, name: impl Into<Cow<'static, str>>, v: &Value) {
        self.named(name, v.id());
    }

    /// Names a value the fused op still writes, which the rest of the trace
    /// may read.
    pub fn export(&self, name: impl Into<Cow<'static, str>>, v: &Value) {
        self.named(name, v.id());
        self.parts.borrow_mut().exports.push(v.id());
    }

    /// Creates a new active `Pattern` for incremental Starlark tracing.
    #[must_use]
    pub fn new_active() -> Self {
        Self {
            rec: Recorder::new_pattern(),
            parts: RefCell::new(Parts::default()),
        }
    }

    /// Finalizes a [`Pattern`] into a [`Template`].
    #[must_use]
    pub fn finish(self) -> Template {
        let Pattern { rec, parts } = self;
        let parts = parts.into_inner();
        let trace = rec.finish_unchecked();
        for &id in &parts.exports {
            assert!(
                matches!(trace.values[id.0 as usize].def, Def::Op(i) if (i as usize) < trace.nodes.len()),
                "a pattern exports only a value it computes"
            );
        }
        Template {
            trace,
            names: parts.names,
            exports: parts.exports,
            attrs: parts.attrs,
            consts: parts.consts,
            free: parts.free,
            require: parts.require,
            half_attrs: parts.half_attrs,
        }
    }
}

pub fn template(build: impl FnOnce(&Pattern)) -> Template {
    let p = Pattern::new_active();
    build(&p);
    p.finish()
}

/// Records a concrete (non-pattern) [`Trace`] using the [`Pattern`] fixture
/// helper API so width-derived constants (e.g. `1.0 / width` in `rmsnorm`)
/// keep their concrete float values rather than `Attr::ANY_F32` wildcards.
pub fn concrete_trace(build: impl FnOnce(&Pattern)) -> Trace {
    let p = Pattern {
        rec: Recorder::new("concrete", poem_ir::Platform::Cuda, Vec::new()),
        parts: RefCell::new(Parts::default()),
    };
    build(&p);
    p.finish().trace
}
