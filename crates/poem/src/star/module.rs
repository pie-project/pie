//! Stage-0 composable modules (`module(s, forward)`), deferred path-bound leaf
//! constructors (`linear`, `embed`, `expert_bank`), and stage-enforced purity.
//!
//! Constructors (`weight`, `linear`, `embed`, `expert_bank`, `state`) are legal
//! only during layout declaration (`Stage::Declare`); `ops.*` are legal only
//! during tracing (`Stage::Forward`). `DeferredLeaf` descriptors are returned
//! before enclosing `struct`s assign their paths and materialize during
//! `paths::named`'s pre-order walk once their canonical path is known.

use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::coerce::Coerce;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::eval::{Arguments, Evaluator};
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::{
    Freeze, FreezeResult, Freezer, Heap, NoSerialize, StarlarkValue, Trace, Value, ValueLike,
};
use starlark::{starlark_complex_value, starlark_simple_value};
use starlark_derive::{starlark_module, starlark_value};

use crate::star::forward::ValueHandle;
use crate::star::layout::COMPUTE;
use crate::star::values::{WeightValue, precision};
use crate::{Precision, Weight};

/// The evaluation stage currently executing on this thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// Outside any package lifecycle stage (e.g., standalone Rust test helpers).
    None,
    /// Evaluating `layout(id, deploy)` / `declare(...)`.
    Declare,
    /// Evaluating `forward(m, inputs)`.
    Forward,
    /// Evaluating `formats(m)` / `LENSES`.
    Formats,
}

thread_local! {
    pub(crate) static STAGE: Cell<Stage> = const { Cell::new(Stage::None) };
}

/// RAII guard restoring the previous [`Stage`] on drop.
pub(crate) struct StageGuard(Stage);

impl StageGuard {
    pub(crate) fn enter(stage: Stage) -> Self {
        let prev = STAGE.with(|s| s.replace(stage));
        Self(prev)
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        STAGE.with(|s| s.set(self.0));
    }
}

/// Enforces that `ops.*` and module forward invocations run only inside
/// `forward(m, inputs)`.
pub(crate) fn require_forward(what: &str) -> anyhow::Result<()> {
    match STAGE.with(Cell::get) {
        Stage::Forward | Stage::None => Ok(()),
        Stage::Declare => {
            anyhow::bail!("`{what}` is legal only inside `forward`, not `layout`/`declare`")
        }
        Stage::Formats => {
            anyhow::bail!("`{what}` is legal only inside `forward`, not `formats`/`LENSES`")
        }
    }
}

/// Enforces that layout constructors (`weight`, `linear`, `embed`, `expert_bank`,
/// `state`) are not called during `forward`, `formats`, or top-level load.
pub(crate) fn require_declare(what: &str) -> anyhow::Result<()> {
    match STAGE.with(Cell::get) {
        Stage::Declare | Stage::None => Ok(()),
        Stage::Forward => {
            anyhow::bail!("`{what}` is legal only inside `layout`/`declare`, not `forward`")
        }
        Stage::Formats => anyhow::bail!(
            "`{what}` is legal only inside `layout`/`declare`, not `formats`/`LENSES`"
        ),
    }
}

static NEXT_LEAF_ID: AtomicU64 = AtomicU64::new(1);

fn next_leaf_id() -> u64 {
    NEXT_LEAF_ID.fetch_add(1, Ordering::Relaxed)
}

/// The kind of leaf a [`DeferredLeaf`] materializes into once its path is known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LeafKind {
    Linear {
        in_dim: u64,
        out_dim: u64,
    },
    Embed {
        vocab: u64,
        hidden: u64,
    },
    ExpertBank {
        experts: u64,
        out_dim: u64,
        in_dim: u64,
    },
}

impl LeafKind {
    pub(crate) fn shape(&self) -> Vec<u64> {
        match *self {
            Self::Linear { in_dim, out_dim } => vec![out_dim, in_dim],
            Self::Embed { vocab, hidden } => vec![vocab, hidden],
            Self::ExpertBank {
                experts,
                out_dim,
                in_dim,
            } => vec![experts, out_dim, in_dim],
        }
    }
}

/// A path-bound leaf descriptor returned by `linear(...)`, `embed(...)`, or
/// `expert_bank(...)` before its enclosing `struct` assigns its canonical path.
///
/// Materialized during `paths::named`'s pre-order walk. Calling `.as_linear()`
/// preserves `leaf_id` so canonical multi-path aliasing shares the underlying
/// weight (`ParamId`) with zero duplicate storage.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) struct DeferredLeaf {
    pub(crate) leaf_id: u64,
    #[allocative(skip)]
    pub(crate) kind: LeafKind,
    #[allocative(skip)]
    pub(crate) dtype: Option<Precision>,
    /// Optional bias vector `[out_dim]` for `linear(..., bias = True | dtype)`.
    /// `None` = no bias; `Some(None)` = compute dtype; `Some(Some(p))` = explicit dtype.
    #[allocative(skip)]
    pub(crate) bias: Option<Option<Precision>>,
    pub(crate) values: Option<Vec<f32>>,
    pub(crate) as_linear: bool,
    #[allocative(skip)]
    pub(crate) turn: Option<Box<crate::Turn>>,
}

starlark_simple_value!(DeferredLeaf);

impl fmt::Display for DeferredLeaf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "deferred_leaf(#{}, {:?})", self.leaf_id, self.kind)
    }
}

#[starlark_value(type = "deferred_leaf")]
impl<'v> StarlarkValue<'v> for DeferredLeaf {
    fn get_methods() -> Option<&'static Methods> {
        Some(DEFERRED_LEAF_METHODS_STATICS.methods())
    }
}

#[starlark_module]
fn deferred_leaf_methods(builder: &mut MethodsBuilder) {
    /// Input width (`in_dim`) of a deferred `linear(in_dim, out_dim, ...)` leaf.
    #[starlark(attribute)]
    fn in_dim(this: &DeferredLeaf) -> anyhow::Result<u64> {
        match &this.kind {
            LeafKind::Linear { in_dim, .. } => Ok(*in_dim),
            other => anyhow::bail!("`in_dim` is only defined on `linear` leaves, not {other:?}"),
        }
    }

    /// Output width (`out_dim`) of a deferred `linear(in_dim, out_dim, ...)` leaf.
    #[starlark(attribute)]
    fn out_dim(this: &DeferredLeaf) -> anyhow::Result<u64> {
        match &this.kind {
            LeafKind::Linear { out_dim, .. } => Ok(*out_dim),
            other => anyhow::bail!("`out_dim` is only defined on `linear` leaves, not {other:?}"),
        }
    }

    /// Reuse this leaf's underlying weight as a linear projection (`matmul`),
    /// sharing its canonical path and storage (`AliasOf`).
    fn as_linear(this: &DeferredLeaf) -> anyhow::Result<DeferredLeaf> {
        let mut aliased = this.clone();
        aliased.as_linear = true;
        Ok(aliased)
    }

    /// The weight is stored against inputs turned by `H·S`, the blockwise
    /// Hadamard of `block` over the layout's `[1, width]` sign diagonal `signs`.
    fn turned<'v>(
        this: &DeferredLeaf,
        #[starlark(require = pos)] signs: Value<'v>,
        #[starlark(require = named)] block: u32,
    ) -> anyhow::Result<DeferredLeaf> {
        let mut out = this.clone();
        out.turn = Some(Box::new(crate::Turn {
            signs: crate::star::values::weight(signs)?,
            block,
            origin: crate::star::paths::origin(signs),
            after: false,
        }));
        Ok(out)
    }
}

impl DeferredLeaf {
    /// Materialize this descriptor into a [`Weight`] at its resolved canonical
    /// `name`: stored as its deployment holds it, computed at the dtype it
    /// states. A weight stored plain is computed plain, whatever quantization
    /// it states.
    pub(crate) fn materialize(&self, name: String) -> anyhow::Result<Weight> {
        let compute = |dtype| crate::compute_dtype(dtype) == Some(dtype);
        let stored = crate::star::layout::PRECISIONS
            .with(|p| p.borrow().get(&name).map(|p| p.dtype))
            .filter(|&dtype| !compute(dtype) || self.dtype.is_none_or(|at| at.act.is_some()));
        // A deployment may store some of the products a `dtype` is stated for
        // in its codes and others in others: those compute plain.
        let multiplied = |at: crate::Dtype| {
            crate::star::layout::PRECISIONS.with(|p| p.borrow().values().any(|p| p.dtype == at))
        };
        let stated = match (stored, self.dtype) {
            (Some(dtype), Some(at))
                if at.act.is_some() && at.dtype != dtype && multiplied(at.dtype) =>
            {
                Precision::of(dtype)
            }
            (Some(dtype), Some(at)) if at.act.is_some() && !compute(dtype) => {
                if at.dtype != dtype {
                    anyhow::bail!(
                        "`{name}` is stored {}, and its `dtype` is {}, which multiplies {} codes",
                        crate::star::values::word(dtype),
                        crate::star::values::precision_word(at),
                        crate::star::values::word(at.dtype),
                    );
                }
                at
            }
            (Some(dtype), _) => Precision::of(dtype),
            (None, Some(at)) if at.act.is_none() => at,
            (None, _) => Precision::of(COMPUTE.with(Cell::get).ok_or_else(|| {
                anyhow::anyhow!("`{name}` states no dtype and its deployment computes in none")
            })?),
        };
        let shape = self.kind.shape();
        if let Some(values) = &self.values {
            let held: u64 = shape.iter().product();
            if values.len() as u64 != held {
                anyhow::bail!(
                    "`{name}` of shape {shape:?} holds {held} values, and states {}",
                    values.len()
                );
            }
        }
        Ok(Weight {
            shard: crate::Split::Inferred,
            values: self.values.clone(),
            turn: self.turn.clone(),
            ..Weight::at(name, shape, stated)
        })
    }

    /// Materialize the optional bias [`Weight`] for a biased `linear(...)` leaf
    /// at `format!("{name}.bias")`.
    pub(crate) fn materialize_bias(&self, name: &str) -> anyhow::Result<Option<Weight>> {
        let Some(bias_dt) = self.bias else {
            return Ok(None);
        };
        let LeafKind::Linear { out_dim, .. } = self.kind else {
            anyhow::bail!("`{name}`: only `linear` supports `bias`");
        };
        let stated = match bias_dt {
            Some(p) => p,
            None => Precision::of(COMPUTE.with(Cell::get).ok_or_else(|| {
                anyhow::anyhow!("`{name}.bias` states no dtype and its deployment computes in none")
            })?),
        };
        Ok(Some(Weight {
            shard: crate::Split::Inferred,
            ..Weight::at(format!("{name}.bias"), vec![out_dim], stated)
        }))
    }

    /// The forward callable attached to the materialized [`Module`].
    pub(crate) fn forward_fn<'v>(&self, heap: Heap<'v>) -> Value<'v> {
        if self.bias.is_some() {
            heap.alloc(BuiltinForward::BiasedLinear)
        } else if self.as_linear || matches!(self.kind, LeafKind::Linear { .. }) {
            heap.alloc(BuiltinForward::Linear)
        } else if matches!(self.kind, LeafKind::Embed { .. }) {
            heap.alloc(BuiltinForward::Embed)
        } else {
            heap.alloc(BuiltinForward::WeightPassthrough)
        }
    }
}

/// Built-in forward dispatchers for materialized `linear(...)` and `embed(...)` modules.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub(crate) enum BuiltinForward {
    Linear,
    BiasedLinear,
    Embed,
    WeightPassthrough,
}

starlark_simple_value!(BuiltinForward);

/// The `linear` `base` at `path`, `biased` or not, corrected by its lane's
/// adapter where it carries one: the banks of `rank` that `method` keeps
/// beside it, its own weights named as they were.
pub(crate) fn adapted<'v>(
    heap: Heap<'v>,
    base: Value<'v>,
    kind: &LeafKind,
    biased: bool,
    path: &str,
    (method, rank): (crate::star::Method, u32),
) -> anyhow::Result<Value<'v>> {
    let &LeafKind::Linear { in_dim, out_dim } = kind else {
        // An expert bank is corrected where it is selected of.
        anyhow::ensure!(
            matches!(kind, LeafKind::ExpertBank { .. }),
            "`{path}` is no `linear` and no `expert_bank`: an adapter corrects none other"
        );
        return Ok(base);
    };
    anyhow::ensure!(
        !(biased && method.unbiased()),
        "`{}` corrects a `linear` without a bias, and `{path}` has one",
        method.name()
    );
    let banks = method.laid(path, [out_dim, in_dim], None, rank)?;
    Ok(heap.alloc(Module {
        state: heap.alloc(starlark::values::structs::AllocStruct([("base", base)])),
        forward: heap.alloc(crate::star::method::Corrected { method, banks }),
        spec: Value::new_none(),
        primary: heap.alloc("base"),
    }))
}

impl fmt::Display for BuiltinForward {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Linear => write!(f, "<linear forward>"),
            Self::BiasedLinear => write!(f, "<biased linear forward>"),
            Self::Embed => write!(f, "<embed forward>"),
            Self::WeightPassthrough => write!(f, "<expert_bank>"),
        }
    }
}

#[starlark_value(type = "builtin_forward")]
impl<'v> StarlarkValue<'v> for BuiltinForward {
    fn invoke(
        &self,
        _me: Value<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Value<'v>> {
        let heap = eval.heap();
        let pos: Vec<Value<'v>> = args.positions(heap)?.collect();
        match self {
            Self::Linear => {
                require_forward("linear").map_err(starlark::Error::new_other)?;
                if pos.len() != 2 {
                    return Err(starlark::Error::new_other(anyhow::anyhow!(
                        "linear module expects 1 argument (x), got {}",
                        pos.len().saturating_sub(1)
                    )));
                }
                let w = crate::star::values::weight(pos[0]).map_err(starlark::Error::new_other)?;
                let x = pos[1].downcast_ref::<ValueHandle>().ok_or_else(|| {
                    starlark::Error::new_other(anyhow::anyhow!(
                        "linear module expects a tensor Value, not {}",
                        pos[1].get_type()
                    ))
                })?;
                let out = crate::star::forward::dsl("linear", || {
                    let xv = crate::star::forward::held(*x);
                    let y = crate::ops::linear::matmul(&xv, &w);
                    crate::star::forward::hold(y)
                })
                .map_err(starlark::Error::new_other)?;
                Ok(heap.alloc(out))
            }
            Self::BiasedLinear => {
                require_forward("linear").map_err(starlark::Error::new_other)?;
                if pos.len() != 2 {
                    return Err(starlark::Error::new_other(anyhow::anyhow!(
                        "linear module expects 1 argument (x), got {}",
                        pos.len().saturating_sub(1)
                    )));
                }
                let w_val = pos[0].get_attr("w", heap)?.ok_or_else(|| {
                    starlark::Error::new_other(anyhow::anyhow!("biased linear missing `w`"))
                })?;
                let b_val = pos[0].get_attr("bias", heap)?.ok_or_else(|| {
                    starlark::Error::new_other(anyhow::anyhow!("biased linear missing `bias`"))
                })?;
                let w = crate::star::values::weight(w_val).map_err(starlark::Error::new_other)?;
                let b = crate::star::values::weight(b_val).map_err(starlark::Error::new_other)?;
                let x = pos[1].downcast_ref::<ValueHandle>().ok_or_else(|| {
                    starlark::Error::new_other(anyhow::anyhow!(
                        "linear module expects a tensor Value, not {}",
                        pos[1].get_type()
                    ))
                })?;
                let out = crate::star::forward::dsl("linear", || {
                    let xv = crate::star::forward::held(*x);
                    let y = crate::ops::linear::matmul(&xv, &w);
                    let y = crate::ops::elemwise::add_bias(&b, &y);
                    crate::star::forward::hold(y)
                })
                .map_err(starlark::Error::new_other)?;
                Ok(heap.alloc(out))
            }
            Self::Embed => {
                require_forward("embed").map_err(starlark::Error::new_other)?;
                if pos.len() != 2 {
                    return Err(starlark::Error::new_other(anyhow::anyhow!(
                        "embed module expects 1 argument (ids), got {}",
                        pos.len().saturating_sub(1)
                    )));
                }
                let w = crate::star::values::weight(pos[0]).map_err(starlark::Error::new_other)?;
                let vocab = u32::try_from(w.shape[0]).map_err(|_| {
                    starlark::Error::new_other(anyhow::anyhow!("embed vocab overflows u32"))
                })?;
                let ids = pos[1].downcast_ref::<ValueHandle>().ok_or_else(|| {
                    starlark::Error::new_other(anyhow::anyhow!(
                        "embed module expects a tensor Value, not {}",
                        pos[1].get_type()
                    ))
                })?;
                let out = crate::star::forward::dsl("embed", || {
                    let iv = crate::star::forward::held(*ids);
                    let y = crate::ops::gather::embed(&iv, &w, vocab);
                    crate::star::forward::hold(y)
                })
                .map_err(starlark::Error::new_other)?;
                Ok(heap.alloc(out))
            }
            Self::WeightPassthrough => Err(starlark::Error::new_other(anyhow::anyhow!(
                "expert_bank is a weight bank; pass it to MoE ops rather than calling it directly"
            ))),
        }
    }
}

/// A composable Stage-0 module pairing declared state `state` (a `struct`,
/// `WeightValue`, `DeferredLeaf`, etc.) with a `forward(s, ...)` callable.
///
/// - Attribute access (`m.q`, `m.weight`, `m.shape`, …) delegates transparently
///   to `self.state`.
/// - Calling `m(*args, **kwargs)` invokes `forward(self.state, *args, **kwargs)`.
/// - `paths::named`, `paths::stated`, and `state::declared` traverse `self.state`
///   at the module's own path, preserving exact canonical weight/state names.
#[derive(Debug, Clone, ProvidesStaticType, Trace, NoSerialize, Allocative, Coerce)]
#[repr(C)]
pub(crate) struct ModuleGen<V> {
    pub(crate) state: V,
    pub(crate) forward: V,
    pub(crate) spec: V,
    pub(crate) primary: V,
}

impl<V: fmt::Display> fmt::Display for ModuleGen<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Its fields alone would be every weight under it, in each line of a
        // traceback that calls it.
        write!(f, "module")
    }
}

impl<'v> Freeze for ModuleGen<Value<'v>> {
    type Frozen = ModuleGen<starlark::values::FrozenValue>;
    fn freeze(self, freezer: &Freezer) -> FreezeResult<Self::Frozen> {
        Ok(ModuleGen {
            state: self.state.freeze(freezer)?,
            forward: self.forward.freeze(freezer)?,
            spec: self.spec.freeze(freezer)?,
            primary: self.primary.freeze(freezer)?,
        })
    }
}

starlark_complex_value!(pub(crate) Module);

impl<'v, V: ValueLike<'v>> ModuleGen<V> {
    fn linear_dims(&self) -> Option<(u64, u64)> {
        let bf = self.forward.to_value().downcast_ref::<BuiltinForward>()?;
        match bf {
            BuiltinForward::Linear => {
                let w = self.state.to_value().downcast_ref::<WeightValue>()?;
                if w.0.shape.len() == 2 {
                    Some((w.0.shape[1], w.0.shape[0]))
                } else {
                    None
                }
            }
            BuiltinForward::BiasedLinear => {
                let s = starlark::values::structs::StructRef::from_value(self.state.to_value())?;
                let (_, wv) = s.iter().find(|(k, _)| k.as_str() == "w")?;
                let w = wv.downcast_ref::<WeightValue>()?;
                if w.0.shape.len() == 2 {
                    Some((w.0.shape[1], w.0.shape[0]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn primary_value(&self) -> Option<Value<'v>> {
        let p = self.primary.to_value().unpack_str()?;
        let s = starlark::values::structs::StructRef::from_value(self.state.to_value())?;
        s.iter().find(|(k, _)| k.as_str() == p).map(|(_, v)| v)
    }
}

#[starlark_value(type = "module")]
impl<'v, V: ValueLike<'v>> StarlarkValue<'v> for ModuleGen<V>
where
    Self: ProvidesStaticType<'v>,
{
    fn get_methods() -> Option<&'static Methods> {
        Some(MODULE_METHODS_STATICS.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Value<'v>> {
        if attribute == "spec" && !self.spec.to_value().is_none() {
            return Some(self.spec.to_value());
        }
        if let Some((in_dim, out_dim)) = self.linear_dims() {
            if attribute == "in_dim" {
                return Some(heap.alloc(in_dim));
            }
            if attribute == "out_dim" {
                return Some(heap.alloc(out_dim));
            }
        }
        if let Some(v) = self
            .state
            .to_value()
            .get_attr(attribute, heap)
            .ok()
            .flatten()
        {
            return Some(v);
        }
        self.primary_value()
            .and_then(|pv| pv.get_attr(attribute, heap).ok().flatten())
    }

    fn has_attr(&self, attribute: &str, heap: Heap<'v>) -> bool {
        attribute == "as_linear"
            || (attribute == "spec" && !self.spec.to_value().is_none())
            || (matches!(attribute, "in_dim" | "out_dim") && self.linear_dims().is_some())
            || self.state.to_value().has_attr(attribute, heap)
            || self
                .primary_value()
                .is_some_and(|pv| pv.has_attr(attribute, heap))
    }

    fn dir_attr(&self) -> Vec<String> {
        let mut attrs = self.state.to_value().dir_attr();
        if self.linear_dims().is_some() {
            for extra in ["in_dim", "out_dim"] {
                if !attrs.iter().any(|a| a == extra) {
                    attrs.push(extra.to_string());
                }
            }
        }
        if let Some(pv) = self.primary_value() {
            for a in pv.dir_attr() {
                if !attrs.iter().any(|x| x == &a) {
                    attrs.push(a);
                }
            }
        }
        attrs
    }

    fn length(&self) -> starlark::Result<i32> {
        self.state.to_value().length()
    }

    fn invoke(
        &self,
        _me: Value<'v>,
        args: &Arguments<'v, '_>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> starlark::Result<Value<'v>> {
        let heap = eval.heap();
        let mut positional = Vec::new();
        positional.push(self.state.to_value());
        positional.extend(args.positions(heap)?);
        let names_map = args.names_map()?;
        let named: Vec<(&str, Value<'v>)> =
            names_map.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        eval.eval_function(self.forward.to_value(), &positional, &named)
    }
}

#[starlark_module]
fn module_methods(builder: &mut MethodsBuilder) {
    /// Reuse a weight-backed module (such as `embed(...)`) as a linear
    /// projection (`matmul`), sharing its canonical path and storage.
    fn as_linear<'v>(this: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        let m = Module::from_value(this).ok_or_else(|| anyhow::anyhow!("expected a module"))?;
        let state = m.state;
        if let Some(leaf) = state.downcast_ref::<DeferredLeaf>() {
            let mut aliased = leaf.clone();
            aliased.as_linear = true;
            return Ok(heap.alloc(aliased));
        }
        if state.downcast_ref::<WeightValue>().is_some() {
            return Ok(heap.alloc(Module {
                state,
                forward: heap.alloc(BuiltinForward::Linear),
                spec: Value::new_none(),
                primary: Value::new_none(),
            }));
        }
        anyhow::bail!(
            "`as_linear()` requires a weight-backed module, not {}",
            state.get_type()
        )
    }
}

fn parse_turn<'v>(turn: NoneOr<Value<'v>>) -> anyhow::Result<Option<Box<crate::Turn>>> {
    let Some(v) = turn.into_option().filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    let tup = starlark::values::tuple::TupleRef::from_value(v).ok_or_else(|| {
        anyhow::anyhow!(
            "`turn` must be a `(signs, block)` tuple, not {}",
            v.get_type()
        )
    })?;
    if !(2..=3).contains(&tup.len()) {
        anyhow::bail!(
            "`turn` must be `(signs, block)` or `(signs, block, \"after\")`, got {} items",
            tup.len()
        );
    }
    let signs = tup.content()[0];
    let block = tup.content()[1]
        .unpack_i32()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| anyhow::anyhow!("`turn` block size must be a positive integer"))?;
    let after = match tup.content().get(2).map(|v| v.unpack_str()) {
        None => false,
        Some(Some("after")) => true,
        Some(other) => anyhow::bail!(
            "`turn`'s third item is \"after\" (the signs after the Hadamard), not {other:?}"
        ),
    };
    Ok(Some(Box::new(crate::Turn {
        signs: crate::star::values::weight(signs)?,
        block,
        origin: crate::star::paths::origin(signs),
        after,
    })))
}

/// The precision a leaf states its op computes in: a float, or a
/// quantization of its activations (`dtype.e4m3tile128a8`). What it is stored
/// at is its deployment's to say.
fn computed(dtype: NoneOr<Value<'_>>) -> anyhow::Result<Option<Precision>> {
    let Some(dtype) = dtype.into_option().filter(|d| !d.is_none()) else {
        return Ok(None);
    };
    let at = precision(dtype)?;
    if at.act.is_none() && crate::compute_dtype(at.dtype) != Some(at.dtype) {
        anyhow::bail!(
            "`dtype` is the precision an op computes in (`dtype.bf16`, `dtype.f32`, or one \
             quantizing its activations, `dtype.e4m3tile128a8`); `dtype.{}` is one a weight is \
             stored at, which its checkpoint says",
            crate::star::values::word(at.dtype)
        );
    }
    Ok(Some(at))
}

fn parse_bias<'v>(bias: NoneOr<Value<'v>>) -> anyhow::Result<Option<Option<Precision>>> {
    let Some(v) = bias.into_option().filter(|v| !v.is_none()) else {
        return Ok(None);
    };
    if let Some(b) = v.unpack_bool() {
        return Ok(b.then_some(None));
    }
    Ok(Some(Some(precision(v)?)))
}

/// Starlark globals for `module`, `linear`, `embed`, and `expert_bank`.
#[starlark_module]
pub(crate) fn globals(builder: &mut GlobalsBuilder) {
    /// Pair declared state `s` with a `forward(s, ...)` function into a
    /// callable, path-transparent Stage-0 module.
    ///
    /// When `primary` names a field of `s` (a `struct`), `paths::named` walks
    /// that field at the module's own path while walking sibling fields at
    /// `"{path}.{field}"`, keeping checkpoint paths transparent across wrappers.
    fn module<'v>(
        #[starlark(require = pos)] state: Value<'v>,
        #[starlark(require = pos)] forward: Value<'v>,
        #[starlark(require = named, default = NoneOr::None)] primary: NoneOr<String>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let primary = match primary.into_option() {
            Some(p) => {
                let s =
                    starlark::values::structs::StructRef::from_value(state).ok_or_else(|| {
                        anyhow::anyhow!(
                            "`module(..., primary = {p:?})` requires a struct state, not {}",
                            state.get_type()
                        )
                    })?;
                if !s.iter().any(|(k, _)| k.as_str() == p) {
                    anyhow::bail!(
                        "`module(..., primary = {p:?})`: struct state has no field `{p}`"
                    );
                }
                heap.alloc(p)
            }
            None => Value::new_none(),
        };
        Ok(heap.alloc(Module {
            state,
            forward,
            spec: Value::new_none(),
            primary,
        }))
    }

    /// Declare a deferred linear projection `[out_dim, in_dim]`, materialized
    /// at its canonical path during `paths::named` and callable as `proj(x)`.
    /// When `bias = True` (or a `dtype`), materializes `s = struct(w, bias)`
    /// at `<path>.w` / `<path>.bias` and adds bias in forward.
    fn linear<'v>(
        #[starlark(require = pos)] in_dim: u64,
        #[starlark(require = pos)] out_dim: u64,
        #[starlark(default = NoneOr::None)] dtype: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] bias: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] turn: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] values: NoneOr<
            UnpackList<UnpackFloat>,
        >,
    ) -> anyhow::Result<DeferredLeaf> {
        require_declare("linear")?;
        let dtype = computed(dtype)?;
        let bias = parse_bias(bias)?;
        let turn = parse_turn(turn)?;
        let values = values
            .into_option()
            .map(|vs| vs.items.iter().map(|v| v.0 as f32).collect());
        Ok(DeferredLeaf {
            leaf_id: next_leaf_id(),
            kind: LeafKind::Linear { in_dim, out_dim },
            dtype,
            bias,
            values,
            as_linear: false,
            turn,
        })
    }

    /// Declare a deferred embedding table `[vocab, hidden]`, materialized at
    /// its canonical path during `paths::named` and callable as `embed(ids)`.
    /// Call `.as_linear()` to share the exact weight as a tied LM head.
    fn embed<'v>(
        #[starlark(require = pos)] vocab: u64,
        #[starlark(require = pos)] hidden: u64,
        #[starlark(default = NoneOr::None)] dtype: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] turn: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] values: NoneOr<
            UnpackList<UnpackFloat>,
        >,
    ) -> anyhow::Result<DeferredLeaf> {
        require_declare("embed")?;
        let dtype = computed(dtype)?;
        let turn = parse_turn(turn)?;
        let values = values
            .into_option()
            .map(|vs| vs.items.iter().map(|v| v.0 as f32).collect());
        Ok(DeferredLeaf {
            leaf_id: next_leaf_id(),
            kind: LeafKind::Embed { vocab, hidden },
            dtype,
            bias: None,
            values,
            as_linear: false,
            turn,
        })
    }

    /// Declare a deferred routed expert weight bank `[experts, out_dim, in_dim]`,
    /// materialized at its canonical path during `paths::named`.
    fn expert_bank<'v>(
        #[starlark(require = pos)] experts: u64,
        #[starlark(require = pos)] out_dim: u64,
        #[starlark(require = pos)] in_dim: u64,
        #[starlark(default = NoneOr::None)] dtype: NoneOr<Value<'v>>,
        #[starlark(require = named, default = NoneOr::None)] turn: NoneOr<Value<'v>>,
    ) -> anyhow::Result<DeferredLeaf> {
        require_declare("expert_bank")?;
        let dtype = computed(dtype)?;
        let turn = parse_turn(turn)?;
        Ok(DeferredLeaf {
            leaf_id: next_leaf_id(),
            kind: LeafKind::ExpertBank {
                experts,
                out_dim,
                in_dim,
            },
            dtype,
            bias: None,
            values: None,
            as_linear: false,
            turn,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::Platform;
    use crate::star::{Knobs, Program, Source};

    /// The program `m.poem` of `files` traced on one rank.
    fn traced(files: &[(&str, &str)]) -> anyhow::Result<crate::Trace> {
        let source = Source::files(files.iter().copied())?;
        Program::open(&source, "m.poem")?.trace("m", Platform::Cuda, &Knobs::default())
    }

    #[test]
    fn stage_purity_is_enforced() {
        let bad_fwd = r#"
def forward(s, inputs):
    _ = linear(8, 8, dtype.bf16)
    output("logits", s.e(inputs.tokens()))

def model():
    return program(struct(e = embed(8, 8, dtype.bf16)), forward)
"#;
        let err = format!("{:#}", traced(&[("m.poem", bad_fwd)]).unwrap_err());
        assert!(
            err.contains("legal only inside `layout`/`declare`"),
            "unexpected error: {err}"
        );

        let bad_decl = r#"
_ = ops.elemwise.fill(None, 1.0)
def model():
    return program(struct(), lambda s, inputs: None)
"#;
        let err = format!("{:#}", traced(&[("m.poem", bad_decl)]).unwrap_err());
        assert!(
            err.contains("legal only inside `forward`"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn a_linear_an_adapter_corrects_keeps_its_name_and_no_other_changes() {
        let src = r#"
def model():
    s = struct(
        embed = embed(32, 16),
        layers = [struct(q = linear(16, 16, bias = True), o = linear(16, 8)) for _ in range(2)],
        up = linear(8, 16),
        head = linear(16, 32),
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for l in s.layers:
            x = s.up(l.o(l.q(x)))
        output("logits", ops.linear.lm_head(x, s.head))

    return program(s, forward)
"#;
        let traced = |adapters: &[(&str, u32)]| {
            let source = Source::files([("m.poem", src)]).unwrap();
            let knobs = Knobs {
                adapters: (adapters.iter())
                    .map(|(path, rank)| ((*path).to_string(), *rank))
                    .collect(),
                ..Knobs::default()
            };
            Program::open(&source, "m.poem")
                .unwrap()
                .trace("m", Platform::Cuda, &knobs)
        };
        let source = Source::files([("m.poem", src)]).unwrap();
        let linears = Program::open(&source, "m.poem")
            .unwrap()
            .linears(Platform::Cuda, &Knobs::default())
            .unwrap();
        assert!(linears.contains("layers.0.q") && linears.contains("layers.1.o"));
        assert!(!linears.contains("embed"));
        let plain = traced(&[]).unwrap();
        assert!(plain.banks.is_empty());
        let both = traced(&[("layers.0.q", 4), ("layers.1.o", 2)]).unwrap();
        let names =
            |t: &crate::Trace| -> Vec<String> { t.params.iter().map(|p| p.name.clone()).collect() };
        assert_eq!(names(&plain), names(&both));
        let banks: Vec<(&str, &[u64])> = (both.banks.iter())
            .map(|b| (b.name.as_str(), b.shape.as_slice()))
            .collect();
        assert_eq!(
            banks,
            [
                ("layers.0.q.lora_a", &[4, 16][..]),
                ("layers.0.q.lora_b", &[16, 4]),
                ("layers.1.o.lora_a", &[2, 16]),
                ("layers.1.o.lora_b", &[8, 2]),
            ]
        );
        let head = traced(&[("head", 4)]).unwrap();
        let banks: Vec<&str> = head.banks.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(banks, ["head.lora_a", "head.lora_b"]);
        // An embedding, and a path of none, hold no site.
        for path in ["layers.2.q", "embed"] {
            let why = format!("{:#}", traced(&[(path, 4)]).unwrap_err());
            assert!(why.contains(&format!("`{path}`")), "{why}");
        }
    }
}
