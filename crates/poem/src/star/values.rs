//! The Rust values a model package handles: dtypes, weights, the facts a
//! forward branches on, and handles to the DSL's values, which live with the
//! trace being recorded rather than on the Starlark heap.

use std::fmt;

use crate::{AdapterWeight, Dtype, Precision, Predicate, Weight};
use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{Methods, MethodsBuilder};
use starlark::starlark_simple_value;
use starlark::values::ValueLike;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::structs::StructRef;
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value, ValueError};
use starlark_derive::{starlark_module, starlark_value};

/// A dtype, spelled as the catalog's names spell it (`bf16`, `u4g64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DtypeValue(#[allocative(skip)] pub Dtype);

starlark_simple_value!(DtypeValue);

impl fmt::Display for DtypeValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dtype.{}", word(self.0))
    }
}

#[starlark_value(type = "dtype")]
impl<'v> StarlarkValue<'v> for DtypeValue {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<DtypeValue>()
            .is_some_and(|other| other.0 == self.0))
    }

    /// Hashed, so a dict may key on dtypes.
    fn write_hash(
        &self,
        hasher: &mut starlark::collections::StarlarkHasher,
    ) -> starlark::Result<()> {
        std::hash::Hash::hash(&self.0, hasher);
        Ok(())
    }
}

/// The name a dtype is spelled by.
#[must_use]
pub fn word(dtype: Dtype) -> String {
    format!("{dtype:?}").to_lowercase()
}

/// The name a precision is spelled by: its dtype's, then what it quantizes
/// its activations to (`nvfp4a4`).
#[must_use]
pub fn precision_word(precision: Precision) -> String {
    word(precision.dtype) + &precision.suffix()
}

/// A stored dtype whose products quantize their activations
/// (`dtype.nvfp4a4`), which a deployment lists and a layout declares a
/// weight at as it does a dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PrecisionValue(#[allocative(skip)] pub Precision);

starlark_simple_value!(PrecisionValue);

impl fmt::Display for PrecisionValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dtype.{}", precision_word(self.0))
    }
}

#[starlark_value(type = "precision")]
impl<'v> StarlarkValue<'v> for PrecisionValue {
    fn equals(&self, other: Value<'v>) -> starlark::Result<bool> {
        Ok(other
            .downcast_ref::<PrecisionValue>()
            .is_some_and(|other| other.0 == self.0))
    }
}

/// The precision `value` states: a dtype (whose products read their
/// activations as they are) or a [`PrecisionValue`].
pub fn precision<'v>(value: Value<'v>) -> anyhow::Result<Precision> {
    if let Some(d) = value.downcast_ref::<DtypeValue>() {
        return Ok(Precision::of(d.0));
    }
    value
        .downcast_ref::<PrecisionValue>()
        .map(|p| p.0)
        .ok_or_else(|| anyhow::anyhow!("a dtype was wanted, not {}", value.get_type()))
}

/// `precision` on the heap: a dtype when it quantizes no activations.
pub fn alloc_precision<'v>(heap: Heap<'v>, precision: Precision) -> Value<'v> {
    match precision.act {
        None => heap.alloc(DtypeValue(precision.dtype)),
        Some(_) => heap.alloc(PrecisionValue(precision)),
    }
}

/// A weight a layout declares, and which declaration it is: a serial that
/// follows the value when a program's model is frozen, as its heap identity
/// does not (a turn names its signs by it).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct WeightValue(#[allocative(skip)] pub Weight, u64);

impl WeightValue {
    /// `w`, a declaration of its own.
    pub fn new(w: Weight) -> WeightValue {
        static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        WeightValue(w, SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }

    /// Which declaration this is.
    pub(crate) fn serial(&self) -> u64 {
        self.1
    }
}

starlark_simple_value!(WeightValue);

impl fmt::Display for WeightValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "weight({:?}, {:?}, {})",
            self.0.name,
            self.0.shape,
            word(self.0.dtype)
        )
    }
}

#[starlark_value(type = "weight")]
impl<'v> StarlarkValue<'v> for WeightValue {
    fn get_methods() -> Option<&'static Methods> {
        Some(WEIGHT_METHODS_STATICS.methods())
    }

    fn length(&self) -> starlark::Result<i32> {
        let n = self.0.shape.first().copied().unwrap_or(0);
        i32::try_from(n).map_err(|_| {
            starlark::Error::new_other(anyhow::anyhow!("weight dim {n} overflows i32"))
        })
    }

    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        crate::star::forward::weight_neg(&self.0, heap)
    }

    fn add(&self, rhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        crate::star::forward::weight_bin_op(&self.0, rhs, "add", crate::ops::elemwise::add, heap)
    }

    fn radd(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        crate::star::forward::weight_rbin_op(lhs, &self.0, "add", crate::ops::elemwise::add, heap)
    }

    fn sub(&self, rhs: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        crate::star::forward::weight_bin_op(&self.0, rhs, "sub", crate::ops::elemwise::sub, heap)
            .unwrap_or_else(|| ValueError::unsupported_with(self, "-", rhs))
    }

    fn mul(&self, rhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        crate::star::forward::weight_bin_op(&self.0, rhs, "mul", crate::ops::elemwise::mul, heap)
    }

    fn rmul(&self, lhs: Value<'v>, heap: Heap<'v>) -> Option<starlark::Result<Value<'v>>> {
        crate::star::forward::weight_rbin_op(lhs, &self.0, "mul", crate::ops::elemwise::mul, heap)
    }

    fn div(&self, rhs: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        crate::star::forward::weight_bin_op(&self.0, rhs, "div", crate::ops::elemwise::div, heap)
            .unwrap_or_else(|| ValueError::unsupported_with(self, "/", rhs))
    }
}

#[starlark_module]
fn weight_methods(builder: &mut MethodsBuilder) {
    /// The weight's rows are banks a rank holds a whole of, cut into
    /// `segments` along them; `heads` are the heads each segment holds.
    fn packed(
        this: &WeightValue,
        #[starlark(require = pos)] segments: UnpackList<u64>,
        #[starlark(require = named, default = NoneOr::None)] heads: NoneOr<UnpackList<u64>>,
    ) -> anyhow::Result<WeightValue> {
        crate::star::forward::dsl("packed", || {
            let w = this.0.clone().packed(segments.items);
            match heads.into_option() {
                Some(heads) => WeightValue::new(w.heads(heads.items)),
                None => WeightValue::new(w),
            }
        })
    }

    /// The weight is a bank of experts, each one's rows cut into
    /// `segments`, a rank holding a share of every expert.
    fn bank(this: &WeightValue, segments: UnpackList<u64>) -> anyhow::Result<WeightValue> {
        crate::star::forward::dsl("bank", || {
            WeightValue::new(this.0.clone().bank(segments.items))
        })
    }

    /// The weight is cut along its rows between ranks; `heads` are the
    /// heads its rows hold.
    fn columns(
        this: &WeightValue,
        #[starlark(require = named, default = NoneOr::None)] heads: NoneOr<u64>,
    ) -> anyhow::Result<WeightValue> {
        crate::star::forward::dsl("columns", || {
            let w = this.0.clone().columns();
            match heads.into_option() {
                Some(heads) => WeightValue::new(w.heads([heads])),
                None => WeightValue::new(w),
            }
        })
    }

    /// The weight's row beside one `n` times as wide, over and over
    /// (`a b a b`).
    fn tiled(
        this: &WeightValue,
        #[starlark(require = pos)] n: u32,
    ) -> anyhow::Result<crate::star::forward::ValueHandle> {
        let w = crate::star::forward::lift_weight(&this.0)?;
        crate::star::forward::dsl("tiled", || crate::ops::rows::tiled(&w, n))
            .map(crate::star::forward::hold)
    }

    /// The weight is cut along its last axis between ranks.
    fn rows(this: &WeightValue) -> anyhow::Result<WeightValue> {
        crate::star::forward::dsl("rows", || WeightValue::new(this.0.clone().rows()))
    }

    /// The weight is stored against inputs turned by `H·S`, the blockwise
    /// Hadamard of `block` over the layout's `[1, width]` sign diagonal
    /// `signs`: a product turns its input so first, a table's rows back.
    fn turned<'v>(
        this: &WeightValue,
        #[starlark(require = pos)] signs: Value<'v>,
        #[starlark(require = named)] block: u32,
    ) -> anyhow::Result<WeightValue> {
        let mut w = this.0.clone();
        w.turn = Some(Box::new(crate::Turn {
            signs: weight(signs)?,
            block,
            origin: crate::star::paths::origin(signs),
            after: false,
        }));
        Ok(WeightValue::new(w))
    }

    #[starlark(attribute)]
    fn name(this: &WeightValue) -> anyhow::Result<String> {
        Ok(this.0.name.clone())
    }

    /// The axis tensor-parallel ranks cut the weight along, or `None` if
    /// every rank holds it whole.
    #[starlark(attribute)]
    fn cut_axis(this: &WeightValue) -> anyhow::Result<NoneOr<u32>> {
        Ok(match crate::star::formats::resolved(this.0.clone()).shard {
            crate::Split::Cut { axis, .. } => NoneOr::Other(axis),
            crate::Split::Replicated | crate::Split::Inferred => NoneOr::None,
        })
    }

    #[starlark(attribute)]
    fn shape(this: &WeightValue) -> anyhow::Result<Vec<u64>> {
        Ok(this.0.shape.clone())
    }

    /// The dtype the weight is stored at.
    #[starlark(attribute)]
    fn dtype(this: &WeightValue) -> anyhow::Result<DtypeValue> {
        Ok(DtypeValue(this.0.dtype))
    }

    /// The weight's precision: its dtype and what its products quantize
    /// their activations to.
    #[starlark(attribute)]
    fn precision<'v>(this: &WeightValue, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        Ok(alloc_precision(
            heap,
            Precision {
                dtype: this.0.dtype,
                act: this.0.act,
            },
        ))
    }
    /// Cast this weight into a trace value of `dtype` during forward tracing.
    fn cast(
        this: &WeightValue,
        #[starlark(require = pos)] to: &DtypeValue,
    ) -> anyhow::Result<crate::star::forward::ValueHandle> {
        crate::star::forward::weight_cast(&this.0, to.0)
    }

    /// Reuse this weight as a callable linear projection (`matmul`) sharing
    /// the exact same underlying object and canonical path.
    fn as_linear<'v>(this: Value<'v>, heap: Heap<'v>) -> anyhow::Result<Value<'v>> {
        Ok(heap.alloc(crate::star::module::Module {
            state: this,
            forward: heap.alloc(crate::star::module::BuiltinForward::Linear),
            spec: Value::new_none(),
            primary: Value::new_none(),
        }))
    }
}

/// A per-request adapter weight bank declared via `adapter_weight(shape, dtype)`
/// (`Def::Bank`, `BankKind::Adapter`, reloadable).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct AdapterWeightValue(#[allocative(skip)] pub AdapterWeight);

starlark_simple_value!(AdapterWeightValue);

impl fmt::Display for AdapterWeightValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "adapter_weight({:?}, {:?}, {:?})",
            self.0.name, self.0.shape, self.0.dtype
        )
    }
}

#[starlark_value(type = "adapter_weight")]
impl<'v> StarlarkValue<'v> for AdapterWeightValue {
    fn get_methods() -> Option<&'static Methods> {
        Some(ADAPTER_WEIGHT_METHODS_STATICS.methods())
    }
}

#[starlark_module]
fn adapter_weight_methods(builder: &mut MethodsBuilder) {
    #[starlark(attribute)]
    fn name(this: &AdapterWeightValue) -> anyhow::Result<String> {
        Ok(this.0.name.clone())
    }
    #[starlark(attribute)]
    fn shape(this: &AdapterWeightValue) -> anyhow::Result<Vec<u64>> {
        Ok(this.0.shape.clone())
    }
    #[starlark(attribute)]
    fn dtype(this: &AdapterWeightValue) -> anyhow::Result<DtypeValue> {
        Ok(DtypeValue(this.0.dtype))
    }
}

/// The rows a forward branches onto.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PredicateValue(#[allocative(skip)] pub Predicate);

starlark_simple_value!(PredicateValue);

impl fmt::Display for PredicateValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "fact")]
impl<'v> StarlarkValue<'v> for PredicateValue {
    fn bit_and(&self, other: Value<'v>, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        let Some(other) = other.downcast_ref::<PredicateValue>() else {
            return Err(starlark::Error::new_other(anyhow::anyhow!(
                "a fact joins only another fact, not {}",
                other.get_type()
            )));
        };
        Ok(heap.alloc(PredicateValue(self.0.clone() & other.0.clone())))
    }

    fn bit_not(&self, heap: Heap<'v>) -> starlark::Result<Value<'v>> {
        Ok(heap.alloc(PredicateValue(!self.0.clone())))
    }
}

/// The value `value` is, if it is a [`PredicateValue`].
pub fn predicate<'v>(value: Value<'v>) -> anyhow::Result<Predicate> {
    value
        .downcast_ref::<PredicateValue>()
        .map(|p| p.0.clone())
        .ok_or_else(|| anyhow::anyhow!("a fact was wanted, not {}", value.get_type()))
}

/// The weight `value` is (either a plain [`WeightValue`] or a weight-backed
/// Stage-0 [`Module`], unwrapping `primary` wrappers transparently).
pub fn weight<'v>(value: Value<'v>) -> anyhow::Result<Weight> {
    if let Some(w) = value.downcast_ref::<WeightValue>() {
        return Ok(w.0.clone());
    }
    if let Some(m) = crate::star::module::Module::from_value(value) {
        if let Some(w) = m.state.downcast_ref::<WeightValue>() {
            return Ok(w.0.clone());
        }
        if let Some(p) = m.primary.unpack_str()
            && let Some(s) = StructRef::from_value(m.state)
            && let Some((_, inner)) = s.iter().find(|(k, _)| k.as_str() == p)
        {
            return weight(inner);
        }
    }
    anyhow::bail!("a weight was wanted, not {}", value.get_type())
}
