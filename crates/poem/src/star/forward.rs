//! What a forward may use: the rows it reads, the facts it branches them on,
//! the DSL's ops over them and the outputs it reads out.
//!
//! The DSL's values hold the trace being recorded, which no Starlark heap
//! may: a forward handles them by place in the trail this thread records,
//! and the trail is emptied before the trace finishes.

use std::cell::RefCell;
use std::fmt;

use crate::record::FirstMatch;
use crate::{Input, Predicate, Refine as _, Value, ValueId, fact};
use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::{GlobalsBuilder, Methods, MethodsBuilder};
use starlark::eval::Evaluator;
use starlark::starlark_simple_value;
use starlark::values::ValueLike;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::{NoneOr, NoneType};
use starlark::values::{Heap, NoSerialize, StarlarkValue, UnpackValue, Value as Star, ValueError};
use starlark_derive::{starlark_module, starlark_value};

use crate::ops::elemwise as ew;
use crate::star::values::{DtypeValue, PredicateValue, WeightValue, predicate};

/// The DSL values a forward handles, by place.
#[derive(Default)]
pub(crate) struct Trail {
    pub(crate) values: Vec<Value>,
    pub(crate) inputs: Vec<Input>,
}

thread_local! {
    pub(crate) static TRAIL: RefCell<Trail> = RefCell::default();
}

fn with<R>(f: impl FnOnce(&mut Trail) -> R) -> R {
    TRAIL.with(|trail| f(&mut trail.borrow_mut()))
}

/// Runs `op`, a call into the DSL, turning the panic a misuse of it raises
/// into an error the script's caller is told of.
pub(crate) fn dsl<R>(what: &str, op: impl FnOnce() -> R) -> anyhow::Result<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(op))
        .map_err(|panic| anyhow::anyhow!("{what}: {}", panic_message(&*panic)))
}

/// What a panic said.
pub(crate) fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "a panic with no message".to_string())
}

/// A DSL value a forward holds.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ValueHandle(pub(crate) u32);

starlark_simple_value!(ValueHandle);

impl fmt::Display for ValueHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "value#{}", self.0)
    }
}

pub(crate) fn hold(value: Value) -> ValueHandle {
    with(|t| {
        t.values.push(value);
        ValueHandle((t.values.len() - 1) as u32)
    })
}

pub(crate) fn held(handle: ValueHandle) -> Value {
    with(|t| t.values[handle.0 as usize].clone())
}

pub(crate) fn active_recorder() -> anyhow::Result<crate::Recorder> {
    with(|t| {
        t.inputs
            .first()
            .map(|i| i.recorder().clone())
            .or_else(|| t.values.first().map(|v| v.rec().clone()))
    })
    .ok_or_else(|| anyhow::anyhow!("weight value operations require an active forward trace"))
}

pub(crate) fn lift_weight(w: &crate::Weight) -> anyhow::Result<Value> {
    let rec = active_recorder()?;
    dsl("weight", || rec.weight_value(w))
}

pub(crate) fn weight_cast(w: &crate::Weight, to: crate::Dtype) -> anyhow::Result<ValueHandle> {
    let wv = lift_weight(w)?;
    dsl("cast", || ew::cast(&wv, to)).map(hold)
}

pub(crate) fn weight_neg<'v>(w: &crate::Weight, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
    lift_weight(w)
        .and_then(|wv| dsl("neg", move || ew::neg(&wv)))
        .map(|y| heap.alloc(hold(y)))
        .map_err(starlark::Error::new_other)
}

pub(crate) fn weight_bin_op<'v>(
    lhs: &crate::Weight,
    rhs: Star<'v>,
    op_name: &'static str,
    f: fn(&Value, &Value) -> Value,
    heap: Heap<'v>,
) -> Option<starlark::Result<Star<'v>>> {
    let rhs = unpack_operand(rhs)?;
    let lhs_w = lhs.clone();
    Some(
        (move || {
            let x = match &rhs {
                Operand::Val(y) => dsl(op_name, || y.rec().weight_value(&lhs_w))?,
                _ => lift_weight(&lhs_w)?,
            };
            dsl(op_name, move || match rhs {
                Operand::Val(y) => f(&x, &y),
                Operand::Weight(rw) => {
                    let y = x.rec().weight_value(&rw);
                    f(&x, &y)
                }
                Operand::Scalar(s) => {
                    let c = ew::fill(&x, s);
                    f(&x, &c)
                }
            })
        })()
        .map(|y| heap.alloc(hold(y)))
        .map_err(starlark::Error::new_other),
    )
}

pub(crate) fn weight_rbin_op<'v>(
    lhs: Star<'v>,
    rhs: &crate::Weight,
    op_name: &'static str,
    f: fn(&Value, &Value) -> Value,
    heap: Heap<'v>,
) -> Option<starlark::Result<Star<'v>>> {
    let s = unpack_scalar(lhs)?;
    let rhs_w = rhs.clone();
    Some(
        lift_weight(&rhs_w)
            .and_then(|x| {
                dsl(op_name, move || {
                    let c = ew::fill(&x, s);
                    f(&c, &x)
                })
            })
            .map(|y| heap.alloc(hold(y)))
            .map_err(starlark::Error::new_other),
    )
}

fn unpack_scalar(v: Star<'_>) -> Option<f32> {
    UnpackFloat::unpack_value_opt(v).map(|f| f.0 as f32)
}

enum Operand {
    Val(Value),
    Weight(crate::Weight),
    Scalar(f32),
}

fn unpack_operand(v: Star<'_>) -> Option<Operand> {
    if let Some(h) = v.downcast_ref::<ValueHandle>() {
        return Some(Operand::Val(held(*h)));
    }
    if let Some(w) = v.downcast_ref::<WeightValue>() {
        return Some(Operand::Weight(w.0.clone()));
    }
    unpack_scalar(v).map(Operand::Scalar)
}

fn operand_value(like: &Value, v: Star<'_>, op: &str) -> anyhow::Result<Value> {
    match unpack_operand(v) {
        Some(Operand::Val(y)) => Ok(y),
        Some(Operand::Weight(w)) => dsl(op, || like.rec().weight_value(&w)),
        Some(Operand::Scalar(s)) => dsl(op, || ew::fill(like, s)),
        None => anyhow::bail!(
            "{op}: expected a value, weight, or number, got {}",
            v.get_type()
        ),
    }
}

fn bin_op<'v>(
    lhs: &ValueHandle,
    rhs: Star<'v>,
    op_name: &'static str,
    f: fn(&Value, &Value) -> Value,
    heap: Heap<'v>,
) -> Option<starlark::Result<Star<'v>>> {
    let rhs = unpack_operand(rhs)?;
    let x = held(*lhs);
    Some(
        dsl(op_name, move || match rhs {
            Operand::Val(y) => f(&x, &y),
            Operand::Weight(w) => {
                let y = x.rec().weight_value(&w);
                f(&x, &y)
            }
            Operand::Scalar(s) => {
                let c = ew::fill(&x, s);
                f(&x, &c)
            }
        })
        .map(|y| heap.alloc(hold(y)))
        .map_err(starlark::Error::new_other),
    )
}

fn bin_method(
    this: &ValueHandle,
    other: Star<'_>,
    op_name: &'static str,
    f: fn(&Value, &Value) -> Value,
) -> anyhow::Result<ValueHandle> {
    let x = held(*this);
    let y = operand_value(&x, other, op_name)?;
    dsl(op_name, || f(&x, &y)).map(hold)
}

fn unary_method(
    this: &ValueHandle,
    op_name: &'static str,
    f: fn(&Value) -> Value,
) -> anyhow::Result<ValueHandle> {
    let x = held(*this);
    dsl(op_name, || f(&x)).map(hold)
}

#[starlark_value(type = "value")]
impl<'v> StarlarkValue<'v> for ValueHandle {
    fn get_methods() -> Option<&'static Methods> {
        Some(VALUE_METHODS_STATICS.methods())
    }

    fn plus(&self, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
        Ok(heap.alloc(*self))
    }

    fn minus(&self, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
        let x = held(*self);
        dsl("neg", move || ew::neg(&x))
            .map(|y| heap.alloc(hold(y)))
            .map_err(starlark::Error::new_other)
    }

    fn add(&self, rhs: Star<'v>, heap: Heap<'v>) -> Option<starlark::Result<Star<'v>>> {
        bin_op(self, rhs, "add", ew::add, heap)
    }

    fn radd(&self, lhs: Star<'v>, heap: Heap<'v>) -> Option<starlark::Result<Star<'v>>> {
        let s = unpack_scalar(lhs)?;
        let x = held(*self);
        Some(
            dsl("add", move || {
                let c = ew::fill(&x, s);
                ew::add(&c, &x)
            })
            .map(|y| heap.alloc(hold(y)))
            .map_err(starlark::Error::new_other),
        )
    }

    fn sub(&self, rhs: Star<'v>, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
        bin_op(self, rhs, "sub", ew::sub, heap)
            .unwrap_or_else(|| ValueError::unsupported_with(self, "-", rhs))
    }

    fn mul(&self, rhs: Star<'v>, heap: Heap<'v>) -> Option<starlark::Result<Star<'v>>> {
        if let Some(a) = rhs.downcast_ref::<crate::star::values::AdapterWeightValue>() {
            let x = held(*self);
            let bank = a.0.clone();
            return Some(
                dsl("mul", move || ew::adapter_scale(&x, &bank))
                    .map(|y| heap.alloc(hold(y)))
                    .map_err(starlark::Error::new_other),
            );
        }
        let rhs = unpack_operand(rhs)?;
        let x = held(*self);
        Some(
            dsl("mul", move || match rhs {
                Operand::Val(y) => ew::mul(&x, &y),
                Operand::Weight(w) => {
                    let y = x.rec().weight_value(&w);
                    ew::mul(&x, &y)
                }
                Operand::Scalar(s) if x.dtype() == crate::Dtype::F32 => {
                    let c = ew::fill(&x, s);
                    ew::mul(&x, &c)
                }
                Operand::Scalar(s) => x * s,
            })
            .map(|y| heap.alloc(hold(y)))
            .map_err(starlark::Error::new_other),
        )
    }

    fn rmul(&self, lhs: Star<'v>, heap: Heap<'v>) -> Option<starlark::Result<Star<'v>>> {
        let s = unpack_scalar(lhs)?;
        let x = held(*self);
        Some(
            dsl("mul", move || {
                if x.dtype() == crate::Dtype::F32 {
                    let c = ew::fill(&x, s);
                    ew::mul(&c, &x)
                } else {
                    x * s
                }
            })
            .map(|y| heap.alloc(hold(y)))
            .map_err(starlark::Error::new_other),
        )
    }

    fn div(&self, rhs: Star<'v>, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
        bin_op(self, rhs, "div", ew::div, heap)
            .unwrap_or_else(|| ValueError::unsupported_with(self, "/", rhs))
    }

    fn floor_div(&self, rhs: Star<'v>, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
        let Some(rhs_op) = unpack_operand(rhs) else {
            return ValueError::unsupported_with(self, "//", rhs);
        };
        let x = held(*self);
        dsl("floor_div", move || {
            let q = match rhs_op {
                Operand::Val(y) => ew::div(&x, &y),
                Operand::Weight(w) => {
                    let y = x.rec().weight_value(&w);
                    ew::div(&x, &y)
                }
                Operand::Scalar(s) => {
                    let c = ew::fill(&x, s);
                    ew::div(&x, &c)
                }
            };
            ew::floor(&q)
        })
        .map(|y| heap.alloc(hold(y)))
        .map_err(starlark::Error::new_other)
    }

    fn percent(&self, rhs: Star<'v>, heap: Heap<'v>) -> starlark::Result<Star<'v>> {
        bin_op(self, rhs, "mod", ew::mod_, heap)
            .unwrap_or_else(|| ValueError::unsupported_with(self, "%", rhs))
    }
}

#[starlark_module]
fn value_methods(builder: &mut MethodsBuilder) {
    /// This value over every row, the rows it was not computed on held as
    /// they were.
    fn everywhere(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        let x = held(*this);
        dsl("everywhere", || x.everywhere()).map(hold)
    }

    /// The width of this value's rows.
    #[starlark(attribute)]
    fn width(this: &ValueHandle) -> anyhow::Result<u64> {
        let x = held(*this);
        dsl("width", || x.width())
    }

    /// The element dtype of this value.
    #[starlark(attribute)]
    fn dtype(this: &ValueHandle) -> anyhow::Result<DtypeValue> {
        let x = held(*this);
        dsl("dtype", || DtypeValue(x.dtype()))
    }

    /// Whether any row of this value can satisfy `fact` (or its own guard when
    /// `fact` is `None`).
    fn possible(
        this: &ValueHandle,
        #[starlark(require = pos, default = NoneOr::None)] fact: NoneOr<Star<'_>>,
    ) -> anyhow::Result<bool> {
        let x = held(*this);
        let p = match fact {
            NoneOr::None => None,
            NoneOr::Other(v) => Some(predicate(v)?),
        };
        dsl("possible", || {
            use poem_ir::Guard;
            let guard = match p {
                Some(pred) => Guard::and(x.cond(), x.rec().guard_of(&pred)),
                None => x.cond(),
            };
            !guard.implies(&!Guard::Always)
        })
    }

    /// The rows of this value `fact` holds for.
    fn on(
        this: &ValueHandle,
        #[starlark(require = pos)] fact: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        let (x, p) = (held(*this), predicate(fact)?);
        dsl("on", || x.on(p)).map(hold)
    }

    /// This value's rows parted by `cases`: each arm the rows the first case
    /// to hold names, and the rest.
    fn partition<'v>(
        this: &ValueHandle,
        #[starlark(require = pos)] cases: UnpackList<Star<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Star<'v>> {
        let x = held(*this);
        let cases: Vec<Predicate> = cases
            .items
            .into_iter()
            .map(predicate)
            .collect::<anyhow::Result<_>>()?;
        let (arms, rest) = dsl("partition", || parted(&x, cases))?;
        let arms: Vec<Star<'v>> = arms.into_iter().map(|a| heap.alloc(hold(a))).collect();
        Ok(heap.alloc((heap.alloc(arms), hold(rest))))
    }

    /// Cast this value to `dtype`.
    fn cast(
        this: &ValueHandle,
        #[starlark(require = pos)] to: &DtypeValue,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*this);
        let dt = to.0;
        dsl("cast", || ew::cast(&x, dt)).map(hold)
    }

    /// In-row gather `y[r, c] = x[r, u32(at[r, c])]`.
    fn gather_cols(
        this: &ValueHandle,
        #[starlark(require = pos)] at: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, at, "gather_cols", ew::peer)
    }

    /// Elementwise ternary `this != 0 ? when_true : when_false`.
    fn select(
        this: &ValueHandle,
        #[starlark(require = pos)] when_true: Star<'_>,
        #[starlark(require = pos)] when_false: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        let cond = held(*this);
        let a = operand_value(&cond, when_true, "select")?;
        let b = operand_value(&cond, when_false, "select")?;
        dsl("select", || ew::select(&cond, &a, &b)).map(hold)
    }

    /// Elementwise `exp(x)`.
    fn exp(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "exp", ew::exp)
    }

    /// Elementwise natural log `ln(x)`.
    fn log(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "log", ew::log)
    }

    /// Elementwise reciprocal `1 / x`.
    fn recip(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "recip", ew::recip)
    }

    /// Elementwise `sin(x)`.
    fn sin(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "sin", ew::sin)
    }

    /// Elementwise `cos(x)`.
    fn cos(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "cos", ew::cos)
    }

    /// Elementwise `atan(x)`.
    fn atan(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "atan", ew::atan)
    }

    /// Elementwise `1 / sqrt(x)`.
    fn rsqrt(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "rsqrt", ew::rsqrt)
    }

    /// Elementwise `sqrt(x)` (pure-math `UnaryOp::Sqrt`).
    fn sqrt(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "sqrt", ew::unary_sqrt)
    }

    /// Elementwise `floor(x)`.
    fn floor(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "floor", ew::floor)
    }

    /// Elementwise `|x|`.
    fn abs(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "abs", ew::abs)
    }

    /// Elementwise `sign(x)`.
    fn sign(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "sign", ew::sign)
    }

    /// Elementwise `sigmoid(x)`.
    fn sigmoid(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "sigmoid", ew::sigmoid)
    }

    /// Elementwise `tanh(x)`.
    fn tanh(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "tanh", ew::tanh)
    }

    /// Elementwise `silu(x)` (pure-math `UnaryOp::Silu`).
    fn silu(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "silu", ew::unary_silu)
    }

    /// Elementwise `gelu(x)` (pure-math `UnaryOp::Gelu`).
    fn gelu(
        this: &ValueHandle,
        #[starlark(require = pos, default = true)] tanh: bool,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*this);
        dsl("gelu", || ew::unary_gelu(&x, tanh)).map(hold)
    }

    /// Elementwise `max(this, other)`.
    fn max(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "max", ew::max)
    }

    /// Elementwise `min(this, other)`.
    fn min(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "min", ew::min)
    }

    /// Elementwise `pow(this, other)`.
    fn pow(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "pow", ew::pow)
    }

    /// Elementwise `this < other` (as 0.0 / 1.0 f32).
    fn lt(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "lt", ew::lt)
    }

    /// Elementwise `this <= other` (as 0.0 / 1.0 f32).
    fn le(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "le", ew::le)
    }

    /// Elementwise `this > other` (as 0.0 / 1.0 f32).
    fn gt(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "gt", ew::gt)
    }

    /// Elementwise `this >= other` (as 0.0 / 1.0 f32).
    fn ge(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "ge", ew::ge)
    }

    /// Elementwise `this == other` (as 0.0 / 1.0 f32).
    fn eq(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "eq", ew::eq)
    }

    /// Elementwise `this != other` (as 0.0 / 1.0 f32).
    fn ne(
        this: &ValueHandle,
        #[starlark(require = pos)] other: Star<'_>,
    ) -> anyhow::Result<ValueHandle> {
        bin_method(this, other, "ne", ew::ne)
    }

    /// Row-wise sum reduction (`[rows, 1]` f32).
    fn sum_row(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "sum_row", ew::reduce_sum_row)
    }

    /// Row-wise max reduction (`[rows, 1]` f32).
    fn max_row(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "max_row", ew::reduce_max_row)
    }

    /// Row-wise min reduction (`[rows, 1]` f32).
    fn min_row(this: &ValueHandle) -> anyhow::Result<ValueHandle> {
        unary_method(this, "min_row", ew::reduce_min_row)
    }

    /// Per-head sum reduction over groups of `head_dim` elements (`[rows, W / head_dim]` f32).
    fn sum_head(
        this: &ValueHandle,
        #[starlark(require = pos)] head_dim: u32,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*this);
        dsl("sum_head", || ew::reduce_sum_head(&x, head_dim)).map(hold)
    }

    /// Per-head max reduction over groups of `head_dim` elements (`[rows, W / head_dim]` f32).
    fn max_head(
        this: &ValueHandle,
        #[starlark(require = pos)] head_dim: u32,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*this);
        dsl("max_head", || ew::reduce_max_head(&x, head_dim)).map(hold)
    }

    /// Strided sum reduction across groups separated by `stride` (`[rows, stride]` f32).
    fn sum_stride(
        this: &ValueHandle,
        #[starlark(require = pos)] stride: u32,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*this);
        dsl("sum_stride", || ew::reduce_sum_stride(&x, stride)).map(hold)
    }
}

fn parted(x: &Value, cases: Vec<Predicate>) -> (Vec<Value>, Value) {
    let rec = x.rec().clone();
    let mut chain = FirstMatch::default();
    let arms = cases
        .iter()
        .map(|case| x.refined(chain.case(rec.guard_of(case))))
        .collect();
    (arms, x.refined(chain.rest()))
}

/// The rows a forward reads.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct InputHandle(pub(crate) u32);

starlark_simple_value!(InputHandle);

impl fmt::Display for InputHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "inputs#{}", self.0)
    }
}

pub(crate) fn hold_input(input: Input) -> InputHandle {
    with(|t| {
        t.inputs.push(input);
        InputHandle((t.inputs.len() - 1) as u32)
    })
}

pub(crate) fn input_of(handle: InputHandle) -> Input {
    with(|t| t.inputs[handle.0 as usize].clone())
}

/// The rows the forward being traced was called on: every row.
pub(crate) fn root_input() -> anyhow::Result<Input> {
    with(|t| t.inputs.first().cloned())
        .ok_or_else(|| anyhow::anyhow!("a state is read while `forward` runs"))
}

#[starlark_value(type = "inputs")]
impl<'v> StarlarkValue<'v> for InputHandle {
    fn get_methods() -> Option<&'static Methods> {
        Some(INPUT_METHODS_STATICS.methods())
    }

    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Star<'v>> {
        crate::star::bind::input_method(*self, attribute, heap)
    }

    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        crate::star::bind::every_input().any(|op| op.name == attribute)
    }
}

/// A cache row a forward reads and writes.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct CacheHandle(#[allocative(skip)] pub(crate) ValueId);

starlark_simple_value!(CacheHandle);

impl fmt::Display for CacheHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cache#{}", self.0.0)
    }
}

#[starlark_value(type = "cache")]
impl<'v> StarlarkValue<'v> for CacheHandle {}

#[starlark_module]
fn input_methods(builder: &mut MethodsBuilder) {
    /// The rows `fact` holds for.
    fn on(
        this: &InputHandle,
        #[starlark(require = pos)] fact: Star<'_>,
    ) -> anyhow::Result<InputHandle> {
        let (i, p) = (input_of(*this), predicate(fact)?);
        dsl("on", || i.on(p)).map(hold_input)
    }

    /// The rows parted by `cases`, as a value's are.
    fn partition<'v>(
        this: &InputHandle,
        #[starlark(require = pos)] cases: UnpackList<Star<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Star<'v>> {
        let i = input_of(*this);
        let cases: Vec<Predicate> = cases
            .items
            .into_iter()
            .map(predicate)
            .collect::<anyhow::Result<_>>()?;
        let rec = i.recorder().clone();
        let mut chain = FirstMatch::default();
        let arms: Vec<Star<'v>> = cases
            .iter()
            .map(|case| heap.alloc(hold_input(i.refined(chain.case(rec.guard_of(case))))))
            .collect();
        let rest = hold_input(i.refined(chain.rest()));
        Ok(heap.alloc((heap.alloc(arms), rest)))
    }
}

/// A `(fact, arm)` pair, as a list or a tuple.
fn pair<'v>(v: Star<'v>) -> anyhow::Result<(Star<'v>, Star<'v>)> {
    let items: Vec<Star<'v>> = if let Some(list) = starlark::values::list::ListRef::from_value(v) {
        list.iter().collect()
    } else if let Some(tuple) = starlark::values::tuple::TupleRef::from_value(v) {
        tuple.iter().collect()
    } else {
        anyhow::bail!("a switch case is a (fact, arm) pair, not {}", v.get_type());
    };
    match items[..] {
        [fact, arm] => Ok((fact, arm)),
        _ => anyhow::bail!(
            "a switch case is a (fact, arm) pair, not {} items",
            items.len()
        ),
    }
}

/// A switch arm's result: a value, or a tuple of them.
fn arm_of(v: Star<'_>) -> anyhow::Result<Vec<Value>> {
    if let Some(h) = v.downcast_ref::<ValueHandle>() {
        return Ok(vec![held(*h)]);
    }
    let Some(tuple) = starlark::values::tuple::TupleRef::from_value(v) else {
        anyhow::bail!(
            "a switch arm computes a value or a tuple of them, not {}",
            v.get_type()
        );
    };
    tuple
        .iter()
        .map(|item| {
            item.downcast_ref::<ValueHandle>()
                .map(|h| held(*h))
                .ok_or_else(|| anyhow::anyhow!("a branch arm's tuple holds {}", item.get_type()))
        })
        .collect()
}

#[starlark_module]
pub(crate) fn forward(builder: &mut GlobalsBuilder) {
    /// Branches the rows of `x`: each `(fact, arm)` of `cases` computes
    /// `arm(rows)` over the rows it is the first to hold for, `otherwise` over
    /// the rows none holds for, and the arms' results (a value, or a tuple of
    /// them each) are joined over all of them.
    fn branch<'v>(
        #[starlark(require = pos)] x: Star<'v>,
        #[starlark(require = pos)] cases: UnpackList<Star<'v>>,
        #[starlark(require = named, default = NoneOr::None)] otherwise: NoneOr<Star<'v>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Star<'v>> {
        let x = <Value as crate::star::bind::Arg>::arg(Some(x))?;
        let rec = x.rec().clone();
        let mut chain = FirstMatch::default();
        let mut arms: Vec<Vec<Value>> = Vec::new();
        let call = |rows: Value, arm: Star<'v>, eval: &mut Evaluator<'v, '_, '_>| {
            let rows = eval.heap().alloc(hold(rows));
            let out = eval
                .eval_function(arm, &[rows], &[])
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            arm_of(out)
        };
        for case in cases.items {
            let (fact, arm) = pair(case)?;
            let rows = x.refined(chain.case(rec.guard_of(&predicate(fact)?)));
            arms.push(call(rows, arm, eval)?);
        }
        if let NoneOr::Other(arm) = otherwise {
            let rows = x.refined(chain.rest());
            arms.push(call(rows, arm, eval)?);
        }
        let width = arms.first().map_or(1, Vec::len);
        if arms.iter().any(|a| a.len() != width) {
            anyhow::bail!("a branch's arms compute the same number of values");
        }
        let joined: Vec<Value> = (0..width)
            .map(|i| {
                let column: Vec<Value> = arms.iter().map(|a| a[i].clone()).collect();
                dsl("branch", || <Value as crate::Arm>::join(column))
            })
            .collect::<anyhow::Result<_>>()?;
        let heap = eval.heap();
        Ok(match &joined[..] {
            [one] => heap.alloc(hold(one.clone())),
            many => heap.alloc(starlark::values::tuple::AllocTuple(
                many.iter().map(|v| hold(v.clone())).collect::<Vec<_>>(),
            )),
        })
    }

    /// Declares the model's switch `name` over `values`, the first its default.
    fn switch(
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] values: UnpackList<String>,
    ) -> anyhow::Result<NoneType> {
        let rec = with(|t| t.inputs.first().map(|i| i.recorder().clone()))
            .ok_or_else(|| anyhow::anyhow!("a switch is declared while `forward` runs"))?;
        let values: Vec<&str> = values.items.iter().map(String::as_str).collect();
        dsl("switch", || rec.declare_switch(name, &values))?;
        Ok(NoneType)
    }

    /// States how many tokens the model's draft head chains in one pass:
    /// what a guest may draft a round, whatever width `mtp.drafts` has.
    fn draft_depth(#[starlark(require = pos)] depth: u32) -> anyhow::Result<NoneType> {
        let rec = with(|t| t.inputs.first().map(|i| i.recorder().clone()))
            .ok_or_else(|| anyhow::anyhow!("a draft depth is stated while `forward` runs"))?;
        dsl("draft_depth", || rec.draft_depth(depth))?;
        Ok(NoneType)
    }

    /// Constant f32 scalar broadcast over `like`'s rows (`[rows, 1]`).
    fn fill_like(
        #[starlark(require = pos)] like: &ValueHandle,
        #[starlark(require = pos)] value: UnpackFloat,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*like);
        dsl("fill_like", || ew::fill(&x, value.0 as f32)).map(hold)
    }

    /// Column indices `0..width` as f32 over `like`'s rows (`[rows, width]`).
    fn iota_like(
        #[starlark(require = pos)] like: &ValueHandle,
        #[starlark(require = pos)] width: u32,
    ) -> anyhow::Result<ValueHandle> {
        let x = held(*like);
        dsl("iota_like", || ew::iota(&x, width)).map(hold)
    }

    /// States the block drafter whose proposals `logits` reads out: blocks of
    /// `rows`, masked with `mask_token`, proposing from row `proposals_from`
    /// on.
    fn block_drafter<'v>(
        #[starlark(require = pos)] logits: Star<'v>,
        #[starlark(require = named)] rows: u32,
        #[starlark(require = named)] mask_token: u32,
        #[starlark(require = named)] proposals_from: u32,
    ) -> anyhow::Result<NoneType> {
        let logits = <Value as crate::star::bind::Arg>::arg(Some(logits))?;
        dsl("block_drafter", || {
            logits.rec().block_drafter(crate::BlockDrafter {
                rows,
                mask_token,
                proposals_from,
            });
        })?;
        Ok(NoneType)
    }

    /// Reads `value` out to the guest as `name`; a voxel `value` laid out
    /// by clips of its own names their `grid`.
    fn output<'v>(
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] value: Star<'v>,
        #[starlark(require = named, default = NoneOr::None)] grid: NoneOr<Star<'v>>,
    ) -> anyhow::Result<NoneType> {
        let value = <Value as crate::star::bind::Arg>::arg(Some(value))?;
        let grid = match grid {
            NoneOr::Other(grid) => Some(<Value as crate::star::bind::Arg>::arg(Some(grid))?),
            NoneOr::None => None,
        };
        dsl("output", || crate::output(name, &value, grid.as_ref()))?;
        Ok(NoneType)
    }

    /// Joins arms computed over disjoint rows into one value over all of them.
    fn merge<'v>(
        #[starlark(require = pos)] arms: UnpackList<Star<'v>>,
    ) -> anyhow::Result<ValueHandle> {
        let arms: Vec<Value> = arms
            .items
            .into_iter()
            .map(|v| <Value as crate::star::bind::Arg>::arg(Some(v)))
            .collect::<anyhow::Result<_>>()?;
        dsl("merge", || Value::merge(arms)).map(hold)
    }

    /// Tag every IR node emitted while calling `body()` with a Stage-0
    /// provenance [`poem_ir::CoverHint`] for O(1) `.piepack` Cover anchoring
    /// and pinpoint miss diagnostics.
    fn cover_hint<'v>(
        #[starlark(require = pos)] role: &str,
        #[starlark(require = pos)] body: Star<'v>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Star<'v>> {
        crate::star::module::require_forward("cover_hint")?;
        let start = with(|t| {
            t.inputs
                .first()
                .map(|i| i.recorder().node_len())
                .or_else(|| t.values.first().map(|v| v.rec().node_len()))
                .unwrap_or(0)
        });
        let out = eval
            .eval_function(body, &[], &[])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        with(|t| {
            if let Some(rec) = t
                .inputs
                .first()
                .map(|i| i.recorder().clone())
                .or_else(|| t.values.first().map(|v| v.rec().clone()))
            {
                let end = rec.node_len();
                rec.push_cover_hint(role, start..end);
            }
        });
        Ok(out)
    }
}

/// The `ops` namespace: the DSL's ops a forward writes.
pub(crate) fn ops(builder: &mut GlobalsBuilder) {
    builder.namespace("ops", |ops| {
        for module in crate::star::ops::MODULES {
            ops.namespace(module, |ns| {
                for op in crate::star::bind::every_op().filter(|op| op.module == *module) {
                    ns.set(op.name, crate::star::bind::OpValue(op));
                }
            });
        }
        // Top-level conveniences (`ops.reshape`, `ops.slice`, `ops.transpose`, `ops.einsum`).
        for &(module, name) in &[
            ("gather", "reshape"),
            ("gather", "slice"),
            ("gather", "transpose"),
            ("linear", "einsum"),
        ] {
            if let Some(op) =
                crate::star::bind::every_op().find(|op| op.module == module && op.name == name)
            {
                ops.set(name, crate::star::bind::OpValue(op));
            }
        }
        extern_op_fn(ops);
    });
    builder.namespace("fact", |ns| {
        ns.set("adapter", PredicateValue(fact::has(fact::Adapter)));
        ns.set("mask", PredicateValue(fact::has(fact::Mask)));
        ns.set("media", PredicateValue(fact::has(fact::Media)));
        ns.set("drafts", PredicateValue(fact::drafts()));
        ns.set("scores", PredicateValue(fact::scores()));
        ns.set("single_token", PredicateValue(fact::single_token()));
        ns.set("encode", PredicateValue(fact::encode()));
        ns.set("fresh", PredicateValue(fact::fresh()));
        facts(ns);
    });
    builder.namespace("pattern", pattern_helpers);
    crate::star::bind::wholes(builder);
    builder.namespace("rotary", crate::star::bind::rotary);
    builder.namespace("routing", crate::star::bind::routing);
}

#[starlark_module]
fn facts(builder: &mut GlobalsBuilder) {
    /// The rows whose switch `name` is set to `value`.
    fn switch(
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] value: &str,
    ) -> anyhow::Result<PredicateValue> {
        Ok(PredicateValue(fact::switch_is(name, value)))
    }
}

#[starlark_module]
fn pattern_helpers(builder: &mut GlobalsBuilder) {
    /// Whether `x` is being traced inside an algebraic fusion pattern.
    fn is_pattern(#[starlark(require = pos)] x: &ValueHandle) -> anyhow::Result<bool> {
        let v = held(*x);
        dsl("pattern.is_pattern", || v.rec().is_pattern())
    }

    /// Wildcard f32 scalar for fusion pattern tracing over `like`'s rows.
    fn fill_any(#[starlark(require = pos)] like: &ValueHandle) -> anyhow::Result<ValueHandle> {
        let v = held(*like);
        if !v.rec().is_pattern() {
            anyhow::bail!("`pattern.fill_any` is only valid inside fusion patterns");
        }
        dsl("pattern.fill_any", || ew::fill_any(&v)).map(hold)
    }
}

#[starlark_module]
fn extern_op_fn(builder: &mut GlobalsBuilder) {
    /// Emits a Tier-2 [`poem_ir::Operation::Extern`] node.
    ///
    /// - `symbol`: namespaced symbol matched by drop-in `optim.star` (e.g. `"acme.custom_op"`).
    /// - `ins`: list of input values (`Value`, `Weight`, or `Cache`).
    /// - `outs`: list of output specs — each item is either a `Value` (copies its `Ty`) or
    ///   a `(width, dtype)` tuple using the first input's leading row dimension.
    /// - `attrs`: optional dict of named scalar attributes (`bool`, `int`, `float`, `str`).
    /// - `aliases`: optional list of `(out_idx, in_idx)` pairs permitting in-place aliasing.
    fn extern_op<'v>(
        #[starlark(require = pos)] symbol: &str,
        #[starlark(require = pos)] ins: UnpackList<Star<'v>>,
        #[starlark(require = pos)] outs: UnpackList<Star<'v>>,
        #[starlark(default = NoneOr::None)] attrs: NoneOr<
            starlark::values::dict::UnpackDictEntries<String, Star<'v>>,
        >,
        #[starlark(default = NoneOr::None)] aliases: NoneOr<UnpackList<(i32, i32)>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<Star<'v>> {
        use poem_ir::{BoundAttr, Dim, Ty};
        use starlark::values::float::StarlarkFloat;
        use starlark::values::tuple::TupleRef;

        let mut val_ins: Vec<Value> = Vec::new();
        let mut extra_ids: Vec<ValueId> = Vec::new();
        for item in ins.items {
            if let Some(h) = item.downcast_ref::<ValueHandle>() {
                val_ins.push(held(*h));
            } else if let Some(w) = item.downcast_ref::<crate::star::values::WeightValue>() {
                let first = val_ins.first().ok_or_else(|| {
                    anyhow::anyhow!("`ops.extern_op`: first input must be a tensor Value")
                })?;
                extra_ids.push(first.rec().weight(&w.0));
            } else if let Some(c) = item.downcast_ref::<CacheHandle>() {
                extra_ids.push(c.0);
            } else {
                anyhow::bail!(
                    "`ops.extern_op` input must be a Value, Weight, or Cache, not {}",
                    item.get_type()
                );
            }
        }
        let first = val_ins.first().ok_or_else(|| {
            anyhow::anyhow!("`ops.extern_op` requires at least one tensor Value input")
        })?;
        let lead_rows = first.rows();

        let mut out_tys: Vec<Ty> = Vec::with_capacity(outs.items.len());
        for spec in outs.items {
            if let Some(h) = spec.downcast_ref::<ValueHandle>() {
                out_tys.push(held(*h).ty().clone());
            } else if let Some(tup) = TupleRef::from_value(spec) {
                let items = tup.content();
                if items.len() != 2 {
                    anyhow::bail!("`ops.extern_op` output tuple must be `(width, dtype)`");
                }
                let width = items[0]
                    .unpack_i32()
                    .ok_or_else(|| anyhow::anyhow!("output width must be an int"))?;
                let width = u64::try_from(width)
                    .map_err(|_| anyhow::anyhow!("output width must be non-negative"))?;
                let dt = items[1]
                    .downcast_ref::<crate::star::values::DtypeValue>()
                    .map(|d| d.0)
                    .ok_or_else(|| anyhow::anyhow!("output dtype must be a Dtype"))?;
                out_tys.push(Ty::Tensor {
                    shape: vec![lead_rows, Dim::Const(width)],
                    dtype: dt,
                });
            } else {
                anyhow::bail!(
                    "`ops.extern_op` output spec must be a Value or `(width, dtype)`, not {}",
                    spec.get_type()
                );
            }
        }

        let bound_attrs: Vec<(String, BoundAttr)> = match attrs {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d
                .entries
                .into_iter()
                .map(|(k, v)| {
                    let attr = if let Some(b) = v.unpack_bool() {
                        BoundAttr::Bool(b)
                    } else if let Some(n) = v.unpack_i32() {
                        if n >= 0 {
                            BoundAttr::U32(n as u32)
                        } else {
                            BoundAttr::I32(n)
                        }
                    } else if let Some(f) = v.downcast_ref::<StarlarkFloat>() {
                        BoundAttr::F32(f.0 as f32)
                    } else if let Some(s) = v.unpack_str() {
                        BoundAttr::Str(s.to_owned())
                    } else if v.is_none() {
                        BoundAttr::None
                    } else {
                        anyhow::bail!(
                            "`ops.extern_op` attr `{k}` has unsupported type {}",
                            v.get_type()
                        );
                    };
                    Ok((k, attr))
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };

        let alias_pairs: Vec<(usize, usize)> = match aliases {
            NoneOr::None => Vec::new(),
            NoneOr::Other(list) => list
                .items
                .into_iter()
                .map(|(o, i)| {
                    Ok((
                        usize::try_from(o)
                            .map_err(|_| anyhow::anyhow!("negative alias out index"))?,
                        usize::try_from(i)
                            .map_err(|_| anyhow::anyhow!("negative alias in index"))?,
                    ))
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };

        let val_refs: Vec<&Value> = val_ins.iter().collect();
        let produced = dsl("extern.call", || {
            crate::ops::extern_op::call(
                symbol,
                &val_refs,
                &extra_ids,
                &out_tys,
                bound_attrs,
                &alias_pairs,
            )
        })?;
        if produced.len() == 1 {
            Ok(eval
                .heap()
                .alloc(hold(produced.into_iter().next().unwrap())))
        } else {
            let handles: Vec<Star<'v>> = produced
                .into_iter()
                .map(|v| eval.heap().alloc(hold(v)))
                .collect();
            Ok(eval
                .heap()
                .alloc(starlark::values::tuple::AllocTuple(handles)))
        }
    }
}
