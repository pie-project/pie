//! What a layout may use: weights, dtypes and the arithmetic their shapes
//! are written in.

use crate::{AdapterWeight, Dtype, Precision, Weight};
use std::cell::Cell;

use starlark::environment::GlobalsBuilder;
use starlark::values::float::UnpackFloat;
use starlark::values::list::ListRef;
use starlark::values::list::UnpackList;
use starlark::values::structs::AllocStruct;
use starlark::values::tuple::UnpackTuple;
use starlark::values::{Heap, Value};
use starlark_derive::starlark_module;

use crate::star::values::{
    AdapterWeightValue, DtypeValue, PrecisionValue, WeightValue, precision, precision_word, word,
};

thread_local! {
    /// The dtype the deployment whose layout runs computes in: its first
    /// stated dtype's (`compute`), a weight's where it states none.
    pub(crate) static COMPUTE: Cell<Option<Dtype>> = const { Cell::new(None) };
    /// The precision each leaf weight that states none is held at, by its
    /// name: a program's, as its deployment states it.
    pub(crate) static PRECISIONS: std::cell::RefCell<std::collections::BTreeMap<String, Precision>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// The precision each group of weights quantizes its activations to,
    /// by the group's name: a program's, as its deployment states it.
    pub(crate) static ACT: std::cell::RefCell<std::collections::BTreeMap<String, poem_ir::ActQuant>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// The quantization of the activations each group of weights reads, by
    /// the group's name, as the model computes over what its checkpoint
    /// stores (`program(..., acts = ...)`), where no `act` knob is given.
    pub(crate) static FACT_ACT: std::cell::RefCell<std::collections::BTreeMap<String, poem_ir::ActQuant>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// The weights whose activations' quantization is `FACT_ACT`'s, by
    /// name: a product reading one at its own dtype (a head) reads it so.
    pub(crate) static FACT_ACTED: std::cell::RefCell<std::collections::BTreeSet<String>> =
        const { std::cell::RefCell::new(std::collections::BTreeSet::new()) };
    /// The dtype a deployment imports its weights to, where it states one: a
    /// leaf weight stating no dtype, none named by `PRECISIONS`, its group's
    /// by `POLICY`, is held at it.
    pub(crate) static TARGET: Cell<Option<Dtype>> = const { Cell::new(None) };
    /// The precision each group of weights is held at under `TARGET`, as the
    /// model's `precisions(target)` states it.
    pub(crate) static POLICY: std::cell::RefCell<std::collections::BTreeMap<String, Precision>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// The factor the deployment stretches its model's rope by (YaRN), and
    /// whether a rope the model states took it (`stretched(native)`).
    pub(crate) static STRETCH: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static STRETCHED: Cell<bool> = const { Cell::new(false) };
}

/// Whether the weight `name`'s activations' quantization is the one its
/// model states of what it stores, not a knob's.
pub(crate) fn of_fact(name: &str) -> bool {
    FACT_ACTED.with(|a| a.borrow().contains(name))
}

#[starlark_module]
pub(crate) fn layout(builder: &mut GlobalsBuilder) {
    /// A weight of `shape`, stored as `dtype` (a dtype, or a precision whose
    /// products quantize their activations), or, stating none, in the
    /// deployment's compute dtype. It is named by where the layout puts it.
    /// A weight stating its `values` (row-major, as many as its shape holds)
    /// holds them whatever the checkpoint does.
    fn weight<'v>(
        #[starlark(require = pos)] shape: UnpackList<u64>,
        #[starlark(require = pos)] dtype: Option<Value<'v>>,
        #[starlark(require = named)] values: Option<UnpackList<UnpackFloat>>,
    ) -> anyhow::Result<WeightValue> {
        crate::star::module::require_declare("weight")?;
        let stated = match dtype.filter(|d| !d.is_none()) {
            Some(dtype) => precision(dtype)?,
            None => Precision::of(COMPUTE.with(Cell::get).ok_or_else(|| {
                anyhow::anyhow!("a weight states no dtype and its deployment computes in none")
            })?),
        };
        // A weight states no cut until the layout says otherwise; the
        // compiler infers it.
        let mut w = Weight {
            shard: crate::Split::Inferred,
            ..Weight::at(String::new(), shape.items, stated)
        };
        if let Some(values) = values {
            let held: u64 = w.shape.iter().product();
            if values.items.len() as u64 != held {
                anyhow::bail!(
                    "a weight of shape {:?} holds {held} values, and states {}",
                    w.shape,
                    values.items.len()
                );
            }
            w.values = Some(values.items.iter().map(|v| v.0 as f32).collect());
        }
        Ok(WeightValue::new(w))
    }

    /// Declare a single-request adapter weight bank (`Def::Bank`,
    /// `BankKind::Adapter`, reloadable) of logical shape
    /// `[dim]` (1D scale vector) or `[out_dim, in_dim]` (2D projection), stored
    /// in `dtype` (or the deployment's compute dtype when omitted).
    fn adapter_weight<'v>(
        #[starlark(require = pos)] shape: UnpackList<u64>,
        #[starlark(require = pos, default = starlark::values::none::NoneOr::None)]
        dtype: starlark::values::none::NoneOr<Value<'v>>,
    ) -> anyhow::Result<AdapterWeightValue> {
        crate::star::module::require_declare("adapter_weight")?;
        if shape.items.is_empty() || shape.items.len() > 2 {
            anyhow::bail!(
                "an adapter_weight has 1D `[dim]` or 2D `[out_dim, in_dim]` shape, got {:?}",
                shape.items
            );
        }
        if shape.items.contains(&0) {
            anyhow::bail!(
                "an adapter_weight shape cannot contain 0, got {:?}",
                shape.items
            );
        }
        let dtype = match dtype.into_option().filter(|d| !d.is_none()) {
            Some(dt) => {
                let p = precision(dt)?;
                if p.act.is_some() {
                    anyhow::bail!(
                        "an adapter_weight takes a compute dtype, not quantized precision `{}`",
                        precision_word(p)
                    );
                }
                p.dtype
            }
            None => COMPUTE.with(Cell::get).ok_or_else(|| {
                anyhow::anyhow!(
                    "an adapter_weight states no dtype and its deployment computes in none"
                )
            })?,
        };
        Ok(AdapterWeightValue(AdapterWeight {
            name: String::new(),
            shape: shape.items,
            dtype,
            shard: crate::Split::Inferred,
        }))
    }

    /// The deployment's stated dtypes named as the layout reads them: one
    /// dtype fills every role, else each role takes one in order. With
    /// `exact`, each role must be stated.
    fn roles<'v>(
        #[starlark(require = pos)] deploy: Value<'v>,
        #[starlark(args)] names: UnpackTuple<String>,
        #[starlark(require = named, default = false)] exact: bool,
        heap: Heap<'v>,
    ) -> anyhow::Result<Value<'v>> {
        let names = names.items;
        let weights = deploy
            .get_attr("weights", heap)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .ok_or_else(|| anyhow::anyhow!("a deployment states its weights' dtypes"))?;
        let weights: Vec<Value<'v>> = ListRef::from_value(weights)
            .ok_or_else(|| anyhow::anyhow!("a deployment's weights are a list"))?
            .iter()
            .collect();
        let said = || {
            weights
                .iter()
                .map(|w| w.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let fields: Vec<(String, Value<'v>)> = if weights.len() == names.len() {
            names.into_iter().zip(weights.iter().copied()).collect()
        } else if weights.len() == 1 && !exact {
            names.into_iter().map(|name| (name, weights[0])).collect()
        } else {
            anyhow::bail!(
                "this deployment stores its weights at [{}], and its layout reads {}a dtype for each of: {}",
                said(),
                if exact { "" } else { "one dtype, or " },
                names.join(", "),
            )
        };
        Ok(heap.alloc(AllocStruct(fields)))
    }

    /// The bits each element of a bank stored as `dtype` is coded in (`4`
    /// for `u4g64` or `nvfp4`, `16` for `bf16`), its scales not counted.
    fn bits<'v>(#[starlark(require = pos)] dtype: Value<'v>) -> anyhow::Result<i32> {
        Ok(precision(dtype)?.dtype.bits() as i32)
    }

    /// The dtype a bank stored as `dtype` computes in.
    fn compute<'v>(#[starlark(require = pos)] dtype: Value<'v>) -> anyhow::Result<DtypeValue> {
        let stated = precision(dtype)?;
        crate::compute_dtype(stated.dtype)
            .map(DtypeValue)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "`{}` is no representation a bank is stored in",
                    precision_word(stated)
                )
            })
    }
}

#[starlark_module]
pub(crate) fn numbers(builder: &mut GlobalsBuilder) {
    /// `x` rounded to the nearest f32.
    fn f32(#[starlark(require = pos)] x: UnpackFloat) -> anyhow::Result<f64> {
        Ok(f64::from(x.0 as f32))
    }

    /// `x` to the power `y`, both rounded to f32 and raised in f32.
    fn powf32(
        #[starlark(require = pos)] x: UnpackFloat,
        #[starlark(require = pos)] y: UnpackFloat,
    ) -> anyhow::Result<f64> {
        Ok(f64::from((x.0 as f32).powf(y.0 as f32)))
    }

    /// `numpy.random.default_rng(seed).integers(0, high, size)`, bit for bit
    /// (`high` past 2^32).
    fn numpy_integers(
        #[starlark(require = pos)] seed: i64,
        #[starlark(require = pos)] high: i64,
        #[starlark(require = pos)] size: u32,
    ) -> anyhow::Result<Vec<i64>> {
        let seed = u128::try_from(seed).map_err(|_| anyhow::anyhow!("a negative seed {seed}"))?;
        let high = u64::try_from(high).map_err(|_| anyhow::anyhow!("a negative bound {high}"))?;
        if high <= 1 << 32 {
            anyhow::bail!("a bound of {high} is drawn by NumPy's 32-bit sampler, not this one");
        }
        let draws = crate::numpy::Generator::seeded(seed).integers(high, size as usize);
        draws
            .into_iter()
            .map(|d| i64::try_from(d).map_err(|_| anyhow::anyhow!("a draw past i64")))
            .collect()
    }

    /// The least prime greater than `n`.
    fn prime_after(#[starlark(require = pos)] n: i64) -> anyhow::Result<i64> {
        let is_prime = |v: i64| {
            if v < 2 {
                return false;
            }
            if v % 2 == 0 {
                return v == 2;
            }
            let mut d = 3;
            while d * d <= v {
                if v % d == 0 {
                    return false;
                }
                d += 2;
            }
            true
        };
        let mut candidate = n + 1;
        while !is_prime(candidate) {
            candidate += 1;
        }
        Ok(candidate)
    }

    fn sqrt(#[starlark(require = pos)] x: UnpackFloat) -> anyhow::Result<f64> {
        Ok(x.0.sqrt())
    }

    fn exp(#[starlark(require = pos)] x: UnpackFloat) -> anyhow::Result<f64> {
        Ok(x.0.exp())
    }

    /// `x` rounded to an f32, its exponential as an f32 computes it.
    fn expf(#[starlark(require = pos)] x: UnpackFloat) -> anyhow::Result<f64> {
        Ok(f64::from((x.0 as f32).exp()))
    }
}

/// The `dtype` namespace: every dtype, by the name the catalog spells it.
pub(crate) fn dtypes(builder: &mut GlobalsBuilder) {
    builder.namespace("dtype", |ns| {
        for dtype in Dtype::ALL {
            ns.set(&word(dtype), DtypeValue(dtype));
        }
        for acted in Precision::ACTED {
            ns.set(&precision_word(acted), PrecisionValue(acted));
        }
    });
}
