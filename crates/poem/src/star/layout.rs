//! What a layout may use: weights, dtypes and the arithmetic their shapes
//! are written in.

use crate::{Dtype, Precision, Weight};
use std::cell::Cell;

pub(crate) use crate::record::COMPUTE;

use starlark::environment::GlobalsBuilder;
use starlark::values::float::UnpackFloat;
use starlark::values::list::ListRef;
use starlark::values::list::UnpackList;
use starlark::values::none::NoneOr;
use starlark::values::structs::AllocStruct;
use starlark::values::tuple::UnpackTuple;
use starlark::values::{Heap, Value};
use starlark_derive::starlark_module;

use crate::star::values::{
    DtypeValue, PrecisionValue, WeightValue, precision, precision_word, word,
};

thread_local! {
    /// What each leaf weight is stored at, by its name; one not named is
    /// stored plain.
    pub(crate) static PRECISIONS: std::cell::RefCell<std::collections::BTreeMap<String, Precision>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// The factor the deployment stretches its model's rope by (YaRN), and
    /// whether a rope the model states took it (`stretched(native)`).
    pub(crate) static STRETCH: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static STRETCHED: Cell<bool> = const { Cell::new(false) };
    /// The longest sequence the deployment serves, where it states one, and
    /// the context a rope of the model is turned as within, for that.
    pub(crate) static SERVED: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static WITHIN: Cell<Option<u32>> = const { Cell::new(None) };
    /// The `linear`s the deployment's adapters correct, each by its path, and
    /// the largest rank among them there.
    pub(crate) static ADAPTED: std::cell::RefCell<std::collections::BTreeMap<String, u32>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
    /// Whether an import decodes the weights its release stores in codes
    /// (`recoding()`).
    pub(crate) static RECODES: Cell<bool> = const { Cell::new(false) };
}

/// The dtype the program running computes in: what `what` stating none is of.
pub(crate) fn own_dtype(what: &str) -> anyhow::Result<Dtype> {
    COMPUTE.with(Cell::get).ok_or_else(|| {
        anyhow::anyhow!("{what} states no dtype and its deployment computes in none")
    })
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
            None => Precision::of(own_dtype("a weight")?),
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

    /// What an adapter holds beside a matrix, for each lane that carries one:
    /// `[out, in]`, a matrix `ops.linear.matmul` multiplies by, or `[out]`, a
    /// number a column (`y * s.scale`), at the dtype the deployment computes
    /// in. A correction method states them, in its `banks(in_dim, out_dim,
    /// rank)`.
    fn adapter_weight(
        #[starlark(require = pos)] shape: UnpackList<u64>,
    ) -> anyhow::Result<crate::star::values::AdapterWeightValue> {
        anyhow::ensure!(
            crate::star::method::STATING.get(),
            "an `adapter_weight` is stated by a correction method's `banks(in_dim, out_dim, \
             rank)`: a model holds none, and `[[adapters]]` says what is corrected"
        );
        anyhow::ensure!(
            matches!(shape.items.len(), 1 | 2) && !shape.items.contains(&0),
            "an adapter_weight is `[out, in]` or `[out]`, none of them 0, not {:?}",
            shape.items
        );
        Ok(crate::star::values::AdapterWeightValue(
            crate::AdapterWeight::sym("", shape.items, Dtype::Bf16),
        ))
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
    /// for `u4g64` or `nvfp4`, `16` for `bf16`), its scales not counted; a
    /// code of a fraction of a bit more counts it whole (`2` for `ptq1_0`).
    fn bits<'v>(#[starlark(require = pos)] dtype: Value<'v>) -> anyhow::Result<i32> {
        let dtype = precision(dtype)?.dtype;
        let (bits, elements) = (dtype.repr().code().rate())
            .ok_or_else(|| anyhow::anyhow!("`{dtype}` codes its elements by a table"))?;
        Ok(bits.div_ceil(elements) as i32)
    }

    /// The dtype a bank stored as `dtype` computes in; `None` of `None`, the
    /// target of an import that keeps what its release stores.
    fn compute<'v>(
        #[starlark(require = pos)] dtype: Value<'v>,
    ) -> anyhow::Result<NoneOr<DtypeValue>> {
        if dtype.is_none() {
            return Ok(NoneOr::None);
        }
        let stated = precision(dtype)?;
        crate::compute_dtype(stated.dtype)
            .map(|dtype| NoneOr::Other(DtypeValue(dtype)))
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
