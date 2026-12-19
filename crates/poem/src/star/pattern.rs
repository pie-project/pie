//! Starlark Pattern-by-Tracing (`pattern_def`) and v6 `.poem` kernel manifests
//! (`kernel`, `variant`, `launch`, `plan`, `blas_gemm`, `optim`, `req`) for
//! `kernels/<backend>/<domain>/<domain>.poem`.
//!
//! Evaluated at compile time by `build.rs` (producing static Rust `PatternSpec`
//! and `KernelSpec` tables with zero runtime Starlark dependency on `wasm32`)
//! and at native model `load()` time to run `configure(call, dev)` and compute
//! concrete template symbols, launch geometry, shared memory, Metal function
//! constants, and `step_prepare` plans — zero `.star`, zero `DimExpr`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::rc::Rc;
use std::sync::LazyLock;

use allocative::Allocative;
use poem_ir::kernel::BlasGemmKind;
use poem_ir::{
    BindingAbi, BlasGemmPass, BoundAttr, BucketArm, ConcreteLaunchPlan, ConfigureVariant,
    ConstantValue, Dim, Dtype, GenericLaunchSpec, KernelImpl, KernelSpec, KernelStage, LaunchArg,
    LaunchPass, LayoutReq, MemsetZeroPass, MosaicSpec, PassOp, PatternAlt, PatternSpec,
    PoemConfigureSpec, RowSource, ScratchSpec, StepPrepareSpec, StructKind, TensorReq, WhenValue,
};
use starlark::any::ProvidesStaticType;
use starlark::environment::{
    FrozenModule, Globals, GlobalsBuilder, Methods, MethodsBuilder, Module,
};
use starlark::eval::{Evaluator, ReturnFileLoader};
use starlark::starlark_simple_value;
use starlark::syntax::{AstModule, Dialect};
use starlark::values::dict::UnpackDictEntries;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::{NoneOr, NoneType};
use starlark::values::{Heap, NoSerialize, StarlarkValue, Value as Star, ValueLike};
use starlark_derive::{starlark_module, starlark_value};

use crate::declare::Precision;
use crate::pattern::Pattern;
use crate::star::forward::{CacheHandle, TRAIL, ValueHandle, held, hold};
use crate::star::values::{DtypeValue, PrecisionValue, WeightValue};

#[derive(Default)]
struct ManifestCtx {
    path: String,
    source: String,
    base_dir: String,
    default_target: String,
}

thread_local! {
    static ACTIVE_PATTERN: RefCell<Option<Rc<Pattern>>> = const { RefCell::new(None) };
    static COLLECTED_PATTERNS: RefCell<Vec<PatternSpec>> = const { RefCell::new(Vec::new()) };
    static COLLECTED_SPECS: RefCell<Vec<KernelSpec>> = const { RefCell::new(Vec::new()) };
    static MANIFEST_CTX: RefCell<ManifestCtx> = RefCell::new(ManifestCtx::default());
    static SKIP_PATTERN_TRACE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct SkipPatternGuard(bool);

impl SkipPatternGuard {
    fn enter() -> Self {
        let prev = SKIP_PATTERN_TRACE.with(|c| c.replace(true));
        Self(prev)
    }
}

impl Drop for SkipPatternGuard {
    fn drop(&mut self) {
        SKIP_PATTERN_TRACE.with(|c| c.set(self.0));
    }
}

fn with_active<R>(f: impl FnOnce(&Pattern) -> R) -> anyhow::Result<R> {
    ACTIVE_PATTERN.with(|slot| {
        let borrow = slot.borrow();
        let p = borrow
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("pattern hole method called outside `pattern_def`"))?;
        Ok(f(p))
    })
}

/// Handle passed to each `def trace(p):` callback inside `pattern_def(...)`.
#[derive(Debug, Clone, Copy, ProvidesStaticType, NoSerialize, Allocative)]
pub struct PatternHandle;

starlark_simple_value!(PatternHandle);

impl fmt::Display for PatternHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("pattern")
    }
}

#[starlark_value(type = "pattern")]
impl<'v> StarlarkValue<'v> for PatternHandle {
    fn get_methods() -> Option<&'static Methods> {
        static RES: starlark::environment::MethodsStatic =
            starlark::environment::MethodsStatic::new("pattern", pattern_methods);
        Some(RES.methods())
    }
}

#[allow(unused_variables)]
#[starlark_module]
fn pattern_methods(builder: &mut MethodsBuilder) {
    fn rows(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(default = 64)] width: i32,
    ) -> anyhow::Result<ValueHandle> {
        let w = u64::try_from(width).map_err(|_| anyhow::anyhow!("width must be >= 0"))?;
        let v = with_active(|p| p.rows(name.to_owned(), w))?;
        Ok(hold(v))
    }

    fn tensor<'v>(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] shape: UnpackList<Star<'v>>,
        #[starlark(require = pos)] dt: Star<'v>,
    ) -> anyhow::Result<ValueHandle> {
        let dtype = unpack_dtype(dt)?;
        let mut dims = Vec::with_capacity(shape.items.len());
        for item in shape.items {
            if let Some(s) = item.unpack_str() {
                match s {
                    "tokens" => dims.push(Dim::Tokens),
                    "lanes" => dims.push(Dim::Lanes),
                    "tokens2" => dims.push(Dim::TokensTimes(2)),
                    other => anyhow::bail!("unknown pattern dim `{other}`"),
                }
            } else if let Some(n) = item.unpack_i32() {
                dims.push(Dim::Const(u64::try_from(n)?));
            } else {
                anyhow::bail!("pattern dim must be int or dim name");
            }
        }
        let v = with_active(|p| p.tensor(name.to_owned(), dims, dtype))?;
        Ok(hold(v))
    }

    fn indices(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<ValueHandle> {
        let v = with_active(|p| p.indices(name.to_owned()))?;
        Ok(hold(v))
    }

    fn attn_plan(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<ValueHandle> {
        let v = with_active(|p| p.struct_(name.to_owned(), StructKind::AttnPlan))?;
        Ok(hold(v))
    }

    fn mla_plan(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<ValueHandle> {
        let v = with_active(|p| p.struct_(name.to_owned(), StructKind::MlaPlan))?;
        Ok(hold(v))
    }

    fn adapter_weight(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(default = NoneOr::None)] shape: NoneOr<UnpackList<i32>>,
    ) -> anyhow::Result<crate::star::values::AdapterWeightValue> {
        let dims: Vec<u64> = match shape {
            NoneOr::None => vec![64, 64],
            NoneOr::Other(list) => list
                .items
                .into_iter()
                .map(|n| u64::try_from(n).map_err(|_| anyhow::anyhow!("negative dim")))
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        let w = with_active(|p| p.adapter_weight(name.to_owned(), dims))?;
        Ok(crate::star::values::AdapterWeightValue(w))
    }

    fn weight<'v>(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(default = NoneOr::None)] shape: NoneOr<UnpackList<i32>>,
        #[starlark(default = NoneOr::None)] precision: NoneOr<Star<'v>>,
    ) -> anyhow::Result<WeightValue> {
        let dims: Vec<u64> = match shape {
            NoneOr::None => vec![64],
            NoneOr::Other(list) => list
                .items
                .into_iter()
                .map(|n| u64::try_from(n).map_err(|_| anyhow::anyhow!("negative dim")))
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        let w = match precision {
            NoneOr::None => with_active(|p| p.weight(name.to_owned(), dims))?,
            NoneOr::Other(p_val) => {
                let prec = unpack_precision(p_val)?;
                with_active(|p| p.weight_at(name.to_owned(), dims, prec))?
            }
        };
        Ok(WeightValue(w))
    }

    fn cache(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<CacheHandle> {
        let id = with_active(|p| p.cache(name.to_owned()))?;
        Ok(CacheHandle(id))
    }

    fn state(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<CacheHandle> {
        let id = with_active(|p| p.cache(name.to_owned()))?;
        Ok(CacheHandle(id))
    }

    fn f32(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<f64> {
        let v = with_active(|p| p.f32(name.to_owned()))?;
        Ok(f64::from(v))
    }

    fn u32(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
    ) -> anyhow::Result<i32> {
        let v = with_active(|p| p.u32(name.to_owned()))?;
        Ok(v as i32)
    }

    fn any_f32(#[starlark(this)] _this: &PatternHandle) -> anyhow::Result<f64> {
        let v = with_active(Pattern::any_f32)?;
        Ok(f64::from(v))
    }

    fn any_u32(#[starlark(this)] _this: &PatternHandle) -> anyhow::Result<i32> {
        let v = with_active(Pattern::any_u32)?;
        Ok(v as i32)
    }

    fn free(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] field: &str,
    ) -> anyhow::Result<NoneType> {
        with_active(|p| p.free(field.to_owned()))?;
        Ok(NoneType)
    }

    fn name(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] v: &ValueHandle,
    ) -> anyhow::Result<ValueHandle> {
        let val = held(*v);
        with_active(|p| p.name(name.to_owned(), &val))?;
        Ok(*v)
    }

    fn export(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] v: &ValueHandle,
    ) -> anyhow::Result<ValueHandle> {
        let val = held(*v);
        with_active(|p| p.export(name.to_owned(), &val))?;
        Ok(*v)
    }

    fn const_bool(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] value: bool,
    ) -> anyhow::Result<NoneType> {
        with_active(|p| p.const_bool(name.to_owned(), value))?;
        Ok(NoneType)
    }

    fn const_u32(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] value: i32,
    ) -> anyhow::Result<NoneType> {
        let v = u32::try_from(value)?;
        with_active(|p| p.const_u32(name.to_owned(), v))?;
        Ok(NoneType)
    }

    fn const_f32(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] value: UnpackFloat,
    ) -> anyhow::Result<NoneType> {
        with_active(|p| p.const_f32(name.to_owned(), value.0 as f32))?;
        Ok(NoneType)
    }

    fn const_str(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] name: &str,
        #[starlark(require = pos)] value: &str,
    ) -> anyhow::Result<NoneType> {
        with_active(|p| p.const_str(name.to_owned(), value.to_owned()))?;
        Ok(NoneType)
    }

    fn require(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] slot: &str,
        #[starlark(require = pos)] req: &TensorReqValue,
    ) -> anyhow::Result<NoneType> {
        with_active(|p| p.require(slot.to_owned(), req.0.clone()))?;
        Ok(NoneType)
    }

    fn require_half(
        #[starlark(this)] _this: &PatternHandle,
        #[starlark(require = pos)] half_attr: &str,
        #[starlark(require = pos)] full_attr: &str,
    ) -> anyhow::Result<NoneType> {
        with_active(|p| p.require_half(half_attr.to_owned(), full_attr.to_owned()))?;
        Ok(NoneType)
    }
}

/// Declarative physical tensor requirement constructed by `req(...)` in `optim.star`.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct TensorReqValue(#[allocative(skip)] pub TensorReq);

starlark_simple_value!(TensorReqValue);

impl fmt::Display for TensorReqValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[starlark_value(type = "tensor_req")]
impl<'v> StarlarkValue<'v> for TensorReqValue {}

/// Declarative 4-lifetime scratch & step-plan budget constructed by `scratch(...)`.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ScratchSpecValue(#[allocative(skip)] pub ScratchSpec);
starlark_simple_value!(ScratchSpecValue);
impl fmt::Display for ScratchSpecValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}
#[starlark_value(type = "scratch_spec")]
impl<'v> StarlarkValue<'v> for ScratchSpecValue {}

/// Concrete call-site snapshot passed as `call` into `configure(call, dev)` at `load()` time.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CallSnapshot {
    pub symbol: String,
    pub alt: u32,
    pub bucket_rows: u32,
    pub fan: u32,
    pub cols: HashMap<String, u32>,
    #[serde(default)]
    pub rows: HashMap<String, u32>,
    #[serde(default)]
    pub backing_rows: HashMap<String, u32>,
    pub strides: HashMap<String, u32>,
    pub dtypes: HashMap<String, Dtype>,
    pub attrs: HashMap<String, BoundAttr>,
    #[serde(default)]
    pub tuning: HashMap<String, BoundAttr>,
}

impl Default for CallSnapshot {
    fn default() -> Self {
        Self {
            symbol: String::new(),
            alt: 0,
            bucket_rows: 1,
            fan: 1,
            cols: HashMap::new(),
            rows: HashMap::new(),
            backing_rows: HashMap::new(),
            strides: HashMap::new(),
            dtypes: HashMap::new(),
            attrs: HashMap::new(),
            tuning: HashMap::new(),
        }
    }
}

/// Concrete device-capability snapshot passed as `dev` into `configure(call, dev)` at `load()` time.
#[derive(Debug, Clone)]
pub struct DevSnapshot {
    pub target: String,
    pub sm_major: u32,
    pub sm_minor: u32,
    pub sm_count: u32,
    pub max_smem: u32,
    pub max_smem_optin: u32,
    pub ipc_p2p: bool,
    pub max_storage_buffers: u32,
    /// What a dispatch adds inside a recorded body, in ns (the device
    /// profile's `[rates] launch_ns`); `None` where unmeasured.
    pub launch_ns: Option<u32>,
    /// The rate the last-level caches serve reads at, in GB/s (`[rates]
    /// cached_gbps`); `None` where unmeasured.
    pub cached_gbps: Option<f64>,
    /// The device profile's `kernel.elemwise.rows_vec`: row-vectorized norm
    /// kernels (and their reduction order) where the profile asks for them.
    pub rows_vec: bool,
    /// Datacenter Blackwell / Thor `tcgen05.*` + TMEM capability (verified with NVRTC >= 12.9).
    pub tcgen05: bool,
    /// Consumer Blackwell (`sm_120a`/`sm_121a`) warp-level block-scaled MMA capability (verified with NVRTC >= 12.9).
    pub warp_block_scale: bool,
    /// Maximum supported 1D CTA cluster size on this device (`1` on pre-SM90, `8` on consumer SM120, up to `16` on SM90/SM100).
    pub max_cluster: u32,
}

impl Default for DevSnapshot {
    fn default() -> Self {
        Self {
            target: "cuda".to_owned(),
            sm_major: 8,
            sm_minor: 0,
            sm_count: 108,
            max_smem: 49152,
            max_smem_optin: 101376,
            ipc_p2p: false,
            max_storage_buffers: 8,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            tcgen05: false,
            warp_block_scale: false,
            max_cluster: 1,
        }
    }
}

/// Starlark `call` handle exposed to `configure(call, dev)`.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct CallInfoValue(#[allocative(skip)] pub CallSnapshot);
starlark_simple_value!(CallInfoValue);
impl fmt::Display for CallInfoValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "call({}, rows={})", self.0.symbol, self.0.bucket_rows)
    }
}
#[starlark_value(type = "call_info")]
impl<'v> StarlarkValue<'v> for CallInfoValue {
    fn get_methods() -> Option<&'static Methods> {
        static RES: starlark::environment::MethodsStatic =
            starlark::environment::MethodsStatic::new("call_info", call_info_methods);
        Some(RES.methods())
    }
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Star<'v>> {
        match attribute {
            "bucket_rows" => Some(heap.alloc(self.0.bucket_rows as i32)),
            "fan" => Some(heap.alloc(self.0.fan.max(1) as i32)),
            "alt" => Some(heap.alloc(self.0.alt as i32)),
            "symbol" => Some(heap.alloc(self.0.symbol.as_str())),
            _ => None,
        }
    }
    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(attribute, "bucket_rows" | "fan" | "alt" | "symbol")
    }
}

#[starlark_module]
fn call_info_methods(builder: &mut MethodsBuilder) {
    fn cols(this: &CallInfoValue, #[starlark(require = pos)] slot: &str) -> anyhow::Result<i32> {
        this.0
            .cols
            .get(slot)
            .copied()
            .map(|v| v as i32)
            .ok_or_else(|| anyhow::anyhow!("call.cols: unknown slot `{slot}`"))
    }
    fn rows(this: &CallInfoValue, #[starlark(require = pos)] slot: &str) -> anyhow::Result<i32> {
        this.0
            .rows
            .get(slot)
            .copied()
            .map(|v| v as i32)
            .ok_or_else(|| anyhow::anyhow!("call.rows: unknown slot `{slot}`"))
    }
    fn backing_rows(
        this: &CallInfoValue,
        #[starlark(require = pos)] slot: &str,
    ) -> anyhow::Result<i32> {
        Ok(this
            .0
            .backing_rows
            .get(slot)
            .or_else(|| this.0.rows.get(slot))
            .copied()
            .unwrap_or(this.0.bucket_rows) as i32)
    }
    fn stride(this: &CallInfoValue, #[starlark(require = pos)] slot: &str) -> anyhow::Result<i32> {
        let s = this
            .0
            .strides
            .get(slot)
            .or_else(|| this.0.cols.get(slot))
            .copied()
            .ok_or_else(|| anyhow::anyhow!("call.stride: unknown slot `{slot}`"))?;
        Ok(s as i32)
    }
    fn dtype<'v>(
        this: &CallInfoValue,
        #[starlark(require = pos)] slot: &str,
        heap: Heap<'v>,
    ) -> anyhow::Result<Star<'v>> {
        Ok(match this.0.dtypes.get(slot).copied() {
            Some(dt) => heap.alloc(DtypeValue(dt)),
            None => Star::new_none(),
        })
    }
    fn has(this: &CallInfoValue, #[starlark(require = pos)] slot: &str) -> anyhow::Result<bool> {
        Ok(this.0.cols.contains_key(slot)
            || this.0.rows.contains_key(slot)
            || this.0.dtypes.contains_key(slot)
            || this
                .0
                .attrs
                .get(slot)
                .is_some_and(|a| !matches!(a, BoundAttr::None)))
    }
    fn attr<'v>(
        this: &CallInfoValue,
        #[starlark(require = pos)] name: &str,
        #[starlark(default = NoneOr::None)] default: NoneOr<Star<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Star<'v>> {
        if let Some(a) = this.0.attrs.get(name) {
            return Ok(match a {
                BoundAttr::Bool(b) => Star::new_bool(*b),
                BoundAttr::U32(u) => heap.alloc(*u as i32),
                BoundAttr::I32(i) => heap.alloc(*i),
                BoundAttr::F32(f) => heap.alloc(f64::from(*f)),
                BoundAttr::Str(s) => heap.alloc(s.as_str()),
                BoundAttr::None => match default {
                    NoneOr::Other(v) => v,
                    NoneOr::None => Star::new_none(),
                },
            });
        }
        match default {
            NoneOr::Other(v) => Ok(v),
            NoneOr::None => Ok(Star::new_none()),
        }
    }
    fn tuning<'v>(
        this: &CallInfoValue,
        #[starlark(require = pos)] key: &str,
        #[starlark(default = NoneOr::None)] default: NoneOr<Star<'v>>,
        heap: Heap<'v>,
    ) -> anyhow::Result<Star<'v>> {
        if let Some(a) = this.0.tuning.get(key) {
            return Ok(match a {
                BoundAttr::Bool(b) => Star::new_bool(*b),
                BoundAttr::U32(u) => heap.alloc(*u as i32),
                BoundAttr::I32(i) => heap.alloc(*i),
                BoundAttr::F32(f) => heap.alloc(f64::from(*f)),
                BoundAttr::Str(s) => heap.alloc(s.as_str()),
                BoundAttr::None => match default {
                    NoneOr::Other(v) => v,
                    NoneOr::None => Star::new_none(),
                },
            });
        }
        match default {
            NoneOr::Other(v) => Ok(v),
            NoneOr::None => Ok(Star::new_none()),
        }
    }
}

/// Starlark `dev` handle exposed to `configure(call, dev)`.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DevInfoValue(#[allocative(skip)] pub DevSnapshot);
starlark_simple_value!(DevInfoValue);
impl fmt::Display for DevInfoValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "dev({}, sm={}{})",
            self.0.target, self.0.sm_major, self.0.sm_minor
        )
    }
}
#[starlark_value(type = "dev_info")]
impl<'v> StarlarkValue<'v> for DevInfoValue {
    fn get_attr(&self, attribute: &str, heap: Heap<'v>) -> Option<Star<'v>> {
        match attribute {
            "target" => Some(heap.alloc(self.0.target.as_str())),
            "sm_major" => Some(heap.alloc(self.0.sm_major as i32)),
            "sm_minor" => Some(heap.alloc(self.0.sm_minor as i32)),
            "sm" => Some(heap.alloc((self.0.sm_major * 10 + self.0.sm_minor) as i32)),
            "sm_count" => Some(heap.alloc(self.0.sm_count as i32)),
            "max_smem" => Some(heap.alloc(self.0.max_smem as i32)),
            "max_smem_optin" => Some(heap.alloc(self.0.max_smem_optin as i32)),
            "ipc_p2p" => Some(Star::new_bool(self.0.ipc_p2p)),
            "max_storage_buffers" => Some(heap.alloc(self.0.max_storage_buffers as i32)),
            "launch_ns" => Some(match self.0.launch_ns {
                Some(ns) => heap.alloc(i32::try_from(ns).unwrap_or(i32::MAX)),
                None => Star::new_none(),
            }),
            "cached_gbps" => Some(match self.0.cached_gbps {
                Some(gbps) => heap.alloc(gbps),
                None => Star::new_none(),
            }),
            "rows_vec" => Some(Star::new_bool(self.0.rows_vec)),
            "tcgen05" => Some(Star::new_bool(self.0.tcgen05)),
            "warp_block_scale" => Some(Star::new_bool(self.0.warp_block_scale)),
            "max_cluster" => Some(heap.alloc(self.0.max_cluster.max(1) as i32)),
            _ => None,
        }
    }
    fn has_attr(&self, attribute: &str, _heap: Heap<'v>) -> bool {
        matches!(
            attribute,
            "target"
                | "sm_major"
                | "sm_minor"
                | "sm"
                | "sm_count"
                | "max_smem"
                | "max_smem_optin"
                | "ipc_p2p"
                | "max_storage_buffers"
                | "launch_ns"
                | "cached_gbps"
                | "rows_vec"
                | "tcgen05"
                | "warp_block_scale"
                | "max_cluster"
        )
    }
}

/// Declarative kernel launch argument expression (`LaunchArg`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct LaunchArgValue(#[allocative(skip)] pub LaunchArg);
starlark_simple_value!(LaunchArgValue);
impl fmt::Display for LaunchArgValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}
#[starlark_value(type = "launch_arg")]
impl<'v> StarlarkValue<'v> for LaunchArgValue {}

/// One concrete launch pass (`LaunchPass`) with optional `step_prepare` metadata
/// and scratch sizes, returned by `launch(...)` in `.poem` manifests.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct LaunchPassValue {
    #[allocative(skip)]
    pub pass: LaunchPass,
    #[allocative(skip)]
    pub step_key: Option<String>,
    pub plan_bytes: u64,
    pub scratch_bytes: u64,
    pub zeroed_bytes: u64,
}
starlark_simple_value!(LaunchPassValue);
impl fmt::Display for LaunchPassValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "launch({}:{})", self.pass.source, self.pass.entry)
    }
}
#[starlark_value(type = "launch_pass")]
impl<'v> StarlarkValue<'v> for LaunchPassValue {}

/// Engine-native vendor BLAS GEMM pass (`blas_gemm(...)`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct BlasGemmPassValue(#[allocative(skip)] pub BlasGemmPass);
starlark_simple_value!(BlasGemmPassValue);
impl fmt::Display for BlasGemmPassValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "blas_gemm({}x{}x{})", self.0.m, self.0.n, self.0.k)
    }
}
#[starlark_value(type = "blas_gemm_pass")]
impl<'v> StarlarkValue<'v> for BlasGemmPassValue {}

/// Per-fire device memory zeroing pass (`memset_zero(slot, bytes, offset=0)`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct MemsetZeroPassValue(#[allocative(skip)] pub MemsetZeroPass);
starlark_simple_value!(MemsetZeroPassValue);
impl fmt::Display for MemsetZeroPassValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "memset_zero({}+{}, {}B)",
            self.0.slot, self.0.offset, self.0.bytes
        )
    }
}
#[starlark_value(type = "memset_zero_pass")]
impl<'v> StarlarkValue<'v> for MemsetZeroPassValue {}

/// Multi-pass concrete launch plan (`plan(step_prepare=..., passes=[...])`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct ConcretePlanValue(#[allocative(skip)] pub ConcreteLaunchPlan);
starlark_simple_value!(ConcretePlanValue);
impl fmt::Display for ConcretePlanValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "plan(passes={})", self.0.passes.len())
    }
}
#[starlark_value(type = "concrete_plan")]
impl<'v> StarlarkValue<'v> for ConcretePlanValue {}

/// One `(when, configure)` variant inside `kernel(..., variants = [...])`.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct VariantValue(#[allocative(skip)] pub ConfigureVariant);
starlark_simple_value!(VariantValue);
impl fmt::Display for VariantValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "variant({})", self.0.configure_fn)
    }
}
#[starlark_value(type = "kernel_variant")]
impl<'v> StarlarkValue<'v> for VariantValue {}

/// Declarative backend realization (`KernelImpl`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct KernelImplValue(#[allocative(skip)] pub KernelImpl);
starlark_simple_value!(KernelImplValue);
impl fmt::Display for KernelImplValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}
#[starlark_value(type = "kernel_impl")]
impl<'v> StarlarkValue<'v> for KernelImplValue {}

fn unpack_u32<'v>(v: Star<'v>) -> anyhow::Result<u32> {
    if let Some(n) = v.unpack_i32() {
        return u32::try_from(n).map_err(|_| anyhow::anyhow!("dim must be >= 0, got {n}"));
    }
    if v.get_type() == "int" {
        let repr = v.to_repr();
        return repr
            .parse::<u32>()
            .map_err(|_| anyhow::anyhow!("u32 out of range: {repr}"));
    }
    anyhow::bail!(
        "expected concrete int for grid/block dim, got {}",
        v.get_type()
    )
}

fn unpack_u64<'v>(v: Star<'v>) -> anyhow::Result<u64> {
    if let Some(n) = v.unpack_i32() {
        return u64::try_from(n).map_err(|_| anyhow::anyhow!("value must be >= 0, got {n}"));
    }
    if v.get_type() == "int" {
        let repr = v.to_repr();
        return repr
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("u64 out of range: {repr}"));
    }
    anyhow::bail!("expected concrete int for u64 value, got {}", v.get_type())
}

fn unpack_tma_dims3<'v>(v: Star<'v>, default_z: u32) -> anyhow::Result<[u32; 3]> {
    let items: &[Star<'v>] = if let Some(tup) = starlark::values::tuple::TupleRef::from_value(v) {
        tup.content()
    } else if let Some(list) = starlark::values::list::ListRef::from_value(v) {
        list.content()
    } else {
        anyhow::bail!(
            "TMA dims/box_dims must be a 2- or 3-element list/tuple, got {}",
            v.get_type()
        );
    };
    match items.len() {
        2 => Ok([unpack_u32(items[0])?, unpack_u32(items[1])?, default_z]),
        3 => Ok([
            unpack_u32(items[0])?,
            unpack_u32(items[1])?,
            unpack_u32(items[2])?,
        ]),
        n => anyhow::bail!("TMA dims/box_dims must have 2 or 3 elements, got {n}"),
    }
}

fn unpack_tma_strides2<'v>(v: Star<'v>) -> anyhow::Result<[u64; 2]> {
    if let Some(tup) = starlark::values::tuple::TupleRef::from_value(v) {
        let items = tup.content();
        return match items.len() {
            1 => Ok([unpack_u64(items[0])?, 0]),
            2 => Ok([unpack_u64(items[0])?, unpack_u64(items[1])?]),
            n => anyhow::bail!("TMA strides tuple must have 1 or 2 elements, got {n}"),
        };
    }
    if let Some(list) = starlark::values::list::ListRef::from_value(v) {
        let items = list.content();
        return match items.len() {
            1 => Ok([unpack_u64(items[0])?, 0]),
            2 => Ok([unpack_u64(items[0])?, unpack_u64(items[1])?]),
            n => anyhow::bail!("TMA strides list must have 1 or 2 elements, got {n}"),
        };
    }
    Ok([unpack_u64(v)?, 0])
}

fn unpack_dim3<'v>(v: Star<'v>) -> anyhow::Result<[u32; 3]> {
    if let Some(tup) = starlark::values::tuple::TupleRef::from_value(v) {
        let items = tup.content();
        return match items.len() {
            1 => Ok([unpack_u32(items[0])?, 1, 1]),
            2 => Ok([unpack_u32(items[0])?, unpack_u32(items[1])?, 1]),
            3 => Ok([
                unpack_u32(items[0])?,
                unpack_u32(items[1])?,
                unpack_u32(items[2])?,
            ]),
            n => anyhow::bail!("grid/block tuple must have 1..=3 dims, got {n}"),
        };
    }
    if let Some(list) = starlark::values::list::ListRef::from_value(v) {
        let items = list.content();
        return match items.len() {
            1 => Ok([unpack_u32(items[0])?, 1, 1]),
            2 => Ok([unpack_u32(items[0])?, unpack_u32(items[1])?, 1]),
            3 => Ok([
                unpack_u32(items[0])?,
                unpack_u32(items[1])?,
                unpack_u32(items[2])?,
            ]),
            n => anyhow::bail!("grid/block list must have 1..=3 dims, got {n}"),
        };
    }
    Ok([unpack_u32(v)?, 1, 1])
}

fn unpack_launch_args<'v>(args: NoneOr<UnpackList<Star<'v>>>) -> anyhow::Result<Vec<LaunchArg>> {
    match args {
        NoneOr::None => Ok(Vec::new()),
        NoneOr::Other(list) => list
            .items
            .into_iter()
            .map(|v| {
                if let Some(a) = v.downcast_ref::<LaunchArgValue>() {
                    return Ok(a.0.clone());
                }
                if let Some(b) = v.unpack_bool() {
                    return Ok(LaunchArg::ConstU32(u32::from(b)));
                }
                if let Some(n) = v.unpack_i32() {
                    return Ok(if n >= 0 {
                        LaunchArg::ConstU32(n as u32)
                    } else {
                        LaunchArg::ConstI32(n)
                    });
                }
                if let Some(f) = v.downcast_ref::<starlark::values::float::StarlarkFloat>() {
                    return Ok(LaunchArg::ConstF32(f.0 as f32));
                }
                if let Some(s) = v.unpack_str() {
                    return match s {
                        "__WINDOW__" => Ok(LaunchArg::DeviceWindowPtr),
                        "__SEQ_KV_META__" => Ok(LaunchArg::SeqKvMeta),
                        "__STEP_PLAN__" => Ok(LaunchArg::StepPlan),
                        "__SCRATCH__" => Ok(LaunchArg::ScratchPtr),
                        "__EXTRA_PTR__" => Ok(LaunchArg::ExtraPtr),
                        "__ZEROED_SCRATCH__" => Ok(LaunchArg::ZeroedScratchPtr),
                        "__LIVE_ROWS__" => Ok(LaunchArg::LiveRows),
                        "__BUCKET_ROWS__" => Ok(LaunchArg::BucketRows),
                        "__NULL__" => Ok(LaunchArg::NullPtr),
                        "__TMA_NULL__" => Ok(LaunchArg::TmaNull),
                        other => anyhow::bail!("unexpected string launch arg `{other}`"),
                    };
                }
                anyhow::bail!(
                    "launch arg must be a LaunchArg helper or scalar literal, got {}",
                    v.get_type()
                )
            })
            .collect(),
    }
}

fn unpack_constants<'v>(
    constants: NoneOr<UnpackDictEntries<i32, Star<'v>>>,
) -> anyhow::Result<Vec<(u32, ConstantValue)>> {
    let NoneOr::Other(dict) = constants else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(dict.entries.len());
    for (idx, val) in dict.entries {
        let idx =
            u32::try_from(idx).map_err(|_| anyhow::anyhow!("negative constant index {idx}"))?;
        let cv = if let Some(b) = val.unpack_bool() {
            ConstantValue::Bool(b)
        } else if let Some(n) = val.unpack_i32() {
            if n >= 0 {
                ConstantValue::U32(n as u32)
            } else {
                ConstantValue::I32(n)
            }
        } else if let Some(f) = val.downcast_ref::<starlark::values::float::StarlarkFloat>() {
            ConstantValue::F32(f.0 as f32)
        } else {
            anyhow::bail!(
                "Metal function constant[{idx}] must be bool/int/float, got {}",
                val.get_type()
            );
        };
        out.push((idx, cv));
    }
    Ok(out)
}

fn unpack_when<'v>(
    when: NoneOr<UnpackDictEntries<String, Star<'v>>>,
) -> anyhow::Result<Vec<(String, WhenValue)>> {
    let NoneOr::Other(dict) = when else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(dict.entries.len());
    for (k, val) in dict.entries {
        let wv = if let Some(d) = val.downcast_ref::<DtypeValue>() {
            WhenValue::Dtype(d.0)
        } else if let Some(p) = val.downcast_ref::<PrecisionValue>() {
            WhenValue::Dtype(p.0.dtype)
        } else if let Some(b) = val.unpack_bool() {
            WhenValue::Bool(b)
        } else if let Some(n) = val.unpack_i32() {
            if n >= 0 {
                WhenValue::U32(n as u32)
            } else {
                WhenValue::I32(n)
            }
        } else if let Some(f) = val.downcast_ref::<starlark::values::float::StarlarkFloat>() {
            WhenValue::F32(f.0 as f32)
        } else if let Some(s) = val.unpack_str() {
            WhenValue::Str(s.to_owned())
        } else {
            anyhow::bail!("unsupported `when[{k}]` value type `{}`", val.get_type());
        };
        out.push((k, wv));
    }
    Ok(out)
}

fn unpack_fn_name<'v>(v: Star<'v>) -> anyhow::Result<String> {
    if let Some(s) = v.unpack_str() {
        return Ok(s.to_owned());
    }
    if v.get_type() == "function" {
        let repr = v.to_repr();
        let trimmed = repr
            .strip_prefix("<function ")
            .and_then(|s| s.strip_suffix('>'))
            .unwrap_or(&repr);
        let name = trimmed.rsplit('.').next().unwrap_or(trimmed);
        return Ok(name.to_owned());
    }
    anyhow::bail!(
        "`configure` must be a function or function name string, got {} ({})",
        v.get_type(),
        v.to_repr()
    )
}

fn unpack_scratch<'v>(v: NoneOr<Star<'v>>) -> anyhow::Result<ScratchSpec> {
    match v {
        NoneOr::None => Ok(ScratchSpec::default()),
        NoneOr::Other(s) => s
            .downcast_ref::<ScratchSpecValue>()
            .map(|x| x.0.clone())
            .ok_or_else(|| {
                anyhow::anyhow!("`scratch` must be `scratch(...)`, got {}", s.get_type())
            }),
    }
}

fn build_generic_launch<'v>(
    binary: &str,
    entry: NoneOr<&str>,
    grid: NoneOr<Star<'v>>,
    block: NoneOr<Star<'v>>,
    max_dynamic_smem: i32,
    shared_mem_bytes: i32,
    args: NoneOr<UnpackList<Star<'v>>>,
    passes: NoneOr<UnpackList<Star<'v>>>,
    scratch: NoneOr<Star<'v>>,
) -> anyhow::Result<GenericLaunchSpec> {
    let scratch = unpack_scratch(scratch)?;
    let pass_list = match passes {
        NoneOr::Other(list) => list
            .items
            .into_iter()
            .map(|v| {
                v.downcast_ref::<LaunchPassValue>()
                    .map(|p| p.pass.clone())
                    .ok_or_else(|| anyhow::anyhow!("`passes` element must be `launch(...)`"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
        NoneOr::None => {
            let entry = entry
                .into_option()
                .ok_or_else(|| anyhow::anyhow!("single-pass launch requires `entry`"))?
                .to_owned();
            let grid = match grid {
                NoneOr::Other(g) => unpack_dim3(g)?,
                NoneOr::None => [1, 1, 1],
            };
            let block = match block {
                NoneOr::Other(b) => unpack_dim3(b)?,
                NoneOr::None => [256, 1, 1],
            };
            vec![LaunchPass {
                source: binary.to_owned(),
                entry,
                grid,
                block,
                max_dynamic_smem: u32::try_from(max_dynamic_smem).unwrap_or(0),
                shared_mem_bytes: u32::try_from(shared_mem_bytes).unwrap_or(0),
                cluster: 0,
                cooperative: false,
                arch_accelerated: false,
                programmatic: false,
                constants: Vec::new(),
                threadgroup_mem: Vec::new(),
                tier: 0,
                page_strides_slot: None,
                args: unpack_launch_args(args)?,
                native: None,
            }]
        }
    };
    Ok(GenericLaunchSpec {
        binary: binary.to_owned(),
        binary_bytes: Vec::new(),
        step_prepare: None,
        passes: pass_list,
        scratch,
    })
}

fn unpack_dtype<'v>(v: Star<'v>) -> anyhow::Result<Dtype> {
    if let Some(d) = v.downcast_ref::<DtypeValue>() {
        return Ok(d.0);
    }
    if let Some(p) = v.downcast_ref::<PrecisionValue>() {
        return Ok(p.0.dtype);
    }
    anyhow::bail!("expected dtype, got {}", v.get_type())
}

fn unpack_precision<'v>(v: Star<'v>) -> anyhow::Result<Precision> {
    if let Some(p) = v.downcast_ref::<PrecisionValue>() {
        return Ok(p.0);
    }
    if let Some(d) = v.downcast_ref::<DtypeValue>() {
        return Ok(Precision::of(d.0));
    }
    anyhow::bail!("expected dtype or precision, got {}", v.get_type())
}

fn parse_row_source(token: &str) -> anyhow::Result<RowSource> {
    match token {
        "tensor_or_scalar" => Ok(RowSource::TensorOrScalar),
        "bucket_rows" => Ok(RowSource::BucketRows),
        "device_window_ptr" => Ok(RowSource::DeviceWindowPtr),
        "host_live_rows" => Ok(RowSource::HostLiveRows),
        other => anyhow::bail!("unknown ABI row token `{other}`"),
    }
}

fn parse_layout_req(token: &str) -> anyhow::Result<LayoutReq> {
    match token {
        "natural" => Ok(LayoutReq::Natural),
        "col_major" => Ok(LayoutReq::ColMajor),
        "u4g64_tiled" => Ok(LayoutReq::U4g64Tiled),
        "device_resident" => Ok(LayoutReq::DeviceResident),
        other => anyhow::bail!("unknown layout requirement `{other}`"),
    }
}

fn parse_stage(token: &str) -> anyhow::Result<KernelStage> {
    match token {
        "pre" => Ok(KernelStage::Pre),
        "post_anchor" => Ok(KernelStage::PostAnchor),
        "post_chain" => Ok(KernelStage::PostChain),
        other => anyhow::bail!("unknown kernel stage `{other}`"),
    }
}

#[starlark_module]
fn pattern_globals(builder: &mut GlobalsBuilder) {
    const BUCKET_ROWS: &str = "bucket_rows";
    const DEVICE_WINDOW_PTR: &str = "device_window_ptr";
    const HOST_LIVE_ROWS: &str = "host_live_rows";
    const TENSOR_OR_SCALAR: &str = "tensor_or_scalar";

    const NATURAL: &str = "natural";
    const COL_MAJOR: &str = "col_major";
    const U4G64_TILED: &str = "u4g64_tiled";
    const DEVICE_RESIDENT: &str = "device_resident";
    const OTHERWISE: NoneType = NoneType;

    /// Relative path helper (`file("my_kernel.cubin")`) resolved against the
    /// enclosing `.star` manifest directory during `$PIE_HOME/kernels/` overlay.
    fn file(#[starlark(require = pos)] rel_path: &str) -> anyhow::Result<String> {
        Ok(rel_path.to_owned())
    }

    /// Declares static 4-lifetime scratch and per-step plan budgets.
    fn scratch(
        #[starlark(default = 0)] ephemeral: i32,
        #[starlark(default = 0)] ephemeral_per_row: i32,
        #[starlark(default = 0)] zeroed: i32,
        #[starlark(default = 0)] step_plan_host: i32,
        #[starlark(default = 0)] step_plan_device: i32,
        #[starlark(default = NoneOr::None)] shared_plan_key: NoneOr<String>,
    ) -> anyhow::Result<ScratchSpecValue> {
        Ok(ScratchSpecValue(ScratchSpec {
            ephemeral_bytes: u64::try_from(ephemeral)
                .map_err(|_| anyhow::anyhow!("negative scratch"))?,
            ephemeral_per_row_bytes: u64::try_from(ephemeral_per_row)
                .map_err(|_| anyhow::anyhow!("negative ephemeral_per_row"))?,
            zeroed_bytes: u64::try_from(zeroed).map_err(|_| anyhow::anyhow!("negative zeroed"))?,
            step_plan_host_bytes: u64::try_from(step_plan_host)
                .map_err(|_| anyhow::anyhow!("negative step_plan_host"))?,
            step_plan_device_bytes: u64::try_from(step_plan_device)
                .map_err(|_| anyhow::anyhow!("negative step_plan_device"))?,
            shared_plan_key: shared_plan_key.into_option(),
        }))
    }

    const WINDOW: &str = "__WINDOW__";
    const SEQ_KV_META: &str = "__SEQ_KV_META__";
    const STEP_PLAN: &str = "__STEP_PLAN__";
    const SCRATCH: &str = "__SCRATCH__";
    const EXTRA_PTR: &str = "__EXTRA_PTR__";
    const ZEROED_SCRATCH: &str = "__ZEROED_SCRATCH__";
    const LIVE_ROWS: &str = "__LIVE_ROWS__";
    const BUCKET_ROWS_ARG: &str = "__BUCKET_ROWS__";
    const NULL_PTR: &str = "__NULL__";
    const TMA_NULL: &str = "__TMA_NULL__";

    // ---- Uppercase v6 Tier-1 LaunchArg helpers (§4.3) ----
    #[allow(non_snake_case)]
    fn IN(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = true)] offset: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::InPtr {
            slot: slot.to_owned(),
            offset_by_window: offset,
        }))
    }
    #[allow(non_snake_case)]
    fn IN_WIDE(slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::InWidePtr {
            slot: slot.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn IN_AUX(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = 0)] index: i32,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::InAuxPtr {
            slot: slot.to_owned(),
            index: u8::try_from(index)?,
        }))
    }
    #[allow(non_snake_case)]
    fn OUT(
        #[starlark(default = "out")] slot: &str,
        #[starlark(default = true)] offset: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::OutPtr {
            slot: slot.to_owned(),
            offset_by_window: offset,
        }))
    }
    #[allow(non_snake_case)]
    fn OUT_WIDE(#[starlark(default = "out")] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::OutWidePtr {
            slot: slot.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn STATE_ROWS(
        slot: &str,
        #[starlark(default = false)] conv: bool,
        #[starlark(default = "")] atoms_attr: &str,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::StateRows {
            slot: slot.to_owned(),
            conv,
            atoms_attr: atoms_attr.to_owned(),
        }))
    }
    /// A recurrent pool's write flag and write mask (`LaunchArg::RsWrite`).
    #[allow(non_snake_case)]
    fn RS_WRITE(
        slot: &str,
        #[starlark(default = false)] conv: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::RsWrite {
            slot: slot.to_owned(),
            conv,
        }))
    }
    /// The context's device tickets scratch of `count` counters.
    #[allow(non_snake_case)]
    fn TICKETS(count: i32) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Tickets {
            count: u32::try_from(count)?,
        }))
    }
    #[allow(non_snake_case)]
    fn RAGGED_INDPTR(slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::RaggedIndptr {
            slot: slot.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn GRID_BASE(index: i32) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::GridBase {
            index: u8::try_from(index)?,
        }))
    }
    #[allow(non_snake_case)]
    fn EXPERT_TABLE(slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ExpertTable {
            slot: slot.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn EXPERT_WINDOW_BASE(slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ExpertWindowBase {
            slot: slot.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn TMA_MAP<'v>(
        slot: &str,
        plane: i32,
        dims: Star<'v>,
        box_dims: Star<'v>,
        strides: Star<'v>,
        dtype: Star<'v>,
        #[starlark(default = 0)] swizzle: i32,
        #[starlark(default = NoneOr::None)] byte_offset: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] tma_fmt: NoneOr<Star<'v>>,
        #[starlark(default = false)] expert_window: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        let byte_offset = match byte_offset {
            NoneOr::None => 0,
            NoneOr::Other(v) => unpack_u64(v)?,
        };
        let tma_fmt = match tma_fmt {
            NoneOr::None => 0u8,
            NoneOr::Other(v) => {
                if let Some(s) = v.unpack_str() {
                    match s {
                        "default" | "" => 0u8,
                        "16u4_align16b" | "u4x16_align16b" => 1u8,
                        other => anyhow::bail!("TMA_MAP: unknown tma_fmt `{other}`"),
                    }
                } else {
                    u8::try_from(unpack_u32(v)?)?
                }
            }
        };
        let slot = match slot {
            "__SCRATCH__" => "SCRATCH",
            "__ZEROED_SCRATCH__" => "ZEROED_SCRATCH",
            other => other,
        };
        Ok(LaunchArgValue(LaunchArg::TmaMap {
            slot: slot.to_owned(),
            plane: u8::try_from(plane)?,
            dims: unpack_tma_dims3(dims, 0)?,
            box_dims: unpack_tma_dims3(box_dims, 1)?,
            strides: unpack_tma_strides2(strides)?,
            dtype: unpack_dtype(dtype)?,
            swizzle: u8::try_from(swizzle)?,
            byte_offset,
            tma_fmt,
            from_expert_window: expert_window,
        }))
    }
    #[allow(non_snake_case)]
    fn KV_PAGES(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = 0)] plane: i32,
        #[starlark(default = false)] mutable: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::KvPages {
            slot: slot.to_owned(),
            plane: u8::try_from(plane)?,
            mutable,
        }))
    }
    #[allow(non_snake_case)]
    fn KV_K(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = false)] mutable: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::KvPages {
            slot: slot.to_owned(),
            plane: 0,
            mutable,
        }))
    }
    #[allow(non_snake_case)]
    fn KV_V(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = false)] mutable: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::KvPages {
            slot: slot.to_owned(),
            plane: 1,
            mutable,
        }))
    }
    #[allow(non_snake_case)]
    fn POOL_SEGMENTS(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = false)] mutable: bool,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::PoolSegments {
            slot: slot.to_owned(),
            mutable,
        }))
    }
    #[allow(non_snake_case)]
    fn ATTR(#[starlark(require = pos)] name: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Attr {
            name: name.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn COLS(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Cols {
            slot: slot.to_owned(),
        }))
    }
    #[allow(non_snake_case)]
    fn SCRATCH_AT<'v>(
        #[starlark(require = pos)] offset: Star<'v>,
    ) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ScratchPtrOffset(unpack_u64(
            offset,
        )?)))
    }
    #[allow(non_snake_case)]
    fn STRIDE(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Stride {
            slot: slot.to_owned(),
        }))
    }

    // ---- LaunchArg helpers ----
    fn offset_ptr(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::InPtr {
            slot: slot.to_owned(),
            offset_by_window: true,
        }))
    }
    fn in_ptr(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::InPtr {
            slot: slot.to_owned(),
            offset_by_window: false,
        }))
    }
    fn mut_offset_ptr(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::OutPtr {
            slot: slot.to_owned(),
            offset_by_window: true,
        }))
    }
    fn out_ptr(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::OutPtr {
            slot: slot.to_owned(),
            offset_by_window: false,
        }))
    }
    fn live_rows() -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::LiveRows))
    }
    fn bucket_rows() -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::BucketRows))
    }
    fn device_window_ptr() -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::DeviceWindowPtr))
    }
    fn attr(#[starlark(require = pos)] name: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Attr {
            name: name.to_owned(),
        }))
    }
    fn cols(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Cols {
            slot: slot.to_owned(),
        }))
    }
    fn stride(#[starlark(require = pos)] slot: &str) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::Stride {
            slot: slot.to_owned(),
        }))
    }
    fn scratch_ptr() -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ScratchPtr))
    }
    fn zeroed_scratch_ptr() -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ZeroedScratchPtr))
    }
    fn null_ptr() -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::NullPtr))
    }
    fn u32_val(#[starlark(require = pos)] v: i32) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ConstU32(u32::try_from(v)?)))
    }
    fn i32_val(#[starlark(require = pos)] v: i32) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ConstI32(v)))
    }
    fn f32_val(#[starlark(require = pos)] v: UnpackFloat) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ConstF32(v.0 as f32)))
    }
    fn u64_val<'v>(#[starlark(require = pos)] v: Star<'v>) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ConstU64(unpack_u64(v)?)))
    }

    // ---- Concrete v6 Tier-1 launch / plan / blas_gemm / variant / kernel constructors ----
    fn launch<'v>(
        #[starlark(require = named, default = "")] source: &str,
        #[starlark(require = named)] entry: &str,
        #[starlark(require = named)] grid: Star<'v>,
        #[starlark(require = named)] block: Star<'v>,
        #[starlark(require = named, default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(require = named, default = 0)] smem: i32,
        #[starlark(require = named, default = 0)] shared_mem_bytes: i32,
        #[starlark(require = named, default = 0)] max_dynamic_smem: i32,
        #[starlark(require = named, default = 0)] cluster: i32,
        #[starlark(require = named, default = false)] cooperative: bool,
        #[starlark(require = named, default = false)] arch_accelerated: bool,
        #[starlark(require = named, default = false)] programmatic: bool,
        #[starlark(require = named, default = NoneOr::None)] constants: NoneOr<
            UnpackDictEntries<i32, Star<'v>>,
        >,
        #[starlark(require = named, default = NoneOr::None)] threadgroup_mem: NoneOr<
            UnpackList<i32>,
        >,
        #[starlark(require = named, default = "baseline")] tier: &str,
        #[starlark(require = named, default = NoneOr::None)] page_strides_slot: NoneOr<String>,
        #[starlark(require = named, default = 0)] scratch_bytes: i64,
        #[starlark(require = named, default = 0)] zeroed_bytes: i64,
        #[starlark(require = named, default = NoneOr::None)] key: NoneOr<String>,
        #[starlark(require = named, default = 0)] plan_bytes: i64,
        #[starlark(require = named, default = NoneOr::None)] native: NoneOr<String>,
    ) -> anyhow::Result<LaunchPassValue> {
        let smem_u32 = u32::try_from(if smem > 0 { smem } else { shared_mem_bytes }).unwrap_or(0);
        let cluster_u32 = u32::try_from(cluster)
            .map_err(|_| anyhow::anyhow!("launch: negative cluster {cluster}"))?;
        let tier_u8 = match tier {
            "baseline" | "" => 0u8,
            "subgroup" => 1u8,
            "fp16" => 2u8,
            "coopmat" => 3u8,
            other => {
                anyhow::bail!("launch: unknown tier `{other}` (baseline, subgroup, fp16, coopmat)")
            }
        };
        let tg_mem = match threadgroup_mem {
            NoneOr::None => Vec::new(),
            NoneOr::Other(list) => list
                .items
                .into_iter()
                .map(|n| u32::try_from(n).map_err(|_| anyhow::anyhow!("negative threadgroup_mem")))
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        Ok(LaunchPassValue {
            pass: LaunchPass {
                source: source.to_owned(),
                entry: entry.to_owned(),
                grid: unpack_dim3(grid)?,
                block: unpack_dim3(block)?,
                shared_mem_bytes: smem_u32,
                max_dynamic_smem: u32::try_from(max_dynamic_smem).unwrap_or(0),
                cluster: cluster_u32,
                cooperative,
                arch_accelerated,
                programmatic,
                constants: unpack_constants(constants)?,
                threadgroup_mem: tg_mem,
                tier: tier_u8,
                page_strides_slot: page_strides_slot.into_option(),
                args: unpack_launch_args(args)?,
                native: native.into_option(),
            },
            step_key: key.into_option(),
            plan_bytes: u64::try_from(plan_bytes).unwrap_or(0),
            scratch_bytes: u64::try_from(scratch_bytes).unwrap_or(0),
            zeroed_bytes: u64::try_from(zeroed_bytes).unwrap_or(0),
        })
    }

    fn memset_zero<'v>(
        slot: &str,
        bytes: Star<'v>,
        #[starlark(default = NoneOr::None)] offset: NoneOr<Star<'v>>,
    ) -> anyhow::Result<MemsetZeroPassValue> {
        let slot = match slot {
            "__SCRATCH__" => "SCRATCH",
            "__ZEROED_SCRATCH__" => "ZEROED_SCRATCH",
            other => other,
        };
        let offset = match offset {
            NoneOr::None => 0,
            NoneOr::Other(v) => unpack_u64(v)?,
        };
        Ok(MemsetZeroPassValue(MemsetZeroPass {
            slot: slot.to_owned(),
            offset,
            bytes: unpack_u64(bytes)?,
        }))
    }

    fn blas_gemm(
        a: &str,
        b: &str,
        out: &str,
        m: i32,
        n: i32,
        k: i32,
        #[starlark(default = UnpackFloat(1.0))] alpha: UnpackFloat,
        #[starlark(default = UnpackFloat(0.0))] beta: UnpackFloat,
        #[starlark(default = "bf16")] kind: &str,
        #[starlark(default = 0)] batch: i32,
        #[starlark(default = 0)] gran: i32,
        #[starlark(default = true)] trans_b: bool,
    ) -> anyhow::Result<BlasGemmPassValue> {
        let gemm_kind = match kind {
            "bf16" => BlasGemmKind::Bf16,
            "f32_out" => BlasGemmKind::F32Out,
            "lm_head" => BlasGemmKind::LmHead,
            "strided_batched" => BlasGemmKind::StridedBatched {
                batch: u32::try_from(batch)
                    .map_err(|_| anyhow::anyhow!("blas_gemm: negative batch {batch}"))?,
            },
            "fp8_block" => BlasGemmKind::Fp8Block {
                gran: u32::try_from(gran)
                    .map_err(|_| anyhow::anyhow!("blas_gemm: negative gran {gran}"))?,
            },
            "mxfp8" => BlasGemmKind::MxFp8,
            "glu" => BlasGemmKind::Glu,
            other => anyhow::bail!("blas_gemm: unknown kind `{other}`"),
        };
        Ok(BlasGemmPassValue(BlasGemmPass {
            a: a.to_owned(),
            b: b.to_owned(),
            out: out.to_owned(),
            m: u32::try_from(m)?,
            n: u32::try_from(n)?,
            k: u32::try_from(k)?,
            alpha: alpha.0 as f32,
            beta: beta.0 as f32,
            kind: gemm_kind,
            trans_b,
        }))
    }

    fn plan<'v>(
        passes: UnpackList<Star<'v>>,
        #[starlark(default = NoneOr::None)] step_prepare: NoneOr<Star<'v>>,
        #[starlark(default = 0)] scratch_bytes: i64,
        #[starlark(default = 0)] zeroed_bytes: i64,
    ) -> anyhow::Result<ConcretePlanValue> {
        let mut out_passes = Vec::with_capacity(passes.items.len());
        let mut total_scratch = u64::try_from(scratch_bytes).unwrap_or(0);
        let mut total_zeroed = u64::try_from(zeroed_bytes).unwrap_or(0);
        for item in passes.items {
            if let Some(lp) = item.downcast_ref::<LaunchPassValue>() {
                total_scratch = total_scratch.max(lp.scratch_bytes);
                total_zeroed = total_zeroed.max(lp.zeroed_bytes);
                out_passes.push(PassOp::Launch(lp.pass.clone()));
            } else if let Some(bg) = item.downcast_ref::<BlasGemmPassValue>() {
                out_passes.push(PassOp::BlasGemm(bg.0.clone()));
            } else if let Some(mz) = item.downcast_ref::<MemsetZeroPassValue>() {
                out_passes.push(PassOp::MemsetZero(mz.0.clone()));
            } else {
                anyhow::bail!(
                    "`plan(passes=[...])` items must be `launch(...)`, `blas_gemm(...)`, or `memset_zero(...)`, got {}",
                    item.get_type()
                );
            }
        }
        let step_prepare = match step_prepare {
            NoneOr::None => None,
            NoneOr::Other(v) => {
                let lp = v.downcast_ref::<LaunchPassValue>().ok_or_else(|| {
                    anyhow::anyhow!("`step_prepare` must be `launch(key=..., ...)`")
                })?;
                let key = lp
                    .step_key
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("`step_prepare` launch requires `key = ...`"))?;
                Some(StepPrepareSpec {
                    key,
                    plan_bytes: lp.plan_bytes,
                    pass: lp.pass.clone(),
                })
            }
        };
        Ok(ConcretePlanValue(ConcreteLaunchPlan {
            step_prepare,
            passes: out_passes,
            scratch_bytes: total_scratch,
            zeroed_bytes: total_zeroed,
        }))
    }

    fn variant<'v>(
        #[starlark(require = named, default = NoneOr::None)] when: NoneOr<
            UnpackDictEntries<String, Star<'v>>,
        >,
        #[starlark(require = named)] configure: Star<'v>,
    ) -> anyhow::Result<VariantValue> {
        Ok(VariantValue(ConfigureVariant {
            when: unpack_when(when)?,
            configure_fn: unpack_fn_name(configure)?,
        }))
    }

    fn kernel<'v>(
        #[starlark(require = pos)] symbol: &str,
        #[starlark(default = NoneOr::None)] pattern: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] target: NoneOr<&str>,
        #[starlark(default = "")] form: &str,
        #[starlark(default = 0)] priority: i32,
        #[starlark(default = "pre")] stage: &str,
        #[starlark(default = false)] unconditional: bool,
        #[starlark(default = NoneOr::None)] may_decline: NoneOr<bool>,
        #[starlark(default = false)] forbids_aliasing: bool,
        #[starlark(default = NoneOr::None)] ins: NoneOr<UnpackList<String>>,
        #[starlark(default = NoneOr::None)] outs: NoneOr<UnpackList<String>>,
        #[starlark(default = NoneOr::None)] attrs: NoneOr<UnpackList<String>>,
        #[starlark(default = NoneOr::None)] abi: NoneOr<UnpackList<String>>,
        #[starlark(default = UnpackFloat(20.0))] cost_us: UnpackFloat,
        #[starlark(default = NoneOr::None)] inplace: NoneOr<UnpackDictEntries<String, String>>,
        #[starlark(default = NoneOr::None)] layout: NoneOr<UnpackDictEntries<String, String>>,
        #[starlark(default = NoneOr::None)] require: NoneOr<UnpackDictEntries<String, Star<'v>>>,
        #[starlark(default = NoneOr::None)] variants: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = false)] builtin: bool,
        #[starlark(default = NoneOr::None)] r#impl: NoneOr<Star<'v>>,
    ) -> anyhow::Result<NoneType> {
        let _ = pattern;
        let stage = parse_stage(stage)?;
        let ins = match ins {
            NoneOr::None => Vec::new(),
            NoneOr::Other(l) => l.items,
        };
        let outs = match outs {
            NoneOr::None => Vec::new(),
            NoneOr::Other(l) => l.items,
        };
        let attrs = match attrs {
            NoneOr::None => Vec::new(),
            NoneOr::Other(l) => l.items,
        };
        let abi = match abi {
            NoneOr::None => BindingAbi::capture_safe(),
            NoneOr::Other(tokens) => BindingAbi::from_params(
                tokens
                    .items
                    .iter()
                    .map(|t| parse_row_source(t))
                    .collect::<anyhow::Result<Vec<_>>>()?,
            ),
        };
        let inplace = match inplace {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d.entries,
        };
        let layout_reqs = match layout {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d
                .entries
                .into_iter()
                .map(|(slot, tok)| Ok((slot, parse_layout_req(&tok)?)))
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        let require = match require {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d
                .entries
                .into_iter()
                .map(|(slot, val)| {
                    let r = val
                        .downcast_ref::<TensorReqValue>()
                        .ok_or_else(|| anyhow::anyhow!("`require[{slot}]` must be `req(...)`"))?;
                    Ok((slot, r.0.clone()))
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };

        let (ctx_path, ctx_src, ctx_base, ctx_target) = MANIFEST_CTX.with(|c| {
            let b = c.borrow();
            (
                b.path.clone(),
                b.source.clone(),
                b.base_dir.clone(),
                b.default_target.clone(),
            )
        });
        let target_str = target.into_option().map(str::to_owned).unwrap_or_else(|| {
            if ctx_target.is_empty() {
                "cuda".to_owned()
            } else {
                ctx_target
            }
        });

        let impl_ = if let NoneOr::Other(v) = r#impl {
            v.downcast_ref::<KernelImplValue>()
                .ok_or_else(|| anyhow::anyhow!("`impl` must be a kernel impl constructor"))?
                .0
                .clone()
        } else if let NoneOr::Other(vlist) = variants {
            let parsed = vlist
                .items
                .into_iter()
                .map(|v| {
                    v.downcast_ref::<VariantValue>()
                        .map(|vv| vv.0.clone())
                        .ok_or_else(|| anyhow::anyhow!("`variants` item must be `variant(...)`"))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            KernelImpl::PoemConfigure(PoemConfigureSpec {
                manifest_path: ctx_path,
                manifest_source: ctx_src.clone(),
                base_dir: ctx_base,
                variants: parsed,
                builtin_fallback: builtin,
            })
        } else {
            KernelImpl::Builtin
        };

        let may_decline = may_decline
            .into_option()
            .unwrap_or(!(unconditional || impl_.is_exhaustive_bucket_table()));
        let mut hasher = blake3::Hasher::new();
        hasher.update(target_str.as_bytes());
        hasher.update(b":");
        hasher.update(symbol.as_bytes());
        hasher.update(b":");
        hasher.update(form.as_bytes());
        hasher.update(b":");
        hasher.update(ctx_src.as_bytes());
        let impl_hash = *hasher.finalize().as_bytes();

        COLLECTED_SPECS.with(|list| {
            list.borrow_mut().push(KernelSpec {
                symbol: symbol.to_owned(),
                form: form.to_owned(),
                target: target_str,
                priority: u32::try_from(priority).unwrap_or(0),
                stage,
                abi,
                cost_us: cost_us.0 as f32,
                unconditional,
                may_decline,
                forbids_aliasing,
                ins,
                outs,
                attrs,
                inplace,
                layout_reqs,
                require,
                scratch: impl_.scratch(),
                impl_,
                impl_hash,
            });
        });
        Ok(NoneType)
    }

    // ---- Legacy pass constructor (concrete [u32; 3] dims, zero DimExpr) ----
    fn launch_pass<'v>(
        entry: &str,
        grid: Star<'v>,
        block: Star<'v>,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = 0)] max_dynamic_smem: i32,
        #[starlark(default = 0)] shared_mem_bytes: i32,
    ) -> anyhow::Result<LaunchPassValue> {
        Ok(LaunchPassValue {
            pass: LaunchPass {
                source: String::new(),
                entry: entry.to_owned(),
                grid: unpack_dim3(grid)?,
                block: unpack_dim3(block)?,
                max_dynamic_smem: u32::try_from(max_dynamic_smem).unwrap_or(0),
                shared_mem_bytes: u32::try_from(shared_mem_bytes).unwrap_or(0),
                cluster: 0,
                cooperative: false,
                arch_accelerated: false,
                programmatic: false,
                constants: Vec::new(),
                threadgroup_mem: Vec::new(),
                tier: 0,
                page_strides_slot: None,
                args: unpack_launch_args(args)?,
                native: None,
            },
            step_key: None,
            plan_bytes: 0,
            scratch_bytes: 0,
            zeroed_bytes: 0,
        })
    }

    fn cuda_launch<'v>(
        binary: &str,
        #[starlark(default = NoneOr::None)] entry: NoneOr<&str>,
        #[starlark(default = NoneOr::None)] grid: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] block: NoneOr<Star<'v>>,
        #[starlark(default = 0)] max_dynamic_smem: i32,
        #[starlark(default = 0)] shared_mem_bytes: i32,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] passes: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::CudaLaunch(
            build_generic_launch(
                binary,
                entry,
                grid,
                block,
                max_dynamic_smem,
                shared_mem_bytes,
                args,
                passes,
                scratch,
            )?,
        )))
    }

    fn rocm_launch<'v>(
        binary: &str,
        #[starlark(default = NoneOr::None)] entry: NoneOr<&str>,
        #[starlark(default = NoneOr::None)] grid: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] block: NoneOr<Star<'v>>,
        #[starlark(default = 0)] max_dynamic_smem: i32,
        #[starlark(default = 0)] shared_mem_bytes: i32,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] passes: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::RocmLaunch(
            build_generic_launch(
                binary,
                entry,
                grid,
                block,
                max_dynamic_smem,
                shared_mem_bytes,
                args,
                passes,
                scratch,
            )?,
        )))
    }

    fn metal_launch<'v>(
        binary: &str,
        #[starlark(default = NoneOr::None)] entry: NoneOr<&str>,
        #[starlark(default = NoneOr::None)] grid: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] block: NoneOr<Star<'v>>,
        #[starlark(default = 0)] max_dynamic_smem: i32,
        #[starlark(default = 0)] shared_mem_bytes: i32,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] passes: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::MetalLaunch(
            build_generic_launch(
                binary,
                entry,
                grid,
                block,
                max_dynamic_smem,
                shared_mem_bytes,
                args,
                passes,
                scratch,
            )?,
        )))
    }

    fn wgsl_launch<'v>(
        binary: &str,
        #[starlark(default = NoneOr::None)] entry: NoneOr<&str>,
        #[starlark(default = NoneOr::None)] grid: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] block: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] passes: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::GpuLaunch(
            build_generic_launch(binary, entry, grid, block, 0, 0, args, passes, scratch)?,
        )))
    }

    fn spv_launch<'v>(
        binary: &str,
        #[starlark(default = NoneOr::None)] entry: NoneOr<&str>,
        #[starlark(default = NoneOr::None)] grid: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] block: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] passes: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::GpuLaunch(
            build_generic_launch(binary, entry, grid, block, 0, 0, args, passes, scratch)?,
        )))
    }

    fn mosaic_call(
        mlir: &str,
        #[starlark(default = "tpu_custom_call")] call_target: &str,
        #[starlark(default = false)] has_side_effect: bool,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::MosaicCall(MosaicSpec {
            mlir_path: mlir.to_owned(),
            mlir_body: String::new(),
            call_target: call_target.to_owned(),
            has_side_effect,
        })))
    }

    fn so_plugin<'v>(
        library: &str,
        entry: &str,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
    ) -> anyhow::Result<KernelImplValue> {
        Ok(KernelImplValue(KernelImpl::SoPlugin {
            library: library.to_owned(),
            entry: entry.to_owned(),
            scratch: unpack_scratch(scratch)?,
        }))
    }

    fn by_bucket_rows<'v>(
        #[starlark(require = pos)] arms: UnpackList<(NoneOr<i32>, Star<'v>)>,
    ) -> anyhow::Result<KernelImplValue> {
        let mut parsed = Vec::with_capacity(arms.items.len());
        for (max_r, impl_val) in arms.items {
            let max_rows = match max_r {
                NoneOr::None => None,
                NoneOr::Other(n) => {
                    Some(u32::try_from(n).map_err(|_| anyhow::anyhow!("negative max_rows"))?)
                }
            };
            let kimpl = impl_val
                .downcast_ref::<KernelImplValue>()
                .ok_or_else(|| anyhow::anyhow!("by_bucket_rows arm impl must be a KernelImpl"))?
                .0
                .clone();
            parsed.push(BucketArm {
                max_rows,
                impl_: Box::new(kimpl),
            });
        }
        Ok(KernelImplValue(KernelImpl::ByBucketRows(parsed)))
    }

    fn pattern_def<'v>(
        symbol: &str,
        patterns: UnpackList<Star<'v>>,
        #[starlark(default = NoneOr::None)] ins: NoneOr<UnpackList<String>>,
        #[starlark(default = NoneOr::None)] outs: NoneOr<UnpackList<String>>,
        #[starlark(default = NoneOr::None)] attrs: NoneOr<UnpackList<String>>,
        #[starlark(default = "")] form: &str,
        #[starlark(default = 0)] priority: i32,
        #[starlark(default = NoneOr::None)] require: NoneOr<UnpackDictEntries<String, Star<'v>>>,
        eval: &mut Evaluator<'v, '_, '_>,
    ) -> anyhow::Result<NoneType> {
        if SKIP_PATTERN_TRACE.with(std::cell::Cell::get) {
            let _ = (
                symbol, patterns, ins, outs, attrs, form, priority, require, eval,
            );
            return Ok(NoneType);
        }
        let mut alts: Vec<PatternAlt> = Vec::with_capacity(patterns.items.len());
        for cb in patterns.items {
            alts.push(trace_star_alt(cb, eval)?);
        }
        let require = match require {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d
                .entries
                .into_iter()
                .map(|(slot, val)| {
                    let r = val
                        .downcast_ref::<TensorReqValue>()
                        .ok_or_else(|| anyhow::anyhow!("`require[{slot}]` must be `req(...)`"))?;
                    Ok((slot, r.0.clone()))
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        COLLECTED_PATTERNS.with(|list| {
            list.borrow_mut().push(PatternSpec {
                symbol: symbol.to_owned(),
                form: form.to_owned(),
                priority: u32::try_from(priority).unwrap_or(0),
                ins: match ins {
                    NoneOr::None => Vec::new(),
                    NoneOr::Other(l) => l.items,
                },
                outs: match outs {
                    NoneOr::None => Vec::new(),
                    NoneOr::Other(l) => l.items,
                },
                attrs: match attrs {
                    NoneOr::None => Vec::new(),
                    NoneOr::Other(l) => l.items,
                },
                require,
                alts,
            });
        });
        Ok(NoneType)
    }

    fn req<'v>(
        #[starlark(default = NoneOr::None)] dtype: NoneOr<Star<'v>>,
        #[starlark(default = false)] contiguous: bool,
        #[starlark(default = NoneOr::None)] align_cols: NoneOr<i32>,
        #[starlark(default = NoneOr::None)] max_cols: NoneOr<i32>,
        #[starlark(default = NoneOr::None)] cols_eq_attr: NoneOr<String>,
        #[starlark(default = NoneOr::None)] cols_mod_attr: NoneOr<String>,
        #[starlark(default = NoneOr::None)] cache_dtype: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] param_dtype: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] gate_up_block: NoneOr<i32>,
    ) -> anyhow::Result<TensorReqValue> {
        Ok(TensorReqValue(TensorReq {
            dtype: match dtype {
                NoneOr::None => None,
                NoneOr::Other(v) => Some(unpack_dtype(v)?),
            },
            contiguous,
            align_cols: match align_cols {
                NoneOr::None => None,
                NoneOr::Other(n) => Some(u32::try_from(n)?),
            },
            max_cols: match max_cols {
                NoneOr::None => None,
                NoneOr::Other(n) => Some(u32::try_from(n)?),
            },
            cols_eq_attr: cols_eq_attr.into_option(),
            cols_mod_attr: cols_mod_attr.into_option(),
            cache_dtype: match cache_dtype {
                NoneOr::None => None,
                NoneOr::Other(v) => Some(unpack_dtype(v)?),
            },
            param_dtype: match param_dtype {
                NoneOr::None => None,
                NoneOr::Other(v) => Some(unpack_dtype(v)?),
            },
            gate_up_block: match gate_up_block {
                NoneOr::None => None,
                NoneOr::Other(n) if n > 0 => Some(u32::try_from(n)?),
                NoneOr::Other(n) => anyhow::bail!("`gate_up_block` is {n}, not a row count"),
            },
        }))
    }

    fn optim<'v>(
        symbol: &str,
        #[starlark(default = "cuda")] target: &str,
        #[starlark(default = "")] form: &str,
        #[starlark(default = 0)] priority: i32,
        #[starlark(default = "pre")] stage: &str,
        #[starlark(default = false)] unconditional: bool,
        #[starlark(default = NoneOr::None)] may_decline: NoneOr<bool>,
        #[starlark(default = false)] forbids_aliasing: bool,
        #[starlark(default = NoneOr::None)] abi: NoneOr<UnpackList<String>>,
        #[starlark(default = UnpackFloat(20.0))] cost_us: UnpackFloat,
        #[starlark(default = NoneOr::None)] inplace: NoneOr<UnpackDictEntries<String, String>>,
        #[starlark(default = NoneOr::None)] layout: NoneOr<UnpackDictEntries<String, String>>,
        #[starlark(default = NoneOr::None)] require: NoneOr<UnpackDictEntries<String, Star<'v>>>,
        #[starlark(default = NoneOr::None)] scratch: NoneOr<Star<'v>>,
        #[starlark(default = NoneOr::None)] r#impl: NoneOr<Star<'v>>,
    ) -> anyhow::Result<NoneType> {
        let stage = parse_stage(stage)?;
        let abi = match abi {
            NoneOr::None => BindingAbi::capture_safe(),
            NoneOr::Other(tokens) => BindingAbi::from_params(
                tokens
                    .items
                    .iter()
                    .map(|t| parse_row_source(t))
                    .collect::<anyhow::Result<Vec<_>>>()?,
            ),
        };
        let inplace = match inplace {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d.entries,
        };
        let layout_reqs = match layout {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d
                .entries
                .into_iter()
                .map(|(slot, tok)| Ok((slot, parse_layout_req(&tok)?)))
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        let require = match require {
            NoneOr::None => Vec::new(),
            NoneOr::Other(d) => d
                .entries
                .into_iter()
                .map(|(slot, val)| {
                    let r = val
                        .downcast_ref::<TensorReqValue>()
                        .ok_or_else(|| anyhow::anyhow!("`require[{slot}]` must be `req(...)`"))?;
                    Ok((slot, r.0.clone()))
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        let scratch = unpack_scratch(scratch)?;
        let impl_ = match r#impl {
            NoneOr::None => KernelImpl::Builtin,
            NoneOr::Other(v) => v
                .downcast_ref::<KernelImplValue>()
                .ok_or_else(|| anyhow::anyhow!("`impl` must be a kernel impl constructor"))?
                .0
                .clone(),
        };
        let may_decline = may_decline
            .into_option()
            .unwrap_or(!(unconditional || impl_.is_exhaustive_bucket_table()));
        let impl_hash = *blake3::hash(format!("{target}:{symbol}:{form}").as_bytes()).as_bytes();
        COLLECTED_SPECS.with(|list| {
            list.borrow_mut().push(KernelSpec {
                symbol: symbol.to_owned(),
                form: form.to_owned(),
                target: target.to_owned(),
                priority: u32::try_from(priority).unwrap_or(0),
                stage,
                abi,
                cost_us: cost_us.0 as f32,
                unconditional,
                may_decline,
                forbids_aliasing,
                ins: Vec::new(),
                outs: Vec::new(),
                attrs: Vec::new(),
                inplace,
                layout_reqs,
                require,
                scratch,
                impl_,
                impl_hash,
            });
        });
        Ok(NoneType)
    }
}

fn trace_star_alt<'v>(
    cb: Star<'v>,
    eval: &mut Evaluator<'v, '_, '_>,
) -> anyhow::Result<PatternAlt> {
    let pat = Rc::new(Pattern::new_active());
    let prev_pat = ACTIVE_PATTERN.with(|slot| slot.borrow_mut().replace(Rc::clone(&pat)));
    let prev_trail = TRAIL.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let handle = eval.heap().alloc(PatternHandle);
    let res = eval.eval_function(cb, &[handle], &[]);
    TRAIL.with(|t| *t.borrow_mut() = prev_trail);
    ACTIVE_PATTERN.with(|slot| *slot.borrow_mut() = prev_pat);
    res.map_err(|e| anyhow::anyhow!("{e}"))?;
    let owned = Rc::try_unwrap(pat)
        .map_err(|_| anyhow::anyhow!("pattern handle escaped `pattern_def` callback"))?;
    Ok(owned.finish().to_pattern_alt())
}

fn pattern_eval_globals() -> &'static Globals {
    static ALL: LazyLock<Globals> = LazyLock::new(|| {
        crate::star::package::base()
            .with(crate::star::manifest::manifest)
            .with(crate::star::layout::layout)
            .with(crate::star::module::globals)
            .with(crate::star::state::globals)
            .with(crate::star::forward::forward)
            .with(crate::star::forward::ops)
            .with(pattern_globals)
            .build()
    });
    &ALL
}

fn star_dialect() -> Dialect {
    Dialect {
        enable_top_level_stmt: true,
        ..Dialect::Standard
    }
}

const DEFAULT_MODEL_LIBS: &[(&str, &str)] = &[
    (
        "//lib/attn.poem",
        include_str!("../../../../models/lib/attn.poem"),
    ),
    (
        "//lib/elemwise.poem",
        include_str!("../../../../models/lib/elemwise.poem"),
    ),
    (
        "//lib/hyper.poem",
        include_str!("../../../../models/lib/hyper.poem"),
    ),
    (
        "//lib/mlp.poem",
        include_str!("../../../../models/lib/mlp.poem"),
    ),
    (
        "//lib/nn.poem",
        include_str!("../../../../models/lib/nn.poem"),
    ),
    (
        "//lib/norm.poem",
        include_str!("../../../../models/lib/norm.poem"),
    ),
    (
        "//lib/peft.poem",
        include_str!("../../../../models/lib/peft.poem"),
    ),
    (
        "//lib/reads.poem",
        include_str!("../../../../models/lib/reads.poem"),
    ),
    (
        "//lib/rope.poem",
        include_str!("../../../../models/lib/rope.poem"),
    ),
    (
        "//lib/ssm.poem",
        include_str!("../../../../models/lib/ssm.poem"),
    ),
];

fn ensure_lib_loaded(
    name: &str,
    src: &str,
    lib_sources: &HashMap<&str, &str>,
    frozen_libs: &mut BTreeMap<String, FrozenModule>,
    globals: &Globals,
    visiting: &mut Vec<String>,
) -> anyhow::Result<()> {
    if frozen_libs.contains_key(name) {
        return Ok(());
    }
    if visiting.iter().any(|v| v == name) {
        anyhow::bail!("cyclic load involving `{name}`");
    }
    visiting.push(name.to_owned());
    let ast = AstModule::parse(name, src.to_owned(), &star_dialect())
        .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
    let deps: Vec<String> = ast
        .loads()
        .into_iter()
        .map(|l| l.module_id.to_owned())
        .collect();
    for dep in deps {
        if let Some(&dep_src) = lib_sources.get(dep.as_str()) {
            ensure_lib_loaded(&dep, dep_src, lib_sources, frozen_libs, globals, visiting)?;
        }
    }
    let frozen = Module::with_temp_heap(|module| -> anyhow::Result<FrozenModule> {
        {
            let loader_map: HashMap<&str, &FrozenModule> =
                frozen_libs.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let loader = ReturnFileLoader {
                modules: &loader_map,
            };
            let mut eval = Evaluator::new(&module);
            eval.set_loader(&loader);
            eval.eval_module(ast, globals)
                .map_err(|e| anyhow::anyhow!("{name}: {e:?}"))?;
        }
        module
            .freeze_named(starlark::values::FrozenHeapName::User(Box::new(
                name.to_owned(),
            )))
            .map_err(|e| anyhow::anyhow!("{name}: {e:?}"))
    })?;
    visiting.pop();
    frozen_libs.insert(name.to_owned(), frozen);
    Ok(())
}

static DEFAULT_FROZEN_LIBS: LazyLock<std::sync::Mutex<BTreeMap<String, FrozenModule>>> =
    LazyLock::new(Default::default);

fn load_libs_for_ast(
    ast: &AstModule,
    libs: &[(&str, &str)],
    globals: &Globals,
) -> anyhow::Result<BTreeMap<String, FrozenModule>> {
    let loads = ast.loads();
    if loads.is_empty() {
        return Ok(BTreeMap::new());
    }
    if libs.is_empty() {
        let lib_sources: HashMap<&str, &str> = DEFAULT_MODEL_LIBS.iter().copied().collect();
        let mut cache = DEFAULT_FROZEN_LIBS
            .lock()
            .expect("the frozen libs lock poisoned");
        let mut visiting = Vec::new();
        for load in loads {
            if let Some(&dep_src) = lib_sources.get(load.module_id) {
                ensure_lib_loaded(
                    load.module_id,
                    dep_src,
                    &lib_sources,
                    &mut cache,
                    globals,
                    &mut visiting,
                )?;
            }
        }
        return Ok(cache.clone());
    }
    let mut lib_sources: HashMap<&str, &str> = DEFAULT_MODEL_LIBS.iter().copied().collect();
    for &(k, v) in libs {
        lib_sources.insert(k, v);
    }
    let mut custom_frozen = BTreeMap::new();
    let mut visiting = Vec::new();
    for load in loads {
        if let Some(&dep_src) = lib_sources.get(load.module_id) {
            ensure_lib_loaded(
                load.module_id,
                dep_src,
                &lib_sources,
                &mut custom_frozen,
                globals,
                &mut visiting,
            )?;
        }
    }
    Ok(custom_frozen)
}

/// Evaluates a backend `.poem` manifest (`kernels/<backend>/**/*.poem`),
/// returning both its co-located [`PatternSpec`]s and its [`KernelSpec`]s.
/// Libraries (`//lib/*.poem`) are loaded lazily in topological `load(...)`
/// order, falling back to the built-in `models/lib/*.poem` modules when `libs`
/// does not override them.
pub fn eval_backend_source(
    filename: &str,
    source: &str,
    libs: &[(&str, &str)],
) -> anyhow::Result<(Vec<PatternSpec>, Vec<KernelSpec>)> {
    let globals = pattern_eval_globals();
    let base_dir = std::path::Path::new(filename)
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let default_target = filename
        .split('/')
        .next()
        .filter(|s| {
            matches!(
                *s,
                "cuda" | "rocm" | "metal" | "vulkan" | "wgpu" | "gpu" | "cerebras" | "xla"
            )
        })
        .unwrap_or("cuda")
        .to_owned();

    let ast = AstModule::parse(filename, source.to_owned(), &star_dialect())
        .map_err(|e| anyhow::anyhow!("{filename}: {e}"))?;
    let frozen_libs = load_libs_for_ast(&ast, libs, globals)?;

    let prev_pats = COLLECTED_PATTERNS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let prev_specs = COLLECTED_SPECS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let prev_ctx = MANIFEST_CTX.with(|c| {
        std::mem::replace(
            &mut *c.borrow_mut(),
            ManifestCtx {
                path: filename.to_owned(),
                source: source.to_owned(),
                base_dir,
                default_target,
            },
        )
    });

    let eval_res = Module::with_temp_heap(|module| -> anyhow::Result<()> {
        let loader_map: HashMap<&str, &FrozenModule> =
            frozen_libs.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let loader = ReturnFileLoader {
            modules: &loader_map,
        };
        let mut eval = Evaluator::new(&module);
        eval.set_loader(&loader);
        eval.eval_module(ast, globals)
            .map_err(|e| anyhow::anyhow!("{filename}: {e}"))?;
        Ok(())
    });

    MANIFEST_CTX.with(|c| *c.borrow_mut() = prev_ctx);
    let collected_pats =
        COLLECTED_PATTERNS.with(|c| std::mem::replace(&mut *c.borrow_mut(), prev_pats));
    let collected_specs =
        COLLECTED_SPECS.with(|c| std::mem::replace(&mut *c.borrow_mut(), prev_specs));
    eval_res?;
    Ok((collected_pats, collected_specs))
}

/// Evaluates a `.poem` source file for its declared [`PatternSpec`]s.
pub fn eval_pattern_source(
    filename: &str,
    source: &str,
    libs: &[(&str, &str)],
) -> anyhow::Result<Vec<PatternSpec>> {
    let (patterns, _) = eval_backend_source(filename, source, libs)?;
    Ok(patterns)
}

/// Evaluates a backend kernel manifest (`kernels/<backend>/<domain>/<domain>.poem`),
/// returning all declared [`KernelSpec`]s.
pub fn eval_optim_source(filename: &str, source: &str) -> anyhow::Result<Vec<KernelSpec>> {
    eval_manifest_source(filename, source, &[])
}

/// Evaluates a backend kernel manifest (`kernels/<backend>/<domain>/<domain>.poem`)
/// with optional `//lib/*.poem` libraries available for `load(...)`.
pub fn eval_manifest_source(
    filename: &str,
    source: &str,
    libs: &[(&str, &str)],
) -> anyhow::Result<Vec<KernelSpec>> {
    let (_, specs) = eval_backend_source(filename, source, libs)?;
    Ok(specs)
}

/// Checks whether a variant's `when = {...}` predicate matches `(call, dev)`.
#[must_use]
pub fn when_matches(when: &[(String, WhenValue)], call: &CallSnapshot, dev: &DevSnapshot) -> bool {
    for (key, expected) in when {
        if let Some(slot) = key.strip_suffix(".dtype") {
            let WhenValue::Dtype(want) = expected else {
                return false;
            };
            if call.dtypes.get(slot) != Some(want) {
                return false;
            }
            continue;
        }
        match key.as_str() {
            "sm_major" => {
                if !matches!(expected, WhenValue::U32(v) if *v == dev.sm_major) {
                    return false;
                }
            }
            "sm_minor" => {
                if !matches!(expected, WhenValue::U32(v) if *v == dev.sm_minor) {
                    return false;
                }
            }
            "sm" => {
                let sm = dev.sm_major * 10 + dev.sm_minor;
                if !matches!(expected, WhenValue::U32(v) if *v == sm) {
                    return false;
                }
            }
            "ipc_p2p" => {
                if !matches!(expected, WhenValue::Bool(b) if *b == dev.ipc_p2p) {
                    return false;
                }
            }
            "target" => {
                if !matches!(expected, WhenValue::Str(s) if s == &dev.target) {
                    return false;
                }
            }
            attr_name => {
                let Some(actual) = call.attrs.get(attr_name) else {
                    return false;
                };
                let ok = match (actual, expected) {
                    (BoundAttr::Bool(a), WhenValue::Bool(b)) => a == b,
                    (BoundAttr::U32(a), WhenValue::U32(b)) => a == b,
                    (BoundAttr::I32(a), WhenValue::I32(b)) => a == b,
                    (BoundAttr::I32(a), WhenValue::U32(b)) => *a >= 0 && (*a as u32) == *b,
                    (BoundAttr::F32(a), WhenValue::F32(b)) => (a - b).abs() <= 1e-6,
                    (BoundAttr::Str(a), WhenValue::Str(b)) => a == b,
                    _ => false,
                };
                if !ok {
                    return false;
                }
            }
        }
    }
    true
}

/// Evaluates `configure(call, dev)` variants of a [`PoemConfigureSpec`] at
/// model `load()` time, returning `Ok(Some(plan))` for the first matching
/// variant that returns a concrete `launch(...)` or `plan(...)`, or `Ok(None)`
/// if all matching variants decline cleanly.
/// The manifests `configure(call, dev)` is evaluated against, each evaluated
/// and frozen once a process (by path and source text) rather than parsed
/// and run again on every call. The `kernel(...)` registrations a manifest
/// makes at its top level land in no spec table here, as they never did on
/// this path.
static CONFIGURE_MODULES: LazyLock<std::sync::Mutex<HashMap<(String, u64), FrozenModule>>> =
    LazyLock::new(Default::default);

fn configure_module(spec: &PoemConfigureSpec) -> anyhow::Result<FrozenModule> {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    spec.manifest_source.hash(&mut hasher);
    let key = (spec.manifest_path.clone(), hasher.finish());
    if let Some(frozen) = CONFIGURE_MODULES
        .lock()
        .ok()
        .and_then(|m| m.get(&key).cloned())
    {
        return Ok(frozen);
    }
    let ast = AstModule::parse(
        &spec.manifest_path,
        spec.manifest_source.clone(),
        &star_dialect(),
    )
    .map_err(|e| anyhow::anyhow!("{}: {e}", spec.manifest_path))?;
    let globals = pattern_eval_globals();
    let frozen_libs = load_libs_for_ast(&ast, &[], globals)?;
    let _skip = SkipPatternGuard::enter();
    let prev = COLLECTED_SPECS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let frozen = Module::with_temp_heap(|module| -> anyhow::Result<FrozenModule> {
        {
            let loader_map: HashMap<&str, &FrozenModule> =
                frozen_libs.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let loader = ReturnFileLoader {
                modules: &loader_map,
            };
            let mut eval = Evaluator::new(&module);
            eval.set_loader(&loader);
            eval.eval_module(ast, globals)
                .map_err(|e| anyhow::anyhow!("{}: {e}", spec.manifest_path))?;
        }
        module
            .freeze()
            .map_err(|e| anyhow::anyhow!("{}: {e:?}", spec.manifest_path))
    });
    COLLECTED_SPECS.with(|c| *c.borrow_mut() = prev);
    let frozen = frozen?;
    if let Ok(mut m) = CONFIGURE_MODULES.lock() {
        m.insert(key, frozen.clone());
    }
    Ok(frozen)
}

/// [`eval_configure_variants`] as it ran before the frozen-module cache:
/// the manifest parsed and evaluated afresh, the configure fn invoked by
/// source. Kept for the test that the cached path answers alike.
#[cfg(test)]
fn eval_configure_variants_uncached(
    spec: &PoemConfigureSpec,
    call: &CallSnapshot,
    dev: &DevSnapshot,
) -> anyhow::Result<Option<ConcreteLaunchPlan>> {
    let matching: Vec<&ConfigureVariant> = spec
        .variants
        .iter()
        .filter(|v| when_matches(&v.when, call, dev))
        .collect();
    if matching.is_empty() {
        return Ok(None);
    }
    let globals = pattern_eval_globals();
    let ast = AstModule::parse(
        &spec.manifest_path,
        spec.manifest_source.clone(),
        &star_dialect(),
    )
    .map_err(|e| anyhow::anyhow!("{}: {e}", spec.manifest_path))?;
    let frozen_libs = load_libs_for_ast(&ast, &[], globals)?;
    let _skip = SkipPatternGuard::enter();
    let prev = COLLECTED_SPECS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let result = Module::with_temp_heap(|module| -> anyhow::Result<Option<ConcreteLaunchPlan>> {
        let loader_map: HashMap<&str, &FrozenModule> =
            frozen_libs.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let loader = ReturnFileLoader {
            modules: &loader_map,
        };
        let mut eval = Evaluator::new(&module);
        eval.set_loader(&loader);
        eval.eval_module(ast, globals)
            .map_err(|e| anyhow::anyhow!("{}: {e}", spec.manifest_path))?;
        let call_val = eval.heap().alloc(CallInfoValue(call.clone()));
        let dev_val = eval.heap().alloc(DevInfoValue(dev.clone()));
        module.set("__pie_call", call_val);
        module.set("__pie_dev", dev_val);
        for var in matching {
            let invoke_ast = AstModule::parse(
                &spec.manifest_path,
                format!("{}(__pie_call, __pie_dev)", var.configure_fn),
                &star_dialect(),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            let out = eval.eval_module(invoke_ast, globals).map_err(|e| {
                anyhow::anyhow!(
                    "{}: `{}()` failed: {e}",
                    spec.manifest_path,
                    var.configure_fn
                )
            })?;
            if out.is_none() {
                continue;
            }
            if let Some(lp) = out.downcast_ref::<LaunchPassValue>() {
                return Ok(Some(ConcreteLaunchPlan {
                    step_prepare: None,
                    passes: vec![PassOp::Launch(lp.pass.clone())],
                    scratch_bytes: lp.scratch_bytes,
                    zeroed_bytes: lp.zeroed_bytes,
                }));
            }
            if let Some(cp) = out.downcast_ref::<ConcretePlanValue>() {
                return Ok(Some(cp.0.clone()));
            }
            anyhow::bail!("unexpected configure result {}", out.get_type());
        }
        Ok(None)
    });
    COLLECTED_SPECS.with(|c| *c.borrow_mut() = prev);
    result
}

pub fn eval_configure_variants(
    spec: &PoemConfigureSpec,
    call: &CallSnapshot,
    dev: &DevSnapshot,
) -> anyhow::Result<Option<ConcreteLaunchPlan>> {
    let matching: Vec<&ConfigureVariant> = spec
        .variants
        .iter()
        .filter(|v| when_matches(&v.when, call, dev))
        .collect();
    if matching.is_empty() {
        return Ok(None);
    }

    let frozen = configure_module(spec)?;
    let prev = COLLECTED_SPECS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let result = Module::with_temp_heap(|module| -> anyhow::Result<Option<ConcreteLaunchPlan>> {
        let mut eval = Evaluator::new(&module);
        let call_val = eval.heap().alloc(CallInfoValue(call.clone()));
        let dev_val = eval.heap().alloc(DevInfoValue(dev.clone()));

        for var in matching {
            // Configure fns are module-private (`_name`), so not `get`.
            let (configure, _) = frozen.get_any_visibility(&var.configure_fn).map_err(|e| {
                anyhow::anyhow!(
                    "{}: `{}()` failed: {e}",
                    spec.manifest_path,
                    var.configure_fn
                )
            })?;
            // SAFETY: `owned_frozen_value` adds a reference from this
            // module's frozen heap to the cached manifest's, which keeps the
            // function alive for as long as this module (and its values) are.
            #[allow(unsafe_code)]
            let configure =
                unsafe { configure.owned_frozen_value(module.frozen_heap()) }.to_value();
            let out = eval
                .eval_function(configure, &[call_val, dev_val], &[])
                .map_err(|e| {
                    anyhow::anyhow!(
                        "{}: `{}()` failed: {e}",
                        spec.manifest_path,
                        var.configure_fn
                    )
                })?;
            if out.is_none() {
                continue;
            }
            if let Some(lp) = out.downcast_ref::<LaunchPassValue>() {
                return Ok(Some(ConcreteLaunchPlan {
                    step_prepare: None,
                    passes: vec![PassOp::Launch(lp.pass.clone())],
                    scratch_bytes: lp.scratch_bytes,
                    zeroed_bytes: lp.zeroed_bytes,
                }));
            }
            if let Some(cp) = out.downcast_ref::<ConcretePlanValue>() {
                return Ok(Some(cp.0.clone()));
            }
            anyhow::bail!(
                "{}: `{}()` must return `launch(...)`, `plan(...)`, or `None`, got {}",
                spec.manifest_path,
                var.configure_fn,
                out.get_type()
            );
        }
        Ok(None)
    });
    COLLECTED_SPECS.with(|c| *c.borrow_mut() = prev);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_configure_through_the_frozen_cache_answers_as_the_uncached_eval() {
        let src = include_str!("../../../../kernels/rocm/linear/linear.poem");
        let before =
            eval_manifest_source("rocm/linear/linear.poem", src, &[]).expect("eval manifest");
        let dev = DevSnapshot {
            target: "rocm".to_owned(),
            sm_major: 9,
            sm_minor: 4,
            sm_count: 304,
            max_smem: 65536,
            max_smem_optin: 65536,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: Some(1536),
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let mut compared = 0;
        for spec in &before {
            let KernelImpl::PoemConfigure(cfg) = &spec.impl_ else {
                continue;
            };
            for m in [1u32, 2, 3, 4, 5, 8, 16, 32] {
                let mut call = CallSnapshot {
                    symbol: spec.symbol.clone(),
                    bucket_rows: m,
                    ..Default::default()
                };
                for (slot, cols) in [
                    ("x", 1024u32),
                    ("y", 1024),
                    ("weight", 1024),
                    ("w", 1024),
                    ("act", 1024),
                    ("gate_up", 1024),
                    ("down", 3072),
                    ("y_out", 1024),
                    ("out", 1024),
                    ("z", 4096),
                ] {
                    call.dtypes.insert(slot.into(), poem_ir::Dtype::Bf16);
                    call.cols.insert(slot.into(), cols);
                    call.rows.insert(slot.into(), m);
                }
                call.attrs
                    .insert("eps".into(), poem_ir::BoundAttr::F32(1e-6));
                call.attrs
                    .insert("intermediate".into(), poem_ir::BoundAttr::U32(3072));
                let show = |r: anyhow::Result<Option<ConcreteLaunchPlan>>| match r {
                    Ok(plan) => format!("{plan:?}"),
                    Err(e) => format!("error: {e}"),
                };
                let uncached = show(eval_configure_variants_uncached(cfg, &call, &dev));
                assert_eq!(
                    show(eval_configure_variants(cfg, &call, &dev)),
                    uncached,
                    "{} m={m}",
                    spec.symbol
                );
                assert_eq!(
                    show(eval_configure_variants(cfg, &call, &dev)),
                    uncached,
                    "{} m={m}",
                    spec.symbol
                );
                compared += 1;
            }
            let mut missing = cfg.clone();
            for v in &mut missing.variants {
                v.configure_fn = "no_such_configure".to_owned();
            }
            let call = CallSnapshot {
                symbol: spec.symbol.clone(),
                ..Default::default()
            };
            if let Err(e) = eval_configure_variants(&missing, &call, &dev) {
                assert!(e.to_string().contains("no_such_configure"), "{e}");
            }
        }
        assert!(compared > 0, "linear.poem must hold configure specs");
        let after =
            eval_manifest_source("rocm/linear/linear.poem", src, &[]).expect("eval manifest");
        assert_eq!(
            format!("{before:?}"),
            format!("{after:?}"),
            "the spec table must not move"
        );
    }

    #[test]
    fn a_plan_states_a_scratch_past_two_gib() {
        // A unified-memory device's top rung runs tens of thousands of rows,
        // and a slab sized by them can pass i32.
        let src = r#"
def _big(call, dev):
    work = launch(source = "x.cu", entry = "k", grid = [1, 1, 1], block = [32, 1, 1], scratch_bytes = 3000000000)
    return plan(passes = [work], scratch_bytes = 3000000000, zeroed_bytes = 2500000000)

kernel(
    "fused.big",
    target = "cuda",
    stage = "post_chain",
    unconditional = True,
    variants = [variant(when = {}, configure = _big)],
)
"#;
        let specs = eval_manifest_source("cuda/test/big.poem", src, &[]).expect("eval manifest");
        let cfg = specs
            .iter()
            .find_map(|s| match &s.impl_ {
                KernelImpl::PoemConfigure(cfg) => Some(cfg),
                _ => None,
            })
            .expect("configure");
        let dev = DevSnapshot {
            target: "cuda".to_owned(),
            sm_major: 12,
            sm_minor: 1,
            sm_count: 48,
            max_smem: 101376,
            max_smem_optin: 101376,
            ipc_p2p: false,
            max_storage_buffers: 16,
            launch_ns: None,
            cached_gbps: None,
            rows_vec: false,
            ..Default::default()
        };
        let call = CallSnapshot {
            symbol: "fused.big".to_owned(),
            bucket_rows: 32768,
            ..Default::default()
        };
        let plan = eval_configure_variants(cfg, &call, &dev)
            .expect("configure evaluates")
            .expect("configure matches");
        assert_eq!(plan.scratch_bytes, 3_000_000_000);
    }

    #[test]
    fn poem_pattern_traces_real_poem_norm_lib_and_captures_consts() {
        let elemwise_lib = include_str!("../../../../models/lib/elemwise.poem");
        let norm_lib = include_str!("../../../../models/lib/norm.poem");
        let pat_src = r#"
load("//lib/elemwise.poem", "residual_add")
load("//lib/norm.poem", "rmsnorm", "rmsnorm_plus_one")

def pat_res_rmsnorm(plus_one):
    def trace(p):
        p.free("value")
        x, y, w = p.rows("x"), p.rows("y"), p.weight("weight")
        s = p.export("y_out", residual_add(x, y))
        out = rmsnorm_plus_one(s, w, 1e-5) if plus_one else rmsnorm(s, w, 1e-5)
        p.export("out", out)
        p.const_bool("plus_one", plus_one)
    return trace

pattern_def(
    symbol = "fused.residual_add_rmsnorm",
    patterns = [pat_res_rmsnorm(False), pat_res_rmsnorm(True)],
    ins = ["x", "y", "weight"],
    outs = ["y_out", "out"],
    attrs = ["plus_one", "eps"],
)
"#;
        let specs = eval_pattern_source(
            "norm.poem",
            pat_src,
            &[
                ("//lib/elemwise.poem", elemwise_lib),
                ("//lib/norm.poem", norm_lib),
            ],
        )
        .expect("eval pattern");
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].symbol, "fused.residual_add_rmsnorm");
        assert_eq!(specs[0].alts.len(), 2);
        assert_eq!(specs[0].alts[0].trace.nodes.len(), 15);
        assert_eq!(specs[0].alts[1].trace.nodes.len(), 16);
        assert_eq!(
            specs[0].alts[1].consts,
            vec![("plus_one".to_string(), poem_ir::BoundAttr::Bool(true))]
        );
    }

    #[test]
    fn poem_configure_computes_cuda_template_and_declines_wrong_sm() {
        let manifest = r#"
def _w8a16_sm90(call, dev):
    if dev.sm_major != 9:
        return None
    smem = 49152
    if smem > dev.max_smem_optin:
        return None
    m, n, k = call.bucket_rows, call.cols("w"), call.cols("x")
    return launch(
        source = "gemm_w8a16_sm90.cu",
        entry = "w8a16_wgmma_bf16<64, 128>",
        grid = [(m + 63) // 64, (n + 127) // 128, 1],
        block = [128, 1, 1],
        smem = smem,
        arch_accelerated = True,
        args = [IN("x"), IN("w"), IN_AUX("w"), OUT(), k, n, WINDOW],
    )

kernel(
    "matmul",
    variants = [
        variant(when = {"x.dtype": dtype.bf16, "sm_major": 9}, configure = _w8a16_sm90),
    ],
)
"#;
        let specs = eval_optim_source("cuda/linear/linear.poem", manifest).expect("eval manifest");
        assert_eq!(specs.len(), 1);
        let KernelImpl::PoemConfigure(cfg) = &specs[0].impl_ else {
            panic!("expected PoemConfigure");
        };

        let mut call = CallSnapshot {
            symbol: "matmul".into(),
            bucket_rows: 130,
            ..Default::default()
        };
        call.cols.insert("x".into(), 4096);
        call.cols.insert("w".into(), 1024);
        call.dtypes.insert("x".into(), Dtype::Bf16);

        // SM 8.9 (L40S): cleanly declines at load time!
        let l40s = DevSnapshot {
            sm_major: 8,
            sm_minor: 9,
            ..Default::default()
        };
        assert!(
            eval_configure_variants(cfg, &call, &l40s)
                .expect("eval l40s")
                .is_none()
        );

        // SM 9.0 (H100): produces concrete template entry & grid!
        let h100 = DevSnapshot {
            sm_major: 9,
            sm_minor: 0,
            max_smem_optin: 227328,
            ..Default::default()
        };
        let plan = eval_configure_variants(cfg, &call, &h100)
            .expect("eval h100")
            .expect("h100 matches");
        assert_eq!(plan.passes.len(), 1);
        let PassOp::Launch(p) = &plan.passes[0] else {
            panic!("expected Launch pass");
        };
        assert_eq!(p.source, "gemm_w8a16_sm90.cu");
        assert_eq!(p.entry, "w8a16_wgmma_bf16<64, 128>");
        assert_eq!(p.grid, [3, 8, 1]);
        assert_eq!(p.block, [128, 1, 1]);
        assert_eq!(p.shared_mem_bytes, 49152);
        assert!(p.arch_accelerated);
        assert_eq!(p.args.len(), 7);
        assert_eq!(p.args[4], LaunchArg::ConstU32(4096));
        assert_eq!(p.args[5], LaunchArg::ConstU32(1024));
        assert_eq!(p.args[6], LaunchArg::DeviceWindowPtr);
    }

    #[test]
    fn poem_configure_supports_metal_constants_threadgroup_and_step_prepare() {
        let manifest = r#"
def _metal_paged_sdpa(call, dev):
    hd = call.attr("head_dim")
    gqa = call.attr("q_heads") // call.attr("kv_heads")
    prep = launch(
        key = "paged_attn_plan",
        source = "paged.metal",
        entry = "pie_paged_step_prepare",
        grid = [1, 1, 1],
        block = [256, 1, 1],
        plan_bytes = 65536,
        args = [SEQ_KV_META, STEP_PLAN, WINDOW],
    )
    main = launch(
        source = "sdpa_paged_mma.metal",
        entry = "sdpa_paged_bf16",
        constants = {0: hd, 1: gqa, 2: call.attr("causal")},
        threadgroup_mem = [hd * 64 * 2, 128 * 4],
        grid = [call.bucket_rows, call.attr("kv_heads"), 1],
        block = [128, 1, 1],
        args = [IN("q"), KV_PAGES("kv"), SEQ_KV_META, STEP_PLAN, OUT(), ATTR("sm_scale"), WINDOW],
    )
    return plan(step_prepare = prep, passes = [main])

kernel(
    "attn.paged",
    variants = [variant(when = {"q.dtype": dtype.bf16}, configure = _metal_paged_sdpa)],
)
"#;
        let specs = eval_optim_source("metal/attn/attn.poem", manifest).expect("eval metal");
        let KernelImpl::PoemConfigure(cfg) = &specs[0].impl_ else {
            panic!("expected PoemConfigure");
        };
        let mut call = CallSnapshot {
            symbol: "attn.paged".into(),
            bucket_rows: 64,
            ..Default::default()
        };
        call.dtypes.insert("q".into(), Dtype::Bf16);
        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        call.attrs.insert("q_heads".into(), BoundAttr::U32(32));
        call.attrs.insert("kv_heads".into(), BoundAttr::U32(8));
        call.attrs.insert("causal".into(), BoundAttr::Bool(true));

        let metal_dev = DevSnapshot {
            target: "metal".into(),
            ..Default::default()
        };
        let plan = eval_configure_variants(cfg, &call, &metal_dev)
            .expect("eval metal configure")
            .expect("metal variant matched");
        let prep = plan.step_prepare.expect("step_prepare present");
        assert_eq!(prep.key, "paged_attn_plan");
        assert_eq!(prep.plan_bytes, 65536);
        let PassOp::Launch(main) = &plan.passes[0] else {
            panic!("expected main launch");
        };
        assert_eq!(main.grid, [64, 8, 1]);
        assert_eq!(main.threadgroup_mem, vec![128 * 64 * 2, 128 * 4]);
        assert_eq!(
            main.constants,
            vec![
                (0, ConstantValue::U32(128)),
                (1, ConstantValue::U32(4)),
                (2, ConstantValue::Bool(true)),
            ]
        );
    }

    #[test]
    fn call_attr_bound_none_falls_back_to_default() {
        let manifest = r#"
def _cfg(call, dev):
    hd = call.attr("head_dim", 128)
    qk = call.attr("qk", hd)
    kv_heads = call.attr("kv_heads", 0)
    absent = call.attr("qk")
    if qk <= 0 or kv_heads < 0 or absent != None or call.has("qk"):
        return None
    return launch(
        source = "test.hip",
        entry = "test_entry",
        grid = [call.bucket_rows, qk, 1],
        block = [64, 1, 1],
        args = [OUT("y")],
    )

kernel(
    "fused.test_attr_default",
    variants = [variant(when = {"x.dtype": dtype.bf16}, configure = _cfg)],
)
"#;
        let specs = eval_optim_source("rocm/test.poem", manifest).expect("eval");
        let KernelImpl::PoemConfigure(cfg) = &specs[0].impl_ else {
            panic!("expected PoemConfigure");
        };
        let mut call = CallSnapshot {
            symbol: "fused.test_attr_default".into(),
            bucket_rows: 1,
            ..Default::default()
        };
        call.dtypes.insert("x".into(), Dtype::Bf16);
        call.attrs.insert("head_dim".into(), BoundAttr::U32(128));
        // Explicitly present with BoundAttr::None — must return caller default, not NoneType.
        call.attrs.insert("qk".into(), BoundAttr::None);
        call.attrs.insert("kv_heads".into(), BoundAttr::None);
        let dev = DevSnapshot {
            target: "rocm".into(),
            ..Default::default()
        };
        let plan = eval_configure_variants(cfg, &call, &dev)
            .expect("BoundAttr::None must not error when compared against int")
            .expect("variant must match with default");
        let PassOp::Launch(pass) = &plan.passes[0] else {
            panic!("expected launch pass");
        };
        assert_eq!(pass.grid, [1, 128, 1]);
    }
}
