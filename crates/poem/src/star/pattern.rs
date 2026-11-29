//! Starlark Pattern-by-Tracing (`pattern_def`) and backend optimization specs
//! (`optim`, `req`) for `kernels/patterns/*.star` and `kernels/<backend>/optim.star`.
//!
//! Evaluated at compile time by `build.rs` (producing static Rust `KernelSpec`
//! and `PatternSpec` tables with zero runtime Starlark dependency on `wasm32`)
//! and at native startup for `$PIE_HOME/kernels/` user drop-ins.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::rc::Rc;
use std::sync::LazyLock;

use allocative::Allocative;
use poem_ir::{
    BindingAbi, BucketArm, Dim, DimExpr, Dtype, GenericLaunchSpec, KernelImpl, KernelSpec,
    KernelStage, LaunchArg, LaunchPass, LayoutReq, MosaicSpec, PatternAlt, PatternSpec, RowSource,
    ScratchSpec, StructKind, TensorReq,
};
use starlark::any::ProvidesStaticType;
use starlark::environment::{FrozenModule, Globals, GlobalsBuilder, Methods, MethodsBuilder, Module};
use starlark::eval::{Evaluator, ReturnFileLoader};
use starlark::starlark_simple_value;
use starlark::syntax::{AstModule, Dialect};
use starlark::values::dict::UnpackDictEntries;
use starlark::values::float::UnpackFloat;
use starlark::values::list::UnpackList;
use starlark::values::none::{NoneOr, NoneType};
use starlark::values::{NoSerialize, StarlarkValue, Value as Star, ValueLike};
use starlark_derive::{starlark_module, starlark_value};

use crate::declare::Precision;
use crate::pattern::Pattern;
use crate::star::forward::{CacheHandle, TRAIL, ValueHandle, held, hold};
use crate::star::values::{DtypeValue, PrecisionValue, WeightValue};

thread_local! {
    static ACTIVE_PATTERN: RefCell<Option<Rc<Pattern>>> = const { RefCell::new(None) };
    static COLLECTED_PATTERNS: RefCell<Vec<PatternSpec>> = const { RefCell::new(Vec::new()) };
    static COLLECTED_SPECS: RefCell<Vec<KernelSpec>> = const { RefCell::new(Vec::new()) };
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

/// Declarative grid/block dimension expression (`DimExpr`).
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct DimExprValue(#[allocative(skip)] pub DimExpr);
starlark_simple_value!(DimExprValue);
impl fmt::Display for DimExprValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}
#[starlark_value(type = "dim_expr")]
impl<'v> StarlarkValue<'v> for DimExprValue {}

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

/// One declarative launch pass (`LaunchPass`) inside a multi-pass Layer-1 kernel.
#[derive(Debug, Clone, ProvidesStaticType, NoSerialize, Allocative)]
pub struct LaunchPassValue(#[allocative(skip)] pub LaunchPass);
starlark_simple_value!(LaunchPassValue);
impl fmt::Display for LaunchPassValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}
#[starlark_value(type = "launch_pass")]
impl<'v> StarlarkValue<'v> for LaunchPassValue {}

/// Declarative backend realization (`KernelImpl`) constructed by `cuda_launch`,
/// `so_plugin`, `wgsl_launch`, `spv_launch`, `mosaic_call`, or `by_bucket_rows`.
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

fn unpack_dim_expr<'v>(v: Star<'v>) -> anyhow::Result<DimExpr> {
    if let Some(d) = v.downcast_ref::<DimExprValue>() {
        return Ok(d.0.clone());
    }
    if let Some(n) = v.unpack_i32() {
        return Ok(DimExpr::Const(
            u32::try_from(n).map_err(|_| anyhow::anyhow!("dim must be >= 0"))?,
        ));
    }
    anyhow::bail!("expected int or dim expr, got {}", v.get_type())
}

fn unpack_dim3<'v>(v: Star<'v>) -> anyhow::Result<[DimExpr; 3]> {
    if let Some(tup) = starlark::values::tuple::TupleRef::from_value(v) {
        let items = tup.content();
        return match items.len() {
            1 => Ok([unpack_dim_expr(items[0])?, DimExpr::Const(1), DimExpr::Const(1)]),
            2 => Ok([
                unpack_dim_expr(items[0])?,
                unpack_dim_expr(items[1])?,
                DimExpr::Const(1),
            ]),
            3 => Ok([
                unpack_dim_expr(items[0])?,
                unpack_dim_expr(items[1])?,
                unpack_dim_expr(items[2])?,
            ]),
            n => anyhow::bail!("grid/block tuple must have 1..=3 dims, got {n}"),
        };
    }
    if let Some(list) = starlark::values::list::ListRef::from_value(v) {
        let items = list.content();
        return match items.len() {
            1 => Ok([unpack_dim_expr(items[0])?, DimExpr::Const(1), DimExpr::Const(1)]),
            2 => Ok([
                unpack_dim_expr(items[0])?,
                unpack_dim_expr(items[1])?,
                DimExpr::Const(1),
            ]),
            3 => Ok([
                unpack_dim_expr(items[0])?,
                unpack_dim_expr(items[1])?,
                unpack_dim_expr(items[2])?,
            ]),
            n => anyhow::bail!("grid/block list must have 1..=3 dims, got {n}"),
        };
    }
    Ok([unpack_dim_expr(v)?, DimExpr::Const(1), DimExpr::Const(1)])
}

fn unpack_launch_args<'v>(args: NoneOr<UnpackList<Star<'v>>>) -> anyhow::Result<Vec<LaunchArg>> {
    match args {
        NoneOr::None => Ok(Vec::new()),
        NoneOr::Other(list) => list
            .items
            .into_iter()
            .map(|v| {
                v.downcast_ref::<LaunchArgValue>()
                    .map(|a| a.0.clone())
                    .ok_or_else(|| anyhow::anyhow!("launch arg must be a LaunchArg helper, got {}", v.get_type()))
            })
            .collect(),
    }
}

fn unpack_scratch<'v>(v: NoneOr<Star<'v>>) -> anyhow::Result<ScratchSpec> {
    match v {
        NoneOr::None => Ok(ScratchSpec::default()),
        NoneOr::Other(s) => s
            .downcast_ref::<ScratchSpecValue>()
            .map(|x| x.0.clone())
            .ok_or_else(|| anyhow::anyhow!("`scratch` must be `scratch(...)`, got {}", s.get_type())),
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
                    .map(|p| p.0.clone())
                    .ok_or_else(|| anyhow::anyhow!("`passes` element must be `launch_pass(...)`"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?,
        NoneOr::None => {
            let entry = entry
                .into_option()
                .ok_or_else(|| anyhow::anyhow!("single-pass launch requires `entry`"))?
                .to_owned();
            let grid = match grid {
                NoneOr::Other(g) => unpack_dim3(g)?,
                NoneOr::None => [DimExpr::LiveRowsCeilDiv(1), DimExpr::Const(1), DimExpr::Const(1)],
            };
            let block = match block {
                NoneOr::Other(b) => unpack_dim3(b)?,
                NoneOr::None => [DimExpr::Const(256), DimExpr::Const(1), DimExpr::Const(1)],
            };
            vec![LaunchPass {
                entry,
                grid,
                block,
                max_dynamic_smem: u32::try_from(max_dynamic_smem).unwrap_or(0),
                shared_mem_bytes: u32::try_from(shared_mem_bytes).unwrap_or(0),
                args: unpack_launch_args(args)?,
            }]
        }
    };
    Ok(GenericLaunchSpec {
        binary: binary.to_owned(),
        binary_bytes: Vec::new(),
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
            ephemeral_bytes: u64::try_from(ephemeral).map_err(|_| anyhow::anyhow!("negative scratch"))?,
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

    // ---- DimExpr helpers ----
    fn live_rows_div(#[starlark(default = 1)] div: i32) -> anyhow::Result<DimExprValue> {
        Ok(DimExprValue(DimExpr::LiveRowsCeilDiv(u32::try_from(div)?.max(1))))
    }
    fn bucket_rows_div(#[starlark(default = 1)] div: i32) -> anyhow::Result<DimExprValue> {
        Ok(DimExprValue(DimExpr::BucketRowsCeilDiv(u32::try_from(div)?.max(1))))
    }
    fn cols_div(
        #[starlark(require = pos)] slot: &str,
        #[starlark(default = 1)] div: i32,
    ) -> anyhow::Result<DimExprValue> {
        Ok(DimExprValue(DimExpr::ColsCeilDiv {
            slot: slot.to_owned(),
            div: u32::try_from(div)?.max(1),
        }))
    }
    fn attr_div(
        #[starlark(require = pos)] name: &str,
        #[starlark(default = 1)] div: i32,
    ) -> anyhow::Result<DimExprValue> {
        Ok(DimExprValue(DimExpr::AttrCeilDiv {
            name: name.to_owned(),
            div: u32::try_from(div)?.max(1),
        }))
    }
    fn sm_mul(#[starlark(default = 1)] mult: i32) -> anyhow::Result<DimExprValue> {
        Ok(DimExprValue(DimExpr::SmCountMul(u32::try_from(mult)?.max(1))))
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
    fn u64_val(#[starlark(require = pos)] v: i32) -> anyhow::Result<LaunchArgValue> {
        Ok(LaunchArgValue(LaunchArg::ConstU64(u64::try_from(v)?)))
    }

    // ---- LaunchPass & KernelImpl constructors ----
    fn launch_pass<'v>(
        entry: &str,
        grid: Star<'v>,
        block: Star<'v>,
        #[starlark(default = NoneOr::None)] args: NoneOr<UnpackList<Star<'v>>>,
        #[starlark(default = 0)] max_dynamic_smem: i32,
        #[starlark(default = 0)] shared_mem_bytes: i32,
    ) -> anyhow::Result<LaunchPassValue> {
        Ok(LaunchPassValue(LaunchPass {
            entry: entry.to_owned(),
            grid: unpack_dim3(grid)?,
            block: unpack_dim3(block)?,
            max_dynamic_smem: u32::try_from(max_dynamic_smem).unwrap_or(0),
            shared_mem_bytes: u32::try_from(shared_mem_bytes).unwrap_or(0),
            args: unpack_launch_args(args)?,
        }))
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
        Ok(KernelImplValue(KernelImpl::CudaLaunch(build_generic_launch(
            binary, entry, grid, block, max_dynamic_smem, shared_mem_bytes, args, passes, scratch,
        )?)))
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
        Ok(KernelImplValue(KernelImpl::RocmLaunch(build_generic_launch(
            binary, entry, grid, block, max_dynamic_smem, shared_mem_bytes, args, passes, scratch,
        )?)))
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
        Ok(KernelImplValue(KernelImpl::MetalLaunch(build_generic_launch(
            binary, entry, grid, block, max_dynamic_smem, shared_mem_bytes, args, passes, scratch,
        )?)))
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
        Ok(KernelImplValue(KernelImpl::GpuLaunch(build_generic_launch(
            binary, entry, grid, block, 0, 0, args, passes, scratch,
        )?)))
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
        Ok(KernelImplValue(KernelImpl::GpuLaunch(build_generic_launch(
            binary, entry, grid, block, 0, 0, args, passes, scratch,
        )?)))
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
                NoneOr::Other(n) => Some(u32::try_from(n).map_err(|_| anyhow::anyhow!("negative max_rows"))?),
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

/// Evaluates a Starlark pattern file (`kernels/patterns/*.star`) with optional
/// `//lib/*.poem` libraries available for `load(...)`, returning all declared
/// [`PatternSpec`]s. Libraries are loaded lazily in topological `load(...)`
/// order so inter-library dependencies (e.g. `attn.poem -> norm.poem`) resolve
/// regardless of input ordering.
pub fn eval_pattern_source(
    filename: &str,
    source: &str,
    libs: &[(&str, &str)],
) -> anyhow::Result<Vec<PatternSpec>> {
    let globals = pattern_eval_globals();
    let lib_sources: HashMap<&str, &str> = libs.iter().copied().collect();
    let mut frozen_libs: BTreeMap<String, FrozenModule> = BTreeMap::new();

    fn ensure_loaded(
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
        let deps: Vec<String> = ast.loads().into_iter().map(|l| l.module_id.to_owned()).collect();
        for dep in deps {
            if let Some(&dep_src) = lib_sources.get(dep.as_str()) {
                ensure_loaded(&dep, dep_src, lib_sources, frozen_libs, globals, visiting)?;
            }
        }
        let frozen = Module::with_temp_heap(|module| -> anyhow::Result<FrozenModule> {
            {
                let loader_map: HashMap<&str, &FrozenModule> = frozen_libs
                    .iter()
                    .map(|(k, v)| (k.as_str(), v))
                    .collect();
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

    let ast = AstModule::parse(filename, source.to_owned(), &star_dialect())
        .map_err(|e| anyhow::anyhow!("{filename}: {e}"))?;
    let mut visiting = Vec::new();
    for load in ast.loads() {
        if let Some(&dep_src) = lib_sources.get(load.module_id) {
            ensure_loaded(
                load.module_id,
                dep_src,
                &lib_sources,
                &mut frozen_libs,
                globals,
                &mut visiting,
            )?;
        }
    }

    let prev = COLLECTED_PATTERNS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let eval_res = Module::with_temp_heap(|module| -> anyhow::Result<()> {
        let loader_map: HashMap<&str, &FrozenModule> = frozen_libs
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        let loader = ReturnFileLoader {
            modules: &loader_map,
        };
        let mut eval = Evaluator::new(&module);
        eval.set_loader(&loader);
        eval.eval_module(ast, globals)
            .map_err(|e| anyhow::anyhow!("{filename}: {e}"))?;
        Ok(())
    });
    let collected = COLLECTED_PATTERNS.with(|c| std::mem::replace(&mut *c.borrow_mut(), prev));
    eval_res?;
    Ok(collected)
}

/// Evaluates a Starlark backend optimization manifest (`kernels/<backend>/optim.star`),
/// returning all declared [`KernelSpec`]s.
pub fn eval_optim_source(filename: &str, source: &str) -> anyhow::Result<Vec<KernelSpec>> {
    let globals = pattern_eval_globals();
    let prev = COLLECTED_SPECS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let ast = AstModule::parse(filename, source.to_owned(), &star_dialect())
        .map_err(|e| anyhow::anyhow!("{filename}: {e}"))?;
    let eval_res = Module::with_temp_heap(|module| -> anyhow::Result<()> {
        let mut eval = Evaluator::new(&module);
        eval.eval_module(ast, globals)
            .map_err(|e| anyhow::anyhow!("{filename}: {e}"))?;
        Ok(())
    });
    let collected = COLLECTED_SPECS.with(|c| std::mem::replace(&mut *c.borrow_mut(), prev));
    eval_res?;
    Ok(collected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn star_pattern_traces_real_poem_norm_lib_and_captures_consts() {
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
            "norm.star",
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
    fn star_optim_declares_tensor_reqs_inplace_and_layout() {
        let src = r#"
optim(
    symbol = "fused.residual_add_rmsnorm",
    target = "cuda",
    unconditional = True,
    inplace = {"y_out": "y"},
    require = {"x": req(dtype = dtype.bf16, contiguous = True, align_cols = 16, max_cols = 8192)},
)
"#;
        let specs = eval_optim_source("optim.star", src).expect("eval optim");
        assert_eq!(specs.len(), 1);
        assert!(specs[0].unconditional);
        assert_eq!(specs[0].inplace, vec![("y_out".into(), "y".into())]);
        assert_eq!(specs[0].require.len(), 1);
        assert_eq!(specs[0].require[0].1.dtype, Some(Dtype::Bf16));
        assert_eq!(specs[0].require[0].1.max_cols, Some(8192));
    }

    #[test]
    fn star_optim_parses_layer1_layer2_and_by_bucket_rows() {
        let src = r#"
optim(
    symbol = "acme.custom_rmsnorm",
    target = "cuda",
    impl = by_bucket_rows([
        (64, cuda_launch(
            binary = file("decode_norm.ptx"),
            entry = "decode_norm_kernel",
            grid = (live_rows_div(1), 1, 1),
            block = (256, 1, 1),
            max_dynamic_smem = 65536,
            args = [offset_ptr("x"), in_ptr("w"), mut_offset_ptr("out"), live_rows(), cols("x"), attr("eps"), scratch_ptr()],
            scratch = scratch(ephemeral = 4096, zeroed = 256),
        )),
        (OTHERWISE, so_plugin(
            library = file("libprefill_norm.so"),
            entry = "pie_kernel_prefill_norm",
            scratch = scratch(ephemeral_per_row = 128, shared_plan_key = "norm_plan"),
        )),
    ]),
)
"#;
        let specs = eval_optim_source("optim.star", src).expect("eval optim");
        assert_eq!(specs.len(), 1);
        assert!(!specs[0].may_decline, "exhaustive by_bucket_rows defaults to may_decline = false");
        let KernelImpl::ByBucketRows(arms) = &specs[0].impl_ else {
            panic!("expected ByBucketRows");
        };
        assert_eq!(arms.len(), 2);
        assert_eq!(arms[0].max_rows, Some(64));
        assert_eq!(arms[1].max_rows, None);
        let KernelImpl::CudaLaunch(g) = arms[0].impl_.as_ref() else {
            panic!("expected CudaLaunch");
        };
        assert_eq!(g.binary, "decode_norm.ptx");
        assert_eq!(g.passes[0].max_dynamic_smem, 65536);
        assert_eq!(g.passes[0].args.len(), 7);
        assert_eq!(g.scratch.ephemeral_bytes, 4096);
        assert_eq!(g.scratch.zeroed_bytes, 256);
    }
}
