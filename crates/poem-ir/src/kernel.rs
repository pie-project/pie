//! Declarative kernel pattern & backend optimization specifications (v6).
//!
//! Built-in `kernels/<backend>/**/*.poem` manifests (co-located `pattern_def`s
//! and `kernel`/`optim` specs) are compiled at `cargo build` time into static
//! Rust `PatternSpec` and `KernelSpec` tables — zero `.piepack`, zero `.star`,
//! zero `DimExpr` AST, and zero Starlark runtime dependency on `wasm32`. On
//! native targets, `configure(call, dev)` runs at model `load()` time to
//! compute concrete template entry names, launch geometry, shared memory,
//! Metal function constants, and `step_prepare` plans.

use serde::{Deserialize, Serialize};

use crate::cover::{BindingAbi, BoundAttr, LayoutReq};
use crate::trace::Trace;
use crate::value::{Dtype, ValueId};

/// Declarative physical tensor constraints for one canonical slot in a
/// [`KernelSpec`], replacing ad-hoc `.when(...)` closures without a custom VM.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorReq {
    /// Required element dtype (e.g. `Dtype::Bf16`).
    pub dtype: Option<Dtype>,
    /// Whether the input row tensor must have contiguous unit-stride layout
    /// (verified against `ViewLayout` before `CoverSelect`).
    pub contiguous: bool,
    /// Required column-width alignment (`width % align_cols == 0`).
    pub align_cols: Option<u32>,
    /// Maximum supported column width (`width <= max_cols`).
    pub max_cols: Option<u32>,
    /// Required equality between this slot's column width and a bound `u32` attr.
    pub cols_eq_attr: Option<String>,
    /// Required divisibility of this slot's column width by a bound `u32` attr.
    pub cols_mod_attr: Option<String>,
    /// Required backing dtype when the slot binds a `Def::Cache` row.
    pub cache_dtype: Option<Dtype>,
    /// Required stored dtype ([`crate::Param::dtype`]) when the slot binds a
    /// `Def::Weight` param: a pattern that holds for plain planes only (a
    /// bf16 weight read as it lies) states it, since a quantized param's
    /// value is typed by the dtype it computes at, not the one it is stored
    /// in. A slot that binds anything but a weight fails it. Unstated, any
    /// stored dtype matches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_dtype: Option<Dtype>,
    /// Required stored order of a `Def::Weight` param: a joined `[gate | up]`
    /// weight laid in blocks of this many rows
    /// ([`crate::ParamLayout::GateUpBlocks`]), the rows one tile of the
    /// kernel reads of each. The compiler lays the weights such a pattern
    /// covers in it (`poem_compiler::interleave`); a slot that binds anything
    /// else fails it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_up_block: Option<u32>,
}

/// One traced algebraic pattern alternative inside a [`PatternSpec`].
///
/// Built by tracing real `.poem` functions over typed pattern holes (`p.rows`,
/// `p.weight`, `p.cache`, `p.f32`, `p.u32`, `p.export`, `p.const_*`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternAlt {
    /// Small mathematical trace over pattern holes and sentinel attributes.
    pub trace: Trace,
    /// Named values (`(hole_or_export_name, template_value_id)`).
    pub names: Vec<(String, ValueId)>,
    /// Exported output `ValueId`s (may be read outside the matched span).
    pub exports: Vec<ValueId>,
    /// Sentinel attributes: `(name, is_f32, sentinel_bits)`.
    pub attrs: Vec<(String, bool, u32)>,
    /// Compile-time constants stamped on this alternative (`p.const_*`).
    pub consts: Vec<(String, BoundAttr)>,
    /// Struct field names matched as wildcards (only where unconstrained).
    pub free: Vec<String>,
    /// Per-alternative declarative physical tensor constraints.
    #[serde(default)]
    pub require: Vec<(String, TensorReq)>,
    /// Pairs of bound `u32` attrs `(half, full)` requiring `half * 2 == full`
    /// (e.g. `("span", "d")` on non-scaled partial RoPE in `qkv_fused`).
    #[serde(default)]
    pub half_attrs: Vec<(String, String)>,
}

/// Compilation pipeline stage at which a backend [`KernelSpec`] runs.
///
/// Replaces hardcoded engine-side symbol partition lists (`multi_kernels`,
/// `residual_rules`, `leaf_kernels`) so engines stay 100% blind to
/// optimization names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelStage {
    /// Multi-op macro fusions run before `poem-loop` anchored contractions.
    #[default]
    Pre,
    /// Mid-pipeline fusions run after `annotate_anchors` and before
    /// `annotate_chains` (e.g. `fused.residual_add_rmsnorm` on CUDA).
    PostAnchor,
    /// Standalone algebraic / leaf fusions run after `annotate_chains` so
    /// larger synthesized regions claim chains first while standalone ops get
    /// fast unconditional kernels.
    PostChain,
}

/// Per-backend algebraic fusion pattern entry (`kernels/<backend>/**/*.poem`).
///
/// Defines canonical `BoundCall` slot order (`ins`, `outs`, `attrs`) and one or
/// more traced [`PatternAlt`]s for that backend's fusion rules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatternSpec {
    pub symbol: String,
    pub form: String,
    /// Tie-break priority when two patterns cover identical node counts
    /// (higher wins; default derived from catalog order).
    pub priority: u32,
    pub ins: Vec<String>,
    pub outs: Vec<String>,
    pub attrs: Vec<String>,
    /// Pattern-wide declarative physical tensor constraints.
    #[serde(default)]
    pub require: Vec<(String, TensorReq)>,
    pub alts: Vec<PatternAlt>,
}

/// Static 4-lifetime scratch & step-plan buffer requirements declared by a
/// [`KernelSpec`] or returned by a Layer-2 `PieKernelVtable::plan()`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScratchSpec {
    /// Ephemeral Arena scratch (fixed bytes, live strictly across `cover.span`).
    #[serde(default)]
    pub ephemeral_bytes: u64,
    /// Ephemeral Arena scratch scaled by bucket rows (`rows * ephemeral_per_row_bytes`).
    #[serde(default)]
    pub ephemeral_per_row_bytes: u64,
    /// Persistent zero-initialized slab allocated once at `load()`.
    #[serde(default)]
    pub zeroed_bytes: u64,
    /// Per-step pinned host plan buffer size (written in `prepare()`).
    #[serde(default)]
    pub step_plan_host_bytes: u64,
    /// Per-step device plan buffer size (H2D-copied once per step from host plan).
    #[serde(default)]
    pub step_plan_device_bytes: u64,
    /// Optional deduplication key sharing one `prepare()` + step-plan slab
    /// across multiple layers (e.g. `"paged_attn_plan"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_plan_key: Option<String>,
}

impl ScratchSpec {
    /// Computes total ephemeral Arena scratch bytes for a given bucket ceiling.
    #[must_use]
    pub const fn ephemeral_for_rows(&self, max_rows: u32) -> u64 {
        self.ephemeral_bytes
            .saturating_add(self.ephemeral_per_row_bytes.saturating_mul(max_rows as u64))
    }

    /// Returns `true` if all scratch and plan fields are zero/empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ephemeral_bytes == 0
            && self.ephemeral_per_row_bytes == 0
            && self.zeroed_bytes == 0
            && self.step_plan_host_bytes == 0
            && self.step_plan_device_bytes == 0
            && self.shared_plan_key.is_none()
    }
}

/// Metal `[[function_constant(n)]]` specialization constant value produced by
/// `configure(call, dev)` at model `load()` time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConstantValue {
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
}

/// Declarative variant filter value in `when = {...}` guards inside
/// `kernels/<backend>/<domain>/<domain>.poem`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum WhenValue {
    Dtype(Dtype),
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
    Str(String),
}

/// Declarative kernel argument expression for Tier-1 [`LaunchPass`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LaunchArg {
    /// Read-only device pointer to canonical input slot (`IN(slot)`).
    InPtr {
        slot: String,
        offset_by_window: bool,
    },
    /// Read-only fire-wide (unwindowed) device pointer to input slot (`IN_WIDE(slot)`).
    InWidePtr {
        slot: String,
    },
    /// Read-only auxiliary device pointer to a multi-plane input slot (`IN_AUX(slot)` — e.g. quant scales).
    InAuxPtr {
        slot: String,
        index: u8,
    },
    /// Writable device pointer to canonical output slot (`OUT(slot)`).
    OutPtr {
        slot: String,
        offset_by_window: bool,
    },
    /// Writable fire-wide (unwindowed) device pointer to output slot (`OUT_WIDE(slot)`).
    OutWidePtr {
        slot: String,
    },
    /// Paged KV cache plane pointer (`KV_PAGES(slot)` — plane 0 = K, plane 1 = V).
    KvPages {
        slot: String,
        plane: u8,
        #[serde(default)]
        mutable: bool,
    },
    /// Chunked state/KV/expert pool segment buffers (`POOL_SEGMENTS(slot)` — 4 segments on Vulkan / 1 on WGPU `.s1`).
    PoolSegments {
        slot: String,
        #[serde(default)]
        mutable: bool,
    },
    /// Unified per-step sequence KV metadata buffer (`SEQ_KV_META`).
    SeqKvMeta,
    /// Shared per-step device plan slab populated once per step by `step_prepare` (`STEP_PLAN`).
    StepPlan,
    /// By-value 56-byte `PieStateRows` recurrent/conv state addressing struct (`STATE_ROWS(...)`).
    StateRows {
        slot: String,
        conv: bool,
        atoms_attr: String,
    },
    /// A recurrent pool's write flag and per-lane write mask for `slot`
    /// (`RS_WRITE(slot, conv)`): the pool's `write_state` as a `bool`
    /// parameter, then its `write_state_mask` pointer (null where absent),
    /// resolved over the same lanes as `STATE_ROWS` of the slot. A fire
    /// whose recurrent rows such a launch cannot take (buffered or extended
    /// rows, a window that is not a step) declines its plan, as `configure`
    /// returning None would, so the cover falls through to its children for
    /// that fire. Backends without recurrent pools refuse it by name.
    RsWrite {
        slot: String,
        conv: bool,
    },
    /// The context's device tickets scratch of `count` 4-byte counters, laid
    /// zeroed and put back to zero by the launch (`TICKETS(count)`).
    Tickets {
        count: u32,
    },
    /// Device pointer to ragged sequence `qo_indptr` for `slot` (`RAGGED_INDPTR(slot)`).
    RaggedIndptr {
        slot: String,
    },
    /// Per-window grid base offset `u32` (`GRID_BASE(index)`).
    GridBase {
        index: u8,
    },
    /// Device pointer to MoE expert pointer table (`EXPERT_TABLE(slot)`).
    ExpertTable {
        slot: String,
    },
    /// Base device address of the located MoE expert window (`EXPERT_WINDOW_BASE(slot)`):
    /// `bank_table(slot).window.0`, or `0` for contiguous resident banks.
    ExpertWindowBase {
        slot: String,
    },
    /// By-value 128-byte (64B-aligned) CUDA `CUtensorMap` descriptor (`TMA_MAP(...)`).
    TmaMap {
        slot: String,
        plane: u8,
        dims: [u32; 3],
        box_dims: [u32; 3],
        strides: [u64; 2],
        dtype: crate::Dtype,
        swizzle: u8,
        /// Constant byte offset added to the resolved base pointer (e.g. `SCRATCH` sub-slab).
        #[serde(default)]
        byte_offset: u64,
        /// TMA element-format override: `0` = derive from `dtype`, `1` = `CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B`.
        #[serde(default)]
        tma_fmt: u8,
        /// When `true`, resolve base pointer from `bank_table(slot).window.0` (if non-zero)
        /// and allow `dims[1] == 0` / `dims[2] == u32::MAX` to derive extent from `window.1`.
        #[serde(default)]
        from_expert_window: bool,
    },
    /// All-zero 128-byte (64B-aligned) dummy `CUtensorMap` descriptor (`TMA_NULL`).
    TmaNull,
    /// Host-side live row count (`u32`), patched in CUDA Graphs via `cuGraphExecKernelNodeSetParams`.
    LiveRows,
    /// Captured bucket row ceiling (`u32`).
    BucketRows,
    /// Device pointer to runtime-updated `{ live_rows, row_offset, lanes, lane_offset }` window struct (`WINDOW`).
    DeviceWindowPtr,
    /// Bound scalar attribute (`ATTR(name)`).
    Attr {
        name: String,
    },
    /// Column width (`u32`) of bound tensor slot (`COLS(slot)`).
    Cols {
        slot: String,
    },
    /// The element (`u32`) of what `IN(slot)` or `OUT(slot)` binds that the
    /// window's first row starts at (`FIRST(slot)`). An engine whose kernels
    /// step to it binds the slot whole; one that binds the window alone
    /// passes 0.
    FirstElement {
        slot: String,
    },
    /// Row stride in elements (`u32`) of bound tensor slot (`STRIDE(slot)`).
    Stride {
        slot: String,
    },
    /// Ephemeral Arena scratch pointer for this cover (`SCRATCH`).
    ScratchPtr,
    /// Ephemeral Arena scratch pointer plus a constant byte offset (`SCRATCH_AT(offset)`).
    ScratchPtrOffset(u64),
    /// Extra side-channel device pointer from `PrimitiveMeta::extra_ptr` (`EXTRA_PTR`).
    ExtraPtr,
    /// Persistent zeroed slab pointer for this cover (`ZEROED_SCRATCH`).
    ZeroedScratchPtr,
    /// Null device pointer (`0u64`).
    NullPtr,
    /// Constant scalar literals.
    ConstU32(u32),
    ConstI32(i32),
    ConstF32(f32),
    ConstU64(u64),
}

impl LaunchArg {
    /// Returns `true` if this argument changes per-fire and therefore requires
    /// internal CUDA Graph kernel-node param patching when captured.
    ///
    /// Only `LiveRows` and windowed `InPtr`/`OutPtr { offset_by_window: true }`
    /// require patching; `InWidePtr`, `OutWidePtr`, `StateRows`, `RaggedIndptr`,
    /// `GridBase`, `ExpertTable`, and `TmaMap` do not.
    #[must_use]
    pub const fn needs_graph_patch(&self) -> bool {
        matches!(
            self,
            Self::LiveRows
                | Self::InPtr {
                    offset_by_window: true,
                    ..
                }
                | Self::OutPtr {
                    offset_by_window: true,
                    ..
                }
        )
    }
}

/// One concrete kernel launch pass produced by `configure(call, dev)` at `load()`
/// time (or AOT-materialized for `wasm32`). All dimensions, shared memory sizes,
/// Metal function constants, and template entry symbols are concrete values —
/// zero `DimExpr` AST.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaunchPass {
    /// Kernel source file (`.cu`/`.hip`/`.metal`/`.slang`/`.csl`) or prebuilt
    /// binary path relative to the enclosing `.poem` manifest.
    #[serde(default)]
    pub source: String,
    /// Entry symbol name or C++ template instantiation (e.g. `"w8a16_wgmma_bf16<64, 128>"`).
    pub entry: String,
    /// Concrete launch grid `[gx, gy, gz]`.
    pub grid: [u32; 3],
    /// Concrete threadblock/workgroup size `[bx, by, bz]`.
    pub block: [u32; 3],
    /// Dynamic shared memory bytes (`smem`).
    #[serde(default)]
    pub shared_mem_bytes: u32,
    /// Maximum opt-in dynamic shared memory bytes (`cuFuncSetAttribute`).
    #[serde(default)]
    pub max_dynamic_smem: u32,
    /// Threadblock cluster dimension along X (`> 1` enables `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION`).
    #[serde(default)]
    pub cluster: u32,
    /// Whether to launch cooperatively (`CU_LAUNCH_ATTRIBUTE_COOPERATIVE`).
    #[serde(default)]
    pub cooperative: bool,
    /// Whether NVRTC should compile with the architecture-accelerated `a` suffix
    /// (`sm_90a`, `sm_100a`, ...) for generation-specific instructions (`wgmma`, `tcgen05`).
    #[serde(default)]
    pub arch_accelerated: bool,
    /// Whether the kernel is a programmatic dependent (CUDA PDL): it calls
    /// `pdl_wait` before touching its producer's memory, so the launch may
    /// carry `PROGRAMMATIC_STREAM_SERIALIZATION` where the device allows it.
    #[serde(default, skip_serializing_if = "core::ops::Not::not")]
    pub programmatic: bool,
    /// Metal `[[function_constant(n)]]` specialization dictionary.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constants: Vec<(u32, ConstantValue)>,
    /// Metal multi-slot `[[threadgroup(i)]]` memory byte sizes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub threadgroup_mem: Vec<u32>,
    /// Compute execution tier for Slang/GPU backends: `0` = baseline, `1` = subgroup, `2` = fp16, `3` = coopmat.
    #[serde(default)]
    pub tier: u8,
    /// Optional KV pool slot name whose page strides / metadata should be bound (Metal `Fire::page_strides`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_strides_slot: Option<String>,
    /// Ordered kernel parameter bindings.
    #[serde(default)]
    pub args: Vec<LaunchArg>,
    /// A host entry linked into the backend that takes the pass's resolved
    /// parameters (`args`, packed as a kernel launch would pass them) and
    /// launches its own kernels on the stream; `source` and `entry` then
    /// name nothing compiled. For a kernel built outside the JIT whose launch
    /// the host prepares (a vendored library's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native: Option<String>,
}

/// Vendor BLAS GEMM variant selected by [`BlasGemmPass`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlasGemmKind {
    /// Standard BF16 GEMM (`bf16 x bf16 -> bf16`).
    #[default]
    Bf16,
    /// BF16 GEMM with FP32 output (`bf16 x bf16 -> f32`).
    F32Out,
    /// LM head projection (`bf16 x bf16 -> bf16`).
    LmHead,
    /// Strided-batched GEMM over `batch` slices.
    StridedBatched { batch: u32 },
    /// Block-scaled FP8 GEMM with block granularity `gran`.
    Fp8Block { gran: u32 },
    /// Microscaled FP8 (MXFP8) GEMM.
    MxFp8,
    /// A packed `[gate | up]` product whose gated unit lands in place of it:
    /// `b` is the `[2n, k]` gate-up weight (the gate's `n` rows, then the
    /// up's), `out` the `[m, n]` unit, and the unit's activation is the bound
    /// call's `act` and its parameters (`param`, `up_cap`, `limit`), as
    /// `fused.glu` binds them. The `[m, 2n]` product itself is never laid:
    /// an engine that takes this kind computes each gate and up column and
    /// writes only the unit; one that does not declines the pass, and the
    /// cover that states it must then not be unconditional on that engine.
    Glu,
}

/// Engine-native vendor BLAS GEMM pass (`blas_gemm(...)`) composable inside
/// Tier-1 multi-pass plans alongside custom `launch(...)` passes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlasGemmPass {
    pub a: String,
    pub b: String,
    pub out: String,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    #[serde(default = "default_one_f32")]
    pub alpha: f32,
    #[serde(default)]
    pub beta: f32,
    #[serde(default)]
    pub kind: BlasGemmKind,
    #[serde(default = "default_true")]
    pub trans_b: bool,
}

const fn default_one_f32() -> f32 {
    1.0
}

const fn default_true() -> bool {
    true
}

/// One step-shared device planner pass (`step_prepare = launch(key = ..., ...)`).
///
/// Executed strictly **once per step** per unique `key` immediately after the
/// engine uploads `SeqKvMetaBuf`, populating the shared `STEP_PLAN` device slab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepPrepareSpec {
    pub key: String,
    pub plan_bytes: u64,
    pub pass: LaunchPass,
}

/// Per-fire device memory zeroing pass (`memset_zero(slot, bytes, offset=0)`).
///
/// Clears `bytes` starting at `slot` + `offset` on the active execution stream
/// (CUDA Graph capture-safe). `slot` may be `"SCRATCH"`, `"ZEROED_SCRATCH"`, or
/// an output tensor slot name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemsetZeroPass {
    pub slot: String,
    #[serde(default)]
    pub offset: u64,
    pub bytes: u64,
}

/// One pass operation in a concrete Tier-1 launch plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PassOp {
    Launch(LaunchPass),
    BlasGemm(BlasGemmPass),
    MemsetZero(MemsetZeroPass),
}

/// Fully concrete Tier-1 launch plan returned by `configure(call, dev)` at
/// model `load()` time (or AOT-materialized for `wasm32`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConcreteLaunchPlan {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_prepare: Option<StepPrepareSpec>,
    #[serde(default)]
    pub passes: Vec<PassOp>,
    #[serde(default)]
    pub scratch_bytes: u64,
    #[serde(default)]
    pub zeroed_bytes: u64,
}

/// One `(when, configure)` variant declared inside a `<domain>.poem` `kernel(...)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigureVariant {
    #[serde(default)]
    pub when: Vec<(String, WhenValue)>,
    /// Function name inside `manifest_source` evaluated as `configure(call, dev)`.
    pub configure_fn: String,
}

/// Load-time `.poem` functional launch specification (`v6 §2.1`).
///
/// At model `load()` time, the engine invokes the first matching variant's
/// `configure(call, dev)` function to compute concrete entry symbols, grids,
/// shared memory, Metal function constants, and `step_prepare` plans. Returning
/// `None` cleanly declines at load time and descends the laminar cover tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoemConfigureSpec {
    /// Logical manifest path (e.g. `"cuda/elemwise/elemwise.poem"`).
    pub manifest_path: String,
    /// Full `.poem` manifest source text (embedded by `build.rs` or loaded from `<kernels_dir>/`).
    pub manifest_source: String,
    /// The `//lib/*.poem` sources the manifest loads, each by the name it
    /// loads it by: those it was evaluated against, so `configure` runs
    /// against the same.
    pub libraries: Vec<(String, String)>,
    /// Relative directory inside `kernels/` (e.g. `"cuda/elemwise"`) for resolving `source = "norm.cu"`.
    pub base_dir: String,
    /// Ordered `(when, configure)` variants tried at `load()` time.
    pub variants: Vec<ConfigureVariant>,
    /// The manifest as its first `configure` evaluated it, shared by every
    /// clone of the spec.
    #[serde(skip)]
    pub module: ConfigureModule,
}

/// A spec's evaluated manifest, held by whoever evaluates it (the Starlark
/// host's frozen module) and found by every clone of the spec without
/// hashing its source again. No part of the spec's identity.
#[derive(Clone, Default)]
pub struct ConfigureModule(std::sync::Arc<std::sync::OnceLock<ConfigureModuleValue>>);

type ConfigureModuleValue = std::sync::Arc<dyn std::any::Any + Send + Sync>;

impl ConfigureModule {
    /// The module, made by `make` where no `T` is held yet.
    ///
    /// # Errors
    ///
    /// `make`'s.
    pub fn get_or_make<T: Clone + Send + Sync + 'static, E>(
        &self,
        make: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(held) = self.0.get().and_then(|held| held.downcast_ref::<T>()) {
            return Ok(held.clone());
        }
        let made = make()?;
        let _ = self.0.set(std::sync::Arc::new(made.clone()));
        Ok(made)
    }
}

impl std::fmt::Debug for ConfigureModule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ConfigureModule")
    }
}

impl PartialEq for ConfigureModule {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// The backend directories directly under `kernels/`.
const KERNEL_BACKENDS: &[&str] = &["cuda", "rocm", "metal", "vulkan", "wgpu", "cerebras", "xla"];

impl PoemConfigureSpec {
    /// A pass's `source` as a path under `kernels/` (`"metal/elemwise/norm.metal"`).
    /// A manifest names its sources relative to itself (`"norm.metal"`,
    /// `"../linear/glu_packed.metal"`) or already under `kernels/`
    /// (`"cuda/elemwise/elemwise_k2.cu"`); either way every backend keys the
    /// same file by the same path. An absolute `source` or `base_dir` (a
    /// `<kernels_dir>/` overlay) is joined but kept absolute.
    #[must_use]
    pub fn source_key(&self, source: &str) -> String {
        let rooted = source
            .split('/')
            .next()
            .is_some_and(|first| KERNEL_BACKENDS.contains(&first));
        let joined = if rooted || source.starts_with('/') || self.base_dir.is_empty() {
            source.to_owned()
        } else {
            format!("{}/{source}", self.base_dir.trim_end_matches('/'))
        };
        let mut parts: Vec<&str> = Vec::new();
        for part in joined.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                part => parts.push(part),
            }
        }
        let normal = parts.join("/");
        if joined.starts_with('/') {
            format!("/{normal}")
        } else {
            normal
        }
    }
}

/// Layer-1 declarative compiled-binary launch specification (`.cubin`/`.ptx`/
/// `.fatbin`/`.hsaco`/`.metallib`/`.spv`/`.wgsl`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenericLaunchSpec {
    /// Path to compiled binary or source (relative to `.poem` manifest or absolute path).
    pub binary: String,
    /// Embedded binary bytes populated by `<kernels_dir>/` overlay or `build.rs`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub binary_bytes: Vec<u8>,
    /// Optional per-step deduplicated device planner pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_prepare: Option<StepPrepareSpec>,
    /// One or more sequential kernel launch passes executed on the borrowed stream.
    pub passes: Vec<LaunchPass>,
    /// Scratch requirements for this launch sequence.
    #[serde(default)]
    pub scratch: ScratchSpec,
}

/// Layer-1 declarative TPU Mosaic `.mosaic.mlir` `@tpu_custom_call` spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosaicSpec {
    pub mlir_path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub mlir_body: String,
    pub call_target: String,
    #[serde(default)]
    pub has_side_effect: bool,
}

/// One bucket-ceiling dispatch arm inside [`KernelImpl::ByBucketRows`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BucketArm {
    /// `Some(n)` matches `bucket_rows <= n`; `None` is `otherwise` (matches all larger buckets).
    pub max_rows: Option<u32>,
    pub impl_: Box<KernelImpl>,
}

/// Backend realization payload attached to a [`KernelSpec`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum KernelImpl {
    /// Engine built-in kernel the backend dispatches by its symbol (XLA's lowering, a
    /// Tier-2 `.so` pack's registry).
    #[default]
    Builtin,
    /// Tier-1 `.poem` `load()`-time functional launch specification (`configure(call, dev)`).
    PoemConfigure(PoemConfigureSpec),
    /// Concrete materialized Tier-1 launch plan (AOT `wasm32` or direct launch).
    Launch(ConcreteLaunchPlan),
    /// Layer-1 CUDA `.cubin`/`.ptx`/`.fatbin`/`.cu` launch.
    CudaLaunch(GenericLaunchSpec),
    /// Layer-1 ROCm `.hsaco`/`.hip` launch.
    RocmLaunch(GenericLaunchSpec),
    /// Layer-1 Metal `.metallib`/`.metal` launch.
    MetalLaunch(GenericLaunchSpec),
    /// Layer-1 Vulkan/WebGPU `.spv`/`.wgsl` launch.
    GpuLaunch(GenericLaunchSpec),
    /// Layer-1 TPU Mosaic `.mosaic.mlir` `@tpu_custom_call`.
    MosaicCall(MosaicSpec),
    /// Tier-2 stateful C-ABI `PieKernelVtable` `.so`/`.dylib` escape hatch.
    SoPlugin {
        library: String,
        entry: String,
        #[serde(default)]
        scratch: ScratchSpec,
    },
    /// Declarative bucket-range dispatch table (`by_bucket_rows([...])`).
    ByBucketRows(Vec<BucketArm>),
}

impl KernelImpl {
    /// Returns `true` when this impl is an exhaustive `ByBucketRows` table
    /// (contains an `otherwise` arm with `max_rows == None`).
    #[must_use]
    pub fn is_exhaustive_bucket_table(&self) -> bool {
        match self {
            Self::ByBucketRows(arms) => arms.iter().any(|a| a.max_rows.is_none()),
            _ => false,
        }
    }

    /// Returns the scratch spec for this realization (non-bucket-dispatched).
    #[must_use]
    pub fn scratch(&self) -> ScratchSpec {
        match self {
            Self::CudaLaunch(g)
            | Self::RocmLaunch(g)
            | Self::MetalLaunch(g)
            | Self::GpuLaunch(g) => g.scratch.clone(),
            Self::Launch(plan) => ScratchSpec {
                ephemeral_bytes: plan.scratch_bytes,
                zeroed_bytes: plan.zeroed_bytes,
                step_plan_device_bytes: plan.step_prepare.as_ref().map_or(0, |s| s.plan_bytes),
                shared_plan_key: plan.step_prepare.as_ref().map(|s| s.key.clone()),
                ..ScratchSpec::default()
            },
            Self::SoPlugin { scratch, .. } => scratch.clone(),
            Self::Builtin
            | Self::PoemConfigure(_)
            | Self::MosaicCall(_)
            | Self::ByBucketRows(_) => ScratchSpec::default(),
        }
    }

    /// Returns all unique `shared_plan_key`s declared across this impl (and any bucket arms).
    pub fn collect_shared_plan_keys<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Self::CudaLaunch(g)
            | Self::RocmLaunch(g)
            | Self::MetalLaunch(g)
            | Self::GpuLaunch(g) => {
                if let Some(k) = g.scratch.shared_plan_key.as_deref() {
                    out.push(k);
                }
                if let Some(sp) = g.step_prepare.as_ref() {
                    out.push(sp.key.as_str());
                }
            }
            Self::Launch(plan) => {
                if let Some(sp) = plan.step_prepare.as_ref() {
                    out.push(sp.key.as_str());
                }
            }
            Self::SoPlugin { scratch, .. } => {
                if let Some(k) = scratch.shared_plan_key.as_deref() {
                    out.push(k);
                }
            }
            Self::ByBucketRows(arms) => {
                for arm in arms {
                    arm.impl_.collect_shared_plan_keys(out);
                }
            }
            Self::Builtin | Self::PoemConfigure(_) | Self::MosaicCall(_) => {}
        }
    }
}

/// Per-backend kernel realization specification (`kernels/<backend>/optim.star`).
///
/// Pairs a shared [`PatternSpec`] `(symbol, form)` with backend ABI, aliasing,
/// layout requirements, physical [`TensorReq`]s, scratch budgets, and latency estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KernelSpec {
    pub symbol: String,
    pub form: String,
    pub target: String,
    pub priority: u32,
    #[serde(default)]
    pub stage: KernelStage,
    pub abi: BindingAbi,
    pub cost_us: f32,
    pub unconditional: bool,
    /// Whether this kernel realization is allowed to return `Declined` at runtime.
    ///
    /// Covers over `Operation::Collective` MUST have `may_decline == false`.
    #[serde(default)]
    pub may_decline: bool,
    pub forbids_aliasing: bool,
    /// Whether this kernel is the only reader of something its span holds,
    /// so a load annotates it ahead of generated regions and of a join's
    /// branches: no region or primitive serves the span without it.
    pub sole_reader: bool,
    /// Whether this kernel reads every page of a paged cache's pool rather
    /// than the window a step lays out.
    pub whole_pool: bool,
    /// Canonical input slot names for primitive (non-`fused.*`) manifests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ins: Vec<String>,
    /// Canonical output slot names for primitive (non-`fused.*`) manifests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outs: Vec<String>,
    /// Canonical attribute slot names for primitive (non-`fused.*`) manifests.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attrs: Vec<String>,
    /// Slot-named in-place alias pairs `(out_slot, in_slot)`.
    pub inplace: Vec<(String, String)>,
    /// Slot-named physical layout requirements `(in_slot, LayoutReq)`.
    pub layout_reqs: Vec<(String, LayoutReq)>,
    /// Slot-named physical tensor constraints `(slot_name, TensorReq)`.
    pub require: Vec<(String, TensorReq)>,
    /// Static scratch / step-plan buffer budget declared on this spec.
    #[serde(default)]
    pub scratch: ScratchSpec,
    /// Realization implementation (`Builtin`, Layer-1 launch, Layer-2 `.so`, or `ByBucketRows`).
    #[serde(default)]
    pub impl_: KernelImpl,
    /// BLAKE3 hash of the implementation recipe / binary (for TP/EP consensus).
    pub impl_hash: [u8; 32],
}

impl KernelSpec {
    /// Default built-in realization spec for a symbol on `target`.
    #[must_use]
    pub fn builtin(
        target: impl Into<String>,
        symbol: impl Into<String>,
        form: impl Into<String>,
    ) -> Self {
        let symbol = symbol.into();
        let form = form.into();
        let target = target.into();
        let impl_hash = *blake3::hash(format!("{target}:{symbol}:{form}").as_bytes()).as_bytes();
        Self {
            symbol,
            form,
            target,
            priority: 0,
            stage: KernelStage::Pre,
            abi: BindingAbi::capture_safe(),
            cost_us: 20.0,
            unconditional: false,
            may_decline: true,
            forbids_aliasing: false,
            sole_reader: false,
            whole_pool: false,
            ins: Vec::new(),
            outs: Vec::new(),
            attrs: Vec::new(),
            inplace: Vec::new(),
            layout_reqs: Vec::new(),
            require: Vec::new(),
            scratch: ScratchSpec::default(),
            impl_: KernelImpl::Builtin,
            impl_hash,
        }
    }
}

/// 32-byte BLAKE3 consensus digest of a post-`CoverSelect` execution plan
/// (`[(cover.span, symbol, call.digest, spec.impl_hash)]`).
///
/// Replaces `.piepack` `PackDigest`: homogeneous TP/EP ranks compare
/// `PlanDigest` so disk drift OR driver/SM capability filtering mismatches are
/// detected before launching collectives, while heterogeneous PP stages remain
/// independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PlanDigest(pub [u8; 32]);

impl PlanDigest {
    /// Hex-encoded digest string (64 lowercase hex characters).
    #[must_use]
    pub fn to_hex(self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write as _;
            let _ = write!(s, "{b:02x}");
        }
        s
    }
}

impl std::fmt::Display for PlanDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Post-`CoverSelect` TP/EP execution-plan consensus digest (`BLAKE3`).
///
/// Hashes `[(cover.span, symbol, call.digest, impl_hash)]` across the selected
/// covers of a trace so homogeneous TP/EP ranks detect disk drift or
/// SM/capability filtering divergence before launching collectives.
#[must_use]
pub fn plan_consensus_digest(trace: &Trace, specs: &[KernelSpec]) -> PlanDigest {
    let mut h = blake3::Hasher::new();
    h.update(&(trace.covers.len() as u32).to_le_bytes());
    for cover in &trace.covers {
        h.update(&cover.span.start.to_le_bytes());
        h.update(&cover.span.end.to_le_bytes());
        h.update(&(cover.candidates.len() as u32).to_le_bytes());
        for cand in &cover.candidates {
            match cand.binding {
                crate::cover::Binding::Pack(_) => {
                    h.update(&[1]);
                    if let Some(call) = &cand.call {
                        h.update(&(call.symbol.len() as u32).to_le_bytes());
                        h.update(call.symbol.as_bytes());
                        h.update(&call.digest().to_le_bytes());
                        if let Some(spec) = specs.iter().find(|s| s.symbol == call.symbol) {
                            h.update(&spec.impl_hash);
                            if let Some(k) = spec.scratch.shared_plan_key.as_deref() {
                                h.update(&(k.len() as u32).to_le_bytes());
                                h.update(k.as_bytes());
                            }
                            let mut keys = Vec::new();
                            spec.impl_.collect_shared_plan_keys(&mut keys);
                            for k in keys {
                                h.update(&(k.len() as u32).to_le_bytes());
                                h.update(k.as_bytes());
                            }
                        }
                    }
                    if let Some(k) = cand.scratch.shared_plan_key.as_deref() {
                        h.update(&(k.len() as u32).to_le_bytes());
                        h.update(k.as_bytes());
                    }
                }
                crate::cover::Binding::SynthRegion(key) => {
                    h.update(&[2]);
                    h.update(&key.to_le_bytes());
                }
                crate::cover::Binding::SynthAnchored(key) => {
                    h.update(&[3]);
                    h.update(&key.to_le_bytes());
                }
                crate::cover::Binding::SynthEpilogue(key) => {
                    h.update(&[4]);
                    h.update(&key.to_le_bytes());
                }
            }
        }
    }
    PlanDigest(*h.finalize().as_bytes())
}

#[cfg(test)]
mod source_key_tests {
    use super::PoemConfigureSpec;

    fn at(base_dir: &str) -> PoemConfigureSpec {
        PoemConfigureSpec {
            manifest_path: String::new(),
            manifest_source: String::new(),
            libraries: Vec::new(),
            base_dir: base_dir.into(),
            variants: Vec::new(),
            module: super::ConfigureModule::default(),
        }
    }

    #[test]
    fn a_source_is_keyed_by_its_path_under_kernels() {
        let elemwise = at("metal/elemwise");
        assert_eq!(
            elemwise.source_key("norm.metal"),
            "metal/elemwise/norm.metal"
        );
        assert_eq!(
            elemwise.source_key("../linear/glu_packed.metal"),
            "metal/linear/glu_packed.metal"
        );
        assert_eq!(
            at("cuda/elemwise").source_key("cuda/elemwise/elemwise_k2.cu"),
            "cuda/elemwise/elemwise_k2.cu"
        );
        assert_eq!(at("").source_key("norm.metal"), "norm.metal");
        assert_eq!(
            at("/home/k/kernels/metal").source_key("./x.metal"),
            "/home/k/kernels/metal/x.metal"
        );
    }
}
